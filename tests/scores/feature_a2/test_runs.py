"""Wiring of predict / score with a temporary git repo, ledger and synthetic data."""

import json
import subprocess
from datetime import date

import numpy as np
import pandas as pd
import pytest

from modeler.scores.earnings_a import paths as P
from modeler.scores.earnings_a import seal
from modeler.scores.feature_a2 import cli, models, predict_run, runmeta, spec
from modeler.scores.feature_a2.paths import A2Paths

from .test_models import N, _ds

TRAIN = [date(2024, 6, 30), date(2024, 9, 30), date(2024, 12, 31)]


def _repo(tmp_path, tag=True):
    repo = tmp_path / "repo"
    repo.mkdir()

    def g(*a):
        subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)

    g("init", "-q")
    g("config", "user.email", "t@example.com")
    g("config", "user.name", "t")
    (repo / "f").write_text("x")
    g("add", "f")
    g("commit", "-q", "-m", "i")
    if tag:
        g("tag", "-a", spec.A2_TAG, "-m", "freeze")
    return repo


def _paths(tmp_path):
    return A2Paths.resolve({"STOCK_DATA_ROOT": str(tmp_path / "lake")})


def _patch_common(monkeypatch, repo):
    monkeypatch.setattr(
        runmeta,
        "refuse_dirty",
        lambda: {"head": "h", "branch": "b", "dirty": False, "describe": "d"},
    )
    monkeypatch.setattr(runmeta, "repo_root", lambda: repo)
    monkeypatch.setattr(P, "verify_input_hashes", lambda paths: None)
    monkeypatch.setattr(predict_run, "check_chosen_spec", lambda paths: {"chosen_sha256": "x"})


def _fake_dataset():
    ds = _ds()
    dates = [*TRAIN, spec.FORWARD_DATE]
    ds["decision_date"] = ds["decision_date"].map(
        dict(zip(sorted(ds["decision_date"].unique()), dates, strict=True))
    )
    ds["label_pub_date"] = pd.to_datetime(ds["decision_date"])
    return ds


def test_predict_refuses_without_tag_and_leaves_nothing(tmp_path, monkeypatch):
    repo = _repo(tmp_path, tag=False)
    _patch_common(monkeypatch, repo)
    paths = _paths(tmp_path)
    with pytest.raises(seal.SealViolation, match="feature-a2-frozen"):
        predict_run.run_predict(paths, tmp_path / "inputs", None)
    assert not paths.ledger_path.exists()
    assert not paths.out_root.exists() or not any(paths.out_root.iterdir())


def test_predict_with_tag_saves_predictions_hashes_and_ledger(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    _patch_common(monkeypatch, repo)
    ds = _fake_dataset()
    monkeypatch.setattr(
        predict_run, "prepare_dataset", lambda paths, idir, grant: (ds, ds, {"inputs": "x"})
    )
    orig = models.predict_models
    monkeypatch.setattr(models, "predict_models", lambda d, t: orig(d, t, k_perm=3))
    paths = _paths(tmp_path)
    out_dir, mpath = predict_run.run_predict(paths, tmp_path / "inputs", str(tmp_path / "run"))
    meta = json.loads(mpath.read_text())
    pred = pd.read_csv(out_dir / predict_run.PRED_FILE, sep="\t", dtype={"ticker": str})
    assert len(pred) == N and {"y_hat_F", "y_hat_FD", "y_hat_FM", "y_hat_FP02"} <= set(pred.columns)
    assert meta["prediction_sha256"] == P.sha256_file(out_dir / predict_run.PRED_FILE)
    assert set(meta["per_model_sha256"]) >= {"y_hat_F", "y_hat_FD", "y_hat_FM", "y_hat_FP00"}
    assert meta["f_vs_research_a_hgb_max_abs_diff"] < 1e-12
    assert meta["counts"] == {"n_train": 3 * N, "n_eval": N}
    assert meta["spec"]["perm_seeds"][:2] == [spec.PERM_SEED_BASE, spec.PERM_SEED_BASE + 1]
    phases = [json.loads(x)["phase"] for x in paths.ledger_path.read_text().splitlines()]
    assert phases == ["STAGE2_PAST", "A2_PREDICT"]
    with pytest.raises(seal.SealViolation):  # one shot
        predict_run.run_predict(paths, tmp_path / "inputs", str(tmp_path / "run2"))


def test_score_end_to_end_on_synthetic_predictions(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    _patch_common(monkeypatch, repo)
    paths = _paths(tmp_path)
    t = spec.FORWARD_DATE
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, N)
    base = y + rng.normal(0, 1, N)
    tick = [f"{i:06d}" for i in range(N)]
    pred = pd.DataFrame(
        {"decision_date": t, "ticker": tick, "corp_code": [f"C{i}" for i in range(N)]}
    )
    pred["y_hat_pers"] = 0.0
    for name in models.model_names():
        pred[f"y_hat_{name}"] = base + rng.normal(0, 0.1, N)
    pred["y_hat_FD"] = y + (base - y) * 0.6
    pdir = tmp_path / "pred"
    pdir.mkdir()
    pf = predict_run.write_tsv(pdir / predict_run.PRED_FILE, pred)
    (pdir / "manifest_predict.json").write_text(
        json.dumps({"prediction_file": pf.name, "prediction_sha256": P.sha256_file(pf)})
    )
    idir = tmp_path / "inp"
    idir.mkdir()
    inputs = pd.DataFrame(
        {
            "decision_date": [t] * N,
            "ticker": tick,
            "ob_ratio": np.where(np.arange(N) % 3 == 0, 0.1, np.nan),
            "cust_top_pct": np.nan,
            "ct_ratio_4q": np.nan,
            "ct_n_4q": 0,
            "ct_n_8q_any": np.arange(N) % 2,
        }
    )
    inputs.to_parquet(idir / "inputs.parquet", index=False)
    (idir / "manifest_inputs.json").write_text(
        json.dumps(
            {"outputs": {"inputs.parquet": {"sha256": P.sha256_file(idir / "inputs.parquet")}}}
        )
    )
    labels = pd.DataFrame({"decision_date": t, "ticker": tick, "label_ok": True, "y_clip": y})
    lpath = tmp_path / "labels.tsv"
    labels.to_csv(lpath, sep="\t", index=False)
    out_dir, mpath = predict_run.run_score(paths, pdir, idir, lpath, str(tmp_path / "score"))
    res = json.loads(mpath.read_text())["result"]
    assert res["n_scored"] == N and res["R"]["ratio"] < 0.9
    assert res["verdict"]["category"] == "미정"
    assert res["R_cov"]["n_rows"] == len(range(0, N, 3))
    assert (out_dir / "firm_d.tsv").is_file()
    assert json.loads(paths.ledger_path.read_text().splitlines()[-1])["phase"] == "A2_SCORE"


def test_score_refuses_without_tag(tmp_path, monkeypatch):
    _patch_common(monkeypatch, _repo(tmp_path, tag=False))
    with pytest.raises(seal.SealViolation):
        pdir = tmp_path / "pred"
        pdir.mkdir()
        (pdir / "f").write_text("a")
        (pdir / "manifest_predict.json").write_text(
            json.dumps({"prediction_file": "f", "prediction_sha256": P.sha256_file(pdir / "f")})
        )
        predict_run.run_score(_paths(tmp_path), pdir, tmp_path, tmp_path / "l.tsv", None)


def test_cli_parser_exposes_subcommands(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    out = capsys.readouterr().out
    for c in ("inputs", "pit-check", "freeze", "predict", "overlap", "score"):
        assert c in out
