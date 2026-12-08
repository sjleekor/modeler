"""``predict``, ``overlap`` and ``score`` runners (guarded by the A-2 freeze tag)."""

from __future__ import annotations

import json
import warnings
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from modeler.scores.earnings_a import paths as P
from modeler.scores.earnings_a import seal, stage2, train
from modeler.scores.earnings_a import stage2_run as S2
from modeler.scores.earnings_a.sealed_run import CHOSEN_REL, CHOSEN_SHA256, _load_chosen
from modeler.scores.feature_a2 import inputs as inp
from modeler.scores.feature_a2 import ledger, models, pipeline, runmeta, scoring, spec
from modeler.scores.feature_a2.paths import A2Paths

PRED_FILE = "predictions_2026-09-30.tsv"


def write_tsv(path: Path, df: pd.DataFrame) -> Path:
    df.to_csv(path, sep="\t", index=False, float_format="%.17g", lineterminator="\n")
    return path


def check_chosen_spec(paths: A2Paths) -> dict[str, Any]:
    """The HGB spec in ``spec.HGB_PARAMS`` must equal research A's frozen ``chosen.json``."""
    chosen = _load_chosen(paths.data.out_root / CHOSEN_REL, CHOSEN_SHA256)
    got = dict(chosen["HGB"].params)
    if got != spec.HGB_PARAMS:
        raise RuntimeError("spec.HGB_PARAMS differs from research A's chosen HGB")
    return {"chosen_sha256": chosen["sha256"], "spec_id": chosen["HGB"].spec_id}


def prepare_dataset(
    paths: A2Paths,
    inputs_dir: Path,
    grant: seal.SealGrant,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Training dataset (labels of 2016-03..2025-06 through ``grant``) plus the 2026-09-30 rows.

    Returns (dataset with disclosure inputs, clipped inputs frame, info).
    """
    inputs_all, imeta = pipeline.read_inputs(inputs_dir)
    dates = [*spec.TRAIN_DATES, spec.FORWARD_DATE]
    con = P.connect_inputs(paths.data)
    try:
        prep = S2.prepare(con, dates)
    finally:
        con.close()
    ds, _ = S2._training_inputs(paths.data, prep, grant, spec.TRAIN_DATES, spec.FORWARD_DATE)
    clipped = inp.clip_inputs(inputs_all[inputs_all["decision_date"].isin(dates)])
    ds = models.attach_inputs(ds, clipped)
    models.require_inputs_for_eligible(ds)
    return (
        ds,
        clipped,
        {
            "inputs_manifest_sha256": P.sha256_file(inputs_dir / "manifest_inputs.json"),
            "inputs_parquet_sha256": imeta["outputs"]["inputs.parquet"]["sha256"],
        },
    )


def run_predict(
    paths: A2Paths,
    inputs_dir: Path,
    out: str | None,
    *,
    allow_reopen: bool = False,
    git_runner: seal.GitRunner | None = None,
) -> tuple[Path, Path]:
    """Train on 2016-03..2025-06 rows and save the 2026-09-30 predictions of every model."""
    git = runmeta.refuse_dirty()
    repo = runmeta.repo_root()
    ledger.check_tag(repo, git_runner)  # the freeze tag first: nothing else runs without it
    P.verify_input_hashes(paths.data)
    chosen = check_chosen_spec(paths)
    ledger_path = paths.ledger_path
    out_dir = runmeta.new_dir(paths.out_root, "predict", out)
    try:
        grant = ledger.open_label_grant(
            repo_dir=repo, ledger_path=ledger_path, allow_reopen=allow_reopen, git_runner=git_runner
        )
        rec = ledger.open_phase(
            ledger.PHASE_PREDICT,
            repo_dir=repo,
            ledger_path=ledger_path,
            allow_reopen=allow_reopen,
            git_runner=git_runner,
            extra={"label_grant": grant.record, "inputs_dir": inputs_dir.name},
        )
    except BaseException:
        if not any(out_dir.iterdir()):
            out_dir.rmdir()
        raise
    ds, clipped, info = prepare_dataset(paths, inputs_dir, grant)
    models.check_train_dates(ds, spec.FORWARD_DATE)
    pred, counts = models.predict_models(ds, spec.FORWARD_DATE)
    # diagnostic: F vs research A's multi-seed HGB (early stopping off -> same model)
    tr, ev = train._split(ds, spec.FORWARD_DATE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = train._predict_hgb(tr, ev, dict(spec.HGB_PARAMS))
    f_vs_a = float(np.max(np.abs(ref - pred["y_hat_F"].to_numpy())))
    pred = pred.sort_values("ticker").reset_index(drop=True)
    path = write_tsv(out_dir / PRED_FILE, pred)
    per_model = {
        c: runmeta.sha_bytes(pred[["ticker", c]].to_csv(index=False, float_format="%.17g").encode())
        for c in pred.columns
        if c.startswith("y_hat_")
    }
    meta = runmeta.build_manifest(
        "A2_PREDICT",
        code=git,
        extra={
            "prediction_file": path.name,
            "prediction_sha256": P.sha256_file(path),
            "per_model_sha256": per_model,
            "n_rows": int(len(pred)),
            "counts": counts,
            "f_vs_research_a_hgb_max_abs_diff": f_vs_a,
            "chosen": chosen,
            "inputs": info,
            "ledger_record": rec,
            "label_grant_record": grant.record,
            "models": models.model_names(),
        },
    )
    return out_dir, runmeta.write_json_once(out_dir / "manifest_predict.json", meta)


def run_overlap(
    paths: A2Paths,
    predict_dir: Path,
    out: str | None,
    *,
    allow_reopen: bool = False,
    git_runner: seal.GitRunner | None = None,
) -> tuple[Path, Path]:
    """Section 6.3 numbers from the saved predictions. Label-free; prices of the signal day only."""
    git = runmeta.refuse_dirty()
    ledger.check_tag(runmeta.repo_root(), git_runner)
    pm = json.loads((predict_dir / "manifest_predict.json").read_text(encoding="utf-8"))
    pq = predict_dir / pm["prediction_file"]
    if P.sha256_file(pq) != pm["prediction_sha256"]:
        raise RuntimeError("prediction file sha256 differs from its manifest")
    repo = runmeta.repo_root()
    rec = ledger.open_phase(
        ledger.PHASE_OVERLAP,
        repo_dir=repo,
        ledger_path=paths.ledger_path,
        allow_reopen=allow_reopen,
        git_runner=git_runner,
        extra={"prediction_sha256": pm["prediction_sha256"]},
    )
    pred = pd.read_csv(pq, sep="\t", dtype={"ticker": str, "corp_code": str})
    t = spec.FORWARD_DATE
    con = S2.connect_stage2(paths.data)
    try:
        sessions = S2.load_sessions(con)
        u = stage2.signal_day(sessions, t)
        if u is None or not stage2.signal_day_known(sessions, t):
            raise RuntimeError("the data does not reach the signal day yet")
        info = S2.signal_day_info(con, [u])
        lines = S2.mcap_lines(con, [u])
        prep = S2.prepare(con, [t])
    finally:
        con.close()
    feats = prep["feats"]
    f_t = feats[pd.to_datetime(feats["decision_date"]).dt.date == t]
    co = stage2.company_mcap(lines)
    report = scoring.overlap_report(f_t, info, co, pred)
    meta = runmeta.build_manifest(
        "A2_OVERLAP",
        code=git,
        extra={
            "signal_day": u,
            "prediction_sha256": pm["prediction_sha256"],
            "ledger_record": rec,
            "overlap": report,
        },
    )
    out_dir = runmeta.new_dir(paths.out_root, "overlap", out)
    return out_dir, runmeta.write_json_once(out_dir / "manifest_overlap.json", meta)


def run_score(
    paths: A2Paths,
    predict_dir: Path,
    inputs_dir: Path,
    labels_path: Path,
    out: str | None,
    *,
    allow_reopen: bool = False,
    git_runner: seal.GitRunner | None = None,
) -> tuple[Path, Path]:
    """Score the saved 2026-09-30 predictions against labels the caller supplies (after 2027-11).

    ``labels_path`` is a parquet/TSV with ``decision_date, ticker, label_ok, y_clip`` for
    2026-09-30. This runner never opens the label mart.
    """
    git = runmeta.refuse_dirty()
    ledger.check_tag(runmeta.repo_root(), git_runner)
    pm = json.loads((predict_dir / "manifest_predict.json").read_text(encoding="utf-8"))
    pq = predict_dir / pm["prediction_file"]
    if P.sha256_file(pq) != pm["prediction_sha256"]:
        raise RuntimeError("prediction file sha256 differs from its manifest")
    repo = runmeta.repo_root()
    rec = ledger.open_phase(
        ledger.PHASE_SCORE,
        repo_dir=repo,
        ledger_path=paths.ledger_path,
        allow_reopen=allow_reopen,
        git_runner=git_runner,
        extra={
            "prediction_sha256": pm["prediction_sha256"],
            "labels_sha256": P.sha256_file(labels_path),
        },
    )
    pred = pd.read_csv(pq, sep="\t", dtype={"ticker": str, "corp_code": str})
    pred["decision_date"] = pd.to_datetime(pred["decision_date"]).dt.date
    lab = (
        pd.read_parquet(labels_path)
        if labels_path.suffix == ".parquet"
        else pd.read_csv(labels_path, sep="\t", dtype={"ticker": str})
    )
    lab["decision_date"] = pd.to_datetime(lab["decision_date"]).dt.date
    inputs_all, _ = pipeline.read_inputs(inputs_dir)
    names = models.model_names()
    df = scoring.join_scored(pred, lab, names)
    df = scoring.merge_flags(df, inputs_all)
    main = scoring.r_with_interval(df)
    perm = scoring.perm_ratios(df)
    r_fm = float(
        scoring.abs_err(df, models.MODEL_FM).mean() / scoring.abs_err(df, models.MODEL_F).mean()
    )
    verdict = scoring.read_verdict(main["ratio"], main["hi"], perm, r_fm)
    result = {
        "R": main,
        "R_FM": r_fm,
        "perm_R": [float(x) for x in perm],
        "verdict": verdict,
        "R_cov": scoring.subset_r(df, df["cov"], "R_cov"),
        "R_cov_alt_ct_n_gt_0": scoring.subset_r(df, df["cov_alt"], "R_cov_alt"),
        "R_contract_subset": scoring.subset_r(df, df["ct_subset"], "contract_subset"),
        "d_mean": float(scoring.firm_d(df).mean()),
        "n_scored": int(len(df)),
    }
    out_dir = runmeta.new_dir(paths.out_root, "score", out)
    d = scoring.firm_d(df)
    write_tsv(
        out_dir / "firm_d.tsv",
        pd.DataFrame({"decision_date": df["_d"], "ticker": df["ticker"], "d": d}),
    )
    meta = runmeta.build_manifest(
        "A2_SCORE", code=git, extra={"ledger_record": rec, "result": result}
    )
    return out_dir, runmeta.write_json_once(out_dir / "manifest_score.json", meta)


def today() -> date:
    return date.today()
