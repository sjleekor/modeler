"""Confirm-cell runner and input rebuild (synthetic data, never the real ledger)."""

from __future__ import annotations

import json
from datetime import date

import duckdb
import pandas as pd
import pytest

from modeler.scores.earnings_a import cli, confirm_inputs, confirm_run, digest, labels, seal
from modeler.scores.earnings_a import sealed_run as SR
from modeler.scores.earnings_a.paths import sha256_file
from modeler.scores.earnings_a.seal import Phase, SealViolation

from .test_sealed_run import Env, make_feats

D1 = date(2025, 9, 30)
TRAIN = seal.DEV_DATES + seal.GAP_DATES + seal.SEALED_DATES


class CEnv(Env):
    def __init__(self, tmp_path, monkeypatch, dirty=False, frozen_ok=True):
        super().__init__(tmp_path, monkeypatch, dirty=dirty)
        self.feats = make_feats(dates=(*TRAIN, D1))
        self.inputs = tmp_path / "in"
        rnd = confirm_run.ROUNDS[1]
        p = confirm_inputs.paths_for(self.paths, rnd.snapshot, self.inputs)
        marts = {}
        for key, f in (("v4p", p.v4p_parquet), ("r2", p.r2_parquet)):
            f.parent.mkdir(parents=True)
            f.write_bytes(key.encode())
            marts[key] = {"sha256": sha256_file(f), "content_digest": rnd.content[key]}
        self.man = {
            "raw_snapshot": rnd.snapshot,
            "raw_max_trade_date": rnd.raw_max_date,
            "marts": marts,
        }
        self.write_manifest()
        self.reason_args: list = []
        mp = monkeypatch
        mp.setattr(
            SR.manifest,
            "describe_inputs",
            lambda q, **k: {
                "v4p": {"sha256": sha256_file(q.v4p_parquet)},
                "r2": {"sha256": sha256_file(q.r2_parquet)},
            },
        )
        mp.setattr(confirm_run, "label_free", lambda paths, frozen: self._label_free(paths))
        mp.setattr(confirm_run, "frozen_check", self._frozen(frozen_ok))
        mp.setattr(SR, "_reason_table", self._reason_table)

    def write_manifest(self):
        (self.inputs / confirm_inputs.MANIFEST_NAME).write_text(json.dumps(self.man))

    def _frozen(self, ok):
        def f(paths, lf, path):
            self._log("frozen")
            if not ok:
                raise SR.SealedAbort("SEALED.oi_y1 differs from the frozen F4 manifest")
            return {}

        return f

    def _reason_table(self, ctx, **kw):
        self.reason_args.append(kw)
        return self._reasons()

    def run(self, dry, out=None):
        return confirm_run.run_confirm(
            self.paths,
            round_no=1,
            dry_run_dev=dry,
            inputs_dir=self.inputs,
            out=out,
            ledger_path=self.ledger,
            repo_dir=self.tmp,
            git_runner=self.git_runner(),
            chosen_path=self.chosen_path,
            chosen_sha256=self.chosen_sha,
            f4_manifest_path=self.f4_path,
        )


def test_real_run_opens_once_for_one_date(tmp_path, monkeypatch):
    env = CEnv(tmp_path, monkeypatch)
    out, mpath = env.run(dry=False)
    i = env.log.index("open_seal")
    for step in ("git", "chosen", "label_free", "frozen"):
        assert env.log.index(step) < i
    assert all(not s.startswith("labels:") for s in env.log[:i])
    (rec,) = [json.loads(x) for x in env.ledger.read_text().splitlines()]
    assert rec["phase"] == "CONFIRM_RUN" and rec["reopen"] is False
    assert rec["scored_dates"] == ["2025-09-30"]
    assert seal.covered_confirm_dates(env.ledger) == (D1,)
    for _, dates in env.label_dates:
        assert set(dates) == {*TRAIN, D1}  # no later confirm date is ever asked for
    c = json.loads((out / "confirm.json").read_text())
    assert c["not_a_verdict"] is True and c["n_dates"] == 1 and c["eval_dates"] == ["2025-09-30"]
    assert c["h1"]["conditions"]["wins_ge_7_of_9"] is None and "pass" not in c["h1"]
    assert (c["warning"] is None) == (c["h1"]["mean_d"] > 0)
    m = json.loads(mpath.read_text())
    assert m["status"] == "complete" and "y2" not in m["sections"]
    assert not [k for k, s in m["sections"].items() if s["status"] != "ok"], m["sections"]
    assert env.reason_args == [{"snapshot": "2026-12-16", "raw_max_date": "2026-12-16"}]
    # a second opening is refused and leaves the ledger as it was
    with pytest.raises(SealViolation, match="already opened|scored_dates"):
        env.run(dry=False, out=str(tmp_path / "again"))
    assert len(env.ledger.read_text().splitlines()) == 1


def test_dry_run_stays_on_dev(tmp_path, monkeypatch):
    env = CEnv(tmp_path, monkeypatch, dirty=True)
    out, mpath = env.run(dry=True)
    assert env.opened == 0 and not env.ledger.exists()
    for _, dates in env.label_dates:
        assert set(dates) == set(seal.DEV_DATES)
    c = json.loads((out / "confirm.json").read_text())
    assert c["eval_dates"] == ["2022-06-30"] and c["kind"] == "CONFIRM_DRYRUN_DEV"
    assert json.loads(mpath.read_text())["dirty_recorded"] is True


def _no_opening(env):
    assert env.opened == 0 and not env.ledger.exists()
    assert not list(env.paths.out_root.glob("confirm*"))


def test_frozen_table_mismatch_aborts_before_open(tmp_path, monkeypatch):
    env = CEnv(tmp_path, monkeypatch, frozen_ok=False)
    with pytest.raises(SR.SealedAbort):
        env.run(dry=False)
    _no_opening(env)


def test_dirty_tree_refused(tmp_path, monkeypatch):
    env = CEnv(tmp_path, monkeypatch, dirty=True)
    with pytest.raises(SystemExit):
        env.run(dry=False)
    assert env.log == ["git"]
    _no_opening(env)


@pytest.mark.parametrize("what", ["content", "snapshot", "file"])
def test_other_inputs_refused(tmp_path, monkeypatch, what):
    env = CEnv(tmp_path, monkeypatch)
    if what == "content":
        env.man["marts"]["r2"]["content_digest"] = "0" * 64
    elif what == "snapshot":
        env.man["raw_snapshot"] = "2026-12-20"
    else:
        rnd = confirm_run.ROUNDS[1]
        p = confirm_inputs.paths_for(env.paths, rnd.snapshot, env.inputs)
        p.v4p_parquet.write_bytes(b"changed")
    env.write_manifest()
    with pytest.raises(SR.SealedAbort):
        env.run(dry=False)
    _no_opening(env)


def test_undefined_round_refused(tmp_path, monkeypatch):
    env = CEnv(tmp_path, monkeypatch)
    with pytest.raises(SR.SealedAbort, match="round 2"):
        confirm_run.run_confirm(env.paths, round_no=2, dry_run_dev=False)
    _no_opening(env)


def test_cli_needs_an_explicit_choice():
    for argv in (["confirm", "--round", "1"], ["confirm", "--open-seal"]):
        with pytest.raises(SystemExit):
            cli.main(argv)
    with pytest.raises(SystemExit):
        cli.main(["confirm", "--round", "1", "--open-seal", "--dry-run-dev"])


# --------------------------------------------------------------------------- seal


def _runner(args):
    return 0, {"tag": seal.SEAL_TAG, "cat-file": "tag"}.get(args[0], "abc")


def test_scored_dates_limit_the_grant_and_open_each_date_once(tmp_path):
    led = tmp_path / "l.jsonl"
    kw = dict(repo_dir=tmp_path, ledger_path=led, git_runner=_runner)
    g = seal.open_seal_grant(Phase.CONFIRM_RUN, scored_dates=[D1], **kw)
    assert g.allowed_dates == (*TRAIN, D1)
    rest = seal.CONFIRM_DATES[1:]
    for bad in ([], [date(2025, 6, 30)], [D1, *rest]):
        with pytest.raises(SealViolation, match="scored_dates"):
            seal.open_seal(Phase.CONFIRM_RUN, scored_dates=bad, allow_reopen=True, **kw)
    with pytest.raises(SealViolation, match="already opened"):
        seal.open_seal(Phase.CONFIRM_RUN, scored_dates=rest, **kw)
    assert len(led.read_text().splitlines()) == 1
    r2 = seal.open_seal(Phase.CONFIRM_RUN, scored_dates=rest, allow_reopen=True, **kw)
    assert r2["reopen"] is True and seal.covered_confirm_dates(led) == seal.CONFIRM_DATES
    with pytest.raises(SealViolation, match="CONFIRM_RUN only"):
        seal.open_seal(Phase.SEALED_RUN, scored_dates=[D1], **kw)


# --------------------------------------------------------------------------- comparison rules


def _parquet(rows, cols, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=cols)  # noqa: F841  (read by duckdb)
    duckdb.sql(f"COPY (SELECT * FROM df) TO '{path}' (FORMAT PARQUET)")


def test_names_come_from_the_frozen_snapshot_and_nothing_else(tmp_path):
    cols = ["ticker", "market", "name", "status"]
    _parquet(
        [("206400", "KOSDAQ", "베노티앤알", "ACTIVE")], cols, tmp_path / "stock_master/a.parquet"
    )
    con = duckdb.connect()
    con.execute(
        "CREATE VIEW stock_master AS SELECT * FROM (VALUES "
        "('206400','KOSDAQ','아인스팩씨엔에스','DELISTED'),"
        "('999990','KOSDAQ','새회사99호스팩','ACTIVE')) t(ticker, market, name, status)"
    )
    confirm_run.use_frozen_names(con, tmp_path)
    assert con.execute("SELECT * FROM stock_master ORDER BY ticker").fetchall() == [
        ("206400", "KOSDAQ", "베노티앤알", "DELISTED"),
        ("999990", "KOSDAQ", "새회사99호스팩", "ACTIVE"),
    ]


def test_received_by_drops_only_later_filings(tmp_path):
    cols = ["ticker", "corp_code", "metric_code", "fs_basis", "statement_period_end", "rcept_no"]
    cols += ["available_from", "standalone_value", "standalone_null_reason"]
    pe, av = date(2019, 6, 30), date(2019, 8, 15)
    rows = [
        (t, "C", "operating_income", "CFS", pe, r, av, 1, None)
        for t, r in (("A", "20261022000001"), ("B", "20261023000001"), ("C", None))
    ]
    f = tmp_path / "r2.parquet"
    _parquet(rows, cols, f)

    class Paths:
        r2_parquet = f

    kw = dict(decision_dates=[date(2019, 3, 31)], grant=seal.grant_dev())
    assert set(labels.load_label_rows(Paths, **kw)["ticker"]) == {"A", "B", "C"}
    got = labels.load_label_rows(Paths, received_by=date(2026, 10, 22), **kw)
    assert set(got["ticker"]) == {"A", "C"}


def test_frozen_check_covers_every_window_and_aborts(tmp_path, monkeypatch):
    f4 = json.dumps(
        {
            "digests": {
                f"{w}.{t}": {"exact_sha256": w, "float_sha256": t, "n_rows": 1}
                for w in digest.WINDOWS
                for t in confirm_run.FROZEN_TARGETS
            }
        }
    )
    (tmp_path / "f4.json").write_text(f4)
    names = {v: k for k, v in digest.WINDOWS.items()}
    bad: set = set()

    def fake(paths, feats, receipts, dates, target, *, received_by):
        assert received_by == date(2026, 10, 22)
        w = names[dates]
        n = 2 if (w, target) in bad else 1
        return {"exact_sha256": w, "float_sha256": target, "n_rows": n}

    monkeypatch.setattr(digest, "_label_digest", fake)
    lf = {"feats": None, "receipts": None}
    assert len(confirm_run.frozen_check(None, lf, tmp_path / "f4.json")["tables"]) == 6
    bad.add(("GAP", "ocf_y1"))
    with pytest.raises(SR.SealedAbort, match="GAP.ocf_y1"):
        confirm_run.frozen_check(None, lf, tmp_path / "f4.json")
