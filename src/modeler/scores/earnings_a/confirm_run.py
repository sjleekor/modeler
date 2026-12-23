"""Confirm-cell scoring (preregistration 7.4): the sealed-run procedure on new decision dates.

Record only. It never changes the stage 1 verdict; ``confirm.json`` says ``not_a_verdict``.

The opening order is fixed in ``03_result.md`` 5.1 (two rounds, written before any result):
round 1 scores 2025-09-30 alone, round 2 (2027-08) the other three. :data:`ROUNDS` holds the
dates, the raw snapshot and the content digests of the rebuilt marts (:mod:`confirm_inputs`).

Order of a run: refuse a dirty tree -> check the marts and ``chosen.json`` -> label-free
preparation -> **frozen-table check** -> open ``CONFIRM_RUN`` once with ``scored_dates`` ->
main numbers written first -> record items. ``--dry-run-dev`` walks the same path on the last
DEV date under a DEV grant and never touches the ledger.

Frozen-table check (13.3): the DEV, GAP and SEALED label tables built from the new marts must
hash to the frozen F4 manifest. Two things in a newer snapshot differ for reasons that are not
a change of the data, so the comparison (correction C2, see ``03_result.md`` 5.2) fixes them:

* **Company names.** The frozen SPAC rule reads today's name. A company renamed later must not
  leave the universe of every past date (206400 became 아인스팩씨엔에스 in 2026-11). Names of
  tickers present in the frozen snapshot are read from it; newer tickers keep their own.
* **Late filings.** Label rows received after the frozen snapshot's last trade date are left out
  of the comparison. They stay in the marts; rule A20 (published on or before the decision
  date) keeps them out of training.
"""

from __future__ import annotations

import json
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from modeler.scores.earnings_a import confirm_inputs, digest, manifest, seal
from modeler.scores.earnings_a import paths as P
from modeler.scores.earnings_a import sealed_run as SR
from modeler.scores.earnings_a.paths import DataPaths
from modeler.scores.earnings_a.seal import Phase
from modeler.scores.earnings_a.spec import RAW_MAX_DATE

FROZEN_TARGETS = ("oi_y1", "ocf_y1")
MEMORY_LIMIT = "3GB"  # the container has 10 GB for everything; results do not depend on it


@dataclass(frozen=True)
class Round:
    dates: tuple[date, ...]
    snapshot: str
    raw_max_date: str
    content: dict[str, str]
    reopen: bool


ROUNDS: dict[int, Round] = {
    1: Round(
        dates=(date(2025, 9, 30),),
        snapshot="2026-12-16",
        raw_max_date="2026-12-16",
        content={
            "v4p": "a139455d7a62f55e37982e6a55b7a631f8aefea9c47fd2127dc9d57ffc47f6b8",
            "r2": "749b2ed7dd4dff4dde54e723f081e664091bd11f7d498d800fb5fab9dec0662a",
        },
        reopen=False,
    ),
}


def make_mode(rnd: Round, dry_run: bool) -> SR.Mode:
    if dry_run:
        dd, ev = tuple(seal.DEV_DATES), tuple(seal.DEV_DATES[-1:])
    else:
        ev = rnd.dates
        dd = tuple(seal.DEV_DATES + seal.GAP_DATES + seal.SEALED_DATES) + ev
    kind = "CONFIRM_DRYRUN_DEV" if dry_run else "CONFIRM_RECORD"
    cmd = "confirm_dryrun_dev" if dry_run else "confirm"
    return SR.Mode(dry_run, kind, cmd, dd, ev, (), (), "", ())


def verify_inputs(rnd: Round, inputs_dir: Path, paths: DataPaths) -> dict[str, Any]:
    """The marts are the ones recorded: file sha256 as in their manifest, rows as pinned here."""
    m = json.loads((inputs_dir / confirm_inputs.MANIFEST_NAME).read_text(encoding="utf-8"))
    got = {k: m["marts"][k]["content_digest"] for k in rnd.content}
    if (
        m["raw_snapshot"] != rnd.snapshot
        or m["raw_max_trade_date"] != rnd.raw_max_date
        or got != rnd.content
    ):
        raise SR.SealedAbort("confirm inputs are not the ones pinned for this round")
    for key, entry in manifest.describe_inputs(paths).items():
        if entry["sha256"] != m["marts"][key]["sha256"]:
            raise SR.SealedAbort(f"confirm input file changed since it was built: {key}")
    return m


def use_frozen_names(con, frozen_raw_root: Path) -> None:
    """``stock_master`` with the frozen snapshot's names (correction C2); other columns are new."""
    files = str(frozen_raw_root / "stock_master" / "**" / "*.parquet").replace("'", "''")
    con.execute("CREATE TEMP TABLE _sm_new AS SELECT * FROM stock_master")
    con.execute(
        f"""
        CREATE OR REPLACE VIEW stock_master AS
        SELECT n.* REPLACE (COALESCE(o.name, n.name) AS name)
        FROM _sm_new n
        LEFT JOIN (SELECT ticker, market, any_value(name) AS name
                   FROM read_parquet('{files}', hive_partitioning=false, union_by_name=true)
                   GROUP BY ticker, market) o
        USING (ticker, market)
        """
    )


def label_free(paths: DataPaths, frozen: DataPaths) -> dict[str, pd.DataFrame]:
    con = P.connect_inputs(paths)
    try:
        con.execute(f"SET memory_limit='{MEMORY_LIMIT}'")
        use_frozen_names(con, frozen.raw_root)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, _, feats = digest.prepare_inputs(paths, con)
            return {
                "feats": feats,
                "receipts": digest.load_receipts(con),
                "stock_master": digest.load_stock_master(con),
                "last_trade": digest.load_last_trade(con),
            }
    finally:
        con.close()


def frozen_check(
    paths: DataPaths, lf: dict[str, pd.DataFrame], f4_manifest: Path
) -> dict[str, Any]:
    """Hash-only: every frozen label table must come back from the new marts; else abort."""
    exp = json.loads(f4_manifest.read_text(encoding="utf-8"))["digests"]
    out: dict[str, Any] = {"received_by": RAW_MAX_DATE, "tables": {}}
    for window, dates in digest.WINDOWS.items():
        for target in FROZEN_TARGETS:
            key = f"{window}.{target}"
            got = digest._label_digest(
                paths,
                lf["feats"],
                lf["receipts"],
                dates,
                target,
                received_by=date.fromisoformat(RAW_MAX_DATE),
            )
            same = all(got[c] == exp[key][c] for c in ("exact_sha256", "float_sha256", "n_rows"))
            if not same:
                raise SR.SealedAbort(f"{key} differs from the frozen F4 manifest")
            out["tables"][key] = {"n_rows": got["n_rows"], "exact_sha256": got["exact_sha256"]}
    return out


def _rec_reasons(rnd: Round) -> Callable[[SR.Ctx], dict[str, Any]]:
    def rec(ctx: SR.Ctx) -> dict[str, Any]:
        df = SR._reason_table(ctx, snapshot=rnd.snapshot, raw_max_date=rnd.raw_max_date)
        cols = ["decision_date", "reason_code", "reason_detail"]
        out = df.groupby(cols, dropna=False).size().rename("n").reset_index()
        out["decision_date"] = [SR._iso(d) for d in out["decision_date"]]
        ctx.write_tsv("record_reasons.tsv", out)
        return {"rows": len(out)}

    return rec


def record_items(rnd: Round) -> list[tuple[str, Callable[[SR.Ctx], dict[str, Any]]]]:
    """The sealed run's record items; two-year labels are not mature for any CONFIRM date."""
    own = {"reasons": _rec_reasons(rnd)}
    return [(n, own.get(n, fn)) for n, fn in SR.RECORD_ITEMS if n != "y2"]


def run_confirm(
    base: DataPaths,
    *,
    round_no: int,
    dry_run_dev: bool,
    inputs_dir: str | Path | None = None,
    out: str | None = None,
    ledger_path: str | Path | None = None,
    repo_dir: str | Path | None = None,
    git_runner: seal.GitRunner | None = None,
    chosen_path: Path | None = None,
    chosen_sha256: str = SR.CHOSEN_SHA256,
    f4_manifest_path: Path | None = None,
) -> tuple[Path, Path]:
    """Score one round (or its DEV dry run). Returns (output dir, manifest path)."""
    t0 = time.time()
    run_at = datetime.now(UTC)
    if round_no not in ROUNDS:
        raise SR.SealedAbort(f"confirm round {round_no} is not defined yet")
    rnd = ROUNDS[round_no]
    mode = make_mode(rnd, dry_run_dev)

    # nothing in this block touches the seal
    git = SR._git_state()
    if git["dirty"] and not mode.dry_run:
        raise SystemExit("refused: earnings_a code or tests are dirty")
    ledger = Path(ledger_path) if ledger_path else base.out_root / "seal_ledger.jsonl"
    if not mode.dry_run and ledger.parent.resolve() != base.out_root.resolve():
        raise SR.SealedAbort("seal ledger is not under the output root of the data paths")
    inputs = Path(inputs_dir or base.out_root / f"confirm_inputs_{rnd.snapshot}")
    paths = confirm_inputs.paths_for(base, rnd.snapshot, inputs)
    inputs_manifest = verify_inputs(rnd, inputs, paths)
    chosen = SR._load_chosen(chosen_path or base.out_root / SR.CHOSEN_REL, chosen_sha256)
    lf = label_free(paths, base)
    frozen = frozen_check(paths, lf, f4_manifest_path or base.out_root / SR.F4_REL)

    out_dir = SR.make_out_dir(base, mode, out)()
    if mode.dry_run:
        grant, ledger_rec = seal.grant_dev(), None
    else:
        grant = seal.open_seal_grant(
            Phase.CONFIRM_RUN,
            repo_dir=repo_dir or manifest.repo_root(),
            ledger_path=ledger,
            allow_reopen=rnd.reopen,
            git_runner=git_runner,
            scored_dates=rnd.dates,
        )
        ledger_rec = grant.record
    ctx = SR.Ctx(
        paths,
        mode,
        grant,
        chosen,
        out_dir,
        run_at,
        lf["feats"],
        lf["receipts"],
        lf["stock_master"],
        lf["last_trade"],
    )
    sections: dict[str, Any] = {}
    status = "main_failed"
    try:
        ctx.lab, ctx.r2 = SR._load_labels(
            paths, ctx.feats, ctx.receipts, mode.decision_dates, "oi_y1", grant
        )
        ctx.ds = SR.build_dataset(ctx.feats, ctx.lab, mode.decision_dates)
        ctx.pred = ctx.walk(ctx.ds, ctx.primary_specs(), mode.eval_dates, mode.decision_dates)
        SR.assert_same_rows(SR.join_labels(ctx.pred, ctx.ds))
        res = SR.judge(ctx.pred, ctx.ds)
        positive = bool(res["h1"]["mean_d"] > 0)
        ctx.write_json(
            "confirm.json",
            {
                **res,
                "kind": mode.kind,
                "round": round_no,
                "not_a_verdict": True,
                "eval_dates": list(mode.eval_dates),
                "h1_mean_d_same_sign_as_verdict": positive,  # H1 passed with mean d > 0
                "warning": None if positive else "mean d has the opposite sign of the H1 result",
                "chosen_sha256": chosen["sha256"],
            },
        )
        status = "main_written"
        for name, fn in record_items(rnd):
            sections[name] = SR._run_record(ctx, name, fn)
        status = "complete"
    except BaseException as e:
        sections["main_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        raise
    finally:
        extra = {
            "mode": mode.cmd,
            "round": round_no,
            "status": status,
            "run_at": run_at.isoformat(timespec="seconds"),
            "elapsed_s": round(time.time() - t0, 1),
            "ledger_record": ledger_rec,
            "raw_snapshot": rnd.snapshot,
            "raw_max_date": rnd.raw_max_date,
            "inputs_manifest_sha256": P.sha256_file(inputs / confirm_inputs.MANIFEST_NAME),
            "inputs_content": {k: v["content_digest"] for k, v in inputs_manifest["marts"].items()},
            "frozen_check": frozen,
            "corrections": ["C2: names from the frozen snapshot; late filings not compared"],
            "eval_dates": list(mode.eval_dates),
            "sections": sections,
            "dirty_recorded": bool(git["dirty"]),
            "output_sha256": {k: SR._sha(p) for k, p in ctx.files.items() if p.exists()},
        }
        m = manifest.build_manifest(mode.kind, paths, code=git, extra=SR._py(extra))
        mpath = manifest.write_once(out_dir / "manifest_confirm.json", m)
    return out_dir, mpath
