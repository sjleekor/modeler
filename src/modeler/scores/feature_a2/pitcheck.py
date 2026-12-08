"""PIT tests of the A-2 inputs (preregistration section 4.4, tests 1-4). Label-free.

1. Correction independence: inputs are byte-identical whether the correction tables
   (snapshot 2026-11-01 ``kr_contract_correction*``) exist or not, shown on a fixed seeded sample
   of 20 contracts with corrections and 20 contracts corrected or cancelled after the decision
   date. This module is the only A-2 code that opens the correction tables; it uses them to pick
   the sample and to show what a correction would have changed.
2. Guard: a source row with ``available_from > t`` stops the build.
3. Snapshot shift: with interp version and code fixed, inputs for dates up to 2026-09-30 are the
   same when a later snapshot is used. No later snapshot -> "not_applicable".
4. Record: share of documents whose ``total`` row and item sum differ by more than 1 percent.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from modeler.scores.earnings_a.paths import _quote, sha256_file
from modeler.scores.feature_a2 import inputs as inp
from modeler.scores.feature_a2 import pit, runmeta, sources, spec
from modeler.scores.feature_a2.paths import A2Paths

SAMPLE_SEED = 20261208
SAMPLE_SIZE = 20


def build_all(
    paths: A2Paths, base: pd.DataFrame, sales: pd.DataFrame, dates: list[date]
) -> tuple[pd.DataFrame, list[str]]:
    """Inputs for ``dates`` from the tables under ``paths`` and the list of files read."""
    src = sources.load_disclosure_sources(paths, sales)
    frame, _ = inp.build_inputs(inp.InputBuilder(src), base, dates)
    return frame, src.files_read


def frame_sha256(frame: pd.DataFrame, path: Path) -> str:
    frame.to_parquet(path, index=False)
    return sha256_file(path)


# ---------------------------------------------------------------------------
# Test 1
# ---------------------------------------------------------------------------


def _independent_contracts(ev: pd.DataFrame, corp: str, t: pd.Timestamp) -> tuple[int, float]:
    """Qualifying filing count and original-amount sum, written separately from the builder."""
    n, total = 0, 0.0
    for r in ev[ev["corp_code"] == corp].itertuples():
        if not (t - timedelta(days=365) < r.available_from <= t):
            continue
        if r.subsidiary_notice is not None and not pd.isna(r.subsidiary_notice):
            continue
        if pd.isna(r.ratio_pct):
            continue
        lc = r.large_corp
        thr = 10.0 if lc is None or pd.isna(lc) else (2.5 if lc == "해당" else 5.0)
        if r.ratio_pct >= thr:
            n += 1
            total += 0.0 if pd.isna(r.amount) else float(r.amount)
    return n, total


def sample_contracts(
    paths: A2Paths, base: pd.DataFrame, dates: list[date]
) -> dict[str, pd.DataFrame]:
    """Two seeded samples of 20: contracts with corrections, and contracts corrected or cancelled
    after a decision date at which they are inside the 365-day window (and the firm is in ``base``)."""
    con = duckdb.connect(":memory:")
    try:
        ev = con.execute(
            "SELECT rcept_no, corp_code, CAST(available_from AS DATE) AS af, amount "
            f"FROM read_parquet({_quote(str(paths.contract_event))})"
        ).df()
        sup = con.execute(
            "SELECT rcept_no, superseded_by, superseded_rcept_dt AS corr_dt, "
            "n_corrections_linked FROM read_parquet("
            f"{_quote(str(paths.correction_dir / 'kr_contract_event_supersede.parquet'))})"
        ).df()
        can = con.execute(
            "SELECT first_rcept_no_v2 AS rcept_no, rcept_dt AS cancel_dt "
            "FROM read_parquet("
            f"{_quote(str(paths.correction_dir / 'kr_contract_cancel_v2.parquet'))}) "
            "WHERE first_rcept_no_v2 IS NOT NULL"
        ).df()
    finally:
        con.close()
    ev["af"] = pd.to_datetime(ev["af"])
    for f, c in ((sup, "corr_dt"), (can, "cancel_dt")):  # 'YYYYMMDD' or 'YYYY-MM-DD' text
        f[c] = pd.to_datetime(
            f[c].str.replace("-", "", regex=False), format="%Y%m%d", errors="coerce"
        )
    base_keys = {
        (pd.Timestamp(d), c) for d, c in zip(base["decision_date"], base["corp_code"], strict=True)
    }
    t_list = [pd.Timestamp(d) for d in dates]

    def in_base(corp: str, t: pd.Timestamp) -> bool:
        return (t, corp) in base_keys

    rows_a = []
    corrected = ev.merge(sup[sup["n_corrections_linked"] > 0], on="rcept_no")
    for r in corrected.itertuples():
        for t in t_list:
            if t - timedelta(days=365) < r.af <= t and in_base(r.corp_code, t):
                rows_a.append((r.rcept_no, r.corp_code, t, r.af, r.corr_dt))
                break
    a = pd.DataFrame(rows_a, columns=["rcept_no", "corp_code", "t", "af", "corr_dt"])
    after = pd.concat(
        [
            ev.merge(sup[sup["superseded_by"].notna()][["rcept_no", "corr_dt"]], on="rcept_no"),
            ev.merge(can.rename(columns={"cancel_dt": "corr_dt"}), on="rcept_no"),
        ]
    ).drop_duplicates("rcept_no")
    rows_b = []
    for r in after.itertuples():
        for t in t_list:
            if t - timedelta(days=365) < r.af <= t < r.corr_dt and in_base(r.corp_code, t):
                rows_b.append((r.rcept_no, r.corp_code, t, r.af, r.corr_dt))
    b = pd.DataFrame(rows_b, columns=["rcept_no", "corp_code", "t", "af", "corr_dt"])
    rng = np.random.default_rng(SAMPLE_SEED)
    out = {}
    for name, pool in (("with_corrections", a), ("changed_after_decision_date", b)):
        pool = pool.sort_values(["rcept_no", "t"]).reset_index(drop=True)
        take = min(SAMPLE_SIZE, len(pool))
        idx = np.sort(rng.choice(len(pool), size=take, replace=False))
        out[name] = pool.iloc[idx].reset_index(drop=True)
    return out


def check_correction_independence(
    paths: A2Paths,
    base: pd.DataFrame,
    sales: pd.DataFrame,
    dates: list[date],
    work: Path,
    *,
    world_a: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Build the inputs with the correction snapshot present and with it absent; compare bytes."""
    work.mkdir(parents=True, exist_ok=True)
    frame_a, files_a = (
        (world_a, []) if world_a is not None else build_all(paths, base, sales, dates)
    )
    # world B: a copy of the disclosure root that holds only the main snapshot (symlink)
    root_b = work / "world_b" / "disclosure_struct"
    root_b.mkdir(parents=True, exist_ok=True)
    link = root_b / f"snapshot_date={spec.DISCLOSURE_SNAPSHOT}"
    if not link.exists():
        link.symlink_to(paths.snapshot_dir, target_is_directory=True)
    paths_b = A2Paths.resolve(
        {"STOCK_DATA_ROOT": str(paths.stock_data_root)}, disclosure_root=root_b
    )
    has_corr_b = (root_b / f"snapshot_date={spec.CORRECTION_SNAPSHOT}").exists()
    frame_b, files_b = build_all(paths_b, base, sales, dates)
    sha_a = frame_sha256(frame_a, work / "inputs_world_a.parquet")
    sha_b = frame_sha256(frame_b, work / "inputs_world_b.parquet")
    denied = [f for f in files_b + files_a if sources.is_denied(f)]

    samples = sample_contracts(paths, base, dates)
    con = duckdb.connect(":memory:")
    try:
        ev_full = con.execute(
            "SELECT rcept_no, corp_code, CAST(available_from AS DATE) AS available_from, amount, "
            "ratio_pct, large_corp, subsidiary_notice "
            f"FROM read_parquet({_quote(str(paths.contract_event))})"
        ).df()
    finally:
        con.close()
    ev_full["available_from"] = pd.to_datetime(ev_full["available_from"])
    key = frame_a.assign(_d=pd.to_datetime(frame_a["decision_date"]))
    bkey = base.assign(_d=pd.to_datetime(base["decision_date"]))
    detail: dict[str, Any] = {}
    for name, smp in samples.items():
        recs, n_match = [], 0
        for r in smp.itertuples():
            row = key[(key["_d"] == r.t) & (key["corp_code"] == r.corp_code)]
            bs = bkey[(bkey["_d"] == r.t) & (bkey["corp_code"] == r.corp_code)]
            n_i, sum_i = _independent_contracts(ev_full, r.corp_code, r.t)
            ttm = float(bs["rev_ttm"].iloc[0] * bs["a_t"].iloc[0])
            got_n = int(row["ct_n_4q"].iloc[0])
            got_ratio = row["ct_ratio_4q"].iloc[0]
            if n_i == 0:
                exp_ratio = 0.0
            elif sum_i > 0 and np.isfinite(ttm) and ttm > 0:
                exp_ratio = sum_i / ttm
            else:
                exp_ratio = float("nan")
            ok = got_n == n_i and (
                (pd.isna(got_ratio) and pd.isna(exp_ratio))
                or (
                    not pd.isna(got_ratio)
                    and not pd.isna(exp_ratio)
                    and abs(got_ratio - exp_ratio) <= 1e-9 * max(1.0, abs(exp_ratio))
                )
            )
            n_match += int(ok)
            recs.append(
                {
                    "rcept_no": r.rcept_no,
                    "corp_code": r.corp_code,
                    "decision_date": r.t.date().isoformat(),
                    "available_from": r.af.date().isoformat(),
                    "correction_or_cancel_date": None
                    if pd.isna(r.corr_dt)
                    else r.corr_dt.date().isoformat(),
                    "ct_n_4q": got_n,
                    "independent_n": n_i,
                    "match": bool(ok),
                }
            )
        detail[name] = {"n": int(len(smp)), "n_match": n_match, "rows": recs}
    ok = (
        sha_a == sha_b
        and not has_corr_b
        and not denied
        and all(d["n"] == d["n_match"] for d in detail.values())
        and all(d["n"] > 0 for d in detail.values())
    )
    return {
        "test": "correction_independence",
        "pass": bool(ok),
        "world_a_sha256": sha_a,
        "world_b_sha256": sha_b,
        "byte_identical": sha_a == sha_b,
        "world_b_has_correction_snapshot": has_corr_b,
        "denied_files_opened": denied,
        "files_read_world_b": files_b,
        "sample_seed": SAMPLE_SEED,
        "samples": detail,
    }


# ---------------------------------------------------------------------------
# Test 2
# ---------------------------------------------------------------------------


def check_guard(src: inp.Sources, base: pd.DataFrame, t: pd.Timestamp) -> dict[str, Any]:
    """Three attempts that must each raise ``PitViolation`` on real tables.

    (a) a business report row dated after ``t`` inside a document that is chosen at ``t``;
    (b) a contract row dated after ``t`` inside the window; (c) the date filter switched off.
    """
    t = pd.Timestamp(t)
    sub = base[pd.to_datetime(base["decision_date"]) == t]
    results: dict[str, Any] = {}

    def expect_violation(label: str, build: Callable[[], Any]) -> None:
        try:
            build()
            results[label] = {"raised": False}
        except pit.PitViolation as e:
            results[label] = {"raised": True, "message": str(e)[:160]}

    chosen = inp.InputBuilder(src).build_date(t, sub)
    rc = chosen.loc[chosen["ob_status"] == spec.STATUS_PRESENT, "doc_rcept_no"].iloc[0]

    src_a = copy.copy(src)
    rows = src.ob_rows.copy()
    rows.loc[rows["rcept_no"] == rc, "available_from"] = t + timedelta(days=1)
    src_a.ob_rows = rows
    expect_violation("future_report_row", lambda: inp.InputBuilder(src_a).build_date(t, sub))

    src_b = copy.copy(src)
    ev = src.events.copy()
    pos = ev.index[ev["available_from"] <= t][0]
    ev_future = ev.loc[[pos]].assign(available_from=t + timedelta(days=1))
    src_b.events = pd.concat([ev, ev_future], ignore_index=True)
    orig = pit.select_available
    try:
        pit.select_available = lambda f, tt, col="available_from": f  # filter off
        expect_violation("filter_off", lambda: inp.InputBuilder(src_b).build_date(t, sub))
    finally:
        pit.select_available = orig
    expect_violation(
        "future_row_passed_to_guard",
        lambda: pit.use(src_b.events, t, "contract_events"),
    )
    return {
        "test": "guard",
        "pass": all(v["raised"] for v in results.values()),
        "attempts": results,
    }


# ---------------------------------------------------------------------------
# Test 3
# ---------------------------------------------------------------------------


def later_snapshots(paths: A2Paths) -> list[str]:
    """Snapshot dates after the main one that hold the same input tables (event table + interp dir)."""
    out = []
    for p in sorted(paths.disclosure_root.glob("snapshot_date=*")):
        d = p.name.split("=", 1)[1]
        if (
            d > spec.DISCLOSURE_SNAPSHOT
            and (p / "kr_contract_event.parquet").is_file()
            and (p / "kr_bizrpt_section_index.parquet").is_file()
            and (p / f"interp={spec.INTERP_VERSION}").is_dir()
        ):
            out.append(d)
    return out


def check_snapshot_shift(
    paths: A2Paths,
    base: pd.DataFrame,
    sales: pd.DataFrame,
    dates: list[date],
    inputs_main: pd.DataFrame,
) -> dict[str, Any]:
    later = later_snapshots(paths)
    if not later:
        return {
            "test": "snapshot_shift",
            "pass": None,
            "result": "not_applicable",
            "reason": "no snapshot after 2026-10-28 holds kr_contract_event and the 1.1.1 interp tables",
        }
    shifted = A2Paths.resolve(
        {"STOCK_DATA_ROOT": str(paths.stock_data_root)},
        disclosure_root=paths.disclosure_root,
        snapshot=later[0],
    )
    frame, _ = build_all(shifted, base, sales, [d for d in dates if d <= spec.FORWARD_DATE])
    cols = list(inp.OUTPUT_COLUMNS)
    a = inputs_main[cols].sort_values(["decision_date", "ticker"]).reset_index(drop=True)
    b = frame[cols].sort_values(["decision_date", "ticker"]).reset_index(drop=True)
    same = a.equals(b)
    return {"test": "snapshot_shift", "pass": bool(same), "shifted_to": later[0]}


# ---------------------------------------------------------------------------
# Test 4
# ---------------------------------------------------------------------------


def total_item_gap(ob_rows: pd.DataFrame, docs: pd.DataFrame) -> dict[str, Any]:
    """Share of documents whose ``total`` value and item sum differ by more than 1 percent (record).

    Over documents with status ``ok`` that have both a ``total`` row with an amount (the last one,
    as the builder picks) and at least one item amount. The gap is ``|total - items| / |total|``.
    """
    ok_docs = set(docs.loc[docs["ob_doc"] == "ok", "rcept_no"])
    r = ob_rows[ob_rows["rcept_no"].isin(ok_docs)]
    tot = (
        r[(r["row_kind"] == "total") & r["backlog_amt_krw"].notna()]
        .sort_values(["rcept_no", "table_idx", "row_idx"], kind="mergesort")
        .drop_duplicates("rcept_no", keep="last")
        .set_index("rcept_no")["backlog_amt_krw"]
    )
    items = (
        r[(r["row_kind"] == "item") & r["backlog_amt_krw"].notna()]
        .groupby("rcept_no")["backlog_amt_krw"]
        .sum()
    )
    both = tot.index.intersection(items.index)
    t, i = tot.loc[both], items.loc[both]
    nz = t != 0
    gap = (t[nz] - i[nz]).abs() / t[nz].abs()
    n_gap = int((gap > spec.TOTAL_ITEM_GAP).sum())
    return {
        "test": "total_vs_item_sum",
        "pass": None,
        "record_only": True,
        "n_ok_docs": len(ok_docs),
        "n_docs_total_with_amount": int(len(tot)),
        "n_docs_with_both": int(len(both)),
        "n_gap_gt_1pct": n_gap,
        "share_gap_gt_1pct_of_both": (n_gap / len(gap)) if len(gap) else None,
        "n_docs_total_zero": int((~nz).sum()),
    }


def run_pit_check(
    paths: A2Paths,
    base: pd.DataFrame,
    sales: pd.DataFrame,
    dates: list[date],
    out_dir: Path,
    *,
    guard_date: date = spec.FORWARD_DATE,
) -> dict[str, Any]:
    """All four tests; the report is written once into ``out_dir``."""
    src = sources.load_disclosure_sources(paths, sales)
    frame, _ = inp.build_inputs(inp.InputBuilder(src), base, dates)  # guard active on every date
    results = {
        "t1_correction_independence": check_correction_independence(
            paths, base, sales, dates, out_dir / "t1_work", world_a=frame
        ),
        "t2_guard": check_guard(src, base, pd.Timestamp(guard_date)),
        "t3_snapshot_shift": check_snapshot_shift(paths, base, sales, dates, frame),
        "t4_total_item_gap": total_item_gap(src.ob_rows, src.docs),
    }
    verdict = (
        all(v["pass"] is not False for v in results.values())
        and results["t1_correction_independence"]["pass"]
        and results["t2_guard"]["pass"]
    )
    report = {
        "kind": "A2_PIT_CHECK",
        "pass_tests_1_2": bool(verdict),
        "tests": results,
        "n_dates_built_under_guard": int(frame["decision_date"].nunique()),
        "n_rows_built": int(len(frame)),
    }
    runmeta.write_json_once(out_dir / "pit_check.json", report)
    return report
