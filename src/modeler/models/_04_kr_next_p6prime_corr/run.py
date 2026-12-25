"""Orchestration: ledger -> U* -> baskets -> record-only evaluation.

:func:`compute_block1` takes in-memory frames (the tests feed it synthetic ones). :func:`main`
loads real inputs from paths given on the command line and writes ``block1_points.parquet``,
``block1_exclusions.parquet``, ``block1_targets.parquet``, ``block1_summary.json`` and
``manifest.json`` into ``--out-dir`` (outside the modeler tree, e.g. under ``stock_data``; an
existing non-empty folder is refused).

④ is judged per grid point on the financial mart that D's own P6′ record was scored from
(``--fin-daily-dir``, checked against the ledger's sha256; correction block 2, K3).
``--p6prime-views`` is only the fallback for a point whose file is missing or differs, and marks it
``fin_rebuilt``. The U* and baskets written here are the official ones of their points.

It runs after the official P6′ evaluation and only then: ``--official-points`` is required, the G
basket is recomputed from the same DuckDB lake and must equal the official points, otherwise
nothing is written. Prices, K200, sessions and the entry rule all come from that lake with the
forward job's own functions. The real ledger is never used before the first P6′ check.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from modeler.models._03_kr_next import dataset as ds
from modeler.models._03_kr_next import evaluate as ev
from modeler.models._03_kr_next import forward as fw
from modeler.models._03_kr_next import shadow as sh
from modeler.models._04_kr_next_p6prime import inputs as p6p_inputs
from modeler.models._04_kr_next_p6prime import tags
from modeler.models._04_kr_next_p6prime_corr import baskets, exclusions, inputs, manifest
from modeler.models._04_kr_next_p6prime_corr import evaluate as cev


@dataclass
class Block1Result:
    rows: list[dict[str, Any]]  # one per grid point (evaluate.evaluate_points)
    exclusions: pl.DataFrame  # D, R + per-candidate flags
    point_info: list[dict[str, Any]]  # D, R, counts, kis_missing, name_missing, screen dates
    targets: dict[date, dict[str, dict[str, float]]]
    summary: dict[str, Any]


def compute_block1(
    ledger_points: Sequence[inputs.LedgerPoint], *, screen_inputs: Mapping[str, pl.DataFrame],
    fin_for: Callable[[inputs.LedgerPoint], pl.DataFrame], kis: pl.DataFrame | None, sessions: Sequence[date],
    closes: pl.DataFrame, k200: Mapping[date, float],
    untradable: Mapping[date, set[str]] | None = None, data_date: date | None = None,
) -> Block1Result:
    """Judge U*, build (b), (b′), (c) and evaluate them next to G for every ledger grid point.

    ``fin_for`` gives the financial mart of one point (called once per point, in D order).
    """
    pts = sorted(ledger_points, key=lambda p: p.d)
    if not pts:
        raise inputs.InputError("no grid records")
    grid = ev.grid_dates(sessions, pts[0].d)
    nxt = {d: (grid[i + 1] if i + 1 < len(grid) else None) for i, d in enumerate(grid)}
    prev_c: dict[str, float] | None = None
    excl_frames, info, targets, point_inputs = [], [], {}, []
    for lp in pts:
        if lp.d not in nxt:
            raise inputs.InputError(f"D={lp.d} is not on the grid of D0={pts[0].d}")
        uj = exclusions.judge_universe(
            lp.predictions, d=lp.d, r=lp.r, ohlcv=screen_inputs["ohlcv"], mcap=screen_inputs["mcap"],
            filings=screen_inputs["filings"], master=screen_inputs["master"], fin=fin_for(lp), kis=kis,
            sessions=sessions)
        ustar = uj.ustar.join(lp.predictions.select("ticker", "mcap_krx"), on="ticker", how="left")
        tg = baskets.build_all(prev_c, ustar)
        prev_c = tg["c"]  # the previous valid grid point's (c) target; a missing point keeps the older one
        tg["g"] = dict(lp.g_target)
        targets[lp.d] = tg
        point_inputs.append(cev.PointInput(d=lp.d, next_d=nxt[lp.d], targets=tg))
        excl_frames.append(uj.frame.with_columns(
            pl.lit(lp.d).alias("D"), pl.lit(lp.r).alias("R"),
            pl.col("reasons").list.join(",").alias("reasons")))
        assert uj.kis_day is not None
        info.append({"D": lp.d, "R": lp.r, **uj.counts, "kis_missing": uj.kis_missing,
                     "kis_missing_reason": uj.kis_day.reason, "kis_rows": uj.kis_day.n_rows,
                     "kis_ref_session": uj.kis_day.ref_session, "kis_ref_rows": uj.kis_day.ref_rows,
                     "name_missing": uj.name_missing,
                     "size_market_cap_date": uj.screen_dates.get("size_market_cap_date")})
    rows = cev.evaluate_points(point_inputs, closes=closes, k200=k200, sessions=sessions,
                               untradable=untradable,
                               data_date=data_date)
    return Block1Result(rows=rows, exclusions=pl.concat(excl_frames), point_info=info,
                        targets=targets, summary=cev.summarize(rows))


def targets_frame(targets: Mapping[date, Mapping[str, Mapping[str, float]]]) -> pl.DataFrame:
    """Every basket of every point, long: ``D, basket, ticker, weight`` (an empty basket has no row)."""
    rows = [(d, name, t, float(w)) for d, tg in sorted(targets.items())
            for name, basket in sorted(tg.items()) for t, w in sorted(basket.items())]
    return pl.DataFrame(rows, orient="row", schema={
        "D": pl.Date, "basket": pl.String, "ticker": pl.String, "weight": pl.Float64})


def _write(result: Block1Result, out_dir: Path, mf: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(result.rows, infer_schema_length=None).write_parquet(out_dir / "block1_points.parquet")
    result.exclusions.write_parquet(out_dir / "block1_exclusions.parquet")
    targets_frame(result.targets).write_parquet(out_dir / "block1_targets.parquet")
    (out_dir / "block1_summary.json").write_text(
        json.dumps({"summary": result.summary, "points": result.point_info}, ensure_ascii=False,
                   indent=2, default=str), encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps(mf, ensure_ascii=False, indent=2), encoding="utf-8")


def _snapshot(path: str | Path) -> tuple[str, str]:
    p = Path(path)
    return p.parent.name, p.name


def check_free(out_dir: str | Path) -> Path:
    out = Path(out_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise inputs.InputError(f"{out} is not empty: this calculation is written once")
    return out


def run_block1(a: argparse.Namespace) -> dict[str, Any]:
    """Load, guard, compute, reconcile with the official G points, then write. Returns the summary."""
    out_dir = check_free(a.out_dir)
    # --- guards that need no price
    if not Path(a.official_points).is_file():
        raise inputs.InputError(f"no official points at {a.official_points}: run the P6′ check first")
    ledger = a.ledger or Path(a.out_root) / "ledger.jsonl"
    bundle_manifest = fw.read_bundle_manifest(a.bundle, a.freeze_info)
    with tags.p6_forward_with_p6prime_tag():
        fw.require_forward_only(sh.read_ledger(ledger), bundle_manifest, a.out_root)
    fin_rebuilt: Path | None = None
    if a.p6prime_views is not None:
        view_manifest = p6p_inputs.load_p6prime_manifest(a.p6prime_views)  # refuses the P6 view folder
        snapshot = _snapshot(a.raw_root)
        if (view_manifest["raw_snapshot"], view_manifest["raw_source"]) != snapshot:
            raise inputs.InputError(f"P6′ views are of {view_manifest['raw_snapshot']}/"
                                    f"{view_manifest['raw_source']}, raw root is {'/'.join(snapshot)}")
        fin_rebuilt = Path(a.p6prime_views) / f"{p6p_inputs.FIN_FILE}.parquet"
    kis = inputs.load_kis(a.kis_csv)
    kis_check = inputs.compare_kis(kis, inputs.load_kis(a.kis_reference))

    views = ds.KrNextViews()
    con = duckdb.connect(str(a.lake), read_only=True)
    try:
        sessions = inputs.lake_sessions(con, views)
        data_date = fw.lake_last_date(con, views)
        lps = [p for p in inputs.read_ledger_points(a.out_root, ledger, sessions) if p.d <= data_date]
        if not lps:
            raise inputs.InputError("no grid records")
        fin_src = inputs.resolve_fin(lps, a.fin_daily_dir, fin_rebuilt)
        grid = [d for d in ev.grid_dates(sessions, lps[0].d) if d <= data_date]
        tickers = sorted({t for lp in lps for t in lp.predictions["ticker"].to_list()}
                         | {t for lp in lps for t in lp.g_target})
        closes = inputs.load_closes(con, views, tickers, lps[0].d, data_date)
        k200 = inputs.load_k200(con, views, grid)
        done = set(inputs.matured_dates(sessions, grid, data_date))
        untradable = inputs.load_untradable(con, views, {p.d: p.r for p in lps if p.d in done})
    finally:
        con.close()

    raw = {t: str(Path(a.raw_root) / t / "**" / "*.parquet")
           for t in ("daily_ohlcv", "daily_market_cap", "dart_filing_receipt_raw", "stock_master")}
    scr = inputs.load_screen_inputs(
        ohlcv=raw["daily_ohlcv"], mcap=raw["daily_market_cap"], filings=raw["dart_filing_receipt_raw"],
        master=raw["stock_master"], first_r=lps[0].r, last_r=lps[-1].r)
    result = compute_block1(
        lps, screen_inputs=scr, fin_for=lambda p: inputs.load_fin(str(fin_src[p.d].path)), kis=kis, sessions=sessions,
        closes=closes, k200=k200, untradable=untradable, data_date=data_date)
    for info in result.point_info:
        src = fin_src[info["D"]]
        info |= {"fin_rebuilt": src.rebuilt, "fin_rebuilt_reason": src.reason, "fin_sha256": src.sha256}
    reconciled = cev.reconcile_g(result.rows, fw.read_points(Path(a.official_points)))

    mf = manifest.build_manifest(
        inputs={"ledger": ledger, "lake": a.lake, "official_points": a.official_points,
                "bundle_manifest": Path(a.bundle) / "manifest.json", "freeze_info": a.freeze_info,
                **{f"fin_mart_{d.isoformat()}": s.path for d, s in fin_src.items()}, "kis_csv": a.kis_csv, "kis_reference": a.kis_reference,
                **{f"raw_{t}": Path(a.raw_root) / t for t in raw}},
        points=result.point_info)
    mf |= {"data_date": data_date.isoformat(), "g_reconciled": reconciled,
           "kis_reference_check": {k: str(v) if isinstance(v, date) else v for k, v in kis_check.items()},
           "n_untradable": {d.isoformat(): len(x) for d, x in sorted(untradable.items())}}
    _write(result, out_dir, mf)
    return {"summary": result.summary, "g_reconciled": reconciled, "points": [
        {k: p[k] for k in ("D", "R", "n_candidates", *exclusions.GROUPS, "n_ustar", "kis_missing",
                           "kis_missing_reason", "kis_rows", "kis_ref_rows", "fin_rebuilt",
                           "fin_rebuilt_reason")}
        for p in result.point_info]}


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="p6prime_corr_block1", description=__doc__.split("\n")[0])
    for name, text in {
        "out-root": "P6′ shadow records folder", "bundle": "P6′ bundle folder",
        "freeze-info": "P6′ freeze_info.json", "lake": "the DuckDB file the P6′ check used",
        "official-points": "points.parquet of that check", "raw-root": ".../snapshot_date=<d>/source=<s>",
        "fin-daily-dir": "copy of the P6′ shadow views: D-<D>/fin_quarterly_metric_vintage_dlr.parquet",
        "kis-csv": "KIS status export", "kis-reference": "the 2026-11-12 KIS export",
        "out-dir": "new output folder",
    }.items():
        p.add_argument(f"--{name}", required=True, help=text)
    p.add_argument("--p6prime-views", default=None,
                   help="fallback for ④: P6′ view folder built from the raw root's snapshot")
    p.add_argument("--ledger", default=None, help="default: <out-root>/ledger.jsonl")
    a = p.parse_args(argv)
    try:
        res = run_block1(a)
    except (inputs.InputError, cev.ReconcileError, exclusions.ExclusionError, exclusions.screen.ScreenError,
            p6p_inputs.InputsRefused, fw.ForwardError, sh.ShadowError, ValueError, OSError,
            duckdb.Error, pl.exceptions.PolarsError) as exc:
        print(f"p6prime_corr_block1 failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
