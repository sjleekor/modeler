"""Orchestration: ledger -> U* -> baskets -> record-only evaluation.

:func:`compute_block1` takes in-memory frames (the tests feed it synthetic ones). :func:`main`
loads real inputs from paths given on the command line and writes ``block1_points.parquet``,
``block1_exclusions.parquet``, ``block1_summary.json`` and ``manifest.json`` into ``--out-dir``
(outside the modeler tree, e.g. under ``stock_data``). It is run once at the first P6′ check, not
before; the module is never run on real data during development.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from modeler.models._03_kr_next import evaluate as ev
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
    fin: pl.DataFrame, kis: pl.DataFrame | None, sessions: Sequence[date],
    closes: pl.DataFrame, k200: Mapping[date, float],
    untradable: Mapping[date, set[str]] | None = None, data_date: date | None = None,
) -> Block1Result:
    """Judge U*, build (b), (b′), (c) and evaluate them next to G for every ledger grid point."""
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
            filings=screen_inputs["filings"], master=screen_inputs["master"], fin=fin, kis=kis)
        ustar = uj.ustar.join(lp.predictions.select("ticker", "mcap_krx"), on="ticker", how="left")
        tg = baskets.build_all(prev_c, ustar)
        prev_c = tg["c"]  # the previous valid grid point's (c) target; a missing point keeps the older one
        tg["g"] = dict(lp.g_target)
        targets[lp.d] = tg
        point_inputs.append(cev.PointInput(d=lp.d, next_d=nxt[lp.d], targets=tg))
        excl_frames.append(uj.frame.with_columns(
            pl.lit(lp.d).alias("D"), pl.lit(lp.r).alias("R"),
            pl.col("reasons").list.join(",").alias("reasons")))
        info.append({"D": lp.d, "R": lp.r, **uj.counts, "kis_missing": uj.kis_missing,
                     "n_name_missing": len(uj.name_missing),
                     "size_market_cap_date": uj.screen_dates.get("size_market_cap_date")})
    rows = cev.evaluate_points(point_inputs, closes=closes, k200=k200, untradable=untradable,
                               data_date=data_date)
    return Block1Result(rows=rows, exclusions=pl.concat(excl_frames), point_info=info,
                        targets=targets, summary=cev.summarize(rows))


def _write(result: Block1Result, out_dir: Path, mf: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(result.rows, infer_schema_length=None).write_parquet(out_dir / "block1_points.parquet")
    result.exclusions.write_parquet(out_dir / "block1_exclusions.parquet")
    (out_dir / "block1_summary.json").write_text(
        json.dumps({"summary": result.summary, "points": result.point_info}, ensure_ascii=False,
                   indent=2, default=str), encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps(mf, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="p6prime_corr_block1", description=__doc__.split("\n")[0])
    for name in ("out-root", "ledger", "sessions", "raw-ohlcv", "raw-mcap", "raw-filings", "raw-master",
                 "fin-mart", "kis-csv", "index-daily", "out-dir"):
        p.add_argument(f"--{name}", required=True, type=str)
    p.add_argument("--no-verify", action="store_true", help="skip the ledger hash-chain check")
    a = p.parse_args(argv)
    sessions = inputs.load_sessions(a.sessions)
    lps = inputs.read_ledger_points(a.out_root, a.ledger, sessions, verify=not a.no_verify)
    scr = inputs.load_screen_inputs(ohlcv=a.raw_ohlcv, mcap=a.raw_mcap, filings=a.raw_filings,
                                    master=a.raw_master, first_r=lps[0].r, last_r=lps[-1].r)
    grid = ev.grid_dates(sessions, lps[0].d)
    tickers = sorted({t for lp in lps for t in lp.predictions["ticker"].to_list()}
                     | {t for lp in lps for t in lp.g_target})
    closes = inputs.load_closes(a.raw_ohlcv, tickers, lps[0].d, max(grid))
    k200 = inputs.load_k200(a.index_daily, grid)
    result = compute_block1(
        lps, screen_inputs=scr, fin=inputs.load_fin(a.fin_mart), kis=inputs.load_kis(a.kis_csv),
        sessions=sessions, closes=closes, k200=k200)
    mf = manifest.build_manifest(
        inputs={"ledger": a.ledger, "sessions": a.sessions, "raw_ohlcv": a.raw_ohlcv,
                "raw_mcap": a.raw_mcap, "raw_filings": a.raw_filings, "raw_master": a.raw_master,
                "fin_mart": a.fin_mart, "kis_csv": a.kis_csv, "index_daily": a.index_daily},
        points=result.point_info)
    _write(result, Path(a.out_dir), mf)
    print(json.dumps(result.summary, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
