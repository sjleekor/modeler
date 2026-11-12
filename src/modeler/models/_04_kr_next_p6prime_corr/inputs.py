"""Input loaders. Every path is an argument; nothing is hard-coded and nothing runs at import."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import duckdb
import polars as pl

from modeler.models._03_kr_next import feature_set as fs
from modeler.models._03_kr_next import shadow as p6

LOOKBACK_DAYS = 450  # calendar days before the first R: 252 sessions + slack for the screen window


class InputError(RuntimeError):
    """An input does not have the shape the block needs."""


def load_sessions(path: str | Path) -> list[date]:
    """KOSPI sessions from a JSON list or a calendar manifest with a ``sessions`` key."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data["sessions"] if isinstance(data, dict) else data
    return sorted({date.fromisoformat(str(x)) for x in items})


# --------------------------------------------------------------------------- ledger
@dataclass(frozen=True)
class LedgerPoint:
    d: date
    r: date  # record ``t`` = the session before D
    predictions: pl.DataFrame  # ticker, market, rank, score, mcap_krx, tv20, ...
    g_target: dict[str, float]  # ledger basket.parquet (the P6′ judgement basket G)
    line: Mapping[str, object]


def read_ledger_points(
    out_root: str | Path, ledger: str | Path, sessions: Sequence[date] | None = None,
    *, verify: bool = True,
) -> list[LedgerPoint]:
    """Counting grid records of a shadow ledger, ascending by D.

    Reads ``record.json`` (``t``, ``is_grid_date``), ``predictions.parquet`` and ``basket.parquet``
    of each counting record that has a basket. With ``verify`` the hash chain is checked first
    (``shadow.verify_ledger``) and a broken ledger is refused. With ``sessions`` the record's ``t``
    must be the session before D.
    """
    root = Path(out_root)
    if verify:
        report = p6.verify_ledger(ledger, root)
        if not report["ok"]:
            raise InputError(f"ledger verification failed: {report['breaks'][:3]}")
    counting = p6.counting_records(p6.read_ledger(ledger))
    ordered = sorted(set(sessions)) if sessions is not None else None
    out: list[LedgerPoint] = []
    for d_s in sorted(counting):
        line = counting[d_s]
        if not line.get("has_basket"):
            continue
        d = date.fromisoformat(d_s)
        base = root / line["dir"]
        rec = json.loads((base / p6.FILE_RECORD).read_bytes())
        if not rec.get("is_grid_date"):
            continue
        r = date.fromisoformat(rec["t"])
        if ordered is not None and r != p6.previous_session(ordered, d):
            raise InputError(f"record D={d_s}: t={r} is not the session before D")
        pred = pl.read_parquet(base / p6.FILE_PREDICTIONS)
        basket = pl.read_parquet(base / p6.FILE_BASKET)
        g = dict(zip(basket["ticker"].to_list(), basket["target_weight"].to_list(), strict=True))
        out.append(LedgerPoint(d=d, r=r, predictions=pred, g_target=g, line=line))
    return out


# --------------------------------------------------------------------------- raw lake tables
def load_screen_inputs(
    *, ohlcv: str, mcap: str, filings: str, master: str, first_r: date, last_r: date,
) -> dict[str, pl.DataFrame]:
    """The four ``screen_kr`` tables, cut at ``last_r`` (nothing later is read into memory).

    ``ohlcv`` / ``mcap`` / ``filings`` / ``master`` are parquet paths or globs of one raw snapshot.
    """
    start = first_r - timedelta(days=LOOKBACK_DAYS)
    o = (pl.scan_parquet(ohlcv).select("trade_date", "ticker", "close", "volume")
         .filter((pl.col("trade_date") >= start) & (pl.col("trade_date") <= last_r)).collect())
    m = (pl.scan_parquet(mcap).select("trade_date", "ticker", "market_cap", "trading_value")
         .filter((pl.col("trade_date") >= start) & (pl.col("trade_date") <= last_r)).collect())
    f = (pl.scan_parquet(filings).select("ticker", "rcept_dt", "rcept_no", "report_nm")
         .filter(pl.col("rcept_dt") <= last_r).collect())
    ms = pl.read_parquet(master, columns=["ticker", "market", "name"])
    return {"ohlcv": o, "mcap": m, "filings": f, "master": ms}


def load_fin(path: str) -> pl.DataFrame:
    """The v4p mart (``fin_quarterly_metric_vintage_dlr_v4p``, stored under the P6 file name)."""
    cols = ["ticker", "metric_code", "fs_basis", "seq_key", "rcept_no", "metric_kind",
            "ttm_value", "standalone_value", "ttm_available_from", "available_from"]
    return pl.scan_parquet(path).select(cols).collect()


def load_kis(path: str | Path) -> pl.DataFrame:
    """The KIS status CSV export (``snapshot_date, ticker, ... run_id``); all columns as strings."""
    df = pl.read_csv(path, infer_schema=False)
    missing = [c for c in ("snapshot_date", "ticker", "mang_issu_cls_code", "mrkt_warn_cls_code",
                           "iscd_stat_cls_code") if c not in df.columns]
    if missing:
        raise InputError(f"KIS export lacks columns {missing}")
    return df.with_columns(pl.col("snapshot_date").str.to_date("%Y-%m-%d"))


def load_closes(
    ohlcv: str, tickers: Sequence[str], start: date, end: date
) -> pl.DataFrame:
    """``trade_date, ticker, close, is_halted`` in ``[start, end]`` — the forward job's definition
    (halted = open = high = low = 0; one row per date and ticker, ordered by market)."""
    con = duckdb.connect()
    return con.execute(
        """
        SELECT trade_date, ticker, CAST(close AS DOUBLE) AS close,
               (open = 0 AND high = 0 AND low = 0) AS is_halted
        FROM read_parquet(?)
        WHERE trade_date BETWEEN ? AND ? AND list_contains(?, ticker)
        QUALIFY ROW_NUMBER() OVER (PARTITION BY trade_date, ticker ORDER BY market) = 1
        """,
        [ohlcv, start, end, list(tickers)],
    ).pl()


def load_k200(index_daily: str, dates: Sequence[date]) -> dict[date, float]:
    """KOSPI 200 close on the given dates (two rows on a date is an error, as in the forward job)."""
    name = fs.FIXED_BENCHMARK[1]
    rows = duckdb.connect().execute(
        "SELECT bas_dd, CAST(close_idx AS DOUBLE) FROM read_parquet(?) "
        "WHERE idx_nm = ? AND list_contains(?, bas_dd) AND close_idx IS NOT NULL",
        [index_daily, name, list(dates)],
    ).fetchall()
    out: dict[date, float] = {}
    for d, c in rows:
        if d in out:
            raise InputError(f"{name} has two rows on {d}: the benchmark is ambiguous")
        out[d] = c
    return out
