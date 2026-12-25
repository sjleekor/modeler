"""Input loaders. Every path is an argument; nothing is hard-coded and nothing runs at import."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import duckdb
import polars as pl

from modeler.models._03_kr_next import dataset as ds
from modeler.models._03_kr_next import forward as fw
from modeler.models._03_kr_next import shadow as p6
from modeler.models._04_kr_next_p6prime_corr.manifest import sha256_file

FIN_VIEW = "fin_quarterly_metric_vintage_dlr"  # the P6′ panel's financial view (holds the v4p mart)
LOOKBACK_DAYS = 450  # calendar days before the first R: 252 sessions + slack for the screen window


class InputError(RuntimeError):
    """An input does not have the shape the block needs."""


def lake_sessions(con: duckdb.DuckDBPyConnection, views: ds.KrNextViews) -> list[date]:
    """KOSPI sessions of the evaluator's lake (the forward CLI's default calendar)."""
    return [r[0] for r in con.execute(
        f"SELECT DISTINCT trade_date FROM {views.daily_ohlcv} WHERE market = 'KOSPI' ORDER BY 1"
    ).fetchall()]


# --------------------------------------------------------------------------- ledger
@dataclass(frozen=True)
class LedgerPoint:
    d: date
    r: date  # record ``t`` = the session before D
    predictions: pl.DataFrame  # ticker, market, rank, score, mcap_krx, tv20, ...
    g_target: dict[str, float]  # ledger basket.parquet (the P6′ judgement basket G)
    line: Mapping[str, object]
    fin_sha256: str | None = None  # the financial mart D's record was scored from (``record.json``)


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
        view = ((rec.get("panel_manifest") or {}).get("derived_views") or {}).get(FIN_VIEW) or {}
        out.append(LedgerPoint(d=d, r=r, predictions=pred, g_target=g, line=line,
                               fin_sha256=view.get("sha256")))
    return out


# --------------------------------------------------------------------------- financial mart per point
@dataclass(frozen=True)
class FinSource:
    path: Path
    sha256: str
    rebuilt: bool  # True: not the mart D's record used, but one rebuilt from the check's snapshot
    reason: str  # "" or why the day's own mart could not be used


def resolve_fin(
    points: Sequence[LedgerPoint], daily_dir: str | Path, rebuilt: str | Path | None,
) -> dict[date, FinSource]:
    """The financial mart ④ is judged on, per grid point (correction block 2, K3).

    It is the file D's P6′ record was scored from, ``<daily_dir>/D-<D>/<FIN_VIEW>.parquet``, and its
    sha256 must equal the one in the hash-chained ``record.json``. A mart rebuilt later also holds
    statements collected after D but available (by filing date) before it, so ``rebuilt`` is only the
    fallback for a missing or different file, and such a point is marked. Without a fallback the
    calculation is refused.
    """
    out: dict[date, FinSource] = {}
    rebuilt_sha: str | None = None
    for p in points:
        path = Path(daily_dir) / f"D-{p.d.isoformat()}" / f"{FIN_VIEW}.parquet"
        if p.fin_sha256 is None:
            reason = "record_without_sha256"
        elif not path.is_file():
            reason = "file_missing"
        elif sha256_file(path) != p.fin_sha256:
            reason = "sha256_differs"
        else:
            out[p.d] = FinSource(path=path, sha256=p.fin_sha256, rebuilt=False, reason="")
            continue
        if rebuilt is None:
            raise InputError(f"D={p.d}: the financial mart of its record is not usable ({reason}: {path}) "
                             f"and no rebuilt one was given")
        rebuilt_sha = rebuilt_sha or sha256_file(rebuilt)
        out[p.d] = FinSource(path=Path(rebuilt), sha256=rebuilt_sha, rebuilt=True, reason=reason)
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


def compare_kis(new: pl.DataFrame, reference: pl.DataFrame) -> dict[str, object]:
    """Refuse unless ``new`` still holds the reference export unchanged (both from :func:`load_kis`).

    The KIS job upserts when a day is collected again, so past rows can change on the server. Rows
    of ``new`` up to the reference's last day are compared with it, row by row, on every column.
    """
    if new.columns != reference.columns:
        raise InputError(f"KIS export columns differ: {new.columns} vs {reference.columns}")
    last = reference["snapshot_date"].max()
    key = ["snapshot_date", "ticker"]
    a = new.filter(pl.col("snapshot_date") <= last).sort(key)
    b = reference.sort(key)
    if not a.equals(b, null_equal=True):
        days = sorted({str(x) for x in pl.concat(
            [a.join(b, on=b.columns, how="anti", nulls_equal=True)["snapshot_date"],
             b.join(a, on=b.columns, how="anti", nulls_equal=True)["snapshot_date"]]).to_list()})
        raise InputError(f"KIS rows up to {last} changed since the reference export "
                         f"({a.height} vs {b.height} rows; days {days[:5]})")
    return {"last_day": last, "n_rows": b.height, "equal": True}


# --------------------------------------------------------------------------- the evaluator's lake
def load_closes(
    con: duckdb.DuckDBPyConnection, views: ds.KrNextViews, tickers: Sequence[str],
    start: date, end: date,
) -> pl.DataFrame:
    """``trade_date, ticker, close, is_halted`` in ``[start, end]`` — the forward job's own query."""
    return fw._closes(con, views, start, end, tickers)


def load_k200(
    con: duckdb.DuckDBPyConnection, views: ds.KrNextViews, dates: Sequence[date]
) -> dict[date, float]:
    """KOSPI 200 close on the given dates — the forward job's own query (two rows = an error)."""
    return fw._k200(con, views, dates)


def load_untradable(
    con: duckdb.DuckDBPyConnection, views: ds.KrNextViews, r_of: Mapping[date, date],
) -> dict[date, set[str]]:
    """``D -> tickers`` whose c1 label kind at R is ``untradable`` (halt, no row or upper-limit lock
    at the D close), from the frozen label function. ``r_of`` = ``D -> R`` of the matured points.
    Only the kind column is kept."""
    kinds = fw.compute_labels(con, views, sorted(set(r_of.values()))).select(
        "trade_date", "ticker", fw.KIND).filter(pl.col(fw.KIND) == "untradable")
    by_r: dict[date, set[str]] = {}
    for r, t in kinds.select("trade_date", "ticker").iter_rows():
        by_r.setdefault(r, set()).add(t)
    return {d: by_r.get(r, set()) for d, r in r_of.items()}


def matured_dates(sessions: Sequence[date], grid: Iterable[date], data_date: date) -> list[date]:
    """Grid dates that are matured as of ``data_date``: one session after the next grid date."""
    ordered = list(grid)
    out = []
    for d, nxt in zip(ordered, ordered[1:], strict=False):
        m = fw.maturity(sessions, nxt)
        if m is not None and m <= data_date:
            out.append(d)
    return out
