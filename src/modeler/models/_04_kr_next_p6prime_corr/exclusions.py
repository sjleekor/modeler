"""Exclusion conditions ①-⑤ of the correction block, judged at R (the session before D).

①②③ reuse ``modeler.serving.screen.screen_kr`` (``screen-v1`` rules) through :func:`screen_at_r`:

* the cross-section is the P6′ candidate set of D (ranks inside it);
* ``screen.judgement_session`` is patched so size / liquidity are judged at R (the last
  ``daily_market_cap`` date on or before R), not at the month-first session;
* names are filled from ``stock_master`` (an empty name silently disables the SPAC / REIT rule).

④ profitability and ⑤ KIS status are implemented here. ④ is the rule of
``stock_data/kr/output/direction_review_20261112/measure_04_05.py`` (the test oracle).
Every reason is a flag; a ticker may carry several (counts overlap by design).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from typing import Any
from unittest import mock

import polars as pl

from modeler.models._03_kr_next.shadow_prepare import MIN_PRICE_TICKER_RATIO
from modeler.serving import screen

# ---------------------------------------------------------------- ①②③
KIND_REASONS = ("kind_preferred", "kind_spac", "kind_reit")  # ①
RISK_REASONS = ("delisting_filing", "long_halt", "close_below_1000", "mcap_below_20b", "short_history")  # ②
SIZE_REASONS = ("size_liquidity",)  # ③

# ---------------------------------------------------------------- ④
FIN_METRICS = ("operating_income", "controlling_net_income", "net_income", "total_equity")
FLOW_KINDS = ("direct_interim", "cumulative_reported")  # these use ttm_value / ttm_available_from
FIN_REASONS = ("fin_missing", "profit_missing", "equity_missing", "loss_and_equity_le0", "loss", "equity_le0")

# ---------------------------------------------------------------- ⑤
KIS_MANAGED = "Y"
KIS_HALT_CODE = "58"
KIS_WARN_CODES = ("02", "03")  # 투자주의 "01" is not excluded
KIS_MIN_ROW_RATIO = MIN_PRICE_TICKER_RATIO  # 0.97, supplement 1 (2026-12-20): the frozen value itself
KIS_REASONS = ("kis_managed", "kis_halt58", "kis_warn", "kis_no_row", "kis_halt_unknown")

ALL_REASONS = (*KIND_REASONS, *RISK_REASONS, *SIZE_REASONS, *FIN_REASONS, *KIS_REASONS)
GROUP_OF = {
    **dict.fromkeys(KIND_REASONS, "c1_kind"),
    **dict.fromkeys(RISK_REASONS, "c2_exit_risk"),
    **dict.fromkeys(SIZE_REASONS, "c3_size_liquidity"),
    **dict.fromkeys(FIN_REASONS, "c4_profitability"),
    **dict.fromkeys(KIS_REASONS, "c5_status"),
}
GROUPS = ("c1_kind", "c2_exit_risk", "c3_size_liquidity", "c4_profitability", "c5_status")


class ExclusionError(ValueError):
    """An input cannot be judged (machine reason in ``args[0]``)."""


def _clean(value: Any) -> Any:
    """Polars / CSV null forms -> ``None`` (NaN, empty and whitespace-only strings)."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return value


# =========================================================================== ①②③
@dataclass(frozen=True)
class ScreenAtR:
    reasons: dict[str, list[str]]  # ticker -> screen-v1 reason codes (①②③)
    dates: dict[str, Any]  # screen_kr's ``dates`` block (judgement_session = the size date used)
    size_market_cap_date: date
    name_missing: list[str]  # tickers judged without a name (SPAC / REIT rule could not fire)
    ranks: dict[str, tuple[int | None, int | None]]  # ticker -> (market-cap rank, trading-value rank)


def master_names(master: pl.DataFrame) -> tuple[dict[tuple[str, str], str], dict[str, str]]:
    """``(ticker, market) -> name`` and a ticker-only fallback (first non-empty name, sorted)."""
    by_key: dict[tuple[str, str], str] = {}
    by_ticker: dict[str, str] = {}
    for t, mk, nm in master.select("ticker", "market", "name").sort("ticker", "market").iter_rows():
        nm = _clean(nm)
        if nm is None:
            continue
        by_key.setdefault((t, mk), nm)
        by_ticker.setdefault(t, nm)
    return by_key, by_ticker


@contextmanager
def _judgement_pinned(day: date):
    """Make ``screen.judgement_session`` return ``day`` (size / liquidity are judged there)."""
    with mock.patch.object(screen, "judgement_session", lambda sessions, asof: day):
        yield


def screen_at_r(
    candidates: pl.DataFrame, *, r: date, ohlcv: pl.DataFrame, mcap: pl.DataFrame,
    filings: pl.DataFrame, master: pl.DataFrame,
) -> ScreenAtR:
    """Conditions ①②③ for the candidates (``ticker, market, rank``) at R.

    Raises :class:`modeler.serving.screen.ScreenError` when R is not a price session, fewer than 252
    sessions exist, or no ``daily_market_cap`` row is on or before R. Data after R is dropped by
    ``screen_kr`` (and again here for the market-cap date).
    """
    by_key, by_ticker = master_names(master)
    rankings, missing = [], []
    for t, mk, rank in candidates.select("ticker", "market", "rank").sort("rank").iter_rows():
        name = by_key.get((t, mk)) or by_ticker.get(t)
        if name is None:
            missing.append(t)
        rankings.append({"symbol": t, "rank": int(rank), "market": mk, "name": name})
    mdates = mcap.filter(pl.col("trade_date") <= r)["trade_date"].unique().to_list()
    if not mdates:
        raise screen.ScreenError("market_cap_empty")
    size_date = max(mdates)  # the last daily_market_cap date on or before R (== R when present)
    with _judgement_pinned(size_date):
        block = screen.screen_kr(rankings, asof=r, ohlcv=ohlcv, mcap=mcap, filings=filings, master=master)
    if block["dates"]["size_market_cap_date"] != size_date.isoformat():  # guards the patch itself
        raise ExclusionError(f"size date {block['dates']['size_market_cap_date']} != {size_date}")
    rows = {row["symbol"]: row for row in block["rows"]}
    return ScreenAtR(
        reasons={t: list(row["reasons"]) for t, row in rows.items()},
        dates=block["dates"],
        size_market_cap_date=size_date,
        name_missing=missing,
        ranks={t: (row["values"]["market_cap_rank"], row["values"]["trading_value_rank"])
               for t, row in rows.items()},
    )


# =========================================================================== ④
@dataclass(frozen=True)
class Profitability:
    basis: str | None  # "CFS" | "OFS"
    profit: float | None
    profit_src: str  # operating_income | controlling_net_income | net_income | none
    equity: float | None
    reason: str  # "" when profit > 0 and equity > 0


def _profit_reason(profit: float | None, equity: float | None) -> str:
    if profit is None and equity is None:
        return "fin_missing"
    if profit is None:
        return "profit_missing"
    if equity is None:
        return "equity_missing"
    if profit <= 0 and equity <= 0:
        return "loss_and_equity_le0"
    if profit <= 0:
        return "loss"
    if equity <= 0:
        return "equity_le0"
    return ""


def profitability(fin: pl.DataFrame, tickers: Iterable[str], asof: date) -> dict[str, Profitability]:
    """④ as of R from the v4p mart ``fin_quarterly_metric_vintage_dlr_v4p``.

    Per (ticker, metric, fs_basis) take the latest-available point with availability <= ``asof``
    (flow metrics: ``ttm_value`` / ``ttm_available_from``; others: ``standalone_value`` /
    ``available_from``); ties on the availability date go to the largest ``seq_key``, then
    ``rcept_no``. One basis per ticker: CFS if ``net_income`` has a CFS value, else OFS (the other
    basis is not consulted, even when the chosen one lacks a metric). Profit = operating_income,
    else controlling_net_income, else net_income; equity = total_equity. Missing -> excluded.
    """
    tickers = list(dict.fromkeys(tickers))
    need = ("ticker", "metric_code", "fs_basis", "seq_key", "rcept_no", "metric_kind",
            "ttm_value", "standalone_value", "ttm_available_from", "available_from")
    flow = pl.col("metric_kind").is_in(list(FLOW_KINDS))
    pts = (
        fin.select(need)
        .filter(pl.col("metric_code").is_in(list(FIN_METRICS)) & pl.col("ticker").is_in(tickers))
        .select(
            "ticker", "metric_code", "fs_basis", "seq_key", "rcept_no",
            pl.when(flow).then(pl.col("ttm_value")).otherwise(pl.col("standalone_value"))
            .cast(pl.Float64).alias("v"),
            pl.when(flow).then(pl.col("ttm_available_from")).otherwise(pl.col("available_from")).alias("af"),
        )
        .filter(pl.col("af").is_not_null() & pl.col("v").is_not_null() & (pl.col("af") <= asof))
        .sort(["af", "seq_key", "rcept_no"], descending=True, nulls_last=True)
        .unique(subset=["ticker", "metric_code", "fs_basis"], keep="first", maintain_order=True)
    )
    # a NaN picked as the latest point counts as missing (no fallback to an older point), like the oracle
    val = {(t, m, b): (None if math.isnan(v) else v)
           for t, m, b, v in pts.select("ticker", "metric_code", "fs_basis", "v").iter_rows()}
    out: dict[str, Profitability] = {}
    for t in tickers:
        basis = "CFS" if val.get((t, "net_income", "CFS")) is not None else "OFS"
        got = {m: val.get((t, m, basis)) for m in FIN_METRICS}
        src = next((m for m in FIN_METRICS[:3] if got[m] is not None), "none")
        profit = got[src] if src != "none" else None
        equity = got["total_equity"]
        out[t] = Profitability(basis, profit, src, equity, _profit_reason(profit, equity))
    return out


# =========================================================================== ⑤
KIS_COLUMNS = ("snapshot_date", "ticker", "market", "mang_issu_cls_code", "temp_stop_yn",
               "mrkt_warn_cls_code", "invt_caful_yn", "short_over_yn", "sltr_yn",
               "iscd_stat_cls_code", "observed_at", "source", "run_id")


def kis_exclusions(kis_day: pl.DataFrame | None, tickers: Iterable[str]) -> tuple[dict[str, list[str]], bool]:
    """⑤ for one snapshot day. Returns ``(reasons by ticker, kis_missing)``.

    ``kis_day`` = rows of ``snapshot_date = R`` (``None`` or empty -> the whole day is missing: ⑤ is
    skipped, ``kis_missing = True``, no other day is borrowed). With rows present:
    managed ``mang_issu_cls_code == 'Y'`` -> ``kis_managed``; ``iscd_stat_cls_code == '58'`` ->
    ``kis_halt58``; ``mrkt_warn_cls_code`` 02/03 -> ``kis_warn``; no row for the ticker ->
    ``kis_no_row``; NULL ``iscd_stat_cls_code`` -> ``kis_halt_unknown`` (the halt check only).
    """
    tickers = list(dict.fromkeys(tickers))
    if kis_day is None or kis_day.height == 0:
        return {t: [] for t in tickers}, True
    rows: dict[str, Mapping[str, Any]] = {}
    ordered = kis_day.sort("observed_at") if "observed_at" in kis_day.columns else kis_day
    for row in ordered.iter_rows(named=True):  # a later observation of the same ticker wins
        rows[str(row["ticker"])] = row
    out: dict[str, list[str]] = {}
    for t in tickers:
        row = rows.get(t)
        if row is None:
            out[t] = ["kis_no_row"]
            continue
        hits = []
        if _clean(row.get("mang_issu_cls_code")) == KIS_MANAGED:
            hits.append("kis_managed")
        stat = _clean(row.get("iscd_stat_cls_code"))
        if stat is None:
            hits.append("kis_halt_unknown")
        elif str(stat).strip() == KIS_HALT_CODE:
            hits.append("kis_halt58")
        if _clean(row.get("mrkt_warn_cls_code")) in KIS_WARN_CODES:
            hits.append("kis_warn")
        out[t] = hits
    return out, False


@dataclass(frozen=True)
class KisDay:
    """Whether the KIS rows of R can be used (correction block 1, supplement 1)."""

    missing: bool  # True -> ⑤ is skipped at this point
    reason: str  # "" | "no_rows" | "partial_rows"
    n_rows: int  # rows of R
    ref_session: date | None  # nearest session before R that has rows
    ref_rows: int | None

    @property
    def ratio(self) -> float | None:
        return self.n_rows / self.ref_rows if self.ref_rows else None


def kis_day_state(kis: pl.DataFrame | None, r: date, sessions: Sequence[date]) -> KisDay:
    """Supplement 1: a day with fewer than 0.97x the rows of the session before it counts as missing.

    The comparison is the session before R; when that one has no rows, the nearest earlier session
    that has rows. Rows on days that are not sessions are never compared. With no earlier day to
    compare, a day that has rows is used as it is (cannot be judged partial).
    """
    if kis is None:
        return KisDay(True, "no_rows", 0, None, None)
    counts = dict(kis.group_by("snapshot_date").len().iter_rows())
    n = int(counts.get(r, 0))
    ref = max((s for s in sessions if s < r and counts.get(s, 0) > 0), default=None)
    ref_rows = int(counts[ref]) if ref is not None else None
    if n == 0:
        return KisDay(True, "no_rows", 0, ref, ref_rows)
    if ref_rows is not None and n / ref_rows < KIS_MIN_ROW_RATIO:
        return KisDay(True, "partial_rows", n, ref, ref_rows)
    return KisDay(False, "", n, ref, ref_rows)


def read_kis_day(kis: pl.DataFrame, r: date) -> pl.DataFrame:
    """Rows of ``snapshot_date == R`` only (no other day is ever consulted)."""
    return kis.filter(pl.col("snapshot_date") == r)


# =========================================================================== U*
@dataclass
class UniverseJudgement:
    """Per-candidate flags for one grid date plus the counts the block asks to report."""

    d: date
    r: date
    frame: pl.DataFrame  # ticker, market, rank, reasons (list), c1..c5 (bool), in_ustar
    counts: dict[str, int] = field(default_factory=dict)
    kis_missing: bool = False
    kis_day: KisDay | None = None
    name_missing: list[str] = field(default_factory=list)
    screen_dates: dict[str, Any] = field(default_factory=dict)

    @property
    def ustar(self) -> pl.DataFrame:
        return self.frame.filter(pl.col("in_ustar")).sort("rank")


def judge_universe(
    pred: pl.DataFrame, *, d: date, r: date, ohlcv: pl.DataFrame, mcap: pl.DataFrame,
    filings: pl.DataFrame, master: pl.DataFrame, fin: pl.DataFrame, kis: pl.DataFrame | None,
    sessions: Sequence[date],
) -> UniverseJudgement:
    """U* of grid date ``d`` = the ledger candidates (``pred``) with none of ①-⑤ hit at ``r``.

    ``pred`` is the ledger's ``predictions.parquet`` (``ticker, market, rank`` at least). ``kis`` is
    the whole KIS export; statuses are read from ``snapshot_date == r`` only, and the row counts of
    earlier ``sessions`` decide whether that day is complete (:func:`kis_day_state`).
    """
    cand = pred.select("ticker", "market", "rank").sort("rank")
    tickers = cand["ticker"].to_list()
    scr = screen_at_r(cand, r=r, ohlcv=ohlcv, mcap=mcap, filings=filings, master=master)
    fin_j = profitability(fin, tickers, r)
    state = kis_day_state(kis, r, sessions)
    kis_day = None if kis is None or state.missing else read_kis_day(kis, r)
    kis_r, kis_missing = kis_exclusions(kis_day, tickers)
    rows = []
    for t, mk, rank in cand.iter_rows():
        reasons = [*scr.reasons.get(t, ["size_liquidity"]),
                   *([fin_j[t].reason] if fin_j[t].reason else []), *kis_r[t]]
        flags = {g: any(GROUP_OF[x] == g for x in reasons) for g in GROUPS}
        rows.append({"ticker": t, "market": mk, "rank": int(rank), "reasons": reasons, **flags,
                     "fin_basis": fin_j[t].basis, "fin_profit": fin_j[t].profit,
                     "fin_equity": fin_j[t].equity, "in_ustar": not reasons})
    frame = pl.DataFrame(rows, schema_overrides={"rank": pl.Int64, "fin_profit": pl.Float64,
                                                 "fin_equity": pl.Float64})
    counts = {"n_candidates": frame.height, "n_ustar": int(frame["in_ustar"].sum())}
    for g in GROUPS:
        counts[g] = int(frame[g].sum())
    for reason in ALL_REASONS:
        counts[f"reason_{reason}"] = sum(1 for rs in frame["reasons"].to_list() if reason in rs)
    return UniverseJudgement(d=d, r=r, frame=frame, counts=counts, kis_missing=kis_missing, kis_day=state,
                             name_missing=scr.name_missing, screen_dates=scr.dates)


def reasons_of(frame: pl.DataFrame, ticker: str) -> Sequence[str]:
    return frame.filter(pl.col("ticker") == ticker)["reasons"].item()
