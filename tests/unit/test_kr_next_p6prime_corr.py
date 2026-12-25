"""P6′ correction block 1 (record-only control baskets): synthetic inputs only, no lake, no ledger.

Spec: my/milestones/kr/modeling/plan/20261102_p6prime_prereg/02_bundle_record.md "정정 블록 1" and "정정 블록 2" (K3: ④ on the
financial mart each day's record was scored from).
Oracle for ④: stock_data/kr/output/direction_review_20261112/measure_04_05.py (rule re-implemented
in ``oracle_fin`` below on an in-memory mart).
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd
import polars as pl
import pytest

from modeler.models._03_kr_next import dataset as ds
from modeler.models._03_kr_next import evaluate as ev
from modeler.models._04_kr_next_p6prime_corr import baskets, exclusions, inputs, manifest, run
from modeler.models._04_kr_next_p6prime_corr import evaluate as cev
from modeler.serving import screen

R = date(2026, 11, 12)  # a Thursday; the month-first session of November is 2026-11-02


# --------------------------------------------------------------------------- synthetic lake
def weekdays(last: date, n: int) -> list[date]:
    days, d = [], last
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d -= timedelta(days=1)
    return sorted(days)


def world(last: date, tested: dict[str, dict], n_sessions: int = 300):
    """1,001 filler stocks every session (so each day is a session) plus the tested stocks.

    ``tested[ticker]`` may hold ``cap`` (const), ``cap_fn(date)``, ``tv`` (trading value).
    """
    sessions = weekdays(last, n_sessions)
    fill = [f"9{i:04d}0" for i in range(1001)]
    base = pl.DataFrame({"trade_date": sessions}).join(pl.DataFrame({"ticker": fill}), how="cross")
    o = [base.with_columns(pl.lit(5000, dtype=pl.Int64).alias("close"), pl.lit(100, dtype=pl.Int64).alias("volume"))]
    m = [base.with_columns(pl.lit(10_000_000_000, dtype=pl.Int64).alias("market_cap"), pl.lit(1, dtype=pl.Int64).alias("trading_value"))]
    orows, mrows = [], []
    for t, spec in tested.items():
        for d in sessions:
            orows.append((d, t, 5000, 1000))
            cap = spec["cap_fn"](d) if "cap_fn" in spec else spec.get("cap", 100_000_000_000)
            mrows.append((d, t, cap, spec.get("tv", 1_000_000_000)))
    o.append(pl.DataFrame(orows, schema=["trade_date", "ticker", "close", "volume"], orient="row"))
    m.append(pl.DataFrame(mrows, schema=["trade_date", "ticker", "market_cap", "trading_value"],
                          orient="row"))
    ohlcv = pl.concat([x.select("trade_date", "ticker", "close", "volume") for x in o])
    mcap = pl.concat([x.select("trade_date", "ticker", "market_cap", "trading_value") for x in m])
    return sessions, ohlcv, mcap


EMPTY_FILINGS = pl.DataFrame(schema={"ticker": pl.String, "rcept_dt": pl.Date, "rcept_no": pl.String,
                                     "report_nm": pl.String})


def cands(tickers: list[str], market: str = "KOSPI") -> pl.DataFrame:
    return pl.DataFrame({"ticker": tickers, "market": market, "rank": list(range(1, len(tickers) + 1))},
                        schema_overrides={"rank": pl.Int64})


def master(names: dict[str, str | None], market: str = "KOSPI") -> pl.DataFrame:
    return pl.DataFrame({"ticker": list(names), "market": market, "name": list(names.values())},
                        schema_overrides={"name": pl.String})


# --------------------------------------------------------------------------- ①②③ wrapper
def test_wrapper_pins_judgement_to_r_not_month_first(monkeypatch: pytest.MonkeyPatch) -> None:
    switch = weekdays(R, 3)[0]  # from this session T2 is the biggest, T1 was before
    spec = {
        "000010": {"cap_fn": lambda d: 100_000_000_000 if d >= switch else 500_000_000_000},
        "000020": {"cap_fn": lambda d: 900_000_000_000 if d >= switch else 100_000_000_000},
    }
    sessions, ohlcv, mcap = world(R, spec)
    monkeypatch.setattr(screen, "KR_SIZE_RANK", 1)
    rankings = [{"rank": 1, "symbol": "000010", "market": "KOSPI", "name": "가"},
                {"rank": 2, "symbol": "000020", "market": "KOSPI", "name": "나"}]
    raw = screen.screen_kr(rankings, asof=R, ohlcv=ohlcv, mcap=mcap, filings=EMPTY_FILINGS)
    assert raw["dates"]["judgement_session"] == "2026-11-02"  # unwrapped: month-first
    by = {r["symbol"]: r["reasons"] for r in raw["rows"]}
    assert by == {"000010": [], "000020": ["size_liquidity"]}

    got = exclusions.screen_at_r(cands(["000010", "000020"]), r=R, ohlcv=ohlcv, mcap=mcap,
                                 filings=EMPTY_FILINGS, master=master({"000010": "가", "000020": "나"}))
    assert got.reasons == {"000010": ["size_liquidity"], "000020": []}  # pinned: R decides
    assert got.dates["size_market_cap_date"] == R.isoformat()
    assert got.ranks["000020"][0] == 1
    # the patch is undone afterwards
    again = screen.screen_kr(rankings, asof=R, ohlcv=ohlcv, mcap=mcap, filings=EMPTY_FILINGS)
    assert again["dates"]["judgement_session"] == "2026-11-02"


def test_wrapper_uses_last_market_cap_date_on_or_before_r() -> None:
    sessions, ohlcv, mcap = world(R, {"000010": {}})
    mcap = mcap.filter(pl.col("trade_date") < R)  # R's market-cap row is missing
    got = exclusions.screen_at_r(cands(["000010"]), r=R, ohlcv=ohlcv, mcap=mcap,
                                 filings=EMPTY_FILINGS, master=master({"000010": "가"}))
    last = max(mcap["trade_date"])
    assert got.size_market_cap_date == last  # not the month-first session (11-02)
    assert got.dates["size_market_cap_date"] == last.isoformat()


def test_names_from_stock_master_make_spac_and_reit_rules_fire() -> None:
    sessions, ohlcv, mcap = world(R, {"000010": {}, "000020": {}, "000030": {}, "000040": {}})
    cs = cands(["000010", "000020", "000030", "000040"])
    ms = master({"000010": "제1호스팩", "000020": "한국리츠", "000030": None, "000040": "정상회사"})
    got = exclusions.screen_at_r(cs, r=R, ohlcv=ohlcv, mcap=mcap, filings=EMPTY_FILINGS, master=ms)
    assert got.reasons["000010"] == ["kind_spac"]
    assert got.reasons["000020"] == ["kind_reit"]
    assert got.reasons["000030"] == [] and got.reasons["000040"] == []
    assert got.name_missing == ["000030"]  # reported: this ticker could not be judged on its name
    # without stock_master names the rule is silently off; the wrapper at least reports every ticker
    blind = exclusions.screen_at_r(cs, r=R, ohlcv=ohlcv, mcap=mcap, filings=EMPTY_FILINGS,
                                   master=master({}, "KOSPI"))
    assert blind.reasons["000010"] == [] and len(blind.name_missing) == 4
    # a ticker-only name is used when the market label differs
    alt = exclusions.screen_at_r(cs, r=R, ohlcv=ohlcv, mcap=mcap, filings=EMPTY_FILINGS,
                                 master=master({"000010": "제1호스팩"}, "KOSDAQ"))
    assert alt.reasons["000010"] == ["kind_spac"]


def test_wrapper_refuses_r_that_is_not_a_session() -> None:
    sessions, ohlcv, mcap = world(R, {"000010": {}})
    with pytest.raises(screen.ScreenError, match="asof_not_a_session"):
        exclusions.screen_at_r(cands(["000010"]), r=R + timedelta(days=2), ohlcv=ohlcv, mcap=mcap,
                               filings=EMPTY_FILINGS, master=master({"000010": "가"}))


# --------------------------------------------------------------------------- ④ vs the oracle
FIN_COLS = ["ticker", "metric_code", "fs_basis", "seq_key", "rcept_no", "metric_kind",
            "ttm_value", "standalone_value", "ttm_available_from", "available_from"]


def fin_rows(rows: list[tuple]) -> pl.DataFrame:
    """(ticker, metric, basis, seq, value, af) -> mart rows; flows are TTM, total_equity is a point."""
    data = []
    for t, m, b, seq, v, af in rows:
        flow = m != "total_equity"
        data.append((t, m, b, seq, f"R{seq}{t}{af}", "direct_interim" if flow else "instant",
                     v if flow else None, None if flow else v, af if flow else None, None if flow else af))
    return pl.DataFrame(data, schema=FIN_COLS, orient="row",
                        schema_overrides={"ttm_value": pl.Float64, "standalone_value": pl.Float64})


def oracle_fin(fin: pl.DataFrame, tickers: list[str], d: date) -> dict[str, dict]:
    """measure_04_05.py's rule (SQL pick + pandas pivot), on an in-memory mart."""
    fin_pdf = fin.to_pandas()
    con = duckdb.connect()
    con.register("u", pd.DataFrame({"ticker": tickers}))
    con.register("fin_t", fin_pdf)
    got = con.sql(f"""
    WITH pts AS (
      SELECT ticker, metric_code, fs_basis, seq_key, rcept_no,
             CASE WHEN metric_kind IN ('direct_interim','cumulative_reported') THEN ttm_value
                  ELSE standalone_value END AS v,
             CASE WHEN metric_kind IN ('direct_interim','cumulative_reported') THEN ttm_available_from
                  ELSE available_from END AS af
      FROM fin_t
      WHERE metric_code IN ('operating_income','controlling_net_income','net_income','total_equity')
        AND ticker IN (SELECT ticker FROM u)
    ), ok AS (
      SELECT * FROM pts WHERE af IS NOT NULL AND v IS NOT NULL AND af <= DATE '{d}'
    ), pick AS (
      SELECT *, ROW_NUMBER() OVER (PARTITION BY ticker, metric_code, fs_basis
                                   ORDER BY af DESC, seq_key DESC, rcept_no DESC) rk
      FROM ok
    )
    SELECT ticker, metric_code, fs_basis, CAST(v AS DOUBLE) v FROM pick WHERE rk = 1
    """).df()
    wide = got.pivot_table(index="ticker", columns=["metric_code", "fs_basis"], values="v", aggfunc="first")
    wide.columns = [f"{m}_{b.lower()}" for m, b in wide.columns]
    wide = wide.reindex(tickers)

    def g(col):
        return wide[col] if col in wide else pd.Series(index=wide.index, dtype=float)

    basis_cfs = g("net_income_cfs").notna()
    pick = lambda m: g(f"{m}_cfs").where(basis_cfs, g(f"{m}_ofs"))  # noqa: E731
    oi, cni, ni, eq = pick("operating_income"), pick("controlling_net_income"), pick("net_income"), \
        pick("total_equity")
    profit = oi.fillna(cni).fillna(ni)
    out = {}
    for t in tickers:
        p, e = profit[t], eq[t]
        if pd.isna(p) and pd.isna(e):
            reason = "fin_missing"
        elif pd.isna(p):
            reason = "profit_missing"
        elif pd.isna(e):
            reason = "equity_missing"
        elif p <= 0 and e <= 0:
            reason = "loss_and_equity_le0"
        elif p <= 0:
            reason = "loss"
        elif e <= 0:
            reason = "equity_le0"
        else:
            reason = ""
        out[t] = {"basis": "CFS" if basis_cfs[t] else "OFS", "profit": None if pd.isna(p) else float(p),
                  "equity": None if pd.isna(e) else float(e), "reason": reason}
    return out


def synthetic_mart() -> tuple[pl.DataFrame, list[str]]:
    d = date
    rows = [
        # A: CFS basis (net_income CFS present): CFS op +10 wins over OFS op -5
        ("A", "net_income", "CFS", 1, 3.0, d(2026, 8, 14)), ("A", "operating_income", "CFS", 1, 10.0, d(2026, 8, 14)),
        ("A", "operating_income", "OFS", 1, -5.0, d(2026, 8, 14)), ("A", "total_equity", "CFS", 1, 100.0, d(2026, 8, 14)),
        # B: OFS only
        ("B", "operating_income", "OFS", 1, 5.0, d(2026, 8, 14)), ("B", "total_equity", "OFS", 1, 50.0, d(2026, 8, 14)),
        # C: CFS net_income only available after R -> OFS basis
        ("C", "net_income", "CFS", 1, 3.0, d(2026, 11, 13)), ("C", "operating_income", "CFS", 1, -9.0, d(2026, 8, 14)),
        ("C", "operating_income", "OFS", 1, 4.0, d(2026, 8, 14)), ("C", "total_equity", "OFS", 1, 40.0, d(2026, 8, 14)),
        # D: same availability day, two quarters -> largest seq_key
        ("D", "operating_income", "OFS", 1, -3.0, d(2026, 8, 14)), ("D", "operating_income", "OFS", 2, 4.0, d(2026, 8, 14)),
        ("D", "total_equity", "OFS", 2, 9.0, d(2026, 8, 14)), ("D", "total_equity", "OFS", 1, -9.0, d(2026, 8, 14)),
        # E: later availability beats a larger seq_key
        ("E", "operating_income", "OFS", 3, -1.0, d(2026, 8, 1)), ("E", "operating_income", "OFS", 2, 7.0, d(2026, 11, 10)),
        ("E", "total_equity", "OFS", 2, 8.0, d(2026, 8, 1)),
        # F: operating_income missing -> controlling_net_income
        ("F", "controlling_net_income", "OFS", 1, 9.0, d(2026, 8, 14)), ("F", "total_equity", "OFS", 1, 5.0, d(2026, 8, 14)),
        # G: equity <= 0 (full capital impairment) with profit > 0
        ("G", "operating_income", "OFS", 1, 3.0, d(2026, 8, 14)), ("G", "total_equity", "OFS", 1, -1.0, d(2026, 8, 14)),
        # J: a newer value that becomes available after R is ignored
        ("J", "operating_income", "OFS", 1, 2.0, d(2026, 8, 14)), ("J", "operating_income", "OFS", 2, -50.0, d(2026, 11, 13)),
        ("J", "total_equity", "OFS", 1, 2.0, d(2026, 8, 14)), ("J", "total_equity", "OFS", 2, -2.0, d(2026, 11, 13)),
        # K: profit exactly 0 -> excluded; L: loss and equity <= 0
        ("K", "operating_income", "OFS", 1, 0.0, d(2026, 8, 14)), ("K", "total_equity", "OFS", 1, 5.0, d(2026, 8, 14)),
        ("L", "operating_income", "OFS", 1, -1.0, d(2026, 8, 14)), ("L", "total_equity", "OFS", 1, -1.0, d(2026, 8, 14)),
        # M: CFS basis chosen but total_equity only in OFS -> equity_missing (no cross-basis fallback)
        ("M", "net_income", "CFS", 1, 1.0, d(2026, 8, 14)), ("M", "operating_income", "CFS", 1, 1.0, d(2026, 8, 14)),
        ("M", "total_equity", "OFS", 1, 10.0, d(2026, 8, 14)),
        # N: equity only -> profit_missing
        ("N", "total_equity", "OFS", 1, 10.0, d(2026, 8, 14)),
    ]
    return fin_rows(rows), list("ABCDEFGHJKLMN")  # H: no rows at all -> fin_missing


def test_profitability_matches_oracle_and_expected_reasons() -> None:
    fin, tickers = synthetic_mart()
    got = exclusions.profitability(fin, tickers, R)
    want = oracle_fin(fin, tickers, R)
    for t in tickers:
        assert got[t].reason == want[t]["reason"], t
        assert got[t].basis == want[t]["basis"], t
        assert got[t].profit == want[t]["profit"], t
        assert got[t].equity == want[t]["equity"], t
    reasons = {t: got[t].reason for t in tickers}
    assert reasons == {"A": "", "B": "", "C": "", "D": "", "E": "", "F": "", "G": "equity_le0",
                       "H": "fin_missing", "J": "", "K": "loss", "L": "loss_and_equity_le0",
                       "M": "equity_missing", "N": "profit_missing"}
    assert got["A"].profit == 10.0 and got["C"].basis == "OFS" and got["C"].profit == 4.0
    assert got["D"].profit == 4.0 and got["D"].equity == 9.0  # largest seq_key on the same day
    assert got["E"].profit == 7.0  # later availability beats the larger seq_key
    assert got["F"].profit == 9.0 and got["J"].profit == 2.0
    # an earlier R sees an earlier world: E's 11-10 value is not available on 11-09
    early = exclusions.profitability(fin, ["E"], date(2026, 11, 9))["E"]
    assert early.profit == -1.0 and early.reason == "loss"


def test_profitability_flow_vs_point_columns() -> None:
    # a point metric reads standalone_value / available_from; its ttm columns are ignored
    fin = pl.DataFrame(
        [("X", "operating_income", "OFS", 1, "r1", "direct_interim", 5.0, 99.0, date(2026, 8, 1), date(2027, 1, 1)),
         ("X", "total_equity", "OFS", 1, "r2", "instant", -99.0, 7.0, date(2027, 1, 1), date(2026, 8, 1))],
        schema=FIN_COLS, orient="row")
    got = exclusions.profitability(fin, ["X"], R)["X"]
    assert (got.profit, got.equity, got.reason) == (5.0, 7.0, "")


# --------------------------------------------------------------------------- ⑤ KIS
def kis_rows(rows: list[tuple]) -> pl.DataFrame:
    cols = ["snapshot_date", "ticker", "mang_issu_cls_code", "mrkt_warn_cls_code", "iscd_stat_cls_code",
            "observed_at"]
    return pl.DataFrame(rows, schema=cols, orient="row")


def test_kis_exclusions_cases() -> None:
    day = kis_rows([
        (R, "000010", "N", "00", "55", "t1"),   # clean
        (R, "000020", "Y", "00", "55", "t1"),   # managed
        (R, "000030", "N", "00", "58", "t1"),   # halt code 58
        (R, "000040", "N", "01", "55", "t1"),   # 투자주의: kept
        (R, "000050", "N", "02", "55", "t1"),   # 투자경고
        (R, "000060", "N", "03", "55", "t1"),   # 투자위험
        (R, "000070", "N", "00", None, "t1"),   # halt status unknown
        (R, "000080", "Y", "03", "58", "t1"),   # several at once
        (R, "000090", "N", "00", "51", "t1"),   # 51 is not 58 (a managed-stock halt is caught by managed)
        (R, "000100", "N", "00", " ", "t1"),    # blank = NULL
    ])
    tickers = [f"0000{i}0" for i in range(1, 10)] + ["000100", "000999"]
    out, missing = exclusions.kis_exclusions(day, tickers)
    assert missing is False
    assert out["000010"] == [] and out["000040"] == [] and out["000090"] == []
    assert out["000020"] == ["kis_managed"]
    assert out["000030"] == ["kis_halt58"]
    assert out["000050"] == ["kis_warn"] and out["000060"] == ["kis_warn"]
    assert out["000070"] == ["kis_halt_unknown"] and out["000100"] == ["kis_halt_unknown"]
    assert out["000080"] == ["kis_managed", "kis_halt58", "kis_warn"]
    assert out["000999"] == ["kis_no_row"]


def test_kis_missing_day_skips_condition_and_borrows_nothing() -> None:
    other = kis_rows([(R - timedelta(days=1), "000010", "Y", "03", "58", "t1")])
    day = exclusions.read_kis_day(other, R)
    out, missing = exclusions.kis_exclusions(day, ["000010"])
    assert missing is True and out == {"000010": []}
    assert exclusions.kis_exclusions(None, ["000010"]) == ({"000010": []}, True)


def kis_days(counts: dict[date, int]) -> pl.DataFrame:
    return kis_rows([(d, f"{i:05d}0", "N", "00", "55", "t") for d, n in counts.items() for i in range(n)])


def test_supplement1_partial_day_counts_as_missing() -> None:
    d3, d4, d7, d8, d9 = (date(2026, 12, x) for x in (3, 4, 7, 8, 9))
    ses = weekdays(date(2026, 12, 31), 60)
    # the real case: 793 rows on 12-04 against 2,771 on 12-03 (R of the grid date 12-07)
    st = exclusions.kis_day_state(kis_days({d3: 2771, d4: 793}), d4, ses)
    assert (st.missing, st.reason, st.n_rows, st.ref_session, st.ref_rows) == (True, "partial_rows", 793, d3, 2771)
    # 11-06 vs 11-05: equal counts
    assert not exclusions.kis_day_state(kis_days({d3: 2769, d4: 2769}), d4, ses).missing
    # exactly 0.97 is enough, one row less is not
    assert not exclusions.kis_day_state(kis_days({d3: 1000, d4: 970}), d4, ses).missing
    assert exclusions.kis_day_state(kis_days({d3: 1000, d4: 969}), d4, ses).missing
    # no rows on the session before R: the nearest earlier session that has rows
    st = exclusions.kis_day_state(kis_days({d4: 1000, d9: 900}), d9, ses)
    assert (st.missing, st.ref_session) == (True, d4) and d7 in ses and d8 in ses
    # a non-session day is never the comparison
    st = exclusions.kis_day_state(kis_days({d4: 1000, date(2026, 12, 6): 10, d7: 100}), d7, ses)
    assert (st.missing, st.ref_session) == (True, d4)
    assert exclusions.kis_day_state(kis_days({d3: 5}), d4, ses).reason == "no_rows"
    assert exclusions.kis_day_state(None, d4, ses).missing
    assert not exclusions.kis_day_state(kis_days({d4: 5}), d4, ses).missing  # nothing earlier to compare
    from modeler.models._03_kr_next import shadow_prepare
    assert exclusions.KIS_MIN_ROW_RATIO is shadow_prepare.MIN_PRICE_TICKER_RATIO


def test_compare_kis_refuses_changed_history() -> None:
    a, b = date(2026, 11, 11), date(2026, 11, 12)
    ref = kis_days({a: 3, b: 3})
    new = kis_days({a: 3, b: 3, date(2026, 11, 13): 2})
    assert inputs.compare_kis(new.sample(fraction=1.0, shuffle=True, seed=1), ref)["n_rows"] == 6
    edited = new.with_columns(pl.when((pl.col("snapshot_date") == b) & (pl.col("ticker") == "000010"))
                              .then(pl.lit("Y")).otherwise(pl.col("mang_issu_cls_code")).alias("mang_issu_cls_code"))
    with pytest.raises(inputs.InputError, match="2026-11-12"):
        inputs.compare_kis(edited, ref)
    with pytest.raises(inputs.InputError, match="changed"):
        inputs.compare_kis(kis_days({a: 3, b: 2}), ref)


# --------------------------------------------------------------------------- baskets
def ustar_frame(n: int, ledger_ranks: list[int] | None = None, caps: list[float] | None = None) -> pl.DataFrame:
    ranks = ledger_ranks or list(range(1, n + 1))
    caps = caps or [1_000.0 * (n - i) for i in range(n)]
    return pl.DataFrame({"ticker": [f"S{r:04d}" for r in ranks], "market": "KOSPI",
                         "rank": ranks, "mcap_krx": caps}, schema_overrides={"rank": pl.Int64})


def test_b_water_filling_cap_and_b_prime_proportional() -> None:
    caps = [10_000.0, 5_000.0] + [100.0] * 18
    u = ustar_frame(20, caps=caps)
    b, bp = baskets.basket_b(u), baskets.basket_b_prime(u)
    assert sum(b.values()) == pytest.approx(1.0) and max(b.values()) <= 0.10 + 1e-12
    assert b["S0001"] == pytest.approx(0.10) and b["S0002"] == pytest.approx(0.10)
    rest = [v for k, v in b.items() if k not in ("S0001", "S0002")]
    assert rest == pytest.approx([0.8 / 18] * 18)  # excess redistributed pro rata (equal caps)
    total = sum(caps)
    assert bp["S0001"] == pytest.approx(10_000.0 / total) and sum(bp.values()) == pytest.approx(1.0)
    assert bp["S0001"] > 0.10  # b′ has no cap
    # fewer than 10 names: the 10% cap cannot hold -> equal weights (same rule as G)
    small = baskets.basket_b(ustar_frame(7))
    assert small == pytest.approx({f"S{r:04d}": 1 / 7 for r in range(1, 8)})
    # b equals the frozen G weighting function on the same market caps
    assert b == ev.cap_weights(dict(zip(u["ticker"].to_list(), caps, strict=True)), 0.10)


def test_c_exactly_30_in_u_star_rank_order_with_cap() -> None:
    u = ustar_frame(100)
    c = baskets.basket_c(None, u)
    assert sorted(c) == [f"S{r:04d}" for r in range(1, 31)]  # top 30 by rank
    assert sum(c.values()) == pytest.approx(1.0) and max(c.values()) <= 0.10 + 1e-12
    assert len(baskets.basket_c(None, ustar_frame(12))) == 12  # U* < 30: hold all
    assert baskets.build_all(None, ustar_frame(0)) == {"b": {}, "bprime": {}, "c": {}}


def test_c_keeps_holdings_ranked_within_90_of_u_star_not_of_the_ledger() -> None:
    # ledger ranks are sparse (every other name excluded): U* position 90 = ledger rank 180
    ledger = [2 * i for i in range(1, 101)]
    u = ustar_frame(100, ledger_ranks=ledger)
    pos = {f"S{r:04d}": i + 1 for i, r in enumerate(ledger)}
    inv = {v: k for k, v in pos.items()}
    prev = {inv[90]: 0.2, inv[91]: 0.2, inv[1]: 0.2, inv[2]: 0.2, "GONE": 0.2}  # GONE left U*
    c = baskets.basket_c(prev, u)
    assert len(c) == 30
    assert inv[90] in c and inv[1] in c and inv[2] in c  # within 90 of U*: kept
    assert inv[91] not in c and "GONE" not in c  # 91st of U* is out; a name outside U* cannot stay
    # kept 3, filled with the best non-held names by U* rank: positions 3..29
    assert {inv[i] for i in range(3, 30)} <= set(c)


def test_c_sorts_by_ledger_rank_even_when_scores_would_disagree() -> None:
    u = ustar_frame(40).with_columns(pl.lit(1.0).alias("score"))  # score column is not used for order
    c = baskets.basket_c(None, u.sample(fraction=1.0, shuffle=True, seed=3))
    assert sorted(c) == [f"S{r:04d}" for r in range(1, 31)]


# --------------------------------------------------------------------------- evaluation
def prices(rows: dict[str, dict[date, float]]) -> pl.DataFrame:
    data = [(d, t, p, False) for t, by in rows.items() for d, p in by.items()]
    return pl.DataFrame(data, schema=["trade_date", "ticker", "close", "is_halted"], orient="row")


D0, D1, D2 = date(2026, 11, 9), date(2026, 12, 7), date(2027, 1, 5)
SESS = weekdays(date(2027, 3, 31), 120)
NEXT = {d: SESS[SESS.index(d) + 1] for d in (D0, D1, D2)}


def points_at(pts, *, data_date=NEXT[D2], **kw):
    return cev.evaluate_points(pts, sessions=SESS, data_date=data_date, **kw)


def eval_world():
    closes = prices({"a": {D0: 100.0, D1: 110.0, D2: 121.0}, "b": {D0: 100.0, D1: 90.0, D2: 99.0}})
    k200 = {D0: 100.0, D1: 105.0, D2: 110.25}
    pts = [
        cev.PointInput(D0, D1, {"b": {"a": .5, "b": .5}, "bprime": {"a": .5, "b": .5},
                                "c": {"a": 1.0}, "g": {"b": 1.0}}),
        cev.PointInput(D1, D2, {"b": {"a": .5, "b": .5}, "bprime": {"a": .5, "b": .5},
                                "c": {"a": .5, "b": .5}, "g": {"a": 1.0}}),
    ]
    return closes, k200, pts


def test_evaluation_arithmetic_cost_and_c_minus_g() -> None:
    closes, k200, pts = eval_world()
    rows = points_at(pts, closes=closes, k200=k200)
    r0, r1 = rows
    assert r0["state"] == r1["state"] == "matured"
    # point 0: first build -> turnover 1.0 -> 65bp
    assert r0["bench"] == pytest.approx(0.05)
    assert r0["b_gross"] == pytest.approx(0.0) and r0["c_gross"] == pytest.approx(0.10)
    assert r0["g_gross"] == pytest.approx(-0.10)
    assert r0["b_turnover"] == r0["c_turnover"] == 1.0
    assert r0["b_cost"] == pytest.approx(0.0065) and r0["b_net"] == pytest.approx(0.0 - 0.05 - 0.0065)
    assert r0["c_minus_b_gross"] == pytest.approx(0.10) and r0["c_minus_g_gross"] == pytest.approx(0.20)
    assert r0["c_minus_b_cost"] == pytest.approx(0.0) and r0["b_minus_bprime_gross"] == pytest.approx(0.0)
    assert r0["b_minus_bench_gross"] == pytest.approx(-0.05)
    assert r0["bprime_minus_bench_gross"] == pytest.approx(-0.05)
    assert r0["n_overlap_c_g"] == 0
    # point 1: turnover on drifted weights (a .55 / b .45)
    assert r1["b_turnover"] == pytest.approx(0.05)
    assert r1["c_turnover"] == pytest.approx(0.50)  # prev (c) = {a: 1.0}
    assert r1["g_turnover"] == pytest.approx(0.5 * (abs(1.0 - 0.0) + abs(0.0 - 1.0)))  # b:1 -> a:1 => 1.0
    assert r1["b_cost"] == pytest.approx(0.0065 * 0.05) and r1["c_cost"] == pytest.approx(0.0065 * 0.5)
    assert r1["c_minus_b_cost"] == pytest.approx(0.0065 * 0.45)
    assert r1["c_minus_b_net"] == pytest.approx(-0.0065 * 0.45)  # gross equal (0.1), c pays more
    assert r1["n_overlap_c_g"] == 1
    # the block's identity: c_net - bench = (c_gross - b_gross) + (b_gross - bench) - c_cost
    for r in rows:
        assert r["identity_residual"] == pytest.approx(0.0, abs=1e-12)
        assert r["c_net"] == pytest.approx((r["c_gross"] - r["b_gross"]) + (r["b_gross"] - r["bench"])
                                           - r["c_cost"])
    s = cev.summarize(rows)
    assert s["n_matured"] == 2 and s["c_minus_b_gross"]["n"] == 2
    assert s["c_minus_b_gross"]["mean"] == pytest.approx((0.10 + 0.0) / 2)


def test_evaluation_pending_missing_point_and_halts() -> None:
    closes, k200, pts = eval_world()
    # D1's next close is not in yet -> pending, but turnover is still recorded
    rows = points_at(pts, closes=closes, k200=k200, data_date=NEXT[D1])
    assert [r["state"] for r in rows] == ["matured", "pending"]
    assert rows[1]["b_turnover"] == pytest.approx(0.05) and "b_gross" not in rows[1]
    # a skipped grid point: the previous target stays the holding, drift runs over the longer span
    longer = [pts[1]]
    rows = points_at(longer, closes=closes, k200=k200)
    assert rows[0]["b_turnover"] == 1.0  # nothing before it in this run: a first build
    # a name halted at entry has no return; weights are renormalised over the rest
    halted = closes.with_columns(
        pl.when((pl.col("ticker") == "b") & (pl.col("trade_date") == D0)).then(True).otherwise(pl.col("is_halted"))
        .alias("is_halted"))
    r0 = points_at(pts[:1], closes=halted, k200=k200)[0]
    assert r0["b_gross"] == pytest.approx(0.10) and r0["b_excluded_weight"] == pytest.approx(0.5)
    # names the label rule calls untradable at entry (upper-limit lock) are dropped when supplied
    r0 = points_at(pts[:1], closes=closes, k200=k200, untradable={D0: {"a"}})[0]
    assert r0["b_gross"] == pytest.approx(-0.10)


def test_evaluation_ignores_prices_after_data_date() -> None:
    closes, k200, pts = eval_world()
    base = points_at(pts, closes=closes, k200=k200)
    more = closes.vstack(prices({t: {SESS[SESS.index(D2) + 2]: 1.0} for t in "ab"}))
    assert points_at(pts, closes=more, k200=k200) == base


def test_no_judgement_wording() -> None:
    closes, k200, pts = eval_world()
    text = json.dumps(cev.summarize(points_at(pts, closes=closes, k200=k200)), ensure_ascii=False)
    assert "효과 없음" not in text and "효과없음" not in text
    assert "추가 선별력을 확인하지 못했다" in cev.NOTE
    for forbidden in ("지금 피쳐로 고를 것이 없다", "지수 보유가 답이다"):
        assert forbidden not in cev.NOTE


def test_point_matures_one_session_after_the_next_grid_date() -> None:
    closes, k200, pts = eval_world()
    assert [r["state"] for r in points_at(pts, closes=closes, k200=k200, data_date=D1)] == ["pending", "pending"]
    assert [r["state"] for r in points_at(pts, closes=closes, k200=k200, data_date=NEXT[D1])] == ["matured", "pending"]
    grid = [D0, D1, D2]
    assert inputs.matured_dates(SESS, grid, D1) == [] and inputs.matured_dates(SESS, grid, NEXT[D1]) == [D0]


def test_point_without_index_goes_missing_and_keeps_the_older_holding() -> None:
    closes, k200, pts = eval_world()
    gap = {d: v for d, v in k200.items() if d != D1}  # K200 of D1 never arrives: both points touch it
    late = SESS[SESS.index(D1) + 20]
    before = points_at(pts, closes=closes, k200=gap, data_date=SESS[SESS.index(late) - 1])
    assert [r["state"] for r in before] == ["pending", "pending"]
    assert [r["state"] for r in points_at(pts, closes=closes, k200=gap, data_date=late)] == ["missing", "pending"]
    # the target of a missing point is not the holding: the next point is a first build here
    assert points_at(pts, closes=closes, k200=gap, data_date=late)[1]["b_turnover"] == 1.0


def official_from(rows) -> pl.DataFrame:
    cols = {"grid_date": "D", "g": "g_net", "gross": "g_gross", "bench": "bench", "cost": "g_cost",
            "turnover": "g_turnover", "excluded_weight": "g_excluded_weight"}
    return pl.DataFrame([{**{k: r[v] for k, v in cols.items()}, "status": "matured", "revision": 1}
                         for r in rows if r["state"] == "matured"])


def test_reconcile_g_accepts_equal_and_refuses_any_difference() -> None:
    closes, k200, pts = eval_world()
    rows = points_at(pts, closes=closes, k200=k200)
    off = official_from(rows)
    assert cev.reconcile_g(rows, off) == {"n_points": 2, "max_abs_diff": 0.0, "tolerance": 1e-12}
    # the latest revision counts
    wrong = off.with_columns(pl.col("g") + 0.01)
    assert cev.reconcile_g(rows, pl.concat([wrong, off.with_columns(pl.lit(2).cast(pl.Int64).alias("revision"))]))
    for col in ("g", "gross", "bench", "cost", "turnover", "excluded_weight"):
        with pytest.raises(cev.ReconcileError, match="official"):
            cev.reconcile_g(rows, off.with_columns(pl.col(col) + 1e-6))
    with pytest.raises(cev.ReconcileError, match="matured points differ"):
        cev.reconcile_g(rows, off.head(1))
    # an entry rule left out here (upper-limit lock) shows up as a difference
    with pytest.raises(cev.ReconcileError):
        cev.reconcile_g(points_at(pts, closes=closes, k200=k200, untradable={D0: {"b"}}), off)


# --------------------------------------------------------------------------- U* end to end (no lookahead)
TESTED = {
    "000010": "정상회사", "000020": "정상회사2", "000030": "정상회사3", "000040": "정상회사4",
    "000050": "정상회사5", "000060": "정상회사6", "000070": "정상회사7", "000015": "정상우선주",
    "000080": "관리회사", "000090": "적자회사", "000100": "상태없음", "000110": "경고회사",
    "000120": "주의회사", "000130": "정지회사", "000140": "정지불명", "000150": "제3호스팩",
}


def judge_inputs():
    spec = {t: {"cap": 100_000_000_000 * (i + 1), "tv": 1_000_000_000 * (i + 1)} for i, t in enumerate(TESTED)}
    sessions, ohlcv, mcap = world(R, spec)
    pred = pl.DataFrame({
        "ticker": list(TESTED), "market": "KOSPI", "rank": list(range(1, len(TESTED) + 1)),
        "score": [1.0 - i / 100 for i in range(len(TESTED))],
        "mcap_krx": [float(100_000_000_000 * (i + 1)) for i in range(len(TESTED))],
        "tv20": 1.0,
    }, schema_overrides={"rank": pl.Int64})
    d = date(2026, 11, 13)
    healthy = [t for t in TESTED if t != "000090"]
    fin = fin_rows([(t, "operating_income", "OFS", 1, 5.0, date(2026, 8, 14)) for t in healthy]
                   + [(t, "total_equity", "OFS", 1, 50.0, date(2026, 8, 14)) for t in healthy]
                   + [("000090", "operating_income", "OFS", 1, -5.0, date(2026, 8, 14)),
                      ("000090", "total_equity", "OFS", 1, 50.0, date(2026, 8, 14))])
    status = {"000080": ("Y", "00", "55"), "000110": ("N", "02", "55"), "000120": ("N", "01", "55"),
              "000130": ("N", "00", "58"), "000140": ("N", "00", None)}
    kis = kis_rows([(R, t, *status.get(t, ("N", "00", "55")), "t1") for t in TESTED if t != "000100"]
                   + [(R - timedelta(days=1), t, "Y", "03", "58", "t0") for t in TESTED if t != "000100"])
    return d, pred, ohlcv, mcap, fin, kis


def run_judge(d, pred, ohlcv, mcap, fin, kis, filings=EMPTY_FILINGS):
    return exclusions.judge_universe(pred, d=d, r=R, ohlcv=ohlcv, mcap=mcap, filings=filings,
                                     master=master(TESTED), fin=fin, kis=kis, sessions=weekdays(d, 300))


def test_judge_universe_flags_counts_and_ustar() -> None:
    d, pred, ohlcv, mcap, fin, kis = judge_inputs()
    uj = run_judge(d, pred, ohlcv, mcap, fin, kis)
    by = {r["ticker"]: r for r in uj.frame.iter_rows(named=True)}
    assert by["000015"]["c1_kind"] and by["000150"]["c1_kind"]  # preferred, SPAC
    assert by["000090"]["c4_profitability"] and by["000090"]["reasons"] == ["loss"]
    for t, reason in {"000080": "kis_managed", "000100": "kis_no_row", "000110": "kis_warn",
                      "000130": "kis_halt58", "000140": "kis_halt_unknown"}.items():
        assert by[t]["reasons"] == [reason] and by[t]["c5_status"], t
    assert by["000120"]["in_ustar"]  # 투자주의 stays
    assert uj.ustar["ticker"].to_list() == ["000010", "000020", "000030", "000040", "000050",
                                           "000060", "000070", "000120"]
    c = uj.counts
    assert c["n_candidates"] == 16 and c["n_ustar"] == 8
    assert (c["c1_kind"], c["c4_profitability"], c["c5_status"]) == (2, 1, 5)
    assert c["reason_kis_managed"] == 1 and c["reason_loss"] == 1 and c["reason_kind_spac"] == 1
    assert uj.kis_missing is False and uj.name_missing == []
    assert uj.screen_dates["size_market_cap_date"] == R.isoformat()


def test_judge_universe_ignores_everything_after_r() -> None:
    d, pred, ohlcv, mcap, fin, kis = judge_inputs()
    base = run_judge(d, pred, ohlcv, mcap, fin, kis)
    nxt = R + timedelta(days=1)
    t0 = "000010"
    ohlcv2 = ohlcv.vstack(pl.DataFrame({"trade_date": [nxt], "ticker": [t0], "close": [1], "volume": [0]}))
    mcap2 = mcap.vstack(pl.DataFrame({"trade_date": [nxt], "ticker": [t0], "market_cap": [1], "trading_value": [0]}))
    filings2 = pl.DataFrame({"ticker": [t0], "rcept_dt": [nxt], "rcept_no": ["X"], "report_nm": ["상장폐지 사유 발생"]})
    fin2 = fin.vstack(fin_rows([(t0, "operating_income", "OFS", 9, -99.0, nxt), (t0, "total_equity", "OFS", 9, -99.0, nxt)]))
    kis2 = kis.vstack(kis_rows([(nxt, t0, "Y", "03", "58", "t9")]))
    later = run_judge(d, pred, ohlcv2, mcap2, fin2, kis2, filings2)
    assert later.frame.to_dicts() == base.frame.to_dicts()
    assert later.counts == base.counts


def test_judge_universe_kis_day_missing_skips_five() -> None:
    d, pred, ohlcv, mcap, fin, kis = judge_inputs()
    only_other_day = kis.filter(pl.col("snapshot_date") != R)
    uj = run_judge(d, pred, ohlcv, mcap, fin, only_other_day)
    assert uj.kis_missing is True and uj.counts["c5_status"] == 0
    assert "000080" in uj.ustar["ticker"].to_list()  # not excluded: nothing was borrowed from other days
    assert uj.frame.filter(pl.col("ticker") == "000010")["c5_status"].item() is False  # R-1 row unused
    # supplement 1: some rows on R, but far fewer than on the session before -> the same treatment
    partial = kis.filter((pl.col("snapshot_date") != R) | pl.col("ticker").is_in(["000010", "000080"]))
    pj = run_judge(d, pred, ohlcv, mcap, fin, partial)
    assert pj.kis_missing is True and pj.kis_day.reason == "partial_rows" and pj.kis_day.n_rows == 2
    assert pj.frame.to_dicts() == uj.frame.to_dicts()  # not one ticker is judged on the partial day


# --------------------------------------------------------------------------- orchestration
def test_compute_block1_end_to_end_and_ledger_reader(tmp_path: Path) -> None:
    n_total = 340
    all_days = weekdays(date(2027, 3, 1), n_total)
    i0 = 280
    d0, d1, d2 = all_days[i0], all_days[i0 + 20], all_days[i0 + 40]
    r0, r1 = all_days[i0 - 1], all_days[i0 + 19]
    tickers = [f"{i:05d}0" for i in range(1, 13)]
    spec = {t: {"cap": 100_000_000_000 * (i + 1), "tv": 1_000_000_000 * (i + 1)} for i, t in enumerate(tickers)}
    sessions, ohlcv, mcap = world(all_days[-1], spec, n_sessions=n_total)
    assert sessions == all_days
    ms = master({t: f"회사{i}" for i, t in enumerate(tickers)})
    mart = fin_rows([(t, "operating_income", "OFS", 1, 5.0, date(2026, 1, 5)) for t in tickers]
                    + [(t, "total_equity", "OFS", 1, 50.0, date(2026, 1, 5)) for t in tickers[:-1]])
    # the last ticker has no equity row -> excluded by ④ at both points
    kis = kis_rows([(r, t, "N", "00", "55", "t") for r in (r0, r1) for t in tickers])

    def pred_at(d):
        return pl.DataFrame({"ticker": tickers, "market": "KOSPI", "rank": list(range(1, 13)),
                             "score": [1 - i / 100 for i in range(12)],
                             "mcap_krx": [float(100_000_000_000 * (i + 1)) for i in range(12)], "tv20": 1.0},
                            schema_overrides={"rank": pl.Int64})

    # --- write a synthetic ledger and read it back (no hash chain here: verify=False)
    ledger = tmp_path / "ledger.jsonl"
    lines = []
    fin_sha = {d0: "a" * 64, d1: "b" * 64}
    for d, r in ((d0, r0), (d1, r1)):
        base = tmp_path / f"D={d.isoformat()}"
        base.mkdir()
        pred_at(d).write_parquet(base / "predictions.parquet")
        pl.DataFrame({"ticker": tickers[:3], "target_weight": [0.5, 0.3, 0.2]}).write_parquet(base / "basket.parquet")
        (base / "record.json").write_text(json.dumps({
            "t": r.isoformat(), "is_grid_date": True,
            "panel_manifest": {"derived_views": {inputs.FIN_VIEW: {"sha256": fin_sha[d], "rows": 1}}}}))
        lines.append(json.dumps({"D": d.isoformat(), "valid": True, "dir": base.name, "has_basket": True}))
    lines.append(json.dumps({"D": all_days[i0 + 1].isoformat(), "valid": True, "dir": "x", "has_basket": False}))
    ledger.write_text("\n".join(lines) + "\n")
    lps = inputs.read_ledger_points(tmp_path, ledger, sessions, verify=False)
    assert [lp.d for lp in lps] == [d0, d1] and [lp.r for lp in lps] == [r0, r1]
    assert lps[0].g_target == {tickers[0]: 0.5, tickers[1]: 0.3, tickers[2]: 0.2}
    assert [lp.fin_sha256 for lp in lps] == [fin_sha[d0], fin_sha[d1]]
    with pytest.raises(inputs.InputError, match="session before D"):
        bad_sessions = [s for s in sessions if s != r0]
        inputs.read_ledger_points(tmp_path, ledger, bad_sessions, verify=False)

    # --- prices after D: tickers drift, K200 +1%
    closes_rows = {t: {d0: 100.0, d1: 100.0 * (1 + 0.01 * (i % 4)), d2: 100.0 * (1 + 0.02 * (i % 4))}
                   for i, t in enumerate(tickers)}
    closes = prices(closes_rows)
    data_date = all_days[i0 + 41]
    k200 = {d0: 100.0, d1: 101.0, d2: 102.01}
    scr = {"ohlcv": ohlcv, "mcap": mcap, "filings": EMPTY_FILINGS, "master": ms}
    asked = []

    def compute(fin_for):
        return run.compute_block1(lps, screen_inputs=scr, fin_for=fin_for, kis=kis, sessions=sessions,
                                  closes=closes, k200=k200, data_date=data_date)

    res = compute(lambda p: (asked.append(p.d), mart)[1])
    assert asked == [d0, d1]
    assert [i["n_ustar"] for i in res.point_info] == [11, 11]
    assert res.point_info[0]["c4_profitability"] == 1 and res.point_info[0]["R"] == r0
    t0 = res.targets[d0]
    assert tickers[-1] not in t0["b"] and len(t0["b"]) == 11 and len(t0["c"]) == 11  # U* < 30: all held
    assert sum(t0["b"].values()) == pytest.approx(1.0) and t0["g"] == lps[0].g_target
    assert res.targets[d1]["c"].keys() == t0["c"].keys()
    assert [r["state"] for r in res.rows] == ["matured", "matured"]
    for r in res.rows:
        assert r["identity_residual"] == pytest.approx(0.0, abs=1e-12)
    assert res.exclusions.height == 24 and set(res.exclusions["D"].to_list()) == {d0, d1}

    # K3: a statement filed before R0 but collected only after D0 turns the first ticker into a loss.
    # Judged on the mart rebuilt later it would leave D0's U*; judged on each day's own mart it does not.
    late = mart.vstack(fin_rows([(tickers[0], "operating_income", "OFS", 2, -5.0, date(2026, 2, 5))]))
    per_day = compute(lambda p: {d0: mart, d1: late}[p.d])
    rebuilt = compute(lambda p: late)
    assert [i["n_ustar"] for i in per_day.point_info] == [11, 10]
    assert [i["n_ustar"] for i in rebuilt.point_info] == [10, 10]
    assert per_day.targets[d0] == res.targets[d0] and tickers[0] not in rebuilt.targets[d0]["c"]

    mf = manifest.build_manifest(inputs={"ledger": ledger}, points=res.point_info)
    assert mf["inputs"]["ledger"]["sha256"] == manifest.sha256_file(ledger)
    assert len(mf["code"]["inventory_sha256"]) == 64 and "run.py" in mf["code"]["files"]
    assert mf["points"][0]["D"] == d0.isoformat() and mf["points"][0]["R"] == r0.isoformat()
    run._write(res, tmp_path / "out", mf)
    assert (tmp_path / "out" / "block1_points.parquet").is_file()
    saved = pl.read_parquet(tmp_path / "out" / "block1_targets.parquet")
    back: dict = {}
    for d, name, t, w in saved.iter_rows():
        back.setdefault(d, {}).setdefault(name, {})[t] = w
    assert back == res.targets  # the baskets survive exactly (they are the official ones later)
    assert json.loads((tmp_path / "out" / "manifest.json").read_text())["rule"] == manifest.RULE


def test_resolve_fin_uses_the_records_own_file_or_a_marked_fallback(tmp_path: Path) -> None:
    def point(d, sha):
        return inputs.LedgerPoint(d=d, r=d - timedelta(days=1), predictions=pl.DataFrame(), g_target={},
                                  line={}, fin_sha256=sha)

    def put(d, body):
        f = tmp_path / "views" / f"D-{d.isoformat()}" / f"{inputs.FIN_VIEW}.parquet"
        f.parent.mkdir(parents=True)
        f.write_bytes(body)
        return manifest.sha256_file(f)

    good, changed, absent, silent = (date(2026, 11, 9), date(2026, 12, 7), date(2027, 1, 7), date(2027, 2, 4))
    sha = put(good, b"as recorded")
    put(changed, b"not as recorded")
    put(silent, b"record names no hash")
    pts = [point(good, sha), point(changed, sha), point(absent, sha), point(silent, None)]
    fallback = tmp_path / "rebuilt.parquet"
    fallback.write_bytes(b"rebuilt")

    got = inputs.resolve_fin(pts, tmp_path / "views", fallback)
    assert [(got[p.d].rebuilt, got[p.d].reason) for p in pts] == [
        (False, ""), (True, "sha256_differs"), (True, "file_missing"), (True, "record_without_sha256")]
    assert got[good].path.parent.name == "D-2026-11-09" and got[good].sha256 == sha
    assert got[changed].path == fallback and got[changed].sha256 == manifest.sha256_file(fallback)

    assert not inputs.resolve_fin(pts[:1], tmp_path / "views", None)[good].rebuilt
    for bad in pts[1:]:
        with pytest.raises(inputs.InputError, match="no rebuilt one was given"):
            inputs.resolve_fin([pts[0], bad], tmp_path / "views", None)


def test_loaders_on_synthetic_files(tmp_path: Path) -> None:
    import gzip

    con = duckdb.connect()
    con.register("o", pl.DataFrame({
        "trade_date": [D0, D0, D1], "ticker": ["a", "a", "a"], "market": ["KOSPI", "KOSDAQ", "KOSPI"],
        "open": [1.0, 1.0, 0.0], "high": [1.0, 1.0, 0.0], "low": [1.0, 1.0, 0.0],
        "close": [100.0, 999.0, 110.0], "volume": [1, 1, 0]}).to_arrow())
    con.register("ix", pl.DataFrame({"bas_dd": [D0, D1, D1], "idx_nm": ["코스피 200", "코스피 200", "코스피"],
                                     "close_idx": [100.0, 101.0, 5.0]}).to_arrow())
    con.execute("CREATE VIEW daily_ohlcv AS SELECT * FROM o")
    con.execute("CREATE VIEW krx_index_daily AS SELECT * FROM ix")
    views = ds.KrNextViews()
    cl = inputs.load_closes(con, views, ["a"], D0, D1)
    assert cl.sort("trade_date").select("close", "is_halted").rows() == [(999.0, False), (110.0, True)]  # duplicate date: ORDER BY market, as forward
    assert inputs.load_k200(con, views, [D0, D1]) == {D0: 100.0, D1: 101.0}
    assert inputs.lake_sessions(con, views) == [D0, D1]
    csv = tmp_path / "kis.csv.gz"
    header = ",".join(exclusions.KIS_COLUMNS)
    row = f"{R.isoformat()},000010,KOSPI,N,N,00,N,N,N,,2026-11-12T20:00,kis,run1"
    with gzip.open(csv, "wt", encoding="utf-8") as fh:
        fh.write(header + "\n" + row + "\n")
    k = inputs.load_kis(csv)
    assert k["snapshot_date"].to_list() == [R] and k["ticker"].to_list() == ["000010"]  # leading zeros kept
    out, missing = exclusions.kis_exclusions(exclusions.read_kis_day(k, R), ["000010"])
    assert out == {"000010": ["kis_halt_unknown"]} and missing is False  # empty status = NULL


def test_cli_refuses_before_reading_prices(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def call(**over) -> tuple[int, str]:
        args = {"out-root": tmp_path / "ledger", "bundle": tmp_path / "bundle", "freeze-info": tmp_path / "f.json",
                "lake": tmp_path / "none.duckdb", "official-points": tmp_path / "points.parquet",
                "raw-root": tmp_path, "fin-daily-dir": tmp_path, "kis-csv": tmp_path / "k.csv",
                "kis-reference": tmp_path / "k0.csv", "out-dir": tmp_path / "out"} | over
        rc = run.main([x for k, v in args.items() for x in (f"--{k}", str(v))])
        return rc, capsys.readouterr().err

    rc, err = call()
    assert rc == 1 and "run the P6′ check first" in err  # never before the official evaluation
    used = tmp_path / "used"
    used.mkdir()
    (used / "x").write_text("1")
    rc, err = call(**{"out-dir": used})
    assert rc == 1 and "written once" in err and not (tmp_path / "out").exists()


def test_run_block1_judges_each_point_on_its_own_mart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Wiring of ``--fin-daily-dir``: loaders and guards are stubbed, no ledger or price is read."""
    d0, d1 = date(2026, 11, 9), date(2026, 12, 7)
    pts, body = [], {d0: 1.0, d1: 2.0}
    for d, v in body.items():
        f = tmp_path / "views" / f"D-{d.isoformat()}" / f"{inputs.FIN_VIEW}.parquet"
        f.parent.mkdir(parents=True)
        fin_rows([("000010", "total_equity", "OFS", 1, v, d)]).write_parquet(f)
        pts.append(inputs.LedgerPoint(d=d, r=d - timedelta(days=3), predictions=pl.DataFrame({"ticker": ["000010"]}),
                                      g_target={}, line={}, fin_sha256=manifest.sha256_file(f)))
    lake, official = tmp_path / "lake.duckdb", tmp_path / "points.parquet"
    duckdb.connect(str(lake)).close()
    official.write_bytes(b"")
    data_date = date(2027, 1, 15)
    for mod, stubs in {
        run.fw: {"read_bundle_manifest": {}, "require_forward_only": None, "lake_last_date": data_date,
                 "read_points": None},
        run.sh: {"read_ledger": []},
        run.ev: {"grid_dates": [d0, d1]},
        run.cev: {"reconcile_g": {"n_points": 2}},
        run.inputs: {"load_kis": None, "compare_kis": {}, "lake_sessions": [], "read_ledger_points": pts,
                     "load_closes": None, "load_k200": {}, "matured_dates": [], "load_untradable": {},
                     "load_screen_inputs": {}},
    }.items():
        for name, value in stubs.items():
            monkeypatch.setattr(mod, name, lambda *a, _v=value, **k: _v)
    seen = {}

    def fake_compute(lps, *, fin_for, **_kw):
        seen.update({p.d: fin_for(p)["standalone_value"].item() for p in lps})
        return run.Block1Result(rows=[{"D": p.d} for p in lps], exclusions=pl.DataFrame({"D": [d0, d1]}),
                                point_info=[{"D": p.d, "R": p.r} | dict.fromkeys(
                                    ("n_candidates", *exclusions.GROUPS, "n_ustar", "kis_missing",
                                     "kis_missing_reason", "kis_rows", "kis_ref_rows")) for p in lps],
                                targets={d0: {"c": {"000010": 1.0}}}, summary={})

    monkeypatch.setattr(run, "compute_block1", fake_compute)

    def call(out, **over):
        args = {"out-root": tmp_path, "bundle": tmp_path, "freeze-info": official, "lake": lake,
                "official-points": official, "raw-root": tmp_path, "fin-daily-dir": tmp_path / "views",
                "kis-csv": official, "kis-reference": official, "out-dir": tmp_path / out} | over
        return run.main([x for k, v in args.items() for x in (f"--{k}", str(v))])

    assert call("ok") == 0 and seen == body
    mf = json.loads((tmp_path / "ok" / "manifest.json").read_text())
    assert [(p["fin_rebuilt"], p["fin_sha256"]) for p in mf["points"]] == [(False, p.fin_sha256) for p in pts]
    assert mf["inputs"]["fin_mart_2026-12-07"]["sha256"] == pts[1].fin_sha256
    assert (tmp_path / "ok" / "block1_targets.parquet").is_file()
    # one day's file missing and no fallback: refused, nothing written
    (tmp_path / "views" / "D-2026-12-07" / f"{inputs.FIN_VIEW}.parquet").unlink()
    assert call("no") == 1 and not (tmp_path / "no").exists()
