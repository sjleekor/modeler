"""Unit tests for the record-only disclosure feature run (synthetic data only)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from modeler.analysis import disclosure_feature_record as r


def test_decision_dates_are_the_frozen_31():
    assert len(r.DECISION_DATES) == 31
    assert r.EARLY[0] == date(2017, 3, 31) and r.EARLY[-1] == date(2022, 6, 30)
    assert r.LATE[0] == date(2023, 6, 30) and r.LATE[-1] == date(2025, 6, 30)
    assert not set(r.DECISION_DATES) & {date(2022, 9, 30), date(2022, 12, 31), date(2023, 3, 31)}


def test_panel_label_columns_are_refused():
    for bad in ("y", "trainable", "label_exit_kind_c1_20d"):
        with pytest.raises(r.RefuseRun):
            r.check_panel_select(("trade_date", bad))
    r.check_panel_select(r.PANEL_COLS)


def test_features_match_frozen_signs_and_targets():
    got = {f.name: (f.item, f.sign, f.target) for f in r.FEATURES}
    assert got == {
        "aging_1y": ("aging", -1, "fin_roa_v2"),
        "allow_chg": ("allow", -1, "fin_operating_margin_v2"),
        "audit_chg": ("audit", -1, "mcap_krx_log"),
        "rnd_lvl": ("rnd", 1, "fin_asset_turnover_v2"),
        "fund_unused": ("fund", -1, "fin_debt_to_equity_v2"),
    }


def test_pct_rank_and_industry_fallback():
    x = pd.Series([1.0, 2.0, 3.0, 4.0, 10.0, 20.0])
    ind = pd.Series(["A"] * 5 + ["B"])
    p = r.industry_pct(x, ind, min_n=5)
    # group A (5 firms) ranked inside the group
    assert np.allclose(p.iloc[:5], [(k - 0.5) / 5 for k in range(1, 6)])
    # group B (1 firm) falls back to the market percentile
    assert p.iloc[5] == pytest.approx((6 - 0.5) / 6)


def test_quintile_bounds_and_ties():
    q = r.quintile(pd.Series(np.arange(10.0)))
    assert q.min() == 1 and q.max() == 5 and (q.value_counts() == 2).all()
    tied = r.quintile(pd.Series([0.0] * 6 + [1.0, 2.0, 3.0, 4.0]))
    assert tied.iloc[:6].nunique() == 1  # ties share one bucket


def test_spread_quintiles_direction():
    aligned = pd.Series(np.arange(100.0))
    y = pd.Series(np.arange(100.0) / 100)
    good_bad, good_mean = r.spread(aligned, y, zero_vs_top=False)
    assert good_bad > 0 and good_mean > 0


def test_spread_fund_zero_vs_top_half():
    v = pd.Series([0.0, 0.0, 0.0, 0.1, 0.2, 0.8, 0.9])
    aligned = -v
    y = pd.Series([0.05, 0.05, 0.05, 0.0, 0.0, -0.1, -0.1])
    good_bad, good_mean = r.spread(aligned, y, zero_vs_top=True)
    # good = zeros (0.05); positives 0.1, 0.2, 0.8, 0.9 -> median 0.5 -> bad = 0.8, 0.9
    bad_mean = np.mean([-0.1, -0.1])
    assert good_bad == pytest.approx(0.05 - bad_mean)
    assert good_mean == pytest.approx(0.05 - y.mean())


def test_nw_t_equals_plain_t_without_lag_up_to_ddof():
    rng = np.random.default_rng(0)
    x = rng.normal(0.02, 0.05, 31)
    t0 = r.nw_t(x, 0)
    tp = r.simple_t(x)
    assert t0 == pytest.approx(tp * np.sqrt(31 / 30), rel=1e-9)


def test_residual_ic_removes_a_control():
    rng = np.random.default_rng(1)
    c = pd.Series(rng.normal(size=500))
    f = c + 0.5 * pd.Series(rng.normal(size=500))  # the part beyond c is pure noise
    y = c + pd.Series(rng.normal(size=500))
    raw = r.spearman(f.to_numpy(), y.to_numpy())
    res = r.residual_ic(f, [c], y)
    # rank-on-rank OLS (06 §5) leaves a small nonlinear trace of the control; it must shrink a lot
    assert raw > 0.4 and abs(res) < raw / 3


def _frame(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for q in r.DECISION_DATES[:3]:
        v = rng.normal(size=n)
        rows.append(
            pd.DataFrame(
                {
                    "q": q,
                    "v": v,
                    "read_error": False,
                    "fwd_ret_c1_63d": -0.5 * v + rng.normal(size=n),
                    "label_exit_kind_c1_63d": "regular",
                    "ksic2": rng.choice(["10", "20", "30"], n),
                    "mcap_krx_log": rng.normal(size=n),
                    "fin_roa_v2": rng.normal(size=n),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_per_date_floor_and_unusable_labels():
    df = _frame(150, 2)
    df.loc[:60, "label_exit_kind_c1_63d"] = "ca_masked"  # first date drops below 100
    feat = r.FEATURES[0]  # aging_1y, sign -1, so -0.5*v is "good" -> positive aligned IC
    out, counts = r.per_date(df, feat, 63, None)
    assert out.iloc[0]["floor_drop"] and not out.iloc[1]["floor_drop"]
    assert counts[0]["drop_ca_masked"] == 61
    assert out.loc[~out["floor_drop"], "ic"].gt(0.2).all()


def test_shuffle_kills_signal():
    df = _frame(2000, 3)
    feat = r.FEATURES[0]
    real, _ = r.per_date(df, feat, 63, None)
    shuf, _ = r.per_date(df, feat, 63, 20261217)
    assert real["ic"].mean() > 0.3
    assert abs(shuf["ic"].mean()) < 0.06
