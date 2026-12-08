from datetime import date

import numpy as np
import pandas as pd
import pytest

from modeler.scores.earnings_a import stage2
from modeler.scores.feature_a2 import models, scoring, spec

T = date(2026, 9, 30)
N = 400
NAMES = models.model_names(50)


def _scored(seed=0, gain=0.0, perm_gain=0.0, noise=0.0):
    """Predictions for N firms: F noisy, F+D closer by ``gain``, F+P(k) closer by ``perm_gain``."""
    rng = np.random.default_rng(seed)
    y = rng.normal(0, 1, N)
    base = y + rng.normal(0, 1, N)
    df = pd.DataFrame(
        {
            "decision_date": [T] * N,
            "ticker": [f"{i:06d}" for i in range(N)],
            "corp_code": [f"C{i:05d}" for i in range(N)],
            "y": y,
        }
    )
    df["_d"] = T
    df["y_hat_F"] = base
    df["y_hat_FD"] = y + (base - y) * (1 - gain) + rng.normal(0, noise, N)
    df["y_hat_FM"] = y + (base - y) * (1 - gain / 4)
    for k in range(50):
        df[f"y_hat_FP{k:02d}"] = y + (base - y) * (1 - perm_gain) + rng.normal(0, 0.05, N)
    return df


def test_firm_d_and_r_definitions():
    df = _scored(gain=0.2)
    d = scoring.firm_d(df)
    e_f = (df["y"] - df["y_hat_F"]).abs()
    e_d = (df["y"] - df["y_hat_FD"]).abs()
    assert np.allclose(d, e_f - e_d)
    assert (d > 0).all()  # closer on every firm by construction
    r = scoring.r_by_date(df)
    assert r.loc[T] == pytest.approx(e_d.mean() / e_f.mean())
    assert r.loc[T] == pytest.approx(0.8)
    assert scoring.r_equal_date_mean(pd.Series([0.9, 1.1])) == pytest.approx(1.0)


def test_join_scored_requires_label_and_all_models():
    df = _scored()
    pred = df.drop(columns=["y", "_d"])
    lab = pd.DataFrame(
        {"decision_date": [T] * N, "ticker": df["ticker"], "label_ok": True, "y_clip": df["y"]}
    )
    lab.loc[:9, "label_ok"] = False
    pred.loc[10:14, "y_hat_FD"] = np.nan
    out = scoring.join_scored(pred, lab, ["F", "FD", "FM"])
    assert len(out) == N - 15 and "y" in out
    with pytest.raises(ValueError):
        scoring.join_scored(pd.concat([pred, pred]), lab, ["F"])


def test_bootstrap_ratio_is_seeded_and_brackets_the_point_estimate():
    df = _scored(gain=0.1, noise=0.3)
    a = scoring.r_with_interval(df, draws=2000)
    b = scoring.r_with_interval(df, draws=2000)
    assert a == b
    assert a["lo"] < a["ratio"] < a["hi"] and a["seed"] == spec.BOOT_SEED
    assert a["ratio"] == pytest.approx(
        scoring.abs_err(df, "FD").sum() / scoring.abs_err(df, "F").sum()
    )
    # a pure improvement shrinks a tight interval below 1
    assert scoring.r_with_interval(_scored(gain=0.3, noise=0.05), draws=2000)["hi"] < 1.0
    # zero effect: interval straddles 1
    z = scoring.r_with_interval(_scored(gain=0.0, noise=0.3), draws=2000)
    assert z["lo"] <= 1.0 <= z["hi"]


def test_bootstrap_clusters_by_firm_across_dates():
    df = pd.concat([_scored(1, 0.1), _scored(1, 0.1).assign(_d=date(2026, 6, 30))])
    out = scoring.r_with_interval(df, draws=500)
    assert out["n_firms"] == N and out["n_rows"] == 2 * N


def test_perm_ratios_and_verdict_rows():
    df = _scored(gain=0.3, perm_gain=0.0)
    perm = scoring.perm_ratios(df)
    assert len(perm) == 50 and (perm > 0.9).all()
    r = scoring.r_with_interval(df, draws=1000)
    r_fm = scoring.abs_err(df, "FM").mean() / scoring.abs_err(df, "F").mean()
    v = scoring.read_verdict(r["ratio"], r["hi"], perm, r_fm)
    assert v["row"] == "observed_improvement" and v["category"] == "미정"
    assert v["n_perm_smaller_than_r"] == 0 and all(v["conditions"].values())


def test_verdict_table_each_row():
    perm_far = np.full(50, 0.99)
    perm_near = np.full(50, 0.70)  # permutations as good as the real one
    f = scoring.read_verdict
    assert f(0.90, 0.95, perm_far, 0.95)["row"] == "observed_improvement"
    # R <= 0.98 but one condition missing -> row 2
    assert f(0.90, 0.95, perm_near, 0.95)["row"] == "improvement_maybe_content_free"
    assert f(0.90, 1.02, perm_far, 0.95)["row"] == "improvement_maybe_content_free"
    assert f(0.90, 0.95, perm_far, 0.905)["row"] == "improvement_maybe_content_free"
    # 0.98 < R < 1
    assert f(0.99, 0.995, perm_far, 1.0)["row"] == "below_minimum_improvement"
    assert f(1.0, 1.05, perm_far, 1.0)["row"] == "no_improvement"
    assert f(1.20, 1.3, perm_far, 1.0)["row"] == "no_improvement"
    # boundaries: R = 0.98 counts as improvement; 2 permutations smaller is allowed, 3 is not
    two = np.concatenate([np.full(2, 0.5), np.full(48, 0.99)])
    three = np.concatenate([np.full(3, 0.5), np.full(47, 0.99)])
    assert f(0.98, 0.99, two, 0.995)["row"] == "observed_improvement"
    assert f(0.98, 0.99, three, 0.995)["row"] == "improvement_maybe_content_free"
    assert f(0.98, 0.99, two, 0.99)["row"] == "observed_improvement"  # margin exactly 0.01


def test_coverage_mask_counts_zero_contract_ratio_as_a_value():
    inp = pd.DataFrame(
        {
            "decision_date": [T] * 4,
            "ticker": list("abcd"),
            "ob_ratio": [np.nan, 0.1, np.nan, np.nan],
            "cust_top_pct": [np.nan, np.nan, 20.0, np.nan],
            "ct_ratio_4q": [0.0, np.nan, np.nan, np.nan],
            "ct_n_8q_any": [0, 2, 0, 1],
        }
    )
    assert scoring.coverage_mask(inp).tolist() == [True, True, True, False]
    assert scoring.contract_subset_mask(inp).tolist() == [False, True, False, True]


def test_coverage_mask_alt_uses_contract_count_not_the_zero_ratio():
    inp = pd.DataFrame(
        {
            "ob_ratio": [np.nan, np.nan, 0.1],
            "cust_top_pct": [np.nan, np.nan, np.nan],
            "ct_ratio_4q": [0.0, 1.2, 0.0],  # 0.0 = "no qualifying filing"
            "ct_n_4q": [0, 2, 0],
        }
    )
    assert scoring.coverage_mask(inp).tolist() == [True, True, True]
    assert scoring.coverage_mask_alt(inp).tolist() == [False, True, True]


def test_subset_r_and_merge_flags():
    df = _scored(gain=0.2)
    inp = pd.DataFrame(
        {
            "decision_date": [T] * N,
            "ticker": df["ticker"],
            "ob_ratio": np.where(np.arange(N) % 2 == 0, 0.1, np.nan),
            "cust_top_pct": np.nan,
            "ct_ratio_4q": np.nan,
            "ct_n_4q": 0,
            "ct_n_8q_any": 0,
        }
    )
    m = scoring.merge_flags(df, inp)
    assert int(m["cov"].sum()) == N // 2
    out = scoring.subset_r(m, m["cov"], "R_cov", draws=300)
    assert out["n_rows"] == N // 2 and out["ratio"] == pytest.approx(0.8)
    assert scoring.subset_r(m, m["ct_subset"], "ct", draws=300)["ratio"] is None


def test_per_date_table():
    df = pd.concat([_scored(0, 0.1), _scored(1, 0.2).assign(_d=date(2026, 6, 30))])
    t = scoring.per_date_table(df, ["F", "FD"])
    assert t["decision_date"].tolist() == ["2026-06-30", "2026-09-30"]
    assert t["R_FD"].round(3).tolist() == [0.8, 0.9]


# -- 6.3 overlap ----------------------------------------------------------------------


def _universe(n=90, seed=3):
    rng = np.random.default_rng(seed)
    tick = [f"{(i + 1) * 10:06d}" for i in range(n)]
    feats = pd.DataFrame(
        {
            "ticker": tick,
            "corp_code": [f"C{i:05d}" for i in range(n)],
            "input_eligible": True,
            "a_t": rng.uniform(1e10, 5e11, n),
            "oi_ttm_raw": rng.normal(0, 0.05, n),
            "debt_st_amt": 0.0,
            "debt_lt_amt": 0.0,
            "cash_amt": 0.0,
            "div_ttm": 0.0,
            "ksic2": "26",
        }
    )
    info = pd.DataFrame(
        {
            "ticker": tick,
            "halted_u": False,
            "p6_tradable_u": True,
            "liq_notice_u": False,
            "raw_close_u": 5000.0,
        }
    )
    co = stage2.company_mcap(
        pd.DataFrame({"ticker": tick, "market_cap": rng.uniform(1e11, 1e13, n)})
    )
    return feats, info, co, tick, rng


def test_overlap_report_identical_and_perturbed_models():
    feats, info, co, tick, rng = _universe()
    base = rng.normal(0.02, 0.03, len(tick))
    pred = pd.DataFrame({"ticker": tick, "y_hat_pers": base})
    pred["y_hat_F"] = base
    pred["y_hat_FD"] = base  # same predictions -> full overlap
    pred["y_hat_FM"] = base + rng.normal(0, 0.001, len(tick))
    for k in range(50):
        pred[f"y_hat_FP{k:02d}"] = base + rng.normal(0, 0.02, len(tick))
    rep = scoring.overlap_report(feats, info, co, pred)
    assert rep["overlap_F_FD"] == 30 and rep["not_a_candidate_ge_27"] is True
    assert rep["spearman_F_FD"] == pytest.approx(1.0)
    po = rep["perm_overlap"]
    assert len(po["values"]) == 50 and po["min"] <= po["median"] <= po["max"] <= 30
    assert po["n_le_fd"] == 50

    pred2 = pred.copy()
    pred2["y_hat_FD"] = rng.normal(0.02, 0.03, len(tick))  # unrelated -> low overlap
    rep2 = scoring.overlap_report(feats, info, co, pred2)
    assert rep2["overlap_F_FD"] < 27 and rep2["not_a_candidate_ge_27"] is False
    assert abs(rep2["spearman_F_FD"]) < 0.5


def test_overlap_uses_stage2_drop_rules_and_ticker_tiebreak():
    feats, info, co, tick, _ = _universe(n=40)
    info = info.assign(halted_u=[i < 5 for i in range(40)])  # first five halted -> dropped
    pred = pd.DataFrame({"ticker": tick, "y_hat_pers": 0.0})
    for name in models.model_names(50):
        pred[f"y_hat_{name}"] = 0.01  # all signals tie in y_hat; M differs by a_t / mcap
    pred["y_hat_FD"] = 0.01
    uni = scoring.stage2_universe(
        feats, info, co, pred.set_index("ticker")["y_hat_F"], pred.set_index("ticker")["y_hat_pers"]
    )
    assert int((~uni["in_stage2"]).sum()) == 5
    top = scoring.basket(uni)
    assert len(top) == 30 and not set(top) & set(tick[:5])
    # ties by signal go to the lower ticker
    uni2 = uni.assign(M=1.0)
    assert (
        scoring.pick_tickers(uni2[uni2["in_stage2"]], 3)
        == sorted(uni2.loc[uni2["in_stage2"], "ticker"])[:3]
    )


def test_spearman_ignores_non_finite_pairs():
    a = pd.Series([1.0, 2, 3, 4, np.inf])
    b = pd.Series([1.0, 2, 3, 4, 9])
    assert scoring.spearman(a, b) == pytest.approx(1.0)
    assert np.isnan(scoring.spearman(pd.Series([1.0, 2]), pd.Series([1.0, 2])))
