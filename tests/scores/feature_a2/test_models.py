from datetime import date

import numpy as np
import pandas as pd
import pytest

from modeler.scores.earnings_a import seal, train
from modeler.scores.earnings_a.spec import FEATURES, HGB_GRID
from modeler.scores.feature_a2 import models, spec

DATES = [date(2020, 3, 31), date(2020, 6, 30), date(2020, 9, 30), date(2020, 12, 31)]
EVAL = DATES[-1]
N = 220


def _ds(seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for d in DATES:
        f = {c: rng.normal(size=N) for c in FEATURES}
        df = pd.DataFrame(f)
        df["decision_date"] = d
        df["ticker"] = [f"{i:06d}" for i in range(N)]
        df["corp_code"] = [f"C{i:05d}" for i in range(N)]
        df["input_eligible"] = True
        ob = rng.uniform(0, 1, N)
        df["ob_ratio"] = np.where(rng.uniform(size=N) < 0.5, ob, np.nan)
        df["cust_top_pct"] = np.where(rng.uniform(size=N) < 0.4, rng.uniform(5, 90, N), np.nan)
        n4 = np.where(rng.uniform(size=N) < 0.3, rng.integers(1, 4, N), 0)
        df["ct_n_4q"] = n4
        df["ct_ratio_4q"] = np.where(n4 > 0, rng.uniform(0, 2, N), 0.0)
        df["bizrpt_age_m"] = 3.0
        df["ob_status"] = np.where(df["ob_ratio"].notna(), "present", "absent")
        df["cust_status"] = np.where(df["cust_top_pct"].notna(), "present", "unreadable")
        df["y_clip"] = (
            0.05 * np.nan_to_num(df["ob_ratio"]) + 0.01 * df["oi_ttm"] + rng.normal(0, 0.01, N)
        )
        df["label_ok"] = d != EVAL
        df["label_pub_date"] = pd.Timestamp(d)
        parts.append(df)
    ds = pd.concat(parts, ignore_index=True)
    ds.loc[ds["decision_date"] == EVAL, "y_clip"] = np.nan
    ds = _with_codes(ds)
    return ds


def _with_codes(ds):
    ds = ds.copy()
    for s, c in zip(spec.STATUS_COLUMNS, spec.STATUS_CODE_COLUMNS, strict=True):
        ds[c] = ds[s].map(spec.STATUS_CODES).astype(float)
    ds["ct_has_4q"] = (ds["ct_n_4q"] > 0).astype(float)
    return ds


def test_hgb_spec_is_researchs_chosen_grid_member():
    assert dict(spec.HGB_PARAMS) in [dict(g) for g in HGB_GRID]
    p = spec.HGB_PARAMS
    assert (p["learning_rate"], p["max_iter"], p["max_leaf_nodes"], p["min_samples_leaf"]) == (
        0.05,
        300,
        15,
        100,
    )
    assert p["loss"] == "absolute_error" and p["early_stopping"] is False
    assert spec.HGB_SEED == 0 and spec.K_PERM == 50


def test_columns_for_each_model():
    f, c = models.columns_for("F")
    assert f == list(FEATURES) and c == []
    fm, cm = models.columns_for("FM")
    assert fm[-3:] == ["ob_status_code", "cust_status_code", "ct_has_4q"]
    assert not set(spec.BASE_FEATURES_DISCLOSURE) & set(fm)
    fd, cd = models.columns_for("FD")
    assert set(spec.BASE_FEATURES_DISCLOSURE) <= set(fd) and cd == list(spec.STATUS_CODE_COLUMNS)
    assert models.columns_for("FP07") == (fd, cd)


def test_permutation_keeps_value_sets_null_positions_and_untouched_columns():
    ds = _ds()
    p = models.permute_disclosure(ds, 3)
    for d, g in ds.groupby("decision_date"):
        q = p.loc[g.index]
        for col in ("ob_ratio", "cust_top_pct"):
            assert q[col].isna().equals(g[col].isna())
            assert sorted(q[col].dropna()) == sorted(g[col].dropna())
        # pair: values and counts move together; zero positions fixed
        assert (q["ct_n_4q"] > 0).equals(g["ct_n_4q"] > 0)
        pair_a = sorted(
            zip(
                g.loc[g["ct_n_4q"] > 0, "ct_n_4q"],
                g.loc[g["ct_n_4q"] > 0, "ct_ratio_4q"],
                strict=True,
            )
        )
        pair_b = sorted(
            zip(
                q.loc[q["ct_n_4q"] > 0, "ct_n_4q"],
                q.loc[q["ct_n_4q"] > 0, "ct_ratio_4q"],
                strict=True,
            )
        )
        assert pair_a == pair_b
        assert (q.loc[g["ct_n_4q"] == 0, "ct_ratio_4q"] == 0).all()
    for col in (
        "bizrpt_age_m",
        "ob_status",
        "cust_status",
        "ob_status_code",
        "ct_has_4q",
        *FEATURES,
    ):
        assert p[col].equals(ds[col]) or (p[col].isna() == ds[col].isna()).all()
    assert not p["ob_ratio"].equals(ds["ob_ratio"])  # something moved


def test_permutation_is_deterministic_per_k_differs_across_k_and_ignores_row_order():
    ds = _ds()
    a, b = models.permute_disclosure(ds, 5), models.permute_disclosure(ds, 5)
    assert a.equals(b)
    assert not a["ob_ratio"].equals(models.permute_disclosure(ds, 6)["ob_ratio"])
    shuffled = ds.sample(frac=1.0, random_state=1)
    c = models.permute_disclosure(shuffled, 5).sort_index()
    assert c["ob_ratio"].fillna(-1).equals(a["ob_ratio"].fillna(-1))


def test_permutation_does_not_touch_ineligible_rows():
    ds = _ds()
    ds.loc[ds.index[:50], "input_eligible"] = False
    p = models.permute_disclosure(ds, 0)
    assert (
        p.loc[ds.index[:50], "ob_ratio"]
        .fillna(-1)
        .equals(ds.loc[ds.index[:50], "ob_ratio"].fillna(-1))
    )


def test_predict_models_trains_on_past_rows_only_and_columns():
    ds = _ds()
    pred, counts = models.predict_models(ds, EVAL, k_perm=2)
    assert set(pred.columns) >= {
        "y_hat_pers",
        "y_hat_F",
        "y_hat_FD",
        "y_hat_FM",
        "y_hat_FP00",
        "y_hat_FP01",
    }
    assert len(pred) == N and counts == {"n_train": 3 * N, "n_eval": N}
    assert pred["y_hat_F"].notna().all()
    # disclosure columns matter: F+D differs from F, F+P(k) differs from F+D
    assert not np.allclose(pred["y_hat_F"], pred["y_hat_FD"])
    assert not np.allclose(pred["y_hat_FD"], pred["y_hat_FP00"])
    again, _ = models.predict_models(ds, EVAL, k_perm=2)
    assert np.array_equal(
        pred.filter(like="y_hat").to_numpy(), again.filter(like="y_hat").to_numpy()
    )


def test_F_equals_research_A_hgb_with_its_five_seed_average():
    ds = _ds()
    tr, ev = train._split(ds, EVAL)
    ref = train._predict_hgb(tr, ev, dict(spec.HGB_PARAMS))
    got = models.fit_predict_hgb(tr, ev, list(FEATURES), [])
    assert np.allclose(ref, got, atol=1e-12)


def test_all_nan_feature_column_in_training_is_dropped_not_fatal():
    ds = _ds()
    ds["ob_ratio"] = np.nan
    pred, _ = models.predict_models(ds, EVAL, k_perm=0)
    assert pred["y_hat_FD"].notna().all()


def test_train_dates_guard():
    ds = _ds()
    models.check_train_dates(ds.assign(decision_date=date(2020, 3, 31)), date(2025, 6, 30))
    late = ds.copy()
    late["decision_date"] = date(2025, 9, 30)  # a confirm-window date as training row
    late["label_pub_date"] = pd.Timestamp("2025-09-30")
    with pytest.raises(seal.SealViolation):
        models.check_train_dates(late, date(2026, 9, 30))


def test_attach_inputs_and_missing_inputs_error():
    ds = _ds()
    base = ds.drop(
        columns=[
            *spec.BASE_FEATURES_DISCLOSURE,
            *spec.STATUS_COLUMNS,
            *spec.STATUS_CODE_COLUMNS,
            "ct_has_4q",
        ]
    )
    inputs = ds[["decision_date", "ticker", *spec.BASE_FEATURES_DISCLOSURE, *spec.STATUS_COLUMNS]]
    out = models.attach_inputs(base, inputs)
    assert out["ob_status_code"].isin([0.0, 1.0, 2.0]).all()
    assert out["ct_has_4q"].equals((ds["ct_n_4q"] > 0).astype(float))
    models.require_inputs_for_eligible(out)
    with pytest.raises(ValueError):
        models.require_inputs_for_eligible(models.attach_inputs(base, inputs.iloc[10:]))
