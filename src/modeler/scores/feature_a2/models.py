"""Models of A-2 (preregistration section 5): F, F+D, F+M and F+P(k).

All four use research A's chosen HistGradientBoostingRegressor, seed 0, the same target
(``y_clip``), and the same training-row rule (rule A20, ``train._split``). Disclosure ratios
are clipped per decision date like research A's features (``inputs.clip_inputs``).
Status categories enter as categorical columns; a feature column with no observed value in
the training rows is dropped for that fit (research A's correction C1).
"""

from __future__ import annotations

import warnings
from datetime import date

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from modeler.scores.earnings_a import seal, train
from modeler.scores.earnings_a.spec import FEATURES
from modeler.scores.feature_a2 import spec

MODEL_F = "F"
MODEL_FD = "FD"
MODEL_FM = "FM"


def perm_name(k: int) -> str:
    return f"FP{k:02d}"


def model_names(k_perm: int = spec.K_PERM) -> list[str]:
    return [MODEL_F, MODEL_FD, MODEL_FM, *(perm_name(k) for k in range(k_perm))]


def attach_inputs(ds: pd.DataFrame, inputs: pd.DataFrame) -> pd.DataFrame:
    """Join (clipped) disclosure inputs to the dataset on (decision_date, ticker).

    Adds the status codes and ``ct_has_4q``. Rows without inputs (not input-eligible) get NaN.
    """
    cols = [
        "decision_date",
        "ticker",
        *spec.BASE_FEATURES_DISCLOSURE,
        *spec.STATUS_COLUMNS,
    ]
    inp = inputs[cols].copy()
    inp["decision_date"] = pd.to_datetime(inp["decision_date"]).dt.date
    left = ds.copy()
    left["_d"] = pd.to_datetime(left["decision_date"]).dt.date
    m = left.merge(
        inp.rename(columns={"decision_date": "_d"}), on=["_d", "ticker"], how="left", validate="m:1"
    ).drop(columns="_d")
    for status, code in zip(spec.STATUS_COLUMNS, spec.STATUS_CODE_COLUMNS, strict=True):
        m[code] = m[status].map(spec.STATUS_CODES).astype(float)
    m["ct_has_4q"] = np.where(m["ct_n_4q"].isna(), np.nan, (m["ct_n_4q"] > 0).astype(float))
    return m


def require_inputs_for_eligible(ds: pd.DataFrame) -> None:
    """Every input-eligible row must have disclosure inputs (a missing row is a join error)."""
    elig = ds["input_eligible"].fillna(False).astype(bool)
    missing = int((elig & ds["ob_status"].isna()).sum())
    if missing:
        raise ValueError(f"{missing} input-eligible row(s) without disclosure inputs")


def columns_for(model: str) -> tuple[list[str], list[str]]:
    """(feature columns, categorical columns) of a model."""
    base = list(FEATURES)
    if model == MODEL_F:
        return base, []
    if model == MODEL_FM:
        return [*base, *spec.STATUS_CODE_COLUMNS, "ct_has_4q"], list(spec.STATUS_CODE_COLUMNS)
    return [*base, *spec.BASE_FEATURES_DISCLOSURE, *spec.STATUS_CODE_COLUMNS], list(
        spec.STATUS_CODE_COLUMNS
    )


def permute_disclosure(ds: pd.DataFrame, k: int) -> pd.DataFrame:
    """F+P(k): shuffle disclosure values within each decision date among firms that have values.

    ``ob_ratio`` and ``cust_top_pct`` are shuffled independently; ``(ct_ratio_4q, ct_n_4q)`` as a
    pair among firms with ``ct_n_4q > 0`` and a ratio. Status codes, empty positions and
    ``bizrpt_age_m`` stay. The seed is ``PERM_SEED_BASE + k``; each (date, input) gets its own
    stream so row order does not matter (rows are taken in ticker order).
    """
    out = ds.copy()
    seed = spec.PERM_SEED_BASE + k
    elig = ds["input_eligible"].fillna(False).astype(bool)
    dd = pd.to_datetime(ds["decision_date"]).dt.date
    groups = (
        (("ob_ratio",), lambda g: g["ob_ratio"].notna()),
        (("cust_top_pct",), lambda g: g["cust_top_pct"].notna()),
        (
            ("ct_ratio_4q", "ct_n_4q"),
            lambda g: (g["ct_n_4q"] > 0) & g["ct_ratio_4q"].notna(),
        ),
    )
    for d in sorted(dd.unique()):
        sub = ds.loc[(dd == d) & elig].sort_values("ticker", kind="mergesort")
        for ci, (cols, pool_fn) in enumerate(groups):
            pool = sub.index[pool_fn(sub).to_numpy()]
            if len(pool) < 2:
                continue
            rng = np.random.default_rng(np.random.SeedSequence([seed, d.toordinal(), ci]))
            perm = rng.permutation(len(pool))
            for c in cols:
                out.loc[pool, c] = ds.loc[pool, c].to_numpy()[perm]
    return out


def fit_predict_hgb(
    tr: pd.DataFrame,
    ev: pd.DataFrame,
    cols: list[str],
    cat_cols: list[str],
    seed: int = spec.HGB_SEED,
) -> np.ndarray:
    """One HGB fit on ``tr`` and its prediction for ``ev`` (research A's chosen spec)."""
    use = [c for c in cols if tr[c].notna().any()]
    mask = [c in cat_cols for c in use]
    model = HistGradientBoostingRegressor(
        **spec.HGB_PARAMS, categorical_features=mask if any(mask) else None, random_state=seed
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(tr[use].astype(float), tr["y_clip"].to_numpy(dtype=float))
        return np.asarray(model.predict(ev[use].astype(float)), dtype=float)


def predict_models(
    ds: pd.DataFrame, eval_date: date, *, k_perm: int = spec.K_PERM
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Predictions of every model for the input-eligible rows of ``eval_date``.

    Training rows follow rule A20 (``label_ok``, ``label_pub_date <= eval_date``, earlier dates).
    Returns a wide frame ``decision_date, ticker, corp_code, y_hat_pers, y_hat_<model>...`` and
    training row counts.
    """
    tr, ev = train._split(ds, eval_date)
    if len(tr) == 0 or len(ev) == 0:
        raise ValueError("no training rows or no evaluation rows")
    out = pd.DataFrame(
        {
            "decision_date": ev["decision_date"].to_numpy(),
            "ticker": ev["ticker"].to_numpy(),
            "corp_code": ev["corp_code"].to_numpy(),
            "y_hat_pers": ev["oi_ttm"].to_numpy(dtype=float),
        }
    )
    for name in (MODEL_F, MODEL_FD, MODEL_FM):
        cols, cats = columns_for(name)
        out[f"y_hat_{name}"] = fit_predict_hgb(tr, ev, cols, cats)
    cols, cats = columns_for(MODEL_FD)
    for k in range(k_perm):
        dsk = permute_disclosure(ds, k)
        trk, evk = train._split(dsk, eval_date)
        out[f"y_hat_{perm_name(k)}"] = fit_predict_hgb(trk, evk, cols, cats)
    counts = {"n_train": int(len(tr)), "n_eval": int(len(ev))}
    return out, counts


def check_train_dates(ds: pd.DataFrame, eval_date: date) -> None:
    """Rows used for training must lie in 2016-03..2025-06 and before ``eval_date``."""
    tr, _ = train._split(ds, eval_date)
    d = {seal._to_date(x) for x in tr["decision_date"].unique()}
    bad = sorted(d - set(spec.TRAIN_DATES))
    if bad:
        raise seal.SealViolation(
            "training rows outside 2016-03..2025-06: " + ", ".join(x.isoformat() for x in bad)
        )
