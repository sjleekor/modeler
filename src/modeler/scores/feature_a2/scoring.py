"""A-2 statistics (preregistration sections 5.4, 6.2, 6.3). Pure functions over saved predictions.

Nothing here reads a label file or the lake. Labels come in as a frame the caller supplies
(``decision_date, ticker, label_ok, y_clip``); until the 2027-11 scoring only synthetic data goes
through these functions. The basket overlap uses research A stage 2's rules unchanged
(``flag_universe`` drop order, ``add_signals`` signal ``M = y_hat * A_t / mcap_u``, ``pick_top``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from modeler.scores.earnings_a import seal, stage2
from modeler.scores.feature_a2 import models, spec

KEYS = ["decision_date", "ticker"]
COVERAGE_COLUMNS = ("ob_ratio", "cust_top_pct", "ct_ratio_4q")


def _col(model: str) -> str:
    return f"y_hat_{model}"


def join_scored(
    pred: pd.DataFrame,
    labels: pd.DataFrame,
    model_list: Sequence[str],
    *,
    y_col: str = "y_clip",
) -> pd.DataFrame:
    """Rows with a label and a prediction from every model in ``model_list`` (same rows for all)."""
    p = pred.copy()
    p["_d"] = p["decision_date"].map(seal._to_date)
    lab = labels[["decision_date", "ticker", "label_ok", y_col]].copy()
    lab["_d"] = lab["decision_date"].map(seal._to_date)
    lab = lab.drop(columns="decision_date")
    if lab.duplicated(["_d", "ticker"]).any() or p.duplicated(["_d", "ticker"]).any():
        raise ValueError("more than one row per (date, ticker)")
    df = p.merge(lab, on=["_d", "ticker"], how="inner")
    keep = df["label_ok"].fillna(False).astype(bool) & df[y_col].notna()
    for m in model_list:
        keep &= df[_col(m)].notna()
    out = df.loc[keep].reset_index(drop=True)
    return out.rename(columns={y_col: "y"})


def abs_err(df: pd.DataFrame, model: str) -> pd.Series:
    return (df["y"] - df[_col(model)]).abs()


def firm_d(df: pd.DataFrame, base: str = models.MODEL_F, alt: str = models.MODEL_FD) -> pd.Series:
    """Per-firm ``d = |y - base| - |y - alt|``; positive means ``alt`` is closer."""
    return abs_err(df, base) - abs_err(df, alt)


def mae_by_date(df: pd.DataFrame, model: str) -> pd.Series:
    e = abs_err(df, model)
    return e.groupby(df["_d"]).mean()


def r_by_date(df: pd.DataFrame, num: str = models.MODEL_FD, den: str = models.MODEL_F) -> pd.Series:
    """``MAE(num) / MAE(den)`` per decision date, firms weighted equally within the date."""
    return mae_by_date(df, num) / mae_by_date(df, den)


def r_equal_date_mean(r_dates: pd.Series) -> float:
    """Mean of per-date R with dates weighted equally (record-only for past periods)."""
    return float(r_dates.mean())


def coverage_mask(inputs: pd.DataFrame) -> pd.Series:
    """R_cov rows (6.2): any of ob_ratio, cust_top_pct, ct_ratio_4q has a value at the date.

    ``ct_ratio_4q = 0`` counts as a value. The mask is known at the decision date.
    """
    return inputs[list(COVERAGE_COLUMNS)].notna().any(axis=1)


def coverage_mask_alt(inputs: pd.DataFrame) -> pd.Series:
    """Record-only variant of R_cov: ``ct_n_4q > 0`` instead of "``ct_ratio_4q`` is not null".

    Read literally, "ct_ratio_4q = 0 counts as a value" makes almost every row covered (99.7% at
    2026-09-30, because 0 is the value when no filing qualifies), while the preregistration expects
    35-48%. This variant, which matches that expectation (45.6% at 2026-09-30), is reported next
    to the literal mask and never decides a sentence.
    """
    return (
        inputs["ob_ratio"].notna()
        | inputs["cust_top_pct"].notna()
        | (inputs["ct_n_4q"].fillna(0) > 0)
    )


def contract_subset_mask(inputs: pd.DataFrame) -> pd.Series:
    """Record-only subset (3): any supply contract filing within the last 8 quarters."""
    return inputs["ct_n_8q_any"].fillna(0) > 0


def merge_flags(df: pd.DataFrame, inputs: pd.DataFrame) -> pd.DataFrame:
    """Attach ``cov`` and ``ct_subset`` flags from the inputs frame."""
    flags = inputs[KEYS].copy()
    flags["decision_date"] = flags["decision_date"].map(seal._to_date)
    flags["cov"] = coverage_mask(inputs).to_numpy()
    flags["cov_alt"] = coverage_mask_alt(inputs).to_numpy()
    flags["ct_subset"] = contract_subset_mask(inputs).to_numpy()
    flags = flags.rename(columns={"decision_date": "_d"})
    return df.merge(flags, on=["_d", "ticker"], how="left", validate="1:1")


def bootstrap_ratio(
    firm_codes: np.ndarray,
    e_num: np.ndarray,
    e_den: np.ndarray,
    *,
    seed: int = spec.BOOT_SEED,
    draws: int = spec.BOOT_DRAWS,
    alpha: float = spec.BOOT_ALPHA,
    chunk: int = 500,
) -> dict[str, float]:
    """Firm-cluster bootstrap of ``sum(e_num) / sum(e_den)`` (research A's resampling scheme).

    Firms are resampled with replacement (multinomial counts); with one decision date a firm is
    one row and the ratio is the MAE ratio. Returns the point ratio and the two-sided
    ``1 - alpha`` percentile interval. The interval is conditional on the observed decision date(s).
    """
    _, inv = np.unique(firm_codes, return_inverse=True)
    n_firms = int(inv.max()) + 1
    sn = np.bincount(inv, weights=e_num, minlength=n_firms)
    sd = np.bincount(inv, weights=e_den, minlength=n_firms)
    rng = np.random.default_rng(seed)
    probs = np.full(n_firms, 1.0 / n_firms)
    stats = np.empty(draws)
    done = 0
    while done < draws:
        k = min(chunk, draws - done)
        counts = rng.multinomial(n_firms, probs, size=k).astype(float)
        stats[done : done + k] = (counts @ sn) / (counts @ sd)
        done += k
    return {
        "ratio": float(e_num.sum() / e_den.sum()),
        "lo": float(np.percentile(stats, 100 * alpha / 2)),
        "hi": float(np.percentile(stats, 100 * (1 - alpha / 2))),
        "draws": int(draws),
        "seed": int(seed),
        "n_firms": n_firms,
    }


def r_with_interval(
    df: pd.DataFrame,
    num: str = models.MODEL_FD,
    den: str = models.MODEL_F,
    *,
    seed: int = spec.BOOT_SEED,
    draws: int = spec.BOOT_DRAWS,
) -> dict[str, Any]:
    """R and its bootstrap interval for a single decision date (6.2) or a pooled record."""
    e_num, e_den = abs_err(df, num).to_numpy(), abs_err(df, den).to_numpy()
    key = df["corp_code"].fillna(df["ticker"]).to_numpy()
    out = bootstrap_ratio(key, e_num, e_den, seed=seed, draws=draws)
    out["n_rows"] = int(len(df))
    return out


def perm_ratios(df: pd.DataFrame, k_perm: int = spec.K_PERM) -> np.ndarray:
    """``R_P(k) = MAE(F+P(k)) / MAE(F)`` for k = 0..K-1 (one decision date)."""
    base = abs_err(df, models.MODEL_F).mean()
    return np.array(
        [abs_err(df, models.perm_name(k)).mean() / base for k in range(k_perm)], dtype=float
    )


def read_verdict(r: float, r_hi: float, perm_r: np.ndarray, r_fm: float) -> dict[str, Any]:
    """Section 6.2 table: which sentence applies. The category stays "미정" in every case.

    Row 1 needs all of: ``R <= 0.98``; R smaller than all but at most 2 of the 50 permutation Rs
    (``count(R_P < R) <= 2``); bootstrap upper end ``< 1.00``; ``R <= R_FM - 0.01``.
    """
    n_smaller = int((perm_r < r).sum())
    cond = {
        "r_le_0_98": bool(r <= spec.R_MIN_IMPROVEMENT),
        "perm_rank_ok": bool(n_smaller <= spec.R_PERM_MAX_SMALLER),
        "boot_upper_lt_1": bool(r_hi < 1.0),
        "fm_margin_ok": bool(r_fm - r >= spec.R_FM_MARGIN - 1e-12),
    }
    if all(cond.values()):
        row = "observed_improvement"
    elif cond["r_le_0_98"]:
        row = "improvement_maybe_content_free"
    elif r < 1.0:
        row = "below_minimum_improvement"
    else:
        row = "no_improvement"
    return {
        "row": row,
        "conditions": cond,
        "n_perm_smaller_than_r": n_smaller,
        "n_perm": int(len(perm_r)),
        "category": "미정",
    }


def per_date_table(df: pd.DataFrame, model_list: Sequence[str]) -> pd.DataFrame:
    """Per decision date: n rows and MAE of every model, plus R of F+D (record)."""
    rows = []
    for d, g in df.groupby("_d"):
        rec: dict[str, Any] = {"decision_date": d.isoformat(), "n": int(len(g))}
        for m in model_list:
            rec[f"mae_{m}"] = float(abs_err(g, m).mean())
        rec["R_FD"] = rec[f"mae_{models.MODEL_FD}"] / rec[f"mae_{models.MODEL_F}"]
        rows.append(rec)
    return pd.DataFrame(rows)


def subset_r(df: pd.DataFrame, mask: pd.Series, name: str, **kw: Any) -> dict[str, Any]:
    """R and interval on a subset of the scored rows (R_cov or the contract subset)."""
    sub = df.loc[mask.fillna(False).to_numpy()]
    if len(sub) == 0:
        return {"name": name, "n_rows": 0, "ratio": None}
    out = r_with_interval(sub, **kw)
    out["name"] = name
    return out


# ---------------------------------------------------------------------------
# 6.3: how much the predictions move (label-free)
# ---------------------------------------------------------------------------


def stage2_universe(
    feats_t: pd.DataFrame,
    info_u: pd.DataFrame,
    co_mcap: pd.DataFrame,
    y_hat: pd.Series,
    y_hat_pers: pd.Series,
) -> pd.DataFrame:
    """Research A's ``assemble`` for one model's predictions (index of ``y_hat`` is the ticker)."""
    preds = pd.DataFrame(
        {
            "ticker": y_hat.index.to_numpy(),
            "y_hat_hgb": y_hat.to_numpy(dtype=float),
            "y_hat_pers": y_hat_pers.reindex(y_hat.index).to_numpy(dtype=float),
        }
    )
    return stage2.assemble(feats_t, info_u, co_mcap, preds)


def basket(uni: pd.DataFrame, n: int = stage2.BASKET_N) -> list[str]:
    """Top ``n`` tickers by signal M among rows still in stage 2 (ties ticker ascending)."""
    ok = uni[uni["in_stage2"]]
    return pick_tickers(ok, n)


def pick_tickers(ok: pd.DataFrame, n: int) -> list[str]:
    return stage2.pick_top(ok, "M", n)["ticker"].tolist()


def spearman(a: pd.Series, b: pd.Series) -> float:
    """Spearman rank correlation of two aligned series on rows where both are finite."""
    both = pd.concat([a, b], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(both) < 3:
        return float("nan")
    ra, rb = both.iloc[:, 0].rank(), both.iloc[:, 1].rank()
    return float(np.corrcoef(ra, rb)[0, 1])


def overlap_report(
    feats_t: pd.DataFrame,
    info_u: pd.DataFrame,
    co_mcap: pd.DataFrame,
    pred: pd.DataFrame,
    *,
    k_perm: int = spec.K_PERM,
) -> dict[str, Any]:
    """F vs F+D overlap and Spearman, and the F vs F+P(k) overlap distribution (one decision date).

    ``pred`` is the saved prediction frame (``ticker, y_hat_pers, y_hat_<model>``). Each model goes
    through stage 2's own row rules; the Spearman uses the rows both models keep.
    """
    idx = pred.set_index("ticker")
    pers = idx["y_hat_pers"]
    unis = {
        name: stage2_universe(feats_t, info_u, co_mcap, idx[_col(name)], pers)
        for name in models.model_names(k_perm)
    }
    sets = {name: set(basket(u)) for name, u in unis.items()}
    f_set = sets[models.MODEL_F]
    ov = {name: len(f_set & s) for name, s in sets.items() if name != models.MODEL_F}
    perm_ov = np.array([ov[models.perm_name(k)] for k in range(k_perm)], dtype=int)
    both = unis[models.MODEL_F]["in_stage2"] & unis[models.MODEL_FD]["in_stage2"]
    f_u = unis[models.MODEL_F].set_index("ticker")
    d_u = unis[models.MODEL_FD].set_index("ticker")
    keep = f_u.index[both.to_numpy()]
    rho = spearman(f_u.loc[keep, "y_hat_hgb"], d_u.loc[keep, "y_hat_hgb"])
    fd = ov[models.MODEL_FD]
    return {
        "basket_size": stage2.BASKET_N,
        "overlap_F_FD": int(fd),
        "overlap_F_FM": int(ov[models.MODEL_FM]),
        "spearman_F_FD": rho,
        "spearman_rows": int(len(keep)),
        "n_in_stage2": {n: int(u["in_stage2"].sum()) for n, u in unis.items() if n in ("F", "FD")},
        "perm_overlap": {
            "values": [int(v) for v in perm_ov],
            "min": int(perm_ov.min()),
            "median": float(np.median(perm_ov)),
            "max": int(perm_ov.max()),
            "n_le_fd": int((perm_ov <= fd).sum()),
            "n_ge_fd": int((perm_ov >= fd).sum()),
        },
        "not_a_candidate_ge_27": bool(fd >= spec.OVERLAP_NO_CANDIDATE),
    }
