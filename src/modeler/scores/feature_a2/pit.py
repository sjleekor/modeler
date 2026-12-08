"""Point-in-time guard for A-2 inputs (preregistration section 4.4, test 2).

Every source row an input value is computed from carries ``available_from`` (the next KRX
trading day after the filing). For decision date ``t`` a row may be read only when
``available_from <= t``. ``use`` is called on each frame right before it feeds a computation and
raises ``PitViolation`` when a single row is later than ``t``. The check mirrors research A's
guard style: it fails loudly instead of filtering silently.
"""

from __future__ import annotations

import pandas as pd


class PitViolation(RuntimeError):
    """A row with ``available_from`` after the decision date was read."""


def select_available(
    frame: pd.DataFrame, t: pd.Timestamp, col: str = "available_from"
) -> pd.DataFrame:
    """Rows with ``available_from <= t`` (rows with a missing date are never available)."""
    return frame.loc[frame[col] <= t]


def use(
    frame: pd.DataFrame, t: pd.Timestamp, name: str, col: str = "available_from"
) -> pd.DataFrame:
    """Return ``frame`` unchanged after checking that no row is later than ``t``.

    Rows with a missing ``available_from`` also fail: an undated row cannot be placed in time.
    """
    if col not in frame.columns:
        raise PitViolation(f"{name}: column {col!r} missing; cannot verify availability")
    dates = frame[col]
    n_null = int(dates.isna().sum())
    if n_null:
        raise PitViolation(f"{name}: {n_null} row(s) without {col}")
    late = dates > t
    if bool(late.any()):
        raise PitViolation(
            f"{name}: {int(late.sum())} row(s) with {col} after {pd.Timestamp(t).date().isoformat()}"
            f" (latest {pd.Timestamp(dates.max()).date().isoformat()})"
        )
    return frame
