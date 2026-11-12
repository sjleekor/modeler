"""Baskets (b), (b′), (c) over U*, built with the frozen G functions of ``_03_kr_next.evaluate``.

* (b)  U* cap-weighted, 10% cap by water-filling — :func:`evaluate.cap_weights` (fewer than 10 names:
  equal weight, the same rule as G).
* (b′) U* cap-weighted without a cap — ``cap_weights(cap=1.0)`` (never binds, so proportional).
* (c)  the top 30 of U* by the ledger rank (P6 §9.1 rules via :func:`evaluate.build_basket`:
  exactly 30, a previous (c) holding stays while its U* rank is within 90, cap 10%).

Market caps are the ledger's ``mcap_krx`` (= ``exp(mcap_krx_log)``), as in G. Rank order is the
ledger ``rank`` with non-U* names skipped; the score is replaced by ``-rank`` before calling
``build_basket`` so that its own sort (score, tv20, ticker) reproduces exactly that order.
"""

from __future__ import annotations

from collections.abc import Mapping

import polars as pl

from modeler.models._03_kr_next import evaluate as ev


def _mcap(ustar: pl.DataFrame) -> dict[str, float | None]:
    return dict(zip(ustar["ticker"].to_list(), ustar["mcap_krx"].to_list(), strict=True))


def basket_b(ustar: pl.DataFrame) -> dict[str, float]:
    """(b) simple holding of all of U*, capped 10%."""
    return ev.cap_weights(_mcap(ustar), cap=ev.WEIGHT_CAP)


def basket_b_prime(ustar: pl.DataFrame) -> dict[str, float]:
    """(b′) market-cap proportional, no cap."""
    return ev.cap_weights(_mcap(ustar), cap=1.0)


def basket_c(prev: Mapping[str, float] | None, ustar: pl.DataFrame) -> dict[str, float]:
    """(c) model basket inside U*. ``prev`` = the previous valid grid point's (c) target (or None)."""
    ranked = ustar.sort("rank")
    cands = ranked.select(
        "ticker",
        (-pl.col("rank").cast(pl.Float64)).alias("score"),
        pl.lit(0.0).alias("tv20"),
        pl.col("mcap_krx").alias("mcap"),
    )
    return ev.build_basket(prev, cands, k=ev.BASKET_K, k_out=ev.BASKET_K_OUT, cap=ev.WEIGHT_CAP)


def build_all(prev_c: Mapping[str, float] | None, ustar: pl.DataFrame) -> dict[str, dict[str, float]]:
    """``{"b": ..., "bprime": ..., "c": ...}`` for one grid date (empty U* gives empty baskets)."""
    if ustar.height == 0:
        return {"b": {}, "bprime": {}, "c": {}}
    return {"b": basket_b(ustar), "bprime": basket_b_prime(ustar), "c": basket_c(prev_c, ustar)}
