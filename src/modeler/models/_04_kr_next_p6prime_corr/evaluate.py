"""Record-only evaluation of the control baskets on given price / index inputs.

Same return window (D close -> next grid date close), the same K200 return, the same holding-return,
drift, one-way-turnover and cost functions as the forward job (``_03_kr_next.evaluate``; 65bp x
one-way turnover on drifted weights, first build 1.0). A skipped grid point (no counting record)
leaves the previous target as the holding and the drift runs over the longer span, as in
``forward._compute``. Never calls the frozen forward evaluator and reads no labels.

Entry rule: names whose entry close is halted / missing have no return (``holding_returns``) and are
excluded with weights renormalised. The forward job additionally drops names whose c1 label kind is
``untradable`` (upper-limit lock at the D close); that set comes from labels, which this module
does not read — pass it as ``untradable[D]`` to apply the same rule (default: none).

Wording: the values are records and make no judgement sentence. ``NOTE`` holds the only allowed one.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import polars as pl

from modeler.models._03_kr_next import evaluate as ev

BASKET_NAMES = ("b", "bprime", "c", "g")  # g = the P6′ judgement basket (ledger basket.parquet)
NOTE = (
    "기록용 값이다. 판정·중단·운영 후보 결정에 쓰지 않고 판정 문장을 만들지 않는다. "
    "c_gross − b_gross가 0 근처여도 쓸 수 있는 문장은 '추가 선별력을 확인하지 못했다'뿐이다."
)


@dataclass(frozen=True)
class PointInput:
    d: date
    next_d: date | None
    targets: Mapping[str, Mapping[str, float]]  # basket name -> target weights at D (b, bprime, c, g)


def _sub(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def evaluate_points(
    points: Sequence[PointInput], *, closes: pl.DataFrame, k200: Mapping[date, float],
    untradable: Mapping[date, set[str]] | None = None, cost_rt: float = ev.COST_ROUND_TRIP,
    data_date: date | None = None,
) -> list[dict[str, Any]]:
    """One row per grid point (``state`` = ``matured`` | ``pending``), points sorted by ``d``.

    ``closes``: ``trade_date, ticker, close, is_halted`` (one vintage). ``data_date`` defaults to the
    last close date; a point whose D is after it is dropped, and a point is ``matured`` only when
    both D and ``next_d`` have a K200 close and ``next_d <= data_date``.
    """
    untradable = untradable or {}
    if data_date is None:
        data_date = closes["trade_date"].max()
    closes = closes.filter(pl.col("trade_date") <= data_date)
    prev: dict[str, tuple[date, dict[str, float]]] = {}
    rows: list[dict[str, Any]] = []
    for p in sorted(points, key=lambda x: x.d):
        if p.d > data_date:
            break
        row: dict[str, Any] = {"D": p.d, "next_D": p.next_d, "note": NOTE}
        turn: dict[str, float] = {}
        for name, target in p.targets.items():
            target = dict(target)
            if name not in prev:
                turn[name] = 1.0
            else:
                pd_, pw = prev[name]
                hr = ev.holding_returns(closes, pd_, p.d, list(pw))
                turn[name] = ev.one_way_turnover(target, ev.drift(pw, hr))
            prev[name] = (p.d, target)
            row[f"{name}_turnover"] = turn[name]
            row[f"{name}_n"] = len(target)
        ready = (p.next_d is not None and p.next_d <= data_date
                 and p.d in k200 and p.next_d in k200)
        row["state"] = "matured" if ready else "pending"
        if ready:
            assert p.next_d is not None
            bench = k200[p.next_d] / k200[p.d] - 1.0
            names = sorted({t for tg in p.targets.values() for t in tg})
            hold = ev.holding_returns(closes, p.d, p.next_d, names)
            hold = {**hold, **dict.fromkeys(untradable.get(p.d, ()))}
            row["bench"] = bench
            for name, target in p.targets.items():
                gp = ev.g_point(dict(target), hold, bench, turn[name], cost_rt)
                row[f"{name}_gross"] = gp["gross"]
                row[f"{name}_cost"] = gp["cost"]
                row[f"{name}_net"] = gp["g"]  # gross - bench - cost
                row[f"{name}_excluded_weight"] = gp["excluded_weight"]
            row.update(_derived(row, p))
        rows.append(row)
    return rows


def _derived(row: Mapping[str, Any], p: PointInput) -> dict[str, Any]:
    g = row.get
    out: dict[str, Any] = {
        "c_minus_b_gross": _sub(g("c_gross"), g("b_gross")),
        "c_minus_b_cost": _sub(g("c_cost"), g("b_cost")),
        "c_minus_b_net": _sub(g("c_net"), g("b_net")),
        "b_minus_bench_gross": _sub(g("b_gross"), g("bench")),
        "bprime_minus_bench_gross": _sub(g("bprime_gross"), g("bench")),
        "b_minus_bprime_gross": _sub(g("b_gross"), g("bprime_gross")),
        "c_minus_g_gross": _sub(g("c_gross"), g("g_gross")),
    }
    # c_net_excess = (c_gross - b_gross) + (b_gross - bench) - c_cost  (block §3 identity)
    parts = (out["c_minus_b_gross"], out["b_minus_bench_gross"], g("c_cost"))
    out["identity_residual"] = (None if g("c_net") is None or any(x is None for x in parts)
                                else g("c_net") - (parts[0] + parts[1] - parts[2]))
    tc, tg = set(p.targets.get("c", ())), set(p.targets.get("g", ()))
    out["n_overlap_c_g"] = len(tc & tg)
    return out


REPORTED = ("c_minus_b_gross", "c_minus_b_cost", "c_minus_b_net", "b_minus_bench_gross", "b_cost",
            "bprime_minus_bench_gross", "bprime_cost", "b_minus_bprime_gross", "c_minus_g_gross",
            "c_turnover", "b_turnover", "n_overlap_c_g")


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Mean and point count of each reported value over matured points (no test, no verdict)."""
    matured = [r for r in rows if r.get("state") == "matured"]
    out: dict[str, Any] = {"n_points": len(rows), "n_matured": len(matured), "note": NOTE}
    for key in REPORTED:
        vals = [r[key] for r in matured if r.get(key) is not None
                and not (isinstance(r[key], float) and math.isnan(r[key]))]
        out[key] = {"mean": (sum(vals) / len(vals)) if vals else None, "n": len(vals)}
    return out
