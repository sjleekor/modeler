"""Record-only evaluation of the control baskets on given price / index inputs.

Same return window (D close -> next grid date close), the same K200 return, the same holding-return,
drift, one-way-turnover and cost functions as the forward job (``_03_kr_next.evaluate``; 65bp x
one-way turnover on drifted weights, first build 1.0). A skipped grid point (no counting record)
leaves the previous target as the holding and the drift runs over the longer span, as in
``forward._compute``. Never calls the frozen forward evaluator and reads no labels.

Entry rule: names whose entry close is halted / missing have no return (``holding_returns``) and are
excluded with weights renormalised. The forward job additionally drops names whose c1 label kind is
``untradable`` (upper-limit lock at the D close); that set is passed as ``untradable[D]``
(:func:`inputs.load_untradable` takes it from the frozen label function).

Point states follow the forward job too: a point is ``matured`` one session after ``next_d`` (the
index arrives a session late), and a point whose K200 close is still missing 20 sessions after
``next_d`` is ``missing`` and leaves the previous target as the holding. :func:`reconcile_g`
compares the G columns with the official ``points.parquet`` and refuses any difference.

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
from modeler.models._03_kr_next import forward as fw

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
    sessions: Sequence[date],
    untradable: Mapping[date, set[str]] | None = None, cost_rt: float = ev.COST_ROUND_TRIP,
    data_date: date | None = None,
) -> list[dict[str, Any]]:
    """One row per grid point (``state`` = ``matured`` | ``pending`` | ``missing``), sorted by ``d``.

    ``closes``: ``trade_date, ticker, close, is_halted`` (one vintage). ``data_date`` defaults to the
    last close date; a point whose D is after it is dropped. ``matured`` = the session after
    ``next_d`` is on or before ``data_date`` and both dates have a K200 close (forward job rule).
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
        has_index = p.next_d is not None and p.d in k200 and p.next_d in k200
        matured_at = fw.maturity(sessions, p.next_d) if p.next_d is not None else None
        deadline = (fw.maturity(sessions, p.next_d, fw.BENCH_MISSING_SESSIONS)
                    if p.next_d is not None else None)
        if deadline is not None and deadline <= data_date and not has_index:
            rows.append({**row, "state": "missing"})  # the older target stays the holding
            continue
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
        ready = has_index and matured_at is not None and matured_at <= data_date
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


class ReconcileError(RuntimeError):
    """The G recomputed here differs from the official forward points."""


#: block column -> official ``points.parquet`` column (the judgement basket G)
G_COLUMNS = {"g_gross": "gross", "bench": "bench", "g_cost": "cost", "g_turnover": "turnover",
             "g_net": "g", "g_excluded_weight": "excluded_weight"}


def reconcile_g(
    rows: Sequence[Mapping[str, Any]], official: pl.DataFrame, tol: float = 1e-12
) -> dict[str, Any]:
    """Refuse unless G recomputed here equals the official points on every matured grid date.

    ``official`` = the forward job's ``points.parquet`` (:func:`forward.read_points`); the latest
    revision per grid date counts. The two sets of matured dates must be equal and each value of
    :data:`G_COLUMNS` within ``tol``. This pins closes, K200, the entry rule and the drift to the
    judgement's, so (b), (b′) and (c) are measured with the same ruler.
    """
    last = (official.sort("grid_date", "revision")
            .unique(subset=["grid_date"], keep="last", maintain_order=True)
            .filter(pl.col("status") == "matured"))
    want = {r["grid_date"]: r for r in last.iter_rows(named=True)}
    got = {r["D"]: r for r in rows if r["state"] == "matured"}
    if set(want) != set(got):
        raise ReconcileError(f"matured points differ: official {sorted(map(str, want))}, "
                             f"here {sorted(map(str, got))}")
    worst = 0.0
    for d in sorted(got):
        for mine, theirs in G_COLUMNS.items():
            a, b = got[d][mine], want[d][theirs]
            if a is None or b is None or math.isnan(a) or math.isnan(b) or abs(a - b) > tol:
                raise ReconcileError(f"D={d}: {mine}={a} but official {theirs}={b}")
            worst = max(worst, abs(a - b))
    return {"n_points": len(got), "max_abs_diff": worst, "tolerance": tol}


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
