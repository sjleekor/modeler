"""Small synthetic tables in the shape of the real interp / contract / v4p sources."""

from __future__ import annotations

import numpy as np
import pandas as pd

from modeler.scores.feature_a2.inputs import InputBuilder, Sources

T = pd.Timestamp("2025-06-30")
D = pd.Timestamp


def doc(rcept, corp, af, period_end, ob="ok", cust="ok"):
    return {
        "rcept_no": rcept,
        "corp_code": corp,
        "available_from": D(af),
        "report_nm": f"사업보고서 ({D(period_end):%Y.%m})",
        "period_end": D(period_end),
        "ob_doc": ob,
        "cust_doc": cust,
    }


def ob_row(rcept, af, kind, table_idx, row_idx, amt):
    return {
        "rcept_no": rcept,
        "available_from": D(af),
        "table_idx": table_idx,
        "row_idx": row_idx,
        "row_kind": kind,
        "backlog_amt_krw": amt,
    }


def cu_row(
    rcept, af, scope, name, amt=np.nan, ratio=np.nan, kind="item", rel=0, row_idx=0, table_idx=0
):
    return {
        "rcept_no": rcept,
        "available_from": D(af),
        "table_idx": table_idx,
        "row_idx": row_idx,
        "row_kind": kind,
        "scope": scope,
        "period_rel": rel,
        "name_raw": name,
        "amount_krw": amt,
        "ratio_pct": ratio,
    }


def event(rcept, corp, af, amount, ratio, large_corp=None, sub=None):
    return {
        "rcept_no": rcept,
        "corp_code": corp,
        "available_from": D(af),
        "amount": amount,
        "ratio_pct": ratio,
        "large_corp": large_corp,
        "subsidiary_notice": sub,
    }


def sales_row(ticker, basis, pe, ttm, af="2025-03-20", complete=True):
    pe = D(pe)
    return {
        "ticker": ticker,
        "fs_basis": basis,
        "pe_month": pe.year * 12 + pe.month - 1,
        "available_from": D(af),
        "standalone_value": ttm / 4,
        "ttm_value": ttm,
        "ttm_complete": complete,
        "ttm_available_from": D(af),
    }


def frames(docs=(), ob=(), cust=(), ev=(), sales=()):
    ev_cols = [
        "rcept_no",
        "corp_code",
        "available_from",
        "amount",
        "ratio_pct",
        "large_corp",
        "subsidiary_notice",
    ]
    return Sources(
        docs=pd.DataFrame(list(docs), columns=list(doc("x", "c", "2020-01-01", "2019-12-31"))),
        ob_rows=pd.DataFrame(list(ob), columns=list(ob_row("x", "2020-01-01", "item", 0, 0, 1.0))),
        cust_rows=pd.DataFrame(list(cust), columns=list(cu_row("x", "2020-01-01", "consol", "n"))),
        events=pd.DataFrame(list(ev), columns=ev_cols),
        sales=pd.DataFrame(list(sales), columns=list(sales_row("t", "CFS", "2024-12-31", 1.0))),
    )


def base(rows):
    """rows: (ticker, corp, basis, a_t, rev_ttm)."""
    return pd.DataFrame(
        [
            {
                "decision_date": T.date(),
                "ticker": tk,
                "corp_code": c,
                "basis": bs,
                "a_t": a,
                "rev_ttm": r,
            }
            for tk, c, bs, a, r in rows
        ]
    )


def build(src, rows, t=T):
    return InputBuilder(src).build_date(t, base(rows)).set_index("ticker")
