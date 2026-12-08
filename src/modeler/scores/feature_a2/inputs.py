"""A-2 disclosure inputs (preregistration 03_a2 sections 4.2-4.4). Label-free.

For every (decision date t, firm) of research A's universe rows (``in_universe`` and
``input_eligible``) this module computes:

* ``ob_ratio`` / ``ob_status``: order backlog of the latest original business report available at
  ``t`` divided by that report's fiscal-year sales on the anchor ``basis`` side.
* ``cust_top_pct`` / ``cust_status``: largest customer share of the same report.
* ``ct_ratio_4q`` / ``ct_n_4q``: supply contracts of the last 365 days above the form threshold.
* ``bizrpt_age_m``: months from the report's fiscal period end to ``t``.

Nothing is filled except ``ct_ratio_4q = 0`` when no filing qualifies. Every source row goes
through :func:`modeler.scores.feature_a2.pit.use` before it is used, so a row with
``available_from > t`` stops the build. The supply contract frame never carries
``superseded_by`` and the correction tables are never opened.

Status categories (English codes of the preregistration's 있음 / 없음·못 찾음 / 못 읽음):
``present``, ``absent`` (no document or no section/candidate table), ``unreadable`` (template
not passed, unit unknown, no value, no denominator).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

from modeler.scores.feature_a2 import pit, spec

OB_REASON_PRESENT = "present"
OB_REASON_NO_DOC = "no_doc"
OB_REASON_NO_CANDIDATE = "no_candidate"
_ABSENT_REASONS = {OB_REASON_NO_DOC, OB_REASON_NO_CANDIDATE}

OUTPUT_COLUMNS = [
    "decision_date",
    "ticker",
    "corp_code",
    "basis",
    "doc_rcept_no",
    "doc_available_from",
    "doc_period_end",
    "bizrpt_age_m",
    "ob_ratio",
    "ob_status",
    "ob_reason",
    "ob_src",
    "cust_top_pct",
    "cust_status",
    "cust_reason",
    "cust_src",
    "cust_scope",
    "ct_ratio_4q",
    "ct_n_4q",
    "ct_n_qual_null_amount",
    "ct_n_excl_subsidiary",
    "ct_n_excl_ratio_null",
    "ct_n_window",
    "ct_n_8q_any",
    "ct_ttm_missing",
]


def status_of(reason: str) -> str:
    """Map a detailed reason to one of the three status categories."""
    if reason == OB_REASON_PRESENT:
        return spec.STATUS_PRESENT
    if reason in _ABSENT_REASONS:
        return spec.STATUS_ABSENT
    return spec.STATUS_UNREADABLE


def is_excluded_customer_name(name: Any) -> bool:
    """True for names such as 기타 / 그 외 / 합계 / 소계 / 계 (spec 4.2)."""
    if not isinstance(name, str):
        return False
    norm = re.sub(r"\s+", "", name)
    if norm.startswith(spec.CUSTOMER_EXCLUDED_PREFIXES):
        return True
    head = re.sub(r"[(\[（].*$", "", norm)
    return head in spec.CUSTOMER_EXCLUDED_EXACT


def accounting_tables(rows: pd.DataFrame) -> pd.Series:
    """True for rows of a customer table that holds any accounting-note row name (spec 4.2).

    The whole table goes: contract balances, receivables and allowances listed next to customer
    names are not sales. Every row of the table counts, whatever its period or kind.
    """
    if rows.empty:
        return pd.Series(False, index=rows.index)
    norm = rows["name_raw"].astype("string").str.replace(r"\s+", "", regex=True)
    hit = norm.str.contains(spec.CUSTOMER_ACCOUNTING_PATTERN, regex=True).fillna(False)
    key = [rows["rcept_no"], rows["table_idx"]]
    return hit.astype(bool).groupby(key).transform("any").astype(bool)


def mark_out_of_range(res: pd.DataFrame) -> None:
    """Impossible values become unreadable (spec 4.2, 12-08 decision before the freeze).

    A backlog below zero or a top customer above 100% of sales is a misread table or unit, not a
    firm property. The value goes, the reason reads ``out_of_range``; nothing is clipped.
    """
    for col, reason, src, bad in (
        ("ob_ratio", "ob_reason", "ob_src", res["ob_ratio"] < 0),
        ("cust_top_pct", "cust_reason", "cust_src", res["cust_top_pct"] > 100.0),
    ):
        bad = bad.fillna(False).astype(bool)
        res.loc[bad, col] = np.nan
        res.loc[bad, reason] = "out_of_range"
        res.loc[bad, src] = None
    res.loc[res["cust_reason"] == "out_of_range", "cust_scope"] = None


def contract_threshold(large_corp: pd.Series) -> pd.Series:
    """Threshold (percent) by filing form: KOSPI form has ``large_corp``, KOSDAQ form has none."""
    out = pd.Series(spec.THRESH_KOSDAQ_FORM, index=large_corp.index, dtype=float)
    has = large_corp.notna()
    out[has] = spec.THRESH_LARGE_CORP_NO
    out[has & (large_corp == spec.LARGE_CORP_YES)] = spec.THRESH_LARGE_CORP_YES
    return out


def _mi(s: pd.Series) -> pd.Series:
    return s.dt.year * 12 + s.dt.month - 1


@dataclass
class Sources:
    """Frames the builder reads. ``available_from`` columns are Timestamps."""

    docs: (
        pd.DataFrame
    )  # rcept_no, corp_code, available_from, report_nm, period_end, ob_doc, cust_doc
    ob_rows: pd.DataFrame
    cust_rows: pd.DataFrame
    events: pd.DataFrame
    sales: pd.DataFrame  # v4p revenue rows (features._metric_sources(rows)["rev"])
    file_sha256: dict[str, str] = field(default_factory=dict)
    files_read: list[str] = field(default_factory=list)


def _sales_ttm(
    sales_t: pd.DataFrame, ticker: pd.Series, basis: pd.Series, pe_idx: pd.Series
) -> pd.Series:
    """Fiscal-year sales (TTM at the fiscal year-end quarter) on ``basis``; non-positive -> NaN."""
    key = pd.DataFrame(
        {
            "ticker": ticker.to_numpy(),
            "fs_basis": basis.to_numpy(),
            "pe_month": pe_idx.astype("Int64").to_numpy(),
        }
    )
    right = sales_t[["ticker", "fs_basis", "pe_month", "ttm_value"]]
    right = right.assign(pe_month=right["pe_month"].astype("Int64"))
    m = key.merge(right, on=["ticker", "fs_basis", "pe_month"], how="left")
    v = pd.Series(m["ttm_value"].to_numpy(dtype=float), index=ticker.index)
    return v.where(v > 0)


class InputBuilder:
    """Build the A-2 inputs for one decision date at a time."""

    def __init__(self, src: Sources) -> None:
        self.src = src
        docs = src.docs[src.docs["corp_code"].notna()].copy()
        self._docs = docs
        ev = src.events
        if "superseded_by" in ev.columns:
            raise pit.PitViolation("events: superseded_by must not be loaded (section 4.4)")
        self._events = ev

    # -- selection -----------------------------------------------------------------------

    def _latest_docs(self, t: pd.Timestamp) -> pd.DataFrame:
        avail = pit.select_available(self._docs, t)
        pit.use(avail, t, "docs")
        order = ["available_from", "period_end", "rcept_no"]
        return avail.sort_values(order, kind="mergesort").drop_duplicates("corp_code", keep="last")

    def _sales_at(self, t: pd.Timestamp) -> pd.DataFrame:
        s = self.src.sales
        ok = s["ttm_complete"].astype("boolean").fillna(False).astype(bool)
        sel = s.loc[ok & (s["ttm_available_from"] <= t)]
        return pit.use(sel, t, "sales", col="ttm_available_from")

    # -- order backlog -------------------------------------------------------------------

    def _order_backlog(
        self, t: pd.Timestamp, b: pd.DataFrame, sales_t: pd.DataFrame
    ) -> pd.DataFrame:
        n = len(b)
        out = pd.DataFrame(
            {
                "ob_ratio": np.full(n, np.nan),
                "ob_reason": np.full(n, OB_REASON_NO_DOC, dtype=object),
                "ob_src": np.full(n, None, dtype=object),
            },
            index=b.index,
        )
        has_doc = b["doc_rcept_no"].notna()
        status = b["ob_doc"]
        out.loc[has_doc & (status == "no_candidate"), "ob_reason"] = OB_REASON_NO_CANDIDATE
        out.loc[has_doc & (status == "not_passed_template"), "ob_reason"] = "template_not_passed"
        out.loc[has_doc & (status == "unit_failed"), "ob_reason"] = "unit_failed"
        known = {"ok", "no_candidate", "not_passed_template", "unit_failed"}
        out.loc[has_doc & ~status.isin(known), "ob_reason"] = "doc_status_unknown"

        ok = has_doc & (status == "ok")
        if not ok.any():
            return out
        rcepts = set(b.loc[ok, "doc_rcept_no"])
        rows = self.src.ob_rows
        rows = rows.loc[rows["rcept_no"].isin(rcepts)]
        pit.use(rows, t, "ob_rows")
        tot = rows[rows["row_kind"] == "total"]
        has_total = set(tot["rcept_no"])
        tot_val = (
            tot[tot["backlog_amt_krw"].notna()]
            .sort_values(["rcept_no", "table_idx", "row_idx"], kind="mergesort")
            .drop_duplicates("rcept_no", keep="last")
            .set_index("rcept_no")["backlog_amt_krw"]
        )
        item_sum = (
            rows[(rows["row_kind"] == "item") & rows["backlog_amt_krw"].notna()]
            .groupby("rcept_no")["backlog_amt_krw"]
            .sum()
        )
        rc = b.loc[ok, "doc_rcept_no"]
        in_total = rc.isin(has_total)
        val = pd.Series(np.nan, index=rc.index)
        src = pd.Series(None, index=rc.index, dtype=object)
        reason = pd.Series("no_value", index=rc.index, dtype=object)
        # total row(s) exist: the last one with an amount; all empty -> unreadable, no item sum
        v_tot = rc.map(tot_val)
        t_hit = in_total & v_tot.notna()
        val[t_hit], src[t_hit] = v_tot[t_hit], "total"
        reason[in_total & v_tot.isna()] = "total_empty"
        # no total row at all: item sum
        v_item = rc.map(item_sum)
        i_hit = ~in_total & v_item.notna()
        val[i_hit], src[i_hit] = v_item[i_hit], "item_sum"
        got = val.notna()
        den = _sales_ttm(sales_t, b.loc[ok, "ticker"], b.loc[ok, "basis"], b.loc[ok, "pe_idx"])
        ratio = val / den
        reason[got & den.isna()] = "no_denominator"
        reason[got & den.notna()] = OB_REASON_PRESENT
        out.loc[ok, "ob_ratio"] = ratio.where(got & den.notna())
        out.loc[ok, "ob_reason"] = reason
        out.loc[ok, "ob_src"] = src.where(got)
        return out

    # -- customers -----------------------------------------------------------------------

    def _customers(self, t: pd.Timestamp, b: pd.DataFrame, sales_t: pd.DataFrame) -> pd.DataFrame:
        n = len(b)
        out = pd.DataFrame(
            {
                "cust_top_pct": np.full(n, np.nan),
                "cust_reason": np.full(n, OB_REASON_NO_DOC, dtype=object),
                "cust_src": np.full(n, None, dtype=object),
                "cust_scope": np.full(n, None, dtype=object),
            },
            index=b.index,
        )
        has_doc = b["doc_rcept_no"].notna()
        status = b["cust_doc"]
        out.loc[has_doc & (status == "no_candidate"), "cust_reason"] = OB_REASON_NO_CANDIDATE
        out.loc[has_doc & (status == "not_passed_template"), "cust_reason"] = "template_not_passed"
        out.loc[has_doc & (status == "unit_failed"), "cust_reason"] = "unit_failed"
        known = {"ok", "no_candidate", "not_passed_template", "unit_failed"}
        out.loc[has_doc & ~status.isin(known), "cust_reason"] = "doc_status_unknown"
        ok = has_doc & (status == "ok")
        if not ok.any():
            return out
        rcepts = set(b.loc[ok, "doc_rcept_no"])
        rows = self.src.cust_rows
        rows = rows.loc[rows["rcept_no"].isin(rcepts)]
        pit.use(rows, t, "cust_rows")
        acct = accounting_tables(rows)
        had_rows = set(rows["rcept_no"])
        rows = rows.loc[~acct]
        acct_only = had_rows - set(rows["rcept_no"])
        rows = rows[(rows["period_rel"] == 0) & (rows["row_kind"] == "item")]
        rows = rows.loc[~rows["name_raw"].map(is_excluded_customer_name).astype(bool)]
        g = rows.groupby(["rcept_no", "scope"]).agg(
            n_rows=("row_idx", "size"),
            ratio_max=("ratio_pct", "max"),
            amt_max=("amount_krw", "max"),
            n_ratio=("ratio_pct", "count"),
            n_amt=("amount_krw", "count"),
        )
        sub = b.loc[ok, ["doc_rcept_no", "ticker", "basis", "pe_idx"]].copy()
        pref = np.where(sub["basis"] == "CFS", "consol", "sep")
        other = np.where(sub["basis"] == "CFS", "sep", "consol")

        def lookup(scope: np.ndarray) -> pd.DataFrame:
            key = pd.MultiIndex.from_arrays([sub["doc_rcept_no"].to_numpy(), scope])
            return g.reindex(key).set_axis(sub.index)

        gp, go = lookup(pref), lookup(other)
        use_pref = gp["n_rows"].notna()
        use_other = ~use_pref & go["n_rows"].notna()
        chosen = gp.where(use_pref, go.where(use_other))
        scope = pd.Series(
            np.where(use_pref, pref, np.where(use_other, other, None)), index=sub.index
        )
        n_ratio = chosen["n_ratio"].fillna(0)
        n_amt = chosen["n_amt"].fillna(0)
        by_ratio = chosen["n_rows"].notna() & (n_ratio > 0)
        by_amt = chosen["n_rows"].notna() & ~by_ratio & (n_amt > 0)
        side = pd.Series(np.where(scope == "consol", "CFS", "OFS"), index=sub.index)
        den = _sales_ttm(sales_t, sub["ticker"], side, sub["pe_idx"])
        val = pd.Series(np.nan, index=sub.index)
        val[by_ratio] = chosen.loc[by_ratio, "ratio_max"]
        amt_ok = by_amt & den.notna()
        val[amt_ok] = chosen.loc[amt_ok, "amt_max"] / den[amt_ok] * 100.0
        reason = pd.Series("no_value", index=sub.index, dtype=object)
        reason[by_amt & den.isna()] = "no_denominator"
        reason[sub["doc_rcept_no"].isin(acct_only)] = "accounting_table_only"
        reason[val.notna()] = OB_REASON_PRESENT
        src = pd.Series(None, index=sub.index, dtype=object)
        src[by_ratio] = "ratio"
        src[amt_ok] = "amount"
        out.loc[ok, "cust_top_pct"] = val
        out.loc[ok, "cust_reason"] = reason
        out.loc[ok, "cust_src"] = src.where(val.notna())
        out.loc[ok, "cust_scope"] = scope.where(val.notna())
        return out

    # -- supply contracts ----------------------------------------------------------------

    def _contracts(self, t: pd.Timestamp, b: pd.DataFrame) -> pd.DataFrame:
        ev = pit.select_available(self._events, t)
        ev = ev.loc[ev["available_from"] > t - timedelta(days=spec.CONTRACT_WINDOW_8Q_DAYS)]
        pit.use(ev, t, "contract_events")
        ev = ev[ev["corp_code"].notna()].copy()
        d365 = t - timedelta(days=spec.CONTRACT_WINDOW_DAYS)
        in365 = ev["available_from"] > d365
        thr = contract_threshold(ev["large_corp"])
        is_sub = ev["subsidiary_notice"].notna()
        ratio_null = ev["ratio_pct"].isna()
        qual = in365 & ~is_sub & ~ratio_null & (ev["ratio_pct"] >= thr)
        ev = ev.assign(
            _w365=in365,
            _qual=qual,
            _excl_sub=in365 & is_sub,
            _excl_rnull=in365 & ~is_sub & ratio_null,
            _qual_null_amt=qual & ev["amount"].isna(),
            _amt=ev["amount"].where(qual),
        )
        g = ev.groupby("corp_code").agg(
            ct_n_window=("_w365", "sum"),
            ct_n_4q=("_qual", "sum"),
            ct_n_excl_subsidiary=("_excl_sub", "sum"),
            ct_n_excl_ratio_null=("_excl_rnull", "sum"),
            ct_n_qual_null_amount=("_qual_null_amt", "sum"),
            amt_sum=("_amt", lambda s: s.sum(min_count=1)),
            ct_n_8q_any=("rcept_no", "size"),
        )
        m = g.reindex(b["corp_code"]).set_axis(b.index)
        cnt_cols = [
            "ct_n_window",
            "ct_n_4q",
            "ct_n_excl_subsidiary",
            "ct_n_excl_ratio_null",
            "ct_n_qual_null_amount",
            "ct_n_8q_any",
        ]
        for c in cnt_cols:
            m[c] = m[c].fillna(0).astype(int)
        ttm_won = (b["rev_ttm"].astype(float) * b["a_t"].astype(float)).where(
            lambda s: np.isfinite(s) & (s > 0)
        )
        ratio = m["amt_sum"] / ttm_won
        m["ct_ratio_4q"] = np.where(m["ct_n_4q"] == 0, 0.0, ratio)
        m["ct_ttm_missing"] = (m["ct_n_4q"] > 0) & ttm_won.isna()
        return m.drop(columns="amt_sum")

    # -- one decision date ---------------------------------------------------------------

    def build_date(self, t: pd.Timestamp, base_t: pd.DataFrame) -> pd.DataFrame:
        """Inputs of the rows ``base_t`` (one decision date).

        ``base_t`` has ``decision_date, ticker, corp_code, basis, a_t, rev_ttm`` where ``rev_ttm``
        is research A's unclipped feature (sales / total assets).
        """
        t = pd.Timestamp(t)
        b = base_t.reset_index(drop=True).copy()
        latest = self._latest_docs(t)[
            ["corp_code", "rcept_no", "available_from", "period_end", "ob_doc", "cust_doc"]
        ].rename(
            columns={
                "rcept_no": "doc_rcept_no",
                "available_from": "doc_available_from",
                "period_end": "doc_period_end",
            }
        )
        b = b.merge(latest, on="corp_code", how="left")
        b["pe_idx"] = _mi(pd.to_datetime(b["doc_period_end"]))
        sales_t = self._sales_at(t)
        ob = self._order_backlog(t, b, sales_t)
        cu = self._customers(t, b, sales_t)
        ct = self._contracts(t, b)
        t_idx = t.year * 12 + t.month - 1
        res = pd.DataFrame(
            {
                "decision_date": b["decision_date"],
                "ticker": b["ticker"],
                "corp_code": b["corp_code"],
                "basis": b["basis"],
                "doc_rcept_no": b["doc_rcept_no"],
                "doc_available_from": b["doc_available_from"],
                "doc_period_end": b["doc_period_end"],
                "bizrpt_age_m": (t_idx - b["pe_idx"]).astype(float),
            }
        )
        res = pd.concat([res, ob, cu, ct], axis=1)
        mark_out_of_range(res)
        res["ob_status"] = res["ob_reason"].map(status_of)
        res["cust_status"] = res["cust_reason"].map(status_of)
        return res[OUTPUT_COLUMNS]


def build_inputs(
    builder: InputBuilder, base: pd.DataFrame, dates: list[Any]
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Inputs for every date in ``dates`` and one diagnostics record per date."""
    parts, diags = [], []
    key = pd.to_datetime(base["decision_date"])
    for d in dates:
        t = pd.Timestamp(d)
        sub = base.loc[(key == t).to_numpy()]
        if sub.empty:
            continue
        res = builder.build_date(t, sub)
        parts.append(res)
        diags.append(date_diagnostics(t, res))
    frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=OUTPUT_COLUMNS)
    return frame, diags


def _counts(s: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in s.value_counts(dropna=False).sort_index().items()}


def date_diagnostics(t: pd.Timestamp, r: pd.DataFrame) -> dict[str, Any]:
    """Counts only: status/reason mix, item-sum fallback share, excluded filings, coverage."""
    n = len(r)
    ob_present = r["ob_status"] == spec.STATUS_PRESENT
    ob_item = int((r["ob_src"] == "item_sum").sum())
    has_any = r[["ob_ratio", "cust_top_pct", "ct_ratio_4q"]].notna().any(axis=1)
    return {
        "decision_date": pd.Timestamp(t).date().isoformat(),
        "n_rows": int(n),
        "n_null_corp_code": int(r["corp_code"].isna().sum()),
        "n_with_doc": int(r["doc_rcept_no"].notna().sum()),
        "ob_status": _counts(r["ob_status"]),
        "ob_reason": _counts(r["ob_reason"]),
        "ob_src": _counts(r.loc[ob_present, "ob_src"]),
        "ob_item_sum_share_of_present": (
            ob_item / int(ob_present.sum()) if ob_present.any() else None
        ),
        "cust_status": _counts(r["cust_status"]),
        "cust_reason": _counts(r["cust_reason"]),
        "cust_src": _counts(r.loc[r["cust_status"] == spec.STATUS_PRESENT, "cust_src"]),
        "cust_scope": _counts(r.loc[r["cust_status"] == spec.STATUS_PRESENT, "cust_scope"]),
        "ct_firms_with_qualifying": int((r["ct_n_4q"] > 0).sum()),
        "ct_firms_ratio_present": int(r["ct_ratio_4q"].notna().sum()),
        "ct_firms_ratio_zero": int((r["ct_ratio_4q"] == 0).sum()),
        "ct_firms_ttm_missing": int(r["ct_ttm_missing"].sum()),
        "ct_filings_in_window": int(r["ct_n_window"].sum()),
        "ct_filings_qualifying": int(r["ct_n_4q"].sum()),
        "ct_filings_excluded_subsidiary": int(r["ct_n_excl_subsidiary"].sum()),
        "ct_filings_excluded_ratio_null": int(r["ct_n_excl_ratio_null"].sum()),
        "ct_filings_qualifying_null_amount": int(r["ct_n_qual_null_amount"].sum()),
        "ct_firms_with_filing_8q": int((r["ct_n_8q_any"] > 0).sum()),
        "n_any_value": int(has_any.sum()),
        "bizrpt_age_m": _counts(r["bizrpt_age_m"]),
    }


def clip_inputs(
    df: pd.DataFrame,
    cols: tuple[str, ...] = ("ob_ratio", "cust_top_pct", "ct_ratio_4q"),
    q: tuple[float, float] = (0.01, 0.99),
) -> pd.DataFrame:
    """Clip the continuous ratios per decision date to the 1 / 99 percent quantiles (research A's rule).

    ``df`` holds the eligible rows only, so the bounds come from the same pool as research A's
    ``clip_features``. ``ct_n_4q`` and ``bizrpt_age_m`` are bounded counts and stay as they are.
    """
    out = df.copy()
    for _, idx in out.groupby("decision_date", sort=False).groups.items():
        for col in cols:
            vals = out.loc[idx, col].to_numpy(dtype=float)
            if vals.size == 0 or np.isnan(vals).all():
                continue
            lo, hi = np.nanquantile(vals, q, method="linear")
            out.loc[idx, col] = out.loc[idx, col].clip(lo, hi)
    return out
