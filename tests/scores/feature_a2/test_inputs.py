import numpy as np
import pandas as pd
import pytest

from modeler.scores.feature_a2 import inputs as inp
from modeler.scores.feature_a2 import pit, spec

from ._synth import D, T, build, cu_row, doc, event, frames, ob_row, sales_row

PE = "2024-12-31"
AF = "2025-03-20"


def _ob_case(ob_rows, doc_status="ok", sales=1000.0):
    src = frames(
        docs=[doc("R1", "C1", AF, PE, ob=doc_status)],
        ob=ob_rows,
        sales=[sales_row("T1", "CFS", PE, sales)],
    )
    return build(src, [("T1", "C1", "CFS", 500.0, 2.0)]).loc["T1"]


def test_ob_uses_last_total_row_with_amount():
    r = _ob_case(
        [
            ob_row("R1", AF, "item", 0, 1, 40.0),
            ob_row("R1", AF, "total", 0, 2, 100.0),  # simple total
            ob_row("R1", AF, "total", 0, 3, 80.0),  # after adjustment, later row
            ob_row("R1", AF, "total", 1, 0, np.nan),  # a later row without an amount
        ]
    )
    assert r["ob_ratio"] == pytest.approx(80.0 / 1000.0)
    assert (r["ob_status"], r["ob_src"]) == ("present", "total")


def test_ob_total_rows_all_empty_is_unreadable_and_no_item_sum():
    r = _ob_case([ob_row("R1", AF, "item", 0, 1, 40.0), ob_row("R1", AF, "total", 0, 2, np.nan)])
    assert np.isnan(r["ob_ratio"])
    assert (r["ob_status"], r["ob_reason"]) == ("unreadable", "total_empty")


def test_ob_no_total_row_uses_item_sum_and_records_source():
    r = _ob_case(
        [
            ob_row("R1", AF, "item", 0, 1, 40.0),
            ob_row("R1", AF, "item", 0, 2, 60.0),
            ob_row("R1", AF, "subtotal", 0, 3, 100.0),  # not counted twice
        ]
    )
    assert r["ob_ratio"] == pytest.approx(0.1)
    assert r["ob_src"] == "item_sum"


def test_ob_doc_status_mapping():
    assert _ob_case([], doc_status="no_candidate")["ob_status"] == "absent"
    assert _ob_case([], doc_status="not_passed_template")["ob_status"] == "unreadable"
    assert _ob_case([], doc_status="unit_failed")["ob_reason"] == "unit_failed"
    r = _ob_case([ob_row("R1", AF, "item", 0, 1, np.nan)])
    assert (r["ob_status"], r["ob_reason"]) == ("unreadable", "no_value")


def test_ob_denominator_is_anchor_basis_side_same_fiscal_year():
    src = frames(
        docs=[doc("R1", "C1", AF, PE)],
        ob=[ob_row("R1", AF, "total", 0, 1, 100.0)],
        sales=[sales_row("T1", "OFS", PE, 500.0), sales_row("T1", "CFS", "2023-12-31", 9999.0)],
    )
    r = build(src, [("T1", "C1", "CFS", 1.0, 1.0)]).loc["T1"]
    # CFS sales of FY2024 are missing: no fallback to OFS or to another year
    assert (r["ob_status"], r["ob_reason"]) == ("unreadable", "no_denominator")
    r2 = build(src, [("T1", "C1", "OFS", 1.0, 1.0)]).loc["T1"]
    assert r2["ob_ratio"] == pytest.approx(0.2)


def test_ob_denominator_must_be_available_at_t():
    src = frames(
        docs=[doc("R1", "C1", AF, PE)],
        ob=[ob_row("R1", AF, "total", 0, 1, 100.0)],
        sales=[sales_row("T1", "CFS", PE, 500.0, af="2025-07-01")],  # known only after t
    )
    r = build(src, [("T1", "C1", "CFS", 1.0, 1.0)]).loc["T1"]
    assert r["ob_reason"] == "no_denominator"


def test_latest_available_original_report_is_used_and_future_report_is_not():
    src = frames(
        docs=[
            doc("OLD", "C1", "2024-03-20", "2023-12-31"),
            doc("NEW", "C1", AF, PE),
            doc("FUT", "C1", "2025-07-01", "2025-06-30"),  # available after t
        ],
        ob=[
            ob_row("OLD", "2024-03-20", "total", 0, 1, 10.0),
            ob_row("NEW", AF, "total", 0, 1, 20.0),
            ob_row("FUT", "2025-07-01", "total", 0, 1, 30.0),
        ],
        sales=[sales_row("T1", "CFS", PE, 100.0)],
    )
    r = build(src, [("T1", "C1", "CFS", 1.0, 1.0)]).loc["T1"]
    assert r["doc_rcept_no"] == "NEW"
    assert r["ob_ratio"] == pytest.approx(0.2)
    assert r["bizrpt_age_m"] == 6.0  # 2025-06 minus 2024-12


def test_no_document_is_absent_with_null_age():
    src = frames(docs=[doc("R1", "C1", "2025-07-01", PE)])
    r = build(src, [("T1", "C1", "CFS", 1.0, 1.0)]).loc["T1"]
    assert (r["ob_status"], r["cust_status"], r["ob_reason"]) == ("absent", "absent", "no_doc")
    assert np.isnan(r["bizrpt_age_m"])


def test_row_with_future_availability_stops_the_build():
    src = frames(
        docs=[doc("R1", "C1", AF, PE)],
        ob=[ob_row("R1", "2025-08-01", "total", 0, 1, 10.0)],
        sales=[sales_row("T1", "CFS", PE, 100.0)],
    )
    with pytest.raises(pit.PitViolation):
        build(src, [("T1", "C1", "CFS", 1.0, 1.0)])


# -- customers --------------------------------------------------------------------------


def _cu_case(rows, basis="CFS", sales=None):
    sales = (
        sales
        if sales is not None
        else [sales_row("T1", "CFS", PE, 1000.0), sales_row("T1", "OFS", PE, 500.0)]
    )
    src = frames(docs=[doc("R1", "C1", AF, PE)], cust=rows, sales=sales)
    return build(src, [("T1", "C1", basis, 1.0, 1.0)]).loc["T1"]


def test_customer_ratio_column_wins_and_max_is_taken():
    r = _cu_case(
        [
            cu_row("R1", AF, "consol", "A", amt=900.0, ratio=30.0, row_idx=1),
            cu_row("R1", AF, "consol", "B", ratio=45.5, row_idx=2),
        ]
    )
    assert (r["cust_top_pct"], r["cust_src"], r["cust_scope"]) == (45.5, "ratio", "consol")


def test_customer_excluded_names_and_other_periods_and_non_items():
    r = _cu_case(
        [
            cu_row("R1", AF, "consol", "기타", ratio=80.0),
            cu_row("R1", AF, "consol", "그 외", ratio=70.0),
            cu_row("R1", AF, "consol", "합계", ratio=100.0),
            cu_row("R1", AF, "consol", "소계", ratio=60.0),
            cu_row("R1", AF, "consol", "계", ratio=99.0),
            cu_row("R1", AF, "consol", "합계(a)", ratio=98.0),
            cu_row("R1", AF, "consol", "총액", ratio=97.0, kind="total"),
            cu_row("R1", AF, "consol", "전기고객", ratio=96.0, rel=-1),
            cu_row("R1", AF, "consol", "계명대학교", ratio=12.0),
        ]
    )
    assert r["cust_top_pct"] == 12.0


def test_excluded_name_rule():
    for name in ["기타", "기타 고객", "그 외", "그외", "합계", "소계", "계", "계(주1)", "합계 (a)"]:
        assert inp.is_excluded_customer_name(name), name
    for name in ["계명대학교", "계약부채", "삼성전자", "(주)기타상사"[1:], None]:
        assert not inp.is_excluded_customer_name(name), name


def test_customer_amount_over_same_scope_same_year_sales():
    rows = [cu_row("R1", AF, "consol", "A", amt=200.0), cu_row("R1", AF, "consol", "B", amt=300.0)]
    r = _cu_case(rows, basis="CFS")
    assert r["cust_top_pct"] == pytest.approx(30.0)  # 300 / CFS 1000
    assert r["cust_src"] == "amount"
    rows = [cu_row("R1", AF, "sep", "A", amt=200.0)]
    r = _cu_case(rows, basis="CFS")  # anchor side missing -> other scope, its own sales
    assert (r["cust_scope"], r["cust_top_pct"]) == ("sep", pytest.approx(40.0))  # 200 / OFS 500


def test_customer_scope_prefers_anchor_side_even_when_other_has_values():
    rows = [
        cu_row("R1", AF, "consol", "A", ratio=10.0),
        cu_row("R1", AF, "sep", "B", ratio=60.0),
    ]
    assert _cu_case(rows, basis="CFS")["cust_top_pct"] == 10.0
    assert _cu_case(rows, basis="OFS")["cust_top_pct"] == 60.0


def test_customer_unreadable_cases():
    # amounts only and no same-scope sales
    r = _cu_case([cu_row("R1", AF, "sep", "A", amt=1.0)], sales=[sales_row("T1", "CFS", PE, 1.0)])
    assert (r["cust_status"], r["cust_reason"]) == ("unreadable", "no_denominator")
    # rows without any value
    r = _cu_case([cu_row("R1", AF, "consol", "A")])
    assert r["cust_reason"] == "no_value"
    # ok document without eligible rows
    r = _cu_case([cu_row("R1", AF, "consol", "기타", ratio=5.0)])
    assert (r["cust_status"], r["cust_reason"]) == ("unreadable", "no_value")


def test_customer_accounting_note_tables_are_dropped_whole():
    rows = [
        cu_row("R1", AF, "consol", "고객1", ratio=40.0, table_idx=1),
        cu_row("R1", AF, "consol", "계약부채 합계", ratio=90.0, table_idx=1),
        cu_row("R1", AF, "consol", "고객2", ratio=15.0, table_idx=2),
    ]
    assert _cu_case(rows)["cust_top_pct"] == 15.0  # table 1 goes with its customer row
    # a prior-period-only hit still marks the table
    rows = [
        cu_row("R1", AF, "consol", "고객1", ratio=40.0, table_idx=1),
        cu_row("R1", AF, "consol", "매출채권", ratio=5.0, rel=-1, table_idx=1),
    ]
    r = _cu_case(rows)
    assert (r["cust_status"], r["cust_reason"]) == ("unreadable", "accounting_table_only")
    for name in ["대손충당금(유동)", "선수금", "미수금및국고보조금대체", "계약자산(미청구공사)"]:
        assert inp.accounting_tables(pd.DataFrame([cu_row("R1", AF, "consol", name)])).all(), name
    for name in ["삼성전자", "계명대학교", "한국자산관리공사", None]:
        assert not inp.accounting_tables(pd.DataFrame([cu_row("R1", AF, "consol", name)])).any(), (
            name
        )


def test_impossible_values_are_unreadable():
    r = _cu_case([cu_row("R1", AF, "consol", "A", amt=1200.0)])  # 1200 / 1000 sales = 120%
    assert np.isnan(r["cust_top_pct"])
    assert (r["cust_status"], r["cust_reason"], r["cust_src"]) == (
        "unreadable",
        "out_of_range",
        None,
    )
    assert _cu_case([cu_row("R1", AF, "consol", "A", amt=1000.0)])["cust_top_pct"] == 100.0
    r = _ob_case([ob_row("R1", AF, "total", 0, 0, -50.0)])
    assert np.isnan(r["ob_ratio"])
    assert (r["ob_status"], r["ob_reason"]) == ("unreadable", "out_of_range")


# -- supply contracts -------------------------------------------------------------------


def _ct_case(events, t=T, a_t=500.0, rev_ttm=2.0):
    src = frames(docs=[doc("R1", "C1", AF, PE)], ev=events)
    return build(src, [("T1", "C1", "CFS", a_t, rev_ttm)], t=t).loc["T1"]


def test_thresholds_by_filing_form_and_ratio_vs_filed_ratio_pct():
    ev = [
        event("E1", "C1", "2025-01-10", 100.0, 2.5, large_corp="해당"),  # KOSPI large: 2.5 -> yes
        event("E2", "C1", "2025-01-11", 200.0, 2.4, large_corp="해당"),  # below
        event("E3", "C1", "2025-01-12", 400.0, 5.0, large_corp="미해당"),  # 5 -> yes
        event("E4", "C1", "2025-01-13", 800.0, 4.9, large_corp="미해당"),  # below
        event("E5", "C1", "2025-01-14", 1600.0, 10.0),  # KOSDAQ form: 10 -> yes
        event("E6", "C1", "2025-01-15", 3200.0, 9.9),  # below
    ]
    r = _ct_case(ev)
    assert r["ct_n_4q"] == 3 and r["ct_n_window"] == 6
    # denominator: rev_ttm * a_t = 1000 won
    assert r["ct_ratio_4q"] == pytest.approx((100 + 400 + 1600) / 1000.0)


def test_subsidiary_and_ratio_less_filings_are_not_counted_but_recorded():
    ev = [
        event("E1", "C1", "2025-01-10", 100.0, 50.0, sub="자회사"),
        event("E2", "C1", "2025-01-11", 100.0, np.nan),
        event("E3", "C1", "2025-01-12", 100.0, 50.0),
    ]
    r = _ct_case(ev)
    assert (r["ct_n_4q"], r["ct_n_excl_subsidiary"], r["ct_n_excl_ratio_null"]) == (1, 1, 1)
    assert r["ct_ratio_4q"] == pytest.approx(0.1)


def test_window_is_365_days_open_at_start_closed_at_t_and_uses_available_from():
    ev = [
        event("E1", "C1", "2024-06-30", 10.0, 50.0),  # t - 365d: outside
        event("E2", "C1", "2024-07-01", 20.0, 50.0),  # inside
        event("E3", "C1", "2025-06-30", 40.0, 50.0),  # = t: inside
        event("E4", "C1", "2025-07-01", 80.0, 50.0),  # after t: never read
    ]
    src = frames(docs=[doc("R1", "C1", AF, PE)], ev=ev[:3])
    r = build(src, [("T1", "C1", "CFS", 500.0, 2.0)]).loc["T1"]
    assert r["ct_n_4q"] == 2 and r["ct_ratio_4q"] == pytest.approx(60.0 / 1000.0)
    src = frames(docs=[doc("R1", "C1", AF, PE)], ev=ev)  # the future row is filtered, not read
    r = build(src, [("T1", "C1", "CFS", 500.0, 2.0)]).loc["T1"]
    assert r["ct_n_4q"] == 2


def test_no_qualifying_filing_is_zero_and_ttm_missing_is_null():
    r = _ct_case([event("E1", "C1", "2025-01-10", 100.0, 1.0)])
    assert r["ct_ratio_4q"] == 0.0 and r["ct_n_4q"] == 0
    r = _ct_case([event("E1", "C1", "2025-01-10", 100.0, 50.0)], rev_ttm=np.nan)
    assert np.isnan(r["ct_ratio_4q"]) and r["ct_n_4q"] == 1 and bool(r["ct_ttm_missing"])
    r = _ct_case([event("E1", "C1", "2025-01-10", 100.0, 50.0)], rev_ttm=-1.0)
    assert np.isnan(r["ct_ratio_4q"])


def test_qualifying_filing_without_amount_is_counted_and_recorded():
    r = _ct_case(
        [
            event("E1", "C1", "2025-01-10", np.nan, 50.0),
            event("E2", "C1", "2025-01-11", 100.0, 50.0),
        ]
    )
    assert r["ct_n_4q"] == 2 and r["ct_n_qual_null_amount"] == 1
    assert r["ct_ratio_4q"] == pytest.approx(0.1)


def test_eight_quarter_any_filing_count_ignores_threshold():
    r = _ct_case(
        [
            event("E1", "C1", "2023-09-01", 1.0, 0.1),
            event("E2", "C1", "2025-01-10", 1.0, 0.1),
        ]
    )
    assert r["ct_n_8q_any"] == 2 and r["ct_n_4q"] == 0


def test_events_frame_must_not_carry_superseded_by():
    src = frames()
    src.events["superseded_by"] = None
    with pytest.raises(pit.PitViolation, match="superseded_by"):
        inp.InputBuilder(src)


def test_contract_threshold_function():
    s = pd.Series(["해당", "미해당", None])
    assert inp.contract_threshold(s).tolist() == [
        spec.THRESH_LARGE_CORP_YES,
        spec.THRESH_LARGE_CORP_NO,
        spec.THRESH_KOSDAQ_FORM,
    ]


def test_corp_code_missing_rows_get_no_documents_and_zero_contracts():
    src = frames(docs=[doc("R1", "C1", AF, PE)])
    out = build(src, [("T9", None, "CFS", 1.0, 1.0)])
    r = out.loc["T9"]
    assert r["ob_reason"] == "no_doc" and r["ct_n_4q"] == 0 and r["ct_ratio_4q"] == 0.0


def test_clip_inputs_uses_quantiles_per_date_and_leaves_counts():
    n = 200
    df = pd.DataFrame(
        {
            "decision_date": [T.date()] * n,
            "ob_ratio": np.arange(n, dtype=float),
            "cust_top_pct": np.nan,
            "ct_ratio_4q": 0.0,
            "ct_n_4q": np.arange(n),
        }
    )
    out = inp.clip_inputs(df)
    assert out["ob_ratio"].max() == pytest.approx(np.nanquantile(np.arange(n), 0.99))
    assert out["ob_ratio"].min() == pytest.approx(np.nanquantile(np.arange(n), 0.01))
    assert out["ct_n_4q"].max() == n - 1
    assert out["cust_top_pct"].isna().all()


def test_build_inputs_diagnostics_counts():
    src = frames(
        docs=[doc("R1", "C1", AF, PE), doc("R2", "C2", AF, PE, ob="no_candidate")],
        ob=[ob_row("R1", AF, "item", 0, 1, 10.0)],
        ev=[
            event("E1", "C1", "2025-01-10", 5.0, 50.0, sub="x"),
            event("E2", "C2", "2025-01-10", 5.0, np.nan),
        ],
        sales=[sales_row("T1", "CFS", PE, 100.0)],
    )
    b = pd.concat(
        [
            pd.DataFrame(
                [
                    {
                        "decision_date": D("2025-06-30").date(),
                        "ticker": "T1",
                        "corp_code": "C1",
                        "basis": "CFS",
                        "a_t": 1.0,
                        "rev_ttm": 1.0,
                    }
                ]
            ),
            pd.DataFrame(
                [
                    {
                        "decision_date": D("2025-06-30").date(),
                        "ticker": "T2",
                        "corp_code": "C2",
                        "basis": "CFS",
                        "a_t": 1.0,
                        "rev_ttm": 1.0,
                    }
                ]
            ),
        ]
    )
    frame, diags = inp.build_inputs(inp.InputBuilder(src), b, [D("2025-06-30")])
    assert len(frame) == 2 and len(diags) == 1
    d = diags[0]
    assert d["ob_item_sum_share_of_present"] == 1.0
    assert d["ct_filings_excluded_subsidiary"] == 1 and d["ct_filings_excluded_ratio_null"] == 1
    assert d["ob_status"] == {"absent": 1, "present": 1}
