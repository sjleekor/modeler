import hashlib
import json
from datetime import date

import pandas as pd
import pytest

from modeler.scores.feature_a2 import inputs as inp
from modeler.scores.feature_a2 import pit, pitcheck, sources, spec
from modeler.scores.feature_a2.paths import A2Paths

from ._synth import T, base, doc, event, frames, ob_row, sales_row

PE = "2024-12-31"
AF = "2025-03-20"
DATES = [date(2025, 3, 31), date(2025, 6, 30), date(2025, 9, 30)]


def _src(n_corp=6):
    docs, ob, ev, sales = [], [], [], []
    for i in range(n_corp):
        c, tk = f"C{i}", f"T{i}"
        docs.append(doc(f"R{i}", c, AF, PE))
        ob += [
            ob_row(f"R{i}", AF, "total", 0, 1, 100.0 + i),
            ob_row(f"R{i}", AF, "item", 0, 0, 90.0),
        ]
        sales.append(sales_row(tk, "CFS", PE, 1000.0))
        for j in range(4):
            ev.append(event(f"E{i}{j}", c, f"2024-{9 + j:02d}-10", 100.0 * (j + 1), 12.0))
    return frames(docs=docs, ob=ob, ev=ev, sales=sales)


def _base(n_corp=6):
    return base([(f"T{i}", f"C{i}", "CFS", 500.0, 2.0) for i in range(n_corp)])


def test_guard_check_raises_on_every_attempt():
    res = pitcheck.check_guard(_src(), _base(), T)
    assert res["pass"] is True
    assert set(res["attempts"]) == {"future_report_row", "filter_off", "future_row_passed_to_guard"}


def test_pit_use_flags_future_and_undated_rows():
    f = pd.DataFrame({"available_from": pd.to_datetime(["2025-06-30", "2025-07-01"])})
    with pytest.raises(pit.PitViolation, match="after 2025-06-30"):
        pit.use(f, T, "x")
    pit.use(f.iloc[:1], T, "x")
    with pytest.raises(pit.PitViolation, match="without"):
        pit.use(pd.DataFrame({"available_from": [pd.NaT]}), T, "x")
    with pytest.raises(pit.PitViolation, match="missing"):
        pit.use(pd.DataFrame({"a": [1]}), T, "x")


def test_total_item_gap_record():
    docs = pd.DataFrame(
        {
            "rcept_no": ["A", "B", "C", "D"],
            "ob_doc": ["ok", "ok", "ok", "no_candidate"],
        }
    )
    rows = pd.DataFrame(
        [
            ob_row("A", AF, "total", 0, 1, 100.0),
            ob_row("A", AF, "item", 0, 0, 100.0),  # equal
            ob_row("B", AF, "total", 0, 1, 100.0),
            ob_row("B", AF, "item", 0, 0, 50.0),  # gap 50%
            ob_row("C", AF, "total", 0, 1, 100.0),
            ob_row("C", AF, "item", 0, 0, 100.5),  # 0.5%
            ob_row("D", AF, "total", 0, 1, 1.0),
            ob_row("D", AF, "item", 0, 0, 9.0),  # not ok doc
        ]
    )
    r = pitcheck.total_item_gap(rows, docs)
    assert (r["n_docs_with_both"], r["n_gap_gt_1pct"]) == (3, 1)
    assert r["share_gap_gt_1pct_of_both"] == pytest.approx(1 / 3)


# -- synthetic lake for tests 1 and 3 ----------------------------------------------------


def _write_lake(root, with_later_snapshot=False):
    d = root / "disclosure_struct"
    snap = d / f"snapshot_date={spec.DISCLOSURE_SNAPSHOT}"
    interp = snap / f"interp={spec.INTERP_VERSION}"
    interp.mkdir(parents=True)
    src = _src()

    def w(df, p):
        df.to_parquet(p, index=False)

    s = lambda f: f.assign(available_from=f["available_from"].dt.strftime("%Y-%m-%d"))  # noqa: E731
    docs = src.docs
    w(
        s(docs[["rcept_no", "corp_code", "available_from", "report_nm"]]),
        snap / "kr_bizrpt_section_index.parquet",
    )
    interp_doc = pd.concat(
        [
            docs[["rcept_no"]].assign(target="orderbook", status="ok"),
            docs[["rcept_no"]].assign(target="customer", status="no_candidate"),
        ]
    )
    w(interp_doc, interp / "kr_bizrpt_interp_doc.parquet")
    w(s(src.ob_rows), interp / "kr_bizrpt_orderbook_row.parquet")
    w(
        s(src.cust_rows.iloc[0:0].assign(available_from=pd.Series(dtype="datetime64[ns]"))),
        interp / "kr_bizrpt_customer_row.parquet",
    )
    ev = src.events.copy()
    w(s(ev), snap / "kr_contract_event.parquet")
    files = {
        n: {"sha256": hashlib.sha256((interp / n).read_bytes()).hexdigest()}
        for n in sources.INTERP_FILES
    }
    (interp / "manifest_interp.json").write_text(
        json.dumps(
            {
                "build": {"interp_version": spec.INTERP_VERSION, "code_rev": spec.INTERP_CODE_REV},
                "files": files,
            }
        )
    )
    corr = d / f"snapshot_date={spec.CORRECTION_SNAPSHOT}"
    corr.mkdir()
    rc = ev["rcept_no"].tolist()
    sup = pd.DataFrame(
        {
            "rcept_no": rc,
            "corp_code": ev["corp_code"],
            "superseded_by": [x if i % 3 == 0 else None for i, x in enumerate(rc)],
            "superseded_rcept_dt": ["2025-07-15" if i % 3 == 0 else None for i in range(len(rc))],
            "n_corrections_linked": [1 if i % 2 == 0 else 0 for i in range(len(rc))],
        }
    )
    w(sup, corr / "kr_contract_event_supersede.parquet")
    can = pd.DataFrame({"first_rcept_no_v2": rc[::4], "rcept_dt": ["2025-08-01"] * len(rc[::4])})
    w(can, corr / "kr_contract_cancel_v2.parquet")
    if with_later_snapshot:
        later = d / "snapshot_date=2026-12-01"
        later.mkdir()
        for n in ("kr_contract_event.parquet", "kr_bizrpt_section_index.parquet"):
            (later / n).write_bytes((snap / n).read_bytes())
        (later / f"interp={spec.INTERP_VERSION}").symlink_to(interp, target_is_directory=True)
    return d


def _paths(root, d):
    return A2Paths.resolve({"STOCK_DATA_ROOT": str(root)}, disclosure_root=d)


def test_loader_refuses_correction_paths_and_wrong_interp_version(tmp_path):
    d = _write_lake(tmp_path)
    paths = _paths(tmp_path, d)
    with pytest.raises(sources.SourceError, match="not an input"):
        sources._check_allowed(paths.correction_dir / "kr_contract_correction.parquet")
    bad = json.loads((paths.interp_dir / "manifest_interp.json").read_text())
    bad["build"]["interp_version"] = "disclosure_bizinterp_1.0.0"
    (paths.interp_dir / "manifest_interp.json").write_text(json.dumps(bad))
    with pytest.raises(sources.SourceError, match="version"):
        sources.verify_interp_manifest(paths)


def test_loader_reads_no_correction_file_and_no_superseded_by(tmp_path):
    d = _write_lake(tmp_path)
    paths = _paths(tmp_path, d)
    src = sources.load_disclosure_sources(paths, _src().sales)
    assert not any(sources.is_denied(f) for f in src.files_read)
    assert "superseded_by" not in src.events.columns
    assert len(src.files_read) == 5 and src.file_sha256["manifest_interp.json"]


def test_correction_independence_end_to_end_synthetic(tmp_path):
    d = _write_lake(tmp_path)
    paths = _paths(tmp_path, d)
    res = pitcheck.check_correction_independence(
        paths, _base(), _src().sales, [DATES[1]], tmp_path / "work"
    )
    assert res["byte_identical"] and res["pass"] is True
    assert res["denied_files_opened"] == [] and res["world_b_has_correction_snapshot"] is False
    for s in res["samples"].values():
        assert s["n"] > 0 and s["n"] == s["n_match"]
    # the sample is fixed by the seed
    again = pitcheck.check_correction_independence(
        paths, _base(), _src().sales, [DATES[1]], tmp_path / "work2"
    )
    assert again["samples"] == res["samples"]


def test_correction_independence_fails_if_inputs_depend_on_corrections(tmp_path, monkeypatch):
    """A builder that reads the correction snapshot must show up as a byte difference."""
    d = _write_lake(tmp_path)
    paths = _paths(tmp_path, d)
    orig = pitcheck.build_all

    def leaky(p, b, s, dates):
        frame, files = orig(p, b, s, dates)
        if (p.disclosure_root / f"snapshot_date={spec.CORRECTION_SNAPSHOT}").exists():
            frame = frame.assign(ct_n_4q=frame["ct_n_4q"] + 1)  # pretend a correction changed it
        return frame, files

    monkeypatch.setattr(pitcheck, "build_all", leaky)
    res = pitcheck.check_correction_independence(
        paths, _base(), _src().sales, [DATES[1]], tmp_path / "work"
    )
    assert res["byte_identical"] is False and res["pass"] is False


def test_snapshot_shift_not_applicable_without_later_snapshot(tmp_path):
    d = _write_lake(tmp_path)
    paths = _paths(tmp_path, d)
    res = pitcheck.check_snapshot_shift(paths, _base(), _src().sales, DATES, pd.DataFrame())
    assert res["result"] == "not_applicable" and res["pass"] is None


def test_snapshot_shift_compares_inputs_when_a_later_snapshot_exists(tmp_path):
    d = _write_lake(tmp_path, with_later_snapshot=True)
    paths = _paths(tmp_path, d)
    assert pitcheck.later_snapshots(paths) == ["2026-12-01"]
    src = sources.load_disclosure_sources(paths, _src().sales)
    main, _ = inp.build_inputs(inp.InputBuilder(src), _base(), [DATES[1]])
    res = pitcheck.check_snapshot_shift(paths, _base(), _src().sales, [DATES[1]], main)
    assert res["pass"] is True and res["shifted_to"] == "2026-12-01"
    changed = main.assign(ct_n_4q=main["ct_n_4q"] + 1)
    assert (
        pitcheck.check_snapshot_shift(paths, _base(), _src().sales, [DATES[1]], changed)["pass"]
        is False
    )


def test_run_pit_check_writes_report_once(tmp_path):
    d = _write_lake(tmp_path)
    paths = _paths(tmp_path, d)
    out = tmp_path / "out"
    out.mkdir()
    b = _base()
    day = b["decision_date"].iloc[0]
    rep = pitcheck.run_pit_check(paths, b, _src().sales, [day], out, guard_date=day)
    assert rep["pass_tests_1_2"] is True
    assert rep["tests"]["t3_snapshot_shift"]["result"] == "not_applicable"
    assert (out / "pit_check.json").is_file()
    with pytest.raises(FileExistsError):
        pitcheck.run_pit_check(paths, b, _src().sales, [day], out, guard_date=day)
    assert rep["tests"]["t4_total_item_gap"]["n_docs_with_both"] == 6
