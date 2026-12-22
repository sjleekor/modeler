"""Unchanged publisher -> observer subprocess -> capture, for today's full publication unit.

The remote is a local bare repository. Values are synthetic. The unit has what production
publishes: macro page with 21 charts, three ranking charts, screened table and summary v2.
"""

from __future__ import annotations

import json
import sys

import macro_fakes as mk
import pytest
from reports_world import PROJECT, RELEASE, World, pr, sha
from test_feedback_capture_integration import REVIEWED, make_run, publications
from test_reports_publisher_explain import write_explain
from test_reports_publisher_macro import remote_names, write_macro
from test_reports_publisher_screen import _screen_doc

from modeler.feedback import capture, captured
from modeler.feedback import publication_unit as units

DAY = "2026-10-07"
POLICY = {units.POLICY_FIELD: units.POLICY}
FULL = {
    "macro_context_enabled": True,
    "summary_v2_enabled": True,
    "rank_screen_enabled": True,
}
REGISTRY_ONLY = ["producer_registry_unreviewed_or_incomplete"]


def many_charts(body):
    names = [f"macro-chart_{i:02d}.svg" for i in range(21)]
    links = "\n\n".join(f"![chart](assets/{name})" for name in names)
    return f"# 거시 흐름\n\n{links}\n", dict.fromkeys(names, mk.SVG)


@pytest.fixture()
def world(tmp_path, monkeypatch):
    mk.install(monkeypatch)
    monkeypatch.setattr(sys.modules[mk.RENDER_MODULE], "render", many_charts)
    return World(tmp_path)


def enable(tmp_path, monkeypatch, *, policy=POLICY):
    path = tmp_path / "capture-settings.json"
    path.write_text(
        json.dumps(
            {
                "schema": "prediction-feedback-capture-settings.v1",
                "enabled": True,
                "epoch_id": "synthetic-macro-epoch",
                "output_root": str(tmp_path / "capture-output"),
                "producer_scope": REVIEWED,
                **policy,
            }
        )
    )
    monkeypatch.setenv("FEEDBACK_CAPTURE_SETTINGS", str(path))
    # Production shape: the observer runs from its own code root, not from the serving release.
    monkeypatch.setenv("FEEDBACK_CAPTURE_CODE_ROOT", str(PROJECT))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "serving-release-without-policy"))
    return path


def full_run(world, *, score=None):
    make_run(world, score=score)
    write_macro(world, DAY)
    explain = write_explain(world, DAY, edit=lambda doc: doc.update(release=RELEASE))
    (explain.parent / "coordinator-explain.json").write_text(
        json.dumps({"document_sha256": sha(explain)})
    )
    _screen_doc(world, DAY)


def test_full_unit_is_captured_and_readable(world, tmp_path, monkeypatch):
    settings = enable(tmp_path, monkeypatch)
    full_run(world)
    assert pr.run_step(world.config(DAY, **FULL))["status"] == "published"
    config = captured.session_config(settings, DAY)
    (record,) = publications(config)
    assert sorted(record[units.INVENTORY_FIELD]) == remote_names(world, DAY)
    assert len(record[units.INVENTORY_FIELD]) == 6 + 24
    # No publisher declaration is needed or present.
    manifest = json.loads((world.runs / DAY / "markdown/manifest.json").read_text())
    assert units.POLICY_FIELD not in manifest
    assert capture.coverage_summary(config)["reasons"] == REGISTRY_ONLY
    saved = capture.read_capture(config, record["capture_ref"])
    screen = next(s for s in saved["sources"] if s["path"] == f"screen-{DAY}.json")
    assert screen["sha256"] == manifest["screen_sha256"]
    batch = captured.read_captured(config, observed_at="2026-12-31T00:00:00+09:00")
    # Optional explanations only: the fixture's explain document carries made-up model inputs.
    assert {e["reason"] for e in batch.errors} <= {"explain_model_inputs_mismatch"}
    report = json.loads((world.runs / DAY / f"report-{DAY}.json").read_bytes())
    kr = next(m for m in report["markets"] if m["market"] == "KR")
    shown = [p for p in batch.predictions if p["market"] == "KR" and p.get("receipt_ref")]
    assert len(shown) == min(100, len(kr["rankings"]))


def test_rerun_and_corrections_follow_the_actual_files(world, tmp_path, monkeypatch):
    settings = enable(tmp_path, monkeypatch)
    full_run(world)
    assert pr.run_step(world.config(DAY, **FULL))["status"] == "published"
    config = captured.session_config(settings, DAY)
    before = capture.read_capture(config)
    assert pr.run_step(world.config(DAY, **FULL))["status"] == "unchanged"
    assert capture.read_capture(config) == before

    counts = [30]
    for number, macro in enumerate((False, True), start=1):
        full_run(world, score=number / 100)
        settings_day = world.config(DAY, **{**FULL, "macro_context_enabled": macro})
        assert pr.run_step(settings_day)["status"] == "correction_required"
        done = pr.sync_step(settings_day, correct=DAY, reason="synthetic correction")
        assert done["status"] == "published"
        counts.append(len(remote_names(world, DAY)))
    rows = publications(config)
    assert counts == [30, 8, 30]
    assert [len(r[units.INVENTORY_FIELD]) for r in rows] == counts
    assert [r["revision"] for r in rows] == [1, 2, 3]
    summary = capture.coverage_summary(config)
    assert summary["reasons"] == REGISTRY_ONLY
    assert summary["first_receipt_ref"] == rows[0]["capture_ref"]


def test_day_without_macro_or_charts_keeps_the_same_policy(world, tmp_path, monkeypatch):
    settings = enable(tmp_path, monkeypatch)
    make_run(world)
    assert pr.run_step(world.config(DAY))["status"] == "published"
    config = captured.session_config(settings, DAY)
    (record,) = publications(config)
    assert set(record[units.INVENTORY_FIELD]) == units.MARKDOWN_FILES
    assert capture.coverage_summary(config)["reasons"] == REGISTRY_ONLY


def test_failed_macro_page_without_charts_is_captured(world, tmp_path, monkeypatch):
    settings = enable(tmp_path, monkeypatch)
    make_run(world)
    write_macro(world, DAY, state="failed", reason="timeout")
    monkeypatch.setattr(
        sys.modules[mk.RENDER_MODULE], "render", lambda body: ("# 거시 흐름\n\n실패\n", {})
    )
    assert pr.run_step(world.config(DAY, **FULL))["status"] == "published"
    (record,) = publications(captured.session_config(settings, DAY))
    assert set(record[units.INVENTORY_FIELD]) == units.MARKDOWN_FILES | {units.MACRO_FILE}


def test_mac_push_before_the_session_is_no_gap_but_inside_it_is(world, tmp_path, monkeypatch):
    settings = enable(tmp_path, monkeypatch)
    world.user_push()  # release notes pushed between sessions
    full_run(world)
    assert pr.run_step(world.config(DAY, **FULL))["status"] == "published"
    config = captured.session_config(settings, DAY)
    assert capture.coverage_summary(config)["reasons"] == REGISTRY_ONLY
    world.user_push(text="between publication and correction\n")
    full_run(world, score=0.02)
    day = world.config(DAY, **FULL)
    assert pr.run_step(day)["status"] == "correction_required"
    assert pr.sync_step(day, correct=DAY, reason="synthetic")["status"] == "published"
    assert len(publications(config)) == 2
    assert any("gap" in r for r in capture.coverage_summary(config)["reasons"])


def test_rejected_push_then_retry_is_captured_once(world, tmp_path, monkeypatch):
    settings = enable(tmp_path, monkeypatch)
    full_run(world)
    flag = world.block_pushes()
    assert pr.run_step(world.config(DAY, **FULL))["status"] != "published"
    flag.unlink()
    pr.run_step(world.config(DAY, **FULL))
    config = captured.session_config(settings, DAY)
    assert len(publications(config)) == 1
    assert capture.coverage_summary(config)["reasons"] == REGISTRY_ONLY


def test_without_the_policy_the_macro_unit_still_fails_closed(world, tmp_path, monkeypatch):
    settings = enable(tmp_path, monkeypatch, policy={})
    full_run(world)
    assert pr.run_step(world.config(DAY, **FULL))["status"] == "published"  # never blocked
    config = captured.session_config(settings, DAY)
    records = capture.read_capture(config)["records"]
    assert [r["kind"] for r in records] == ["session_started", "intent_failed", "capture_failed"]
    assert all("detail" not in r and units.POLICY_FIELD not in r for r in records)


def test_unknown_policy_records_nothing_and_never_blocks(world, tmp_path, monkeypatch):
    enable(tmp_path, monkeypatch, policy={units.POLICY_FIELD: "unknown.v1"})
    full_run(world)
    assert pr.run_step(world.config(DAY, **FULL))["status"] == "published"
    assert not (tmp_path / "capture-output").exists()
