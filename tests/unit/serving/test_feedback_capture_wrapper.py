"""The two environment variables on the briefing event are enough to start the capture.

wrapper -> coordinator -> publisher -> observer, each in its own process, against a local bare
repository. The serving release and publisher are unchanged; only the environment differs. The
observer code comes from FEEDBACK_CAPTURE_CODE_ROOT, as it would from its own install directory.
"""

from __future__ import annotations

import json
from pathlib import Path

import test_daily_coordinator_e2e as e2e
import test_daily_multiday_publish as mp  # puts tests/unit/reporting on sys.path

import macro_fakes as mk  # isort: skip

from modeler.feedback import capture, captured
from modeler.feedback import publication_unit as units

D1 = mp.D1
DAY = D1.isoformat()
REGISTRY_ONLY = ["producer_registry_unreviewed_or_incomplete"]
CHARTS = 21


def _setup(tmp_path: Path, monkeypatch, *, external: bool = False):
    sources = dict(mk.RELEASE_SOURCES)
    (path,) = [name for name, text in sources.items() if text == mk.RENDER_SOURCE]
    sources[path] = (
        f"SVG = {mk.SVG!r}\n\n\ndef render(body):\n"
        f"    names = [f'macro-chart_{{i:02d}}.svg' for i in range({CHARTS})]\n"
        "    links = '\\n\\n'.join(f'![chart](assets/{n})' for n in names)\n"
        "    return f'# 거시 흐름\\n\\n{links}\\n', dict.fromkeys(names, SVG)\n"
    )
    release, config = e2e._setup(tmp_path, extra_sources=sources)
    world = mp._enable_publisher(tmp_path, config, external_verification=external)
    body = json.loads(config.read_text())
    body["macro_context_enabled"] = True
    e2e._write(config, body)
    settings = tmp_path / "feedback" / "capture.json"
    settings.parent.mkdir()
    e2e._write(
        settings,
        {
            "schema": "prediction-feedback-capture-settings.v1",
            "enabled": True,
            "epoch_id": "synthetic-wrapper-epoch",
            "output_root": str(tmp_path / "captures"),
            units.POLICY_FIELD: units.POLICY,
            "producer_scope": {
                "reviewed": True,
                "registry_complete": True,
                "controlled_epoch": True,
                "registry_sha256": "e" * 64,
                "producers": ["reports-publisher"],
            },
        },
    )
    monkeypatch.setenv("FEEDBACK_CAPTURE_SETTINGS", str(settings))
    monkeypatch.setenv("FEEDBACK_CAPTURE_CODE_ROOT", str(e2e.PROJECT))
    return release, config, world, settings


def _captured(settings: Path) -> tuple[dict, list]:
    config = captured.session_config(settings, DAY)
    records = capture.read_capture(config)["records"]
    return config, [r for r in records if r["kind"] == "publication_captured"]


def test_wrapper_run_is_captured(tmp_path: Path, monkeypatch) -> None:
    release, config, world, settings = _setup(tmp_path, monkeypatch)
    stages = mp._wrapper_run(release, config, D1, "2026-09-29T10:00:00+09:00")
    assert stages["publication"] == "published"
    session, (record,) = _captured(settings)
    assert set(record[units.INVENTORY_FIELD]) == mp._pushed_files(world, D1)
    assert len(record[units.INVENTORY_FIELD]) == 6 + CHARTS
    assert record["reports_commit"] == world.remote_head()
    assert capture.coverage_summary(session)["reasons"] == REGISTRY_ONLY


def test_monitor_retry_after_an_outage_is_captured(tmp_path: Path, monkeypatch) -> None:
    release, config, world, settings = _setup(tmp_path, monkeypatch, external=True)
    mp._day(release, config, D1, "2026-09-29T09:30:00+09:00", "2026-09-29T10:00:00+09:00")
    world.go_offline()
    failed = mp._cli(release, config, "publish", D1, "2026-09-29T10:00:00+09:00", expect=1)
    assert failed["status"] == "publisher_failed"
    world.come_online()
    done = mp._cli(release, config, "monitor", D1, "2026-09-29T10:17:00+09:00", attempt=2)
    assert done["status"] == "verified"
    session, records = _captured(settings)
    assert len(records) == 1
    assert capture.coverage_summary(session)["reasons"] == REGISTRY_ONLY


def test_broken_capture_never_changes_the_briefing(tmp_path: Path, monkeypatch) -> None:
    release, config, world, _ = _setup(tmp_path, monkeypatch)
    monkeypatch.setenv("FEEDBACK_CAPTURE_CODE_ROOT", str(tmp_path / "missing"))
    stages = mp._wrapper_run(release, config, D1, "2026-09-29T10:00:00+09:00")
    assert stages["publication"] == "published"
    assert not (tmp_path / "captures").exists()
    assert world.journal() is None
