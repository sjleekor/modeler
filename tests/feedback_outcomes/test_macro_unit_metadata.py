"""Macro-policy capture -> outcome metadata -> cohort selection. No price inputs."""

import base64
import copy
from datetime import date, timedelta

import pytest
import test_metadata as fixture

from modeler.feedback import capture
from modeler.feedback import publication_unit as units
from modeler.feedback.core import FeedbackError
from modeler.feedback_outcomes.metadata import export_capture_metadata, normalize_publications
from modeler.feedback_outcomes.selection import Calendar, select_cohorts

SVG = b'<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0 L1 1"/></svg>'
CHARTS = [f"assets/macro-chart_{i:02d}.svg" for i in range(21)] + sorted(units.CHART_FILES)


@pytest.fixture()
def bundle(tmp_path, monkeypatch):
    begin, intent, git = capture.begin_session, capture.record_intent, fixture._git

    def with_policy(config, **kwargs):
        config[units.POLICY_FIELD] = units.POLICY
        return begin(config, **kwargs)

    def with_files(root, *args):
        if args == ("add", "reports"):
            unit = root / capture._unit_path(fixture.DAY)
            (unit / "macro.md").write_bytes((unit / "README.md").read_bytes())
            (unit / "assets").mkdir()
            for name in CHARTS:
                (unit / name).write_bytes(SVG)
        return git(root, *args)

    def with_entry(config, entry, **kwargs):
        entry[units.POLICY_FIELD] = units.POLICY
        run = fixture.Path(entry["run_dir"])
        (run / f"screen-{fixture.DAY}.json").write_bytes(b'{"synthetic":true}\n')
        return intent(config, entry, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(capture, "begin_session", with_policy)
        patch.setattr(capture, "record_intent", with_entry)
        patch.setattr(fixture, "_git", with_files)
        config, *_ = fixture.synthetic_capture(tmp_path)
    return export_capture_metadata(config)


def test_macro_unit_selects_the_same_top20_and_top100(bundle):
    events = normalize_publications(bundle, observed_at=fixture.OBSERVED, synthetic=True)
    assert len(events) == 1 and len(events[0]["rows"]) == 100
    assert events[0]["coverage_status"] == "covered"
    assert set(events[0][units.INVENTORY_FIELD]) == units.MARKDOWN_FILES | {"macro.md", *CHARTS}
    start = date(2026, 11, 2)
    days = [start + timedelta(days=i) for i in range(70)]
    calendar = Calendar.from_manifest(
        {
            "market": "KR",
            "timezone": "Asia/Seoul",
            "coverage_start": start.isoformat(),
            "coverage_end": days[-1].isoformat(),
            "sessions": [day.isoformat() for day in days if day.weekday() < 5],
            "default_open_at": "09:00:00",
            "default_close_at": "15:30:00",
            "synthetic_fixture": True,
        }
    )
    selection = select_cohorts(events, calendar, synthetic=True)
    assert selection["decisions"][0]["status"] == "selected"
    assert [cohort["size"] for cohort in selection["cohorts"]] == [20, 100]


def test_changed_chart_bytes_or_dropped_state_policy_are_refused(bundle):
    changed = copy.deepcopy(bundle)
    digest = next(
        item["sha256"]
        for record in changed["sessions"][0]["records"]
        for name, item in record.get(units.INVENTORY_FIELD, {}).items()
        if name == CHARTS[0]
    )
    changed["sessions"][0]["artifacts"][digest] = base64.b64encode(SVG + b" ").decode()
    with pytest.raises(FeedbackError):
        normalize_publications(changed, observed_at=fixture.OBSERVED, synthetic=True)
    dropped = copy.deepcopy(bundle)
    del dropped["sessions"][0]["state"][units.POLICY_FIELD]
    with pytest.raises(FeedbackError, match="policy mismatch"):
        normalize_publications(dropped, observed_at=fixture.OBSERVED, synthetic=True)
