"""Policy boundaries: names, sizes, modes and stored inventories. All bytes are synthetic."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from test_briefing import DAY, INVOCATION, fixture, git, publication
from test_capture import INTENT, SCOPE, START, entry_for, intent, publish

from modeler.feedback import capture
from modeler.feedback import publication_unit as units
from modeler.feedback.core import FeedbackError, canonical_bytes, sha256_bytes

POLICY = {units.POLICY_FIELD: units.POLICY}
SVG = b'<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0 L1 1"/></svg>\n'
CHART = "assets/macro-rates_us.svg"


def world(tmp_path, change=None):
    """A committed unit with macro.md and one macro chart; ``change(unit_dir)`` alters it."""
    day, _, digest = fixture(tmp_path)
    checkout = tmp_path / "reports"
    checkout.mkdir()
    git(checkout, "init")
    identity = ("-c", "user.name=Synthetic", "-c", "user.email=test@example.invalid")
    git(checkout, *identity, "commit", "--allow-empty", "-m", "Synthetic baseline")
    baseline = git(checkout, "rev-parse", "HEAD")
    publication(day, tmp_path, digest)
    unit = checkout / capture._unit_path(DAY)
    (unit / "macro.md").write_bytes((unit / "README.md").read_bytes())
    (unit / "assets").mkdir()
    (unit / CHART).write_bytes(SVG)
    if change:
        change(unit)
    git(checkout, "add", "-A")
    git(checkout, *identity, "commit", "-m", "Synthetic macro unit")
    config = {
        **POLICY,
        "checkout_dir": str(checkout),
        "run_dir": str(day),
        "report_date": DAY,
        "feedback_capture": {"output_root": str(tmp_path / "capture"), "session_id": "policy"},
    }
    capture.begin_session(
        config,
        started_at=START,
        baseline_remote_head=baseline,
        day_unit_absent=True,
        no_prior_unit_history=True,
        producer_scope=SCOPE,
    )
    return config, {**entry_for(day, checkout, digest), **POLICY}, baseline


def test_accepted_unit_round_trips(tmp_path):
    config, entry, baseline = world(tmp_path)
    pending = intent(config, entry, baseline)
    record = publish(config, entry, baseline, pending=pending)
    assert set(record[units.INVENTORY_FIELD]) == units.MARKDOWN_FILES | {"macro.md", CHART}
    saved = capture.read_capture(config, record["capture_ref"])
    assert saved["artifacts"][sha256_bytes(SVG)] == SVG
    assert capture.coverage_summary(config)["coverage_status"] == "covered"
    assert record["invocation_id"] == INVOCATION


def replace(name, raw):
    def change(unit):
        path = unit / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)

    return change


def symlink(unit):
    (unit / CHART).unlink()
    (unit / CHART).symlink_to("../README.md")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (replace("notes.md", b"x"), "unknown file"),
        (replace("assets/other.svg", SVG), "unknown file"),
        (replace("assets/deep/macro-a.svg", SVG), "unknown file"),
        (replace("assets/macro-a.png", SVG), "unknown file"),
        (lambda unit: (unit / "us-stocks.md").unlink(), "missing a required"),
        (lambda unit: (unit / "macro.md").unlink(), "require the macro page"),
        (replace(CHART, b"<svg>" + b" " * units.SVG_MAX_BYTES + b"</svg>"), "200 KiB"),
        (replace(CHART, b"<svg><script>1</script></svg>"), "validator"),
        (replace(CHART, b"not an svg"), "validator"),
        (replace("macro.md", b"no front matter\n"), "source binding"),
        (lambda unit: os.chmod(unit / CHART, 0o755), "nonregular"),
        (symlink, "nonregular"),
        (
            lambda unit: [
                (unit / f"assets/macro-{i}.svg").write_bytes(SVG)
                for i in range(units.MACRO_CHART_LIMIT)
            ],
            "too many",
        ),
    ],
)
def test_wrong_unit_is_refused_and_the_reason_is_kept(tmp_path, change, message):
    config, entry, baseline = world(tmp_path, change)
    with pytest.raises(FeedbackError, match="failure recorded"):
        intent(config, entry, baseline)
    last = capture.read_capture(config)["records"][-1]
    assert last["kind"] == "intent_failed" and message in last["detail"]
    assert capture.coverage_summary(config)["coverage_status"] == "awaiting_coverage"


def test_names_and_sizes_are_refused_before_any_blob_is_read(tmp_path, monkeypatch):
    config, entry, baseline = world(tmp_path, replace("assets/other.svg", SVG))
    calls = []
    original = capture._git

    def spy(checkout, *args):
        calls.append(args[0])
        return original(checkout, *args)

    monkeypatch.setattr(capture, "_git", spy)
    with pytest.raises(FeedbackError):
        intent(config, entry, baseline)
    assert "ls-tree" in calls and "show" not in calls


def test_policy_cannot_change_inside_a_session(tmp_path):
    config, entry, baseline = world(tmp_path)
    bare = {k: v for k, v in config.items() if k != units.POLICY_FIELD}
    with pytest.raises(FeedbackError, match="policy mismatch"):
        capture.read_capture(bare)
    with pytest.raises(FeedbackError, match="policy mismatch"):
        intent(bare, entry, baseline)
    with pytest.raises(FeedbackError, match="unsupported"):
        capture.read_capture({**config, units.POLICY_FIELD: "markdown-svg.v1"})


@pytest.mark.parametrize("edit", ["size", "hash", "drop", "policy"])
def test_edited_record_is_refused(tmp_path, edit):
    config, entry, baseline = world(tmp_path)
    record = publish(config, entry, baseline, pending=intent(config, entry, baseline))
    root = Path(config["feedback_capture"]["output_root"])
    body = json.loads((root / "objects" / f"{record['capture_ref']}.json").read_bytes())
    if edit == "size":
        body[units.INVENTORY_FIELD][CHART]["bytes"] += 1
    elif edit == "hash":
        body[units.INVENTORY_FIELD][CHART]["sha256"] = "0" * 64
    elif edit == "drop":
        del body[units.INVENTORY_FIELD][CHART]
    else:
        del body[units.POLICY_FIELD]
    raw = canonical_bytes(body)
    ref = sha256_bytes(raw)
    (root / "objects" / f"{ref}.json").write_bytes(raw)
    state_path = root / "sessions/policy/state.json"
    state = json.loads(state_path.read_bytes())
    state_path.write_bytes(canonical_bytes({**state, "head_ref": ref}))
    with pytest.raises(FeedbackError):
        capture.read_capture(config, ref)


def test_different_screen_file_after_intent_is_a_source_change(tmp_path):
    config, entry, baseline = world(tmp_path)
    screen = Path(entry["run_dir"]) / f"screen-{DAY}.json"
    screen.write_bytes(b'{"synthetic":1}\n')
    pending = intent(config, entry, baseline)
    screen.write_bytes(b'{"synthetic":2}\n')
    with pytest.raises(FeedbackError):
        publish(config, entry, baseline, pending=pending)
    last = capture.read_capture(config)["records"][-1]
    assert "changed after publication intent" in last["detail"]
    assert INTENT < last["observed_at"]
