"""Rehearsal of the capture rollout against a local fake Cronicle and temporary directories."""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import subprocess
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import test_feedback_capture_wrapper as wrapper

PROJECT = Path(__file__).resolve().parents[3]
SOURCE = PROJECT / "deploy/feedback/capture_rollout.py"
_spec = importlib.util.spec_from_file_location("capture_rollout", SOURCE)
ro = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ro)


class FakeCronicle(HTTPServer):
    def __init__(self, serving: Path):
        super().__init__(("127.0.0.1", 0), Handler)
        self.events = {
            name: {
                "id": name,
                "enabled": 1,
                "modified": 1,
                "timing": {"hours": [10]},
                "timeout": 900,
                "params": {
                    "annotate": 1,
                    "json": 0,
                    "script": ro.original_script(name, serving) + "\n",
                },
            }
            for name in ro.EVENTS
        }
        self.jobs, self.updates, self.fail_at, self.broken = {}, 0, None, False

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_port}"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, value):
        raw = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.server.broken:
            return self.send_error(503)
        if self.headers["X-API-Key"] != "synthetic":
            return self.reply({"code": "api", "description": "bad key"})
        if "get_active_jobs" in self.path:
            return self.reply({"code": 0, "jobs": self.server.jobs})
        return self.reply({"code": 0, "event": self.server.events[self.path.split("id=")[1]]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.updates += 1
        if self.server.updates == self.server.fail_at:
            return self.reply({"code": "event", "description": "synthetic failure"})
        self.server.events[body.pop("id")].update(body, modified=2)
        return self.reply({"code": 0})


class Noon(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 12, 25, 13, 0, tzinfo=tz)


@pytest.fixture
def world(tmp_path, monkeypatch):
    tmp_path = tmp_path.resolve()
    serving, root, lake = tmp_path / "serving", tmp_path / "feedback", tmp_path / "lake/output"
    lake.mkdir(parents=True)
    expected = {}
    for name in ro.EXPECTED:
        raw = b"#!/bin/bash\nenv | grep ^FEEDBACK_ | sort\necho args $*\n"
        ro.write(serving / name, raw, 0o755)
        expected[name] = ro.sha(raw)
    monkeypatch.setattr(ro, "EXPECTED", expected)
    monkeypatch.setattr(ro, "datetime", Noon)
    registry = tmp_path / "registry.json"
    registry.write_text("{}\n")
    settings = tmp_path / "capture.json"
    settings.write_bytes(
        ro.dump(
            {
                "schema": ro.SCHEMA,
                "enabled": False,
                "epoch_id": "synthetic",
                "output_root": str(lake / "prediction_feedback/captures"),
                "publication_unit_policy": "markdown-macro-svg.v1",
                "producer_scope": {},
            }
        )
    )
    # The files under test come from the working tree, as a commit would hold them.
    repo = tmp_path / "repo"
    for name in ro.FILES:
        ro.write(repo / name, (PROJECT / name).read_bytes(), 0o644)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    for command in (["init", "-q"], ["add", "."], ["commit", "-qm", "synthetic"]):
        subprocess.run([*git, *command], check=True, capture_output=True)
    fake = FakeCronicle(serving)
    threading.Thread(target=fake.serve_forever, daemon=True).start()
    bundle = tmp_path / "bundle"

    def run(command, *extra, key="synthetic"):
        monkeypatch.setattr("sys.stdin", io.StringIO(key + "\n"))
        base = ["--serving", str(serving), "--feedback", str(root), "--api", fake.url]
        return ro.main([command, *base, *extra])

    def build():
        names = ("--repo", str(repo), "--commit", "HEAD", "--out", str(bundle))
        return ro.main(["build", *names, "--settings", str(settings), "--registry", str(registry)])

    fake.run, fake.build, fake.root, fake.bundle = run, build, root, bundle
    fake.settings_source, fake.serving = settings, serving
    yield fake
    fake.shutdown()
    fake.server_close()


def _install(world):
    assert world.build() == 0
    assert world.run("install", "--bundle", str(world.bundle), "--apply") == 0


def _enabled(world):
    return json.loads((world.root / "config/capture.json").read_bytes())["enabled"]


def _scripts(world):
    return {k: v["params"]["script"].rstrip("\n") for k, v in world.events.items()}


def test_round_trip_changes_only_the_scripts(world, capsys):
    before = copy.deepcopy(world.events)
    _install(world)
    assert world.events == before and _enabled(world) is False
    assert world.run("check") == 0
    assert world.run("enable", "--apply") == 0
    assert _enabled(world) is True
    for name, event in world.events.items():
        old = before[name]
        assert {k: v for k, v in event.items() if k not in ("params", "modified")} == {
            k: v for k, v in old.items() if k not in ("params", "modified")
        }
        assert event["params"]["annotate"] == 1
        ran = subprocess.run(
            ["bash", "-c", event["params"]["script"]], capture_output=True, text=True, check=True
        )
        code = next((world.root / "releases").iterdir())
        assert ran.stdout.splitlines() == [
            f"FEEDBACK_CAPTURE_CODE_ROOT={code}",
            f"FEEDBACK_CAPTURE_SETTINGS={world.root}/config/capture.json",
            f"args {ro.STAGES[name]}",
        ]
    assert world.run("check") == 0
    assert world.run("disable", "--apply") == 0
    assert _enabled(world) is False
    assert _scripts(world) == {k: v["params"]["script"].rstrip("\n") for k, v in before.items()}
    assert "synthetic\n" not in capsys.readouterr().out  # the key is not printed


def test_dry_runs_change_nothing(world):
    assert world.build() == 0
    assert world.run("install", "--bundle", str(world.bundle)) == 0
    assert not world.root.exists()
    assert world.run("install", "--bundle", str(world.bundle), "--apply") == 0
    assert world.run("enable") == 0 and world.run("disable") == 0
    assert world.updates == 0 and _enabled(world) is False


@pytest.mark.parametrize("position", [1, 3, 5])
def test_a_failed_update_restores_the_events(world, position):
    before = _scripts(world)
    _install(world)
    world.fail_at = position
    assert world.run("enable", "--apply") == 1
    assert _scripts(world) == before and _enabled(world) is False


def test_disable_leaves_a_foreign_change_and_still_stops_the_capture(world):
    _install(world)
    assert world.run("enable", "--apply") == 0
    foreign = "#!/bin/bash\necho someone else"
    world.events[ro.EVENTS[2]]["params"]["script"] = foreign
    assert world.run("disable", "--apply") == 1
    assert _enabled(world) is False
    now = _scripts(world)
    assert now.pop(ro.EVENTS[2]) == foreign
    assert all("FEEDBACK" not in script for script in now.values())


@pytest.mark.parametrize("trouble", ["cronicle_down", "no_key", "stray_file", "changed_file"])
def test_disable_always_stops_the_capture_first(world, trouble):
    """The rollback must not wait for Cronicle or for a clean install."""
    before = _scripts(world)
    _install(world)
    assert world.run("enable", "--apply") == 0
    code = next((world.root / "releases").iterdir())
    if trouble == "cronicle_down":
        world.broken = True
    elif trouble == "stray_file":
        ro.write(code / "src/modeler/__pycache__/x.pyc", b"x")
    elif trouble == "changed_file":
        ro.write(code / ro.FILES[3], b"changed\n")
    status = world.run("disable", "--apply", key="" if trouble == "no_key" else "synthetic")
    assert _enabled(world) is False
    if trouble in ("cronicle_down", "no_key"):
        assert status == 1
        world.broken = False
        assert world.run("disable", "--apply") == 0  # the second try finishes the events
    else:
        assert status == 0
    assert _scripts(world) == before


@pytest.mark.parametrize("error", [KeyboardInterrupt, BrokenPipeError, KeyError])
def test_an_interrupted_enable_restores_the_events(world, monkeypatch, error):
    """Ctrl-C, a lost SSH output or an odd reply in the middle leaves nothing half done."""
    before = _scripts(world)
    _install(world)
    real, calls = ro.Cronicle.set_script, []

    def flaky(self, event, script):
        real(self, event, script)
        calls.append(event["id"])
        if len(calls) == 3:
            raise error("synthetic")

    monkeypatch.setattr(ro.Cronicle, "set_script", flaky)
    try:
        assert world.run("enable", "--apply") == 1
    except KeyboardInterrupt:
        pass
    assert _scripts(world) == before and _enabled(world) is False


@pytest.mark.parametrize("how", ["SIGHUP", "SIGTERM", "SIGINT", "closed_output"])
def test_a_lost_connection_in_a_real_process_restores_the_events(world, tmp_path, how):
    """The same script in its own process, hit after the second event was changed."""
    before = _scripts(world)
    _install(world)
    stub = tmp_path / "stub.py"
    stub.write_text(
        "import datetime, importlib.util, os, signal, sys\n"
        f"spec = importlib.util.spec_from_file_location('ro', {str(SOURCE)!r})\n"
        "ro = importlib.util.module_from_spec(spec); spec.loader.exec_module(ro)\n"
        f"ro.EXPECTED = {ro.EXPECTED!r}\n"
        "class Noon(datetime.datetime):\n"
        "    now = classmethod(lambda c, tz=None: c(2026, 12, 25, 13, 0, tzinfo=tz))\n"
        "ro.datetime = Noon\n"
        "real, seen = ro.Cronicle.set_script, []\n"
        "def hit(self, event, script):\n"
        "    real(self, event, script); seen.append(1)\n"
        "    if len(seen) == 2:\n"
        f"        how = {how!r}\n"
        "        if how == 'closed_output':\n"
        "            r, w = os.pipe(); os.close(r); os.dup2(w, 1)\n"
        "        else:\n"
        "            os.kill(os.getpid(), getattr(signal, how))\n"
        "ro.Cronicle.set_script = hit\n"
        "sys.exit(ro.main(sys.argv[1:]))\n"
    )
    base = ["--serving", str(world.serving), "--feedback", str(world.root), "--api", world.url]
    done = subprocess.run(
        [sys.executable, "-I", str(stub), "enable", *base, "--apply"],
        input="synthetic\n",
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.returncode != 0
    assert world.updates == 4  # two events changed, the same two put back
    assert _scripts(world) == before and _enabled(world) is False


def test_disable_finishes_a_half_enabled_state(world):
    """A killed enable leaves a mix of scripts; enable refuses it and disable clears it."""
    before = _scripts(world)
    _install(world)
    assert world.run("enable", "--apply") == 0
    for name in ro.EVENTS[2:]:
        world.events[name]["params"]["script"] = before[name]
    assert world.run("enable", "--apply") == 1
    assert world.run("disable", "--apply") == 0
    assert _scripts(world) == before and _enabled(world) is False


@pytest.mark.parametrize(
    ("moment", "status"),
    [((2026, 12, 28, 10, 5), 1), ((2026, 12, 28, 11, 0), 0), ((2026, 12, 26, 10, 5), 0)],
)
def test_enable_stays_out_of_the_weekday_briefing_window(world, monkeypatch, moment, status):
    _install(world)
    monkeypatch.setattr(Noon, "now", classmethod(lambda c, tz=None: c(*moment, tzinfo=tz)))
    assert world.run("enable", "--apply") == status


def test_enable_refuses_unsafe_states(world, monkeypatch):
    assert world.run("enable", "--apply") == 1  # not installed
    _install(world)
    assert world.run("enable", "--apply", key="wrong") == 1
    world.jobs = {"j1": {"event_title": "Market Briefing Run 10:00"}}
    assert world.run("enable", "--apply") == 1
    world.jobs = {}
    monkeypatch.setattr(Noon, "now", classmethod(lambda c, tz=None: c(2026, 12, 25, 22, 50)))
    assert world.run("enable", "--apply") == 1
    monkeypatch.undo()
    assert world.updates == 0 and _enabled(world) is False


def test_changed_publisher_or_code_stops_the_enable(world):
    _install(world)
    ro.write(world.serving / "publisher/publish_reports.py", b"changed\n")
    assert world.run("check") == 1
    assert world.run("enable", "--apply") == 1
    assert world.updates == 0


def test_tampered_install_stops_the_enable(world):
    _install(world)
    code = next((world.root / "releases").iterdir())
    ro.write(code / ro.FILES[3], b"changed\n")
    assert world.run("enable", "--apply") == 1
    assert world.updates == 0


@pytest.mark.parametrize(
    "change",
    [
        {"enabled": True},
        {"epoch_id": "activation-pending"},
        {"publication_unit_policy": None},
        {"producer_scope": {"reviewed": True}},
        {"producer_scope": {"registry_sha256": "0" * 64}},
    ],
)
def test_build_refuses_bad_settings(world, change):
    value = json.loads(world.settings_source.read_bytes())
    world.settings_source.write_bytes(ro.dump({**value, **change}))
    assert world.build() == 1
    assert not world.bundle.exists()


def test_the_installed_files_alone_capture_a_wrapper_run(world, tmp_path, monkeypatch):
    """The publisher runs the observer from the 11 installed files, not from the project."""
    _install(world)
    code = next((world.root / "releases").iterdir())
    base = tmp_path / "briefing"
    base.mkdir()
    release, config, remote, settings = wrapper._setup(base, monkeypatch)
    monkeypatch.setenv("FEEDBACK_CAPTURE_CODE_ROOT", str(code))
    stages = wrapper.mp._wrapper_run(release, config, wrapper.D1, "2026-09-29T10:00:00+09:00")
    assert stages["publication"] == "published"
    _, (record,) = wrapper._captured(settings)
    assert record["reports_commit"] == remote.remote_head()
    assert set(record["collector_files_sha256"]) == {
        Path(name).name for name in ro.FILES if "/feedback/" in name
    }
    assert not list(code.rglob("__pycache__"))
