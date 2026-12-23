#!/usr/bin/env python3
"""Install, enable and roll back the report capture (F3, capture only). Stdlib only.

    build     Mac: put the 11 observer files of one commit, the settings and the registry in a bundle
    check     server: compare publisher, wrapper and the five Cronicle events; changes nothing
    install   server: copy the bundle to its own release directory; no event refers to it yet
    enable    server: turn the settings on, then add two exports to the run and monitor events
    disable   server: turn the settings off, then put the original event scripts back

``install``, ``enable`` and ``disable`` only print their plan unless ``--apply`` is given. The
publisher, serving release, ops.json and pins.json are never written. The Cronicle key is read from
stdin and never printed. ``disable`` keeps the captured evidence and the installed code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

KST = timezone(timedelta(hours=9))
FILES = tuple(
    f"src/modeler/{name}"
    for name in (
        "__init__.py",
        "feedback/__init__.py",
        "feedback/briefing.py",
        "feedback/capture.py",
        "feedback/core.py",
        "feedback/publication_unit.py",
        "feedback/publisher_capture.py",
        "feedback/receipt.py",
        "feedback/store.py",
        "reporting/__init__.py",
        "reporting/markdown.py",
    )
)
EVENTS = (
    "market_briefing_run",
    "market_briefing_monitor_1015",
    "market_briefing_monitor_1017",
    "market_briefing_monitor_1022",
    "market_briefing_monitor_1032",
)
STAGES = ("run", "monitor --attempt 0", "monitor --attempt 1", "monitor --attempt 2")
STAGES = dict(zip(EVENTS, (*STAGES, "monitor --attempt 3"), strict=True))
SERVING = "/home/whi/apps/market-briefing/serving"
FEEDBACK = "/home/whi/apps/prediction-feedback"
API = "http://127.0.0.1:3012"
SCHEMA = "prediction-feedback-capture-settings.v1"
FLAGS = ("reviewed", "registry_complete", "controlled_epoch")
# Values read from the server on 2026-12-23. A difference means: look before changing anything.
EXPECTED = {
    "publisher/publish_reports.py": (
        "32088329a90d96cb60ea7059989654f3bc7c9feb79b5952c6b77264726c9e91d"
    ),
    "bin/briefing-stage.sh": "1e1a268b9288d2b5172c2aaf366479f9dc29e473a875e2d88a593e4026779f98",
    "config/ops.json": "dac07895b195293e39c1706e0e863f66f5acc30443d9540935d01a1b2b7fc08f",
    "config/pins.json": "d3225be8e79c3f887d9ded1c8871919acee5a2ea0baf6f2b9f8e7aea235804b1",
}


class RolloutError(Exception):
    pass


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def dump(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def say(*parts) -> None:
    """Progress text only: a closed SSH output must not stop a rollback."""
    try:
        print(*parts, flush=True)
    except OSError:
        pass


def write(path: Path, raw: bytes, mode: int = 0o440) -> None:
    """Atomic write; callers decide whether replacing is allowed."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o750)
    fd, name = tempfile.mkstemp(prefix=".partial-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(name, mode)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def original_script(event: str, serving: Path) -> str:
    return f"#!/bin/bash\nset -euo pipefail\nexec {serving}/bin/briefing-stage.sh {STAGES[event]}"


def capture_script(event: str, serving: Path, settings: Path, code: Path) -> str:
    head, last = original_script(event, serving).rsplit("\n", 1)
    exports = (
        f"export FEEDBACK_CAPTURE_SETTINGS={settings}\nexport FEEDBACK_CAPTURE_CODE_ROOT={code}"
    )
    return f"{head}\n{exports}\n{last}"


def check_settings(settings: dict, registry: bytes) -> None:
    if settings.get("schema") != SCHEMA or settings.get("enabled") is not False:
        raise RolloutError("bundle settings must use the capture schema and start disabled")
    if settings.get("publication_unit_policy") != "markdown-macro-svg.v1":
        raise RolloutError("bundle settings must name the macro publication policy")
    epoch = settings.get("epoch_id")
    if not isinstance(epoch, str) or not epoch or "pending" in epoch:
        raise RolloutError("bundle settings need a real epoch id")
    if not Path(str(settings.get("output_root"))).is_absolute():
        raise RolloutError("output_root must be absolute")
    scope = settings.get("producer_scope") or {}
    if scope.get("registry_sha256") not in (None, sha(registry)):
        raise RolloutError("registry hash does not match the bundled registry")
    flags = [scope.get(name) for name in FLAGS]
    if any(flags) and not (all(f is True for f in flags) and scope.get("registry_sha256")):
        raise RolloutError("registry flags must be all false, or all true with a hash")


class Cronicle:
    def __init__(self, base: str, key: str):
        self.base, self.key = base.rstrip("/"), key
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(self, name: str, query: str = "", body: dict | None = None) -> dict:
        request = urllib.request.Request(
            f"{self.base}/api/app/{name}/v1{query}",
            data=None if body is None else json.dumps(body).encode(),
            headers={"X-API-Key": self.key, "Content-Type": "application/json"},
        )
        try:
            with self.opener.open(request, timeout=15) as response:
                value = json.loads(response.read())
        except (OSError, ValueError) as exc:
            raise RolloutError(f"Cronicle {name} failed: {type(exc).__name__}") from None
        if value.get("code") != 0:
            raise RolloutError(f"Cronicle {name} refused: {value.get('description')}")
        return value

    def events(self) -> dict[str, dict]:
        return {name: self.call("get_event", f"?id={name}")["event"] for name in EVENTS}

    def active(self) -> list[str]:
        jobs = self.call("get_active_jobs").get("jobs") or {}
        return sorted(str(j.get("event_title") or j.get("event")) for j in jobs.values())

    def set_script(self, event: dict, script: str) -> None:
        # update_event replaces params as a whole, so every other param is sent back unchanged.
        params = {**event["params"], "script": script}
        self.call("update_event", body={"id": event["id"], "params": params})
        now = self.call("get_event", f"?id={event['id']}")["event"]
        volatile = {"modified", "params"}
        same = {k: v for k, v in event.items() if k not in volatile} == {
            k: v for k, v in now.items() if k not in volatile
        }
        if now["params"] != params or not same:
            raise RolloutError(f"{event['id']}: event differs from the request after the update")


class Rollout:
    def __init__(self, args):
        self.apply = getattr(args, "apply", False)
        self.serving, self.root = Path(args.serving), Path(args.feedback)
        self.settings = self.root / "config/capture.json"
        self.key = None
        self.api_base = args.api

    def cronicle(self) -> Cronicle:
        if self.key is None:
            self.key = sys.stdin.readline().strip()
        if not self.key:
            raise RolloutError("pass the Cronicle key on stdin")
        return Cronicle(self.api_base, self.key)

    # -- facts ------------------------------------------------------------------------------
    def serving_problems(self) -> list[str]:
        found = []
        for name, expected in EXPECTED.items():
            path = self.serving / name
            if not path.is_file() or sha(path.read_bytes()) != expected:
                found.append(f"{name} differs from the value read on 2026-12-23")
        return found

    def record(self) -> tuple[Path, dict]:
        """Where the install put the code. The rollback needs only this, not intact files."""
        record = self.root / "config/installed.json"
        if not record.is_file():
            raise RolloutError("nothing is installed")
        value = json.loads(record.read_bytes())
        return self.root / "releases" / value["release"], value

    def installed(self) -> tuple[Path, dict]:
        code, value = self.record()
        for name, digest in value["files"].items():
            if sha((code / name).read_bytes()) != digest:
                raise RolloutError(f"installed file changed: {name}")
        present = {str(p.relative_to(code)) for p in code.rglob("*") if p.is_file()}
        if present != set(value["files"]):
            raise RolloutError("installed release holds unexpected files")
        return code, value

    def state(self, events: dict[str, dict], code: Path | None) -> dict[str, str]:
        result = {}
        for name, event in events.items():
            script = event["params"].get("script", "").rstrip("\n")
            if script == original_script(name, self.serving):
                result[name] = "original"
            elif code and script == capture_script(name, self.serving, self.settings, code):
                result[name] = "capture"
            else:
                result[name] = "unknown"
            if not event.get("enabled"):
                result[name] += " (event disabled)"
        return result

    # -- commands ---------------------------------------------------------------------------
    def check(self) -> int:
        try:
            code, _ = self.installed()
            print(f"installed: {code}")
        except RolloutError as exc:
            code = None
            print(f"installed: no ({exc})")
        if self.settings.is_file():
            print("settings enabled:", json.loads(self.settings.read_bytes())["enabled"])
        problems = self.serving_problems()
        api = self.cronicle()
        states = self.state(api.events(), code)
        for name, state in states.items():
            print(f"{name}: {state}")
        print("active jobs:", api.active() or "none")
        problems += [f"{n}: {s}" for n, s in states.items() if s not in ("original", "capture")]
        if len(set(states.values())) > 1:
            problems.append("events are not all in the same state")
        for item in problems:
            print("PROBLEM", item)
        return 1 if problems else 0

    def install(self, bundle: Path) -> int:
        manifest = json.loads((bundle / "bundle.json").read_bytes())
        if set(manifest["files"]) != set(FILES):
            raise RolloutError("bundle does not hold exactly the 11 observer files")
        contents = {name: (bundle / "code" / name).read_bytes() for name in FILES}
        for name, raw in contents.items():
            if sha(raw) != manifest["files"][name]:
                raise RolloutError(f"bundle file hash mismatch: {name}")
        settings_raw = (bundle / "capture.json").read_bytes()
        registry = (bundle / "registry.json").read_bytes()
        if (sha(settings_raw), sha(registry)) != (manifest["settings"], manifest["registry"]):
            raise RolloutError("bundle settings or registry hash mismatch")
        settings = json.loads(settings_raw)
        check_settings(settings, registry)
        if problems := self.serving_problems():
            raise RolloutError("; ".join(problems))
        code = self.root / "releases" / manifest["release"]
        output = Path(settings["output_root"])
        for path in (code, self.settings, output):
            if any(p.is_symlink() for p in (path, *path.parents)):
                raise RolloutError(f"path crosses a symlink: {path}")
        if not output.parent.parent.is_dir():
            raise RolloutError("the lake output directory is missing")
        if (self.root / "config").exists() or code.exists():
            raise RolloutError("already installed; a second install needs its own review")
        print(f"install 11 files -> {code}\nsettings (disabled) -> {self.settings}")
        if not self.apply:
            return self.dry()
        for name, raw in contents.items():
            write(code / name, raw)
        write(self.root / "config/registry.json", registry)
        write(self.settings, settings_raw)
        record = {k: manifest[k] for k in ("release", "commit", "files", "settings", "registry")}
        write(self.root / "config/installed.json", dump(record))
        self.installed()
        print("installed and verified; no event refers to it yet")
        return 0

    def guard(self, api: Cronicle) -> None:
        now = datetime.now(KST)
        if now.strftime("%H:%M") >= "22:45":
            raise RolloutError("no changes after 22:45 KST")
        if now.weekday() < 5 and "09:00" <= now.strftime("%H:%M") < "11:00":
            raise RolloutError("no changes on weekdays 09:00-11:00 KST (select, run, monitors)")
        if busy := [j for j in api.active() if "Briefing" in j or "briefing" in j]:
            raise RolloutError(f"briefing job is running: {busy}")

    def set_enabled(self, value: bool) -> None:
        settings = json.loads(self.settings.read_bytes())
        if settings["enabled"] is not value:
            write(self.settings, dump({**settings, "enabled": value}))

    def enable(self) -> int:
        code, _ = self.installed()
        if problems := self.serving_problems():
            raise RolloutError("; ".join(problems))
        api = self.cronicle()
        events = api.events()
        states = self.state(events, code)
        if set(states.values()) != {"original"}:
            raise RolloutError(f"events are not in the original state: {states}")
        for name in EVENTS:
            script = capture_script(name, self.serving, self.settings, code)
            print(f"--- {name}\n{script}")
        self.guard(api)
        if not self.apply:
            return self.dry()
        stamp = datetime.now(KST).strftime("%Y%m%dT%H%M%S")
        backup = self.root / "backup" / f"events-{stamp}.json"
        write(backup, dump(events))
        print(f"backup -> {backup}")
        stops = (signal.SIGHUP, signal.SIGTERM, signal.SIGINT)

        def stopped(sig, _frame):
            raise RolloutError(f"stopped by signal {sig}")

        previous = {sig: signal.signal(sig, stopped) for sig in stops}
        try:
            self.set_enabled(True)
            for name in EVENTS:
                script = capture_script(name, self.serving, self.settings, code)
                api.set_script(events[name], script)
                print(f"{name}: capture", flush=True)
        except BaseException as exc:  # whatever stops it, no event may stay half changed
            for sig in stops:
                signal.signal(sig, signal.SIG_IGN)
            say(f"FAILED {type(exc).__name__}: {exc}; putting the original scripts back")
            self.restore(api, code)
            raise
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        return 0

    def restore(self, api: Cronicle, code: Path) -> None:
        """Restore every event that holds our script. One failure does not stop the others."""
        failed = []
        try:
            self.set_enabled(False)
        except (OSError, ValueError, KeyError) as exc:
            failed.append(f"SETTINGS MAY STILL BE ON: {type(exc).__name__}: {exc}")
        for name in EVENTS:
            try:
                event = api.call("get_event", f"?id={name}")["event"]
                state = self.state({name: event}, code)[name].split(" ")[0]
                if state == "capture":
                    api.set_script(event, original_script(name, self.serving))
                elif state == "unknown":
                    raise RolloutError("script was changed by someone else; left as it is")
                say(f"{name}: original")
            except (RolloutError, OSError, ValueError, KeyError) as exc:
                failed.append(f"{name}: {type(exc).__name__}: {exc}")
        if failed:
            raise RolloutError("not everything was restored: " + "; ".join(failed))

    def disable(self) -> int:
        """The settings go off before anything that can fail: install files, key, Cronicle."""
        if self.apply and self.settings.is_file():
            self.set_enabled(False)
            say("settings: off (no new capture starts)")
        code, _ = self.record()
        api = self.cronicle()
        if not self.apply:
            print("settings -> disabled; events now:", self.state(api.events(), code))
            return self.dry()
        self.restore(api, code)
        return 0

    @staticmethod
    def dry() -> int:
        print("dry run: nothing changed (add --apply)")
        return 0


def build(args) -> int:
    out = Path(args.out)
    if out.exists():
        raise RolloutError("the bundle directory already exists")
    git = ["git", "-C", args.repo]
    commit = subprocess.check_output([*git, "rev-parse", f"{args.commit}^{{commit}}"], text=True)
    commit = commit.strip()
    contents = {f: subprocess.check_output([*git, "show", f"{commit}:{f}"]) for f in FILES}
    settings, registry = Path(args.settings).read_bytes(), Path(args.registry).read_bytes()
    check_settings(json.loads(settings), registry)
    for name, raw in contents.items():
        write(out / "code" / name, raw)
    write(out / "capture.json", settings)
    write(out / "registry.json", registry)
    write(out / "capture_rollout.py", Path(__file__).read_bytes())
    manifest = {
        "release": f"capture-{commit[:7]}",
        "commit": commit,
        "files": {name: sha(raw) for name, raw in contents.items()},
        "settings": sha(settings),
        "registry": sha(registry),
    }
    write(out / "bundle.json", dump(manifest))
    print(f"bundle {manifest['release']} -> {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    made = commands.add_parser("build")
    for name in ("--repo", "--commit", "--settings", "--registry", "--out"):
        made.add_argument(name, required=True)
    for name in ("check", "install", "enable", "disable"):
        sub = commands.add_parser(name)
        sub.add_argument("--serving", default=SERVING)
        sub.add_argument("--feedback", default=FEEDBACK)
        sub.add_argument("--api", default=API)
        if name != "check":
            sub.add_argument("--apply", action="store_true")
        if name == "install":
            sub.add_argument("--bundle", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            return build(args)
        rollout = Rollout(args)
        if args.command == "install":
            return rollout.install(Path(args.bundle))
        return getattr(rollout, args.command)()
    except (RolloutError, OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
        print(f"STOP {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
