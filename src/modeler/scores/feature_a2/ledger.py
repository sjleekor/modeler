"""Freeze-tag guard and attempt ledger of A-2 (same format as research A's ``seal_ledger.jsonl``).

``predict`` and ``score`` refuse to run unless the annotated git tag ``feature-a2-frozen`` exists.
Each opening appends one JSON line to ``<out_root>/seal_ledger.jsonl`` with the phase, the tag
commit, HEAD and a UTC time. A phase opens once unless ``allow_reopen`` is given (then the record
says ``reopen: true``).

Labels of the training rows (decision dates 2016-03..2025-06) are read through research A's
``labels.py`` and its seal grant. Research A's ``open_seal`` is tied to the tag name
``earnings-a2-frozen``; here its git runner maps that name to the A-2 tag, so the same check runs
against ``feature-a2-frozen`` in this repository and the grant record lands in the A-2 ledger
(its ``tag`` field still reads ``earnings-a2-frozen``; the A-2 record next to it carries the real tag).
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from modeler.scores.earnings_a import seal
from modeler.scores.feature_a2 import spec

PHASE_FREEZE = "A2_FREEZE"
PHASE_PREDICT = "A2_PREDICT"
PHASE_OVERLAP = "A2_OVERLAP"
PHASE_SCORE = "A2_SCORE"
PHASES = (PHASE_FREEZE, PHASE_PREDICT, PHASE_OVERLAP, PHASE_SCORE)
_A_TAG = seal.STAGE2_TAG


def subprocess_runner(repo_dir: Path) -> seal.GitRunner:
    def run(args: Sequence[str]) -> tuple[int, str]:
        p = subprocess.run(
            ["git", "-C", str(repo_dir), *args], capture_output=True, text=True, check=False
        )
        return p.returncode, p.stdout

    return run


def remap_tag(runner: seal.GitRunner, tag: str = spec.A2_TAG) -> seal.GitRunner:
    """Wrap ``runner``: research A's tag name becomes ``tag`` in each call and back in the answer."""

    def run(args: Sequence[str]) -> tuple[int, str]:
        rc, out = runner([a.replace(_A_TAG, tag) for a in args])
        return rc, out.replace(tag, _A_TAG)  # research A compares the answer with its own tag name

    return run


def check_tag(
    repo_dir: Path, runner: seal.GitRunner | None = None, tag: str = spec.A2_TAG
) -> tuple[str, str]:
    """Return (tag commit, HEAD) of the annotated ``tag``; raise ``SealViolation`` when it is missing."""
    run = runner or subprocess_runner(repo_dir)
    rc, out = run(["tag", "-l", tag])
    if rc != 0 or out.strip() != tag:
        raise seal.SealViolation(f"git tag {tag!r} not found in {repo_dir}; A-2 stays closed")
    rc, kind = run(["cat-file", "-t", f"refs/tags/{tag}"])
    if rc != 0 or kind.strip() != "tag":
        raise seal.SealViolation(f"git tag {tag!r} is not an annotated tag")
    rc, tag_commit = run(["rev-list", "-n", "1", tag])
    if rc != 0 or not tag_commit.strip():
        raise seal.SealViolation(f"cannot resolve commit of tag {tag!r}")
    rc, head = run(["rev-parse", "HEAD"])
    if rc != 0 or not head.strip():
        raise seal.SealViolation("cannot resolve HEAD commit")
    return tag_commit.strip(), head.strip()


def read_ledger(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _append(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True, default=str) + "\n")


def open_phase(
    phase: str,
    *,
    repo_dir: str | Path,
    ledger_path: str | Path,
    allow_reopen: bool = False,
    extra: dict[str, Any] | None = None,
    git_runner: seal.GitRunner | None = None,
) -> dict[str, Any]:
    """Verify the tag, check the ledger and append one record for ``phase``."""
    if phase not in PHASES:
        raise seal.SealViolation(f"unknown A-2 phase {phase!r}")
    repo = Path(repo_dir)
    tag_commit, head = check_tag(repo, git_runner)
    ledger = Path(ledger_path)
    prior = [r for r in read_ledger(ledger) if r.get("phase") == phase]
    if prior and not allow_reopen:
        raise seal.SealViolation(f"{phase} already opened once")
    record: dict[str, Any] = {
        "phase": phase,
        "opened_at": datetime.now(UTC).isoformat(),
        "tag": spec.A2_TAG,
        "tag_commit": tag_commit,
        "head_commit": head,
        "reopen": bool(prior),
    }
    record.update(extra or {})
    _append(ledger, record)
    return record


def open_label_grant(
    *,
    repo_dir: str | Path,
    ledger_path: str | Path,
    allow_reopen: bool = False,
    git_runner: seal.GitRunner | None = None,
) -> seal.SealGrant:
    """Research A's ``STAGE2_PAST`` grant (DEV + GAP + SEALED label rows) checked against the A-2 tag."""
    repo = Path(repo_dir)
    run = remap_tag(git_runner or subprocess_runner(repo))
    return seal.open_seal_grant(
        seal.Phase.STAGE2_PAST,
        repo_dir=repo,
        ledger_path=ledger_path,
        allow_reopen=allow_reopen,
        git_runner=run,
    )
