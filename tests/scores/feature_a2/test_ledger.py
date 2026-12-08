import json
import subprocess
from pathlib import Path

import pytest

from modeler.scores.earnings_a import seal
from modeler.scores.feature_a2 import ledger, spec


def _repo(tmp_path: Path, tag: str | None = spec.A2_TAG, annotated: bool = True) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()

    def g(*a):
        subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)

    g("init", "-q")
    g("config", "user.email", "t@example.com")
    g("config", "user.name", "t")
    (repo / "f.txt").write_text("x")
    g("add", "f.txt")
    g("commit", "-q", "-m", "init")
    if tag:
        if annotated:
            g("tag", "-a", tag, "-m", "freeze")
        else:
            g("tag", tag)
    return repo


def test_phase_refuses_without_tag_and_writes_nothing(tmp_path):
    repo = _repo(tmp_path, tag=None)
    led = tmp_path / "out" / "seal_ledger.jsonl"
    with pytest.raises(seal.SealViolation, match="feature-a2-frozen"):
        ledger.open_phase(ledger.PHASE_PREDICT, repo_dir=repo, ledger_path=led)
    assert not led.exists()
    # research A's tag does not open A-2
    subprocess.run(["git", "-C", str(repo), "tag", "-a", seal.STAGE2_TAG, "-m", "x"], check=True)
    with pytest.raises(seal.SealViolation):
        ledger.open_phase(ledger.PHASE_PREDICT, repo_dir=repo, ledger_path=led)


def test_lightweight_tag_is_refused(tmp_path):
    repo = _repo(tmp_path, annotated=False)
    with pytest.raises(seal.SealViolation, match="annotated"):
        ledger.open_phase(ledger.PHASE_PREDICT, repo_dir=repo, ledger_path=tmp_path / "l.jsonl")


def test_open_once_then_reopen_is_recorded(tmp_path):
    repo = _repo(tmp_path)
    led = tmp_path / "sub" / "seal_ledger.jsonl"
    rec = ledger.open_phase(ledger.PHASE_PREDICT, repo_dir=repo, ledger_path=led, extra={"k": 1})
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    assert rec["tag"] == spec.A2_TAG and rec["tag_commit"] == head == rec["head_commit"]
    assert rec["reopen"] is False and rec["k"] == 1
    with pytest.raises(seal.SealViolation, match="already opened once"):
        ledger.open_phase(ledger.PHASE_PREDICT, repo_dir=repo, ledger_path=led)
    # other phases are independent; a reopen needs the flag and is marked
    ledger.open_phase(ledger.PHASE_SCORE, repo_dir=repo, ledger_path=led)
    again = ledger.open_phase(
        ledger.PHASE_PREDICT, repo_dir=repo, ledger_path=led, allow_reopen=True
    )
    assert again["reopen"] is True
    rows = [json.loads(x) for x in led.read_text().splitlines()]
    assert [r["phase"] for r in rows] == ["A2_PREDICT", "A2_SCORE", "A2_PREDICT"]


def test_unknown_phase(tmp_path):
    with pytest.raises(seal.SealViolation):
        ledger.open_phase("NOPE", repo_dir=tmp_path, ledger_path=tmp_path / "l")


def test_label_grant_is_stage2_past_checked_against_the_a2_tag(tmp_path):
    repo = _repo(tmp_path, tag=None)
    led = tmp_path / "seal_ledger.jsonl"
    with pytest.raises(seal.SealViolation):
        ledger.open_label_grant(repo_dir=repo, ledger_path=led)
    assert not led.exists()
    subprocess.run(["git", "-C", str(repo), "tag", "-a", spec.A2_TAG, "-m", "x"], check=True)
    grant = ledger.open_label_grant(repo_dir=repo, ledger_path=led)
    assert grant.phase is seal.Phase.STAGE2_PAST
    assert set(grant.allowed_dates) == set(spec.TRAIN_DATES)  # 2016-03..2025-06 only
    assert (
        seal.CONFIRM_DATES[0] not in grant.allowed_dates
        and spec.FORWARD_DATE not in grant.allowed_dates
    )
    with pytest.raises(seal.SealViolation, match="already opened once"):
        ledger.open_label_grant(repo_dir=repo, ledger_path=led)


def test_remap_replaces_only_the_tag_name():
    seen = []
    run = ledger.remap_tag(lambda a: seen.append(list(a)) or (0, ""))
    run(["tag", "-l", seal.STAGE2_TAG])
    run(["rev-list", "-n", "1", seal.STAGE2_TAG])
    run(["cat-file", "-t", f"refs/tags/{seal.STAGE2_TAG}"])
    assert seen[0][-1] == spec.A2_TAG and seen[1][-1] == spec.A2_TAG
    assert seen[2][-1] == f"refs/tags/{spec.A2_TAG}"


def test_training_dates_are_2016_03_to_2025_06():
    assert (
        spec.TRAIN_DATES[0].isoformat() == "2016-03-31"
        and spec.TRAIN_DATES[-1].isoformat() == "2025-06-30"
    )
    assert len(spec.TRAIN_DATES) == 38 and len(spec.ALL_DATES) == 43
    assert spec.ALL_DATES[-1] == spec.FORWARD_DATE
