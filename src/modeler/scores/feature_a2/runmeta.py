"""Run manifests and small output helpers for A-2 (nothing is written inside the repository)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from modeler.scores.earnings_a import manifest as ea_manifest
from modeler.scores.feature_a2 import spec

PACKAGE_DIR = Path(__file__).resolve().parent
DIRTY_PATHSPECS = ("src/modeler/scores/feature_a2", "tests/scores/feature_a2")


def _git(repo_dir: Path, *args: str) -> tuple[int, str]:
    p = subprocess.run(
        ["git", "-C", str(repo_dir), *args], capture_output=True, text=True, check=False
    )
    return p.returncode, p.stdout.strip()


def repo_root() -> Path:
    return ea_manifest.repo_root(PACKAGE_DIR)


def git_state() -> dict[str, Any]:
    """HEAD, branch, describe and whether the A-2 package or tests are dirty."""
    repo = repo_root()
    _, head = _git(repo, "rev-parse", "HEAD")
    _, branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    _, describe = _git(repo, "describe", "--tags", "--always")
    rc, status = _git(repo, "status", "--porcelain", "--", *DIRTY_PATHSPECS)
    return {"head": head, "branch": branch, "dirty": bool(rc != 0 or status), "describe": describe}


def refuse_dirty() -> dict[str, Any]:
    git = git_state()
    if git["dirty"]:
        raise SystemExit("refused: feature_a2 code or tests are dirty")
    return git


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def package_sha256() -> dict[str, str]:
    return ea_manifest.package_file_sha256(PACKAGE_DIR)


def spec_record() -> dict[str, Any]:
    """The constants a result depends on, copied into every manifest."""
    return {
        "interp_version": spec.INTERP_VERSION,
        "interp_code_rev": spec.INTERP_CODE_REV,
        "disclosure_snapshot": spec.DISCLOSURE_SNAPSHOT,
        "thresholds_pct": {
            "kospi_large_corp_yes": spec.THRESH_LARGE_CORP_YES,
            "kospi_large_corp_no": spec.THRESH_LARGE_CORP_NO,
            "kosdaq_form": spec.THRESH_KOSDAQ_FORM,
        },
        "contract_window_days": spec.CONTRACT_WINDOW_DAYS,
        "hgb_params": dict(spec.HGB_PARAMS),
        "hgb_seed": spec.HGB_SEED,
        "k_perm": spec.K_PERM,
        "perm_seed_base": spec.PERM_SEED_BASE,
        "perm_seeds": [spec.PERM_SEED_BASE + k for k in range(spec.K_PERM)],
        "bootstrap_seed": spec.BOOT_SEED,
        "bootstrap_draws": spec.BOOT_DRAWS,
        "decision_dates": [d.isoformat() for d in spec.ALL_DATES],
        "train_dates": [d.isoformat() for d in spec.TRAIN_DATES],
    }


def build_manifest(kind: str, *, code: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    m: dict[str, Any] = {
        "schema_version": 1,
        "kind": kind,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": {
            "repo": repo_root().name,
            **code,
            "package_file_sha256": package_sha256(),
        },
        "spec": spec_record(),
        "env": ea_manifest.env_versions(),
    }
    m.update(extra)
    return m


def py(o: Any) -> Any:
    """JSON-safe copy (dates, numpy scalars, NaN -> null)."""
    import math

    import numpy as np

    if isinstance(o, dict):
        return {str(k): py(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [py(v) for v in o]
    if isinstance(o, pd.Timestamp | datetime):
        return o.isoformat()
    if hasattr(o, "isoformat") and not isinstance(o, str):
        return o.isoformat()
    if isinstance(o, np.generic):
        return py(o.item())
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def write_json_once(path: Path, obj: Any) -> Path:
    with open(path, "x", encoding="utf-8") as f:
        json.dump(py(obj), f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write("\n")
    return path


def new_dir(out_root: Path, name: str, out: str | None) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    d = Path(out) if out else out_root / f"{name}_{stamp}"
    d.mkdir(parents=True, exist_ok=False)
    return d
