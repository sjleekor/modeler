"""Manifest of one calculation: input hashes, code hash, R / D dates, per-point judgement counts."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

SCHEMA = "kr-next-p6prime-corr-block1-manifest.v1"
RULE = "p6prime-correction-block-1"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_inputs(paths: Mapping[str, str | Path]) -> dict[str, Any]:
    """``name -> sha256`` of a file, or of a folder / glob result (sorted relative name + file sha)."""
    out: dict[str, Any] = {}
    for name, raw in paths.items():
        p = Path(raw)
        if p.is_file():
            out[name] = {"path": str(p), "sha256": sha256_file(p)}
            continue
        files = sorted(p.rglob("*")) if p.is_dir() else sorted(p.parent.glob(p.name))
        files = [f for f in files if f.is_file()]
        digest = hashlib.sha256()
        for f in files:
            digest.update(f"{f.relative_to(p.parent if not p.is_dir() else p)}:{sha256_file(f)}\n".encode())
        out[name] = {"path": str(p), "n_files": len(files),
                     "sha256": digest.hexdigest() if files else None}
    return out


def code_inventory(package_dir: str | Path | None = None) -> dict[str, Any]:
    pkg = Path(package_dir) if package_dir else Path(__file__).parent
    files = {f.name: sha256_file(f) for f in sorted(pkg.glob("*.py"))}
    inv = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    head = None
    try:
        head = subprocess.run(["git", "-C", str(pkg), "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return {"files": files, "inventory_sha256": inv, "git_head": head}


def build_manifest(
    *, inputs: Mapping[str, str | Path], points: Sequence[Mapping[str, Any]],
    created_at: datetime | None = None,
) -> dict[str, Any]:
    """``points``: one dict per grid date with ``D``, ``R`` and the judgement counts."""
    return {
        "schema": SCHEMA, "rule": RULE,
        "created_at": (created_at or datetime.now()).isoformat(timespec="seconds"),
        "inputs": sha256_inputs(inputs),
        "code": code_inventory(),
        "points": [{k: (v.isoformat() if isinstance(v, date) else v) for k, v in p.items()}
                   for p in points],
    }
