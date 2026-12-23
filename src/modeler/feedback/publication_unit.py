"""Explicit publication-unit file policy for the producer capture.

Without a policy the capture keeps its original contract (exactly five markdown files) and
writes byte-identical records.  ``markdown-macro-svg.v1`` additionally accepts what the daily
briefing publishes since r20261109: ``macro.md``, the three ranking charts and a varying number
of ``assets/macro-*.svg``.

The policy lives only in the capture settings.  The publisher neither knows nor declares it, so
the inventory is taken from the immutable git commit and stored in the capture record.  A policy
is never inferred from the files that happen to be present.
"""

from __future__ import annotations

import re

from .core import MAX_METADATA_BYTES, FeedbackError, require_hash, sha256_bytes

POLICY = "markdown-macro-svg.v1"
MARKDOWN_FILES = frozenset(
    {"README.md", "market-sector.md", "kr-stocks.md", "us-stocks.md", "data-status.md"}
)
MACRO_FILE = "macro.md"
CHART_FILES = frozenset(
    {"assets/kr-top20.svg", "assets/us-lightgbm-top20.svg", "assets/us-ridge-top20.svg"}
)
MACRO_CHART_RE = re.compile(r"assets/macro-[A-Za-z0-9._\-]+\.svg\Z")
MACRO_CHART_LIMIT = 64
SVG_MAX_BYTES = 200 * 1024
POLICY_FIELD = "publication_unit_policy"
INVENTORY_FIELD = "publication_unit_inventory"
PUBLICATION_KINDS = frozenset({"publication_intent", "publication_captured"})


def policy(value: dict) -> str | None:
    if POLICY_FIELD not in value:
        if INVENTORY_FIELD in value:
            raise FeedbackError("publication inventory requires an explicit policy")
        return None
    if value[POLICY_FIELD] != POLICY:
        raise FeedbackError("unsupported publication unit policy")
    return POLICY


def policy_fields(value: dict) -> dict:
    return {POLICY_FIELD: POLICY} if policy(value) else {}


def declaration(value: dict) -> dict:
    """The policy and inventory of a record, or nothing for a record without a policy."""
    return {**policy_fields(value), INVENTORY_FIELD: value[INVENTORY_FIELD]} if policy(value) else {}


def is_markdown(name: str) -> bool:
    return name in MARKDOWN_FILES or name == MACRO_FILE


def check_sizes(sizes: dict[str, int]) -> set[str]:
    """Check file names and sizes before any file content is read."""
    names = set(sizes)
    if not MARKDOWN_FILES <= names:
        raise FeedbackError("publication unit is missing a required markdown file")
    charts = {name for name in names if MACRO_CHART_RE.match(name)}
    if names - MARKDOWN_FILES - CHART_FILES - charts - {MACRO_FILE}:
        raise FeedbackError("publication unit contains an unknown file")
    if charts and MACRO_FILE not in names:
        raise FeedbackError("macro charts require the macro page")
    if len(charts) > MACRO_CHART_LIMIT:
        raise FeedbackError("publication unit has too many macro charts")
    for name, size in sizes.items():
        if type(size) is not int or not 0 < size <= MAX_METADATA_BYTES:
            raise FeedbackError("publication file size is invalid")
        if not is_markdown(name) and size > SVG_MAX_BYTES:
            raise FeedbackError("publication SVG exceeds 200 KiB")
    if sum(sizes.values()) > MAX_METADATA_BYTES:
        raise FeedbackError("publication unit exceeds the total size limit")
    return names


def names(record: dict) -> set[str]:
    """Validate the inventory stored in a record; opens no file."""
    if policy(record) is None:
        raise FeedbackError("explicit publication policy is required")
    inventory = record.get(INVENTORY_FIELD)
    if not isinstance(inventory, dict):
        raise FeedbackError("publication inventory is missing")
    for item in inventory.values():
        if not isinstance(item, dict) or set(item) != {"sha256", "bytes"}:
            raise FeedbackError("invalid publication inventory item")
        require_hash(item["sha256"])
    result = check_sizes({name: item["bytes"] for name, item in inventory.items()})
    if unit_hash({name: item["sha256"] for name, item in inventory.items()}) != require_hash(
        record.get("unit_sha256")
    ):
        raise FeedbackError("publication inventory does not match the unit hash")
    return result


def unit_hash(hashes: dict[str, str]) -> str:
    return sha256_bytes(b"".join(f"{name}\0{hashes[name]}\n".encode() for name in sorted(hashes)))


def inventory(files: dict[str, bytes]) -> dict:
    """Inventory of validated unit bytes, including the existing SVG content rules."""
    from modeler.reporting.markdown import svg_violations

    check_sizes({name: len(raw) for name, raw in files.items()})
    for name, raw in files.items():
        if not is_markdown(name) and svg_violations(name, raw):
            raise FeedbackError("publication SVG violates the report validator")
    return {
        name: {"sha256": sha256_bytes(raw), "bytes": len(raw)}
        for name, raw in sorted(files.items())
    }


def validate(files: dict[str, bytes], record: dict) -> None:
    """Archived bytes must reproduce the inventory of their record."""
    names(record)
    if inventory(files) != record[INVENTORY_FIELD]:
        raise FeedbackError("publication files do not match the recorded inventory")
