"""Load the A-2 source tables from parquet (label-free, read-only).

Reads only: the interp ``disclosure_bizinterp_1.1.1`` folder (order backlog rows, customer rows,
interp doc table), the snapshot-level business report registry (``kr_bizrpt_section_index``, the
document list with ``available_from`` and ``report_nm``; it holds no interpretation) and
``kr_contract_event``. The 1.0.0 tables directly under the snapshot folder and the correction
tables of the later snapshot are never opened. Every path opened is recorded in ``files_read``
and checked against a deny list.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

from modeler.scores.earnings_a.paths import _quote, sha256_file
from modeler.scores.feature_a2 import spec
from modeler.scores.feature_a2.inputs import Sources
from modeler.scores.feature_a2.paths import A2Paths

DENY_FRAGMENTS = ("correction", "supersede", "cancel_v2")
DENY_DIR = f"snapshot_date={spec.CORRECTION_SNAPSHOT}"
INTERP_FILES = (
    "kr_bizrpt_orderbook_row.parquet",
    "kr_bizrpt_customer_row.parquet",
    "kr_bizrpt_interp_doc.parquet",
)


class SourceError(RuntimeError):
    pass


def is_denied(path: Path | str) -> bool:
    """True for a correction/supersede/cancel table or anything in the correction snapshot folder."""
    p = Path(path)
    return any(f in p.name for f in DENY_FRAGMENTS) or DENY_DIR in p.parts


def _check_allowed(path: Path) -> None:
    if is_denied(path):
        raise SourceError(f"refusing to read {path.name}: correction tables are not an input")


def verify_interp_manifest(paths: A2Paths) -> dict:
    """Check version, code rev and the sha256 of the three interp files against manifest_interp.json."""
    mpath = paths.interp_dir / "manifest_interp.json"
    if not mpath.is_file():
        raise SourceError(f"interp manifest missing: {mpath}")
    m = json.loads(mpath.read_text(encoding="utf-8"))
    build = m.get("build", {})
    if build.get("interp_version") != spec.INTERP_VERSION:
        raise SourceError(
            f"interp version is {build.get('interp_version')!r}, expected {spec.INTERP_VERSION}"
        )
    if build.get("code_rev") != spec.INTERP_CODE_REV:
        raise SourceError(
            f"interp code_rev is {build.get('code_rev')!r}, expected {spec.INTERP_CODE_REV}"
        )
    for name in INTERP_FILES:
        got = sha256_file(paths.interp_dir / name)
        exp = m["files"][name]["sha256"]
        if got != exp:
            raise SourceError(f"sha256 mismatch for {name}")
    return {
        "manifest_sha256": sha256_file(mpath),
        "interp_version": spec.INTERP_VERSION,
        "code_rev": build["code_rev"],
        "verdict_date": build.get("verdict_date"),
    }


def _read(
    con: duckdb.DuckDBPyConnection, path: Path, sql: str, files_read: list[str]
) -> pd.DataFrame:
    _check_allowed(path)
    files_read.append(str(path))
    return con.execute(sql.format(p=_quote(str(path)))).df()


def load_disclosure_sources(paths: A2Paths, sales: pd.DataFrame, *, verify: bool = True) -> Sources:
    """Read the tables above into a :class:`Sources` with file hashes."""
    meta = verify_interp_manifest(paths) if verify else {}
    con = duckdb.connect(":memory:")
    files: list[str] = []
    try:
        docs = _read(
            con,
            paths.section_index,
            "SELECT DISTINCT rcept_no, corp_code, CAST(available_from AS DATE) AS available_from, "
            "report_nm FROM read_parquet({p})",
            files,
        )
        interp = _read(
            con,
            paths.interp_dir / "kr_bizrpt_interp_doc.parquet",
            "SELECT rcept_no, target, status FROM read_parquet({p}) WHERE target IN ('orderbook','customer')",
            files,
        )
        ob = _read(
            con,
            paths.interp_dir / "kr_bizrpt_orderbook_row.parquet",
            "SELECT rcept_no, CAST(available_from AS DATE) AS available_from, table_idx, row_idx, "
            "row_kind, backlog_amt_krw FROM read_parquet({p})",
            files,
        )
        cust = _read(
            con,
            paths.interp_dir / "kr_bizrpt_customer_row.parquet",
            "SELECT rcept_no, CAST(available_from AS DATE) AS available_from, table_idx, row_idx, "
            "row_kind, scope, "
            "period_rel, name_raw, amount_krw, ratio_pct FROM read_parquet({p})",
            files,
        )
        ev = _read(
            con,
            paths.contract_event,
            "SELECT rcept_no, corp_code, CAST(available_from AS DATE) AS available_from, amount, "
            "ratio_pct, large_corp, subsidiary_notice FROM read_parquet({p})",
            files,
        )
    finally:
        con.close()
    for f in (docs, ob, cust, ev):
        f["available_from"] = pd.to_datetime(f["available_from"]).astype("datetime64[ns]")
    mm = docs["report_nm"].str.extract(r"\((\d{4})\.(\d{2})\)")
    docs["period_end"] = (
        pd.to_datetime(
            dict(year=mm[0].astype(float), month=mm[1].astype(float), day=1), errors="coerce"
        )
        + pd.offsets.MonthEnd(0)
    ).astype("datetime64[ns]")
    wide = interp.pivot(index="rcept_no", columns="target", values="status").reset_index()
    wide = wide.rename(columns={"orderbook": "ob_doc", "customer": "cust_doc"})
    docs = docs.merge(wide, on="rcept_no", how="left")
    shas = {Path(f).name: sha256_file(Path(f)) for f in files}
    shas["manifest_interp.json"] = meta.get("manifest_sha256", "")
    return Sources(
        docs=docs,
        ob_rows=ob,
        cust_rows=cust,
        events=ev,
        sales=sales,
        file_sha256=shas,
        files_read=files,
    )
