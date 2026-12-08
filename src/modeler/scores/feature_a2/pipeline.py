"""Label-free base rows and the ``inputs`` run (preregistration 4.2-4.4)."""

from __future__ import annotations

import json
import warnings
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from modeler.scores.earnings_a import features as feat
from modeler.scores.earnings_a import paths as P
from modeler.scores.earnings_a import seal, universe
from modeler.scores.feature_a2 import inputs as inp
from modeler.scores.feature_a2 import runmeta, sources, spec
from modeler.scores.feature_a2.paths import A2Paths

BASE_COLUMNS = ["decision_date", "ticker", "corp_code", "basis", "a_t", "rev_ttm"]


def verify_v4p(paths: A2Paths) -> str:
    """sha256 of the research A v4p mart; the label mart (r2) is not touched."""
    got = P.sha256_file(paths.data.v4p_parquet)
    if got != P.EXPECTED_SHA256["v4p"]:
        raise RuntimeError("input hash mismatch: v4p")
    return got


def label_free_features(con, dates: list[date]) -> dict[str, pd.DataFrame]:
    """Universe, v4p rows and the unclipped feature frame of research A for ``dates``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        uni = universe.build_universe(con, list(dates))
        rows = feat.load_input_rows(con)
        anchor = feat.build_anchor(rows, uni)
        raw = feat.build_features(rows, anchor).reset_index(drop=True)
    return {"uni": uni, "rows": rows, "raw": raw}


def base_rows(raw: pd.DataFrame) -> pd.DataFrame:
    """``in_universe`` and ``input_eligible`` rows with the columns the builder needs."""
    keep = raw["in_universe"].fillna(False).astype(bool) & raw["input_eligible"].fillna(
        False
    ).astype(bool)
    return raw.loc[keep.to_numpy(), BASE_COLUMNS].reset_index(drop=True)


def run_inputs(paths: A2Paths, out: str | None) -> tuple[Path, Path]:
    git = runmeta.refuse_dirty()
    v4p_sha = verify_v4p(paths)
    con = P.connect_inputs(paths.data)
    try:
        lf = label_free_features(con, list(spec.ALL_DATES))
    finally:
        con.close()
    sales = feat._metric_sources(lf["rows"])["rev"]
    src = sources.load_disclosure_sources(paths, sales)
    base = base_rows(lf["raw"])
    builder = inp.InputBuilder(src)
    frame, diags = inp.build_inputs(builder, base, list(spec.ALL_DATES))
    n_base = base.groupby("decision_date").size()
    if len(frame) != len(base):
        raise RuntimeError("input rows differ from base rows")

    out_dir = runmeta.new_dir(paths.out_root, "inputs", out)
    pq = out_dir / "inputs.parquet"
    frame.to_parquet(pq, index=False)
    digest_cols = [c for c in frame.columns if c not in ("doc_available_from", "doc_period_end")]
    digest = seal.sealed_digest(
        frame.assign(decision_date=frame["decision_date"].astype(str)), digest_cols
    )
    summary = pd.DataFrame(
        [
            {
                "decision_date": d["decision_date"],
                "n_rows": d["n_rows"],
                "n_any_value": d["n_any_value"],
                "ob_present": d["ob_status"].get("present", 0),
                "cust_present": d["cust_status"].get("present", 0),
                "ct_qualifying_firms": d["ct_firms_with_qualifying"],
                "ct_firms_with_filing_8q": d["ct_firms_with_filing_8q"],
            }
            for d in diags
        ]
    )
    tsv = out_dir / "coverage_by_date.tsv"
    summary.to_csv(tsv, sep="\t", index=False)
    meta = runmeta.build_manifest(
        "A2_INPUTS",
        code=git,
        extra={
            "v4p_sha256": v4p_sha,
            "interp": sources.verify_interp_manifest(paths),
            "source_file_sha256": src.file_sha256,
            "files_read": src.files_read,
            "deny_rule": {"name_fragments": list(sources.DENY_FRAGMENTS), "dir": sources.DENY_DIR},
            "base_rows_by_date": {
                pd.Timestamp(k).date().isoformat(): int(v) for k, v in n_base.items()
            },
            "n_rows": int(len(frame)),
            "diagnostics_by_date": diags,
            "outputs": {
                "inputs.parquet": {"sha256": P.sha256_file(pq), "rows": int(len(frame))},
                "coverage_by_date.tsv": {"sha256": P.sha256_file(tsv)},
                "canonical_digest_sha256": digest,
            },
            "no_labels_read": True,
        },
    )
    mpath = runmeta.write_json_once(out_dir / "manifest_inputs.json", meta)
    return out_dir, mpath


def read_inputs(inputs_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read ``inputs.parquet`` of a run after checking its sha256 against the manifest."""
    meta = json.loads((inputs_dir / "manifest_inputs.json").read_text(encoding="utf-8"))
    pq = inputs_dir / "inputs.parquet"
    if P.sha256_file(pq) != meta["outputs"]["inputs.parquet"]["sha256"]:
        raise RuntimeError("inputs.parquet sha256 differs from its manifest")
    df = pd.read_parquet(pq)
    df["decision_date"] = pd.to_datetime(df["decision_date"]).dt.date
    return df, meta
