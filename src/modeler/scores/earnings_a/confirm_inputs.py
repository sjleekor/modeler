"""Rebuild research A's two input marts (``v4p`` and ``r2``) from another raw snapshot.

The confirm run (preregistration 7.4 and 13.3) needs a newer raw snapshot than the frozen one,
rebuilt **with the same code**. This module holds no rule of its own; it runs the chain that
made the 2026-10-23 marts:

raw tables -> the v3 delisted-keeping vintage fact (staged plan) -> the label mart (r2) and the
feature mart (v4p),
with the session calendar rule of the P6' inputs (first ``daily_ohlcv`` date .. 10 sessions
after the last one).

Marts are written by a parallel ``COPY``, so file bytes differ between runs of the same rows.
Rows are compared by ``content_digest`` (order independent); a rebuild of the frozen snapshot
2026-10-23 must give :data:`FROZEN_CONTENT` (it did on 2026-12-24). The label mart is written and hashed here, never
shown: stdout carries paths only and the manifest holds hashes and row counts.

``python -m modeler.scores.earnings_a.confirm_inputs --snapshot 2026-12-16 --out DIR``
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from modeler.etl.config import DataRoot, EngineOptions, LakeConfig
from modeler.etl.lake import connect
from modeler.etl.mart import mart_table_dir
from modeler.etl.marts import financial_quarters_v4 as fq4
from modeler.etl.marts import financial_quarters_v4p as fq4p
from modeler.etl.marts import metric_vintages_delisted as dl
from modeler.models._03_kr_next import views as p6_views
from modeler.models._04_kr_next_p6prime import inputs as p6p
from modeler.scores.earnings_a import manifest
from modeler.scores.earnings_a.paths import DataPaths, sha256_file
from modeler.scores.earnings_a.spec import SNAPSHOT

log = logging.getLogger(__name__)
SOURCE = "sj2_remote"
MANIFEST_NAME = "manifest_inputs.json"
FROZEN_CONTENT = {
    "fact": p6p.PINS["fact_content_digest"],
    "r2": "7e802104f8b2d2be7f1d63e2d49abeff7e9aaf1aad9edae0067d46ce6de8b4da",
    "v4p": p6p.PINS["fin_content_digest"],
}
FACT = p6p.FACT_TABLE
R2 = fq4.FQMV_DL_V4_TABLE
V4P = fq4p.FQMV_DLR_V4P_TABLE
TABLES = {"fact": FACT, "r2": R2, "v4p": V4P}
MART_CODE = (
    "financial_quarters.py",
    "financial_quarters_v4.py",
    "financial_quarters_v4p.py",
    "metric_vintages.py",
    "metric_vintages_delisted.py",
)


def mart_dir(root: Path, snapshot: str, table: str) -> Path:
    return Path(root) / "derived/feature" / f"snapshot_date={snapshot}" / f"source={SOURCE}" / table


def paths_for(base: DataPaths, snapshot: str, inputs_dir: str | Path) -> DataPaths:
    """``DataPaths`` reading the raw lake of ``snapshot`` and the marts under ``inputs_dir``."""
    part = "part-000000.parquet"
    return DataPaths(
        stock_data_root=base.stock_data_root,
        raw_root=base.stock_data_root
        / "kr/raw/raw_postgres"
        / f"snapshot_date={snapshot}"
        / f"source={SOURCE}",
        v4p_parquet=mart_dir(Path(inputs_dir), snapshot, V4P) / part,
        r2_parquet=mart_dir(Path(inputs_dir), snapshot, R2) / part,
        out_root=base.out_root,
    )


def build(
    base: DataPaths,
    snapshot: str,
    out_dir: str | Path,
    *,
    memory_limit: str = "5GB",
    threads: int = 6,
) -> Path:
    """Build the three marts under ``out_dir`` (must not exist) and return the manifest path."""
    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(str(out))
    raw = paths_for(base, snapshot, out).raw_root
    if not raw.is_dir():
        raise FileNotFoundError(str(raw))
    holidays, holiday_info = p6_views.load_holidays(None)
    work = out.with_name(f".{out.name}.work")
    work.mkdir(parents=True, exist_ok=False)
    tmp = work / "_tmp"
    cfg = LakeConfig(
        root=DataRoot(base=work),
        snapshot_date=snapshot,
        source=SOURCE,
        engine=EngineOptions(
            threads=threads, memory_limit=memory_limit, temp_directory=str(tmp / "duckdb")
        ),
    )
    started = datetime.now(UTC)
    try:
        con = connect(cfg)
        try:
            # row order is not part of the marts' contract (compared by content_digest); keeping
            # it costs more memory than a 10 GB container has
            con.execute("SET preserve_insertion_order=false")
            p6_views.register_raw(con, raw, p6p.RAW_TABLES)
            first, anchor = con.execute(
                "SELECT min(trade_date), max(trade_date) FROM daily_ohlcv"
            ).fetchone()
            days = p6p.session_calendar(first, anchor, holidays)
            dl.materialize_stock_metric_vintage_fact_dl(
                con,
                cfg,
                trading_days=days,
                semantics=p6p.FACT_SEMANTICS,
                plan=p6p.FACT_PLAN,
                stage_dir=tmp / "stages",
            )
            log.info("fact built")
            fq4.materialize_fin_quarterly_metric_vintage_dl_v4(con, cfg, vintage_view=FACT)
            fq4p.materialize_fin_quarterly_metric_vintage_dlr_v4p(con, cfg, vintage_view=FACT)
            log.info("r2 and v4p built")
            marts: dict[str, Any] = {}
            for key, table in TABLES.items():
                d = mart_table_dir(cfg, table)
                if d != mart_dir(work, snapshot, table):
                    raise RuntimeError(f"unexpected mart directory: {d}")
                f = d / "part-000000.parquet"
                marts[key] = {
                    "table": table,
                    "file": str(f.relative_to(work)),
                    "sha256": sha256_file(f),
                    "content_digest": p6p.content_digest(con, f),
                    "rows": int(
                        con.execute(f"SELECT count(*) FROM read_parquet('{f}')").fetchone()[0]
                    ),
                }
        finally:
            con.close()
        shutil.rmtree(tmp, ignore_errors=True)
        root = manifest.repo_root()
        m = {
            "schema_version": 1,
            "kind": "CONFIRM_INPUTS",
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "raw_snapshot": snapshot,
            "raw_source": SOURCE,
            "raw_max_trade_date": anchor.isoformat(),
            "raw_tables": p6_views.raw_inventory(raw, p6p.RAW_TABLES),
            "marts": marts,
            "calendar": {
                "first": days[0].isoformat(),
                "last": days[-1].isoformat(),
                "sessions": len(days),
                "sessions_sha256": p6p.calendar_sha256(days),
                "holiday_csv": holiday_info,
            },
            "code": {
                **manifest.git_state(root),
                "mart_code_sha256": {
                    n: sha256_file(root / "src/modeler/etl/marts" / n) for n in MART_CODE
                },
            },
            "env": manifest.env_versions(),
            "seconds": round((datetime.now(UTC) - started).total_seconds(), 1),
        }
        if snapshot == SNAPSHOT:
            m["matches_frozen_content"] = {
                k: marts[k]["content_digest"] == v for k, v in FROZEN_CONTENT.items()
            }
        manifest.write_once(work / MANIFEST_NAME, m)
        work.rename(out)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return out / MANIFEST_NAME


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(prog="modeler.scores.earnings_a.confirm_inputs")
    ap.add_argument("--snapshot", required=True, type=lambda s: date.fromisoformat(s).isoformat())
    ap.add_argument("--out", help=f"default: <out_root>/confirm_inputs_<snapshot> (not {SNAPSHOT})")
    ap.add_argument("--memory-limit", default="5GB")
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args(argv)
    base = DataPaths.resolve()
    if a.out is None and a.snapshot == SNAPSHOT:
        ap.error("a rebuild of the frozen snapshot is a check: give --out")
    out = Path(a.out) if a.out else base.out_root / f"confirm_inputs_{a.snapshot}"
    sys.stdout.write(
        f"{build(base, a.snapshot, out, memory_limit=a.memory_limit, threads=a.threads)}\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
