"""Input and output locations for A-2. Roots come from ``STOCK_DATA_ROOT`` (default ``../stock_data``)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from modeler.scores.earnings_a.paths import DEFAULT_STOCK_DATA_ROOT, DataPaths
from modeler.scores.feature_a2 import spec


@dataclass(frozen=True)
class A2Paths:
    stock_data_root: Path
    disclosure_root: Path  # .../kr/derived/disclosure_struct
    snapshot_dir: Path  # .../snapshot_date=2026-10-28
    interp_dir: Path  # .../interp=disclosure_bizinterp_1.1.1
    contract_event: Path
    section_index: Path
    out_root: Path
    data: DataPaths  # research A paths (raw lake, v4p mart, label mart)

    @classmethod
    def resolve(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        disclosure_root: Path | None = None,
        snapshot: str = spec.DISCLOSURE_SNAPSHOT,
    ) -> A2Paths:
        source = os.environ if env is None else env
        root = Path(source.get("STOCK_DATA_ROOT", DEFAULT_STOCK_DATA_ROOT)).resolve()
        droot = disclosure_root or root / "kr/derived/disclosure_struct"
        snap = droot / f"snapshot_date={snapshot}"
        return cls(
            stock_data_root=root,
            disclosure_root=droot,
            snapshot_dir=snap,
            interp_dir=snap / f"interp={spec.INTERP_VERSION}",
            contract_event=snap / "kr_contract_event.parquet",
            section_index=snap / "kr_bizrpt_section_index.parquet",
            out_root=root / "kr/output" / spec.OUTPUT_DIR_NAME,
            data=DataPaths.resolve(source),
        )

    @property
    def ledger_path(self) -> Path:
        return self.out_root / spec.LEDGER_NAME

    @property
    def correction_dir(self) -> Path:
        return self.disclosure_root / f"snapshot_date={spec.CORRECTION_SNAPSHOT}"
