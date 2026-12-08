"""Command line: ``python -m modeler.scores.feature_a2.cli <cmd>``.

``inputs``      build the disclosure inputs for all 43 decision dates (label-free).
``pit-check``   preregistration section 4.4 tests 1-4 (label-free).
``freeze``      append the freeze record to the A-2 ledger (needs tag ``feature-a2-frozen``).
``predict``     train on 2016-03..2025-06 rows, save 2026-09-30 predictions (needs the tag).
``overlap``     section 6.3 basket overlap and Spearman from saved predictions (needs the tag).
``score``       score saved predictions against caller-supplied labels (needs the tag).

``STOCK_DATA_ROOT`` (default ``../stock_data``) locates the lake. stdout carries the output
directory and the manifest path only; errors go to stderr.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from modeler.scores.earnings_a import features as feat
from modeler.scores.earnings_a import paths as P
from modeler.scores.feature_a2 import ledger, pipeline, pitcheck, predict_run, runmeta, spec
from modeler.scores.feature_a2.paths import A2Paths


def run_pit_check_cmd(paths: A2Paths, out: str | None) -> tuple[Path, Path]:
    runmeta.refuse_dirty()
    pipeline.verify_v4p(paths)
    con = P.connect_inputs(paths.data)
    try:
        lf = pipeline.label_free_features(con, list(spec.ALL_DATES))
    finally:
        con.close()
    sales = feat._metric_sources(lf["rows"])["rev"]
    base = pipeline.base_rows(lf["raw"])
    out_dir = runmeta.new_dir(paths.out_root, "pit_check", out)
    pitcheck.run_pit_check(paths, base, sales, list(spec.ALL_DATES), out_dir)
    return out_dir, out_dir / "pit_check.json"


def run_freeze_cmd(paths: A2Paths, inputs_dir: str, allow_reopen: bool) -> Path:
    git = runmeta.refuse_dirty()
    idir = Path(inputs_dir)
    _, meta = pipeline.read_inputs(idir)
    ledger.open_phase(
        ledger.PHASE_FREEZE,
        repo_dir=runmeta.repo_root(),
        ledger_path=paths.ledger_path,
        allow_reopen=allow_reopen,
        extra={
            "code_head": git["head"],
            "inputs_manifest_sha256": P.sha256_file(idir / "manifest_inputs.json"),
            "inputs_parquet_sha256": meta["outputs"]["inputs.parquet"]["sha256"],
            "interp": meta["interp"],
        },
    )
    return paths.ledger_path


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING)
    ap = argparse.ArgumentParser(prog="modeler.scores.feature_a2.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inputs").add_argument("--out")
    sub.add_parser("pit-check").add_argument("--out")
    pf = sub.add_parser("freeze")
    pf.add_argument("--inputs-dir", required=True)
    pf.add_argument("--allow-reopen", action="store_true")
    pp = sub.add_parser("predict")
    pp.add_argument("--inputs-dir", required=True)
    pp.add_argument("--out")
    pp.add_argument("--allow-reopen", action="store_true")
    po = sub.add_parser("overlap")
    po.add_argument("--predict-dir", required=True)
    po.add_argument("--out")
    po.add_argument("--allow-reopen", action="store_true")
    ps = sub.add_parser("score")
    ps.add_argument("--predict-dir", required=True)
    ps.add_argument("--inputs-dir", required=True)
    ps.add_argument("--labels", required=True)
    ps.add_argument("--out")
    ps.add_argument("--allow-reopen", action="store_true")
    args = ap.parse_args(argv)
    paths = A2Paths.resolve()
    if args.cmd == "inputs":
        out_dir, mpath = pipeline.run_inputs(paths, args.out)
    elif args.cmd == "pit-check":
        out_dir, mpath = run_pit_check_cmd(paths, args.out)
    elif args.cmd == "freeze":
        sys.stdout.write(f"{run_freeze_cmd(paths, args.inputs_dir, args.allow_reopen)}\n")
        return 0
    elif args.cmd == "predict":
        out_dir, mpath = predict_run.run_predict(
            paths, Path(args.inputs_dir), args.out, allow_reopen=args.allow_reopen
        )
    elif args.cmd == "overlap":
        out_dir, mpath = predict_run.run_overlap(
            paths, Path(args.predict_dir), args.out, allow_reopen=args.allow_reopen
        )
    else:
        out_dir, mpath = predict_run.run_score(
            paths,
            Path(args.predict_dir),
            Path(args.inputs_dir),
            Path(args.labels),
            args.out,
            allow_reopen=args.allow_reopen,
        )
    sys.stdout.write(f"{out_dir}\n{mpath}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
