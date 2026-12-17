"""Record-only run: five raw-disclosure features vs. forward returns (KR).

Frozen definition: ``my/milestones/common/20261117_feature_discovery/06_feature_freeze.md``
(``my`` commit ``d23992f``). This is a *record*, not a verdict: all 31 decision dates are
already-seen windows. Nothing here may be tuned after the real labels are read.

Pipeline (06 §2-§6):

1. Check every frozen input's sha256; refuse on any mismatch.
2. Features: business-report values (``values_final.tsv``) joined to filing dates
   (``targets.tsv``), financial/SPAC filings dropped (12-16 ``dart_corp_master``), latest report
   per (decision date, company) with filing date < t and >= t - 18 months, no fallback to an
   older report when the latest is missing. Formulas = ``corr.py`` ``DEF`` + read-error filters.
3. Universe: the kr_next 2026-10-23 panel row at s_t (last trading day <= t) with
   ``in_universe_v2`` and ``keep_one_per_company``. Label columns of the panel are never read.
4. Labels: ``build_entry_label_sql`` (c1, h 63 / 250, P6 settings) on the 10-23 snapshot.
   Usable kinds = ``label_gate.DEFAULT_ALLOWED_KINDS``.
5. Metrics on firms with both a feature value and a usable label (06 §5).

``--shuffle SEED`` permutes the label inside each (decision date, horizon) before any metric,
for the dry run (06 §6.1). The real run needs ``--real`` and refuses if a real run is already
recorded under the output root unless ``--rerun-reason`` is given.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

from modeler.etl.label_gate import DEFAULT_ALLOWED_KINDS
from modeler.etl.labels import LabelSpec
from modeler.etl.labels_entry import build_entry_label_sql

# --------------------------------------------------------------------------------------------
# Frozen constants (06)
# --------------------------------------------------------------------------------------------

FREEZE_DOC = "my/milestones/common/20261117_feature_discovery/06_feature_freeze.md"
FREEZE_COMMIT = "d23992f"

STOCK_DATA = Path(os.environ.get("STOCK_DATA_ROOT", "/Users/whi/wss_p/stock_data"))
KR = STOCK_DATA / "kr"
REVIEW = KR / "output" / "disclosure_raw_review_20261216"
RAW_1023 = KR / "raw" / "raw_postgres" / "snapshot_date=2026-10-23" / "source=sj2_remote"
RAW_1216 = KR / "raw" / "raw_postgres" / "snapshot_date=2026-12-16" / "source=sj2_remote"
PANEL = KR / "datasets" / "kr_next" / "2026-10-23" / "panel_labeled.parquet"
QUALITY = (
    KR
    / "derived"
    / "kr_next_views"
    / "snapshot_date=2026-10-23"
    / "dim_price_quality_daily.parquet"
)
OUT_ROOT = KR / "output"

#: path -> sha256 (06 §2). ``dim_price_quality_daily`` is the label code's quality view built
#: from the same 10-23 snapshot; it is pinned here too.
FROZEN_INPUTS: dict[Path, str] = {
    REVIEW
    / "full"
    / "values_final.tsv": "0f849b7e03d3c34924be54034bea77820f420bbb12c1ffda836cac37de817f7e",
    KR
    / "raw"
    / "dart_doc_original"
    / "b"
    / "targets.tsv": "43f55efd62f2834a4b378279393d7bfdd14a1d154472eb7790ec9b49743c782d",
    REVIEW
    / "scripts"
    / "cand_extract.py": "4c54717ff129e647db0cbaa604245623dbfce473d03180f2fec89c1dd80fa6d0",
    REVIEW
    / "scripts"
    / "cand_v2.py": "5fc4b7308d97d8d1e3f9cb4aae1c2b5fca5e365d152addd92c90d12b2dbd95cb",
    REVIEW
    / "scripts"
    / "extract.py": "a4c1b84769a737ef238197440af65046c172d3a8f6db569cc2fa5150a1835106",
    REVIEW
    / "scripts"
    / "eval2_f.py": "b43a52609a5e7442354309bb1ccec4f835f2fc1e88c3014ec58bde7fe41e5764",
    REVIEW
    / "scripts"
    / "evaluate_f.py": "05a93345f5d00183a07067cc4cb7c16406d01a4392839bb1033299ff142877c9",
    REVIEW
    / "scripts"
    / "corr.py": "c516824ab08fc30d5651fcbcc57feb194954de00bced99a83304a12551f69e7c",
    PANEL: "bb4489bb21825bce584b278dc0b0d2e0cc3d1ab5cc2541907e7eaeb52d1f1f47",
    RAW_1023
    / "_manifests"
    / "table_manifests"
    / "daily_ohlcv.json": "8ee3c50a0f8c462e6568b09476f9f47975bdbf5bdfef455e6b75fac507ca4213",
    RAW_1023
    / "_manifests"
    / "table_manifests"
    / "stock_master.json": "5be35d51d9132313123671f47a06261df44f5d92d1075530f5907ee7f602a773",
    RAW_1216
    / "_manifests"
    / "table_manifests"
    / "dart_corp_master.json": "36d2fb60725295e847d55fe858c0da890826f1bc69f89da1abc24a917467956c",
    QUALITY: "90a085cc747b50eb8d8b185f2bee922179c2e6ebbdd5b830daad0d6449c7550f",
}
LABEL_CODE_SHA = "134f3671f758b40be7fd0f5abc378ebd6bb500d8f09f21c5a6125fff7df366ba"

EARLY = [d for d in pd.date_range("2017-03-31", "2022-06-30", freq="QE").date]
LATE = [d for d in pd.date_range("2023-06-30", "2025-06-30", freq="QE").date]
DECISION_DATES: list[date] = EARLY + LATE
assert len(EARLY) == 22 and len(LATE) == 9

HORIZONS = (63, 250)
PRIMARY_H = 63
NW_LAG = {63: 1, 250: 5}
FLOOR = 100
T_BAR = 2.5
LABEL_KW = dict(min_end_gap_sessions=1, end_halt_sessions=20, terminal_tail_max=10)
HAIRCUT_MAIN = 0.0
HAIRCUT_SENS = 0.962


@dataclass(frozen=True)
class Feature:
    name: str
    item: str
    expr: str  # SQL over cur/prev (from corr.py DEF)
    sign: int  # +1 higher is better, -1 higher is worse
    target: str  # residual-IC control column (besides mcap)


FEATURES: tuple[Feature, ...] = (
    Feature("aging_1y", "aging", "cur::double", -1, "fin_roa_v2"),
    Feature("allow_chg", "allow", "cur::double-prev::double", -1, "fin_operating_margin_v2"),
    Feature(
        "audit_chg",
        "audit",
        "case when cur::double>0 and prev::double>0 then ln(cur::double/prev::double) end",
        -1,
        "mcap_krx_log",
    ),
    Feature("rnd_lvl", "rnd", "cur::double", +1, "fin_asset_turnover_v2"),
    Feature(
        "fund_unused", "fund", "greatest(0,1-prev::double/cur::double)", -1, "fin_debt_to_equity_v2"
    ),
)

#: read-error filters (06 §3): value -> missing when the predicate on ``v0`` is TRUE
READ_ERROR = {
    "audit_chg": "abs(v0) > ln(10)",
    "rnd_lvl": "v0 > 1000",
    "allow_chg": "(try_cast(cur as double) > 1 or try_cast(prev as double) > 1)",
}

PANEL_COLS = (
    "trade_date",
    "ticker",
    "corp_code",
    "in_universe_v2",
    "keep_one_per_company",
    "mcap_krx_log",
    "fin_roa_v2",
    "fin_operating_margin_v2",
    "fin_asset_turnover_v2",
    "fin_debt_to_equity_v2",
)
FORBIDDEN_PANEL_PREFIX = ("y", "trainable", "label_")


class RefuseRun(RuntimeError):
    pass


# --------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_inputs() -> dict[str, str]:
    got: dict[str, str] = {}
    for path, want in FROZEN_INPUTS.items():
        if not path.is_file():
            raise RefuseRun(f"frozen input missing: {path}")
        h = sha256_file(path)
        if h != want:
            raise RefuseRun(f"sha256 mismatch: {path} ({h[:12]} != {want[:12]})")
        got[str(path)] = h
    label_code = Path(__file__).resolve().parents[1] / "etl" / "labels_entry.py"
    h = sha256_file(label_code)
    if h != LABEL_CODE_SHA:
        raise RefuseRun(f"labels_entry.py sha256 {h[:12]} != {LABEL_CODE_SHA[:12]}")
    got[str(label_code)] = h
    return got


def _lit(p: Path | str) -> str:
    return "'" + str(p).replace("'", "''") + "'"


def _dates(df: pd.DataFrame, *cols: str) -> pd.DataFrame:
    """DuckDB DATE -> python ``date`` so ``isin(EARLY)`` and merges compare like with like."""
    for c in cols:
        df[c] = pd.to_datetime(df[c]).dt.date
    return df


def check_panel_select(cols: tuple[str, ...]) -> None:
    for c in cols:
        if c == "y" or c == "trainable" or c.startswith("label_"):
            raise RefuseRun(f"panel label column must not be read: {c}")


def build_feature_frame(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """One row per (q, corp_code, feature) with the value (NaN = missing) and status info."""
    v = REVIEW / "full" / "values_final.tsv"
    t = KR / "raw" / "dart_doc_original" / "b" / "targets.tsv"
    con.execute(
        f"create or replace table v as select * from read_csv({_lit(v)},delim='\t',quote='',"
        "header=true,all_varchar=true,strict_mode=false)"
    )
    con.execute(
        f"create or replace table t as select *,strptime(rcept_dt,'%Y%m%d')::date d from "
        f"read_csv({_lit(t)},delim='\t',quote='',header=true,all_varchar=true)"
    )
    con.execute(
        f"create or replace table corp as select corp_code,any_value(induty_code) ind,"
        f"any_value(corp_name) nm from read_parquet({_lit(RAW_1216 / 'dart_corp_master' / '**' / '*.parquet')}) "
        "group by 1"
    )
    con.execute(
        "create or replace table m as select v.*,t.corp_code,t.corp_cls,t.d from v join t using(rcept_no) "
        "where item<>'ERR' and t.corp_cls in('Y','K','E')"
    )
    con.execute(
        "create or replace table m as select m.* from m left join corp using(corp_code) where not("
        "coalesce(ind,'') similar to '(64|65|66).*' or coalesce(nm,'') like '%스팩%' "
        "or coalesce(nm,'') like '%기업인수목적%')"
    )
    qs = ",".join(f"date '{d}'" for d in DECISION_DATES)
    con.execute(f"create or replace table q as select unnest([{qs}]) q")
    con.execute(
        "create or replace table a as select * from (select q.q,m.*,row_number() over("
        "partition by q.q,m.item,m.corp_code order by m.d desc,m.rcept_no desc) rn "
        "from q join m on m.d<q.q and m.d>=q.q-interval 18 month) where rn=1"
    )
    parts = []
    for f in FEATURES:
        parts.append(
            f"select q,corp_code,'{f.name}' feature,rcept_no,status, "
            f"case when status='VALUE' and cur<>'' then try({f.expr}) end v0, cur, prev from a where item='{f.item}'"
        )
    con.execute("create or replace table fv0 as " + " union all ".join(parts))
    cases = " ".join(
        f"when feature='{n}' and v0 is not null and {e} then true" for n, e in READ_ERROR.items()
    )
    con.execute(
        "create or replace table fv as select *, "
        f"(case {cases} else false end) read_error, "
        "case when v0 is null or isnan(v0) or isinf(v0) then null "
        f"when (case {cases} else false end) then null else v0 end v from fv0"
    )
    return _dates(
        con.execute("select q,corp_code,feature,rcept_no,status,read_error,v from fv").df(), "q"
    )


def build_universe_frame(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    check_panel_select(PANEL_COLS)
    cols = ",".join(PANEL_COLS)
    con.execute(f"create or replace view pnl as select {cols} from read_parquet({_lit(PANEL)})")
    con.execute(
        "create or replace table sig as select q.q, (select max(trade_date) from "
        "(select distinct trade_date from pnl) d where d.trade_date<=q.q) s from q"
    )
    con.execute(
        "create or replace table uni as select sig.q, sig.s, p.ticker, p.corp_code, p.mcap_krx_log, "
        "p.fin_roa_v2, p.fin_operating_margin_v2, p.fin_asset_turnover_v2, p.fin_debt_to_equity_v2, "
        "substr(coalesce(corp.ind,''),1,2) ksic2 from sig join pnl p on p.trade_date=sig.s "
        "left join corp using(corp_code) where p.in_universe_v2 and p.keep_one_per_company"
    )
    return _dates(con.execute("select * from uni").df(), "q", "s")


def build_label_frame(con: duckdb.DuckDBPyConnection, haircut: float) -> pd.DataFrame:
    for table in ("daily_ohlcv", "stock_master"):
        glob = RAW_1023 / table / "**" / "*.parquet"
        con.execute(
            f"create or replace view {table} as select * from read_parquet({_lit(glob)}, hive_partitioning=false)"
        )
    con.execute(
        f"create or replace view dim_price_quality_daily as select * from read_parquet({_lit(QUALITY)})"
    )
    spec = LabelSpec(horizons=HORIZONS, kind="abs", outputs=("reg",))
    sql = build_entry_label_sql(
        spec,
        "c1",
        "daily_ohlcv",
        "dim_price_quality_daily",
        master_view="stock_master",
        end_halt_haircut=haircut,
        **LABEL_KW,
    )
    keep = ", ".join(f"fwd_ret_c1_{h}d, label_exit_kind_c1_{h}d" for h in HORIZONS)
    return (
        con.execute(
            f"with lab as ({sql}) select trade_date s, ticker, {keep} from lab "
            "where trade_date in (select s from sig)"
        )
        .df()
        .pipe(_dates, "s")
    )


# --------------------------------------------------------------------------------------------
# Metrics (pure; unit-tested)
# --------------------------------------------------------------------------------------------


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    return float(stats.spearmanr(x, y).statistic)


def pct_rank(x: pd.Series) -> pd.Series:
    """Percentile (r - 0.5) / n with average ranks."""
    return (x.rank(method="average") - 0.5) / len(x)


def industry_pct(x: pd.Series, ind: pd.Series, min_n: int = 5) -> pd.Series:
    out = pct_rank(x)
    for _, idx in x.groupby(ind).groups.items():
        if len(idx) >= min_n:
            out.loc[idx] = pct_rank(x.loc[idx])
    return out


def residual_ic(f: pd.Series, controls: list[pd.Series], y: pd.Series) -> float:
    df = pd.concat([f, *controls, y], axis=1).dropna()
    if len(df) < 10:
        return float("nan")
    r = df.rank(method="average")
    X = np.column_stack([np.ones(len(r)), r.iloc[:, 1:-1].to_numpy()])
    beta, *_ = np.linalg.lstsq(X, r.iloc[:, 0].to_numpy(), rcond=None)
    resid = r.iloc[:, 0].to_numpy() - X @ beta
    return spearman(resid, df.iloc[:, -1].to_numpy())


def quintile(x: pd.Series) -> pd.Series:
    pct = x.rank(method="average") / len(x)
    return np.ceil(5 * pct).clip(1, 5).astype(int)


def spread(aligned: pd.Series, y: pd.Series, zero_vs_top: bool) -> tuple[float, float]:
    """(good - bad, good - mean). ``aligned`` = sign * value, higher = better."""
    mean = float(y.mean())
    if zero_vs_top:
        # fund_unused: aligned = -v, so good = v == 0, bad = top half of v > 0
        good = aligned == 0
        pos = aligned[aligned < 0]
        if pos.empty or not good.any():
            return float("nan"), float("nan")
        bad = aligned.index.isin(pos[pos <= pos.median()].index)
        g, b = float(y[good].mean()), float(y[bad].mean())
        return g - b, g - mean
    qn = quintile(aligned)
    g, b = float(y[qn == 5].mean()), float(y[qn == 1].mean())
    return g - b, g - mean


def nw_t(x: np.ndarray, lag: int) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 3:
        return float("nan")
    e = x - x.mean()
    s = (e @ e) / n
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        s += 2 * w * (e[k:] @ e[:-k]) / n
    if s <= 0:
        return float("nan")
    return float(x.mean() / math.sqrt(s / n))


def simple_t(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 3 or x.std(ddof=1) == 0:
        return float("nan")
    return float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x))))


def summarize(ics: pd.Series, h: int) -> dict[str, Any]:
    x = ics.dropna().to_numpy()
    return {
        "n_dates": int(len(x)),
        "mean": float(np.mean(x)) if len(x) else float("nan"),
        "median": float(np.median(x)) if len(x) else float("nan"),
        "pos_share": float(np.mean(x > 0)) if len(x) else float("nan"),
        "t": simple_t(x),
        "t_nw": nw_t(x, NW_LAG[h]),
    }


def per_date(
    df: pd.DataFrame, feat: Feature, h: int, shuffle_seed: int | None
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """``df``: universe x feature x label for one feature, all dates. Returns per-date stats and
    per-date count rows."""
    rows, counts = [], []
    yk, kk = f"fwd_ret_c1_{h}d", f"label_exit_kind_c1_{h}d"
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    for q, g in df.groupby("q", sort=True):
        has_v = g["v"].notna()
        usable = g[kk].isin(DEFAULT_ALLOWED_KINDS) & g[yk].notna()
        kinds = g.loc[has_v & ~usable, kk].fillna("no_label").value_counts().to_dict()
        e = g[has_v & usable].copy()
        n = len(e)
        counts.append(
            {
                "q": q,
                "feature": feat.name,
                "h": h,
                "n_panel_universe": len(g),
                "n_value": int(has_v.sum()),
                "n_eligible": n,
                "n_read_error": int(g["read_error"].fillna(False).sum()),
                **{f"drop_{k}": int(c) for k, c in kinds.items()},
            }
        )
        if n < FLOOR:
            rows.append({"q": q, "n": n, "floor_drop": True})
            continue
        y = e[yk].astype(float)
        if rng is not None:
            y = pd.Series(rng.permutation(y.to_numpy()), index=y.index)
        aligned = feat.sign * e["v"].astype(float)
        ic = spearman(aligned.to_numpy(), y.to_numpy())
        ind_ic = spearman(industry_pct(aligned, e["ksic2"]).to_numpy(), y.to_numpy())
        ctrls = [e[feat.target].astype(float)]
        if feat.target != "mcap_krx_log":
            ctrls.append(e["mcap_krx_log"].astype(float))
        r_ic = residual_ic(aligned, ctrls, y)
        sp, gm = spread(aligned, y, zero_vs_top=(feat.name == "fund_unused"))
        mc = e["mcap_krx_log"].astype(float)
        big = mc >= mc.median()
        ic_big = spearman(aligned[big].to_numpy(), y[big].to_numpy())
        ic_small = spearman(aligned[~big].to_numpy(), y[~big].to_numpy())
        rows.append(
            {
                "q": q,
                "n": n,
                "floor_drop": False,
                "ic": ic,
                "ic_ind": ind_ic,
                "ic_resid": r_ic,
                "spread": sp,
                "good_minus_mean": gm,
                "ic_big": ic_big,
                "ic_small": ic_small,
            }
        )
    return pd.DataFrame(rows), counts


def judge(pd_df: pd.DataFrame) -> dict[str, Any]:
    """06 §5 nomination bar on the primary horizon (record; the user decides)."""
    ok = pd_df[~pd_df["floor_drop"]]
    ic = ok["ic"]
    early = ok[ok["q"].isin(EARLY)]["ic"].mean()
    late = ok[ok["q"].isin(LATE)]["ic"].mean()
    t = simple_t(ic.to_numpy())
    res = ok["ic_resid"].mean()
    c = {
        "c1_mean_pos_t_ge_2_5": bool(ic.mean() > 0 and t >= T_BAR),
        "c2_early_late_pos": bool(early > 0 and late > 0),
        "c3_resid_half": bool(ic.mean() > 0 and res >= 0.5 * ic.mean()),
        "c4_industry_pos": bool(ok["ic_ind"].mean() > 0),
    }
    c["nominate"] = all(c.values())
    c.update(
        {
            "ic_mean": float(ic.mean()),
            "t": t,
            "early_mean": float(early),
            "late_mean": float(late),
            "resid_mean": float(res),
            "ind_mean": float(ok["ic_ind"].mean()),
        }
    )
    return c


# --------------------------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------------------------


def git_commit() -> tuple[str, bool]:
    here = Path(__file__).resolve().parent
    c = subprocess.run(
        ["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "-C", str(here), "status", "--porcelain"], capture_output=True, text=True
        ).stdout.strip()
    )
    return c, dirty


def run(out_dir: Path, shuffle_seed: int | None) -> dict[str, Any]:
    hashes = check_inputs()
    con = duckdb.connect()
    feats = build_feature_frame(con)
    uni = build_universe_frame(con)
    labels = {hc: build_label_frame(con, hc) for hc in (HAIRCUT_MAIN, HAIRCUT_SENS)}
    out_dir.mkdir(parents=True, exist_ok=False)
    results: dict[str, Any] = {"features": {}}
    all_counts: list[dict[str, Any]] = []
    per_rows = []
    for hc, lab in labels.items():
        base = uni.merge(lab, on=["s", "ticker"], how="left")
        for f in FEATURES:
            fx = feats[feats["feature"] == f.name][["q", "corp_code", "v", "read_error", "status"]]
            df = base.merge(fx, on=["q", "corp_code"], how="left")
            for h in HORIZONS:
                pdd, counts = per_date(df, f, h, shuffle_seed)
                pdd["feature"], pdd["h"], pdd["haircut"] = f.name, h, hc
                per_rows.append(pdd)
                if hc == HAIRCUT_MAIN:
                    all_counts += counts
                key = f"{f.name}|h{h}|haircut{hc}"
                ok = pdd[~pdd["floor_drop"]]
                results["features"][key] = {
                    "ic": summarize(ok["ic"], h),
                    "ic_industry": summarize(ok["ic_ind"], h),
                    "ic_resid": summarize(ok["ic_resid"], h),
                    "spread": summarize(ok["spread"], h),
                    "good_minus_mean": summarize(ok["good_minus_mean"], h),
                    "ic_early": summarize(ok[ok["q"].isin(EARLY)]["ic"], h),
                    "ic_late": summarize(ok[ok["q"].isin(LATE)]["ic"], h),
                    "ic_big": summarize(ok["ic_big"], h),
                    "ic_small": summarize(ok["ic_small"], h),
                    "floor_dropped_dates": [str(x) for x in pdd.loc[pdd["floor_drop"], "q"]],
                }
                if h == PRIMARY_H and hc == HAIRCUT_MAIN:
                    results["features"][key]["nomination"] = judge(pdd)
    pd.concat(per_rows).to_csv(out_dir / "per_date.tsv", sep="\t", index=False)
    pd.DataFrame(all_counts).to_csv(out_dir / "counts.tsv", sep="\t", index=False)
    commit, dirty = git_commit()
    manifest = {
        "freeze_doc": FREEZE_DOC,
        "freeze_commit": FREEZE_COMMIT,
        "modeler_commit": commit,
        "modeler_dirty": dirty,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "shuffle" if shuffle_seed is not None else "real",
        "shuffle_seed": shuffle_seed,
        "inputs_sha256": hashes,
        "decision_dates": [str(d) for d in DECISION_DATES],
        "label": {
            "tag": "c1",
            "horizons": list(HORIZONS),
            **LABEL_KW,
            "haircut_main": HAIRCUT_MAIN,
            "haircut_sens": HAIRCUT_SENS,
            "allowed_kinds": list(DEFAULT_ALLOWED_KINDS),
        },
        "floor": FLOOR,
        "t_bar": T_BAR,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    (out_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=str)
    )
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--shuffle", type=int, metavar="SEED")
    g.add_argument("--real", action="store_true")
    ap.add_argument("--run-date", default=date.today().strftime("%Y%m%d"))
    ap.add_argument("--rerun-reason", default=None)
    a = ap.parse_args(argv)
    if a.real:
        done = sorted(OUT_ROOT.glob("disclosure_feature_record_*/manifest.json"))
        real = [p for p in done if json.loads(p.read_text()).get("mode") == "real"]
        if real and not a.rerun_reason:
            raise RefuseRun(f"a real run already exists: {real[0].parent} (pass --rerun-reason)")
        out = OUT_ROOT / f"disclosure_feature_record_{a.run_date}"
        if a.rerun_reason:
            out = out.with_name(out.name + f"_rerun{len(real)}")
    else:
        out = OUT_ROOT / f"disclosure_feature_record_{a.run_date}_shuffle{a.shuffle}"
    res = run(out, a.shuffle if not a.real else None)
    if a.rerun_reason:
        (out / "rerun_reason.txt").write_text(a.rerun_reason)
    print(out)
    for k, r in res["features"].items():
        if k.endswith(f"|h{PRIMARY_H}|haircut{HAIRCUT_MAIN}"):
            print(
                k,
                "ic",
                round(r["ic"]["mean"], 4),
                "t",
                round(r["ic"]["t"], 2),
                "n",
                r["ic"]["n_dates"],
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
