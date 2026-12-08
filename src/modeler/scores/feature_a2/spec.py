"""A-2 fixed constants (preregistration 03_a2, sections 2-6, 8).

Changing a value here changes the frozen spec. Do it only through a new preregistration.
"""

from __future__ import annotations

from datetime import date

from modeler.scores.earnings_a import seal
from modeler.scores.earnings_a.spec import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED

A2_TAG = "feature-a2-frozen"
OUTPUT_DIR_NAME = "feature_discovery_a2"
LEDGER_NAME = "seal_ledger.jsonl"

# Section 4.1: interpretation version is frozen to 1.1.1; snapshot of the structured tables.
INTERP_VERSION = "disclosure_bizinterp_1.1.1"
INTERP_CODE_REV = "ef31eee"
DISCLOSURE_SNAPSHOT = "2026-10-28"
CORRECTION_SNAPSHOT = "2026-11-01"

# Decision dates: the 42 research-A quarter-ends plus the forward date (43 dates).
FORWARD_DATE = date(2026, 9, 30)
ALL_DATES: tuple[date, ...] = (
    seal.DEV_DATES + seal.GAP_DATES + seal.SEALED_DATES + seal.CONFIRM_DATES + (FORWARD_DATE,)
)
# Section 5.2: training rows of the 2026-09-30 prediction are 2016-03..2025-06 only.
TRAIN_DATES: tuple[date, ...] = seal.DEV_DATES + seal.GAP_DATES + seal.SEALED_DATES

# Section 4.3: supply contract thresholds (ratio_pct, percent of last-year sales) by filing form.
CONTRACT_WINDOW_DAYS = 365
CONTRACT_WINDOW_8Q_DAYS = 730  # record-only subset (section 3): any filing in the last 8 quarters
THRESH_LARGE_CORP_YES = 2.5  # KOSPI form, large_corp == '해당'
THRESH_LARGE_CORP_NO = 5.0  # KOSPI form, large_corp non-null and not '해당'
THRESH_KOSDAQ_FORM = 10.0  # large_corp null
LARGE_CORP_YES = "해당"

# Section 4.2: customer rows whose name is one of these are dropped.
CUSTOMER_EXCLUDED_PREFIXES: tuple[str, ...] = ("기타", "그외", "합계", "소계")
CUSTOMER_EXCLUDED_EXACT: tuple[str, ...] = ("계",)
# Section 4.2 (12-08 decision before the freeze): a customer table with any row name matching this
# pattern is an accounting note (contract balances, receivables, allowances, cash-flow adjustments)
# read as a customer table; the whole table is dropped. Matched on names with whitespace removed.
CUSTOMER_ACCOUNTING_PATTERN = (
    r"계약부채|계약자산|채권|선수금|미수금|미청구|초과청구|충당금|이연매출|평가손익|선급|대체$"
)

# Section 4.4 test 4: total row vs item sum gap.
TOTAL_ITEM_GAP = 0.01

# Statuses (section 4.2: 있음 / 없음 또는 못 찾음 / 못 읽음).
STATUS_PRESENT = "present"
STATUS_ABSENT = "absent"
STATUS_UNREADABLE = "unreadable"
STATUS_CODES: dict[str, int] = {STATUS_ABSENT: 0, STATUS_UNREADABLE: 1, STATUS_PRESENT: 2}

# Section 5.1: research A's chosen HGB, unchanged. Seed 0 only.
HGB_PARAMS: dict = {
    "learning_rate": 0.05,
    "max_iter": 300,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 100,
    "early_stopping": False,
    "loss": "absolute_error",
}
HGB_SEED = 0

# Section 5.3: F+P(k), K = 50 with a deterministic seed per k.
K_PERM = 50
PERM_SEED_BASE = 20261208
BASE_FEATURES_DISCLOSURE: tuple[str, ...] = (
    "ob_ratio",
    "cust_top_pct",
    "ct_ratio_4q",
    "ct_n_4q",
    "bizrpt_age_m",
)
STATUS_COLUMNS: tuple[str, ...] = ("ob_status", "cust_status")
STATUS_CODE_COLUMNS: tuple[str, ...] = ("ob_status_code", "cust_status_code")

# Section 6.2 (read in section 6.2 table).
R_MIN_IMPROVEMENT = 0.98
R_PERM_MAX_SMALLER = 2  # R must be smaller than all but at most 2 of the 50 permutation Rs
R_FM_MARGIN = 0.01
BOOT_SEED = BOOTSTRAP_SEED
BOOT_DRAWS = BOOTSTRAP_DRAWS
BOOT_ALPHA = 0.05  # two-sided 95% interval

# Section 6.3.
OVERLAP_NO_CANDIDATE = 27  # of 30
