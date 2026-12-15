"""Frozen work-start boundaries and label-free cohort membership."""

import json
from pathlib import Path

import pandas as pd

PLAN = json.loads(Path(__file__).with_name("cohort_plan.json").read_text(encoding="utf-8"))
VALIDATION_START = pd.Timestamp(PLAN["validation_start_utc"])
DEVELOPMENT_END = pd.Timestamp(PLAN["development_end_utc"])
HISTORICAL_KEYS = frozenset(PLAN["historical_evaluation"]["issue_keys"])
FRESH_START = pd.Timestamp(PLAN["fresh_test"]["start_inclusive_utc"])
FRESH_END = pd.Timestamp(PLAN["fresh_test"]["end_exclusive_utc"])

LEGACY_MESSAGE = (
    "This retrospective workflow is archived. Use the Phase 1 preprocessing in "
    "machine-learning/preprocessing.py. See PHASE_1_REPORT.md for release blockers."
)


def archive_legacy_workflow():
    raise RuntimeError(LEGACY_MESSAGE)


def cohort_membership(issue_keys, work_starts):
    """Classify by identity first so a corrected start cannot release a historical issue."""
    keys = issue_keys.astype("string").fillna("").str.strip().str.upper()
    starts = pd.to_datetime(work_starts, format="mixed", utc=True, errors="coerce")
    historical = keys.isin(HISTORICAL_KEYS)
    if keys.eq("").any() or (starts.isna() & ~historical).any():
        raise ValueError("Cohort membership requires an issue key and valid recorded work start.")

    cohort = pd.Series("outside_plan", index=starts.index, dtype="string")
    cohort.loc[starts.lt(DEVELOPMENT_END)] = "development"
    cohort.loc[starts.ge(FRESH_START) & starts.lt(FRESH_END)] = "fresh_test"
    cohort.loc[historical] = "historical_evaluation"
    return cohort
