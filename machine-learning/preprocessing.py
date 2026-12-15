"""Validate task exports and construct point-in-time features for duration prediction."""

from __future__ import annotations

import csv
import hashlib
from io import StringIO
import re
import unicodedata
from html import unescape
from pathlib import Path

import numpy as np
import pandas as pd

from cohorts import (
    DEVELOPMENT_END, HISTORICAL_KEYS, VALIDATION_START, archive_legacy_workflow, cohort_membership,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "machine-learning" / "dataset.csv"
OUTPUT = ROOT / "artifacts" / "preprocessing"
TARGET = "actual_completion_duration_days"
MIN_ASSIGNEE_HISTORY = 3  # Matches the source extractor's coverage rule.
PROJECTS = {
    "OAK": "apache_jackrabbit_oak", "MYFACES": "apache_myfaces",
    "OFBIZ": "apache_ofbiz", "SLING": "apache_sling", "WW": "apache_struts",
    "TAP5": "apache_tapestry", "GITLAB": "gitlab_frontend",
}
TYPES = (
    "Bug Fix", "Feature Development", "Improvement", "Task", "Technical task",
    "Sub-task", "Test", "Dependency", "Story", "Documentation", "Epic", "Wish",
    "Other", "Unknown",
)
TYPE_MAPPING = {label.casefold(): label for label in TYPES} | {
    "bug": "Bug Fix", "feature": "Feature Development",
    "new feature": "Feature Development", "dependency upgrade": "Dependency",
}
PRIORITIES = ("Lowest", "Low", "Normal", "High", "Highest", "Unknown")
PRIORITY_MAPPING = {label.casefold(): label for label in PRIORITIES} | {
    "blocker": "Highest", "critical": "High", "major": "Normal",
    "minor": "Low", "trivial": "Lowest",
}
# This list is retained for the archived structured experiment classes.
CATEGORY_FEATURES = ["task_type_standard", "priority_standard", "average_source"]
HTML_LAYOUT = re.compile(r"</?(?:p|br|div|span|li|ul|ol|strong|em|blockquote)(?:\s+[^<>]*)?\s*/?>", re.I)
ID = re.compile(r"([A-Z][A-Z0-9]*)-\d+|GITLAB#\d+")


def read_dataset(path=DATASET):
    """Compatibility entry point for the legacy full-export loader."""
    archive_legacy_workflow()


def _read_development_rows(path):
    """Classify membership before retaining CSV fields for development only."""
    source = Path(path).read_bytes()
    reader = csv.DictReader(StringIO(source.decode("utf-8-sig"), newline=""))
    required = {"issue_key", "actual_start_date"}
    if not required <= set(reader.fieldnames or ()):
        raise ValueError("Development input requires issue_key and actual_start_date.")
    identity = pd.DataFrame(
        ((row["issue_key"], row["actual_start_date"]) for row in reader),
        columns=["issue_key", "actual_start_date"],
    )
    membership = cohort_membership(identity["issue_key"], identity["actual_start_date"])
    reader = csv.DictReader(StringIO(source.decode("utf-8-sig"), newline=""))
    raw = pd.DataFrame(
        (row for row, cohort in zip(reader, membership, strict=True) if cohort == "development"),
        columns=reader.fieldnames,
    ).fillna("")
    return raw, {
        "dataset_sha256": hashlib.sha256(source).hexdigest(),
        "cohort_counts": membership.value_counts().to_dict(),
    }


def load_development(path=DATASET, *, verified_fields=()):
    """Return validated development rows with only certified mutable fields."""
    raw, source_audit = _read_development_rows(path)
    tasks, audit = validate_tasks(raw)
    fields = _snapshot_fields(verified_fields)
    _verify_snapshot(tasks, tasks["prediction_at"], fields)
    allowed = ["issue_key", "project_id", "created_at", "prediction_at", "resolved_at", TARGET]
    if fields:
        allowed.extend(["snapshot_at", *(f"{field}_evidence" for field in sorted(fields))])
        allowed.extend(field for field in sorted(fields) if field in tasks)
    tasks = tasks.loc[:, allowed]
    return tasks, {**audit, **source_audit}


def missing_table(frame):
    missing = frame.isna() | frame.apply(
        lambda column: column.astype("string").str.strip().eq("").fillna(False)
    )
    return pd.DataFrame({
        "missing": missing.sum(), "percent": missing.mean().mul(100)
    }).sort_values("missing", ascending=False)


def _string(series):
    return series.astype("string").fillna("").str.strip()


def _column(frame, name):
    return frame[name] if name in frame else pd.Series("", index=frame.index)


def _categories(series, mapping, fallback):
    normalized = _string(series).str.casefold()
    return normalized.map(mapping).where(normalized.ne(""), "Unknown").fillna(fallback)


def _projects(issue_keys):
    return issue_keys.str.extract(r"^([A-Z][A-Z0-9]*)[-#]", expand=False).map(PROJECTS)


def _timestamp(series):
    return pd.to_datetime(series, utc=True, format="mixed", errors="coerce")


def validate_tasks(raw):
    """Use verified start/resolution timestamps to validate or recover elapsed days."""
    required = {"issue_key", "actual_start_date", "Created", "Resolved"}
    if missing := required - set(raw):
        raise ValueError(f"Missing columns required for verified chronology: {sorted(missing)}")

    if not cohort_membership(raw["issue_key"], raw["actual_start_date"]).eq("development").all():
        raise ValueError("Protected or out-of-plan issues cannot be validated as development.")
    frame = raw.copy().reset_index(drop=True)
    frame.index.name = "source_row"
    frame = frame.rename(columns={
        TARGET: "target_exported",
        "assignee_average_completion_days": "assignee_average_exported",
        "prior_completed_tasks_used": "prior_count_exported",
        "average_source": "average_source_exported",
    })
    removed = {}

    def exclude(rows, reason):
        nonlocal frame
        removed[reason] = int(rows.sum())
        frame = frame.loc[~rows].copy()

    exclude(frame.duplicated(), "exact_duplicate")
    frame["issue_key"] = _string(frame["issue_key"]).str.upper()
    frame["project_id"] = _projects(frame["issue_key"])
    exclude(~frame["issue_key"].str.fullmatch(ID) | frame["project_id"].isna(), "invalid_identity")
    exclude(frame.duplicated(["project_id", "issue_key"], keep=False), "ambiguous_duplicate_identity")

    for raw_name, parsed_name in (
        ("Created", "created_at"), ("actual_start_date", "prediction_at"), ("Resolved", "resolved_at")
    ):
        frame[parsed_name] = _timestamp(frame[raw_name])
    invalid_dates = {
        name: int((frame[parsed].isna() & _string(frame[name]).ne("")).sum())
        for name, parsed in (
            ("Created", "created_at"), ("actual_start_date", "prediction_at"), ("Resolved", "resolved_at")
        )
    }
    exclude(frame[["created_at", "prediction_at", "resolved_at"]].isna().any(axis=1), "missing_or_invalid_timestamp")
    exclude(frame["created_at"].gt(frame["prediction_at"]), "start_before_creation")
    exclude(frame["resolved_at"].lt(frame["prediction_at"]), "resolution_before_start")

    elapsed = (frame["resolved_at"] - frame["prediction_at"]).dt.total_seconds() / 86_400
    stored_target = pd.to_numeric(_column(frame, "target_exported"), errors="coerce")
    needs_recovery = ~np.isfinite(stored_target) | stored_target.lt(0)
    mismatch = ~needs_recovery & ~np.isclose(stored_target, elapsed, atol=5.1e-9, rtol=0)
    frame[TARGET] = stored_target.where(~(needs_recovery | mismatch), elapsed)
    frame["assignee_id"] = _string(_column(frame, "assignee_id"))
    frame["title_clean"] = _column(frame, "title").map(_clean_text)
    frame["description_clean"] = _column(frame, "Description").map(_clean_text)

    type_values = _column(frame, "task_type")
    priority_values = _column(frame, "Priority")
    frame["task_type_standard"] = _categories(type_values, TYPE_MAPPING, "Other")
    frame["priority_standard"] = _categories(priority_values, PRIORITY_MAPPING, "Unknown")

    numerics = {}
    for name in ("target_exported", "assignee_average_exported", "prior_count_exported", "priority_value"):
        original = _string(_column(frame, name))
        parsed = pd.to_numeric(original, errors="coerce")
        numerics[name] = {
            "missing": int(original.eq("").sum()),
            "non_numeric": int((original.ne("") & parsed.isna()).sum()),
            "infinite": int(np.isinf(parsed).sum()),
            "negative": int(parsed.lt(0).sum()),
        }
    assert frame["issue_key"].is_unique
    assert np.isfinite(frame[TARGET]).all() and frame[TARGET].ge(0).all()
    return frame, {
        "original_records": len(raw), "final_records": len(frame),
        "removed_records": len(raw) - len(frame), "removal_reasons": removed,
        "invalid_date_strings": invalid_dates, "numeric_fields": numerics,
        "targets_recovered_from_timestamps": int(needs_recovery.sum()),
        "targets_reconciled_to_timestamps": int(mismatch.sum()),
        "retained_zero_day_targets": int(frame[TARGET].eq(0).sum()),
        "unmapped_types": sorted(set(_string(type_values).str.casefold()) - TYPE_MAPPING.keys() - {""}),
        "unmapped_priorities": sorted(set(_string(priority_values).str.casefold()) - PRIORITY_MAPPING.keys() - {""}),
    }


def split_tasks(cleaned):
    """The retrospective three-way splitter is archived."""
    archive_legacy_workflow()


def _require_development(tasks):
    keys = _string(tasks["issue_key"]).str.upper()
    if not keys.is_unique:
        raise ValueError("Each development issue must have a unique tracker identity.")
    membership = cohort_membership(keys, tasks["prediction_at"])
    if not membership.eq("development").all():
        raise ValueError("Protected or out-of-plan issues are forbidden in development data.")


def development_partitions(tasks):
    """Reuse the documented development dates and label-maturity policy."""
    _require_development(tasks)
    ordered = tasks.sort_values(["prediction_at", "issue_key"])
    started = ordered["prediction_at"]
    train = ordered.loc[started.lt(VALIDATION_START)]
    val = ordered.loc[started.ge(VALIDATION_START)]
    partitions = {
        "train": train.loc[train["resolved_at"].lt(VALIDATION_START)],
        "val": val.loc[val["resolved_at"].lt(DEVELOPMENT_END)],
    }
    if any(rows.empty for rows in partitions.values()):
        raise ValueError("Chronology and label maturity leave an empty development partition.")
    return partitions, {
        "validation_start_utc": VALIDATION_START.isoformat(),
        "development_end_utc": DEVELOPMENT_END.isoformat(),
        "candidate_sizes": {"train": len(train), "val": len(val)},
        "sizes": {name: len(rows) for name, rows in partitions.items()},
        "label_maturity_exclusions": {
            "train": len(train) - len(partitions["train"]),
            "val": len(val) - len(partitions["val"]),
        },
    }


def chronological_folds(training, n_splits=5):
    """Yield expanding folds inside the mature training partition."""
    from sklearn.model_selection import TimeSeriesSplit

    _require_development(training)
    if (training["prediction_at"].ge(VALIDATION_START).any()
            or not training["resolved_at"].lt(VALIDATION_START).all()):
        raise ValueError("Cross-validation requires the mature outer training partition.")
    ordered = training.sort_values(["prediction_at", "issue_key"])
    starts = ordered["prediction_at"].drop_duplicates().reset_index(drop=True)
    for fit, score in TimeSeriesSplit(n_splits=n_splits).split(starts):
        cutoff = starts.iloc[score[0]]
        fit_candidates = ordered.loc[ordered["prediction_at"].isin(starts.iloc[fit])]
        train = fit_candidates.loc[fit_candidates["resolved_at"].lt(cutoff)]
        val = ordered.loc[ordered["prediction_at"].isin(starts.iloc[score])]
        if train.empty:
            raise ValueError(f"No mature training labels before fold cutoff {cutoff}.")
        yield train, val, cutoff


def _clean_text(value):
    if pd.isna(value):
        return ""
    # Preserve technical tags, URL text and punctuation. Strip only layout markup.
    cleaned = HTML_LAYOUT.sub(" ", unescape(str(value)))
    return " ".join(unicodedata.normalize("NFC", cleaned).split())


SNAPSHOT_FIELDS = frozenset({"title", "Description", "task_type", "Priority", "assignee_id"})


def _snapshot_fields(fields):
    fields = set(fields)
    if unknown := fields - SNAPSHOT_FIELDS:
        raise ValueError(f"Unsupported snapshot fields: {sorted(unknown)}")
    return fields


def _verify_snapshot(frame, starts, fields):
    if not fields:
        return
    snapshot = _timestamp(_column(frame, "snapshot_at"))
    if snapshot.isna().any() or not snapshot.eq(starts).all():
        raise ValueError("Requested mutable features require a snapshot as of recorded work start.")
    for field in sorted(fields):
        if _string(_column(frame, f"{field}_evidence")).eq("").any():
            raise ValueError(f"Missing work-start provenance for {field}.")
        if field != "Description" and field not in frame:
            raise ValueError(f"Work-start snapshot is missing the {field} field.")


def _history(requests, reference_tasks, history_cutoff):
    """Use verified start assignees and a frozen reference of completed outcomes."""
    cutoff = _timestamp(pd.Series([history_cutoff])).iloc[0]
    if pd.isna(cutoff) or cutoff > VALIDATION_START:
        raise ValueError("History requires a declared training or fold cutoff within development.")
    _require_development(reference_tasks)
    ref = reference_tasks.copy()
    ref["issue_key"] = _string(ref["issue_key"]).str.upper()
    if (not ref["resolved_at"].ge(ref["prediction_at"]).all()
            or not np.isfinite(ref[TARGET]).all()
            or not ref[TARGET].ge(0).all()):
        raise ValueError("History requires unique issues and valid completion outcomes.")
    ref = ref.loc[ref["resolved_at"].lt(cutoff)].sort_values("resolved_at")
    _verify_snapshot(ref, ref["prediction_at"], {"assignee_id"})
    ref["assignee_id"] = _string(_column(ref, "assignee_id"))
    ref["project_id"] = _projects(ref["issue_key"])
    by_project = dict(tuple(ref.groupby("project_id")))
    by_person = dict(tuple(ref.loc[ref["assignee_id"].ne("")].groupby(["project_id", "assignee_id"])))

    def earlier(pool, row):
        if pool is None:
            return ref.iloc[:0]
        before = pool["resolved_at"].searchsorted(row.prediction_at, side="left")
        available = pool.iloc[:before]
        return available.loc[available["issue_key"].ne(row.issue_key)]

    rows = []
    for row in requests.itertuples():
        history = earlier(by_person.get((row.project_id, row.assignee_id)), row)
        source = "assignee"
        if len(history) < MIN_ASSIGNEE_HISTORY:
            history = earlier(by_project.get(row.project_id), row)
            source = "project"
        if history.empty:
            history = earlier(ref, row)
            source = "global_training" if len(history) else "unavailable"
        rows.append((history[TARGET].mean(), len(history), source, history["resolved_at"].max()))
    return pd.DataFrame(rows, index=requests.index, columns=[
        "assignee_average_completion_days", "prior_completed_tasks_used",
        "average_source", "history_last_resolved_at",
    ])


def prepare_features(frame, reference_tasks=None, *, verified_fields=(), history_cutoff=None):
    """Use only calendar features unless certified work-start fields are selected.

    Snapshot evidence references must come from a verified upstream collection or
    reconstruction. A reference is a data contract, not proof of source coverage.
    Pass the fitting window and its cutoff to enable historical assignee features.
    """
    fields = _snapshot_fields(verified_fields)
    requests = pd.DataFrame(index=frame.index)
    requests["issue_key"] = _string(_column(frame, "issue_key")).str.upper()
    stamp = frame["prediction_at"] if "prediction_at" in frame else _column(frame, "actual_start_date")
    requests["prediction_at"] = _timestamp(stamp)
    if requests["prediction_at"].isna().any() or requests["issue_key"].eq("").any():
        raise ValueError("Each estimate requires an issue key and a valid work-start timestamp.")
    if requests["issue_key"].isin(HISTORICAL_KEYS).any():
        raise ValueError("Protected historical issues are excluded from feature preparation.")
    _verify_snapshot(frame, requests["prediction_at"], fields)

    features = pd.DataFrame(index=frame.index)
    if "title" in fields:
        features["title_clean"] = _column(frame, "title").map(_clean_text)
    if "Description" in fields:
        description = _column(frame, "Description").map(_clean_text)
        features["description_clean"] = description
        features["description_missing"] = description.eq("").astype(int)
        features["description_length"] = description.str.split().str.len().astype(int)
    if {"title", "Description"} <= fields:
        features["combined_text"] = (
            features["title_clean"] + " " + features["description_clean"]
        ).str.strip()
    if "task_type" in fields:
        features["task_type_standard"] = _categories(frame["task_type"], TYPE_MAPPING, "Other")
    if "Priority" in fields:
        features["priority_standard"] = _categories(frame["Priority"], PRIORITY_MAPPING, "Unknown")
    features["start_day_of_week"] = requests["prediction_at"].dt.day_of_week
    features["start_month"] = requests["prediction_at"].dt.month
    features["is_weekend"] = features["start_day_of_week"].ge(5).astype(int)

    if reference_tasks is None:
        return features
    if "assignee_id" not in fields:
        raise ValueError("History requires verified assignee attribution at work start.")
    requests["project_id"] = _projects(requests["issue_key"])
    requests["assignee_id"] = _string(frame["assignee_id"])
    history = _history(requests, reference_tasks, history_cutoff)
    return features.join(history.drop(columns="history_last_resolved_at"), validate="one_to_one")


def prepare_window_features(train, score, cutoff, *, verified_fields=(), include_history=False):
    """Use the exact fitting rows and first scoring boundary for both matrices."""
    _require_development(train)
    _require_development(score)
    boundary = _timestamp(pd.Series([cutoff])).iloc[0]
    train_keys = _string(train["issue_key"]).str.upper()
    score_keys = _string(score["issue_key"]).str.upper()
    if (pd.isna(boundary) or boundary > VALIDATION_START
            or not train["prediction_at"].lt(boundary).all()
            or not train["resolved_at"].lt(boundary).all()
            or not score["prediction_at"].ge(boundary).all()
            or train_keys.isin(score_keys).any()):
        raise ValueError("Fitting and scoring rows violate the declared window boundary.")
    options = {
        "verified_fields": tuple(verified_fields),
        "reference_tasks": train if include_history else None,
        "history_cutoff": boundary if include_history else None,
    }
    return prepare_features(train, **options), prepare_features(score, **options)


def export_outputs(*args, **kwargs):
    """The retrospective labeled test export is archived."""
    archive_legacy_workflow()
