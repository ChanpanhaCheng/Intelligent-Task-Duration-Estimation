"""Validate task exports and construct point-in-time features for duration prediction."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from html import unescape
from pathlib import Path

import numpy as np
import pandas as pd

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
NUMERIC_FEATURES = [
    "has_description", "title_word_count", "description_word_count",
    "assignee_average_completion_days", "prior_completed_tasks_used",
    "start_day_of_week", "start_month", "is_weekend",
]
CATEGORY_FEATURES = ["task_type_standard", "priority_standard", "average_source"]
PREDICTORS = ["combined_text", *CATEGORY_FEATURES, *NUMERIC_FEATURES]
HTML_LAYOUT = re.compile(r"</?(?:p|br|div|span|li|ul|ol|strong|em|blockquote)(?:\s+[^<>]*)?\s*/?>", re.I)
ID = re.compile(r"([A-Z][A-Z0-9]*)-\d+|GITLAB#\d+")


def read_dataset(path=DATASET):
    return pd.read_csv(path, keep_default_na=False)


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
    """Split by work start, group timestamp ties and enforce label maturity."""
    ordered = cleaned.sort_values(["prediction_at", "issue_key"])
    n = len(ordered)
    if n < 3:
        raise ValueError("At least three verified tasks are required for chronological splitting.")
    val_start = ordered["prediction_at"].iloc[int(n * .70)]
    test_start = ordered["prediction_at"].iloc[int(n * .85)]
    started = ordered["prediction_at"]
    candidates = {
        "train": ordered.loc[started < val_start],
        "val": ordered.loc[(started >= val_start) & (started < test_start)],
        "test": ordered.loc[started >= test_start],
    }
    splits = {
        "train": candidates["train"].loc[candidates["train"]["resolved_at"] < val_start],
        "val": candidates["val"].loc[candidates["val"]["resolved_at"] < test_start],
        "test": candidates["test"],
    }
    if any(frame.empty for frame in splits.values()):
        raise ValueError("Chronology and label maturity leave an empty split.")
    assert splits["train"]["resolved_at"].max() < splits["val"]["prediction_at"].min()
    assert splits["val"]["resolved_at"].max() < splits["test"]["prediction_at"].min()
    assert not pd.concat(splits.values())["issue_key"].duplicated().any()
    return splits, {
        "validation_starts": val_start.isoformat(),
        "test_starts": test_start.isoformat(),
        "candidate_sizes": {name: len(frame) for name, frame in candidates.items()},
        "sizes": {name: len(frame) for name, frame in splits.items()},
        "label_maturity_exclusions": {
            name: len(candidates[name]) - len(frame) for name, frame in splits.items()
        },
    }


def _clean_text(value):
    if pd.isna(value):
        return ""
    # Preserve technical tags, URL text and punctuation. Strip only layout markup.
    cleaned = HTML_LAYOUT.sub(" ", unescape(str(value)))
    return " ".join(unicodedata.normalize("NFC", cleaned).split())


def _history(requests, reference_tasks):
    """Lookup strictly older outcomes. Scope assignee histories within projects."""
    ref = reference_tasks.sort_values("resolved_at")
    assert ref["issue_key"].is_unique
    assert ref["resolved_at"].ge(ref["prediction_at"]).all()
    assert np.isfinite(ref[TARGET]).all() and ref[TARGET].ge(0).all()
    ref = ref.assign(assignee_id=_string(_column(ref, "assignee_id")))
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
    result = pd.DataFrame(rows, index=requests.index, columns=[
        "assignee_average_completion_days", "prior_completed_tasks_used",
        "average_source", "history_last_resolved_at",
    ])
    result["history_last_resolved_at"] = pd.to_datetime(result["history_last_resolved_at"], utc=True)
    assert (
        result["history_last_resolved_at"].isna()
        | result["history_last_resolved_at"].lt(requests["prediction_at"])
    ).all()
    return result


def prepare_features(frame, reference_tasks):
    """Construct features from work-start snapshots and completed reference tasks.

    Inference accepts issue_key, actual_start_date (or prediction_at), assignee_id,
    title, Description, task_type and Priority. Pass the saved training history.
    Optional project_id overrides the known tracker namespace for a new project.
    """
    requests = pd.DataFrame(index=frame.index)
    requests["issue_key"] = _string(_column(frame, "issue_key")).str.upper()
    stamp = frame["prediction_at"] if "prediction_at" in frame else _column(frame, "actual_start_date")
    requests["prediction_at"] = _timestamp(stamp)
    if requests["prediction_at"].isna().any() or requests["issue_key"].eq("").any():
        raise ValueError("Each estimate requires an issue key and a valid work-start timestamp.")
    projects = _string(_column(frame, "project_id"))
    requests["project_id"] = projects.mask(projects.eq(""), _projects(requests["issue_key"])).fillna("")
    requests["assignee_id"] = _string(_column(frame, "assignee_id"))

    features = pd.DataFrame(index=frame.index)
    title = _column(frame, "title").map(_clean_text)
    description = _column(frame, "Description").map(_clean_text)
    features["title_word_count"] = title.str.split().str.len()
    features["description_word_count"] = description.str.split().str.len()
    features["has_description"] = description.ne("").astype(int)
    features["combined_text"] = "Title: " + title.replace("", "[Missing title]") + "\nDescription: " + description
    features["task_type_standard"] = _categories(_column(frame, "task_type"), TYPE_MAPPING, "Other")
    features["priority_standard"] = _categories(_column(frame, "Priority"), PRIORITY_MAPPING, "Unknown")
    features["start_day_of_week"] = requests["prediction_at"].dt.dayofweek
    features["start_month"] = requests["prediction_at"].dt.month
    features["is_weekend"] = features["start_day_of_week"].ge(5).astype(int)
    return features.join(_history(requests, reference_tasks), validate="one_to_one")


def audit_exported_history(cleaned, engineered):
    """Compare exported counts/means against the reproducible reference history."""
    source = cleaned.loc[engineered.index]
    stored_count = pd.to_numeric(_column(source, "prior_count_exported"), errors="coerce")
    stored_mean = pd.to_numeric(_column(source, "assignee_average_exported"), errors="coerce")
    return {
        "rows_compared": len(source),
        "exported_count_exceeds_rebuilt": int(stored_count.gt(engineered["prior_completed_tasks_used"]).sum()),
        "matching_source_count_and_mean": int((
            _column(source, "average_source_exported").eq(engineered["average_source"])
            & stored_count.eq(engineered["prior_completed_tasks_used"])
            & np.isclose(stored_mean, engineered["assignee_average_completion_days"], rtol=0, atol=5.1e-9)
        ).sum()),
        "interpretation": "The original extractor included older tasks and completion-time assignees. The merged export lacks both. Exported history is audit-only.",
    }


def load_history(path=OUTPUT / "training_history.csv"):
    """Read the frozen training outcomes used by prepare_features at inference."""
    history = pd.read_csv(path, index_col="source_row", keep_default_na=False)
    for name in ("prediction_at", "resolved_at"):
        history[name] = _timestamp(history[name])
    return history


def export_outputs(cleaned, splits, model, matrices, validation_report, split_report, report_details, output=OUTPUT):
    import joblib

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "cleaned": "cleaned.csv", "training_history": "training_history.csv",
        "pipeline": "preprocessor.joblib", "feature_names": "feature_names.json",
        "category_mappings": "category_mappings.json", "embedding_config": "embedding_config.json",
        "summary": "summary.json",
    }
    names = list(model.get_feature_names_out())
    for name, rows in splits.items():
        matrix = matrices[name]
        assert matrix.index.equals(rows.index)
        assert list(matrix.columns) == names
        assert np.isfinite(matrix.to_numpy()).all()
        assert np.isfinite(rows[TARGET]).all()
        paths[name] = f"{name}.csv"
        paths[f"{name}_arrays"] = f"{name}.npz"

    cleaned.to_csv(output / paths["cleaned"])
    history_columns = ["issue_key", "project_id", "assignee_id", "prediction_at", "resolved_at", TARGET]
    splits["train"][history_columns].to_csv(output / paths["training_history"])
    for name, rows in splits.items():
        matrices[name].join(rows[["issue_key", "prediction_at", TARGET]]).to_csv(output / paths[name])
        np.savez_compressed(
            output / paths[f"{name}_arrays"], X=matrices[name].to_numpy(),
            y=rows[TARGET].to_numpy(), source_row=rows.index.to_numpy(),
        )
    joblib.dump(model, output / paths["pipeline"])

    def save_json(name, payload):
        (output / paths[name]).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    mappings = {"task_type": TYPE_MAPPING, "priority": PRIORITY_MAPPING, "priority_order": PRIORITIES}
    save_json("feature_names", names)
    save_json("category_mappings", mappings)
    save_json("embedding_config", model.embedding_config)
    summary = {
        **validation_report, **split_report, **report_details,
        "dataset_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
        "prediction_event": "first recorded work-start transition, in UTC",
        "label": "elapsed calendar days from work start to observed resolution",
        "category_mappings": mappings,
        "feature_inputs": PREDICTORS, "feature_count": len(names),
        "embedding_config": model.embedding_config,
        "artifacts": {key: str(output / value) for key, value in paths.items()},
    }
    save_json("summary", summary)
    return summary
