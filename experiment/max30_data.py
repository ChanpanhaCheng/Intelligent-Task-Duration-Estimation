"""Version 1 of the duration-filtered study. Only the chosen CSV supplies labels.

The CSV already excludes tasks based on their outcomes. These splits measure
performance on that selected population, not on a general stream of tasks.
"""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/preprocessing/cleaned_data_max30days.csv"
SOURCE_SHA256 = "219413b8eed54961169d4265b6d008aa69bc442fc9865869c8d592956dfaf2f4"
for folder in ("machine-learning", "experiment/duration_improvement", "experiment/hybrid_duration",
               "experiment/duration_prediction_improvement"):
    if str(ROOT / folder) not in sys.path:
        sys.path.insert(0, str(ROOT / folder))

from cohorts import VALIDATION_START, cohort_membership
from feature_configuration import load_config
from features import load_inputs
from preprocessing import TARGET, chronological_folds, development_partitions, load_development


def _evidence_population(config):
    # The reviewed tracker archives require their complete original development
    # membership. Preserve the original index to look up snapshots by issue.
    original, audit = load_development()
    if audit["dataset_sha256"] != config["dataset_sha256"]:
        raise ValueError("Work-start evidence source changed")
    return original.sort_values(["prediction_at", "issue_key"]).reset_index(drop=True)


def load_max30(root):
    """Return retained rows, training, mature and all validation, folds, split and evidence config."""
    source = Path(root) / SOURCE.relative_to(ROOT)
    if sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Review the changed max-30 export and its split before rerunning")
    rows = pd.read_csv(source, usecols=["issue_key", "project_id", "created_at", "prediction_at",
                                       "resolved_at", TARGET, "cohort_partition"])
    for col in ("created_at", "prediction_at", "resolved_at"):
        rows[col] = pd.to_datetime(rows[col], format="mixed", utc=True).dt.as_unit("ns")
    # The supplied export stores work start under its parsed alias.
    rows["actual_start_date"] = rows["prediction_at"]
    if not cohort_membership(rows.issue_key, rows.actual_start_date).eq("development").all():
        raise ValueError("Only development tasks may enter this study")
    if not rows.issue_key.is_unique or not rows[TARGET].between(0, 30).all():
        raise ValueError("Expected unique IDs and durations of 0 to 30 days")
    elapsed = (rows.resolved_at - rows.actual_start_date).dt.total_seconds() / 86400
    np.testing.assert_allclose(rows[TARGET], elapsed, atol=5.1e-9, rtol=0)
    config = load_config("C-Subset")
    original = _evidence_population(config)
    rows.index = original.set_index("issue_key").index.get_indexer(rows.issue_key)
    rows = rows.sort_index()
    if rows.index.min() < 0:
        raise ValueError("Unrecognized issue in the max-30 export")
    matched = original.loc[rows.index]
    for field in ("issue_key", "project_id", "created_at", "prediction_at", "resolved_at"):
        if not (rows[field] == matched[field]).all():
            raise ValueError(f"Mismatch in work-start archive anchor: {field}")
    np.testing.assert_allclose(rows[TARGET], matched[TARGET], atol=5.1e-9, rtol=0)
    parts, split = development_partitions(rows)
    train, mature = parts["train"], parts["val"]
    observed = rows.loc[rows.actual_start_date.ge(VALIDATION_START)]
    for name, subset in (("train_mature", train), ("val_mature", mature),
                         ("val_immature", observed.drop(mature.index)),
                         ("train_immature", rows.drop(train.index).drop(observed.index))):
        if set(rows.index[rows.cohort_partition.eq(name)]) != set(subset.index):
            raise ValueError(f"Split mismatch: {name}")
    if [len(x) for x in (rows, train, mature, observed)] != [1296, 1063, 227, 231]:
        raise ValueError("Unexpected retained study sizes")
    # Intersect the original time periods to avoid moving cutoffs after outcome filtering.
    full, _ = development_partitions(original)
    folds = []
    for fit, score, cutoff in chronological_folds(full["train"], 5):
        a = train.loc[train.index.isin(fit.index)]
        b = train.loc[train.index.isin(score.index)]
        if a.empty or b.empty or not a.resolved_at.lt(cutoff).all() or not b.actual_start_date.ge(cutoff).all():
            raise ValueError("Invalid time split")
        folds.append((a, b, cutoff))
    split.update(source=SOURCE.name, sha256=SOURCE_SHA256,
                 folds=[dict(cutoff=c.isoformat(), train=len(a), score=len(b)) for a,b,c in folds])
    return rows, train, mature, observed, folds, split, config


def inputs_max30(root, rows, config):
    """Replay verified fields on the original index, then restrict all inputs before fitting."""
    original = _evidence_population(config)
    if not (original.loc[rows.index, "issue_key"] == rows.issue_key).all():
        raise ValueError("Work-start lookup index changed")
    data = load_inputs(root, original, config)
    for name in ("ids", "title", "desc", "state", "categories", "words", "clock", "text"):
        setattr(data, name, getattr(data, name).loc[rows.index])
    data.vectors = {k: v.loc[rows.index] for k, v in data.vectors.items()}
    return data
