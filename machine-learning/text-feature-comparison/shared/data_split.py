"""Follow the existing chronological protocol and reserve the final partition."""

import hashlib

import pandas as pd

from shared.data_preprocessing import HISTORY_COLUMNS, historical_features, history_audit, load_tasks
from preprocessing import split_tasks


def prepare_partitions(path):
    tasks, validation_audit = load_tasks(path)
    splits, split_audit = split_tasks(tasks)
    test_start = pd.Timestamp(split_audit["test_starts"])
    # Include outcomes already known at each prediction, even when that row
    # was ineligible as a training label at the earlier validation cutoff.
    completions = tasks.loc[tasks["resolved_at"].lt(test_start), HISTORY_COLUMNS].copy()
    partitions = {}
    audit = {}
    for name in ("train", "val"):
        rows = splits[name]
        history = historical_features(rows, completions)
        partitions[name] = rows.join(history, validate="one_to_one")
        audit[name] = history_audit(rows, history)

    report = {
        "dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "data_validation": validation_audit,
        "split": split_audit,
        "history_audit": audit,
        "reserved_test_scored": False,
    }
    return partitions, completions, report
