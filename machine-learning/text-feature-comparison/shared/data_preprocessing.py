"""Build features from the completed-issue export using strict as-of cutoffs."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ML_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ML_DIR))

from preprocessing import DATASET, TARGET, _clean_text as clean_text, read_dataset, validate_tasks

TEXT = ["title_clean", "description_clean"]
CATEGORICAL = ["task_type_standard", "priority_standard", "average_source"]
NUMERIC = ["assignee_average_completion_days", "prior_completed_tasks_used"]
HISTORY_COLUMNS = ["project_id", "assignee_id", "resolved_at", TARGET]


def load_tasks(path=DATASET):
    return validate_tasks(read_dataset(path))


def historical_features(requests, completions):
    """Treat an outcome at exactly the prediction timestamp as unavailable."""
    outcomes = completions.sort_values("resolved_at")
    global_median = outcomes[TARGET].expanding().median().to_numpy()
    global_times = outcomes["resolved_at"]
    people = {
        key: (group["resolved_at"], group[TARGET].expanding().mean().to_numpy())
        for key, group in outcomes.loc[outcomes["assignee_id"].ne("")].groupby(
            ["project_id", "assignee_id"]
        )
    }

    history = []
    for row in requests.itertuples():
        key = (row.project_id, row.assignee_id)
        count = 0
        if key in people:
            times, means = people[key]
            count = times.searchsorted(row.prediction_at, side="left")
        if count:
            history.append((means[count - 1], count, "assignee", times.iloc[count - 1]))
            continue
        prior = global_times.searchsorted(row.prediction_at, side="left")
        if prior:
            history.append((global_median[prior - 1], 0, "global_median", global_times.iloc[prior - 1]))
        else:
            history.append((0.0, 0, "unavailable", pd.NaT))

    features = pd.DataFrame(
        history, index=requests.index, columns=[*NUMERIC, "average_source", "history_last_resolved_at"]
    )
    latest = pd.to_datetime(features["history_last_resolved_at"], utc=True)
    if not (latest.isna() | latest.lt(requests["prediction_at"])).all():
        raise ValueError("An outcome used in history was not available at prediction.")
    return features


def history_audit(tasks, history):
    exported_count = pd.to_numeric(tasks["prior_count_exported"], errors="coerce")
    exported_mean = pd.to_numeric(tasks["assignee_average_exported"], errors="coerce")
    matches = (
        exported_count.eq(history[NUMERIC[1]])
        & np.isclose(exported_mean, history[NUMERIC[0]], atol=1e-8, rtol=0)
        & tasks["average_source_exported"].eq(history["average_source"])
    )
    return {
        "rows_checked": len(history),
        "all_fields_match": int(matches.sum()),
        "exported_count_greater": int(exported_count.gt(history[NUMERIC[1]]).sum()),
        "rebuilt_sources": history["average_source"].value_counts().to_dict(),
    }
