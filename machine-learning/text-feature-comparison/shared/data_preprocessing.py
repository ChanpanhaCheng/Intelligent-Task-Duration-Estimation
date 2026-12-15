"""Build features from the completed-issue export using strict as-of cutoffs."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ML_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ML_DIR))

from cohorts import archive_legacy_workflow
from preprocessing import DATASET, TARGET, _clean_text as clean_text

TEXT = ["title_clean", "description_clean"]
CATEGORICAL = ["task_type_standard", "priority_standard", "average_source"]
NUMERIC = ["assignee_average_completion_days", "prior_completed_tasks_used"]
HISTORY_COLUMNS = ["project_id", "assignee_id", "resolved_at", TARGET]


def load_tasks(path=DATASET):
    archive_legacy_workflow()


def historical_features(requests, completions):
    """Archived because the reference lacks verified assignee attribution."""
    archive_legacy_workflow()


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
