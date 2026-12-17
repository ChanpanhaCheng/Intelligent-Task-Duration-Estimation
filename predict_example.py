"""Standalone inference example using the serialized `artifacts/final_model.joblib` bundle.

Loads the single fitted model + preprocessing artifact exported by
`ml_pipeline/export_model.py`, predicts completion durations on 5 realistic
prediction-time task records (spanning multiple projects, task types,
priorities, title-only vs described tasks, and an unseen assignee), applies the
saved `clip_bounds`, and prints a formatted summary table.

Usage (from repository root):
    C:\\Users\\NAKSUU\\AppData\\Local\\Programs\\Python\\Python311\\python.exe predict_example.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
ARTIFACT_PATH = REPO_ROOT / "artifacts" / "final_model.joblib"


def build_example_tasks() -> pd.DataFrame:
    """Create 5 realistic raw prediction-time task records (8 required raw columns)."""
    rows = [
        {
            "example_id": "EX-1 (Small doc/dep task, title-only)",
            "project_id": "apache_sling",
            "task_type_standard": "Task",
            "assignee_id": "A0052",
            "priority_value": 2,
            "created_at": "2026-07-02T09:00:00Z",
            "prediction_at": "2026-07-02T10:30:00Z",
            "title_clean": "Update maven bundle plugin dependency version in pom.xml",
            "description_clean": "",
        },
        {
            "example_id": "EX-2 (Routine Bug Fix with stacktrace)",
            "project_id": "apache_ofbiz",
            "task_type_standard": "Bug Fix",
            "assignee_id": "A0025",
            "priority_value": 4,
            "created_at": "2026-07-01T14:15:00Z",
            "prediction_at": "2026-07-02T08:45:00Z",
            "title_clean": "Fix NullPointerException in order checkout service validation",
            "description_clean": (
                "Submitting an order with an empty postal code raises a NullPointerException "
                "in OrderServices.validateAddress. Add null guard and unit test."
            ),
        },
        {
            "example_id": "EX-3 (Core storage Improvement, described)",
            "project_id": "apache_jackrabbit_oak",
            "task_type_standard": "Improvement",
            "assignee_id": "A0044",
            "priority_value": 3,
            "created_at": "2026-06-25T11:00:00Z",
            "prediction_at": "2026-07-02T13:20:00Z",
            "title_clean": "Optimize MongoDocumentStore cache invalidation batching under heavy writes",
            "description_clean": (
                "Cluster nodes experience elevated latency during concurrent bulk imports. "
                "Refactor invalidation batching and add integration benchmark coverage."
            ),
        },
        {
            "example_id": "EX-4 (Long-running Struts Technical task)",
            "project_id": "apache_struts",
            "task_type_standard": "Technical task",
            "assignee_id": "A0033",
            "priority_value": 5,
            "created_at": "2026-06-28T16:00:00Z",
            "prediction_at": "2026-07-03T09:10:00Z",
            "title_clean": "Refactor multipart request security interceptor and update migration guide",
            "description_clean": (
                "Rework file upload parameter filtering to align with strict allowlist rules, "
                "verify backwards compatibility across plugins, and update documentation."
            ),
        },
        {
            "example_id": "EX-5 (Unseen assignee, title-only)",
            "project_id": "apache_jackrabbit_oak",
            "task_type_standard": "Bug Fix",
            "assignee_id": "A_NEW_DEV",
            "priority_value": 3,
            "created_at": "2026-07-04T10:00:00Z",
            "prediction_at": "2026-07-04T12:00:00Z",
            "title_clean": "Fix flaky Lucene index test failure on Java 21 CI",
            "description_clean": None,
        },
    ]
    return pd.DataFrame(rows)


def main() -> None:
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError(
            f"Serialized model artifact not found at {ARTIFACT_PATH}. "
            "Run `python ml_pipeline/export_model.py` first."
        )

    bundle = joblib.load(ARTIFACT_PATH)
    pipeline = bundle["pipeline"]
    clip_low, clip_high = bundle["clip_bounds"]
    required_cols = bundle["required_raw_columns"]
    model_name = bundle["frozen_config"]["model"]["name"]

    examples_df = build_example_tasks()
    raw_input_df = examples_df[required_cols].copy()

    raw_preds = pipeline.predict(raw_input_df)
    preds = np.clip(raw_preds, clip_low, clip_high)

    output_df = pd.DataFrame(
        {
            "example": examples_df["example_id"],
            "project": examples_df["project_id"],
            "type": examples_df["task_type_standard"],
            "assignee": examples_df["assignee_id"],
            "prio": examples_df["priority_value"],
            "has_desc": examples_df["description_clean"].fillna("").str.strip().str.len() > 0,
            "pred_days": np.round(preds, 4),
            "pred_hours": np.round(preds * 24.0, 1),
        }
    )

    print("=== Intelligent Task Duration Estimation — Prediction Example ===")
    print(f"Artifact:   {ARTIFACT_PATH}")
    print(f"Model:      {model_name} (feature_set={bundle['frozen_config']['feature_set']})")
    print(f"Trained on: {bundle['trained_on_partition']} (n={bundle['trained_on_n']})")
    print(f"Versions:   sklearn={bundle['sklearn_version']}, pandas={bundle['pandas_version']}")
    print(f"Clip bounds: [{clip_low}, {clip_high}]\n")
    print(output_df.to_string(index=False))


if __name__ == "__main__":
    main()
