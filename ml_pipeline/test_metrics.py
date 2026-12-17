"""Unit tests for ml_pipeline/metrics.py using synthetic CV predictions only."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running directly as a script from repo root or ml_pipeline/
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_pipeline.metrics import (
    aggregate_cv_folds,
    build_cv_result_table,
    compute_regression_metrics,
    format_segmented_error_markdown,
    format_worst_cases_markdown,
    segmented_error_analysis,
    worst_cases_table,
)


def test_compute_regression_metrics() -> None:
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.5, 2.0, 2.0, 6.5, 4.5])
    # errors = [+0.5, 0.0, -1.0, +2.5, -0.5]
    # abs_errors = [0.5, 0.0, 1.0, 2.5, 0.5]
    m = compute_regression_metrics(y_true, y_pred)

    assert math.isclose(m["mae"], 0.9, rel_tol=1e-9), m
    assert math.isclose(m["rmse"], math.sqrt((0.25 + 0.0 + 1.0 + 6.25 + 0.25) / 5.0), rel_tol=1e-9), m
    assert math.isclose(m["medae"], 0.5, rel_tol=1e-9), m
    assert math.isclose(m["bias"], 0.3, rel_tol=1e-9), m
    # within 1d: 0.5, 0.0, 1.0, 0.5 -> 4/5 = 80.0%
    assert math.isclose(m["within_1d_pct"], 80.0, rel_tol=1e-9), m
    # within 2d: 4/5 = 80.0% (2.5 > 2.0)
    assert math.isclose(m["within_2d_pct"], 80.0, rel_tol=1e-9), m
    # r2 = 1 - SS_res/SS_tot = 1 - 7.75 / 10.0 = 0.225
    assert math.isclose(m["r2"], 0.225, rel_tol=1e-9), m

    # Single-sample edge case -> r2 is NaN, does not crash
    m_single = compute_regression_metrics([2.0], [2.5])
    assert math.isclose(m_single["mae"], 0.5)
    assert math.isnan(m_single["r2"])


def test_build_cv_result_table() -> tuple[pd.DataFrame, str]:
    rng = np.random.default_rng(42)
    fold_true = [np.clip(rng.exponential(scale=1.5, size=100), 0.01, 10.0) for _ in range(5)]

    baseline_folds = []
    ridge_folds = []
    gbr_folds = []

    for yt in fold_true:
        med_pred = np.full_like(yt, np.median(yt))
        ridge_pred = np.clip(0.55 * yt + 0.45 * np.median(yt) + rng.normal(0, 0.6, size=len(yt)), 0.0, 10.0)
        gbr_pred = np.clip(0.75 * yt + 0.25 * np.median(yt) + rng.normal(0, 0.4, size=len(yt)), 0.0, 10.0)

        baseline_folds.append(compute_regression_metrics(yt, med_pred))
        ridge_folds.append(compute_regression_metrics(yt, ridge_pred))
        gbr_folds.append(compute_regression_metrics(yt, gbr_pred))

    # Mix both supported input formats: list-of-folds and pre-aggregated dict
    cv_results = {
        "baseline_median": aggregate_cv_folds(baseline_folds),
        "ridge_tfidf": ridge_folds,
        "gbr_tuned": {"folds": gbr_folds},
    }

    df_tbl, md_tbl = build_cv_result_table(cv_results, primary_metric="mae", baseline_key="baseline_median")
    expected_cols = [
        "Model",
        "MAE Mean ± Std",
        "RMSE Mean ± Std",
        "MedAE Mean ± Std",
        "R2 Mean ± Std",
        "Delta MAE vs Baseline",
        "% Improvement vs Baseline",
    ]
    assert list(df_tbl.columns) == expected_cols, list(df_tbl.columns)
    assert df_tbl.iloc[0]["Model"] == "gbr_tuned", df_tbl
    assert df_tbl.iloc[-1]["Model"] == "baseline_median", df_tbl
    assert "0.0000 (Baseline)" in md_tbl
    assert "gbr_tuned" in md_tbl
    return df_tbl, md_tbl


def test_segmented_and_worst_cases() -> tuple[pd.DataFrame, str, pd.DataFrame, str]:
    rng = np.random.default_rng(123)
    n = 60
    projects = ["proj_A"] * 35 + ["proj_B"] * 18 + ["proj_C"] * 7
    task_types = ["Bug Fix"] * 25 + ["Task"] * 22 + ["Story"] * 13
    priorities = ["Normal"] * 40 + ["Low"] * 15 + ["High"] * 5

    df_eval = pd.DataFrame(
        {
            "issue_key": [f"SYN-{i:03d}" for i in range(n)],
            "project_id": projects,
            "task_type_standard": task_types,
            "priority_standard": priorities,
            "title_clean": [f"Synthetic task | title #{i}" for i in range(n)],
        }
    )
    y_true = np.clip(rng.exponential(scale=1.6, size=n), 0.05, 9.9)
    y_pred = np.clip(y_true + rng.normal(0.1, 0.8, size=n), 0.0, 10.0)
    # Inject one clear outlier
    y_true[5] = 9.5
    y_pred[5] = 0.5

    df_seg, md_seg = segmented_error_analysis(df_eval, y_true, y_pred, group_col="project_id", min_reliable_n=20)
    assert list(df_seg["project_id"]) == ["proj_A", "proj_B", "proj_C"]
    assert list(df_seg["n"]) == [35, 18, 7]
    assert df_seg.loc[df_seg["project_id"] == "proj_A", "reliability"].iloc[0] == "Reliable"
    assert "unreliable" in df_seg.loc[df_seg["project_id"] == "proj_B", "reliability"].iloc[0]
    assert "unreliable" in df_seg.loc[df_seg["project_id"] == "proj_C", "reliability"].iloc[0]
    assert math.isclose(df_seg["share_%"].sum(), 100.0, rel_tol=1e-9)
    assert format_segmented_error_markdown(df_seg, "project_id") == md_seg

    df_worst = worst_cases_table(df_eval, y_true, y_pred, top_k=5)
    assert len(df_worst) == 5
    assert df_worst.iloc[0]["issue_key"] == "SYN-005"
    assert math.isclose(df_worst.iloc[0]["actual"], 9.5)
    assert math.isclose(df_worst.iloc[0]["predicted"], 0.5)
    assert math.isclose(df_worst.iloc[0]["error"], -9.0)
    assert math.isclose(df_worst.iloc[0]["abs_error"], 9.0)
    # Check descending sort by abs_error
    assert list(df_worst["abs_error"]) == sorted(df_worst["abs_error"], reverse=True)

    md_worst = format_worst_cases_markdown(df_worst)
    assert "\\|" in md_worst  # Pipe escaped in title_clean
    assert "SYN-005" in md_worst

    return df_seg, md_seg, df_worst, md_worst


def main() -> None:
    test_compute_regression_metrics()
    _, md_cv = test_build_cv_result_table()
    _, md_seg, _, md_worst = test_segmented_and_worst_cases()

    print("ALL METRICS UNIT TESTS PASSED.\n")
    print("--- Sample Synthetic CV Table ---")
    print(md_cv)
    print("\n--- Sample Synthetic Segmented Error Table ---")
    print(md_seg)
    print("\n--- Sample Synthetic Worst Cases Table ---")
    print(md_worst)


if __name__ == "__main__":
    main()
