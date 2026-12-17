"""Single-shot held-out test evaluation and segmented error analysis (Stage 4).

STRICT DISCIPLINE:
- Confirms `frozen_config.json` exists and validates required keys BEFORE loading test data.
- Fits the exact frozen pipeline on `train_mature` (n=1,005) ONLY.
- Evaluates `val_mature` (n=213) ONCE ONLY.
- Saves full structured results to `artifacts/test_evaluation.json` and diagnostic
  figures to `artifacts/figures/fig6_test_predicted_vs_actual.png` and
  `artifacts/figures/fig7_test_error_by_segment.png`.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_pipeline.data_pipeline import load_raw_data, split_cohort_data
from ml_pipeline.metrics import (
    compute_regression_metrics,
    format_segmented_error_markdown,
    format_worst_cases_markdown,
    segmented_error_analysis,
    worst_cases_table,
)
from ml_pipeline.models import (
    build_features_from_config,
    build_pipeline_from_config,
    clip_predictions_from_config,
    load_frozen_config,
)


REQUIRED_CONFIG_KEYS = (
    "schema_version",
    "random_state",
    "data_path",
    "split_method",
    "train_partition",
    "test_partition",
    "target",
    "feature_set",
    "feature_columns",
    "preprocessing",
    "model",
    "cv_summary",
)
MIN_RELIABLE_N = 20


def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy/pandas/NaN values into strict JSON-serializable types."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    return obj


def _distribution_summary(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    s = pd.Series(arr)
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "p05": float(np.percentile(arr, 5)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
        "skew": float(s.skew()) if len(arr) > 2 else 0.0,
    }


def _validate_frozen_config(cfg_path: Path) -> dict[str, Any]:
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"STOP: frozen_config.json is missing at {cfg_path}. "
            "Test evaluation is forbidden until model configuration is frozen."
        )
    cfg = load_frozen_config(cfg_path)
    missing = [k for k in REQUIRED_CONFIG_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"frozen_config.json is missing required keys: {missing}")
    model_cfg = cfg["model"]
    for mk in ("name", "estimator_class", "hyperparameters"):
        if mk not in model_cfg:
            raise ValueError(f"frozen_config.json['model'] missing required key: '{mk}'")
    return cfg


def _plot_predicted_vs_actual(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    baseline_med_val: float,
    frozen_metrics: dict[str, float],
    out_path: Path,
) -> None:
    residuals = y_pred - y_test
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=150)

    # Panel 1: Predicted vs Actual
    ax = axes[0]
    ax.scatter(
        y_test,
        y_pred,
        alpha=0.65,
        s=28,
        color="#2563EB",
        edgecolors="white",
        linewidths=0.4,
        label="Frozen model predictions (n=213)",
        zorder=3,
    )
    grid = np.linspace(0.0, 10.0, 200)
    ax.plot(grid, grid, color="#111827", linestyle="-", linewidth=1.4, label="Ideal (y_pred = y_true)", zorder=2)
    ax.fill_between(
        grid,
        np.clip(grid - 1.0, 0.0, 10.0),
        np.clip(grid + 1.0, 0.0, 10.0),
        color="#10B981",
        alpha=0.12,
        label="±1.0 day band",
        zorder=1,
    )
    ax.axhline(
        baseline_med_val,
        color="#DC2626",
        linestyle="--",
        linewidth=1.2,
        label=f"Train median baseline ({baseline_med_val:.2f} d)",
        zorder=2,
    )
    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(-0.2, max(float(np.max(y_pred)) + 0.5, 10.2))
    ax.set_xlabel("Actual Completion Duration (days)", fontsize=10.5)
    ax.set_ylabel("Predicted Completion Duration (days)", fontsize=10.5)
    ax.set_title(
        f"Held-Out Test: Predicted vs. Actual (val_mature, n={len(y_test)})\n"
        f"MAE={frozen_metrics['mae']:.3f} d | RMSE={frozen_metrics['rmse']:.3f} d | "
        f"Within ±1d={frozen_metrics['within_1d_pct']:.1f}%",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Panel 2: Residual distribution (y_pred - y_true)
    ax2 = axes[1]
    bins = np.linspace(float(np.min(residuals)) - 0.25, float(np.max(residuals)) + 0.25, 32)
    ax2.hist(residuals, bins=bins, color="#4F46E5", alpha=0.75, edgecolor="white", linewidth=0.6)
    ax2.axvline(0.0, color="#111827", linestyle="-", linewidth=1.4, label="Zero error (0.0 d)")
    ax2.axvline(
        frozen_metrics["bias"],
        color="#DC2626",
        linestyle="--",
        linewidth=1.4,
        label=f"Mean bias ({frozen_metrics['bias']:+.3f} d)",
    )
    ax2.axvline(
        float(np.median(residuals)),
        color="#D97706",
        linestyle=":",
        linewidth=1.4,
        label=f"Median residual ({float(np.median(residuals)):+.3f} d)",
    )
    ax2.set_xlabel("Residual = Predicted − Actual (days)", fontsize=10.5)
    ax2.set_ylabel("Task Count", fontsize=10.5)
    ax2.set_title(
        "Held-Out Test Residual Distribution\n"
        "(Negative = Underestimation of Long Tasks; Positive = Overestimation)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_error_by_segment(
    df_proj: pd.DataFrame,
    df_type: pd.DataFrame,
    overall_mae: float,
    baseline_mae: float,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=150)

    specs = [
        (axes[0], df_proj, "project_id", "Held-Out Test MAE by Project"),
        (axes[1], df_type, "task_type_standard", "Held-Out Test MAE by Task Type"),
    ]
    for ax, seg_df, col, title in specs:
        plot_df = seg_df.iloc[::-1].reset_index(drop=True)  # Largest n on top
        colors = [
            "#2563EB" if r == "Reliable" else "#9CA3AF"
            for r in plot_df["reliability"]
        ]
        labels = [
            f"{grp} (n={int(n)})" if rel == "Reliable" else f"{grp} (n={int(n)}*)"
            for grp, n, rel in zip(plot_df[col], plot_df["n"], plot_df["reliability"])
        ]
        bars = ax.barh(labels, plot_df["mae"], color=colors, edgecolor="white", linewidth=0.6)
        ax.axvline(
            overall_mae,
            color="#111827",
            linestyle="-",
            linewidth=1.3,
            label=f"Overall Test MAE ({overall_mae:.3f} d)",
        )
        ax.axvline(
            baseline_mae,
            color="#DC2626",
            linestyle="--",
            linewidth=1.2,
            label=f"Baseline Median MAE ({baseline_mae:.3f} d)",
        )
        max_mae = float(plot_df["mae"].max()) if not plot_df.empty else 1.0
        ax.set_xlim(0.0, max(max_mae * 1.24, baseline_mae * 1.15))
        for bar, mae_val in zip(bars, plot_df["mae"]):
            ax.text(
                bar.get_width() + max_mae * 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                f"{mae_val:.2f} d",
                va="center",
                ha="left",
                fontsize=8.5,
            )
        ax.set_xlabel("Test MAE (days)", fontsize=10)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, axis="x", linestyle=":", alpha=0.5)
        ax.legend(loc="lower right", fontsize=8.2, frameon=True)

    fig.suptitle(
        "Segmented Held-Out Test Error (val_mature, n=213) — Blue: Reliable (n≥20) | Gray (*): Small Segment (n<20, unreliable)",
        fontsize=10.5,
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg_path = REPO_ROOT / "frozen_config.json"
    cfg = _validate_frozen_config(cfg_path)
    print(f"Confirmed frozen_config.json at: {cfg_path}")
    print(
        f"Frozen model: {cfg['model']['name']} ({cfg['model']['config_id']}) | "
        f"feature_set={cfg['feature_set']} | seed={cfg['random_state']}"
    )

    # 1. Load data and cohort splits
    raw_df = load_raw_data(REPO_ROOT / cfg["data_path"])
    train_df, test_df, split_summary = split_cohort_data(raw_df)

    assert len(train_df) == 1005, f"Expected 1005 train_mature rows, got {len(train_df)}"
    assert len(test_df) == 213, f"Expected 213 val_mature rows, got {len(test_df)}"
    assert len(set(train_df["issue_key"]).intersection(set(test_df["issue_key"]))) == 0

    target_col = cfg["target"]
    X_train = build_features_from_config(train_df, cfg)
    y_train = train_df[target_col].to_numpy(dtype=float)
    X_test = build_features_from_config(test_df, cfg)
    y_test = test_df[target_col].to_numpy(dtype=float)

    # 2. Fit frozen pipeline ONCE on train_df ONLY, predict ONCE on test_df
    pipeline = build_pipeline_from_config(cfg)
    pipeline.fit(X_train, y_train)
    raw_pred_frozen = pipeline.predict(X_test)
    y_pred_frozen = clip_predictions_from_config(raw_pred_frozen, cfg)
    n_clipped_low = int(np.sum(raw_pred_frozen < 0.0))

    # 3. Fit reference constant baselines on train_df ONLY and evaluate on test_df
    dummy_median = DummyRegressor(strategy="median").fit(X_train, y_train)
    y_pred_median = dummy_median.predict(X_test)
    train_median_val = float(dummy_median.constant_[0, 0])

    dummy_mean = DummyRegressor(strategy="mean").fit(X_train, y_train)
    y_pred_mean = dummy_mean.predict(X_test)
    train_mean_val = float(dummy_mean.constant_[0, 0])

    # 4. Overall metrics
    m_frozen = compute_regression_metrics(y_test, y_pred_frozen)
    m_median = compute_regression_metrics(y_test, y_pred_median)
    m_mean = compute_regression_metrics(y_test, y_pred_mean)

    delta_mae_vs_median = m_frozen["mae"] - m_median["mae"]
    pct_imp_vs_median = (m_median["mae"] - m_frozen["mae"]) / m_median["mae"] * 100.0
    delta_rmse_vs_median = m_frozen["rmse"] - m_median["rmse"]
    pct_rmse_imp_vs_median = (m_median["rmse"] - m_frozen["rmse"]) / m_median["rmse"] * 100.0

    delta_mae_vs_mean = m_frozen["mae"] - m_mean["mae"]
    pct_imp_vs_mean = (m_mean["mae"] - m_frozen["mae"]) / m_mean["mae"] * 100.0

    # Paired bootstrap-free per-task win rate vs baseline_median
    abs_err_frozen = np.abs(y_pred_frozen - y_test)
    abs_err_median = np.abs(y_pred_median - y_test)
    n_better_than_median = int(np.sum(abs_err_frozen < abs_err_median))
    n_worse_than_median = int(np.sum(abs_err_frozen > abs_err_median))
    n_tied_with_median = int(np.sum(np.isclose(abs_err_frozen, abs_err_median)))

    # 5. Segmented error analysis (min_reliable_n=20)
    df_proj, md_proj = segmented_error_analysis(
        test_df, y_test, y_pred_frozen, group_col="project_id", min_reliable_n=MIN_RELIABLE_N
    )
    df_type, md_type = segmented_error_analysis(
        test_df, y_test, y_pred_frozen, group_col="task_type_standard", min_reliable_n=MIN_RELIABLE_N
    )
    df_prio, md_prio = segmented_error_analysis(
        test_df, y_test, y_pred_frozen, group_col="priority_standard", min_reliable_n=MIN_RELIABLE_N
    )

    # Also compute baseline_median MAE per project & task_type for context
    df_proj_base, _ = segmented_error_analysis(
        test_df, y_test, y_pred_median, group_col="project_id", min_reliable_n=MIN_RELIABLE_N
    )
    df_type_base, _ = segmented_error_analysis(
        test_df, y_test, y_pred_median, group_col="task_type_standard", min_reliable_n=MIN_RELIABLE_N
    )
    proj_base_mae = dict(zip(df_proj_base["project_id"], df_proj_base["mae"]))
    type_base_mae = dict(zip(df_type_base["task_type_standard"], df_type_base["mae"]))

    # Description availability slice (train 50.3% missing vs test 32.4% missing)
    df_desc_eval = test_df.copy()
    df_desc_eval["description_status"] = np.where(
        df_desc_eval["has_description"] == 1, "Has Description", "Missing Description"
    )
    df_desc_seg, md_desc_seg = segmented_error_analysis(
        df_desc_eval, y_test, y_pred_frozen, group_col="description_status", min_reliable_n=MIN_RELIABLE_N
    )

    # Actual duration bucket analysis (for diagnostic understanding of underestimation)
    df_bucket_eval = test_df.copy()
    df_bucket_eval["actual_duration_bucket"] = pd.cut(
        y_test,
        bins=[-1e-9, 1.0, 3.0, 10.0001],
        labels=["Fast (<=1.0d)", "Medium (1.0-3.0d)", "Long (3.0-10.0d)"],
    ).astype(str)
    df_bucket_seg, md_bucket_seg = segmented_error_analysis(
        df_bucket_eval, y_test, y_pred_frozen, group_col="actual_duration_bucket", min_reliable_n=MIN_RELIABLE_N
    )

    # 6. Unseen category behavior in val_mature
    train_assignees = set(train_df["assignee_id"].dropna().astype(str))
    train_types = set(train_df["task_type_standard"].dropna().astype(str))
    train_projects = set(train_df["project_id"].dropna().astype(str))

    unseen_assignee_mask = ~test_df["assignee_id"].astype(str).isin(train_assignees)
    unseen_type_mask = ~test_df["task_type_standard"].astype(str).isin(train_types)
    unseen_project_mask = ~test_df["project_id"].astype(str).isin(train_projects)

    def _slice_summary(mask: pd.Series, label: str) -> dict[str, Any]:
        idx = mask.to_numpy(dtype=bool)
        n = int(np.sum(idx))
        if n == 0:
            return {"label": label, "n": 0, "reliability": "None"}
        m_f = compute_regression_metrics(y_test[idx], y_pred_frozen[idx])
        m_b = compute_regression_metrics(y_test[idx], y_pred_median[idx])
        return {
            "label": label,
            "n": n,
            "share_pct": float(n / len(test_df) * 100.0),
            "reliability": (
                "Reliable" if n >= MIN_RELIABLE_N else f"Small segment (n<{MIN_RELIABLE_N}, unreliable)"
            ),
            "actual_mean": float(np.mean(y_test[idx])),
            "pred_mean": float(np.mean(y_pred_frozen[idx])),
            "frozen_metrics": m_f,
            "baseline_median_metrics": m_b,
            "delta_mae_vs_median": float(m_f["mae"] - m_b["mae"]),
            "rows": [
                {
                    "issue_key": str(row["issue_key"]),
                    "project_id": str(row["project_id"]),
                    "assignee_id": str(row["assignee_id"]),
                    "task_type_standard": str(row["task_type_standard"]),
                    "actual": float(yt),
                    "predicted": float(yp),
                    "error": float(yp - yt),
                    "abs_error": float(abs(yp - yt)),
                }
                for (_, row), yt, yp in zip(
                    test_df.loc[idx].iterrows(), y_test[idx], y_pred_frozen[idx]
                )
            ]
            if n <= 15
            else None,
        }

    unseen_summary = {
        "unseen_projects_count": int(unseen_project_mask.sum()),
        "unseen_assignee_rows": _slice_summary(unseen_assignee_mask, "Unseen assignee_id"),
        "seen_assignee_rows": _slice_summary(~unseen_assignee_mask, "Seen assignee_id"),
        "unseen_task_type_rows": _slice_summary(unseen_type_mask, "Unseen task_type_standard"),
        "seen_task_type_rows": _slice_summary(~unseen_type_mask, "Seen task_type_standard"),
    }

    # 7. Top-10 worst cases
    df_worst = worst_cases_table(
        test_df,
        y_test,
        y_pred_frozen,
        top_k=10,
        extra_cols=("issue_key", "project_id", "task_type_standard", "priority_standard", "title_clean"),
    )
    md_worst = format_worst_cases_markdown(df_worst, max_text_len=70)

    # Enriched worst cases for JSON (adding assignee_id, has_description, days_created_to_prediction)
    worst_enriched_df = worst_cases_table(
        test_df,
        y_test,
        y_pred_frozen,
        top_k=10,
        extra_cols=(
            "issue_key",
            "project_id",
            "assignee_id",
            "task_type_standard",
            "priority_standard",
            "has_description",
            "days_created_to_prediction",
            "title_clean",
        ),
    )

    # 8. Diagnostic charts
    fig6_path = REPO_ROOT / "artifacts" / "figures" / "fig6_test_predicted_vs_actual.png"
    fig7_path = REPO_ROOT / "artifacts" / "figures" / "fig7_test_error_by_segment.png"
    _plot_predicted_vs_actual(y_test, y_pred_frozen, train_median_val, m_frozen, fig6_path)
    _plot_error_by_segment(df_proj, df_type, m_frozen["mae"], m_median["mae"], fig7_path)

    # 9. Build structured output JSON
    residuals = y_pred_frozen - y_test
    abs_errors = np.abs(residuals)

    proj_records = df_proj.to_dict(orient="records")
    for r in proj_records:
        r["baseline_median_mae"] = float(proj_base_mae[r["project_id"]])
        r["delta_mae_vs_median"] = float(r["mae"] - proj_base_mae[r["project_id"]])

    type_records = df_type.to_dict(orient="records")
    for r in type_records:
        r["baseline_median_mae"] = float(type_base_mae[r["task_type_standard"]])
        r["delta_mae_vs_median"] = float(r["mae"] - type_base_mae[r["task_type_standard"]])

    payload = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_config_path": str(cfg_path.relative_to(REPO_ROOT)),
        "frozen_model_name": cfg["model"]["name"],
        "frozen_config_id": cfg["model"]["config_id"],
        "feature_set": cfg["feature_set"],
        "random_state": cfg["random_state"],
        "split_summary": split_summary,
        "train_n": int(len(train_df)),
        "test_n": int(len(test_df)),
        "train_reference_constants": {
            "train_median_days": train_median_val,
            "train_mean_days": train_mean_val,
        },
        "clipping_stats": {
            "clip_bounds": cfg["model"]["clip_bounds"],
            "n_test_predictions_clipped_at_zero": n_clipped_low,
        },
        "overall_metrics": {
            "frozen_model": m_frozen,
            "baseline_median": m_median,
            "baseline_mean": m_mean,
            "comparison_vs_baseline_median": {
                "delta_mae": float(delta_mae_vs_median),
                "pct_mae_improvement": float(pct_imp_vs_median),
                "delta_rmse": float(delta_rmse_vs_median),
                "pct_rmse_improvement": float(pct_rmse_imp_vs_median),
                "delta_medae": float(m_frozen["medae"] - m_median["medae"]),
                "delta_r2": float(m_frozen["r2"] - m_median["r2"]),
                "delta_bias": float(m_frozen["bias"] - m_median["bias"]),
                "delta_within_1d_pct": float(m_frozen["within_1d_pct"] - m_median["within_1d_pct"]),
                "delta_within_2d_pct": float(m_frozen["within_2d_pct"] - m_median["within_2d_pct"]),
                "tasks_frozen_better_than_median": n_better_than_median,
                "tasks_frozen_worse_than_median": n_worse_than_median,
                "tasks_tied": n_tied_with_median,
                "pct_tasks_frozen_better_than_median": float(n_better_than_median / len(test_df) * 100.0),
            },
            "comparison_vs_baseline_mean": {
                "delta_mae": float(delta_mae_vs_mean),
                "pct_mae_improvement": float(pct_imp_vs_mean),
            },
            "cv_vs_test_comparison": {
                "cv_frozen_mae_mean": float(cfg["cv_summary"]["frozen_model"]["mean"]["mae"]),
                "cv_frozen_mae_std": float(cfg["cv_summary"]["frozen_model"]["std"]["mae"]),
                "test_frozen_mae": float(m_frozen["mae"]),
                "test_minus_cv_mae": float(m_frozen["mae"] - cfg["cv_summary"]["frozen_model"]["mean"]["mae"]),
                "cv_baseline_median_mae_mean": float(cfg["cv_summary"]["baseline_median"]["mean"]["mae"]),
                "test_baseline_median_mae": float(m_median["mae"]),
            },
        },
        "distributions": {
            "y_test_actual": _distribution_summary(y_test),
            "y_pred_frozen": _distribution_summary(y_pred_frozen),
            "residuals_pred_minus_actual": _distribution_summary(residuals),
            "abs_errors": _distribution_summary(abs_errors),
            "underestimation_count": int(np.sum(residuals < 0.0)),
            "underestimation_pct": float(np.mean(residuals < 0.0) * 100.0),
            "overestimation_count": int(np.sum(residuals > 0.0)),
            "overestimation_pct": float(np.mean(residuals > 0.0) * 100.0),
        },
        "segmented_error_analysis": {
            "min_reliable_n": MIN_RELIABLE_N,
            "by_project": proj_records,
            "by_task_type": type_records,
            "by_priority": df_prio.to_dict(orient="records"),
            "by_description_status": df_desc_seg.to_dict(orient="records"),
            "by_actual_duration_bucket": df_bucket_seg.to_dict(orient="records"),
        },
        "unseen_categories_analysis": unseen_summary,
        "worst_cases_top10": worst_enriched_df.to_dict(orient="records"),
        "figures": [
            str(fig6_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            str(fig7_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        ],
    }

    out_json = REPO_ROOT / "artifacts" / "test_evaluation.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(_json_safe(payload), indent=2), encoding="utf-8")

    # 10. Print complete verified summary to stdout
    print("\n================ SINGLE-SHOT TEST EVALUATION (val_mature, n=213) ================")
    print(f"Train constants -> median={train_median_val:.4f} d | mean={train_mean_val:.4f} d")
    print(f"Test predictions clipped at 0.0: {n_clipped_low} / {len(test_df)}")
    print("\n--- Overall Test Metrics ---")
    for label, m in [
        ("frozen_model (hist_gbm_mae_tuned)", m_frozen),
        ("baseline_median", m_median),
        ("baseline_mean", m_mean),
    ]:
        print(
            f"  {label:35s} | MAE={m['mae']:.4f} | RMSE={m['rmse']:.4f} | "
            f"MedAE={m['medae']:.4f} | R2={m['r2']:+.4f} | Bias={m['bias']:+.4f} | "
            f"±1d={m['within_1d_pct']:.1f}% | ±2d={m['within_2d_pct']:.1f}%"
        )
    print(
        f"\nFrozen vs baseline_median -> Delta MAE={delta_mae_vs_median:+.4f} d "
        f"({pct_imp_vs_median:+.2f}%), Delta RMSE={delta_rmse_vs_median:+.4f} d "
        f"({pct_rmse_imp_vs_median:+.2f}%), Per-task win rate={n_better_than_median}/{len(test_df)} "
        f"({n_better_than_median/len(test_df)*100:.1f}%)"
    )
    print(
        f"Frozen vs baseline_mean   -> Delta MAE={delta_mae_vs_mean:+.4f} d "
        f"({pct_imp_vs_mean:+.2f}%)"
    )
    print(
        f"CV vs Test MAE            -> CV={cfg['cv_summary']['frozen_model']['mean']['mae']:.4f} ± "
        f"{cfg['cv_summary']['frozen_model']['std']['mae']:.4f} d | Test={m_frozen['mae']:.4f} d "
        f"(Diff={m_frozen['mae'] - cfg['cv_summary']['frozen_model']['mean']['mae']:+.4f} d)"
    )

    print("\n--- Actual vs Predicted Distribution (val_mature, n=213) ---")
    ya = payload["distributions"]["y_test_actual"]
    yp = payload["distributions"]["y_pred_frozen"]
    print(
        f"  Actual   : mean={ya['mean']:.4f}, std={ya['std']:.4f}, min={ya['min']:.4f}, "
        f"p25={ya['p25']:.4f}, median={ya['median']:.4f}, p75={ya['p75']:.4f}, p90={ya['p90']:.4f}, max={ya['max']:.4f}, skew={ya['skew']:.4f}"
    )
    print(
        f"  Predicted: mean={yp['mean']:.4f}, std={yp['std']:.4f}, min={yp['min']:.4f}, "
        f"p25={yp['p25']:.4f}, median={yp['median']:.4f}, p75={yp['p75']:.4f}, p90={yp['p90']:.4f}, max={yp['max']:.4f}, skew={yp['skew']:.4f}"
    )
    print(
        f"  Underestimation: {payload['distributions']['underestimation_count']}/{len(test_df)} "
        f"({payload['distributions']['underestimation_pct']:.1f}%) | "
        f"Overestimation: {payload['distributions']['overestimation_count']}/{len(test_df)} "
        f"({payload['distributions']['overestimation_pct']:.1f}%)"
    )

    print("\n--- Segmented Error by project_id ---")
    print(md_proj)
    print("\n--- Segmented Error by task_type_standard ---")
    print(md_type)
    print("\n--- Segmented Error by priority_standard ---")
    print(md_prio)
    print("\n--- Segmented Error by description_status ---")
    print(md_desc_seg)
    print("\n--- Segmented Error by actual_duration_bucket ---")
    print(md_bucket_seg)

    print("\n--- Unseen Categories Analysis (val_mature) ---")
    for key in ("unseen_assignee_rows", "seen_assignee_rows", "unseen_task_type_rows", "seen_task_type_rows"):
        s = unseen_summary[key]
        if s["n"] > 0:
            fm = s["frozen_metrics"]
            bm = s["baseline_median_metrics"]
            print(
                f"  {s['label']:26s} | n={s['n']:3d} ({s['share_pct']:5.2f}%) | "
                f"MAE={fm['mae']:.4f} (BaseMed={bm['mae']:.4f}, Δ={s['delta_mae_vs_median']:+.4f}) | "
                f"ActualMean={s['actual_mean']:.3f} | PredMean={s['pred_mean']:.3f} | Bias={fm['bias']:+.3f} | {s['reliability']}"
            )
            if s.get("rows"):
                for rr in s["rows"]:
                    print(
                        f"      - {rr['issue_key']} | {rr['project_id']} | {rr['assignee_id']} | "
                        f"{rr['task_type_standard']} | actual={rr['actual']:.3f} | pred={rr['predicted']:.3f} | err={rr['error']:+.3f}"
                    )

    print("\n--- Top-10 Worst Cases (by Absolute Error) ---")
    print(md_worst)
    print(f"\nSaved JSON: {out_json}")
    print(f"Saved Figures: {fig6_path}, {fig7_path}")


if __name__ == "__main__":
    main()
