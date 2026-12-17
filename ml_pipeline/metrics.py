"""Reusable evaluation metrics and reporting utilities for Task Duration Estimation.

Primary metric:
    - MAE (Mean Absolute Error, in days): directly interpretable and robust to
      right-skewed duration distributions.

Secondary metrics:
    - RMSE (Root Mean Squared Error, in days): penalizes large misses.
    - MedAE (Median Absolute Error, in days): typical-case error.
    - R2 (Coefficient of Determination): variance explained.
    - Bias (Mean Signed Error = mean(y_pred - y_true)): >0 overestimation, <0 underestimation.
    - within_1d_pct / within_2d_pct: percentage of predictions within +/-1.0 and +/-2.0 days.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score


HIGHER_IS_BETTER_METRICS = {"r2", "within_1d_pct", "within_2d_pct"}
LOWER_IS_BETTER_METRICS = {"mae", "rmse", "medae"}


def _to_1d_float_array(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    return arr


def _escape_md_cell(value: Any, max_len: int | None = None) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    text = str(value).replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    text = text.replace("|", "\\|").strip()
    if max_len is not None and len(text) > max_len:
        text = text[: max_len - 3].rstrip() + "..."
    return text


def dataframe_to_markdown(
    df: pd.DataFrame,
    float_fmt: str = ".4f",
    max_col_width: int | None = None,
) -> str:
    """Render a DataFrame as a clean GitHub-Flavored Markdown table without external deps."""
    if df.empty:
        return "_(empty table)_"

    cols = list(df.columns)
    headers = [_escape_md_cell(c) for c in cols]
    sep = ["---"] * len(cols)

    rows_str: list[list[str]] = []
    for _, row in df.iterrows():
        formatted_row: list[str] = []
        for col in cols:
            val = row[col]
            if isinstance(val, (float, np.floating)):
                if np.isnan(val):
                    cell = "N/A"
                else:
                    cell = format(float(val), float_fmt)
            elif isinstance(val, (int, np.integer)):
                cell = str(int(val))
            else:
                cell = _escape_md_cell(val, max_len=max_col_width)
            formatted_row.append(cell)
        rows_str.append(formatted_row)

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for r in rows_str:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def compute_regression_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Compute core regression metrics for task completion duration (in days).

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground-truth task completion durations in days.
    y_pred : array-like of shape (n_samples,)
        Predicted task completion durations in days.

    Returns
    -------
    dict[str, float]
        Dictionary containing:
        - mae: Mean Absolute Error (days)
        - rmse: Root Mean Squared Error (days)
        - medae: Median Absolute Error (days)
        - r2: Coefficient of Determination (NaN if n < 2 or zero target variance)
        - bias: Mean Signed Error = mean(y_pred - y_true) (days)
        - within_1d_pct: Percentage of predictions within +/-1.0 day (0-100)
        - within_2d_pct: Percentage of predictions within +/-2.0 days (0-100)
    """
    yt = _to_1d_float_array(y_true, "y_true")
    yp = _to_1d_float_array(y_pred, "y_pred")
    if yt.shape != yp.shape:
        raise ValueError(
            f"y_true and y_pred must have the same length, got {yt.shape[0]} vs {yp.shape[0]}."
        )

    errors = yp - yt
    abs_errors = np.abs(errors)

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    medae = float(median_absolute_error(yt, yp))
    bias = float(np.mean(errors))
    within_1d_pct = float(np.mean(abs_errors <= 1.0) * 100.0)
    within_2d_pct = float(np.mean(abs_errors <= 2.0) * 100.0)

    if yt.size < 2 or np.isclose(np.var(yt), 0.0):
        r2 = float("nan")
    else:
        r2 = float(r2_score(yt, yp))

    return {
        "mae": mae,
        "rmse": rmse,
        "medae": medae,
        "r2": r2,
        "bias": bias,
        "within_1d_pct": within_1d_pct,
        "within_2d_pct": within_2d_pct,
    }


def aggregate_cv_folds(fold_metrics: Sequence[Mapping[str, float]]) -> dict[str, Any]:
    """Aggregate a sequence of per-fold metric dicts into folds/mean/std structure."""
    if not fold_metrics:
        raise ValueError("fold_metrics must contain at least one fold dictionary.")

    keys = list(fold_metrics[0].keys())
    mean_dict: dict[str, float] = {}
    std_dict: dict[str, float] = {}
    ddof = 1 if len(fold_metrics) > 1 else 0

    for k in keys:
        vals = np.array([float(f[k]) for f in fold_metrics], dtype=float)
        if np.all(np.isnan(vals)):
            mean_dict[k] = float("nan")
            std_dict[k] = float("nan")
        else:
            mean_dict[k] = float(np.nanmean(vals))
            valid_count = int(np.sum(~np.isnan(vals)))
            std_dict[k] = float(np.nanstd(vals, ddof=1 if valid_count > 1 else 0)) if valid_count > 0 else float("nan")

    return {
        "folds": [dict(f) for f in fold_metrics],
        "mean": mean_dict,
        "std": std_dict,
    }


def _normalize_cv_entry(entry: Any) -> tuple[dict[str, float], dict[str, float]]:
    """Extract (mean_dict, std_dict) from either a list of fold dicts or a structured dict."""
    if isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)):
        agg = aggregate_cv_folds(entry)
        return agg["mean"], agg["std"]

    if isinstance(entry, Mapping):
        if "mean" in entry and "std" in entry:
            return dict(entry["mean"]), dict(entry["std"])
        if "folds" in entry:
            agg = aggregate_cv_folds(entry["folds"])
            return agg["mean"], agg["std"]

    raise ValueError(
        "Each model entry in cv_results_dict must be a list of fold metric dicts "
        "or a dict containing 'folds' and/or ('mean', 'std')."
    )


def _fmt_mean_std(mean_val: float, std_val: float, decimals: int = 4) -> str:
    if np.isnan(mean_val):
        return "N/A"
    if np.isnan(std_val):
        return f"{mean_val:.{decimals}f}"
    return f"{mean_val:.{decimals}f} ± {std_val:.{decimals}f}"


def build_cv_result_table(
    cv_results_dict: Mapping[str, Any],
    primary_metric: str = "mae",
    baseline_key: str = "baseline_median",
    include_raw_cols: bool = False,
) -> tuple[pd.DataFrame, str]:
    """Build a sorted CV comparison DataFrame and Markdown table.

    Parameters
    ----------
    cv_results_dict : Mapping[str, Any]
        Mapping of model_name -> {"folds": [...], "mean": {...}, "std": {...}}
        or model_name -> list[dict[str, float]].
    primary_metric : str, default="mae"
        Metric used to rank models. Lower is better for mae/rmse/medae;
        higher is better for r2/within_1d_pct/within_2d_pct.
    baseline_key : str, default="baseline_median"
        Model key used as the reference baseline for Delta MAE and % Improvement.
    include_raw_cols : bool, default=False
        If True, append raw numeric columns (e.g., mae_mean, mae_std) to the returned
        DataFrame (the Markdown table always displays the 7 clean summary columns).

    Returns
    -------
    tuple[pd.DataFrame, str]
        (sorted_dataframe, markdown_table)
    """
    if not cv_results_dict:
        raise ValueError("cv_results_dict must not be empty.")

    normalized: dict[str, tuple[dict[str, float], dict[str, float]]] = {
        model_name: _normalize_cv_entry(entry)
        for model_name, entry in cv_results_dict.items()
    }

    baseline_mae: float | None = None
    if baseline_key in normalized:
        b_mae = normalized[baseline_key][0].get("mae", float("nan"))
        if not np.isnan(b_mae):
            baseline_mae = float(b_mae)

    records: list[dict[str, Any]] = []
    for model_name, (means, stds) in normalized.items():
        mae_m = float(means.get("mae", float("nan")))
        mae_s = float(stds.get("mae", float("nan")))
        rmse_m = float(means.get("rmse", float("nan")))
        rmse_s = float(stds.get("rmse", float("nan")))
        medae_m = float(means.get("medae", float("nan")))
        medae_s = float(stds.get("medae", float("nan")))
        r2_m = float(means.get("r2", float("nan")))
        r2_s = float(stds.get("r2", float("nan")))

        if baseline_mae is not None and not np.isnan(mae_m):
            delta_mae = mae_m - baseline_mae
            pct_imp = ((baseline_mae - mae_m) / baseline_mae * 100.0) if baseline_mae != 0 else float("nan")
            delta_str = f"{delta_mae:+.4f}" if model_name != baseline_key else "0.0000 (Baseline)"
            pct_str = f"{pct_imp:+.2f}%" if model_name != baseline_key else "0.00% (Baseline)"
        else:
            delta_mae = float("nan")
            pct_imp = float("nan")
            delta_str = "N/A"
            pct_str = "N/A"

        sort_val = float(means.get(primary_metric, float("nan")))
        records.append(
            {
                "Model": model_name,
                "MAE Mean ± Std": _fmt_mean_std(mae_m, mae_s),
                "RMSE Mean ± Std": _fmt_mean_std(rmse_m, rmse_s),
                "MedAE Mean ± Std": _fmt_mean_std(medae_m, medae_s),
                "R2 Mean ± Std": _fmt_mean_std(r2_m, r2_s),
                "Delta MAE vs Baseline": delta_str,
                "% Improvement vs Baseline": pct_str,
                "_sort_key": sort_val,
                "mae_mean": mae_m,
                "mae_std": mae_s,
                "rmse_mean": rmse_m,
                "rmse_std": rmse_s,
                "medae_mean": medae_m,
                "medae_std": medae_s,
                "r2_mean": r2_m,
                "r2_std": r2_s,
                "delta_mae_vs_baseline": delta_mae,
                "pct_improvement_vs_baseline": pct_imp,
            }
        )

    ascending = primary_metric not in HIGHER_IS_BETTER_METRICS
    df_full = pd.DataFrame(records).sort_values(
        by=["_sort_key", "Model"],
        ascending=[ascending, True],
        na_position="last",
    ).reset_index(drop=True)

    display_cols = [
        "Model",
        "MAE Mean ± Std",
        "RMSE Mean ± Std",
        "MedAE Mean ± Std",
        "R2 Mean ± Std",
        "Delta MAE vs Baseline",
        "% Improvement vs Baseline",
    ]
    md_table = dataframe_to_markdown(df_full[display_cols])

    if include_raw_cols:
        out_df = df_full.drop(columns=["_sort_key"])
    else:
        out_df = df_full[display_cols].copy()

    return out_df, md_table


def format_segmented_error_markdown(df_seg: pd.DataFrame, group_col: str | None = None) -> str:
    """Format a segmented error analysis DataFrame into a clean Markdown table."""
    if df_seg.empty:
        return "_(empty segment table)_"

    gcol = group_col or str(df_seg.columns[0])
    display = pd.DataFrame(
        {
            gcol: df_seg[gcol].astype(str),
            "n": df_seg["n"].astype(int),
            "Share (%)": df_seg["share_%"].map(lambda v: f"{v:.1f}%"),
            "Actual Mean": df_seg["actual_mean"].map(lambda v: f"{v:.3f}"),
            "Pred Mean": df_seg["pred_mean"].map(lambda v: f"{v:.3f}"),
            "MAE": df_seg["mae"].map(lambda v: f"{v:.3f}"),
            "RMSE": df_seg["rmse"].map(lambda v: f"{v:.3f}"),
            "MedAE": df_seg["medae"].map(lambda v: f"{v:.3f}"),
            "Bias": df_seg["bias"].map(lambda v: f"{v:+.3f}"),
            "Reliability": df_seg["reliability"].astype(str),
        }
    )
    return dataframe_to_markdown(display)


def segmented_error_analysis(
    df_eval: pd.DataFrame,
    y_true: Any,
    y_pred: Any,
    group_col: str,
    min_reliable_n: int = 20,
) -> tuple[pd.DataFrame, str]:
    """Compute error metrics broken down by a categorical segment column.

    Parameters
    ----------
    df_eval : pd.DataFrame
        Evaluation DataFrame containing `group_col`.
    y_true : array-like
        Ground-truth target values aligned with `df_eval`.
    y_pred : array-like
        Model predictions aligned with `df_eval`.
    group_col : str
        Column name to group by (e.g., 'project_id', 'task_type_standard').
    min_reliable_n : int, default=20
        Minimum sample size for a segment to be labeled 'Reliable'.

    Returns
    -------
    tuple[pd.DataFrame, str]
        (segment_df sorted by n descending, formatted_markdown_table)
    """
    if group_col not in df_eval.columns:
        raise KeyError(f"group_col '{group_col}' not found in df_eval columns.")

    yt = _to_1d_float_array(y_true, "y_true")
    yp = _to_1d_float_array(y_pred, "y_pred")
    if len(df_eval) != len(yt) or len(yt) != len(yp):
        raise ValueError(
            f"Length mismatch: df_eval={len(df_eval)}, y_true={len(yt)}, y_pred={len(yp)}."
        )

    total_n = len(yt)
    work = pd.DataFrame(
        {
            group_col: df_eval[group_col].fillna("<Missing>").astype(str).to_numpy(),
            "y_true": yt,
            "y_pred": yp,
        }
    )

    rows: list[dict[str, Any]] = []
    for grp_val, grp_df in work.groupby(group_col, sort=False):
        n = int(len(grp_df))
        m = compute_regression_metrics(grp_df["y_true"].to_numpy(), grp_df["y_pred"].to_numpy())
        reliability = (
            "Reliable"
            if n >= min_reliable_n
            else f"Small segment (n<{min_reliable_n}, unreliable)"
        )
        rows.append(
            {
                group_col: grp_val,
                "n": n,
                "share_%": float(n / total_n * 100.0),
                "actual_mean": float(grp_df["y_true"].mean()),
                "pred_mean": float(grp_df["y_pred"].mean()),
                "mae": m["mae"],
                "rmse": m["rmse"],
                "medae": m["medae"],
                "bias": m["bias"],
                "reliability": reliability,
            }
        )

    df_seg = (
        pd.DataFrame(rows)
        .sort_values(by=["n", "mae", group_col], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    md_table = format_segmented_error_markdown(df_seg, group_col=group_col)
    return df_seg, md_table


def worst_cases_table(
    df_eval: pd.DataFrame,
    y_true: Any,
    y_pred: Any,
    top_k: int = 10,
    extra_cols: Sequence[str] = (
        "issue_key",
        "project_id",
        "task_type_standard",
        "priority_standard",
        "title_clean",
    ),
) -> pd.DataFrame:
    """Return the top_k predictions with the largest absolute errors.

    Parameters
    ----------
    df_eval : pd.DataFrame
        Evaluation DataFrame containing contextual metadata columns.
    y_true : array-like
        Ground-truth target values aligned with `df_eval`.
    y_pred : array-like
        Model predictions aligned with `df_eval`.
    top_k : int, default=10
        Number of worst cases to return.
    extra_cols : Sequence[str]
        Context columns from `df_eval` to include if present.

    Returns
    -------
    pd.DataFrame
        DataFrame with context columns plus `actual`, `predicted`, `error` (pred - actual),
        and `abs_error`, sorted by `abs_error` descending.
    """
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    yt = _to_1d_float_array(y_true, "y_true")
    yp = _to_1d_float_array(y_pred, "y_pred")
    if len(df_eval) != len(yt) or len(yt) != len(yp):
        raise ValueError(
            f"Length mismatch: df_eval={len(df_eval)}, y_true={len(yt)}, y_pred={len(yp)}."
        )

    present_cols = [c for c in extra_cols if c in df_eval.columns]
    out = df_eval[present_cols].reset_index(drop=True).copy()
    out["actual"] = yt
    out["predicted"] = yp
    out["error"] = yp - yt
    out["abs_error"] = np.abs(out["error"])

    out = (
        out.sort_values(by="abs_error", ascending=False)
        .head(min(top_k, len(out)))
        .reset_index(drop=True)
    )
    return out


def format_worst_cases_markdown(
    df_worst: pd.DataFrame,
    max_text_len: int = 60,
) -> str:
    """Format the output of `worst_cases_table` as a clean Markdown table."""
    if df_worst.empty:
        return "_(no cases)_"

    display = df_worst.copy()
    for col in ("actual", "predicted", "abs_error"):
        if col in display.columns:
            display[col] = display[col].map(lambda v: f"{float(v):.3f}")
    if "error" in display.columns:
        display["error"] = display["error"].map(lambda v: f"{float(v):+.3f}")

    return dataframe_to_markdown(display, max_col_width=max_text_len)
