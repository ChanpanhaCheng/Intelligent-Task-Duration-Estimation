"""Stage 2 — Leak-free Time-Ordered CV Feature Ablation (Training Data Only).

Evaluates all candidate feature sets (`base`, `text_meta`, `tfidf`,
`text_meta_tfidf`, plus `tfidf_svd20`) across the 2 naive baselines and 5
diverse candidate models on `train_mature` (`n = 1,005`) ONLY using 5-fold
expanding-window chronological CV with maturity embargoing.

NEVER loads or scores `val_mature` / held-out test data.

Usage:
    C:\\Users\\NAKSUU\\AppData\\Local\\Programs\\Python\\Python311\\python.exe ml_pipeline/run_feature_ablation.py
"""

from __future__ import annotations

import json
import sys
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_pipeline.data_pipeline import (
    RANDOM_STATE,
    TARGET,
    build_feature_set,
    load_train_data,
    make_preprocessor,
)
from ml_pipeline.metrics import (
    aggregate_cv_folds,
    build_cv_result_table,
    compute_regression_metrics,
    dataframe_to_markdown,
)
from ml_pipeline.models import (
    get_candidate_models,
    make_time_ordered_folds,
    run_time_ordered_cv,
)

ARTIFACTS_DIR = REPO_ROOT / "artifacts"
OUTPUT_JSON = ARTIFACTS_DIR / "feature_ablation.json"
METRIC_KEYS = ("mae", "rmse", "medae", "r2", "bias", "within_1d_pct", "within_2d_pct")


def get_feature_set_configs() -> dict[str, dict[str, Any]]:
    """Define the 4 primary feature sets + compact SVD variant for Stage 2 ablation."""
    return {
        "base": {
            "feature_set": "base",
            "tfidf_svd_components": None,
            "description": "12 leak-free structured/time/word-count features (7 num + 5 cat)",
        },
        "text_meta": {
            "feature_set": "text_meta",
            "tfidf_svd_components": None,
            "description": "base + 12 deterministic row-wise text metadata & domain keyword flags",
        },
        "tfidf": {
            "feature_set": "tfidf",
            "tfidf_svd_components": None,
            "description": "base + fold-internal TF-IDF (max_features=100, ngrams=(1,2), min_df=3)",
        },
        "text_meta_tfidf": {
            "feature_set": "text_meta_tfidf",
            "tfidf_svd_components": None,
            "description": "text_meta + fold-internal TF-IDF (max_features=100, ngrams=(1,2), min_df=3)",
        },
        "tfidf_svd20": {
            "feature_set": "tfidf",
            "tfidf_svd_components": 20,
            "description": "base + fold-internal TF-IDF compressed via SafeTruncatedSVD(n_components=20)",
        },
    }


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert numpy/pandas/Timestamp values into JSON-safe Python primitives."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(v) for v in obj.tolist()]
    return obj


def _fold_scores_to_metrics_dict(
    fold_scores_df: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    """Convert run_time_ordered_cv fold_scores DataFrame into metrics.py CV dict format."""
    out: dict[str, dict[str, Any]] = {}
    for model_name, grp in fold_scores_df.groupby("model", sort=False):
        grp_sorted = grp.sort_values("fold")
        fold_dicts = [
            {k: float(row[k]) for k in METRIC_KEYS}
            for _, row in grp_sorted.iterrows()
        ]
        agg = aggregate_cv_folds(fold_dicts)
        agg["fit_time_mean_sec"] = float(grp_sorted["fit_time_sec"].mean())
        out[str(model_name)] = agg
    return out


def run_ablation() -> dict[str, Any]:
    # 1. Load STRICTLY training data (`train_mature` only; NEVER touch `val_mature`)
    train_df = load_train_data()
    assert (train_df["cohort_partition"] == "train_mature").all(), (
        "Safety violation: non-train_mature rows detected in load_train_data()!"
    )
    print(f"Loaded train_mature ONLY: n = {len(train_df)} rows")

    # 2. Construct 5 identical time-ordered folds with maturity embargo
    n_splits = 5
    min_train_size = 150
    clip_bounds: tuple[float | None, float | None] = (0.0, None)
    folds = make_time_ordered_folds(
        train_df,
        n_splits=n_splits,
        time_col="prediction_at",
        resolved_col="resolved_at",
        min_train_size=min_train_size,
    )

    configs = get_feature_set_configs()
    ablation_results: dict[str, dict[str, Any]] = {}
    folds_meta_records: list[dict[str, Any]] | None = None
    markdown_tables: dict[str, str] = {}

    for config_name, cfg in configs.items():
        fset = cfg["feature_set"]
        svd_k = cfg["tfidf_svd_components"]
        print(f"\n--- Running 5-fold Time-Ordered CV for feature set: '{config_name}' ---")

        X_builder = partial(build_feature_set, feature_set=fset)
        preprocessor_factory = partial(
            make_preprocessor,
            feature_set=fset,
            cap_method=None,
            scale_numeric=True,
            tfidf_max_features=100,
            tfidf_ngram_range=(1, 2),
            tfidf_min_df=3,
            tfidf_svd_components=svd_k,
            sparse_output=False,
        )
        model_builders = get_candidate_models(
            preprocessor_factory,
            random_state=RANDOM_STATE,
        )

        cv_out = run_time_ordered_cv(
            train_df=train_df,
            X_builder=X_builder,
            preprocessor_factory=preprocessor_factory,
            model_builders=model_builders,
            target_col=TARGET,
            n_splits=n_splits,
            time_col="prediction_at",
            resolved_col="resolved_at",
            min_train_size=min_train_size,
            clip_bounds=clip_bounds,
            metric_fn=compute_regression_metrics,
            random_state=RANDOM_STATE,
            folds=folds,
        )

        if folds_meta_records is None:
            folds_meta_records = cv_out["folds_meta"].to_dict(orient="records")
            print("\n=== 5-Fold Time-Ordered CV Audit (Identical Across All Feature Sets) ===")
            print(cv_out["folds_meta"].to_string(index=False))

        metrics_dict = _fold_scores_to_metrics_dict(cv_out["fold_scores"])
        _, md_table = build_cv_result_table(
            metrics_dict,
            primary_metric="mae",
            baseline_key="baseline_median",
        )
        markdown_tables[config_name] = md_table
        print(f"\n[{config_name}] CV Table (build_cv_result_table):")
        print(md_table)

        # Enrich with paired comparisons vs baseline_median
        med_maes = np.array([f["mae"] for f in metrics_dict["baseline_median"]["folds"]])
        med_mean = float(med_maes.mean())
        for m_name, m_data in metrics_dict.items():
            m_maes = np.array([f["mae"] for f in m_data["folds"]])
            delta_vs_med = float(m_maes.mean() - med_mean)  # negative = better than median
            pct_gain = float((med_mean - m_maes.mean()) / med_mean * 100.0) if med_mean > 0 else 0.0
            folds_beating_med = int(np.sum(m_maes < med_maes))
            m_data["delta_mae_vs_baseline_median"] = delta_vs_med
            m_data["pct_improvement_vs_baseline_median"] = pct_gain
            m_data["folds_beating_baseline_median"] = folds_beating_med

        # Record preprocessed feature count on fold 0 and full train_mature (for reference)
        sample_prep = preprocessor_factory()
        X_sample = X_builder(train_df)
        n_raw_features = int(X_sample.shape[1])
        n_prep_features_full = int(sample_prep.fit_transform(X_sample).shape[1])

        ablation_results[config_name] = {
            "config": cfg,
            "n_raw_features": n_raw_features,
            "n_preprocessed_features_train_full": n_prep_features_full,
            "models": metrics_dict,
        }

    # 3. Compute paired per-model comparisons against `"base"`
    base_models = ablation_results["base"]["models"]
    model_order = list(base_models.keys())
    candidate_models_only = [m for m in model_order if not m.startswith("baseline_")]

    for config_name, res in ablation_results.items():
        for m_name, m_data in res["models"].items():
            base_maes = np.array([f["mae"] for f in base_models[m_name]["folds"]])
            cur_maes = np.array([f["mae"] for f in m_data["folds"]])
            delta_vs_base = float(cur_maes.mean() - base_maes.mean())  # negative = improves on base
            pct_vs_base = (
                float((base_maes.mean() - cur_maes.mean()) / base_maes.mean() * 100.0)
                if base_maes.mean() > 0
                else 0.0
            )
            folds_beating_base = int(np.sum(cur_maes < base_maes))
            m_data["delta_mae_vs_base"] = delta_vs_base
            m_data["pct_improvement_vs_base"] = pct_vs_base
            m_data["folds_beating_base"] = folds_beating_base

    # 4. Build cross-feature-set comparison summary
    best_per_feature_set: list[dict[str, Any]] = []
    base_best_model = min(
        candidate_models_only, key=lambda m: base_models[m]["mean"]["mae"]
    )
    base_best_mae = base_models[base_best_model]["mean"]["mae"]
    base_best_maes = np.array([f["mae"] for f in base_models[base_best_model]["folds"]])
    median_mae = base_models["baseline_median"]["mean"]["mae"]

    for config_name, res in ablation_results.items():
        best_m = min(
            candidate_models_only, key=lambda m: res["models"][m]["mean"]["mae"]
        )
        m_data = res["models"][best_m]
        cur_maes = np.array([f["mae"] for f in m_data["folds"]])
        best_per_feature_set.append(
            {
                "feature_set": config_name,
                "n_raw_features": res["n_raw_features"],
                "n_preprocessed_features": res["n_preprocessed_features_train_full"],
                "best_model": best_m,
                "mae_mean": m_data["mean"]["mae"],
                "mae_std": m_data["std"]["mae"],
                "rmse_mean": m_data["mean"]["rmse"],
                "rmse_std": m_data["std"]["rmse"],
                "medae_mean": m_data["mean"]["medae"],
                "medae_std": m_data["std"]["medae"],
                "r2_mean": m_data["mean"]["r2"],
                "r2_std": m_data["std"]["r2"],
                "bias_mean": m_data["mean"]["bias"],
                "within_1d_pct_mean": m_data["mean"]["within_1d_pct"],
                "within_2d_pct_mean": m_data["mean"]["within_2d_pct"],
                "delta_mae_vs_baseline_median": m_data["mean"]["mae"] - median_mae,
                "pct_gain_vs_baseline_median": (median_mae - m_data["mean"]["mae"]) / median_mae * 100.0,
                "delta_mae_vs_base_best": m_data["mean"]["mae"] - base_best_mae,
                "folds_beating_base_best": int(np.sum(cur_maes < base_best_maes)),
            }
        )

    best_df = pd.DataFrame(best_per_feature_set).sort_values("mae_mean", ascending=True)
    print("\n=== Cross-Feature-Set Summary (Best Candidate Model per Feature Set) ===")
    print(dataframe_to_markdown(best_df, float_fmt=".4f"))

    # Model x Feature Set MAE Matrix
    matrix_rows: list[dict[str, Any]] = []
    for m_name in model_order:
        row: dict[str, Any] = {"Model": m_name}
        for config_name in configs:
            m_data = ablation_results[config_name]["models"][m_name]
            mae_m = m_data["mean"]["mae"]
            mae_s = m_data["std"]["mae"]
            if config_name == "base":
                row[config_name] = f"{mae_m:.4f} ± {mae_s:.4f}"
            else:
                d = m_data["delta_mae_vs_base"]
                w = m_data["folds_beating_base"]
                row[config_name] = f"{mae_m:.4f} ± {mae_s:.4f} ({d:+.4f}, {w}/5)"
        matrix_rows.append(row)
    matrix_df = pd.DataFrame(matrix_rows)
    print("\n=== Model x Feature Set MAE Matrix (Mean ± Std; Delta vs base, Folds Beating base) ===")
    print(dataframe_to_markdown(matrix_df))

    payload = {
        "metadata": {
            "stage": "Stage 2 - Feature Set CV Ablation",
            "data_split_used": "train_mature ONLY (val_mature untouched)",
            "n_train_rows": int(len(train_df)),
            "target_col": TARGET,
            "n_splits": n_splits,
            "min_train_size": min_train_size,
            "random_state": RANDOM_STATE,
            "clip_bounds": list(clip_bounds),
            "primary_metric": "mae",
        },
        "folds_meta": folds_meta_records,
        "feature_sets": ablation_results,
        "best_per_feature_set": best_per_feature_set,
        "markdown_tables": markdown_tables,
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(
        json.dumps(_to_json_safe(payload), indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved structured CV ablation results to: {OUTPUT_JSON}")
    return payload


if __name__ == "__main__":
    run_ablation()
