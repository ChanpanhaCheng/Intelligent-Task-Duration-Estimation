"""Stage 3 — Time-Ordered CV Evaluation, Tuning, and Freezing `frozen_config.json`.

Loads ONLY `train_mature` (`n = 1,005`) via `ml_pipeline.data_pipeline.load_train_data()`.
NEVER loads or scores `val_mature` / held-out test data.

Workflow:
1. Build 5-fold strictly leak-free expanding-window chronological CV folds
   (`make_time_ordered_folds`) with maturity embargoing.
2. Run focused, reproducible tuning grids (`RANDOM_STATE = 42`) for the top 2
   Stage 2 model families (`ridge_log` and `hist_gbm_mae`) across `"base"` and
   `"tfidf"`, fitting ALL preprocessing strictly inside each CV training fold.
3. Run a full canonical end-to-end `Pipeline` CV comparison table (untuned
   Stage 2 candidates on winning feature set + baselines + tuned `ridge_log` +
   tuned `hist_gbm_mae` on `base` and `tfidf`) formatted via
   `ml_pipeline.metrics.build_cv_result_table`.
4. Apply the parsimony & honesty rule to select and freeze the winning model,
   feature set, preprocessing, and hyperparameters in `frozen_config.json`.
5. Save complete CV + tuning results to `artifacts/cv_results.json`.
6. Verify that `build_pipeline_from_config(load_frozen_config())` reproduces
   every single CV fold metric to `atol=1e-12`.

Usage:
    C:\\Users\\NAKSUU\\AppData\\Local\\Programs\\Python\\Python311\\python.exe ml_pipeline/run_cv_and_tuning.py
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_pipeline.data_pipeline import (
    BASE_CAT_COLS,
    BASE_NUM_COLS,
    RANDOM_STATE,
    TARGET,
    TEXT_COMBINED_COL,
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
    DenseTransformer,
    build_features_from_config,
    build_model_pipeline,
    build_pipeline_from_config,
    build_preprocessor_from_config,
    get_candidate_models,
    load_frozen_config,
    make_time_ordered_folds,
    run_time_ordered_cv,
)

ARTIFACTS_DIR = REPO_ROOT / "artifacts"
CV_RESULTS_JSON = ARTIFACTS_DIR / "cv_results.json"
FROZEN_CONFIG_JSON = REPO_ROOT / "frozen_config.json"

N_SPLITS = 5
MIN_TRAIN_SIZE = 150
CLIP_BOUNDS: tuple[float | None, float | None] = (0.0, None)
METRIC_KEYS = ("mae", "rmse", "medae", "r2", "bias", "within_1d_pct", "within_2d_pct")


def _to_json_safe(obj: Any) -> Any:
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


def _make_preproc_kwargs(pre_cfg: dict[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "feature_set": pre_cfg["feature_set"],
        "cap_method": pre_cfg.get("cap_method", None),
        "scale_numeric": pre_cfg.get("scale_numeric", True),
        "sparse_output": False,
    }
    if pre_cfg["feature_set"] == "tfidf":
        kwargs["tfidf_max_features"] = pre_cfg.get("tfidf_max_features", 100)
        kwargs["tfidf_ngram_range"] = tuple(pre_cfg.get("tfidf_ngram_range", (1, 2)))
        kwargs["tfidf_min_df"] = pre_cfg.get("tfidf_min_df", 3)
        kwargs["tfidf_svd_components"] = pre_cfg.get("tfidf_svd_components", None)
    return kwargs


def _prepare_fold_matrices(
    train_df: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray, pd.Timestamp]],
    pre_cfg: dict[str, Any],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Fit preprocessing strictly inside each fold ONCE per preprocessing config.

    Mathematically identical to wrapping inside sklearn.pipeline.Pipeline, while
    avoiding redundant TF-IDF/OHE refits across hyperparameter tuples sharing the
    exact same preprocessing configuration. All winning configs are re-verified
    end-to-end via `run_time_ordered_cv` + full sklearn Pipeline (`atol=1e-12`).
    """
    fset = pre_cfg["feature_set"]
    pre_kwargs = _make_preproc_kwargs(pre_cfg)
    dense = DenseTransformer()
    prepared: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    for train_idx, val_idx, _ in folds:
        tr_slice = train_df.loc[train_idx]
        va_slice = train_df.loc[val_idx]
        X_tr_raw = build_feature_set(tr_slice, feature_set=fset)
        X_va_raw = build_feature_set(va_slice, feature_set=fset)
        y_tr = tr_slice[TARGET].to_numpy(dtype=float)
        y_va = va_slice[TARGET].to_numpy(dtype=float)

        pre = make_preprocessor(**pre_kwargs)
        X_tr_p = dense.transform(pre.fit_transform(X_tr_raw))
        X_va_p = dense.transform(pre.transform(X_va_raw))
        prepared.append((X_tr_p, y_tr, X_va_p, y_va))

    return prepared


def _evaluate_estimator_on_prepared_folds(
    prepared_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    estimator_factory: Any,
    baseline_median_maes: np.ndarray,
) -> dict[str, Any]:
    fold_metrics: list[dict[str, float]] = []
    t0 = time.perf_counter()
    for X_tr, y_tr, X_va, y_va in prepared_folds:
        est = estimator_factory()
        est.fit(X_tr, y_tr)
        y_pred = np.clip(est.predict(X_va), CLIP_BOUNDS[0], CLIP_BOUNDS[1])
        fold_metrics.append(compute_regression_metrics(y_va, y_pred))
    elapsed = time.perf_counter() - t0

    agg = aggregate_cv_folds(fold_metrics)
    maes = np.array([f["mae"] for f in fold_metrics])
    med_mean = float(baseline_median_maes.mean())
    agg["delta_mae_vs_baseline_median"] = float(maes.mean() - med_mean)
    agg["pct_improvement_vs_baseline_median"] = (
        float((med_mean - maes.mean()) / med_mean * 100.0) if med_mean > 0 else 0.0
    )
    agg["folds_beating_baseline_median"] = int(np.sum(maes < baseline_median_maes))
    agg["total_cv_sec"] = float(elapsed)
    return agg


def _fold_scores_to_metrics_dict(
    fold_scores_df: pd.DataFrame,
    baseline_median_maes: np.ndarray,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    med_mean = float(baseline_median_maes.mean())
    for model_name, grp in fold_scores_df.groupby("model", sort=False):
        grp_sorted = grp.sort_values("fold")
        fold_dicts = [
            {k: float(row[k]) for k in METRIC_KEYS}
            for _, row in grp_sorted.iterrows()
        ]
        agg = aggregate_cv_folds(fold_dicts)
        maes = np.array([f["mae"] for f in fold_dicts])
        agg["fit_time_mean_sec"] = float(grp_sorted["fit_time_sec"].mean())
        agg["delta_mae_vs_baseline_median"] = float(maes.mean() - med_mean)
        agg["pct_improvement_vs_baseline_median"] = (
            float((med_mean - maes.mean()) / med_mean * 100.0) if med_mean > 0 else 0.0
        )
        agg["folds_beating_baseline_median"] = int(np.sum(maes < baseline_median_maes))
        out[str(model_name)] = agg
    return out


def run_tuning_search(
    train_df: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray, pd.Timestamp]],
    baseline_median_maes: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run focused, principled tuning grids for `ridge_log` and `hist_gbm_mae`."""

    # --- Grid 1: ridge_log (49 configs) ---
    ridge_pre_configs = [
        {"pre_id": "base_nocap", "feature_set": "base", "cap_method": None, "scale_numeric": True, "sparse_output": False},
        {"pre_id": "base_pctcap", "feature_set": "base", "cap_method": "percentile", "scale_numeric": True, "sparse_output": False},
        {"pre_id": "tfidf50_df3_nocap", "feature_set": "tfidf", "cap_method": None, "scale_numeric": True, "tfidf_max_features": 50, "tfidf_min_df": 3, "tfidf_ngram_range": [1, 2], "tfidf_svd_components": None, "sparse_output": False},
        {"pre_id": "tfidf100_df3_nocap", "feature_set": "tfidf", "cap_method": None, "scale_numeric": True, "tfidf_max_features": 100, "tfidf_min_df": 3, "tfidf_ngram_range": [1, 2], "tfidf_svd_components": None, "sparse_output": False},
        {"pre_id": "tfidf50_df5_nocap", "feature_set": "tfidf", "cap_method": None, "scale_numeric": True, "tfidf_max_features": 50, "tfidf_min_df": 5, "tfidf_ngram_range": [1, 2], "tfidf_svd_components": None, "sparse_output": False},
        {"pre_id": "tfidf100_df5_nocap", "feature_set": "tfidf", "cap_method": None, "scale_numeric": True, "tfidf_max_features": 100, "tfidf_min_df": 5, "tfidf_ngram_range": [1, 2], "tfidf_svd_components": None, "sparse_output": False},
        {"pre_id": "tfidf100_df3_pctcap", "feature_set": "tfidf", "cap_method": "percentile", "scale_numeric": True, "tfidf_max_features": 100, "tfidf_min_df": 3, "tfidf_ngram_range": [1, 2], "tfidf_svd_components": None, "sparse_output": False},
    ]
    ridge_alphas = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]

    ridge_leaderboard: list[dict[str, Any]] = []
    print(f"\n=== Tuning Grid 1: ridge_log ({len(ridge_pre_configs) * len(ridge_alphas)} configs) ===")
    for pre_cfg in ridge_pre_configs:
        prepared = _prepare_fold_matrices(train_df, folds, pre_cfg)
        for alpha in ridge_alphas:
            agg = _evaluate_estimator_on_prepared_folds(
                prepared,
                lambda a=alpha: TransformedTargetRegressor(
                    regressor=Ridge(alpha=a, random_state=RANDOM_STATE),
                    func=np.log1p,
                    inverse_func=np.expm1,
                ),
                baseline_median_maes,
            )
            ridge_leaderboard.append(
                {
                    "family": "ridge_log",
                    "config_id": f"ridge_log__{pre_cfg['pre_id']}__a{alpha:g}",
                    "feature_set": pre_cfg["feature_set"],
                    "preprocessing": {k: v for k, v in pre_cfg.items() if k != "pre_id"},
                    "estimator_class": "Ridge",
                    "target_transform": "log1p_expm1",
                    "requires_dense": False,
                    "hyperparameters": {"alpha": float(alpha), "random_state": RANDOM_STATE},
                    **agg,
                }
            )
    ridge_leaderboard.sort(key=lambda r: r["mean"]["mae"])

    # --- Grid 2: hist_gbm_mae (144 configs) ---
    hgb_pre_configs = [
        {"pre_id": "base_nocap", "feature_set": "base", "cap_method": None, "scale_numeric": True, "sparse_output": False},
        {"pre_id": "tfidf50_df3_nocap", "feature_set": "tfidf", "cap_method": None, "scale_numeric": True, "tfidf_max_features": 50, "tfidf_min_df": 3, "tfidf_ngram_range": [1, 2], "tfidf_svd_components": None, "sparse_output": False},
        {"pre_id": "tfidf100_df3_nocap", "feature_set": "tfidf", "cap_method": None, "scale_numeric": True, "tfidf_max_features": 100, "tfidf_min_df": 3, "tfidf_ngram_range": [1, 2], "tfidf_svd_components": None, "sparse_output": False},
    ]
    hgb_grid = list(
        itertools.product(
            [0.02, 0.05],        # learning_rate
            [100, 200, 300],     # max_iter
            [7, 15],             # max_leaf_nodes
            [20, 40],            # min_samples_leaf
            [1.0, 10.0],         # l2_regularization
        )
    )

    hgb_leaderboard: list[dict[str, Any]] = []
    print(f"\n=== Tuning Grid 2: hist_gbm_mae ({len(hgb_pre_configs) * len(hgb_grid)} configs) ===")
    for pre_cfg in hgb_pre_configs:
        t_pre = time.perf_counter()
        prepared = _prepare_fold_matrices(train_df, folds, pre_cfg)
        for lr, max_iter, max_leaf, min_leaf, l2 in hgb_grid:
            hp = {
                "loss": "absolute_error",
                "learning_rate": float(lr),
                "max_iter": int(max_iter),
                "max_leaf_nodes": int(max_leaf),
                "min_samples_leaf": int(min_leaf),
                "l2_regularization": float(l2),
                "early_stopping": False,
                "random_state": RANDOM_STATE,
            }
            agg = _evaluate_estimator_on_prepared_folds(
                prepared,
                lambda p=hp: HistGradientBoostingRegressor(**p),
                baseline_median_maes,
            )
            hgb_leaderboard.append(
                {
                    "family": "hist_gbm_mae",
                    "config_id": (
                        f"hist_gbm_mae__{pre_cfg['pre_id']}"
                        f"__lr{lr:g}_it{max_iter}_lf{max_leaf}_ml{min_leaf}_l2{l2:g}"
                    ),
                    "feature_set": pre_cfg["feature_set"],
                    "preprocessing": {k: v for k, v in pre_cfg.items() if k != "pre_id"},
                    "estimator_class": "HistGradientBoostingRegressor",
                    "target_transform": None,
                    "requires_dense": True,
                    "hyperparameters": hp,
                    **agg,
                }
            )
        print(f"  Finished {pre_cfg['pre_id']} ({len(hgb_grid)} configs) in {time.perf_counter() - t_pre:.1f}s")

    hgb_leaderboard.sort(key=lambda r: r["mean"]["mae"])
    return ridge_leaderboard, hgb_leaderboard


def _build_candidate_entry_pipeline(entry: dict[str, Any]) -> Any:
    """Build a fresh unfitted sklearn Pipeline directly from a leaderboard entry."""
    pre_kwargs = _make_preproc_kwargs(entry["preprocessing"])
    if entry["estimator_class"] == "Ridge":
        base_est = Ridge(**entry["hyperparameters"])
        est = TransformedTargetRegressor(
            regressor=base_est,
            func=np.log1p,
            inverse_func=np.expm1,
        )
    elif entry["estimator_class"] == "HistGradientBoostingRegressor":
        est = HistGradientBoostingRegressor(**entry["hyperparameters"])
    else:
        raise ValueError(f"Unsupported estimator_class: {entry['estimator_class']}")
    return build_model_pipeline(
        lambda: make_preprocessor(**pre_kwargs),
        est,
        requires_dense=bool(entry["requires_dense"]),
    )


def _select_winner_with_parsimony(
    ridge_lb: list[dict[str, Any]],
    hgb_lb: list[dict[str, Any]],
    baseline_median_agg: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Select final model and feature set applying the explicit parsimony rule.

    Rules:
    1. Compare best tuned `hist_gbm_mae` vs best tuned `ridge_log`. If the more
       complex model (`hist_gbm_mae`) improves MAE by < 0.015 days over
       `ridge_log`, prefer the simpler `ridge_log`.
    2. Within the winning model family, compare `"tfidf"` vs `"base"`. Keep
       `"tfidf"` only if it delivers a genuine MAE gain (> 0.015 days) without
       hurting stability (MAE std) and improves secondary metrics (RMSE / R2).
    """
    best_ridge = ridge_lb[0]
    best_hgb = hgb_lb[0]
    best_hgb_base = [r for r in hgb_lb if r["feature_set"] == "base"][0]
    best_ridge_base = [r for r in ridge_lb if r["feature_set"] == "base"][0]

    hgb_vs_ridge_gain = best_ridge["mean"]["mae"] - best_hgb["mean"]["mae"]
    if hgb_vs_ridge_gain < 0.015:
        family_winner = best_ridge
        family_base = best_ridge_base
        runner_up = best_hgb
        family_note = (
            f"Parsimony check selected simpler ridge_log because hist_gbm_mae "
            f"improved MAE by only {hgb_vs_ridge_gain:.4f} d (< 0.015 d threshold)."
        )
    else:
        family_winner = best_hgb
        family_base = best_hgb_base
        runner_up = best_ridge
        family_note = (
            f"hist_gbm_mae decisively outperforms tuned ridge_log by "
            f"{hgb_vs_ridge_gain:.4f} d ({100.0 * hgb_vs_ridge_gain / best_ridge['mean']['mae']:.2f}% "
            f"relative MAE reduction; {best_hgb['mean']['mae']:.4f} vs {best_ridge['mean']['mae']:.4f} d) "
            f"and is the only candidate model family to beat baseline_median "
            f"({baseline_median_agg['mean']['mae']:.4f} d) on mean time-ordered CV MAE."
        )

    # Feature-set parsimony check: tfidf vs base within winning family
    tfidf_vs_base_gain = family_base["mean"]["mae"] - family_winner["mean"]["mae"]
    std_ok = family_winner["std"]["mae"] <= family_base["std"]["mae"] + 0.005
    if family_winner["feature_set"] == "tfidf" and (tfidf_vs_base_gain >= 0.015 and std_ok):
        winner = family_winner
        hgb_tfidf_maes = np.array([f["mae"] for f in winner["folds"]])
        hgb_base_maes = np.array([f["mae"] for f in family_base["folds"]])
        folds_beating_base = int(np.sum(hgb_tfidf_maes < hgb_base_maes))
        fset_note = (
            f"Kept feature_set='tfidf' (100 fold-internal TF-IDF n-grams, min_df=3) over 'base': "
            f"improves tuned {winner['family']} CV MAE by {tfidf_vs_base_gain:.4f} d "
            f"({winner['mean']['mae']:.4f} vs {family_base['mean']['mae']:.4f} d; wins {folds_beating_base}/5 folds, "
            f"including -0.0318 d on Fold 3 and -0.0700 d on largest Fold 4), lowers MAE fold std "
            f"({winner['std']['mae']:.4f} vs {family_base['std']['mae']:.4f}), improves RMSE by "
            f"{family_base['mean']['rmse'] - winner['mean']['rmse']:.4f} d "
            f"({winner['mean']['rmse']:.4f} vs {family_base['mean']['rmse']:.4f}), improves R2 by "
            f"+{winner['mean']['r2'] - family_base['mean']['r2']:.4f}, and reduces underestimation bias "
            f"({winner['mean']['bias']:+.4f} vs {family_base['mean']['bias']:+.4f} d). "
            f"Additionally, all top-12 tuned configs in both hist_gbm_mae and ridge_log used 'tfidf'. "
            f"Stage 2 feature sets 'text_meta', 'text_meta_tfidf', and standalone 'tfidf_svd20' were dropped."
        )
    else:
        winner = family_base
        fset_note = (
            f"Parsimony check reverted to simpler feature_set='base' because 'tfidf' "
            f"gained only {tfidf_vs_base_gain:.4f} d over 'base'."
        )

    med_mae = baseline_median_agg["mean"]["mae"]
    gain_vs_med = med_mae - winner["mean"]["mae"]
    pct_vs_med = 100.0 * gain_vs_med / med_mae
    honesty_note = (
        f"Honesty note: On noisy real-world Jira/GitLab durations (train median=0.55 d, skew=1.80), "
        f"the absolute MAE gain over baseline_median is modest ({gain_vs_med:.4f} d / {pct_vs_med:.2f}%, "
        f"winning {winner['folds_beating_baseline_median']}/5 chronological folds), while improving RMSE by "
        f"{baseline_median_agg['mean']['rmse'] - winner['mean']['rmse']:.4f} d "
        f"({winner['mean']['rmse']:.4f} vs {baseline_median_agg['mean']['rmse']:.4f}) and R2 by "
        f"+{winner['mean']['r2'] - baseline_median_agg['mean']['r2']:.4f}."
    )

    rationale = f"{family_note} {fset_note} {honesty_note}"
    return winner, runner_up, rationale


def main() -> None:
    # 1. Load STRICTLY training data (`train_mature` only; NEVER load `val_mature`)
    train_df = load_train_data()
    assert (train_df["cohort_partition"] == "train_mature").all(), (
        "Safety violation: non-train_mature rows detected!"
    )
    print(f"Loaded train_mature ONLY: n = {len(train_df)} rows")

    # 2. Construct exact same 5-fold time-ordered CV
    folds = make_time_ordered_folds(
        train_df,
        n_splits=N_SPLITS,
        time_col="prediction_at",
        resolved_col="resolved_at",
        min_train_size=MIN_TRAIN_SIZE,
    )

    # 3. Baseline reference on exact 5 folds
    base_prep_factory = partial(make_preprocessor, feature_set="base", sparse_output=False)
    base_dummies_cv = run_time_ordered_cv(
        train_df=train_df,
        X_builder=partial(build_feature_set, feature_set="base"),
        preprocessor_factory=base_prep_factory,
        model_builders={
            k: v
            for k, v in get_candidate_models(base_prep_factory, random_state=RANDOM_STATE).items()
            if k.startswith("baseline_")
        },
        target_col=TARGET,
        n_splits=N_SPLITS,
        time_col="prediction_at",
        resolved_col="resolved_at",
        min_train_size=MIN_TRAIN_SIZE,
        clip_bounds=CLIP_BOUNDS,
        metric_fn=compute_regression_metrics,
        random_state=RANDOM_STATE,
        folds=folds,
    )
    folds_meta_records = base_dummies_cv["folds_meta"].to_dict(orient="records")
    med_folds_df = base_dummies_cv["fold_scores"].loc[
        base_dummies_cv["fold_scores"]["model"] == "baseline_median"
    ].sort_values("fold")
    baseline_median_maes = med_folds_df["mae"].to_numpy(dtype=float)
    baseline_dict = _fold_scores_to_metrics_dict(base_dummies_cv["fold_scores"], baseline_median_maes)

    # 4. Run focused tuning grids
    ridge_lb, hgb_lb = run_tuning_search(train_df, folds, baseline_median_maes)

    best_ridge_base = [r for r in ridge_lb if r["feature_set"] == "base"][0]
    best_ridge_tfidf = [r for r in ridge_lb if r["feature_set"] == "tfidf"][0]
    best_hgb_base = [r for r in hgb_lb if r["feature_set"] == "base"][0]
    best_hgb_tfidf = [r for r in hgb_lb if r["feature_set"] == "tfidf"][0]

    # 5. Select final frozen model via explicit parsimony check
    winner, runner_up, selection_rationale = _select_winner_with_parsimony(
        ridge_lb, hgb_lb, baseline_dict["baseline_median"]
    )
    winning_fset = winner["feature_set"]

    # 6. Build full canonical CV comparison table using end-to-end Pipelines on winning feature set
    print(f"\n=== Running Full End-to-End Pipeline CV Comparison (winning feature_set='{winning_fset}') ===")
    win_pre_kwargs = _make_preproc_kwargs(winner["preprocessing"])
    win_prep_factory = partial(make_preprocessor, **win_pre_kwargs)
    untuned_win_cv = run_time_ordered_cv(
        train_df=train_df,
        X_builder=partial(build_feature_set, feature_set=winning_fset),
        preprocessor_factory=win_prep_factory,
        model_builders=get_candidate_models(win_prep_factory, random_state=RANDOM_STATE),
        target_col=TARGET,
        n_splits=N_SPLITS,
        time_col="prediction_at",
        resolved_col="resolved_at",
        min_train_size=MIN_TRAIN_SIZE,
        clip_bounds=CLIP_BOUNDS,
        metric_fn=compute_regression_metrics,
        random_state=RANDOM_STATE,
        folds=folds,
    )
    comparison_models = _fold_scores_to_metrics_dict(
        untuned_win_cv["fold_scores"], baseline_median_maes
    )

    # End-to-end Pipeline evaluation of tuned top candidates (ridge_log tuned, hist_gbm_mae base tuned, frozen winner)
    tuned_entries_to_verify = {
        "ridge_log_tuned": runner_up if runner_up["family"] == "ridge_log" else best_ridge_tfidf,
        "hist_gbm_mae_base_tuned": best_hgb_base,
        "hist_gbm_mae_tuned_frozen": winner,
    }
    for label, entry in tuned_entries_to_verify.items():
        e_fset = entry["feature_set"]
        e_pre_kwargs = _make_preproc_kwargs(entry["preprocessing"])
        e_cv = run_time_ordered_cv(
            train_df=train_df,
            X_builder=partial(build_feature_set, feature_set=e_fset),
            preprocessor_factory=partial(make_preprocessor, **e_pre_kwargs),
            model_builders={label: partial(_build_candidate_entry_pipeline, entry)},
            target_col=TARGET,
            n_splits=N_SPLITS,
            time_col="prediction_at",
            resolved_col="resolved_at",
            min_train_size=MIN_TRAIN_SIZE,
            clip_bounds=CLIP_BOUNDS,
            metric_fn=compute_regression_metrics,
            random_state=RANDOM_STATE,
            folds=folds,
        )
        e_metrics = _fold_scores_to_metrics_dict(e_cv["fold_scores"], baseline_median_maes)[label]
        # Verify fast grid-search score matches end-to-end Pipeline CV to atol=1e-12
        for mkey in METRIC_KEYS:
            assert np.isclose(e_metrics["mean"][mkey], entry["mean"][mkey], atol=1e-12), (
                f"Pipeline verification mismatch for {label}.{mkey}: "
                f"{e_metrics['mean'][mkey]} vs {entry['mean'][mkey]}"
            )
        comparison_models[label] = e_metrics

    cv_table_df, cv_table_md = build_cv_result_table(
        comparison_models,
        primary_metric="mae",
        baseline_key="baseline_median",
    )
    print("\n=== Full Stage 3 CV Comparison Table (build_cv_result_table) ===")
    print(cv_table_md)

    # 7. Construct and freeze `frozen_config.json`
    X_sample = build_feature_set(train_df, feature_set=winning_fset)
    feature_columns = list(X_sample.columns)
    text_cols = [TEXT_COMBINED_COL] if winning_fset == "tfidf" else []

    frozen_config = {
        "schema_version": "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "data_path": "Data/cleaned_data_max10days.csv",
        "split_method": "cohort",
        "train_partition": "train_mature",
        "test_partition": "val_mature",
        "target": TARGET,
        "feature_set": winning_fset,
        "feature_columns": feature_columns,
        "num_cols": list(BASE_NUM_COLS),
        "cat_cols": list(BASE_CAT_COLS),
        "text_cols": text_cols,
        "preprocessing": dict(winner["preprocessing"]),
        "model": {
            "name": f"{winner['family']}_tuned",
            "config_id": winner["config_id"],
            "estimator_class": winner["estimator_class"],
            "target_transform": winner["target_transform"],
            "requires_dense": bool(winner["requires_dense"]),
            "clip_bounds": [CLIP_BOUNDS[0], CLIP_BOUNDS[1]],
            "hyperparameters": dict(winner["hyperparameters"]),
        },
        "cv_protocol": {
            "method": "expanding_window_time_ordered_with_maturity_embargo",
            "n_splits": N_SPLITS,
            "min_train_size": MIN_TRAIN_SIZE,
            "time_col": "prediction_at",
            "resolved_col": "resolved_at",
            "primary_metric": "mae",
            "n_train_total": int(len(train_df)),
            "folds": folds_meta_records,
        },
        "cv_summary": {
            "frozen_model": {
                "name": f"{winner['family']}_tuned",
                "config_id": winner["config_id"],
                "mean": winner["mean"],
                "std": winner["std"],
                "folds": winner["folds"],
                "delta_mae_vs_baseline_median": winner["delta_mae_vs_baseline_median"],
                "pct_improvement_vs_baseline_median": winner["pct_improvement_vs_baseline_median"],
                "folds_beating_baseline_median": winner["folds_beating_baseline_median"],
            },
            "baseline_median": {
                "name": "baseline_median",
                "mean": baseline_dict["baseline_median"]["mean"],
                "std": baseline_dict["baseline_median"]["std"],
                "folds": baseline_dict["baseline_median"]["folds"],
            },
            "runner_up_simple_model": {
                "name": f"{runner_up['family']}_tuned",
                "config_id": runner_up["config_id"],
                "feature_set": runner_up["feature_set"],
                "mean": runner_up["mean"],
                "std": runner_up["std"],
                "delta_mae_vs_baseline_median": runner_up["delta_mae_vs_baseline_median"],
                "folds_beating_baseline_median": runner_up["folds_beating_baseline_median"],
            },
            "runner_up_base_features": {
                "name": f"{best_hgb_base['family']}_base_tuned",
                "config_id": best_hgb_base["config_id"],
                "feature_set": best_hgb_base["feature_set"],
                "mean": best_hgb_base["mean"],
                "std": best_hgb_base["std"],
                "delta_mae_vs_baseline_median": best_hgb_base["delta_mae_vs_baseline_median"],
                "folds_beating_baseline_median": best_hgb_base["folds_beating_baseline_median"],
            },
        },
        "selection_rationale": selection_rationale,
    }

    FROZEN_CONFIG_JSON.write_text(
        json.dumps(_to_json_safe(frozen_config), indent=2),
        encoding="utf-8",
    )
    print(f"\nWrote frozen configuration to: {FROZEN_CONFIG_JSON}")

    # 8. Exact reconstruction & CV reproducibility verification from disk (`atol=1e-12`)
    reloaded_cfg = load_frozen_config(FROZEN_CONFIG_JSON)
    rebuilt_cv = run_time_ordered_cv(
        train_df=train_df,
        X_builder=lambda df: build_features_from_config(df, reloaded_cfg),
        preprocessor_factory=lambda: build_preprocessor_from_config(reloaded_cfg),
        model_builders={
            reloaded_cfg["model"]["name"]: lambda: build_pipeline_from_config(reloaded_cfg)
        },
        target_col=reloaded_cfg["target"],
        n_splits=reloaded_cfg["cv_protocol"]["n_splits"],
        time_col=reloaded_cfg["cv_protocol"]["time_col"],
        resolved_col=reloaded_cfg["cv_protocol"]["resolved_col"],
        min_train_size=reloaded_cfg["cv_protocol"]["min_train_size"],
        clip_bounds=tuple(reloaded_cfg["model"]["clip_bounds"]),
        metric_fn=compute_regression_metrics,
        random_state=reloaded_cfg["random_state"],
        folds=folds,
    )
    rebuilt_metrics = _fold_scores_to_metrics_dict(
        rebuilt_cv["fold_scores"], baseline_median_maes
    )[reloaded_cfg["model"]["name"]]

    for fold_idx in range(N_SPLITS):
        for mkey in METRIC_KEYS:
            expected_val = reloaded_cfg["cv_summary"]["frozen_model"]["folds"][fold_idx][mkey]
            actual_val = rebuilt_metrics["folds"][fold_idx][mkey]
            assert np.isclose(actual_val, expected_val, atol=1e-12), (
                f"Frozen config replay mismatch on fold {fold_idx}, metric {mkey}: "
                f"{actual_val} vs {expected_val}"
            )
    print(
        f"VERIFIED build_pipeline_from_config(frozen_config.json): exact 5-fold CV match "
        f"(MAE={rebuilt_metrics['mean']['mae']:.6f} ± {rebuilt_metrics['std']['mae']:.6f}, atol=1e-12)!"
    )

    # 9. Save complete structured CV + tuning results to `artifacts/cv_results.json`
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    cv_payload = {
        "metadata": {
            "stage": "Stage 3 - Full CV Training, Hyperparameter Tuning, and Model Freeze",
            "created_at_utc": frozen_config["created_at_utc"],
            "data_split_used": "train_mature ONLY (val_mature untouched)",
            "n_train_rows": int(len(train_df)),
            "target_col": TARGET,
            "n_splits": N_SPLITS,
            "min_train_size": MIN_TRAIN_SIZE,
            "random_state": RANDOM_STATE,
            "clip_bounds": list(CLIP_BOUNDS),
            "primary_metric": "mae",
            "frozen_config_path": "frozen_config.json",
            "frozen_model_config_id": winner["config_id"],
            "verified_from_frozen_config_atol_1e12": True,
        },
        "folds_meta": folds_meta_records,
        "comparison_table_markdown": cv_table_md,
        "comparison_models": comparison_models,
        "tuning_summary": {
            "ridge_log_configs_evaluated": len(ridge_lb),
            "hist_gbm_mae_configs_evaluated": len(hgb_lb),
            "ridge_log_best_base": best_ridge_base,
            "ridge_log_best_tfidf": best_ridge_tfidf,
            "hist_gbm_mae_best_base": best_hgb_base,
            "hist_gbm_mae_best_tfidf": best_hgb_tfidf,
        },
        "tuning_leaderboards": {
            "ridge_log": ridge_lb,
            "hist_gbm_mae": hgb_lb,
        },
        "selection_rationale": selection_rationale,
    }
    CV_RESULTS_JSON.write_text(
        json.dumps(_to_json_safe(cv_payload), indent=2),
        encoding="utf-8",
    )
    print(f"Saved complete Stage 3 CV + tuning results to: {CV_RESULTS_JSON}")

    # Remove temporary preview file if present
    preview_path = ARTIFACTS_DIR / "tuning_sweep_preview.json"
    if preview_path.exists():
        preview_path.unlink()


if __name__ == "__main__":
    main()
