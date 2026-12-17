"""Reusable modeling registry and strictly leak-free time-ordered CV.

This module implements Stage 1 of the Intelligent Task Duration Estimation
ML pipeline:
- Naive baselines (`baseline_median`, `baseline_mean`) and diverse candidate
  regressors (`ridge`, `ridge_log`, `random_forest`, `hist_gbm`, `hist_gbm_mae`)
  behind one uniform factory interface.
- All preprocessing is wrapped inside each model's `sklearn.pipeline.Pipeline`
  so that every transformer is strictly fit inside each CV training fold.
- Strictly leak-free expanding-window time-ordered cross-validation
  (`make_time_ordered_folds`) with maturity embargoing:
  `train_df.loc[train_idx, resolved_col].max() < cutoff <= train_df.loc[val_idx, time_col].min()`.

NEVER load or score the held-out test set from this module.
"""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline

RANDOM_STATE: int = 42
DEFAULT_TARGET_COL: str = "actual_completion_duration_days"
DEFAULT_TIME_COL: str = "prediction_at"
DEFAULT_RESOLVED_COL: str = "resolved_at"

PreprocessorFactory = Callable[[], Any]
ModelBuilder = Callable[[], Pipeline]
MetricFn = Callable[[np.ndarray, np.ndarray], dict[str, float]]


class DenseTransformer(BaseEstimator, TransformerMixin):
    """Stateless, picklable transformer that converts sparse matrices to dense arrays.

    Required before dense-only estimators such as `HistGradientBoostingRegressor`
    when upstream preprocessing (e.g., TF-IDF or one-hot encoding) returns a
    `scipy.sparse` matrix.
    """

    def fit(self, X: Any, y: Any = None) -> "DenseTransformer":
        return self

    def transform(self, X: Any) -> np.ndarray:
        if sparse.issparse(X):
            return X.toarray()
        return np.asarray(X)


def _as_preprocessor_factory(
    preprocessor_factory: PreprocessorFactory | BaseEstimator,
) -> PreprocessorFactory:
    """Normalize a factory callable or unfitted sklearn transformer into a factory."""
    if callable(preprocessor_factory):
        return preprocessor_factory
    if isinstance(preprocessor_factory, BaseEstimator):
        return lambda: clone(preprocessor_factory)
    raise TypeError(
        "preprocessor_factory must be a zero-argument callable returning an "
        "unfitted transformer or an sklearn BaseEstimator instance."
    )


def build_model_pipeline(
    preprocessor_factory: PreprocessorFactory | BaseEstimator,
    estimator: BaseEstimator,
    *,
    requires_dense: bool = False,
) -> Pipeline:
    """Wrap a fresh unfitted preprocessor and estimator in one sklearn Pipeline."""
    factory = _as_preprocessor_factory(preprocessor_factory)
    steps: list[tuple[str, Any]] = [("preprocessor", factory())]
    if requires_dense:
        steps.append(("to_dense", DenseTransformer()))
    steps.append(("model", clone(estimator)))
    return Pipeline(steps=steps)


def get_candidate_models(
    preprocessor_factory: PreprocessorFactory | BaseEstimator,
    random_state: int = RANDOM_STATE,
) -> dict[str, ModelBuilder]:
    """Return a registry of naive baselines and candidate regression model builders.

    Each registry value is a zero-argument callable `() -> Pipeline` that builds
    a brand-new unfitted `sklearn.pipeline.Pipeline` wrapping a fresh unfitted
    preprocessor from `preprocessor_factory`. This guarantees zero leakage across
    CV folds.

    Included models:
    - `baseline_median`: Constant training median predictor (optimal under MAE).
    - `baseline_mean`: Constant training mean predictor (optimal under RMSE).
    - `ridge`: L2-regularized linear model (`alpha=10.0`).
    - `ridge_log`: L2-regularized linear model on `log1p(target)` for right-skew.
    - `random_forest`: Bagged trees capturing non-linearities and interactions.
    - `hist_gbm`: Histogram-based gradient boosting (squared error loss).
    - `hist_gbm_mae`: Histogram-based gradient boosting (absolute error / MAE loss).
    """
    factory = _as_preprocessor_factory(preprocessor_factory)

    return {
        "baseline_median": lambda: build_model_pipeline(
            factory,
            DummyRegressor(strategy="median"),
        ),
        "baseline_mean": lambda: build_model_pipeline(
            factory,
            DummyRegressor(strategy="mean"),
        ),
        "ridge": lambda: build_model_pipeline(
            factory,
            Ridge(alpha=10.0, random_state=random_state),
        ),
        "ridge_log": lambda: build_model_pipeline(
            factory,
            TransformedTargetRegressor(
                regressor=Ridge(alpha=10.0, random_state=random_state),
                func=np.log1p,
                inverse_func=np.expm1,
            ),
        ),
        "random_forest": lambda: build_model_pipeline(
            factory,
            RandomForestRegressor(
                n_estimators=200,
                min_samples_leaf=5,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        "hist_gbm": lambda: build_model_pipeline(
            factory,
            HistGradientBoostingRegressor(
                loss="squared_error",
                max_iter=200,
                learning_rate=0.05,
                max_leaf_nodes=15,
                min_samples_leaf=20,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=random_state,
            ),
            requires_dense=True,
        ),
        "hist_gbm_mae": lambda: build_model_pipeline(
            factory,
            HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=200,
                learning_rate=0.05,
                max_leaf_nodes=15,
                min_samples_leaf=20,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=random_state,
            ),
            requires_dense=True,
        ),
    }


def _parse_utc_datetime(series: pd.Series) -> pd.Series:
    """Parse datetime or mixed ISO-8601 string series cleanly to UTC."""
    try:
        return pd.to_datetime(series, utc=True, format="ISO8601", errors="raise")
    except (TypeError, ValueError):
        return pd.to_datetime(series, utc=True, errors="raise")


def _coerce_datetime_pair(
    time_series: pd.Series,
    resolved_series: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Ensure prediction and resolution timestamp series share comparable dtypes."""
    is_time_dt = pd.api.types.is_datetime64_any_dtype(time_series)
    is_res_dt = pd.api.types.is_datetime64_any_dtype(resolved_series)

    if is_time_dt and is_res_dt:
        time_tz = getattr(time_series.dt, "tz", None)
        res_tz = getattr(resolved_series.dt, "tz", None)
        if time_tz is None and res_tz is None:
            return time_series, resolved_series
        return _parse_utc_datetime(time_series), _parse_utc_datetime(resolved_series)

    time_dt = _parse_utc_datetime(time_series)
    resolved_dt = _parse_utc_datetime(resolved_series)
    return time_dt, resolved_dt


def make_time_ordered_folds(
    train_df: pd.DataFrame,
    n_splits: int = 5,
    time_col: str = DEFAULT_TIME_COL,
    resolved_col: str = DEFAULT_RESOLVED_COL,
    min_train_size: int = 150,
) -> list[tuple[np.ndarray, np.ndarray, pd.Timestamp]]:
    """Build strictly leak-free expanding-window temporal folds with maturity embargo.

    For each fold `(train_idx, val_idx, cutoff)`:
    - `train_idx` and `val_idx` are index labels from `train_df.index` (usable
      directly with `train_df.loc[train_idx]` and `train_df.loc[val_idx]`).
    - Validation rows have `prediction_at` inside the fold's chronological window
      `[cutoff, next_cutoff)` (or `[cutoff, +inf)` for the final fold).
    - Training rows include ONLY tasks that were BOTH created before `cutoff` AND
      already resolved strictly before `cutoff` (`resolved_at < cutoff`),
      preventing temporal target leakage from still-open tasks.
    - Ties on `prediction_at` are never split across fold boundaries.

    Raises
    ------
    ValueError
        If required columns are missing, index labels are non-unique, timestamps
        contain NaT, or there are insufficient mature rows / distinct timestamps
        to construct `n_splits` valid folds.
    """
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}.")
    if min_train_size < 1:
        raise ValueError(f"min_train_size must be >= 1, got {min_train_size}.")
    if not train_df.index.is_unique:
        raise ValueError("train_df.index must contain unique index labels.")
    for col in (time_col, resolved_col):
        if col not in train_df.columns:
            raise ValueError(f"Required column '{col}' not found in train_df.")

    time_dt, resolved_dt = _coerce_datetime_pair(
        train_df[time_col], train_df[resolved_col]
    )
    if time_dt.isna().any() or resolved_dt.isna().any():
        raise ValueError(
            f"Columns '{time_col}' and '{resolved_col}' must not contain NaT values."
        )

    # Sort chronologically by prediction timestamp (stable sort for determinism)
    order = np.argsort(time_dt.to_numpy(), kind="mergesort")
    sorted_time = time_dt.iloc[order]
    resolved_sorted_vals = np.sort(resolved_dt.to_numpy())

    # Group by unique prediction timestamps so tied timestamps stay together
    unique_ts, counts = np.unique(sorted_time.to_numpy(), return_counts=True)

    # Find earliest unique timestamp cutoff_0 with at least min_train_size
    # strictly resolved prior tasks (resolved_at < cutoff_0 AND prediction_at < cutoff_0)
    first_feasible_ts_pos: int | None = None
    # Fast lower bound using resolved_at alone, then verify exact joint condition
    if len(resolved_sorted_vals) < min_train_size:
        raise ValueError(
            f"train_df has only {len(train_df)} rows, fewer than min_train_size={min_train_size}."
        )
    min_resolved_threshold = resolved_sorted_vals[min_train_size - 1]
    start_candidate = int(np.searchsorted(unique_ts, min_resolved_threshold, side="right"))

    for pos in range(start_candidate, len(unique_ts)):
        cand_cutoff = pd.Timestamp(unique_ts[pos])
        if time_dt.dt.tz is not None and cand_cutoff.tzinfo is None:
            cand_cutoff = cand_cutoff.tz_localize(time_dt.dt.tz)
        n_mature = int(((resolved_dt < cand_cutoff) & (time_dt < cand_cutoff)).sum())
        if n_mature >= min_train_size:
            first_feasible_ts_pos = pos
            break

    if first_feasible_ts_pos is None:
        max_ts = time_dt.max()
        max_mature = int(((resolved_dt < max_ts) & (time_dt < max_ts)).sum())
        raise ValueError(
            f"Cannot satisfy min_train_size={min_train_size}: at most {max_mature} "
            f"tasks are resolved strictly before the latest '{time_col}' ({max_ts})."
        )

    cand_ts = unique_ts[first_feasible_ts_pos:]
    cand_counts = counts[first_feasible_ts_pos:]

    if len(cand_ts) < n_splits:
        raise ValueError(
            f"Not enough distinct '{time_col}' timestamps after initial cutoff "
            f"({len(cand_ts)} < n_splits={n_splits})."
        )

    # Partition candidate timestamps into n_splits balanced chronological blocks
    cum_counts = np.cumsum(cand_counts)
    total_val = int(cum_counts[-1])
    split_positions: list[int] = [0]
    for k in range(1, n_splits):
        target_count = k * total_val / n_splits
        raw_pos = int(np.searchsorted(cum_counts, target_count, side="left"))
        min_pos = split_positions[-1] + 1
        max_pos = len(cand_ts) - (n_splits - k)
        chosen_pos = max(min_pos, min(raw_pos, max_pos))
        split_positions.append(chosen_pos)

    tz = getattr(time_dt.dt, "tz", None)
    cutoffs: list[pd.Timestamp] = []
    for pos in split_positions:
        ts = pd.Timestamp(cand_ts[pos])
        if tz is not None and ts.tzinfo is None:
            ts = ts.tz_localize(tz)
        cutoffs.append(ts)

    folds: list[tuple[np.ndarray, np.ndarray, pd.Timestamp]] = []
    prev_val_max: pd.Timestamp | None = None

    for fold_idx, cutoff in enumerate(cutoffs):
        next_cutoff = cutoffs[fold_idx + 1] if fold_idx + 1 < n_splits else None

        train_mask = (resolved_dt < cutoff) & (time_dt < cutoff)
        if next_cutoff is not None:
            val_mask = (time_dt >= cutoff) & (time_dt < next_cutoff)
        else:
            val_mask = time_dt >= cutoff

        train_idx = train_df.index[train_mask].to_numpy()
        val_idx = train_df.index[val_mask].to_numpy()

        # Hard leakage and integrity assertions
        assert len(train_idx) >= min_train_size, (
            f"Fold {fold_idx}: len(train_idx)={len(train_idx)} < min_train_size={min_train_size}"
        )
        assert len(val_idx) > 0, f"Fold {fold_idx}: empty validation fold"
        assert len(set(train_idx).intersection(set(val_idx))) == 0, (
            f"Fold {fold_idx}: overlap between train_idx and val_idx"
        )
        assert resolved_dt.loc[train_idx].max() < cutoff, (
            f"Fold {fold_idx}: temporal target leakage! "
            f"train resolved_at max ({resolved_dt.loc[train_idx].max()}) >= cutoff ({cutoff})"
        )
        assert time_dt.loc[train_idx].max() < cutoff, (
            f"Fold {fold_idx}: train prediction_at max >= cutoff ({cutoff})"
        )
        assert cutoff <= time_dt.loc[val_idx].min(), (
            f"Fold {fold_idx}: val prediction_at min ({time_dt.loc[val_idx].min()}) < cutoff ({cutoff})"
        )
        if prev_val_max is not None:
            assert prev_val_max < cutoff, (
                f"Fold {fold_idx}: validation windows overlap ({prev_val_max} >= {cutoff})"
            )
        prev_val_max = time_dt.loc[val_idx].max()

        folds.append((train_idx, val_idx, cutoff))

    return folds


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute core regression metrics (MAE, RMSE, MedAE, R2).

    Compatible with `ml_pipeline/metrics.py` key naming (`mae`, `rmse`, `medae`, `r2`).
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    return {
        "mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        "rmse": float(root_mean_squared_error(y_true_arr, y_pred_arr)),
        "medae": float(median_absolute_error(y_true_arr, y_pred_arr)),
        "r2": float(r2_score(y_true_arr, y_pred_arr)),
    }


def _clip_predictions(
    y_pred: np.ndarray,
    clip_bounds: tuple[float | None, float | None] | None,
) -> np.ndarray:
    """Apply optional transparent prediction clipping (default: non-negative >= 0.0)."""
    arr = np.asarray(y_pred, dtype=float)
    if clip_bounds is None:
        return arr
    low, high = clip_bounds
    if low is None and high is None:
        return arr
    return np.clip(arr, low, high)


def _instantiate_model(
    builder_or_estimator: Any,
    preprocessor_factory: PreprocessorFactory,
) -> BaseEstimator:
    """Create a brand-new unfitted estimator/pipeline for a CV fold."""
    if callable(builder_or_estimator):
        sig = inspect.signature(builder_or_estimator)
        required_params = [
            p
            for p in sig.parameters.values()
            if p.default is inspect.Parameter.empty
            and p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        if len(required_params) == 0:
            return builder_or_estimator()
        if len(required_params) == 1:
            return builder_or_estimator(preprocessor_factory())
        raise ValueError(
            f"Unsupported model builder signature with {len(required_params)} required args."
        )
    if isinstance(builder_or_estimator, BaseEstimator):
        return clone(builder_or_estimator)
    raise TypeError(
        "Each entry in model_builders must be a callable returning an unfitted "
        "estimator/Pipeline or an sklearn BaseEstimator instance."
    )


def run_time_ordered_cv(
    train_df: pd.DataFrame,
    X_builder: Callable[[pd.DataFrame], pd.DataFrame] | None,
    preprocessor_factory: PreprocessorFactory | BaseEstimator,
    model_builders: Mapping[str, Any] | None = None,
    target_col: str = DEFAULT_TARGET_COL,
    n_splits: int = 5,
    *,
    time_col: str = DEFAULT_TIME_COL,
    resolved_col: str = DEFAULT_RESOLVED_COL,
    min_train_size: int = 150,
    clip_bounds: tuple[float | None, float | None] | None = (0.0, None),
    metric_fn: MetricFn | None = None,
    random_state: int = RANDOM_STATE,
    folds: list[tuple[np.ndarray, np.ndarray, pd.Timestamp]] | None = None,
) -> dict[str, Any]:
    """Evaluate models with strictly leak-free expanding-window time-ordered CV.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training partition ONLY (never include held-out test rows).
    X_builder : callable or None
        Function mapping a fold slice `df -> X_df` of prediction-time features.
        Called separately on each fold's train slice and val slice. If None,
        passes `df.drop(columns=[target_col], errors="ignore")` directly.
    preprocessor_factory : callable or BaseEstimator
        Factory returning a fresh unfitted sklearn transformer/ColumnTransformer.
    model_builders : mapping of {model_name: builder_or_estimator} or None
        Candidate models to evaluate. Defaults to `get_candidate_models(...)`.
    target_col : str
        Name of the continuous target column.
    n_splits : int
        Number of chronological expanding-window validation folds.
    time_col : str
        Prediction-time timestamp column.
    resolved_col : str
        Completion/resolution timestamp column used for maturity embargoing.
    min_train_size : int
        Minimum number of mature training tasks required in the earliest fold.
    clip_bounds : tuple[float | None, float | None] or None
        Bounds for transparent post-prediction clipping. Default `(0.0, None)`
        enforces non-negative predicted durations without artificially capping
        long tasks.
    metric_fn : callable or None
        Optional custom `(y_true, y_pred) -> dict[str, float]` metric function
        (e.g., from `ml_pipeline/metrics.py`). Defaults to `compute_regression_metrics`.
    random_state : int
        Fixed random seed used if default `get_candidate_models` is invoked.
    folds : list or None
        Optional pre-computed folds from `make_time_ordered_folds`.

    Returns
    -------
    dict[str, Any]
        Dictionary containing:
        - `summary`: DataFrame of per-model mean/std across folds (sorted by `mae_mean`).
        - `fold_scores`: DataFrame with one row per `(model, fold)`.
        - `folds_meta`: DataFrame auditing exact fold sizes, cutoffs, and date ranges.
        - `oof_predictions`: Dict mapping `model_name -> DataFrame[index, fold, y_true, y_pred]`.
        - `clip_bounds`: Clipping bounds used.
        - `n_splits`: Number of folds evaluated.
    """
    if target_col not in train_df.columns:
        raise ValueError(f"Target column '{target_col}' not found in train_df.")
    if train_df[target_col].isna().any():
        raise ValueError(f"Target column '{target_col}' must not contain NaN values.")

    factory = _as_preprocessor_factory(preprocessor_factory)
    builders = (
        dict(model_builders)
        if model_builders is not None
        else get_candidate_models(factory, random_state=random_state)
    )
    if not builders:
        raise ValueError("model_builders must contain at least one model.")

    score_fn = metric_fn if metric_fn is not None else compute_regression_metrics
    cv_folds = (
        folds
        if folds is not None
        else make_time_ordered_folds(
            train_df,
            n_splits=n_splits,
            time_col=time_col,
            resolved_col=resolved_col,
            min_train_size=min_train_size,
        )
    )

    time_dt, resolved_dt = _coerce_datetime_pair(
        train_df[time_col], train_df[resolved_col]
    )

    fold_rows: list[dict[str, Any]] = []
    folds_meta_rows: list[dict[str, Any]] = []
    oof_records: dict[str, list[pd.DataFrame]] = {name: [] for name in builders}
    metric_keys: list[str] = []

    for fold_idx, (train_idx, val_idx, cutoff) in enumerate(cv_folds):
        train_slice = train_df.loc[train_idx]
        val_slice = train_df.loc[val_idx]

        # Audit embargo count (tasks created before cutoff but not yet resolved)
        n_embargoed = int(((time_dt < cutoff) & (resolved_dt >= cutoff)).sum())
        folds_meta_rows.append(
            {
                "fold": fold_idx,
                "cutoff": cutoff,
                "n_train": int(len(train_idx)),
                "n_embargoed": n_embargoed,
                "n_val": int(len(val_idx)),
                "train_resolved_max": resolved_dt.loc[train_idx].max(),
                "val_time_min": time_dt.loc[val_idx].min(),
                "val_time_max": time_dt.loc[val_idx].max(),
            }
        )

        # Build features separately inside each fold
        if X_builder is not None:
            X_train = X_builder(train_slice)
            X_val = X_builder(val_slice)
        else:
            X_train = train_slice.drop(columns=[target_col], errors="ignore")
            X_val = val_slice.drop(columns=[target_col], errors="ignore")

        y_train = train_slice[target_col].to_numpy(dtype=float)
        y_val = val_slice[target_col].to_numpy(dtype=float)

        for model_name, builder in builders.items():
            model = _instantiate_model(builder, factory)

            t0 = time.perf_counter()
            model.fit(X_train, y_train)
            y_pred_raw = model.predict(X_val)
            fit_predict_sec = time.perf_counter() - t0

            y_pred = _clip_predictions(y_pred_raw, clip_bounds)
            scores = score_fn(y_val, y_pred)

            if not metric_keys:
                metric_keys = list(scores.keys())

            row: dict[str, Any] = {
                "model": model_name,
                "fold": fold_idx,
                "cutoff": cutoff,
                "n_train": int(len(train_idx)),
                "n_val": int(len(val_idx)),
                "fit_time_sec": float(fit_predict_sec),
            }
            row.update({k: float(v) for k, v in scores.items()})
            fold_rows.append(row)

            oof_records[model_name].append(
                pd.DataFrame(
                    {
                        "row_index": val_idx,
                        "fold": fold_idx,
                        "y_true": y_val,
                        "y_pred": y_pred,
                    }
                )
            )

    fold_scores_df = pd.DataFrame(fold_rows)
    folds_meta_df = pd.DataFrame(folds_meta_rows)
    oof_predictions = {
        name: pd.concat(parts, ignore_index=True) for name, parts in oof_records.items()
    }

    # Aggregate mean and sample std across folds
    summary_rows: list[dict[str, Any]] = []
    median_baseline_maes: pd.Series | None = None
    if "baseline_median" in builders and "mae" in metric_keys:
        median_baseline_maes = (
            fold_scores_df.loc[fold_scores_df["model"] == "baseline_median"]
            .set_index("fold")["mae"]
        )

    for model_name in builders:
        sub = fold_scores_df.loc[fold_scores_df["model"] == model_name]
        ddof = 1 if len(sub) > 1 else 0
        srow: dict[str, Any] = {
            "model": model_name,
            "n_folds": int(len(sub)),
            "fit_time_mean_sec": float(sub["fit_time_sec"].mean()),
        }
        for key in metric_keys:
            srow[f"{key}_mean"] = float(sub[key].mean())
            srow[f"{key}_std"] = float(sub[key].std(ddof=ddof))

        if median_baseline_maes is not None:
            model_maes = sub.set_index("fold")["mae"]
            diffs = median_baseline_maes - model_maes  # positive = better than median baseline
            base_mean = float(median_baseline_maes.mean())
            srow["mae_gain_vs_median"] = float(diffs.mean())
            srow["mae_pct_gain_vs_median"] = (
                float(100.0 * diffs.mean() / base_mean) if base_mean > 0 else 0.0
            )
            srow["folds_beating_median"] = int((diffs > 0).sum())

        summary_rows.append(srow)

    summary_df = pd.DataFrame(summary_rows)
    if "mae_mean" in summary_df.columns:
        summary_df = summary_df.sort_values("mae_mean", ascending=True).reset_index(
            drop=True
        )

    return {
        "summary": summary_df,
        "fold_scores": fold_scores_df,
        "folds_meta": folds_meta_df,
        "oof_predictions": oof_predictions,
        "clip_bounds": clip_bounds,
        "n_splits": len(cv_folds),
    }


_ESTIMATOR_REGISTRY: dict[str, type[BaseEstimator]] = {
    "DummyRegressor": DummyRegressor,
    "Ridge": Ridge,
    "RandomForestRegressor": RandomForestRegressor,
    "HistGradientBoostingRegressor": HistGradientBoostingRegressor,
}


def load_frozen_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load `frozen_config.json` from the repository root (or explicit path)."""
    if path is None:
        cfg_path = Path(__file__).resolve().parent.parent / "frozen_config.json"
    else:
        cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Frozen config not found at: {cfg_path}")
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def build_features_from_config(
    df: pd.DataFrame,
    config: Mapping[str, Any],
) -> pd.DataFrame:
    """Build prediction-time feature DataFrame matching `frozen_config.json`."""
    from ml_pipeline.data_pipeline import build_feature_set

    feature_set = str(config["feature_set"])
    X = build_feature_set(df, feature_set=feature_set)
    expected_cols = config.get("feature_columns")
    if expected_cols is not None:
        expected_list = list(expected_cols)
        if list(X.columns) != expected_list:
            missing = [c for c in expected_list if c not in X.columns]
            if missing:
                raise ValueError(
                    f"Built features for '{feature_set}' are missing columns: {missing}"
                )
            X = X[expected_list].copy()
    return X


def build_preprocessor_from_config(config: Mapping[str, Any]) -> Any:
    """Instantiate an unfitted `ColumnTransformer` matching `frozen_config.json`."""
    from ml_pipeline.data_pipeline import make_preprocessor

    pre_cfg = dict(config.get("preprocessing", {}))
    feature_set = str(pre_cfg.pop("feature_set", config["feature_set"]))

    # Convert JSON lists back to tuples expected by sklearn / data_pipeline
    if "tfidf_ngram_range" in pre_cfg and pre_cfg["tfidf_ngram_range"] is not None:
        pre_cfg["tfidf_ngram_range"] = tuple(pre_cfg["tfidf_ngram_range"])
    if "cap_percentiles" in pre_cfg and pre_cfg["cap_percentiles"] is not None:
        pre_cfg["cap_percentiles"] = tuple(pre_cfg["cap_percentiles"])
    if "cap_exclude" in pre_cfg and pre_cfg["cap_exclude"] is not None:
        pre_cfg["cap_exclude"] = tuple(pre_cfg["cap_exclude"])

    return make_preprocessor(feature_set=feature_set, **pre_cfg)


def build_pipeline_from_config(config: Mapping[str, Any]) -> Pipeline:
    """Reconstruct the exact unfitted sklearn Pipeline specified in `frozen_config.json`.

    Shared single source of truth for Stage 3 verification, Stage 4 single-shot
    test evaluation (`eval-member`), and Stage 5 model serialization (`model-member`).
    """
    model_cfg = config["model"]
    est_class_name = str(model_cfg["estimator_class"])
    if est_class_name not in _ESTIMATOR_REGISTRY:
        raise ValueError(
            f"Unsupported estimator_class '{est_class_name}'. "
            f"Supported: {sorted(_ESTIMATOR_REGISTRY.keys())}"
        )

    hyperparams = dict(model_cfg.get("hyperparameters", {}))
    base_estimator = _ESTIMATOR_REGISTRY[est_class_name](**hyperparams)

    target_transform = model_cfg.get("target_transform")
    if target_transform is None:
        estimator: BaseEstimator = base_estimator
    elif target_transform == "log1p_expm1":
        estimator = TransformedTargetRegressor(
            regressor=base_estimator,
            func=np.log1p,
            inverse_func=np.expm1,
        )
    else:
        raise ValueError(f"Unsupported target_transform: '{target_transform}'")

    requires_dense = bool(
        model_cfg.get(
            "requires_dense",
            est_class_name == "HistGradientBoostingRegressor",
        )
    )
    return build_model_pipeline(
        lambda: build_preprocessor_from_config(config),
        estimator,
        requires_dense=requires_dense,
    )


REQUIRED_RAW_PREDICTION_COLUMNS: tuple[str, ...] = (
    "project_id",
    "task_type_standard",
    "assignee_id",
    "priority_value",
    "created_at",
    "prediction_at",
    "title_clean",
    "description_clean",
)


class FeatureBuilderTransformer(BaseEstimator, TransformerMixin):
    """Stateless, picklable transformer mapping raw task rows to model features.

    Wraps `ml_pipeline.data_pipeline.build_feature_set` so a single serialized
    sklearn `Pipeline` accepts raw prediction-time task columns directly via
    `pipeline.predict(raw_df)`.
    """

    def __init__(
        self,
        feature_set: str = "base",
        feature_columns: tuple[str, ...] | None = None,
    ) -> None:
        self.feature_set = feature_set
        self.feature_columns = feature_columns

    def fit(self, X: Any, y: Any = None) -> "FeatureBuilderTransformer":
        return self

    def transform(self, X: Any) -> pd.DataFrame:
        from ml_pipeline.data_pipeline import build_feature_set

        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        missing = [c for c in REQUIRED_RAW_PREDICTION_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(
                f"Input DataFrame is missing required raw prediction-time columns: {missing}"
            )
        X_feat = build_feature_set(df, feature_set=self.feature_set)
        if self.feature_columns is not None:
            expected = list(self.feature_columns)
            if list(X_feat.columns) != expected:
                missing_feat = [c for c in expected if c not in X_feat.columns]
                if missing_feat:
                    raise ValueError(
                        f"Constructed feature matrix missing expected columns: {missing_feat}"
                    )
                X_feat = X_feat[expected].copy()
        return X_feat


def build_end_to_end_pipeline_from_config(config: Mapping[str, Any]) -> Pipeline:
    """Build an unfitted end-to-end Pipeline accepting raw prediction-time task rows.

    Chains `FeatureBuilderTransformer` directly before the exact `Pipeline`
    returned by `build_pipeline_from_config(config)`, ensuring bit-for-bit
    identical preprocessing and predictions while supporting `pipeline.predict(raw_df)`.
    """
    inner_pipe = build_pipeline_from_config(config)
    expected_cols = (
        tuple(config["feature_columns"])
        if config.get("feature_columns") is not None
        else None
    )
    feature_step = (
        "feature_builder",
        FeatureBuilderTransformer(
            feature_set=str(config["feature_set"]),
            feature_columns=expected_cols,
        ),
    )
    return Pipeline(steps=[feature_step, *inner_pipe.steps])


def clip_predictions_from_config(
    y_pred: np.ndarray,
    config: Mapping[str, Any],
) -> np.ndarray:
    """Apply the transparent `clip_bounds` stored in `frozen_config.json`."""
    raw_bounds = config.get("model", {}).get("clip_bounds")
    if raw_bounds is None:
        return np.asarray(y_pred, dtype=float)
    low, high = raw_bounds[0], raw_bounds[1]
    return _clip_predictions(y_pred, (low, high))


def run_synthetic_smoke_test(random_state: int = RANDOM_STATE) -> dict[str, Any]:
    """Run an end-to-end smoke test on purely synthetic data (zero real data touched).

    Verifies:
    - Sparse + dense mixed preprocessing (TF-IDF + OneHotEncoder + StandardScaler)
      fits cleanly inside every fold for all candidate models including `hist_gbm`
      and `hist_gbm_mae`.
    - `make_time_ordered_folds` enforces strict maturity embargoing even with
      non-default DataFrame index labels and tied timestamps.
    - Reproducibility across repeated runs with identical seed.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    rng = np.random.default_rng(random_state)
    n_rows = 600

    # Synthetic timestamps spanning 365 days, including intentional ties
    base_time = pd.Timestamp("2024-01-01T00:00:00Z")
    offsets_hours = np.sort(rng.integers(0, 365 * 24, size=n_rows))
    # Inject a few exact timestamp ties
    offsets_hours[10:14] = offsets_hours[10]
    offsets_hours[250:254] = offsets_hours[250]
    prediction_at = pd.to_datetime([base_time + pd.Timedelta(hours=int(h)) for h in offsets_hours])

    task_types = rng.choice(["Bug", "Story", "Task", "Improvement"], size=n_rows)
    priorities = rng.choice(["Low", "Medium", "High", "Critical"], size=n_rows)
    desc_missing = rng.binomial(1, 0.25, size=n_rows)
    desc_len = np.where(desc_missing == 1, 0.0, rng.uniform(20, 400, size=n_rows))

    vocab_fast = ["typo", "label", "css", "icon", "rename", "doc"]
    vocab_slow = ["refactor", "migration", "database", "security", "concurrency", "architecture"]
    is_complex = (task_types == "Story").astype(int) + (priorities == "Critical").astype(int)

    texts = []
    durations = []
    for i in range(n_rows):
        if is_complex[i] >= 1:
            words = rng.choice(vocab_slow, size=3, replace=True)
            base_dur = 3.5 + 1.5 * is_complex[i]
        else:
            words = rng.choice(vocab_fast, size=3, replace=True)
            base_dur = 0.8
        title = f"Title: {' '.join(words)} task {i % 17}"
        desc = "" if desc_missing[i] else f" Description: details about {words[0]} module"
        texts.append(title + desc)
        # Right-skewed synthetic duration clipped to [0.05, 10.0]
        dur = float(np.clip(rng.gamma(shape=2.0, scale=base_dur / 2.0), 0.05, 10.0))
        durations.append(dur)

    durations_arr = np.array(durations, dtype=float)
    resolved_at = pd.to_datetime(
        [t + pd.Timedelta(days=float(d)) for t, d in zip(prediction_at, durations_arr)]
    )

    # Use non-contiguous custom index to verify .loc index-label handling
    custom_index = np.arange(1000, 1000 + n_rows * 2, 2)
    synth_df = pd.DataFrame(
        {
            "prediction_at": prediction_at,
            "resolved_at": resolved_at,
            "task_type": task_types,
            "priority": priorities,
            "description_missing": desc_missing.astype(float),
            "description_length": desc_len,
            "text": texts,
            DEFAULT_TARGET_COL: durations_arr,
        },
        index=custom_index,
    )

    feature_cols = [
        "task_type",
        "priority",
        "description_missing",
        "description_length",
        "text",
    ]

    def X_builder(df: pd.DataFrame) -> pd.DataFrame:
        return df[feature_cols].copy()

    def preprocessor_factory() -> ColumnTransformer:
        return ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    ["description_missing", "description_length"],
                ),
                (
                    "cat",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("ohe", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    ["task_type", "priority"],
                ),
                (
                    "txt",
                    TfidfVectorizer(max_features=100, ngram_range=(1, 2)),
                    "text",
                ),
            ],
            remainder="drop",
        )

    models = get_candidate_models(preprocessor_factory, random_state=random_state)
    results = run_time_ordered_cv(
        train_df=synth_df,
        X_builder=X_builder,
        preprocessor_factory=preprocessor_factory,
        model_builders=models,
        target_col=DEFAULT_TARGET_COL,
        n_splits=5,
        min_train_size=150,
        clip_bounds=(0.0, 10.0),
        random_state=random_state,
    )

    # Verify strict determinism on a second run for ridge + hist_gbm_mae
    rerun = run_time_ordered_cv(
        train_df=synth_df,
        X_builder=X_builder,
        preprocessor_factory=preprocessor_factory,
        model_builders={k: models[k] for k in ("ridge", "hist_gbm_mae")},
        target_col=DEFAULT_TARGET_COL,
        n_splits=5,
        min_train_size=150,
        clip_bounds=(0.0, 10.0),
        random_state=random_state,
    )
    for model_name in ("ridge", "hist_gbm_mae"):
        m1 = results["summary"].loc[results["summary"]["model"] == model_name, "mae_mean"].iloc[0]
        m2 = rerun["summary"].loc[rerun["summary"]["model"] == model_name, "mae_mean"].iloc[0]
        assert np.isclose(m1, m2, atol=1e-12), f"Non-deterministic MAE for {model_name}: {m1} vs {m2}"

    return results


if __name__ == "__main__":
    smoke = run_synthetic_smoke_test(random_state=RANDOM_STATE)
    print("=== Synthetic Smoke Test: Fold Audit ===")
    print(smoke["folds_meta"].to_string(index=False))
    print("\n=== Synthetic Smoke Test: CV Summary (sorted by MAE) ===")
    cols = [
        "model",
        "mae_mean",
        "mae_std",
        "rmse_mean",
        "medae_mean",
        "r2_mean",
        "mae_gain_vs_median",
        "folds_beating_median",
    ]
    print(smoke["summary"][cols].to_string(index=False))
