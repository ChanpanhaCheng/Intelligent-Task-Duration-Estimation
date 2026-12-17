"""Stage 5 — Export Frozen End-to-End Pipeline (`artifacts/final_model.joblib`).

Loads ONLY `train_mature` (`n = 1,005`) via `ml_pipeline.data_pipeline.load_train_data()`
and fits the exact model + preprocessing frozen in `frozen_config.json`.
Does NOT retune, modify `frozen_config.json`, or touch `val_mature`.

Saves a single self-contained `joblib` bundle at `artifacts/final_model.joblib`
containing:
- `pipeline`: fitted end-to-end sklearn `Pipeline`:
    1. `feature_builder` (`FeatureBuilderTransformer`) — accepts raw task columns
    2. `preprocessor` (`ColumnTransformer` with imputation, scaling, OHE, TF-IDF)
    3. `to_dense` (`DenseTransformer`)
    4. `model` (`HistGradientBoostingRegressor` with L1/MAE loss)
- Metadata: `frozen_config`, `clip_bounds`, `required_raw_columns`,
  `feature_columns`, `target`, `trained_on_partition`, `trained_on_n`,
  `sklearn_version`, `pandas_version`, `numpy_version`, `joblib_version`,
  `python_version`, `saved_at_utc`.

Usage:
    C:\\Users\\NAKSUU\\AppData\\Local\\Programs\\Python\\Python311\\python.exe ml_pipeline/export_model.py
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_pipeline.data_pipeline import TARGET, load_train_data
from ml_pipeline.models import (
    REQUIRED_RAW_PREDICTION_COLUMNS,
    build_end_to_end_pipeline_from_config,
    build_features_from_config,
    build_pipeline_from_config,
    clip_predictions_from_config,
    load_frozen_config,
)

ARTIFACTS_DIR = REPO_ROOT / "artifacts"
MODEL_ARTIFACT_PATH = ARTIFACTS_DIR / "final_model.joblib"


def export_final_model(
    config_path: Path | None = None,
    output_path: Path = MODEL_ARTIFACT_PATH,
) -> dict[str, Any]:
    # 1. Load frozen configuration (read-only; never modified)
    cfg = load_frozen_config(config_path)
    target_col = str(cfg.get("target", TARGET))

    # 2. Load STRICTLY train_mature (NEVER load or fit on val_mature)
    train_df = load_train_data()
    assert (train_df["cohort_partition"] == "train_mature").all(), (
        "Safety violation: non-train_mature rows detected in load_train_data()!"
    )
    y_train = train_df[target_col].to_numpy(dtype=float)
    print(f"Loaded train_mature ONLY: n = {len(train_df)} rows")

    # 3. Fit end-to-end Pipeline (feature_builder + preprocessor + to_dense + model)
    end_to_end_pipe = build_end_to_end_pipeline_from_config(cfg)
    end_to_end_pipe.fit(train_df, y_train)
    in_memory_preds = clip_predictions_from_config(
        end_to_end_pipe.predict(train_df), cfg
    )

    # 4. Fit reference direct Pipeline (exact Stage 4 run_test_evaluation.py path)
    X_train_direct = build_features_from_config(train_df, cfg)
    direct_pipe = build_pipeline_from_config(cfg)
    direct_pipe.fit(X_train_direct, y_train)
    direct_preds = clip_predictions_from_config(
        direct_pipe.predict(X_train_direct), cfg
    )

    max_diff_direct = float(np.max(np.abs(in_memory_preds - direct_preds)))
    assert np.allclose(in_memory_preds, direct_preds, atol=1e-12), (
        f"End-to-end pipeline differs from direct frozen pipeline: max_diff={max_diff_direct}"
    )
    print(
        f"Verified end-to-end Pipeline matches Stage 4 direct frozen Pipeline "
        f"(max |diff| = {max_diff_direct:.3e}, atol=1e-12)."
    )

    # 5. Package bundle and serialize with joblib
    bundle: dict[str, Any] = {
        "pipeline": end_to_end_pipe,
        "frozen_config": cfg,
        "clip_bounds": list(cfg["model"]["clip_bounds"]),
        "required_raw_columns": list(REQUIRED_RAW_PREDICTION_COLUMNS),
        "optional_precomputed_columns": [
            "days_created_to_prediction",
            "has_description",
        ],
        "feature_columns": list(cfg["feature_columns"]),
        "target": target_col,
        "trained_on_partition": "train_mature",
        "trained_on_n": int(len(train_df)),
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "joblib_version": joblib.__version__,
        "python_version": sys.version.split()[0],
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path, compress=3)
    size_bytes = output_path.stat().st_size
    print(
        f"Saved fitted model + preprocessing bundle to: {output_path} "
        f"({size_bytes:,} bytes / {size_bytes / 1024:.1f} KB)"
    )

    # 6. Round-trip joblib reload verification
    reloaded = joblib.load(output_path)
    reloaded_preds = clip_predictions_from_config(
        reloaded["pipeline"].predict(train_df), reloaded["frozen_config"]
    )
    max_diff_reload = float(np.max(np.abs(reloaded_preds - in_memory_preds)))
    assert np.allclose(reloaded_preds, in_memory_preds, atol=1e-12), (
        f"Reloaded bundle differs from in-memory pipeline: max_diff={max_diff_reload}"
    )

    # Also verify minimal 8-column raw input inference (production schema)
    raw_8col_sample = train_df[list(REQUIRED_RAW_PREDICTION_COLUMNS)].iloc[:25].copy()
    raw_8col_preds = clip_predictions_from_config(
        reloaded["pipeline"].predict(raw_8col_sample), reloaded["frozen_config"]
    )
    assert np.all(np.isfinite(raw_8col_preds)) and np.all(raw_8col_preds >= 0.0)
    max_diff_8col = float(np.max(np.abs(raw_8col_preds - reloaded_preds[:25])))
    print(
        f"Verified joblib round-trip reload (max |diff| = {max_diff_reload:.3e}, atol=1e-12) "
        f"and minimal 8-column raw inference (n=25, max |diff| = {max_diff_8col:.3e})."
    )
    print(f"Pipeline steps: {[name for name, _ in reloaded['pipeline'].steps]}")
    return {
        "output_path": str(output_path),
        "size_bytes": size_bytes,
        "trained_on_n": int(len(train_df)),
        "max_diff_direct": max_diff_direct,
        "max_diff_reload": max_diff_reload,
        "max_diff_8col": max_diff_8col,
        "pipeline_steps": [name for name, _ in reloaded["pipeline"].steps],
    }


if __name__ == "__main__":
    export_final_model()
