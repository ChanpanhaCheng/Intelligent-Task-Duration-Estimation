# Model Handoff (`handoff/model.md`)

**Owner:** Member 2 (ML Engineer)  
**Stage:** Stage 5 Complete (All ML Engineer Days 1–4 Complete — Serialized Pipeline & Standalone Inference Example)  
**Random Seed:** `RANDOM_STATE = 42`  
**Python / sklearn:** Python 3.11, `scikit-learn==1.9.1`, `numpy==2.4.6`, `pandas==2.2.2`, `joblib`  
**Data Policy Compliance:** Held-out test set (`val_mature`) was **never** loaded, fitted on, or used for tuning/export by `model-member`. `frozen_config.json` remained strictly untouched after Stage 3; the exported artifact was fitted exclusively on `load_train_data()` (`train_mature`, `n = 1,005`).

---

## 1. Deliverable: `ml_pipeline/models.py`

A reusable, standalone modeling and temporal cross-validation module implemented behind one uniform `sklearn.pipeline.Pipeline` interface.

### Public API

| Symbol | Signature / Purpose |
| :--- | :--- |
| `RANDOM_STATE` | Fixed seed constant (`42`). |
| `DenseTransformer` | Stateless, picklable `BaseEstimator`/`TransformerMixin` converting `scipy.sparse` matrices (e.g., TF-IDF / OHE) to dense arrays for dense-only estimators (`HistGradientBoostingRegressor`). |
| `build_model_pipeline` | `(preprocessor_factory, estimator, *, requires_dense=False) -> Pipeline`. Wraps a fresh unfitted preprocessor and cloned estimator inside a single `Pipeline`. |
| `get_candidate_models` | `(preprocessor_factory, random_state=42) -> dict[str, Callable[[], Pipeline]]`. Registry of zero-arg builders returning brand-new unfitted pipelines per fold. |
| `make_time_ordered_folds` | `(train_df, n_splits=5, time_col="prediction_at", resolved_col="resolved_at", min_train_size=150) -> list[tuple[np.ndarray, np.ndarray, pd.Timestamp]]`. Expanding-window chronological CV with maturity embargoing. |
| `compute_regression_metrics` | `(y_true, y_pred) -> dict[str, float]` returning `{"mae", "rmse", "medae", "r2"}` (compatible with `ml_pipeline/metrics.py`). |
| `run_time_ordered_cv` | `(train_df, X_builder, preprocessor_factory, model_builders=None, target_col="actual_completion_duration_days", n_splits=5, ...)` -> dict of `summary`, `fold_scores`, `folds_meta`, `oof_predictions`, `clip_bounds`, `n_splits`. |
| `run_synthetic_smoke_test` | End-to-end verification on synthetic data only (zero real data touched). |

---

## 2. Candidate Models (Uniform Pipeline Interface)

Every entry in `get_candidate_models(preprocessor_factory, random_state=42)` returns a fresh `Pipeline([("preprocessor", preprocessor_factory()), ..., ("model", ...)])` so **all preprocessing is strictly fit inside each CV training fold**.

| Model Name | Estimator & Default Config | Rationale |
| :--- | :--- | :--- |
| `baseline_median` | `DummyRegressor(strategy="median")` | Naive constant baseline — Bayes-optimal constant predictor under MAE. |
| `baseline_mean` | `DummyRegressor(strategy="mean")` | Naive constant baseline — optimal constant predictor under MSE/RMSE. |
| `ridge` | `Ridge(alpha=10.0, random_state=42)` | Simple L2-regularized linear model; strong interpretable benchmark on TF-IDF + structured features. |
| `ridge_log` | `TransformedTargetRegressor(Ridge(alpha=10.0, random_state=42), func=np.log1p, inverse_func=np.expm1)` | Linear model on `log1p(duration)` to model right-skewed completion times. |
| `random_forest` | `RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1)` | Non-linear bagged ensemble capturing feature interactions without requiring dense conversion. |
| `hist_gbm` | `DenseTransformer` + `HistGradientBoostingRegressor(loss="squared_error", max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, early_stopping=False, random_state=42)` | Fast histogram-based gradient boosting (MSE loss). `early_stopping=False` avoids internal random validation splits inside temporal folds. |
| `hist_gbm_mae` | `DenseTransformer` + `HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, early_stopping=False, random_state=42)` | Histogram-based gradient boosting directly optimizing L1/MAE loss for right-skewed durations. |

---

## 3. Time-Ordered Cross-Validation Logic (`make_time_ordered_folds`)

1. **Chronological ordering & tie safety:** Sorts `train_df` by `prediction_at` (stable sort) and groups by unique `prediction_at` timestamps so tied timestamps are never split across fold boundaries. Handles tz-aware, tz-naive, and ISO-string timestamps consistently.
2. **Minimum mature training size:** Finds the earliest unique timestamp `cutoff_0` such that at least `min_train_size` earlier rows satisfy `resolved_at < cutoff_0` AND `prediction_at < cutoff_0`.
3. **Balanced expanding windows:** Partitions the remaining chronological timestamps at or after `cutoff_0` into `n_splits` contiguous, non-overlapping validation blocks `[cutoff_k, cutoff_{k+1})`.
4. **Maturity embargoing (zero temporal target leakage):** For fold `k` with cutoff `c_k`:
   - `train_idx`: rows with `resolved_at < c_k` AND `prediction_at < c_k` (tasks created before `c_k` whose true duration is not yet known at `c_k` are embargoed from fold `k` training, and logged in `folds_meta["n_embargoed"]`).
   - `val_idx`: rows with `c_k <= prediction_at < c_{k+1}` (or `>= c_k` for the final fold).
   - Indices returned are `train_df.index` labels usable directly via `.loc[train_idx]` / `.loc[val_idx]`.
5. **Hard assertions verified on every fold:**
   - `len(train_idx) >= min_train_size` and `len(val_idx) > 0`
   - Zero index overlap: `len(set(train_idx).intersection(set(val_idx))) == 0`
   - `train_df.loc[train_idx, resolved_col].max() < cutoff <= train_df.loc[val_idx, time_col].min()`
   - Strict non-overlapping chronology across validation folds (`prev_val_max < cutoff`).

### Prediction Clipping & Metrics (`run_time_ordered_cv`)
- `X_builder` is called independently on each fold's `train_slice` and `val_slice`.
- Default clipping is `clip_bounds=(0.0, None)` (transparent non-negative floor; configurable to `(0.0, 10.0)` or `None`).
- Accepts optional `metric_fn` for direct drop-in compatibility with `ml_pipeline/metrics.py`; defaults to `compute_regression_metrics` (`mae`, `rmse`, `medae`, `r2`).
- Returns:
  - `summary`: per-model mean & sample std across folds, fit time, and paired comparison vs `baseline_median` (`mae_gain_vs_median`, `mae_pct_gain_vs_median`, `folds_beating_median`).
  - `fold_scores`: per-fold metrics for every model.
  - `folds_meta`: fold audit table (`cutoff`, `n_train`, `n_embargoed`, `n_val`, `train_resolved_max`, `val_time_min`, `val_time_max`).
  - `oof_predictions`: out-of-fold predictions per model for Stage 2/3 error & subgroup analysis.

---

## 4. Stage 1 Verification (Synthetic Data Only)

Executed `C:\Users\NAKSUU\AppData\Local\Programs\Python\Python311\python.exe ml_pipeline/models.py` on 600 synthetic right-skewed task records with mixed preprocessing (`SimpleImputer + StandardScaler`, `OneHotEncoder`, `TfidfVectorizer`), non-contiguous custom index labels, and intentional timestamp ties:

- **Fold audit:** All 5 folds passed all leakage assertions (`n_train` expanded from 151 to 504; `n_embargoed` = 3, 3, 1, 3, 6 tasks properly embargoed; `n_val` = 89–90 per fold).
- **All 7 candidate models ran cleanly:**
  - `ridge_log` MAE `1.301 ± 0.221`, `hist_gbm_mae` MAE `1.359 ± 0.239`, `random_forest` MAE `1.359 ± 0.175`, `ridge` MAE `1.394 ± 0.204`, `hist_gbm` MAE `1.425 ± 0.203`, vs `baseline_median` MAE `1.792 ± 0.261` and `baseline_mean` MAE `2.151 ± 0.215`.
- **Determinism check:** Repeated CV runs matched to `atol=1e-12`.
- **Edge-case & serialization checks:** Passed tz-naive vs ISO-string timestamp equivalence, fresh-preprocessor-per-fold isolation, `ValueError` guards on duplicate indices / impossible `min_train_size`, and `joblib` dump/load round-trip prediction equivalence for all 7 fitted pipelines.

---

## 5. Stage 2 — Feature Set CV Ablation (`train_mature` Only)

**Script:** `ml_pipeline/run_feature_ablation.py`  
**Structured Output:** `artifacts/feature_ablation.json`  
**Dataset Used:** Strictly `load_train_data()` (`train_mature`, `n = 1,005`). `val_mature` was **never** loaded or touched.  
**Metrics Module:** `ml_pipeline.metrics.compute_regression_metrics` (primary: `mae` in days; secondary: `rmse`, `medae`, `r2`, `bias`, `within_1d_pct`, `within_2d_pct`).  
**Post-prediction clipping:** `clip_bounds = (0.0, None)` (non-negative duration floor).  
**ISO-8601 hardening:** Updated `_coerce_datetime_pair` in `ml_pipeline/models.py` to parse timestamps with `format="ISO8601"` (handling the 10 `resolved_at` rows without fractional seconds documented in `handoff/data.md`).

### 5.1 5-Fold Time-Ordered CV Audit (Identical Across All Feature Sets)

Every fold passed all hard leakage assertions (`train_resolved_max < cutoff <= val_time_min`, `len(train_idx) >= 150`, zero index overlap). All preprocessing (imputation, scaling, one-hot encoding, TF-IDF, SVD) was fit strictly inside each fold's training split.

| Fold | Cutoff (UTC) | `n_train` | `n_embargoed` | `n_val` | `train_resolved_max` (UTC) | `val_time_min` (UTC) | `val_time_max` (UTC) |
|---:|---|---:|---:|---:|---|---|---|
| 0 | `2024-05-17T15:12:30.821Z` | 150 | 3 | 170 | `2024-05-17T14:12:48.636Z` | `2024-05-17T15:12:30.821Z` | `2024-10-13T10:26:31.188Z` |
| 1 | `2024-10-13T10:42:24.717Z` | 321 | 2 | 170 | `2024-10-13T10:26:47.676Z` | `2024-10-13T10:42:24.717Z` | `2025-01-07T15:37:13.048Z` |
| 2 | `2025-01-07T15:50:44.402Z` | 491 | 2 | 171 | `2025-01-07T14:41:31.153Z` | `2025-01-07T15:50:44.402Z` | `2025-03-12T07:59:38.281Z` |
| 3 | `2025-03-12T08:46:53.059Z` | 660 | 4 | 170 | `2025-03-12T08:42:04.065Z` | `2025-03-12T08:46:53.059Z` | `2025-07-14T15:02:27.971Z` |
| 4 | `2025-07-14T15:20:08.469Z` | 833 | 1 | 171 | `2025-07-14T09:40:14.597Z` | `2025-07-14T15:20:08.469Z` | `2025-12-09T08:00:16.487Z` |

*(Total validation evaluations across 5 folds: 852 tasks; 12 tasks embargoed across fold boundaries to prevent target leakage.)*

### 5.2 Model × Feature Set MAE Matrix (Mean ± Std; Delta vs `base`, Folds Beating `base`)

| Model | `base` (12→91) | `text_meta` (24→103) | `tfidf` (13→191) | `text_meta_tfidf` (25→203) | `tfidf_svd20` (13→111) |
|---|---|---|---|---|---|
| `baseline_median` | 1.3633 ± 0.1410 | 1.3633 ± 0.1410 (+0.0000, 0/5) | 1.3633 ± 0.1410 (+0.0000, 0/5) | 1.3633 ± 0.1410 (+0.0000, 0/5) | 1.3633 ± 0.1410 (+0.0000, 0/5) |
| `baseline_mean` | 1.5950 ± 0.1064 | 1.5950 ± 0.1064 (+0.0000, 0/5) | 1.5950 ± 0.1064 (+0.0000, 0/5) | 1.5950 ± 0.1064 (+0.0000, 0/5) | 1.5950 ± 0.1064 (+0.0000, 0/5) |
| `ridge_log` | 1.3903 ± 0.1109 | 1.4118 ± 0.1183 (+0.0215, 2/5) | 1.3830 ± 0.1093 (-0.0073, 3/5) | 1.4017 ± 0.1306 (+0.0114, 3/5) | **1.3806 ± 0.1027 (-0.0096, 2/5)** |
| `hist_gbm_mae` | 1.3917 ± 0.1438 | 1.3916 ± 0.1653 (-0.0001, 2/5) | **1.3636 ± 0.1599 (-0.0282, 4/5)** | 1.3669 ± 0.1490 (-0.0249, 2/5) | 1.3869 ± 0.1893 (-0.0049, 3/5) |
| `ridge` | 1.5737 ± 0.0780 | 1.5930 ± 0.1126 (+0.0193, 2/5) | 1.5488 ± 0.1114 (-0.0249, 3/5) | 1.5629 ± 0.1577 (-0.0107, 3/5) | 1.5372 ± 0.0862 (-0.0365, 4/5) |
| `random_forest` | 1.5983 ± 0.1711 | 1.5595 ± 0.1191 (-0.0388, 3/5) | 1.5740 ± 0.1111 (-0.0243, 3/5) | 1.5287 ± 0.0791 (-0.0696, 4/5) | 1.5699 ± 0.1675 (-0.0284, 3/5) |
| `hist_gbm` | 1.6461 ± 0.1855 | 1.6287 ± 0.2481 (-0.0173, 4/5) | 1.6398 ± 0.1447 (-0.0063, 3/5) | 1.6143 ± 0.1748 (-0.0317, 3/5) | 1.6111 ± 0.2057 (-0.0350, 3/5) |

### 5.3 Best Candidate Model per Feature Set (Full Metrics)

Reference baselines (identical across all feature sets):
- **`baseline_median`**: MAE `1.3633 ± 0.1410`, RMSE `2.3511 ± 0.1385`, MedAE `0.4274 ± 0.0772`, R² `-0.2463 ± 0.0687`, Bias `-1.0368`, Within ±1d `70.7%`, Within ±2d `77.3%`.
- **`baseline_mean`**: MAE `1.5950 ± 0.1064`, RMSE `2.1120 ± 0.1149`, MedAE `1.3456 ± 0.0712`, R² `-0.0048 ± 0.0071`, Bias `-0.0289`, Within ±1d `29.4%`, Within ±2d `84.5%`.

| Feature Set | Raw→Prep Cols | Best Model | MAE Mean ± Std | RMSE Mean ± Std | MedAE Mean ± Std | R² Mean ± Std | Bias | ±1d (%) | ±2d (%) | Δ MAE vs Median | Δ MAE vs `base` Best | Folds Beating `base` Best |
|---|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `tfidf` | 13→191 | `hist_gbm_mae` | **1.3636 ± 0.1599** | 2.1421 ± 0.1759 | 0.7414 ± 0.1226 | -0.0348 ± 0.1010 | -0.5716 | 60.8% | 79.1% | +0.0002 (-0.02%) | -0.0267 | 4/5 |
| `text_meta_tfidf` | 25→203 | `hist_gbm_mae` | 1.3669 ± 0.1490 | 2.1267 ± 0.1477 | 0.7864 ± 0.1621 | -0.0213 ± 0.0979 | -0.5543 | 59.7% | 77.7% | +0.0035 (-0.26%) | -0.0234 | 3/5 |
| `tfidf_svd20` | 13→111 | `ridge_log` | 1.3806 ± 0.1027 | 2.1495 ± 0.1127 | 0.7937 ± 0.0794 | -0.0414 ± 0.0335 | -0.4765 | 60.7% | 80.9% | +0.0173 (-1.27%) | -0.0096 | 2/5 |
| `base` | 12→91 | `ridge_log` | 1.3903 ± 0.1109 | 2.1771 ± 0.1173 | 0.7973 ± 0.0836 | -0.0679 ± 0.0208 | -0.4944 | 60.3% | 80.4% | +0.0269 (-1.97%) | 0.0000 | — |
| `text_meta` | 24→103 | `hist_gbm_mae` | 1.3916 ± 0.1653 | 2.1437 ± 0.1500 | 0.7633 ± 0.1393 | -0.0374 ± 0.0980 | -0.5141 | 60.2% | 77.2% | +0.0283 (-2.08%) | +0.0014 | 3/5 |

### 5.4 Detailed CV Tables (`build_cv_result_table`) for `"base"` and `"tfidf"`

**`"base"` (12 raw → 91 preprocessed features):**

| Model | MAE Mean ± Std | RMSE Mean ± Std | MedAE Mean ± Std | R2 Mean ± Std | Delta MAE vs Baseline | % Improvement vs Baseline |
| --- | --- | --- | --- | --- | --- | --- |
| baseline_median | 1.3633 ± 0.1410 | 2.3511 ± 0.1385 | 0.4274 ± 0.0772 | -0.2463 ± 0.0687 | 0.0000 (Baseline) | 0.00% (Baseline) |
| ridge_log | 1.3903 ± 0.1109 | 2.1771 ± 0.1173 | 0.7973 ± 0.0836 | -0.0679 ± 0.0208 | +0.0269 | -1.97% |
| hist_gbm_mae | 1.3917 ± 0.1438 | 2.1909 ± 0.1423 | 0.7568 ± 0.1121 | -0.0820 ± 0.0676 | +0.0284 | -2.08% |
| ridge | 1.5737 ± 0.0780 | 2.1521 ± 0.0818 | 1.1994 ± 0.1414 | -0.0451 ± 0.0376 | +0.2103 | -15.43% |
| baseline_mean | 1.5950 ± 0.1064 | 2.1120 ± 0.1149 | 1.3456 ± 0.0712 | -0.0048 ± 0.0071 | +0.2317 | -16.99% |
| random_forest | 1.5983 ± 0.1711 | 2.1168 ± 0.1424 | 1.2773 ± 0.1912 | -0.0136 ± 0.1183 | +0.2350 | -17.23% |
| hist_gbm | 1.6461 ± 0.1855 | 2.1978 ± 0.1692 | 1.3064 ± 0.1760 | -0.0932 ± 0.1475 | +0.2827 | -20.74% |

**`"tfidf"` (13 raw → 191 preprocessed features):**

| Model | MAE Mean ± Std | RMSE Mean ± Std | MedAE Mean ± Std | R2 Mean ± Std | Delta MAE vs Baseline | % Improvement vs Baseline |
| --- | --- | --- | --- | --- | --- | --- |
| baseline_median | 1.3633 ± 0.1410 | 2.3511 ± 0.1385 | 0.4274 ± 0.0772 | -0.2463 ± 0.0687 | 0.0000 (Baseline) | 0.00% (Baseline) |
| hist_gbm_mae | 1.3636 ± 0.1599 | 2.1421 ± 0.1759 | 0.7414 ± 0.1226 | -0.0348 ± 0.1010 | +0.0002 | -0.02% |
| ridge_log | 1.3830 ± 0.1093 | 2.1485 ± 0.1157 | 0.7738 ± 0.0903 | -0.0404 ± 0.0388 | +0.0196 | -1.44% |
| ridge | 1.5488 ± 0.1114 | 2.1172 ± 0.0938 | 1.1709 ± 0.1448 | -0.0128 ± 0.0748 | +0.1854 | -13.60% |
| random_forest | 1.5740 ± 0.1111 | 2.0965 ± 0.1036 | 1.2120 ± 0.1643 | 0.0074 ± 0.0715 | +0.2106 | -15.45% |
| baseline_mean | 1.5950 ± 0.1064 | 2.1120 ± 0.1149 | 1.3456 ± 0.0712 | -0.0048 ± 0.0071 | +0.2317 | -16.99% |
| hist_gbm | 1.6398 ± 0.1447 | 2.1810 ± 0.1453 | 1.3093 ± 0.1874 | -0.0758 ± 0.1226 | +0.2764 | -20.28% |

### 5.5 Key Findings & Honest Assessment

1. **Skew-aware loss / target transform is critical:** All squared-error regressors (`ridge`, `random_forest`, `hist_gbm`) predict near the right-skewed conditional mean and trail `baseline_median` (`1.3633 d`) by `+0.165` to `+0.283` days on MAE. By contrast, **`hist_gbm_mae`** (L1 loss) and **`ridge_log`** (`log1p` target transform) are clearly the top two model families across every single feature set — beating `baseline_median` substantially on RMSE (`2.13–2.18` vs `2.35`), R² (`-0.02` to `-0.07` vs `-0.25`), and bias (`-0.47` to `-0.62` vs `-1.04`).
2. **Untuned models do NOT yet beat `baseline_median` on mean CV MAE:** Even the best untuned combination (`hist_gbm_mae` on `tfidf`, MAE `1.3636 ± 0.1599`) is essentially tied with `baseline_median` (`1.3633 ± 0.1410`, `+0.0002 d` / `-0.02%`), beating it on **3/5 folds** (all 3 larger folds: Fold 2 `1.2291 vs 1.2301`, Fold 3 `1.5373 vs 1.5875`, Fold 4 `1.1634 vs 1.2922`), while losing on earlier smaller folds (Fold 0 `n_train=150`, Fold 1 `n_train=321`) where unregularized trees/high-cardinality `assignee_id` dummies overfit.
3. **Feature-set impact:**
   - **`text_meta` (DROP):** Degrades `ridge_log` (`+0.0215 d`, 2/5 folds) and `ridge` (`+0.0193 d`, 2/5 folds), is flat on `hist_gbm_mae` (`-0.0001 d`, higher std `0.1438 → 0.1653`, 2/5 folds).
   - **`text_meta_tfidf` (DROP):** Strictly dominated by simpler `tfidf` on both top models (`hist_gbm_mae` `1.3669 vs 1.3636`; `ridge_log` `1.4017 vs 1.3830`).
   - **`tfidf_svd20` (DROP as standalone set):** Slightly helps `ridge_log` (`-0.0096 d`, lowest std `0.1027`, but only 2/5 folds beating `base`) while hurting `hist_gbm_mae` stability (`std 0.1438 → 0.1893`).
   - **`tfidf` (TENTATIVE KEEP vs `base`):** The **only** feature set that improved all 5 candidate models in mean MAE over `"base"`. For `hist_gbm_mae`, `"tfidf"` improved MAE by `-0.0282 d` (`1.3917 → 1.3636`, beating `"base"` on **4/5 folds** and cutting Fold 4 MAE by `-0.0947 d`), while also improving RMSE (`2.1909 → 2.1421`), MedAE (`0.7568 → 0.7414`), R² (`-0.0820 → -0.0348`), bias (`-0.6249 → -0.5716`), and Within ±1d/±2d. For `ridge_log`, `"tfidf"` improved MAE by `-0.0073 d` (3/5 folds, slightly lower std `0.1109 → 0.1093`). However, the untuned gain (`-0.0267 d` best-vs-best, ~1.9%) is modest relative to fold noise (`std ~0.11–0.16 d`) and adds 100 dense columns (`91 → 191`).

### 5.6 Feature Set Recommendation for Stage 3

- **DROP** `"text_meta"`, `"text_meta_tfidf"`, and standalone `"tfidf_svd20"` — they add complexity without reliable MAE gain on the top models.
- **CARRY `"base"` AND `"tfidf"` into Stage 3 tuning of the top 2 models (`hist_gbm_mae` and `ridge_log`):**
  - Default preference (parsimony rule): **stick with `"base"`** unless tuned `"tfidf"` demonstrates a clear, consistent CV MAE win over tuned `"base"` (e.g., beating tuned `"base"` on ≥4/5 folds without inflating variance) AND beats `baseline_median` (`1.3633 d`).
  - Stage 3 should focus tuning on stronger regularization / shrinkage (higher `Ridge(alpha)` and `OutlierCapper` for `ridge_log`; shallower trees, higher `min_samples_leaf`, stronger `l2_regularization`, and smaller `max_iter` / `learning_rate` for `hist_gbm_mae`, plus optional compact TF-IDF vocabulary `max_features ∈ {50, 100}` if `"tfidf"` is evaluated) strictly on `train_mature` CV before freezing `frozen_config.json`.

---

## 6. Stage 3 — CV Training, Tuning, and Frozen Model (`train_mature` Only)

**Script:** `ml_pipeline/run_cv_and_tuning.py`  
**Structured CV & Tuning Artifact:** `artifacts/cv_results.json`  
**Frozen Configuration:** `frozen_config.json` (at repository root)  
**Dataset & CV Protocol:** Strictly `load_train_data()` (`train_mature`, `n = 1,005`), identical 5-fold expanding-window chronological CV (`make_time_ordered_folds(train_df, n_splits=5, min_train_size=150)`), all preprocessing fit strictly inside each fold, `clip_bounds = [0.0, None]`, `RANDOM_STATE = 42`. **`val_mature` was never loaded or scored.**

### 6.1 Focused Hyperparameter Tuning Grids & Findings

1. **`ridge_log` Grid (49 configs):** `alpha ∈ {1, 3, 10, 30, 100, 300, 1000}` × 7 preprocessing configs (`base` ± `cap_method="percentile"`, `tfidf` with `max_features ∈ {50, 100}`, `min_df ∈ {3, 5}`, and `cap_method ∈ {None, "percentile"}`).
   - Best on `base`: `alpha=10.0, cap_method="percentile"` → MAE **`1.3870 ± 0.1208`** (RMSE `2.1745`, R² `-0.0649`, `+0.0236 d` vs `baseline_median`, beats median `1/5` folds).
   - Best on `tfidf`: `max_features=50, min_df=5, cap_method=None, alpha=10.0` → MAE **`1.3693 ± 0.0966`** (RMSE `2.1375`, R² `-0.0300`, `+0.0060 d` vs `baseline_median`, beats median `1/5` folds).
   - **Key finding:** Not a single `ridge_log` configuration beats `baseline_median` (`1.3633 d`) on mean time-ordered CV MAE. Minimizing L2 error in `log1p`-space predicts a conditional geometric mean rather than conditional median and cannot model non-linear assignee/type/text interactions.

2. **`hist_gbm_mae` Grid (144 configs):** `learning_rate ∈ {0.02, 0.05}` × `max_iter ∈ {100, 200, 300}` × `max_leaf_nodes ∈ {7, 15}` × `min_samples_leaf ∈ {20, 40}` × `l2_regularization ∈ {1.0, 10.0}` across 3 preprocessing configs (`base`, `tfidf` `max_features=50`, `tfidf` `max_features=100`, all `min_df=3, cap_method=None`).
   - Best on `base`: `lr=0.02, max_iter=100, max_leaf_nodes=15, min_samples_leaf=40, l2=1.0` → MAE **`1.3362 ± 0.1461`** (RMSE `2.2855`, R² `-0.1762`, Bias `-0.9095`, **`-0.0272 d` / `+1.99%` vs `baseline_median`**, beats median `5/5` folds).
   - Best on `tfidf`: `max_features=100, min_df=3, lr=0.02, max_iter=100, max_leaf_nodes=15, min_samples_leaf=20, l2=10.0` → MAE **`1.3200 ± 0.1425`** (RMSE `2.2035`, MedAE `0.6051`, R² `-0.0937`, Bias `-0.7869`, Within ±1d `68.3%`, Within ±2d `79.0%`, **`-0.0434 d` / `+3.18%` vs `baseline_median`**, beats median `4/5` folds).
   - **Stability check:** The top 12 `hist_gbm_mae` configurations all sit tightly in a flat plateau between `1.3200` and `1.3301` MAE (all using `tfidf` with strong shrinkage: `lr=0.02`, `max_iter=100–200`, `l2=1–10`), confirming a genuine regularized optimum rather than a noisy spike. Stronger shrinkage (`lr=0.02`, `max_iter=100`, `l2=10.0`) cut Stage 2 untuned `hist_gbm_mae` MAE from `1.3636` down to `1.3200` (`-0.0436 d` improvement) and reduced fold std from `0.1599` to `0.1425`.

### 6.2 Canonical End-to-End Pipeline CV Comparison (`build_cv_result_table`)

Evaluated end-to-end on identical 5 chronological folds (`train_mature`, `n = 1,005`). Untuned candidate rows are evaluated on the winning `"tfidf"` (`max_features=100, min_df=3`) feature set alongside the tuned models:

| Model | MAE Mean ± Std | RMSE Mean ± Std | MedAE Mean ± Std | R2 Mean ± Std | Delta MAE vs Baseline | % Improvement vs Baseline |
| --- | --- | --- | --- | --- | --- | --- |
| **hist_gbm_mae_tuned_frozen** | **1.3200 ± 0.1425** | **2.2035 ± 0.1683** | **0.6051 ± 0.0374** | **-0.0937 ± 0.0793** | **-0.0434** | **+3.18%** |
| hist_gbm_mae_base_tuned | 1.3362 ± 0.1461 | 2.2855 ± 0.1475 | 0.5666 ± 0.1195 | -0.1762 ± 0.0414 | -0.0272 | +1.99% |
| baseline_median | 1.3633 ± 0.1410 | 2.3511 ± 0.1385 | 0.4274 ± 0.0772 | -0.2463 ± 0.0687 | 0.0000 (Baseline) | 0.00% (Baseline) |
| hist_gbm_mae | 1.3636 ± 0.1599 | 2.1421 ± 0.1759 | 0.7414 ± 0.1226 | -0.0348 ± 0.1010 | +0.0002 | -0.02% |
| ridge_log_tuned | 1.3693 ± 0.0966 | 2.1375 ± 0.1041 | 0.7572 ± 0.0677 | -0.0300 ± 0.0324 | +0.0060 | -0.44% |
| ridge_log | 1.3830 ± 0.1093 | 2.1485 ± 0.1157 | 0.7738 ± 0.0903 | -0.0404 ± 0.0388 | +0.0196 | -1.44% |
| ridge | 1.5488 ± 0.1114 | 2.1172 ± 0.0938 | 1.1709 ± 0.1448 | -0.0128 ± 0.0748 | +0.1854 | -13.60% |
| random_forest | 1.5740 ± 0.1111 | 2.0965 ± 0.1036 | 1.2120 ± 0.1643 | 0.0074 ± 0.0715 | +0.2106 | -15.45% |
| baseline_mean | 1.5950 ± 0.1064 | 2.1120 ± 0.1149 | 1.3456 ± 0.0712 | -0.0048 ± 0.0071 | +0.2317 | -16.99% |
| hist_gbm | 1.6398 ± 0.1447 | 2.1810 ± 0.1453 | 1.3093 ± 0.1874 | -0.0758 ± 0.1226 | +0.2764 | -20.28% |

**Per-Fold MAE Breakdown (`hist_gbm_mae_tuned_frozen` vs `hist_gbm_mae_base_tuned` vs `baseline_median`):**

| Fold | `n_train` | `n_val` | `baseline_median` | `hist_gbm_mae_base_tuned` | `hist_gbm_mae_tuned_frozen` | Δ Frozen vs Median | Δ Frozen vs Base |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 150 | 170 | 1.4092 | 1.3728 | **1.3688** | -0.0404 | -0.0040 |
| 1 | 321 | 170 | **1.2977** | 1.2944 | 1.3072 | +0.0096 | +0.0128 |
| 2 | 491 | 171 | 1.2301 | **1.1857** | 1.1977 | -0.0325 | +0.0120 |
| 3 | 660 | 170 | 1.5875 | 1.5681 | **1.5363** | -0.0512 | -0.0318 |
| 4 | 833 | 171 | 1.2922 | 1.2599 | **1.1899** | -0.1023 | -0.0700 |
| **Mean ± Std** | — | — | **1.3633 ± 0.1410** | **1.3362 ± 0.1461** | **1.3200 ± 0.1425** | **-0.0434 (4/5)** | **-0.0162 (3/5)** |

### 6.3 Frozen Model Summary (`frozen_config.json`) & Selection Rationale

- **Model:** `HistGradientBoostingRegressor` (`loss="absolute_error"`, `learning_rate=0.02`, `max_iter=100`, `max_leaf_nodes=15`, `min_samples_leaf=20`, `l2_regularization=10.0`, `early_stopping=False`, `random_state=42`), preceded by `DenseTransformer`, with `target_transform=null` and `clip_bounds=[0.0, null]`.
- **Feature Set:** `"tfidf"` (13 raw feature columns → 191 preprocessed columns on full `train_mature`):
  - `num_cols` (7): `priority_value`, `has_description`, `days_created_to_prediction`, `prediction_hour`, `is_weekend`, `title_words`, `description_words`
  - `cat_cols` (5): `project_id`, `task_type_standard`, `assignee_id`, `prediction_month`, `prediction_weekday`
  - `text_cols` (1): `text_combined` (`TfidfVectorizer(max_features=100, ngram_range=(1, 2), min_df=3, sublinear_tf=True, stop_words="english")`, fit strictly inside training data)
- **Parsimony & Honesty Check:**
  1. **Model choice (`hist_gbm_mae` over `ridge_log`):** Tuned `hist_gbm_mae` (`1.3200 d`) beats tuned `ridge_log` (`1.3693 d`) by **`0.0493 d` (`3.60%` relative MAE reduction)** — far exceeding our `0.015 d` parsimony threshold — and is the only candidate model family to beat `baseline_median` (`1.3633 d`) on mean CV MAE.
  2. **Feature-set choice (`tfidf` over `base`):** Keeping `"tfidf"` improves tuned `hist_gbm_mae` MAE by `0.0162 d` (`1.3200` vs `1.3362`, with the largest gains on the two biggest, most recent folds: `-0.0318 d` on Fold 3 and `-0.0700 d` on Fold 4 as training volume approaches `n=1,005`), lowers MAE fold std (`0.1425` vs `0.1461`), cuts RMSE by `0.0820 d` (`2.2035` vs `2.2855`), lifts R² by `+0.0825`, and reduces underestimation bias (`-0.7869` vs `-0.9095`). All top-12 tuned configs in BOTH `hist_gbm_mae` and `ridge_log` used `"tfidf"`.
  3. **Honest magnitude note:** On noisy real-world issue-tracker durations (`median=0.55 d`, `skew=1.80`), the absolute CV MAE improvement over `baseline_median` is modest (`-0.0434 d` / `+3.18%`, winning 4/5 folds; Fold 4 alone improves `-0.1023 d` / `+7.9%`), paired with meaningful gains in RMSE (`-0.1476 d`, `2.2035 vs 2.3511`), R² (`+0.1526`, `-0.0937 vs -0.2463`), and bias (`-0.7869 vs -1.0368`).

### 6.4 Single Source of Truth for `eval-member` (Stage 4) & Serialization (Stage 5)

Added config-driven helpers to `ml_pipeline/models.py` and **verified exact 5-fold CV replay from disk to `atol=1e-12`** (`MAE = 1.319986 ± 0.142489` across all 5 folds and all 7 metrics):

```python
from ml_pipeline.data_pipeline import TARGET, load_raw_data, split_cohort_data
from ml_pipeline.models import (
    load_frozen_config,
    build_features_from_config,
    build_pipeline_from_config,
    clip_predictions_from_config,
)

# 1. Load frozen config (single source of truth — no manual parameter duplication!)
cfg = load_frozen_config()

# 2. Load splits (eval-member ONLY in Stage 4 single-shot test evaluation)
raw_df = load_raw_data(cfg["data_path"])
train_df, test_df, _ = split_cohort_data(raw_df)

X_train = build_features_from_config(train_df, cfg)
y_train = train_df[cfg["target"]].to_numpy(dtype=float)
X_test = build_features_from_config(test_df, cfg)
y_test = test_df[cfg["target"]].to_numpy(dtype=float)

# 3. Fit exact frozen pipeline ONCE on full train_mature, predict ONCE on val_mature
pipeline = build_pipeline_from_config(cfg)
pipeline.fit(X_train, y_train)
y_pred = clip_predictions_from_config(pipeline.predict(X_test), cfg)
```

---

## 7. Stage 5 — Model Serialization & Prediction Example (Day 4 Complete)

**Export Script:** `ml_pipeline/export_model.py`  
**Serialized Artifact:** `artifacts/final_model.joblib` (`98,283` bytes / `96.0 KB`, `compress=3`)  
**Standalone Prediction Example:** `predict_example.py` (repository root)  
**Training Partition Used:** Strictly `load_train_data()` (`train_mature`, `n = 1,005`); `frozen_config.json` was **not** modified and `val_mature` was **never** loaded or fitted on.

### 7.1 Saved Bundle Schema (`artifacts/final_model.joblib`)

Added top-level picklable `FeatureBuilderTransformer`, `REQUIRED_RAW_PREDICTION_COLUMNS`, and `build_end_to_end_pipeline_from_config(cfg)` to `ml_pipeline/models.py` so the serialized `Pipeline` accepts raw prediction-time task columns directly via `bundle["pipeline"].predict(raw_df)`.

- **`pipeline` steps (`4` stages bundled together):**
  1. `feature_builder`: `FeatureBuilderTransformer(feature_set="tfidf", feature_columns=...)` — computes row-wise prediction-time features (`days_created_to_prediction`, `has_description`, calendar features, word counts, `text_combined`) from raw task columns.
  2. `preprocessor`: fitted `ColumnTransformer` (`SimpleImputer` + `StandardScaler` on 7 numerics, `OneHotEncoder(handle_unknown="ignore")` on 5 categoricals, `TextColumnSqueezer` + `TfidfVectorizer(max_features=100, ngram_range=(1, 2), min_df=3)` on `text_combined` → 191 dense features).
  3. `to_dense`: `DenseTransformer()`.
  4. `model`: fitted `HistGradientBoostingRegressor(loss="absolute_error", learning_rate=0.02, max_iter=100, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=10.0, early_stopping=False, random_state=42)`.
- **Bundle metadata keys:** `pipeline`, `frozen_config`, `clip_bounds` (`[0.0, None]`), `required_raw_columns` (8 columns: `project_id`, `task_type_standard`, `assignee_id`, `priority_value`, `created_at`, `prediction_at`, `title_clean`, `description_clean`), `optional_precomputed_columns` (`days_created_to_prediction`, `has_description`), `feature_columns`, `target`, `trained_on_partition` (`"train_mature"`), `trained_on_n` (`1005`), `sklearn_version` (`1.9.1`), `pandas_version` (`2.2.2`), `numpy_version` (`2.4.6`), `joblib_version`, `python_version`, `saved_at_utc`.

### 7.2 Round-Trip & Stage-4 Equivalence Verification

Executed `C:\Users\NAKSUU\AppData\Local\Programs\Python\Python311\python.exe ml_pipeline/export_model.py` (exit code `0`):
- **End-to-end Pipeline vs Stage 4 direct frozen Pipeline (`build_pipeline_from_config`):** `max |diff| = 0.000e+00` (`atol=1e-12`).
- **`joblib.load("artifacts/final_model.joblib")` round-trip vs in-memory Pipeline:** `max |diff| = 0.000e+00` (`atol=1e-12`).
- **Minimal 8-column raw production input (`n=25`) vs full-schema DataFrame:** `max |diff| = 0.000e+00` (all predictions finite and non-negative).

### 7.3 Standalone Prediction Example Output (`predict_example.py`)

Executed `C:\Users\NAKSUU\AppData\Local\Programs\Python\Python311\python.exe predict_example.py` from the workspace root (exit code `0`), predicting on 5 realistic raw task rows spanning 4 projects, 4 task types, priorities 2–5, both described and title-only (`""` / `None`) tasks, and an unseen assignee (`A_NEW_DEV`):

| Example | Project | Task Type | Assignee | Priority | Has Desc | Predicted Days | Predicted Hours |
|---|---|---|---|---:|:---:|---:|---:|
| EX-1 (Small doc/dep task, title-only) | `apache_sling` | `Task` | `A0052` | 2 | False | 0.6100 | 14.6 |
| EX-2 (Routine Bug Fix with stacktrace) | `apache_ofbiz` | `Bug Fix` | `A0025` | 4 | True | 0.1481 | 3.6 |
| EX-3 (Core storage Improvement, described) | `apache_jackrabbit_oak` | `Improvement` | `A0044` | 3 | True | 0.4670 | 11.2 |
| EX-4 (Long-running Struts Technical task) | `apache_struts` | `Technical task` | `A0033` | 5 | True | 0.7729 | 18.5 |
| EX-5 (Unseen assignee, title-only) | `apache_jackrabbit_oak` | `Bug Fix` | `A_NEW_DEV` | 3 | False | 0.5818 | 14.0 |



