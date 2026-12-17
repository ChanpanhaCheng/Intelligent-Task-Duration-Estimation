# Intelligent Task Duration Estimation — Final Technical Report

**Project:** Intelligent Task Duration Estimation (Supervised Regression)  
**Dataset:** `Data/cleaned_data_max10days.csv` (`1,221` total tasks; `1,005` `train_mature` / `213` `val_mature` / `3` excluded immature)  
**Frozen Model:** `hist_gbm_mae_tuned` (`HistGradientBoostingRegressor(loss="absolute_error")` + fold-internal `"tfidf"` feature set)  
**Frozen Configuration:** `frozen_config.json` (`random_state = 42`)  
**Exported Artifact:** `artifacts/final_model.joblib` (`96.0 KB`, 4-step end-to-end `sklearn.pipeline.Pipeline`)

---

## Executive Summary

We built, validated, froze, and packaged a leak-free supervised regression pipeline to predict software issue completion duration (`actual_completion_duration_days`, elapsed calendar days from `prediction_at` to `resolved_at`) within the **≤ 10-day resolved task population**. All feature engineering, EDA, ablation, and hyperparameter tuning were performed strictly on the historical training cohort (`train_mature`, `n = 1,005`, `2024-01-05` to `2025-12-09` UTC) using 5-fold expanding-window time-ordered cross-validation with maturity embargoing. The future held-out cohort (`val_mature`, `n = 213`, `2025-12-09` to `2026-06-30` UTC) was evaluated **strictly once** after locking `frozen_config.json`.

- **Selected Frozen Model:** `HistGradientBoostingRegressor` with L1 loss (`loss="absolute_error"`, `learning_rate=0.02`, `max_iter=100`, `max_leaf_nodes=15`, `min_samples_leaf=20`, `l2_regularization=10.0`, `early_stopping=False`, `random_state=42`) paired with the `"tfidf"` feature set (`12` leak-free structured/calendar/length features + `100` fold-internal unigram/bigram TF-IDF terms from `title_clean + description_clean` → `191` dense features on `train_mature`), with non-negative clipping `[0.0, None]`.
- **Time-Ordered 5-Fold CV (`train_mature`, `n = 1,005`):**
  - Frozen model MAE: **`1.3200 ± 0.1425 d`** vs. `baseline_median` **`1.3633 ± 0.1410 d`** (**`-0.0434 d` / `+3.18%`**, winning `4/5` chronological folds; Fold 4 alone `-0.1023 d` / `+7.9%`).
  - Also reduced CV RMSE (`2.2035` vs. `2.3511 d`, `-0.1476 d`) and improved R² (`-0.0937` vs. `-0.2463`) and bias (`-0.7869` vs. `-1.0368 d`).
- **One-Time Held-Out Test (`val_mature`, `n = 213`):**
  - Frozen model MAE: **`1.1969 d`** vs. `baseline_median` **`1.2982 d`** (**`-0.1013 d` / `+7.80%`**) and vs. `baseline_mean` **`1.4765 d`** (**`-0.2796 d` / `+18.94%`**).
  - Test RMSE: **`1.9412 d`** (beating both `baseline_median` `2.1501 d` by **`+9.72%`** and `baseline_mean` `1.9776 d`); Test R²: **`+0.0350`** (vs. `-0.1839` for `baseline_median` and `-0.0015` for `baseline_mean`); Within ±1d: **`68.1%`**; Within ±2d: **`83.1%`**; per-task win rate vs. `baseline_median`: **`124 / 213` (`58.2%`)**.
  - Outperforms `baseline_median` across **every reliable test segment (`n >= 20`)** — all 3 reliable projects (`92.0%` of test) and all 3 reliable task types (`77.5%` of test).
- **Key Caveats:** Predictive signal from issue metadata alone is inherently modest (`R² = +0.0350`), predictions are compressed toward the lower half of the 0–10d range (`max pred = 4.006 d`) causing systematic underestimation of multi-day tasks (`3–10 d` bucket MAE `3.909 d`, bias `-3.909 d`), `50.35%` of training tasks lack descriptions, and all results apply strictly to the **≤ 10-day resolved population** in predominantly Apache open-source repositories.

---

## 1. Problem Statement & Scope

### 1.1 Problem Formulation

Engineering teams need reliable duration estimates when work begins on an issue-tracker ticket to support sprint planning, workload balancing, and delivery risk tracking. We formulate this as a **supervised regression** task:

- **Target variable:** `actual_completion_duration_days` — elapsed calendar time (in UTC days) from the work-start / prediction anchor (`prediction_at`) to issue resolution (`resolved_at`).
- **Prediction-time constraint:** Only attributes available at or before `prediction_at` (project, assignee, creation timestamp, standardized task type, ordinal priority, title, description, and derived prediction-time features) may enter the model. Post-resolution fields (`resolved_at`, `Resolution`, `suspected_reopened_flag`) are strictly excluded.
- **Primary Evaluation Metric:** **MAE (Mean Absolute Error, in days)** — directly interpretable for scheduling and robust to the strongly right-skewed duration distribution (`skew = 1.80` in `train_mature`), complemented by RMSE, MedAE, R², Bias (`mean(y_pred - y_true)`), Within ±1.0 day (%), and Within ±2.0 days (%).

### 1.2 Operational Scope & Cohort Population

1. **≤ 10-Day Resolved Population:** `Data/cleaned_data_max10days.csv` contains resolved tasks capped at **≤ 10.0 days** (`min = 0.000022 d`, `max = 9.9589 d` in `train_mature`; `0` rows `<= 0` or `> 10.0`). Model accuracy and calibration apply strictly to this ≤ 10-day resolved population and must **not** be extrapolated to unbounded long-tail tickets (`> 10` days) or unresolved/abandoned issues.
2. **Cohort-Based Temporal Evaluation (No Right-Censoring):** Tasks are partitioned chronologically via `cohort_partition`:
   - `train_mature` (**`n = 1,005`**, `82.31%`): Historical mature cohort used exclusively for EDA, feature engineering, cross-validation, tuning, and final training.
   - `val_mature` (**`n = 213`**, `17.44%`): Future mature cohort locked as a **single-shot held-out test set** evaluated once after `frozen_config.json`.
   - `train_immature` (**`n = 1`**, `0.08%`, `OAK-12033`, resolved `2025-12-14` crossing into the validation window) and `val_immature` (**`n = 2`**, `0.16%`, `OAK-12259` and `OAK-12287`, resolved `2026-07-01` after the window cutoff): Excluded to prevent right-censoring bias and temporal overlap.
3. **Domain Coverage:** Open-source Jira/GitLab issue trackers dominated by Apache Java/web projects (`apache_jackrabbit_oak` and `apache_sling` account for `88.45%` of `train_mature`). Generalization to unseen organizations or non-Apache workflows is out of scope.

---

## 2. Data Description

All dataset summary statistics were computed directly from `Data/cleaned_data_max10days.csv` (`1,221` rows × `22` columns; `1,221` unique `issue_key` values, `0` duplicates). All timestamps parsed cleanly with `pd.to_datetime(..., utc=True, format="ISO8601")` (`0` parse nulls; note that 10 `resolved_at` rows omit fractional seconds and require `format="ISO8601"`).

### 2.1 Cohort Partitions and Exact Date Ranges (UTC)

| `cohort_partition` | Role | Rows (`n`) | Share (%) | `created_at` (min → max UTC) | `prediction_at` (min → max UTC) | `resolved_at` (min → max UTC) |
| --- | --- | ---: | ---: | --- | --- | --- |
| `train_mature` | Train & CV | **1,005** | 82.31% | `2024-01-02T07:39:56Z` → `2025-12-08T15:50:41Z` | `2024-01-05T09:42:12Z` → `2025-12-09T08:00:16Z` | `2024-01-05T13:30:27Z` → `2025-12-09T11:33:52Z` |
| `val_mature` | Held-Out Test | **213** | 17.44% | `2024-10-21T08:31:18Z` → `2026-06-30T07:30:17Z` | `2025-12-09T15:21:46Z` → `2026-06-30T07:43:13Z` | `2025-12-09T15:35:30Z` → `2026-06-30T12:01:02Z` |
| `val_immature` | Excluded | **2** | 0.16% | `2026-06-14T15:07:21Z` → `2026-06-29T15:09:52Z` | `2026-06-25T16:40:58Z` → `2026-06-29T15:09:57Z` | `2026-07-01T04:20:12Z` → `2026-07-01T04:22:31Z` |
| `train_immature` | Excluded | **1** | 0.08% | `2025-12-05T14:21:22Z` → `2025-12-05T14:21:22Z` | `2025-12-08T14:49:40Z` → `2025-12-08T14:49:40Z` | `2025-12-14T15:48:35Z` → `2025-12-14T15:48:35Z` |
| **Total** | — | **1,221** | **100.00%** | — | — | — |

### 2.2 Raw Column Inventory, Disposition, and Missingness (`train_mature`, `n = 1,005`)

On `train_mature`, **20 of 22 columns have 0.00% missingness**. Missing values occur exclusively in `Description` and `description_clean` (**`506 / 1,005 = 50.35%` missing** in `train_mature`, shifting to **`69 / 213 = 32.39%` missing** in `val_mature`), matching `has_description == 0` and `description_missing == 1` identically.

| Raw Column(s) | Dtype | Missing (`train_mature`) | Final Disposition | Rationale / Audit Finding |
| --- | --- | ---: | --- | --- |
| `project_id` | `object` | 0 (0.00%) | **Kept (Cat)** | 7 train projects; all 6 test projects seen in train (`gitlab_frontend` train-only) |
| `task_type_standard` | `object` | 0 (0.00%) | **Kept (Cat)** | 11 train types (`Task` 29.1%, `Technical task` 24.9%, `Bug Fix` 20.7%, `Improvement` 18.3%) |
| `assignee_id` | `object` | 0 (0.00%) | **Kept (Cat)** | 47 train assignees (top 5 handle 71.14%; 6 unseen assignees on 7 test rows) |
| `priority_value` | `int64` | 0 (0.00%) | **Kept (Num)** | Exact 1-to-1 ordinal bijection with `Priority`/`priority_standard` (`1`=Lowest to `5`=Highest) |
| `has_description` | `int64` | 0 (0.00%) | **Kept (Num)** | Binary indicator (`499` ones, `506` zeros in train) |
| `days_created_to_prediction` | `float64` | 0 (0.00%) | **Kept (Num)** | Pre-start wait time (`min = 0.000027 d`, `median = 0.0037 d`, `mean = 7.2846 d`, `max = 579.85 d`) |
| `created_at`, `prediction_at` | `object` | 0 (0.00%) | **Derived Only** | Raw strings dropped; used to derive `prediction_month`, `prediction_weekday`, `prediction_hour`, `is_weekend` |
| `title_clean`, `description_clean` | `object` | 0% / 50.35% | **Derived + TF-IDF** | Used for `title_words`, `description_words`, and `text_combined` (fold-internal TF-IDF) |
| `task_type`, `Priority`, `priority_standard`, `description_missing`, `title`, `Description` | `object`/`int64` | 0% / 50.35% | **Dropped (Redundant)** | Verified duplicates/exact complements (`has_description + description_missing == 1` on 100%) |
| `issue_key`, `cohort_partition` | `object` | 0 (0.00%) | **Dropped (ID / Split)** | Unique row key and split label only |
| `resolved_at`, `Resolution`, `suspected_reopened_flag` | `object`/`int64` | 0 (0.00%) | **Dropped (Leakage)** | Post-outcome or target-derived columns (detailed in Section 3.2) |
| `actual_completion_duration_days` | `float64` | 0 (0.00%) | **Target (`y`)** | `train_mature`: `mean = 1.4794 d`, `std = 2.1414 d`, `median = 0.5544 d`, `IQR = [0.0689, 1.9751] d`, `skew = 1.7976` |

---

## 3. EDA Key Charts & Leakage Audit

### 3.1 Key Exploratory Findings (`train_mature` Only, `n = 1,005`)

All EDA charts were generated strictly on `train_mature` inside `experiment/eda_preprocessing.ipynb` **after** cohort splitting (with `y_test` structurally dropped from notebook memory):

1. **Target Skewness (`artifacts/figures/fig1_target_distribution.png`):** Completion duration is strongly right-skewed (`skew = 1.80`, `mean = 1.48 d` vs. `median = 0.55 d`, IQR `0.07–1.98 d`), with `65.1%` (`654 / 1,005`) of tasks resolving within 1 day and `9.3%` (`93 / 1,005`) exceeding 5 days; `log1p` halves skewness to `0.92`, motivating skew-aware loss (`loss="absolute_error"`) and `log1p`-target modeling.
2. **Project Heterogeneity & Concentration (`artifacts/figures/fig2_duration_by_project.png`):** `apache_jackrabbit_oak` (`n = 636`, `63.28%`, median `0.67 d`) and `apache_sling` (`n = 253`, `25.17%`, median `0.23 d`) contribute `88.45%` of training tasks, while among sizable projects `apache_struts` (`n = 33`, median `2.37 d`, mean `2.43 d`) takes ~26× longer at the median than `apache_ofbiz` (`n = 62`, median `0.09 d`, mean `0.99 d`).
3. **Task-Type Duration Differences (`artifacts/figures/fig3_duration_by_task_type.png`):** Across the four high-volume task types (`n >= 100`), `Improvement` (`n = 184`, median `0.72 d`, mean `1.87 d`) and `Technical task` (`n = 250`, median `0.71 d`, mean `1.54 d`) exhibit 2–3× higher median durations than `Bug Fix` (`n = 208`, median `0.37 d`) and `Task` (`n = 292`, median `0.22 d`). Six rare types (`Feature Development`, `Story`, `Dependency`, `Documentation`, `Test`, `Epic`) each have `< 20` training rows.
4. **Assignee Workload Concentration (`artifacts/figures/fig4_duration_by_assignee.png`):** The top 2 assignees (`A0044`, `n = 314`; `A0025`, `n = 228`) handle `53.9%` of training tasks and the top 15 (`n >= 10`) handle `91.0%` (while `26 / 47` assignees have `< 5` tasks); median durations span from `< 0.01 d` (`A0074`, `n = 15`) and `0.03 d` (`A0052`, `n = 74`) up to `2.37 d` (`A0033`, `n = 33`, 100% of `apache_struts`) and `2.91 d` (`A0066`, `n = 10`).
5. **Weak Linear Numeric Correlations (`artifacts/figures/fig5_feature_correlations.png`):** Individual numeric features show weak monotonic association with duration (strongest Spearman `|r|`: `priority_value` `+0.114`, `has_description` `-0.085`; strongest Pearson `r`: `title_words` `+0.094`), confirming that categorical/assignee signals, nonlinear interactions, and task text must supply primary predictive value.

![Training-Only Target Distribution](artifacts/figures/fig1_target_distribution.png)

![Training-Only Duration by Project](artifacts/figures/fig2_duration_by_project.png)

![Training-Only Duration by Task Type](artifacts/figures/fig3_duration_by_task_type.png)

![Training-Only Duration by Assignee](artifacts/figures/fig4_duration_by_assignee.png)

![Training-Only Feature Correlations](artifacts/figures/fig5_feature_correlations.png)

### 3.2 Complete Leakage Audit Summary

| Audit Dimension | Verification Result | Safeguard Applied |
| --- | --- | --- |
| Post-outcome `resolved_at` | `max |actual_completion_duration_days - (resolved_at - prediction_at)/86400| = 1.78e-15` | Excluded from `X`; used solely for causal split & fold embargo assertions |
| Post-outcome `Resolution` | Closure status (`98.01%` Fixed, `1.79%` Implemented, `0.20%` workflow::complete) | Excluded from `X` |
| Target-derived `suspected_reopened_flag` | Verified in `data_preparation/01_data_cleaning.ipynb` (Cell 13) to depend on both `cohort_partition` and `actual_completion_duration_days > 90` (and constant `0` here) | Excluded from `X` |
| Row & Key Overlap | `0` duplicate rows across 1,221 records; `0` overlapping `issue_key`s between `train_mature` and `val_mature` | Enforced by assertion in data & evaluation pipelines |
| Strict Causal Temporal Boundary | `train_mature max(resolved_at) = 2025-12-09T11:33:52Z` < `val_mature min(prediction_at) = 2025-12-09T15:21:46Z`; `0` training tasks resolved after test start; clean **`3.7981 h`** causal gap | Immature cohorts (`train_immature`, `val_immature`) excluded |
| Preprocessing Fit Isolation | `make_preprocessor(...)` returns an unfitted `ColumnTransformer` wrapped inside `sklearn.pipeline.Pipeline` | Imputation, scaling, OHE, and TF-IDF fit strictly inside each CV training fold |
| Held-Out Test Label Isolation | `y_test` dropped immediately in `experiment/eda_preprocessing.ipynb` (`y_test_exists == False`); `val_mature` never loaded during Stages 1–3 or Stage 5 | Scored strictly once in Stage 4 after `frozen_config.json` existed |

---

## 4. Method (Pipeline, Feature Ablation, CV, Tuning & Freezing)

### 4.1 Leak-Free Feature & Preprocessing Pipeline

All candidate models run behind a single uniform `sklearn.pipeline.Pipeline` (`ml_pipeline/data_pipeline.py` & `ml_pipeline/models.py`):

- **Base prediction-time features (`12` raw → `91` preprocessed columns on `train_mature`):**
  - `7` numeric (`SimpleImputer(strategy="median")` + `StandardScaler`): `priority_value`, `has_description`, `days_created_to_prediction`, `prediction_hour`, `is_weekend`, `title_words`, `description_words`.
  - `5` categorical (`SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`): `project_id`, `task_type_standard`, `assignee_id`, `prediction_month`, `prediction_weekday`.
- **Fold-internal text representation (`"tfidf"`, `13` raw → `191` preprocessed columns):** Adds `text_combined = title_clean + " " + description_clean` vectorized strictly inside each training fold via `TextColumnSqueezer` + `TfidfVectorizer(max_features=100, ngram_range=(1, 2), min_df=3, sublinear_tf=True, stop_words="english")`.
- **Prediction floor:** Transparent non-negative clipping `clip_bounds = [0.0, None]` (elapsed duration cannot be negative).

### 4.2 Expanding-Window Embargoed Time-Ordered CV (`train_mature`, `n = 1,005`)

To mirror forward-in-time deployment without leaking unresolved tasks across fold boundaries, `make_time_ordered_folds(train_df, n_splits=5, min_train_size=150)` enforces `train_resolved_max < cutoff <= val_time_min` on every fold (embargoing tasks started before `cutoff` that had not yet resolved by `cutoff`):

| Fold | Cutoff (UTC) | `n_train` | `n_embargoed` | `n_val` | `train_resolved_max` (UTC) | `val_time_min` → `val_time_max` (UTC) |
| ---: | --- | ---: | ---: | ---: | --- | --- |
| 0 | `2024-05-17T15:12:31Z` | 150 | 3 | 170 | `2024-05-17T14:12:49Z` | `2024-05-17T15:12:31Z` → `2024-10-13T10:26:31Z` |
| 1 | `2024-10-13T10:42:25Z` | 321 | 2 | 170 | `2024-10-13T10:26:48Z` | `2024-10-13T10:42:25Z` → `2025-01-07T15:37:13Z` |
| 2 | `2025-01-07T15:50:44Z` | 491 | 2 | 171 | `2025-01-07T14:41:31Z` | `2025-01-07T15:50:44Z` → `2025-03-12T07:59:38Z` |
| 3 | `2025-03-12T08:46:53Z` | 660 | 4 | 170 | `2025-03-12T08:42:04Z` | `2025-03-12T08:46:53Z` → `2025-07-14T15:02:28Z` |
| 4 | `2025-07-14T15:20:08Z` | 833 | 1 | 171 | `2025-07-14T09:40:15Z` | `2025-07-14T15:20:08Z` → `2025-12-09T08:00:16Z` |

*(Total out-of-fold validation evaluations: `852` tasks; `12` in-flight tasks properly embargoed across fold boundaries.)*

### 4.3 Stage 2 Feature-Set Ablation (`artifacts/feature_ablation.json`)

We ablated 5 leak-free feature sets across all 7 untuned candidate models (`baseline_median`, `baseline_mean`, `ridge`, `ridge_log`, `random_forest`, `hist_gbm`, `hist_gbm_mae`) on the identical 5 folds:

| Feature Set | Raw → Prep Cols | Best Untuned Model | Best MAE Mean ± Std | RMSE Mean ± Std | Δ MAE vs. `base` Best | Disposition |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **`tfidf`** | 13 → 191 | `hist_gbm_mae` | **1.3636 ± 0.1599** | 2.1421 ± 0.1759 | **-0.0267** (4/5 folds) | **Carried to Stage 3 & Kept** |
| `text_meta_tfidf` | 25 → 203 | `hist_gbm_mae` | 1.3669 ± 0.1490 | 2.1267 ± 0.1477 | -0.0234 (3/5 folds) | **Dropped** (dominated by `tfidf`) |
| `tfidf_svd20` | 13 → 111 | `ridge_log` | 1.3806 ± 0.1027 | 2.1495 ± 0.1127 | -0.0096 (2/5 folds) | **Dropped** (hurts tree stability) |
| **`base`** | 12 → 91 | `ridge_log` | 1.3903 ± 0.1109 | 2.1771 ± 0.1173 | 0.0000 | **Carried to Stage 3 (parsimony benchmark)** |
| `text_meta` | 24 → 103 | `hist_gbm_mae` | 1.3916 ± 0.1653 | 2.1437 ± 0.1500 | +0.0014 (3/5 folds) | **Dropped** (degrades linear, flat on trees) |

**Stage 2 Takeaways:** (1) Skew-aware models (`hist_gbm_mae` with L1 loss and `ridge_log` with `log1p` target transform) clearly outperformed all L2/squared-error regressors (`ridge`, `random_forest`, `hist_gbm`) on MAE; (2) `"tfidf"` was the **only** feature set that improved mean MAE over `"base"` across all 5 non-dummy models; (3) no untuned model beat `baseline_median` (`1.3633 d`) on mean CV MAE, pointing directly to regularization and shrinkage tuning in Stage 3.

### 4.4 Stage 3 Hyperparameter Tuning & Freezing (`artifacts/cv_results.json`, `frozen_config.json`)

Focused CV grids were evaluated strictly on `train_mature` for the top 2 model families across `"base"` and `"tfidf"`:

1. **`ridge_log` (49 configs):** `alpha ∈ {1, 3, 10, 30, 100, 300, 1000}` × 7 preprocessing variants (`base` ± percentile capping; `tfidf` with `max_features ∈ {50, 100}`, `min_df ∈ {3, 5}`, ± capping). Best config (`tfidf`, `max_features=50`, `min_df=5`, `cap=None`, `alpha=10.0`) achieved MAE **`1.3693 ± 0.0966 d`** (best `base`: `1.3870 ± 0.1208 d`). **No `ridge_log` configuration beat `baseline_median` (`1.3633 d`)** on mean CV MAE.
2. **`hist_gbm_mae` (144 configs):** `learning_rate ∈ {0.02, 0.05}` × `max_iter ∈ {100, 200, 300}` × `max_leaf_nodes ∈ {7, 15}` × `min_samples_leaf ∈ {20, 40}` × `l2_regularization ∈ {1.0, 10.0}` × 3 preprocessing configs (`base`, `tfidf` 50, `tfidf` 100).
   - Best on `base` (`lr=0.02, max_iter=100, max_leaf_nodes=15, min_samples_leaf=40, l2=1.0`): MAE **`1.3362 ± 0.1461 d`** (`-0.0272 d` / `+1.99%` vs. `baseline_median`, winning `5/5` folds).
   - Best on `tfidf` (`max_features=100, min_df=3, cap=None, lr=0.02, max_iter=100, max_leaf_nodes=15, min_samples_leaf=20, l2=10.0`): MAE **`1.3200 ± 0.1425 d`** (`-0.0434 d` / `+3.18%` vs. `baseline_median`, winning `4/5` folds).
   - **Plateau stability:** All top-12 tuned `hist_gbm_mae` configs clustered tightly between `1.3200` and `1.3301 d` MAE (all using `"tfidf"` with strong shrinkage `lr=0.02`, `max_iter=100–200`, `l2=1–10`), confirming a stable regularized optimum.

**Parsimony & Freeze Decision (`frozen_config.json`):** `hist_gbm_mae_tuned` (`"tfidf"`) was frozen because it outperformed tuned `ridge_log` by `0.0493 d` (`3.60%` relative MAE reduction), was the only model family beating `baseline_median`, and keeping `"tfidf"` over tuned `"base"` improved MAE by `-0.0162 d` (especially on the two largest, most recent folds: `-0.0318 d` on Fold 3 and `-0.0700 d` on Fold 4), lowered fold std (`0.1425` vs. `0.1461`), cut RMSE by `-0.0820 d` (`2.2035` vs. `2.2855`), and lifted R² by `+0.0825`. Exact CV replay from `frozen_config.json` matched to `atol = 1e-12`.

---

## 5. Cross-Validation Results (`train_mature`, 5-Fold Time-Ordered CV)

All candidate models evaluated end-to-end on the exact same 5 chronological folds (`train_mature`, `n = 1,005`). Untuned candidate rows reflect the winning `"tfidf"` (`max_features=100, min_df=3`) feature set alongside tuned models:

| Model | MAE Mean ± Std | RMSE Mean ± Std | MedAE Mean ± Std | R2 Mean ± Std | Delta MAE vs Baseline | % Improvement vs Baseline |
| --- | --- | --- | --- | --- | --- | --- |
| **`hist_gbm_mae_tuned_frozen`** | **1.3200 ± 0.1425** | **2.2035 ± 0.1683** | **0.6051 ± 0.0374** | **-0.0937 ± 0.0793** | **-0.0434** | **+3.18%** |
| `hist_gbm_mae_base_tuned` | 1.3362 ± 0.1461 | 2.2855 ± 0.1475 | 0.5666 ± 0.1195 | -0.1762 ± 0.0414 | -0.0272 | +1.99% |
| `baseline_median` | 1.3633 ± 0.1410 | 2.3511 ± 0.1385 | 0.4274 ± 0.0772 | -0.2463 ± 0.0687 | 0.0000 (Baseline) | 0.00% (Baseline) |
| `hist_gbm_mae` (untuned) | 1.3636 ± 0.1599 | 2.1421 ± 0.1759 | 0.7414 ± 0.1226 | -0.0348 ± 0.1010 | +0.0002 | -0.02% |
| `ridge_log_tuned` | 1.3693 ± 0.0966 | 2.1375 ± 0.1041 | 0.7572 ± 0.0677 | -0.0300 ± 0.0324 | +0.0060 | -0.44% |
| `ridge_log` (untuned) | 1.3830 ± 0.1093 | 2.1485 ± 0.1157 | 0.7738 ± 0.0903 | -0.0404 ± 0.0388 | +0.0196 | -1.44% |
| `ridge` (untuned) | 1.5488 ± 0.1114 | 2.1172 ± 0.0938 | 1.1709 ± 0.1448 | -0.0128 ± 0.0748 | +0.1854 | -13.60% |
| `random_forest` (untuned) | 1.5740 ± 0.1111 | 2.0965 ± 0.1036 | 1.2120 ± 0.1643 | 0.0074 ± 0.0715 | +0.2106 | -15.45% |
| `baseline_mean` | 1.5950 ± 0.1064 | 2.1120 ± 0.1149 | 1.3456 ± 0.0712 | -0.0048 ± 0.0071 | +0.2317 | -16.99% |
| `hist_gbm` (untuned MSE) | 1.6398 ± 0.1447 | 2.1810 ± 0.1453 | 1.3093 ± 0.1874 | -0.0758 ± 0.1226 | +0.2764 | -20.28% |

**Per-Fold MAE Progression (Showing Scaling with Expanding History):**

| Fold | `n_train` | `n_val` | `baseline_median` | `hist_gbm_mae_base_tuned` | `hist_gbm_mae_tuned_frozen` | Δ Frozen vs. Median |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 150 | 170 | 1.4092 | 1.3728 | **1.3688** | -0.0404 |
| 1 | 321 | 170 | **1.2977** | 1.2944 | 1.3072 | +0.0096 |
| 2 | 491 | 171 | 1.2301 | **1.1857** | 1.1977 | -0.0325 |
| 3 | 660 | 170 | 1.5875 | 1.5681 | **1.5363** | -0.0512 |
| 4 | 833 | 171 | 1.2922 | 1.2599 | **1.1899** | **-0.1023** |
| **Mean ± Std** | — | — | **1.3633 ± 0.1410** | **1.3362 ± 0.1461** | **1.3200 ± 0.1425** | **-0.0434 (4/5 folds)** |

---

## 6. One-Time Held-Out Test Results (`val_mature`, `n = 213`)

> **Single-Shot Evaluation Guarantee:** After confirming `frozen_config.json` existed and validating all required keys, `ml_pipeline/run_test_evaluation.py` fitted the exact frozen pipeline on `train_mature` (`n = 1,005`) and evaluated `val_mature` (`n = 213`) **strictly once** (`2026-12-17T08:35:13Z`, results persisted to `artifacts/test_evaluation.json`). Zero predictions (`0 / 213`) triggered the `0.0` lower clip bound. No retuning or model changes were performed after viewing these test results.

Reference constants fitted on `train_mature` only: `train_median = 0.5544 d`, `train_mean = 1.4794 d`.

| Model | Test MAE (d) | Test RMSE (d) | Test MedAE (d) | Test R² | Test Bias (d) | Within ±1d | Within ±2d | Δ MAE vs. `baseline_median` | % MAE Imp. vs. `baseline_median` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`hist_gbm_mae_tuned` (Frozen)** | **1.1969** | **1.9412** | **0.6809** | **+0.0350** | **-0.6435** | **68.1%** | **83.1%** | **-0.1013** | **+7.80%** |
| `baseline_median` (`0.5544 d`) | 1.2982 | 2.1501 | 0.5448 | -0.1839 | -0.8473 | 69.5% | 79.8% | 0.0000 | 0.00% |
| `baseline_mean` (`1.4794 d`) | 1.4765 | 1.9776 | 1.3807 | -0.0015 | +0.0777 | 31.5% | 87.3% | +0.1783 | -13.73% |

### Key Test Findings & CV-to-Test Consistency

1. **Consistent Improvement Over Both Constant Baselines:** The frozen model beats `baseline_median` by **`-0.1013 d` (`+7.80%`)** in MAE, **`-0.2089 d` (`+9.72%`)** in RMSE, **`+0.2189`** in R² (`+0.0350` vs. `-0.1839`), `+0.2038 d` in bias (`-0.6435` vs. `-0.8473 d`), and `+3.3 pp` in Within ±2d (`83.1%` vs. `79.8%`), achieving strictly lower absolute error on **`124 / 213` (`58.2%`)** individual test tasks. It also beats `baseline_mean` by **`-0.2796 d` (`+18.94%`)** in MAE while simultaneously achieving better RMSE (`1.9412` vs. `1.9776 d`) and positive R².
2. **Expected MedAE / Within-±1d Trade-Off:** Because `val_mature` has median `0.6163 d`, predicting a flat `0.5544 d` (`baseline_median`) naturally minimizes MedAE (`0.5448 d`) and keeps slightly more fast tasks within ±1d (`69.5%` vs. `68.1%`). The frozen model moves predictions upward where warranted (median pred `0.7254 d`, range `0.1143–4.0057 d`), trading `+0.1361 d` on MedAE for substantial gains on MAE (`-0.1013 d`), RMSE (`-0.2089 d`), and Within ±2d (`+3.3 pp`).
3. **Strong CV-to-Test Consistency (Especially Fold 4):** Test MAE (`1.1969 d`) is `0.1230 d` below 5-fold CV mean (`1.3200 ± 0.1425 d`, well within 1 SD) and closely mirrors the largest, most recent CV Fold 4 (`n_train = 833`, Fold 4 MAE = **`1.1899 d`** vs. `baseline_median` **`1.2922 d`**, a `-0.1023 d` / `+7.9%` gain). Two coherent factors explain why both `baseline_median` (`1.3633 → 1.2982 d`) and the frozen model improved on `val_mature`: (a) the final model trained on the full `n = 1,005` history (vs. `150–833` in CV folds), giving richer TF-IDF and assignee estimates, and (b) `val_mature` had slightly tighter target dispersion (`std = 1.9807 d`, `mean = 1.4017 d`, `max = 9.1786 d`) than `train_mature` (`std = 2.1414 d`, `mean = 1.4794 d`, `max = 9.9589 d`).

![Held-Out Test Predicted vs Actual and Residual Distribution](artifacts/figures/fig6_test_predicted_vs_actual.png)

---

## 7. Error Analysis (`val_mature`, `n = 213`)

> **Small-Segment Reliability Policy:** Any segment with **`n < 20`** is explicitly flagged as **`Small segment (n<20, unreliable)`** and must not be used to draw generalizable conclusions.

### 7.1 Prediction & Residual Distribution Diagnostics

- **Actual distribution (`val_mature`):** `mean = 1.4017 d`, `std = 1.9807 d`, `p25 = 0.0472 d`, `median = 0.6163 d`, `p75 = 1.9905 d`, `p90 = 3.8947 d`, `max = 9.1786 d`, `skew = 2.0372`.
- **Predicted distribution (`hist_gbm_mae_tuned`):** `mean = 0.7582 d`, `std = 0.5546 d`, `min = 0.1143 d`, `p25 = 0.4329 d`, `median = 0.7254 d`, `p75 = 0.9017 d`, `p90 = 1.1269 d`, `max = 4.0057 d`, `skew = 3.2437`.
- **Error asymmetry:** Slightly over half of predictions are mild overestimates (`115 / 213 = 54.0%`, median residual = `+0.0983 d`, max residual = `+1.3258 d`), while `98 / 213 = 46.0%` are underestimates with a heavy negative tail (`min residual = -8.4267 d`, `mean bias = -0.6435 d`).
- **By actual duration bucket (all 3 reliable):**
  - `Fast (<= 1.0 d)` (`n = 128`, `60.1%`): Actual Mean `0.228 d`, Pred Mean `0.648 d`, MAE `0.487 d`, RMSE `0.585 d`, Bias `+0.420 d`.
  - `Medium (1.0–3.0 d)` (`n = 49`, `23.0%`): Actual Mean `1.792 d`, Pred Mean `0.769 d`, MAE `1.058 d`, RMSE `1.219 d`, Bias `-1.022 d`.
  - `Long (3.0–10.0 d)` (`n = 36`, `16.9%`): Actual Mean `5.043 d`, Pred Mean `1.134 d`, MAE `3.909 d`, RMSE `4.365 d`, Bias `-3.909 d` (100% underestimated).

### 7.2 Segmented Error by Project (`project_id`)

| `project_id` | `n` | Share (%) | Actual Mean | Pred Mean | MAE | BaseMed MAE | Δ vs. BaseMed | RMSE | MedAE | Bias | Reliability |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `apache_jackrabbit_oak` | 112 | 52.6% | 1.670 | 0.831 | 1.241 | 1.384 | **-0.143** | 1.909 | 0.648 | -0.839 | Reliable |
| `apache_sling` | 61 | 28.6% | 1.185 | 0.622 | 1.175 | 1.196 | **-0.021** | 1.926 | 0.685 | -0.562 | Reliable |
| `apache_ofbiz` | 23 | 10.8% | 0.619 | 0.530 | 0.839 | 0.931 | **-0.091** | 1.885 | 0.330 | -0.088 | Reliable |
| `apache_myfaces` | 9 | 4.2% | 0.193 | 0.804 | 0.787 | 0.592 | +0.195 | 0.856 | 0.792 | +0.611 | Small segment (n<20, unreliable) |
| `apache_struts` | 6 | 2.8% | 3.876 | 1.620 | 2.773 | 3.465 | -0.691 | 3.634 | 1.804 | -2.256 | Small segment (n<20, unreliable) |
| `apache_tapestry` | 2 | 0.9% | 0.011 | 0.650 | 0.639 | 0.544 | +0.095 | 0.639 | 0.639 | +0.639 | Small segment (n<20, unreliable) |

- **Reliable segments (`n >= 20`, `196 / 213 = 92.0%` of test):** The frozen model beats `baseline_median` on **all 3 reliable projects**, led by `apache_jackrabbit_oak` (`-0.143 d`) and `apache_ofbiz` (`-0.091 d`, nearly unbiased at `-0.088 d`).
- **Small segments (`n < 20`, unreliable):** `apache_myfaces` (`n = 9`), `apache_struts` (`n = 6`), and `apache_tapestry` (`n = 2`) have insufficient test samples for statistical inference; note that `apache_struts` appropriately receives the highest mean prediction (`1.620 d`), reflecting its longer historical durations, while still underpredicting its `3.876 d` actual mean.

### 7.3 Segmented Error by Task Type (`task_type_standard`)

| `task_type_standard` | `n` | Share (%) | Actual Mean | Pred Mean | MAE | BaseMed MAE | Δ vs. BaseMed | RMSE | MedAE | Bias | Reliability |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Task` | 64 | 30.0% | 1.731 | 0.766 | 1.387 | 1.555 | **-0.168** | 2.122 | 0.737 | -0.965 | Reliable |
| `Bug Fix` | 53 | 24.9% | 1.178 | 0.698 | 1.065 | 1.180 | **-0.115** | 1.766 | 0.610 | -0.480 | Reliable |
| `Improvement` | 48 | 22.5% | 1.205 | 0.840 | 1.138 | 1.166 | **-0.028** | 1.629 | 0.802 | -0.365 | Reliable |
| `Technical task` | 19 | 8.9% | 1.305 | 0.683 | 0.990 | 1.039 | -0.050 | 1.484 | 0.619 | -0.622 | Small segment (n<20, unreliable) |
| `Sub-task` | 18 | 8.5% | 1.001 | 0.731 | 0.870 | 0.891 | -0.022 | 1.726 | 0.390 | -0.270 | Small segment (n<20, unreliable) |
| `Feature Development` | 6 | 2.8% | 2.297 | 0.971 | 1.711 | 2.084 | -0.373 | 3.000 | 0.889 | -1.326 | Small segment (n<20, unreliable) |
| `Test` | 3 | 1.4% | 0.369 | 0.578 | 0.610 | 0.505 | +0.104 | 0.644 | 0.602 | +0.208 | Small segment (n<20, unreliable) |
| `Wish` | 1 | 0.5% | 9.069 | 0.642 | 8.427 | 8.514 | -0.088 | 8.427 | 8.427 | -8.427 | Small segment (n<20, unreliable) |
| `Documentation` | 1 | 0.5% | 0.727 | 0.802 | 0.075 | 0.172 | -0.098 | 0.075 | 0.075 | +0.075 | Small segment (n<20, unreliable) |

- **Reliable segments (`n >= 20`, `165 / 213 = 77.5%` of test):** The frozen model beats `baseline_median` on **all 3 reliable task types** (`Task` `-0.168 d`, `Bug Fix` `-0.115 d`, `Improvement` `-0.028 d`). `Task` exhibits the highest reliable MAE (`1.387 d`) and bias (`-0.965 d`) due to having the longest test actual mean (`1.731 d`).
- **Additional reliable diagnostic slices:**
  - `description_status`: `Has Description` (`n = 144`, `67.6%`, Actual Mean `1.204 d`, MAE `1.150 d`, Bias `-0.492 d`) achieved lower error and half the negative bias of `Missing Description` (`n = 69`, `32.4%`, Actual Mean `1.814 d`, MAE `1.294 d`, Bias `-0.960 d`).
  - `priority_standard`: `Normal` (`n = 158`, MAE `1.165 d`, Bias `-0.632 d`) and `Low` (`n = 42`, MAE `1.107 d`, Bias `-0.374 d`) are reliable; `Lowest` (`n = 7`, MAE `2.074 d`) and `High` (`n = 6`, MAE `1.657 d`) are small/unreliable (`n < 20`).

![Held-Out Test Error by Project and Task Type](artifacts/figures/fig7_test_error_by_segment.png)

### 7.4 Unseen Category Behavior in `val_mature` (Small Segments — Flagged Unreliable)

All 6 projects in `val_mature` were seen during training (`0` unseen projects). Unseen levels occurred in `assignee_id` and `task_type_standard`, and were handled gracefully without errors by `OneHotEncoder(handle_unknown="ignore")`:

| Slice | `n` | Share (%) | Actual Mean | Pred Mean | Frozen MAE | BaseMed MAE | Δ vs. BaseMed | Bias | Reliability |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Seen `assignee_id` | 206 | 96.71% | 1.391 | 0.762 | 1.1713 | 1.2760 | -0.1047 | -0.629 | Reliable |
| Unseen `assignee_id` | 7 | 3.29% | 1.728 | 0.659 | 1.9522 | 1.9531 | -0.0009 | -1.069 | **Small segment (n<20, unreliable)** |
| Seen `task_type_standard` | 212 | 99.53% | 1.366 | 0.759 | 1.1628 | 1.2642 | -0.1014 | -0.607 | Reliable |
| Unseen `task_type_standard` (`Wish`) | 1 | 0.47% | 9.069 | 0.642 | 8.4267 | 8.5142 | -0.0876 | -8.427 | **Small segment (n<20, unreliable)** |

When an assignee is unseen (`n = 7`, unreliable), predictions fall back conservatively near the training median (`0.535–0.838 d`), matching `baseline_median` (`1.9522` vs. `1.9531 d`). The slice MAE is heavily skewed by a single 9.07-day ticket (`OFBIZ-13367`) that simultaneously has an unseen assignee (`A0003`) and the sole unseen task type (`Wish`), while 5 of the 7 unseen-assignee rows resolved in `<= 0.022 d`.

### 7.5 Top-10 Worst Cases (`val_mature`, Ranked by Absolute Error)

| `issue_key` | `project_id` | `task_type_standard` | `priority_standard` | `title_clean` | Actual (d) | Pred (d) | Error (d) | Abs Error (d) |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `OFBIZ-13367` | `apache_ofbiz` | `Wish` | `Lowest` | AI Agent Skills for OFBiz Apps/Plugins Development | 9.069 | 0.642 | -8.427 | 8.427 |
| `SLING-13071` | `apache_sling` | `Bug Fix` | `Normal` | HTL use objects that adapt from the javax SlingHttpServletRequest c... | 9.179 | 1.093 | -8.085 | 8.085 |
| `SLING-13233` | `apache_sling` | `Feature Development` | `Normal` | Multi-feature aggregation: add \<featureFiles\>, \<features\>, \<osgiBsn... | 7.919 | 0.744 | -7.176 | 7.176 |
| `OAK-12140` | `apache_jackrabbit_oak` | `Task` | `Low` | use aggregated coverage report in Sonar checks | 8.107 | 0.959 | -7.148 | 7.148 |
| `WW-5627` | `apache_struts` | `Improvement` | `Normal` | CookieInterceptor bypasses @StrutsParameter authorization | 9.067 | 1.950 | -7.117 | 7.117 |
| `OAK-12191` | `apache_jackrabbit_oak` | `Task` | `Normal` | remove elastic-search support from Oak 1.22 | 8.293 | 1.183 | -7.110 | 7.110 |
| `OAK-12147` | `apache_jackrabbit_oak` | `Sub-task` | `High` | Introduce Oak Cache API interfaces in oak-core-spi | 8.134 | 1.411 | -6.723 | 6.723 |
| `SLING-13098` | `apache_sling` | `Task` | `Normal` | sling-org-apache-sling-xss: release version 2.4.10 | 5.259 | 0.338 | -4.922 | 4.922 |
| `OAK-12177` | `apache_jackrabbit_oak` | `Task` | `Low` | improve diagnostics in VersionGarbageCollectorLogTest | 4.725 | 0.223 | -4.502 | 4.502 |
| `SLING-13069` | `apache_sling` | `Bug Fix` | `Lowest` | DefaultThreadPool JRE warning logging incorrect format string | 5.082 | 0.609 | -4.472 | 4.472 |

**Diagnostic Synthesis:**
1. **100% (10 / 10) of the worst errors are severe underestimations** (`actual = 4.72–9.18 d` vs. `pred = 0.22–1.95 d`). Optimizing L1 (MAE) loss targets conditional medians; because `65.1%` of training tasks resolve within 1 day, trees aggressively compress outputs (`p90 pred = 1.13 d`, `max pred = 4.01 d`).
2. **Unobserved workflow latency & open-ended scope:** Several misses correspond to broad architectural or security work (`OAK-12191`, `OAK-12147`, `SLING-13233`, `WW-5627`) or open-ended greenfield requests with cold-start categories (`OFBIZ-13367`: unseen assignee `A0003` + unseen `Wish`). Equally revealing are routine-looking tickets (`SLING-13098` "release version 2.4.10" with no description, `pred = 0.338 d`, `actual = 5.259 d`; `OAK-12177` test diagnostics, `pred = 0.223 d`, `actual = 4.725 d`) whose elapsed calendar duration is dominated by external workflow pauses (Apache 72-hour release votes, PR review wait times, weekend/holiday gaps) that are invisible in issue metadata at `prediction_at`.

---

## 8. Model Packaging & Reproducibility

### 8.1 Serialized End-to-End Artifact (`artifacts/final_model.joblib`)

Built by `ml_pipeline/export_model.py` strictly from `frozen_config.json` and `train_mature` (`n = 1,005`; `val_mature` never loaded):

- **Artifact:** `artifacts/final_model.joblib` (`98,283` bytes / **`96.0 KB`**, `compress=3`).
- **4-Step Bundled `sklearn.pipeline.Pipeline`:**
  1. `feature_builder` (`FeatureBuilderTransformer`): computes all 13 `"tfidf"` prediction-time columns from 8 minimal raw input columns (`project_id`, `task_type_standard`, `assignee_id`, `priority_value`, `created_at`, `prediction_at`, `title_clean`, `description_clean`).
  2. `preprocessor` (fitted `ColumnTransformer`): median imputation + `StandardScaler` on 7 numerics, `OneHotEncoder(handle_unknown="ignore")` on 5 categoricals, and `TextColumnSqueezer` + `TfidfVectorizer(max_features=100, ngram_range=(1, 2), min_df=3)` on `text_combined` → `191` dense features.
  3. `to_dense` (`DenseTransformer`).
  4. `model` (fitted `HistGradientBoostingRegressor` matching `frozen_config.json` exactly).
- **Round-Trip Verification:** End-to-end pipeline vs. Stage 4 direct pipeline `max |diff| = 0.000e+00`; `joblib.load` round-trip vs. in-memory pipeline `max |diff| = 0.000e+00`; minimal 8-column production input vs. full-schema DataFrame `max |diff| = 0.000e+00` (`atol = 1e-12`).
- **Runtime Environment:** Python `3.11`, `scikit-learn==1.9.1`, `pandas==2.2.2`, `numpy==2.4.6`, `RANDOM_STATE = 42`.

### 8.2 Standalone Inference Demonstration (`predict_example.py`)

Executed `predict_example.py` from the repository root (exit code `0`), scoring 5 realistic raw task tickets spanning 4 projects, 4 task types, priorities 2–5, title-only (`None`/`""`) and full-description tasks, and an unseen assignee (`A_NEW_DEV`):

| Example | Project | Task Type | Assignee | Priority | Has Desc | Predicted Days | Predicted Hours |
| --- | --- | --- | --- | ---: | :---: | ---: | ---: |
| EX-1 (Small doc/dep task, title-only) | `apache_sling` | `Task` | `A0052` | 2 | False | 0.6100 | 14.6 |
| EX-2 (Routine Bug Fix with stacktrace) | `apache_ofbiz` | `Bug Fix` | `A0025` | 4 | True | 0.1481 | 3.6 |
| EX-3 (Core storage Improvement, described) | `apache_jackrabbit_oak` | `Improvement` | `A0044` | 3 | True | 0.4670 | 11.2 |
| EX-4 (Long-running Struts Technical task) | `apache_struts` | `Technical task` | `A0033` | 5 | True | 0.7729 | 18.5 |
| EX-5 (Unseen assignee, title-only) | `apache_jackrabbit_oak` | `Bug Fix` | `A_NEW_DEV` | 3 | False | 0.5818 | 14.0 |

### 8.3 Clean Notebook Verification (`experiment/eda_preprocessing.ipynb`)

Audited and executed top-to-bottom across **3 independent brand-new restarted Python 3.11 IPython kernels** (`26` cells: `11` markdown + `15` code cells; zero hardcoded paths; dual `random.seed(42)` + `np.random.seed(42)`; split strictly before all EDA and preprocessing; `y_test` structurally dropped so `y_test_exists == False`):

- **Run 1 (`cwd = experiment/`):** `15 / 15` code cells, sequential counts `1..15`, `8.41 s`, `0` errors.
- **Run 2 (`cwd = experiment/`, saved canonical):** `15 / 15` code cells, sequential counts `1..15`, `7.96 s`, `0` errors.
- **Run 3 (`cwd = repo root`, portability check):** `15 / 15` code cells, sequential counts `1..15`, `7.92 s`, `0` errors.
- **Determinism (`atol = 1e-12`, `rtol = 0.0`):** Identical matrix shapes and norms across all 3 runs (`[base]` `(1005, 91)` L2 `109.818031306339`, test `(213, 91)` L2 `56.886569757309`; `[tfidf]` `(1005, 191)` L2 `113.973681172453`, test `(213, 191)` L2 `58.609571050752`).

---

## 9. Limitations & Next Steps

### 9.1 Honest Limitations

1. **Bounded ≤ 10-Day Population:** Training and evaluation exclude tasks taking `> 10` days and unresolved/immature tasks. Deploying this model on unbounded backlogs without a routing/gating check will misestimate long-tail multi-week work.
2. **Modest Explained Variance (`R² = +0.0350`):** Although the model reliably beats both constant baselines on MAE (`+7.80%` vs. median, `+18.94%` vs. mean) and RMSE (`+9.72%` vs. median), issue-tracker metadata at `prediction_at` explains only a small fraction of calendar-time variance because much of elapsed duration reflects unobserved external bottlenecks (code review queues, Apache release voting windows, developer context switching, weekends/holidays).
3. **Systematic Underprediction of Multi-Day Tasks:** Under L1/MAE loss on a right-skewed target, predictions top out at `4.006 d` and underestimate 100% of `3–10 d` tasks (bucket MAE `3.909 d`, bias `-3.909 d`). Point estimates should therefore be communicated as **expected median completion times**, not upper-bound delivery commitments.
4. **Severe Sample Concentration & Small Segments:** Two projects (`apache_jackrabbit_oak`, `apache_sling`) account for `88.45%` of `train_mature` (`81.2%` of `val_mature`), and the top 5 of 47 assignees account for `71.14%` of training rows. Three test projects (`apache_myfaces`, `apache_struts`, `apache_tapestry`), six test task types, and unseen-category slices (`n = 7` unseen assignees, `n = 1` unseen `Wish`) fall below `n = 20` and remain statistically unreliable.
5. **High Missingness & Shift in Descriptions + Snapshot Provenance:** `50.35%` of `train_mature` rows (vs. `32.39%` of `val_mature`) have no description, limiting text signal on title-only tickets. Furthermore, upstream Jira/GitLab exports reflect latest snapshot text without a local edit changelog, so minor post-start description edits cannot be ruled out historically.

### 9.2 Concrete Next Steps (Future Data & Modeling Cycles)

*(In strict adherence to holdout discipline, no retuning or iteration will be performed on the current `val_mature` test set. All next steps below target a future v2 cycle evaluated on newly collected post-`2026-06-30` cohorts.)*

1. **Collect Workflow & Dynamic Context Signals (Highest Expected Leverage):** Extract strictly pre-`prediction_at` historical operational signals from issue changelogs/Git APIs — assignee active WIP (concurrent open issues at `prediction_at`), rolling 30/90-day assignee & project completion velocity (computed strictly from tasks with `resolved_at < prediction_at`), repository/component tags, linked issues/PR count, and business-day calendar adjustment (working hours vs. calendar days).
2. **Uncertainty Quantification via Quantile Regression:** Pair the L1 median (`q = 0.50`) point estimate with quantile models (e.g., `q = 0.25` and `q = 0.80` / `0.90` using `HistGradientBoostingRegressor(loss="quantile")`) so planners receive calibrated prediction intervals that explicitly surface multi-day tail risk rather than a single compressed median.
3. **Two-Stage / Unbounded Duration Architecture:** To move beyond the ≤ 10-day cap, evaluate a survival-analysis or two-stage risk architecture (first predicting `P(duration > 10 days)` or right-censored hazard on the full uncapped dataset, then predicting conditional duration within horizon) on a fresh future temporal cohort.
4. **Cold-Start & Small-Segment Robustness:** For new assignees and low-volume projects, replace pure one-hot assignee indicators with strictly causal, smoothed hierarchical empirical-Bayes priors (project → task-type → assignee backoff fit strictly on resolved past tasks) and test compact pretrained ticket-text embeddings if future training cohorts grow beyond `n >= 5,000`.
5. **Production Monitoring & Drift Checks:** Track ongoing prediction residuals, missing-description rates, unseen-assignee rates, and project mix drift in production, triggering scheduled retraining on expanding mature cohorts when rolling MAE degrades relative to the rolling median baseline.
