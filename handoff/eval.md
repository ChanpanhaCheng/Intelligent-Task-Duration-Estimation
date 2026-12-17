# Handoff — Evaluation & Report Lead (Member 3)

## Stage 1 Status: Complete

- **Created:** `ml_pipeline/metrics.py` (reusable metrics & reporting tables)
- **Created & Verified:** `ml_pipeline/test_metrics.py` (unit tests using synthetic CV data only)
- **Created:** `report.md` (Stage 1 draft: Problem, Scope, Data Description, Evaluation Protocol, and placeholders for Stages 2–7)
- **Data Hygiene:** Confirmed zero access to `actual_completion_duration_days` on `val_mature` or `val_immature` (masked immediately upon CSV load).

---

## 1. `ml_pipeline/metrics.py` API Reference

For `model-member` (CV benchmarking) and later single-shot test evaluation:

- `compute_regression_metrics(y_true, y_pred) -> dict[str, float]`
  - Returns keys: `mae`, `rmse`, `medae`, `r2`, `bias`, `within_1d_pct`, `within_2d_pct`.
  - `bias = mean(y_pred - y_true)` (`> 0` overestimation, `< 0` underestimation).
  - Handles single-sample or zero-variance slices safely (`r2 = nan` instead of crashing).
- `aggregate_cv_folds(fold_metrics: Sequence[Mapping[str, float]]) -> dict`
  - Converts a list of per-fold metric dicts into `{"folds": [...], "mean": {...}, "std": {...}}` (sample std `ddof=1` when `n_folds > 1`).
- `build_cv_result_table(cv_results_dict, primary_metric="mae", baseline_key="baseline_median", include_raw_cols=False) -> tuple[pd.DataFrame, str]`
  - Accepts either `model_name -> {"folds": [...], "mean": {...}, "std": {...}}`, `model_name -> {"folds": [...]}`, or `model_name -> list[dict]`.
  - Sorts ascending for lower-is-better metrics (`mae`, `rmse`, `medae`) and descending for higher-is-better metrics (`r2`, `within_1d_pct`, `within_2d_pct`).
  - Returns `(df_table, markdown_table)` with exact columns:
    `Model`, `MAE Mean ± Std`, `RMSE Mean ± Std`, `MedAE Mean ± Std`, `R2 Mean ± Std`, `Delta MAE vs Baseline`, `% Improvement vs Baseline`.
- `segmented_error_analysis(df_eval, y_true, y_pred, group_col, min_reliable_n=20) -> tuple[pd.DataFrame, str]`
  - Groups by `group_col` (fills missing group labels with `"<Missing>"`), computes `n`, `share_%`, `actual_mean`, `pred_mean`, `mae`, `rmse`, `medae`, `bias`, and `reliability` (`"Reliable"` if `n >= min_reliable_n` else `f"Small segment (n<{min_reliable_n}, unreliable)"`).
  - Sorted by `n` descending. Also exposes `format_segmented_error_markdown(df_seg, group_col=None)`.
- `worst_cases_table(df_eval, y_true, y_pred, top_k=10, extra_cols=("issue_key", "project_id", "task_type_standard", "priority_standard", "title_clean")) -> pd.DataFrame`
  - Returns top-`k` largest `abs_error` rows with `actual`, `predicted`, `error` (`pred - actual`), `abs_error`, and available `extra_cols`.
  - Also exposes `format_worst_cases_markdown(df_worst, max_text_len=60)` (escapes pipes/newlines for clean Markdown).

---

## 2. Unit Test Verification (Synthetic CV Data Only)

Executed with `C:\Users\NAKSUU\AppData\Local\Programs\Python\Python311\python.exe ml_pipeline/test_metrics.py`:

- **Result:** `ALL METRICS UNIT TESTS PASSED.` (exit code `0`)
- Verified exact arithmetic for all 7 metrics in `compute_regression_metrics` plus single-sample `r2 = nan` edge case.
- Verified `build_cv_result_table` across mixed input formats (pre-aggregated dict, raw list of folds, `{"folds": [...]}` dict), ranking order, and baseline delta / % improvement formatting.
- Verified `segmented_error_analysis` sorting by `n` descending, `share_%` sum = 100%, and `n < 20` reliability flagging.
- Verified `worst_cases_table` top-k ordering, signed error convention (`pred - actual`), and Markdown pipe escaping.

---

## 3. `report.md` Draft Summary

Completed Sections 1–4 with verified numbers from `Data/cleaned_data_max10days.csv` (target stats restricted strictly to `train_mature`):

- **Dataset totals:** 1,221 rows, 22 columns, 0 duplicate `issue_key`s.
- **Partitions:** `train_mature` = 1,005 (82.31%, `2024-01-05` to `2025-12-09` UTC), `val_mature` = 213 (17.44%, `2025-12-09` to `2026-06-30` UTC), `val_immature` = 2 (0.16%), `train_immature` = 1 (0.08%).
- **Missingness on `train_mature`:** 20/22 columns complete; `Description`/`description_clean` missing on 506/1,005 rows (50.35%), matching `description_missing`/`has_description`.
- **`train_mature` target:** mean = 1.4794 d, std = 2.1414 d, median = 0.5544 d, IQR = [0.0689, 1.9751] d, max = 9.9589 d, skewness = 1.7976.
- **Concentration:** Top 2 projects (`apache_jackrabbit_oak` 63.28%, `apache_sling` 25.17%) cover 88.45% of `train_mature`; 3 projects and 6 task types have `n < 20` on `train_mature`.
- **Placeholders left for Stage 7:** Sections 5 (EDA & Leakage), 6 (Modeling & CV Results), 7 (Single-Shot Test Evaluation & Error Analysis), 8 (Limitations & Next Steps).

---

## 4. Reminders for Downstream Stages

- **Do not inspect `val_mature` target labels** until `frozen_config.json` exists and Stage 6/Day 3 single-shot evaluation is triggered.
- When `model-member` logs CV results, use `baseline_median` as the reference key (or pass `baseline_key` explicitly) for seamless `build_cv_result_table` rendering.


---

## Stage 4 — One-Time Test Evaluation & Error Analysis (Complete)

- **Executed:** `ml_pipeline/run_test_evaluation.py` (**ONCE ONLY**, exit code `0`, `2026-12-17T08:35:13Z`)
- **Frozen Config Verified:** `frozen_config.json` (`hist_gbm_mae_tuned`, `config_id = hist_gbm_mae__tfidf100_df3_nocap__lr0.02_it100_lf15_ml20_l210`, `feature_set = "tfidf"`, `random_state = 42`, `clip_bounds = [0.0, null]`)
- **Splits Verified:** Fitted strictly on `train_mature` (`n = 1,005`; `max resolved_at = 2025-12-09T11:33:52Z`), evaluated once on `val_mature` (`n = 213`; `min prediction_at = 2025-12-09T15:21:46Z`; `0` overlapping `issue_key`s; `3.7981 h` causal gap). `0 / 213` predictions triggered the `0.0` lower clip bound.
- **Artifacts Saved:**
  - `artifacts/test_evaluation.json` (full structured test metrics, segment breakdowns, unseen-category diagnostics, distribution stats, and top-10 worst cases)
  - `artifacts/figures/fig6_test_predicted_vs_actual.png`
  - `artifacts/figures/fig7_test_error_by_segment.png`
- **No-Retuning Rule:** Held-out test evaluation is finalized. No model changes, threshold adjustments, or retuning will be performed based on these test results. `report.md` will be finalized in Stage 7 after Stages 5–6 complete.

### 1. Overall Held-Out Test Performance (`val_mature`, `n = 213`)

Train-only reference constants: `train_median = 0.5544 d`, `train_mean = 1.4794 d`.

| Model | Test MAE (d) | Test RMSE (d) | Test MedAE (d) | Test R² | Test Bias (d) | Within ±1d | Within ±2d | Δ MAE vs `baseline_median` | % MAE Imp. vs `baseline_median` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`hist_gbm_mae_tuned` (Frozen)** | **1.1969** | **1.9412** | **0.6809** | **+0.0350** | **-0.6435** | **68.1%** | **83.1%** | **-0.1013** | **+7.80%** |
| `baseline_median` | 1.2982 | 2.1501 | 0.5448 | -0.1839 | -0.8473 | 69.5% | 79.8% | 0.0000 | 0.00% |
| `baseline_mean` | 1.4765 | 1.9776 | 1.3807 | -0.0015 | +0.0777 | 31.5% | 87.3% | +0.1783 | -13.73% |

- **vs `baseline_median`:** Improves MAE by **`-0.1013 d` (`+7.80%`)**, RMSE by **`-0.2089 d` (`+9.72%`)**, R² by **`+0.2189`** (`+0.0350` vs `-0.1839`), Bias by `+0.2038 d` (`-0.6435` vs `-0.8473`), and Within ±2d by `+3.3 pp` (`83.1%` vs `79.8%`); slightly lower Within ±1d (`68.1%` vs `69.5%`, `-1.4 pp`) and higher MedAE (`0.6809` vs `0.5448 d`) because predictions move upward off the `0.5544 d` constant to capture multi-day tasks. Per-task win rate vs `baseline_median`: **`124 / 213` (`58.2%`)** strictly lower absolute error.
- **vs `baseline_mean`:** Improves MAE by **`-0.2796 d` (`+18.94%`)** and also beats `baseline_mean` on RMSE (`1.9412` vs `1.9776 d`) and R² (`+0.0350` vs `-0.0015`).
- **CV-to-Test Consistency:** Test MAE (`1.1969 d`) is `0.1230 d` lower than 5-fold expanding-window CV mean (`1.3200 ± 0.1425 d`, well within 1 SD) and closely tracks the largest, most recent CV Fold 4 (`n_train = 833`, Fold 4 MAE = `1.1899 d` vs `baseline_median` `1.2922 d`, `-0.1023 d`). Both `baseline_median` (`1.3633 -> 1.2982 d`) and the frozen model improved on `val_mature` as `val_mature` has slightly lower variance (`std = 1.9807 d`, `mean = 1.4017 d`, `median = 0.6163 d`, `max = 9.1786 d`, `skew = 2.0372`) and the model trained on the full `n = 1,005` history.

### 2. Prediction & Residual Distribution Diagnostics (`val_mature`, `n = 213`)

- **Actuals (`y_test`):** `mean = 1.4017 d`, `std = 1.9807 d`, `min = 0.00004 d`, `p25 = 0.0472 d`, `median = 0.6163 d`, `p75 = 1.9905 d`, `p90 = 3.8947 d`, `max = 9.1786 d`, `skew = 2.0372`.
- **Predictions (`y_pred`):** `mean = 0.7582 d`, `std = 0.5546 d`, `min = 0.1143 d`, `p25 = 0.4329 d`, `median = 0.7254 d`, `p75 = 0.9017 d`, `p90 = 1.1269 d`, `max = 4.0057 d`, `skew = 3.2437`.
- **Error asymmetry (expected under L1/MAE loss on right-skewed targets):** Slightly more tasks are mildly overestimated (`115 / 213 = 54.0%`, median residual = `+0.0983 d`, max residual = `+1.3258 d`), while `98 / 213 = 46.0%` are underestimated, including severe underpredictions on long multi-day tasks (min residual = `-8.4267 d`, driving overall mean bias to `-0.6435 d`).
- **By actual duration bucket (all 3 reliable):**
  - `Fast (<=1.0d)` (`n = 128`, 60.1%): `Actual Mean = 0.228 d`, `Pred Mean = 0.648 d`, `MAE = 0.487 d`, `Bias = +0.420 d`
  - `Medium (1.0-3.0d)` (`n = 49`, 23.0%): `Actual Mean = 1.792 d`, `Pred Mean = 0.769 d`, `MAE = 1.058 d`, `Bias = -1.022 d`
  - `Long (3.0-10.0d)` (`n = 36`, 16.9%): `Actual Mean = 5.043 d`, `Pred Mean = 1.134 d`, `MAE = 3.909 d`, `Bias = -3.909 d` (every single long task was underestimated; predictions top out at `4.006 d`).

### 3. Segmented Error Analysis by `project_id` (`min_reliable_n = 20`)

| `project_id` | n | Share (%) | Actual Mean | Pred Mean | MAE | BaseMed MAE | Δ vs BaseMed | RMSE | MedAE | Bias | Reliability |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `apache_jackrabbit_oak` | 112 | 52.6% | 1.670 | 0.831 | 1.241 | 1.384 | -0.143 | 1.909 | 0.648 | -0.839 | Reliable |
| `apache_sling` | 61 | 28.6% | 1.185 | 0.622 | 1.175 | 1.196 | -0.021 | 1.926 | 0.685 | -0.562 | Reliable |
| `apache_ofbiz` | 23 | 10.8% | 0.619 | 0.530 | 0.839 | 0.931 | -0.091 | 1.885 | 0.330 | -0.088 | Reliable |
| `apache_myfaces` | 9 | 4.2% | 0.193 | 0.804 | 0.787 | 0.592 | +0.195 | 0.856 | 0.792 | +0.611 | Small segment (n<20, unreliable) |
| `apache_struts` | 6 | 2.8% | 3.876 | 1.620 | 2.773 | 3.465 | -0.691 | 3.634 | 1.804 | -2.256 | Small segment (n<20, unreliable) |
| `apache_tapestry` | 2 | 0.9% | 0.011 | 0.650 | 0.639 | 0.544 | +0.095 | 0.639 | 0.639 | +0.639 | Small segment (n<20, unreliable) |

- **Takeaway (reliable segments only):** The frozen model beats `baseline_median` across **all 3 reliable projects** (`apache_jackrabbit_oak` `-0.143 d`, `apache_ofbiz` `-0.091 d`, `apache_sling` `-0.021 d`), which together represent `196 / 213` (`92.0%`) of the test set.
- **Small segments (`n < 20`, unreliable):** `apache_struts` (`n = 6`, MAE `2.773 d`), `apache_myfaces` (`n = 9`, MAE `0.787 d`), and `apache_tapestry` (`n = 2`, MAE `0.639 d`) are too small for reliable statistical conclusions (though `apache_struts`'s higher predicted mean `1.620 d` reflects its longer historical durations).

### 4. Segmented Error Analysis by `task_type_standard` (`min_reliable_n = 20`)

| `task_type_standard` | n | Share (%) | Actual Mean | Pred Mean | MAE | BaseMed MAE | Δ vs BaseMed | RMSE | MedAE | Bias | Reliability |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Task` | 64 | 30.0% | 1.731 | 0.766 | 1.387 | 1.555 | -0.168 | 2.122 | 0.737 | -0.965 | Reliable |
| `Bug Fix` | 53 | 24.9% | 1.178 | 0.698 | 1.065 | 1.180 | -0.115 | 1.766 | 0.610 | -0.480 | Reliable |
| `Improvement` | 48 | 22.5% | 1.205 | 0.840 | 1.138 | 1.166 | -0.028 | 1.629 | 0.802 | -0.365 | Reliable |
| `Technical task` | 19 | 8.9% | 1.305 | 0.683 | 0.990 | 1.039 | -0.050 | 1.484 | 0.619 | -0.622 | Small segment (n<20, unreliable) |
| `Sub-task` | 18 | 8.5% | 1.001 | 0.731 | 0.870 | 0.891 | -0.022 | 1.726 | 0.390 | -0.270 | Small segment (n<20, unreliable) |
| `Feature Development` | 6 | 2.8% | 2.297 | 0.971 | 1.711 | 2.084 | -0.373 | 3.000 | 0.889 | -1.326 | Small segment (n<20, unreliable) |
| `Test` | 3 | 1.4% | 0.369 | 0.578 | 0.610 | 0.505 | +0.104 | 0.644 | 0.602 | +0.208 | Small segment (n<20, unreliable) |
| `Wish` | 1 | 0.5% | 9.069 | 0.642 | 8.427 | 8.514 | -0.088 | 8.427 | 8.427 | -8.427 | Small segment (n<20, unreliable) |
| `Documentation` | 1 | 0.5% | 0.727 | 0.802 | 0.075 | 0.172 | -0.098 | 0.075 | 0.075 | +0.075 | Small segment (n<20, unreliable) |

- **Takeaway (reliable segments only):** Beats `baseline_median` on **all 3 reliable task types** (`Task` `n = 64`, `-0.168 d`; `Bug Fix` `n = 53`, `-0.115 d`; `Improvement` `n = 48`, `-0.028 d`), covering `165 / 213` (`77.5%`) of test tasks. `Task` has the highest reliable-segment MAE (`1.387 d`) and strongest negative bias (`-0.965 d`) because it had the highest actual mean (`1.731 d`) in `val_mature`.
- **Small segments (`n < 20`, unreliable):** Six task types — including `Technical task` (`n = 19`), `Sub-task` (`n = 18`), `Feature Development` (`n = 6`), `Test` (`n = 3`), `Wish` (`n = 1`, unseen in training), and `Documentation` (`n = 1`) — are flagged unreliable.
- **Additional diagnostic slices:**
  - `priority_standard` (reliable): `Normal` (`n = 158`, MAE `1.165 d`, Bias `-0.632 d`), `Low` (`n = 42`, MAE `1.107 d`, Bias `-0.374 d`); small/unreliable: `Lowest` (`n = 7`, MAE `2.074 d`), `High` (`n = 6`, MAE `1.657 d`).
  - `description_status` (both reliable): `Has Description` (`n = 144`, 67.6%, Actual Mean `1.204 d`, MAE `1.150 d`, Bias `-0.492 d`) vs `Missing Description` (`n = 69`, 32.4%, Actual Mean `1.814 d`, MAE `1.294 d`, Bias `-0.960 d`).

### 5. Unseen Category Behavior in `val_mature` (Small Segments — Flagged Unreliable)

All 6 test projects were seen in training (`0` unseen projects). Unseen levels occurred in `assignee_id` and `task_type_standard` and were handled cleanly without error by `OneHotEncoder(handle_unknown="ignore")`:

- **Unseen `assignee_id`** (`n = 7`, `3.29%` — **Small segment `n < 20`, unreliable**): `MAE = 1.9522 d` vs `baseline_median` `1.9531 d` (`Δ = -0.0009 d`), `Actual Mean = 1.728 d`, `Pred Mean = 0.659 d`, `Bias = -1.069 d`. Effectively falls back to near-baseline predictions (`0.535–0.838 d`) when assignee history is absent; its high MAE is dominated by one single 9.07-day outlier (`OFBIZ-13367`, `actual = 9.069 d`, `pred = 0.642 d`), while 5 of the 7 rows were fast tasks (`actual <= 0.022 d`, `pred = 0.535–0.754 d`).
  - Compare with **Seen `assignee_id`** (`n = 206`, `96.71%`, **Reliable**): `MAE = 1.1713 d` vs `baseline_median` `1.2760 d` (`Δ = -0.1047 d`), `R² = +0.0469`.
- **Unseen `task_type_standard = 'Wish'`** (`n = 1`, `0.47%` — **Small segment `n < 20`, unreliable**): Single ticket `OFBIZ-13367` (`apache_ofbiz`, unseen assignee `A0003` AND unseen type `Wish`), `actual = 9.069 d`, `pred = 0.642 d`, `error = -8.427 d` (vs `baseline_median` error `-8.514 d`). It is also the #1 worst case overall.
  - Compare with **Seen `task_type_standard`** (`n = 212`, `99.53%`, **Reliable**): `MAE = 1.1628 d` vs `baseline_median` `1.2642 d` (`Δ = -0.1014 d`), `R² = +0.0531`.

### 6. Top-10 Worst Cases (`val_mature`, by Absolute Error)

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

**Error pattern across all 10 worst cases:**
1. **100% (10/10) are severe underestimations** (`actual = 4.72–9.18 d`, `pred = 0.22–1.95 d`). Because MAE-loss trees optimize conditional medians and `65.1%` of training tasks resolve within 1 day, the model compresses predictions toward `0.4–1.4 d` (max test prediction `4.01 d`) and cannot foresee multi-day review delays, release voting cycles (`SLING-13098`), cross-cutting architectural removals/APIs (`OAK-12191`, `OAK-12147`, `SLING-13233`), security fixes (`WW-5627`), or open-ended greenfield tickets (`OFBIZ-13367`, unseen `assignee_id` + unseen `Wish` type).
2. **Notable routine-looking tickets with hidden delays:** `SLING-13098` ("release version 2.4.10", missing description, `pred = 0.338 d`, `actual = 5.259 d`) and `OAK-12177` (test diagnostics, `pred = 0.223 d`, `actual = 4.725 d`) illustrate unobserved external workflow latency (e.g., Apache 72-hour release votes, PR review wait times, weekend/holiday pauses) that is not observable from issue metadata at `prediction_at`.


---

## Stage 7 — Final Report Completion (Complete)

- **Completed:** `report.md` (364 lines, 44,328 chars) — full end-to-end technical report synthesized from all three handoff files (`handoff/data.md`, `handoff/model.md`, `handoff/eval.md`), `frozen_config.json`, `artifacts/feature_ablation.json`, `artifacts/cv_results.json`, and `artifacts/test_evaluation.json`.
- **Sections Finalized:**
  - Executive Summary
  - 1. Problem Statement & Scope (≤ 10-day resolved population, cohort temporal split, immature exclusions)
  - 2. Data Description (exact partition counts, UTC date ranges, 22-column inventory & missingness)
  - 3. EDA Key Charts & Leakage Audit (`fig1`–`fig5` embedded & interpreted; full column/temporal/fit/test-isolation leakage audit)
  - 4. Method (leak-free pipeline, 5-fold embargoed time-ordered CV table, Stage 2 feature ablation, Stage 3 tuning & parsimony freeze)
  - 5. Cross-Validation Results (full 10-row comparison table + per-fold MAE progression)
  - 6. One-Time Held-Out Test Results (`val_mature`, `n = 213` across all 7 metrics vs. `baseline_median` and `baseline_mean`, CV-to-test consistency check, `fig6` embedded)
  - 7. Error Analysis (segmented tables by `project_id` and `task_type_standard` with `n < 20` reliability flags, unseen-category breakdown, top-10 worst cases with diagnostic interpretation, `fig7` embedded)
  - 8. Model Packaging & Reproducibility (`artifacts/final_model.joblib` 96.0 KB round-trip `max |diff| = 0.0`, `predict_example.py` 5-row demo table, `experiment/eda_preprocessing.ipynb` 3 fresh-kernel deterministic runs)
  - 9. Limitations & Next Steps (honest caveats + future-cohort v2 roadmap with zero retuning on `val_mature`)
- **Automated Verification Passed (exit code `0`):**
  - Remaining `[To be populated` / `TBD` / `TODO` placeholders: **`0`**
  - Embedded Markdown image references verified on disk: **`7 / 7`** (`artifacts/figures/fig1_target_distribution.png` through `fig7_test_error_by_segment.png`)
  - Key referenced files/artifacts verified on disk: **`13 / 13`**
