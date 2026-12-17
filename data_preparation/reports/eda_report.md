# Exploratory Data Analysis (EDA) Report

**Input dataset:** `data_preparation/artifacts/cleaned_data.csv` (derived from `Data/final-clean.csv`; 237 quarantined historical evaluation IDs excluded)
**Analyzed mature development cohort:** `1,299` tasks (`1,072` mature train, `227` mature validation)
**Target:** `actual_completion_duration_days` (elapsed calendar days from `prediction_at` to `resolved_at`)

## 1. Target Distribution
- **Mature Train (`n = 1,072`):** min `0.000022`d, Q1 `0.080`d, **median `0.659`d**, **mean `2.974`d**, Q3 `2.885`d, P95 `11.637`d, max `174.99`d, std `9.986`d, skewness `11.53` (reduced to `1.36` under `log1p`).
- **Mature Validation (`n = 227`):** min `0.000040`d, **median `0.731`d**, **mean `2.239`d**, max `22.92`d.
- **Six Duration Groups (Mature Train / Mature Validation):**
  - `< 1 hour`: 208 (19.4%) / 51 (22.47%)
  - `1 hr to < 1 day`: 446 (41.6%) / 77 (33.92%)
  - `1 to < 3 days`: 164 (15.3%) / 49 (21.59%)
  - `3 to < 7 days`: 148 (13.81%) / 28 (12.33%)
  - `7 to < 20 days`: 87 (8.12%) / 19 (8.37%)
  - `>= 20 days`: 19 (1.77%) / 3 (1.32%)

## 2. Task Characteristics & Feature Associations
- **Description presence:** In mature train, tasks with descriptions (`n = 550`) have median `0.645`d vs `0.675`d for title-only tasks (`n = 522`).
- **Top numeric Spearman associations (mature train; correlation != causation):**
  - `priority_value`: `rho = 0.1492`
  - `start_month`: `rho = -0.0802`
  - `title_length_chars`: `rho = 0.0584`
  - `description_length_words`: `rho = 0.0404`
  - `days_created_to_prediction`: `rho = 0.0267`
- **Category imbalance:** `apache_jackrabbit_oak` (62.78%) and `apache_sling` (25.28%) dominate training; `Normal` (67.54%) and `Low` (26.31%) dominate priority.

## 3. Developer Performance
- Mature training covers `49` unique developers; `19` have fewer than 3 completed tasks.
- Mature validation covers `23` developers, of whom `5` (6 tasks) are unseen in training — requiring fallback logic and `handle_unknown='ignore'` encoding.
- Developer duration distributions differ markedly by task mix and time period; longer durations reflect task scope/complexity rather than lower productivity.

## 4. Outlier Analysis (Mature Train)
- Unique tasks flagged by at least one statistical/domain method: `101` (9.42%), led by Global 1.5×IQR (101) and Global 3.0×IQR (56).
- Broad IQR rules would remove dozens of legitimate multi-week tasks. The approved rule (`non-Epic > 90 days`) removes only `1` task (`TAP5-2771`, 147.73d), lowering training mean from `2.9738`d to `2.8386`d while leaving median nearly unchanged (`0.6588`d -> `0.6564`d).

## 5. Saved EDA Figures
- `02_target_distribution.png`, `02_duration_buckets.png`, `02_task_characteristics_categories.png`, `02_text_and_wait_time.png`, `02_developer_performance.png`, `02_developer_temporal_trends.png`, `02_outlier_boxplots.png`, `02_outlier_methods_comparison.png`, `02_correlations_and_missingness.png`, `02_temporal_drift.png`
