# Data Cleaning & Quality Audit Report

**Base dataset:** `Data/final-clean.csv` (`1,542` rows, `25` columns, SHA-256 `fb023f745acea4329cb157ab286a2f6e7cd33be37e0de742ecfc21f6f4f32dd9`)
**Pre-filtered reference audited:** `machine-learning/dataset.csv` (`1,767` rows, SHA-256 `4a2229afe70675746c5872460473ba3416a332a68d162520f4fc21293f1d9898`)
**Target definition (preserved):** `actual_completion_duration_days = (resolved_at - prediction_at).dt.total_seconds() / 86400`

## 1. Previous Cleaning Audit
- `Data/final-clean.csv` was created by `experiment/experiment_task_types_and_priorities.ipynb` using **per-`(task_type, Priority)` 1.5×IQR target filtering across the entire 1,767-row dataset before chronological splitting**, removing **225 rows** (150 mature training, 24 mature validation, 12 immature training, 10 immature validation, and 29 quarantined historical evaluation rows).
- **Approved decision:** Retain `Data/final-clean.csv` as the active base dataset. All downstream validation numbers therefore represent **previously IQR-filtered tasks** rather than the full unfiltered task population.

## 2. Cohort Isolation & Basic Data Quality Checks
- **Historical quarantine:** `237` frozen historical evaluation IDs from `machine-learning/cohort_plan.json` were isolated immediately before development cleaning (`1,305` development rows retained).
- **Integrity checks on `1,305` development rows:**
  - Exact duplicate rows: `0`; duplicate normalized `issue_key`s: `0`.
  - Invalid timestamps: `0`; chronological order violations (`start < created` or `resolved < start`): `0`.
  - Negative, infinite, or zero-second durations: `0`.
  - Target accuracy: max `|stored - recomputed|` = `5.000e-09` days (exact up to floating-point precision).
  - Missing developer IDs (`assignee_id`): `0`; missing titles: `0`.
  - Missing descriptions: `594` (`45.52%`) — retained as valid title-only tasks.
  - Raw `task_type` inconsistencies fixed via canonical mapping: `3` rows `'bug' -> 'Bug Fix'`, `1` row `'Dependency upgrade' -> 'Dependency'`.
- **Label maturity:** `2` training candidates (`OAK-12033`, `OFBIZ-13314`) and `4` validation candidates (`OAK-12262`, `OAK-12259`, `OAK-12287`, `TAP5-2834`) resolved after their partition cutoffs and are excluded from mature splits.

## 3. Short-Duration Tasks
- `<= 1 minute`: `68` (5.21%)
- `<= 1 hour`: `259` (19.85%)
- `< 1 day`: `782` (59.92%)
- All legitimate short-duration tasks are retained. Short times are not assumed erroneous; possible explanations include quick fixes, local work before status update, or potentially AI-assisted development (unverified).

## 4. Long-Duration & Suspected Reopened Tasks
- **Confirmed reopened tasks:** `0`. Local CSVs have no status-transition changelogs or reopen counts, `artifacts/phase3-recovery/` is absent in this checkout, and `0` titles/descriptions mention reopening.
- **Approved training-only rule (`non_epic_gt_90d_train_only`):** Flag and temporarily exclude from `train_filtered.csv` mature training tasks with `duration > 90 days` AND `task_type_standard != "Epic"`.
- **Result on mature training (`n = 1,072`):**
  - **Suspected reopened/stalled (excluded from `train_filtered.csv` only):** `1` task (`TAP5-2771`, 147.73 days, Dependency, Low, *"Upgrade to Spock 2.3"*).
  - **Legitimate long-duration tasks retained:** `3` Epics > 90 days (`OAK-11047` 174.99d, `OAK-11216` 128.86d, `OAK-11044` 116.74d) and `15` tasks between 20 and 90 days.
  - **Validation (`n = 227`, max 22.92 days):** Never filtered by duration.
- **Limitation:** Without tracker changelogs, this rule is a duration/type proxy only. Both `train_all_eligible.csv` (`1,072`) and `train_filtered.csv` (`1,071`) are preserved for future ablation experiments.

## 5. Generated Artifacts
- `data_preparation/artifacts/cleaned_data.csv` (`1,305` rows)
- `data_preparation/artifacts/suspected_reopened_tasks.csv` (`1` row)
- `data_preparation/artifacts/excluded_records.csv` (`244` ledger rows)
- `data_preparation/artifacts/cleaning_summary.csv`
- Figures: `01_previous_cleaning_audit.png`, `01_short_duration_analysis.png`, `01_long_duration_investigation.png`
