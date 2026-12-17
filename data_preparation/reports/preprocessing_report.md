# Data Preprocessing Report

**Source cleaned dataset:** `data_preparation/artifacts/cleaned_data.csv` (`1,305` development rows from `Data/final-clean.csv`; `237` quarantined historical evaluation IDs isolated)
**Model target scope:** One shared regression model across all developers and task types
**Primary target:** `actual_completion_duration_days` (with optional `target_log1p = log1p(y)`, inverted via `expm1`)

## 1. Chronological Splits & Cross-Validation
- **Validation start cutoff (UTC):** `2025-12-09T15:21:45.567000+00:00`
- **Development end cutoff (UTC):** `2026-06-30T12:08:33.001000+00:00`
- **Partitions (with label maturity):**
  - `train_all_eligible.csv`: `1,072` rows (`2` immature training rows excluded)
  - `train_filtered.csv`: `1,071` rows (`1` suspected reopened/stalled non-Epic > 90d task excluded: `TAP5-2771`, 147.73d)
  - `validation.csv`: `227` rows (`4` immature validation rows excluded; **0** records filtered on target duration)
- **5 Expanding Chronological CV Folds:** Built inside mature training using `TimeSeriesSplit(n_splits=5)` on unique start timestamps, enforcing `resolved_at < fold_cutoff` and refitting all preprocessing (causal developer history, median imputers, scalers, one-hot encoders, and TF-IDF vocabularies) inside every fold.
- **Quarantine & holdout:** `266` frozen historical evaluation IDs (`237` in `Data/final-clean.csv`) are untouched; prospective holdout (`2027-01-01` to `2027-04-01` UTC) remains uncollected and preserved.

## 2. Engineered Feature Summary
- **Task features:** `task_type_standard`, `priority_standard`, `priority_ordinal`, `project_id`, `assignee_id`, `title_clean`, `description_clean`, `title_length_words`, `title_length_chars`, `description_length_words`, `description_length_chars`, `has_description`, `description_missing`.
- **Time features:** `start_day_of_week`, `start_month`, `start_hour`, `is_weekend`, `days_created_to_prediction`.
- **Strictly causal developer historical features (global `assignee_id`, `min_history=3`, `recent_k=5`):**
  - `assignee_completed_tasks`, `assignee_task_type_completed_tasks`, `assignee_mean_duration`, `assignee_median_duration`, `assignee_std_duration`, `assignee_recent_mean_duration`, `assignee_recent_median_duration`, `assignee_task_type_median`, `assignee_history_source`, `assignee_task_type_source`.
  - Direct assignee history covers `88.1%` of training tasks and `93.4%` of validation tasks; remaining rows use documented past-only `task_type -> project -> global` fallbacks (with `0` NaNs in validation).
  - **`assignee_current_workload` excluded:** Cannot be reliably reconstructed from a completed-only, previously IQR-filtered export because unresolved and 225 IQR-dropped long tasks are missing.

## 3. Text & Categorical Preprocessing
- **Technical text preservation:** Normalized HTML/Unicode while preserving dotted package names, Maven artifacts, version numbers, and hyphenated identifiers. Blank descriptions stay `""` (never injected as `"missing"`).
- **TF-IDF & MiniLM readiness:** Training-only `TfidfVectorizer` built `800` title features and `1200` description features (total transformed matrix shape: train `(1072, 2097)`, val `(227, 2097)`). `text_for_minilm` formats `"Title: ... Description: ..."` cleanly for future MiniLM embeddings.
- **Unseen categories:** `OneHotEncoder(handle_unknown="ignore")` cleanly handled validation's unseen `task_type_standard='Wish'` (1 row) and 5 unseen `assignee_id`s (6 rows) without error.

## 4. Known Limitations & Provenance Disclosures
1. **Prior target-based IQR filtering:** `Data/final-clean.csv` removed 225 rows before splitting (including 24 mature validation rows), so validation reflects previously IQR-filtered tasks.
2. **Snapshot provenance (Configuration B caveat):** `artifacts/phase3-recovery/` is not on disk locally, so mutable fields (`title`, `Description`, `task_type`, `Priority`, `assignee_id`) come from export snapshots rather than changelog-verified work-start values.
3. **No model training performed:** Ready for user review before Phase 5 / baseline + shared ML model training.
