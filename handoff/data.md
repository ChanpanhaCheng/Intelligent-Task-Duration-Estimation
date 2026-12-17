# Data Engineer Handoff — Stage 1 (`handoff/data.md`)

**Role:** Member 1 (Data Engineer)
**Dataset:** `Data/cleaned_data_max10days.csv` (1,221 rows × 22 raw columns)
**Target:** `actual_completion_duration_days` (supervised regression, UTC days from `prediction_at` to `resolved_at`)
**Active Split:** `SPLIT_METHOD = "cohort"` (`train_mature` -> Train, `val_mature` -> Test; immature partitions excluded)
**Random Seed:** `42`
**Strict Test-Isolation Rule:** `val_mature` target values (`actual_completion_duration_days`) were **never** inspected, plotted, or summarized in any analysis, chart, or decision below.

---

## 1. What Was Done & Files Created / Changed

| File | Action | Purpose |
|---|---|---|
| `ml_pipeline/__init__.py` | Created | Package exports for the shared data & preprocessing API |
| `ml_pipeline/data_pipeline.py` | Created | Reusable leak-free data loader, cohort splitter, prediction-time feature builder (`build_base_features` & `build_features(include_text_raw=...)`), top-level `OutlierCapper` (joblib-safe), and unfitted `make_base_preprocessor` `ColumnTransformer` |
| `experiment/eda_preprocessing.ipynb` | Updated & executed | Pointed to `Data/cleaned_data_max10days.csv` (relative path with fallback), removed legacy `final-clean.csv` columns, set `SPLIT_METHOD = "cohort"`, moved splitting before all EDA so plots/stats run on `train_mature` only, verified top-to-bottom in a fresh Python 3.11 IPython kernel |
| `artifacts/figures/fig1_target_distribution.png` | Created | Training-only raw vs `log1p` target distribution |
| `artifacts/figures/fig2_duration_by_project.png` | Created | Training-only completion duration by `project_id` |
| `artifacts/figures/fig3_duration_by_task_type.png` | Created | Training-only completion duration by `task_type_standard` |
| `artifacts/figures/fig4_duration_by_assignee.png` | Created | Training-only workload concentration & duration heterogeneity across top 15 active assignees (`n >= 10`) |
| `artifacts/figures/fig5_feature_correlations.png` | Created | Training-only Pearson & Spearman correlation matrices of numeric features + target |
| `handoff/data.md` | Created | This Stage 1 handoff document |

---

## 2. Dataset Splits, Row Counts, Date Ranges & Columns

### 2.1 Cohort Partition Breakdown (All 4 Partitions — No Test Target Stats)

All timestamps parsed with `pd.to_datetime(..., utc=True, format="ISO8601")` (0 parse nulls across all 1,221 rows).

| `cohort_partition` | Role | Rows | % of Total | `created_at` (min -> max UTC) | `prediction_at` (min -> max UTC) | `resolved_at` (min -> max UTC) |
|---|---|---:|---:|---|---|---|
| `train_mature` | **Train** | **1,005** | 82.31% | `2024-01-02T07:39:56Z` -> `2025-12-08T15:50:41Z` | `2024-01-05T09:42:12.290Z` -> `2025-12-09T08:00:16.487Z` | `2024-01-05T13:30:26.790Z` -> `2025-12-09T11:33:52.253Z` |
| `val_mature` | **Test (held out)** | **213** | 17.44% | `2024-10-21T08:31:18Z` -> `2026-06-30T07:30:17Z` | `2025-12-09T15:21:45.567Z` -> `2026-06-30T07:43:13.454Z` | `2025-12-09T15:35:29.542Z` -> `2026-06-30T12:01:02.424Z` |
| `train_immature` | Excluded | **1** | 0.08% | `2025-12-05T14:21:22Z` -> `2025-12-05T14:21:22Z` | `2025-12-08T14:49:40.126Z` -> `2025-12-08T14:49:40.126Z` | `2025-12-14T15:48:35.426Z` -> `2025-12-14T15:48:35.426Z` |
| `val_immature` | Excluded | **2** | 0.16% | `2026-06-14T15:07:21Z` -> `2026-06-29T15:09:52Z` | `2026-06-25T16:40:57.785Z` -> `2026-06-29T15:09:57.499Z` | `2026-07-01T04:20:11.900Z` -> `2026-07-01T04:22:30.773Z` |
| **Total** | | **1,221** | **100.00%** | | | |

- Excluded immature keys:
  - `train_immature`: `OAK-12033` (started `2025-12-08`, resolved `2025-12-14` — crosses into the validation window).
  - `val_immature`: `OAK-12259`, `OAK-12287` (resolved `2026-07-01` — after the development window cutoff).
- Deterministic ordering: Both `train_df` and `test_df` are sorted by `(prediction_at_utc, issue_key)` with reset indices.

### 2.2 Column Lists

- **All 22 Raw Columns (present in every partition):**
  `issue_key`, `project_id`, `assignee_id`, `created_at`, `prediction_at`, `resolved_at`, `Resolution`, `task_type`, `task_type_standard`, `Priority`, `priority_standard`, `priority_value`, `title`, `title_clean`, `Description`, `description_clean`, `has_description`, `description_missing`, `days_created_to_prediction`, `actual_completion_duration_days`, `cohort_partition`, `suspected_reopened_flag`.
- **12 Leak-Free Base Features (`build_base_features` -> `X_train`: `(1005, 12)`, `X_test`: `(213, 12)`):**
  - `BASE_NUM_COLS` (7): `priority_value`, `has_description`, `days_created_to_prediction`, `prediction_hour`, `is_weekend`, `title_words`, `description_words`
  - `BASE_CAT_COLS` (5): `project_id`, `task_type_standard`, `assignee_id`, `prediction_month`, `prediction_weekday`
- **Optional Raw Text Columns (`build_features(df, include_text_raw=True)` -> 14 cols):** adds `title_clean` and `description_clean` (NaNs filled as `""`) for Stage 2 text-feature/TF-IDF ablation.
- **Preprocessed Output (`make_base_preprocessor`, default dense):** `X_train_prepared`: `(1005, 91)`, `X_test_prepared`: `(213, 91)` (7 scaled numeric + 84 one-hot columns: 7 `project_id` + 11 `task_type_standard` + 47 `assignee_id` + 12 `prediction_month` + 7 `prediction_weekday`).

---

## 3. Full Leakage Audit Results

### 3.1 Column-by-Column Leakage & Redundancy Audit

| Column(s) | Status | Audit Evidence & Decision |
|---|---|---|
| `resolved_at` | **DROPPED (Leakage)** | Post-completion timestamp. Verified on `train_mature`: `max |actual_completion_duration_days - (resolved_at - prediction_at)/86400| = 1.78e-15`. Used solely for causal split audit. |
| `Resolution` | **DROPPED (Leakage)** | Post-completion closure status (`Fixed`, `Implemented`, `workflow::complete` in `train_mature`). Not available at `prediction_at`. |
| `suspected_reopened_flag` | **DROPPED (Target-Derived Leakage & Constant)** | Verified in `data_preparation/01_data_cleaning.ipynb` (Cell 13): computed as `(cohort_partition == "train_mature") & (actual_completion_duration_days > 90.0) & (task_type_standard != "Epic")`. Uses BOTH target and split indicator! Also constant `0` across all 1,221 rows in the 10-day file. |
| `cohort_partition` | **DROPPED (Split Label)** | Partition label used only to split train/test. |
| `issue_key` | **DROPPED (Identifier)** | 1,221 unique keys across 1,221 rows (0 duplicates). Identifier only. |
| `actual_completion_duration_days` | **TARGET** | Regression label; excluded from `X`. |
| `created_at`, `prediction_at` | **RAW DROPPED (Derived Kept)** | Raw timestamps excluded from `X`; used only to compute row-wise prediction-time features (`days_created_to_prediction`, `prediction_month`, `prediction_weekday`, `prediction_hour`, `is_weekend`). Verified on `train_mature`: `max |days_created_to_prediction - (prediction_at - created_at)/86400| = 2.84e-14`, `min = 2.66e-05` (> 0). |
| `task_type` | **DROPPED (Redundant)** | Unstandardized duplicate of `task_type_standard` (2 rows in `train_mature` have `bug` -> `Bug Fix`). Keep `task_type_standard`. |
| `Priority`, `priority_standard` | **DROPPED (Redundant)** | Verified `Priority == priority_standard` on 100% of rows and exact 1-to-1 bijection with ordinal `priority_value` (`Lowest=1`, `Low=2`, `Normal=3`, `High=4`, `Highest=5`). Keep `priority_value`. |
| `description_missing` | **DROPPED (Redundant)** | Verified `has_description + description_missing == 1` on 100% of rows. Keep `has_description`. |
| `title`, `Description` | **DROPPED (Redundant)** | Uncleaned copies (`title == title_clean` on 99.43% of rows; `Description == description_clean` on 99.59% of rows). Use `title_clean` and `description_clean` for word counts and optional text ablation. |

### 3.2 Train/Test Overlap & Temporal Cutoff Verification

- **Row duplicates:** `0` exact duplicate rows across all 1,221 records.
- **`issue_key` overlap (`train_mature` vs `val_mature`):** `0` (1,005 unique train keys, 213 unique test keys).
- **Strict causal separation:**
  - `train_mature max(prediction_at)` = `2025-12-09T08:00:16.487+00:00`
  - `train_mature max(resolved_at)`   = `2025-12-09T11:33:52.253+00:00`
  - `val_mature   min(prediction_at)` = `2025-12-09T15:21:45.567+00:00`
  - `train_mature` rows with `resolved_at > val_mature min(prediction_at)`: **`0`**
  - `train_mature` rows with `prediction_at >= val_mature min(prediction_at)`: **`0`**
  - Clean causal buffer between last training resolution and first test prediction: **`3.7981 hours`**.
- **Preprocessing fit audit:** `make_base_preprocessor()` returns an **unfitted** `ColumnTransformer`; inside `experiment/eda_preprocessing.ipynb` and all downstream CV pipelines, `fit_transform` runs exclusively on training folds and `transform` runs on validation/test folds. Verified finite outputs (`(1005, 91)` and `(213, 91)`) and joblib round-trip serialization.

---

## 4. Key EDA Charts & Findings (`train_mature` Only, n = 1,005)

All charts were generated exclusively from `train_mature` and saved to `artifacts/figures/`:

1. **`artifacts/figures/fig1_target_distribution.png`** — Completion duration is strongly right-skewed (`skew = 1.80`, `mean = 1.48 d` vs `median = 0.55 d`, IQR `0.07–1.98 d`), with `65.1%` (654/1,005) of tasks finishing within 1 day and `9.3%` (93/1,005) exceeding 5 days; `log1p` halves skewness to `0.92` (strongly supporting log-target modeling experiments).
2. **`artifacts/figures/fig2_duration_by_project.png`** — `apache_jackrabbit_oak` (`n = 636`, median `0.67 d`) and `apache_sling` (`n = 253`, median `0.23 d`) contribute `88.5%` of training tasks, while among sizable projects `apache_struts` (`n = 33`, median `2.37 d`, mean `2.43 d`) takes ~26× longer at the median than `apache_ofbiz` (`n = 62`, median `0.09 d`, mean `0.99 d`).
3. **`artifacts/figures/fig3_duration_by_task_type.png`** — Across the four high-volume task types (`n >= 100`), `Improvement` (`n = 184`, median `0.72 d`, mean `1.87 d`) and `Technical task` (`n = 250`, median `0.71 d`, mean `1.54 d`) have 2–3× higher median durations than `Bug Fix` (`n = 208`, median `0.37 d`) and `Task` (`n = 292`, median `0.22 d`).
4. **`artifacts/figures/fig4_duration_by_assignee.png`** — Workload is heavily concentrated—the top 2 assignees (`A0044`, `n = 314`; `A0025`, `n = 228`) handle `53.9%` of training tasks and the top 15 (`n >= 10`) handle `91.0%`—while median durations span from `<0.01 d` (`A0074`, `n = 15`) and `0.03 d` (`A0052`, `n = 74`) up to `2.37 d` (`A0033`, `n = 33`, 100% of `apache_struts`) and `2.91 d` (`A0066`, `n = 10`).
5. **`artifacts/figures/fig5_feature_correlations.png`** — Single numeric features show weak monotonic correlation with duration (strongest Spearman `|r|` is `priority_value` at `+0.114` and `has_description` at `-0.085`; strongest Pearson `r` is `title_words` at `+0.094`), indicating that categorical/assignee identity, nonlinear interactions, and text features must supply most predictive signal.

---

## 5. Import Contract & Usage Examples (`ml_pipeline/data_pipeline.py`)

### Exported Symbols
- **Constants:** `DATA_PATH`, `REPO_ROOT`, `TARGET = "actual_completion_duration_days"`, `RANDOM_STATE = 42`, `BASE_NUM_COLS`, `BASE_CAT_COLS`, `TEXT_RAW_COLS`, `DEFAULT_CAP_EXCLUDE`, `LEAKAGE_COLS`, `IDENTIFIER_AND_SPLIT_COLS`, `REDUNDANT_COLS`
- **Transformer:** `OutlierCapper(method=None, percentiles=(0.01, 0.99), factor=1.5, exclude=())` (top-level importable, joblib-serializable, supports DataFrames and ndarrays)
- **Functions:**
  - `load_raw_data(path=None) -> pd.DataFrame`
  - `split_cohort_data(df) -> tuple[pd.DataFrame, pd.DataFrame, dict]`
  - `load_train_data(path=None) -> pd.DataFrame` *(returns ONLY `train_mature`)*
  - `build_base_features(df) -> pd.DataFrame` *(12 leak-free features: `BASE_NUM_COLS + BASE_CAT_COLS`)*
  - `build_features(df, include_text_raw=False) -> pd.DataFrame` *(set `True` to include `title_clean`, `description_clean` for text ablation)*
  - `make_base_preprocessor(num_cols=None, cat_cols=None, cap_method=None, scale_numeric=True, cap_percentiles=(0.01, 0.99), iqr_factor=1.5, cap_exclude=DEFAULT_CAP_EXCLUDE, sparse_output=False) -> ColumnTransformer`

### Usage for Member 2 (`model-member` — NEVER load test data!)
```python
from sklearn.pipeline import Pipeline
from ml_pipeline.data_pipeline import (
    TARGET,
    RANDOM_STATE,
    BASE_NUM_COLS,
    BASE_CAT_COLS,
    load_train_data,
    build_base_features,
    build_features,
    make_base_preprocessor,
)

# 1. Load strictly train_mature (sorted by prediction_at, issue_key)
train_df = load_train_data()
X_train = build_base_features(train_df)          # 12 base features
y_train = train_df[TARGET].copy()

# 2. Wrap unfitted preprocessor inside Pipeline so CV fits inside each fold
pipe = Pipeline([
    ("pre", make_base_preprocessor(cap_method=None, scale_numeric=True)),
    ("model", your_estimator),
])

# 3. Optional text ablation (Stage 2):
X_train_with_text = build_features(train_df, include_text_raw=True)
```

### Usage for Member 3 (`eval-member` — final locked-model test evaluation only)
```python
from ml_pipeline.data_pipeline import (
    TARGET,
    load_raw_data,
    split_cohort_data,
    build_base_features,
    build_features,
)

df = load_raw_data()
train_df, test_df, split_summary = split_cohort_data(df)
X_train, y_train = build_base_features(train_df), train_df[TARGET]
X_test, y_test = build_base_features(test_df), test_df[TARGET]
```

---

## 6. Problems, Caveats & Recommendations for Next Members

1. **Unseen categories in `val_mature`:**
   - `assignee_id`: **6 unseen assignees** (`A0003`, `A0004`, `A0013`, `A0029`, `A0036`, `A0057`) affecting **7 / 213 test rows (3.29%)**.
   - `task_type_standard`: **1 unseen level** (`Wish`, `OFBIZ-13367`) affecting **1 / 213 test rows (0.47%)**.
   - `OneHotEncoder(handle_unknown="ignore")` handles these cleanly without errors; any custom target/frequency encoding or developer-history feature built in Stage 2/3 must include a safe fallback for unseen assignees/types and be fitted strictly inside CV folds.
2. **Missing descriptions shift across time:** `Description` / `description_clean` is missing in **50.3% (506/1,005)** of `train_mature` rows vs **32.4% (69/213)** of `val_mature` rows. `has_description` and `description_words = 0` capture this explicitly; text pipelines must handle empty strings cleanly.
3. **Heavy right skew & outliers in training features and target:**
   - `y_train` (`skew = 1.80`, `median = 0.55 d`, `mean = 1.48 d`): **strongly recommend testing `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)`** alongside raw-target models during CV.
   - `days_created_to_prediction` (`skew = 9.10`, 18.0% IQR outliers) and `description_words` (`skew = 6.65`, 9.2% IQR outliers): `OutlierCapper(method="percentile")` or `log1p` transform on skewed numerics is worth ablating inside CV for linear models.
4. **Mixed ISO-8601 timestamp format trap:** 10 rows in `resolved_at` omit fractional seconds (e.g., `2024-03-22 17:29:31+00:00`), causing pandas default `pd.to_datetime(..., errors="coerce")` to return `NaT`. Always pass `format="ISO8601"` (already handled inside `ml_pipeline/data_pipeline.py`).
5. **Chronological CV recommendation for `model-member`:** Because `train_df` is already sorted chronologically by `(prediction_at, issue_key)` and the held-out test set is a future cohort (`2025-12-09` to `2026-06-30`), consider `TimeSeriesSplit` or a chronological validation check alongside `KFold` to verify models generalize forward in time and don't overfit to rare assignees (26 of 47 training assignees have `< 5` tasks).
6. **Upstream provenance caveats (to note in final report):**
   - Jira/GitLab snapshot caveat: metadata/text fields reflect latest export snapshot without a local edit changelog.
   - `cleaned_data_max10days.csv` is a `<= 10`-day duration cohort derived from the cleaned development dataset (`Data/final-clean.csv`), so reported performance applies to tasks within the 10-day operational horizon.

---

## 7. Stage 2 — Candidate Text Features (`ml_pipeline/data_pipeline.py`)

Extended `ml_pipeline/data_pipeline.py` (with full backwards compatibility for `build_base_features` and `make_base_preprocessor`) to provide 4 candidate leak-free feature sets for time-ordered CV ablation by `model-member`. All tests and summary statistics below ran strictly on `load_train_data()` (`train_mature`, `n = 1,005`); `val_mature` was **never** loaded or touched.

### 7.1 Candidate Feature Sets (`FEATURE_SETS`)

`FEATURE_SETS = ("base", "text_meta", "tfidf", "text_meta_tfidf")`

| Feature Set | Raw Builder Output (`train_mature`) | Preprocessed Shape (`sparse_output=False`, `tfidf_max_features=100`, `svd=None`) | Preprocessed Shape (`tfidf_svd_components=20`) | Contents |
|---|---:|---:|---:|---|
| `"base"` | `(1005, 12)` | `(1005, 91)` (`DataFrame`) | n/a | 7 `BASE_NUM_COLS` + 5 `BASE_CAT_COLS` |
| `"text_meta"` | `(1005, 24)` | `(1005, 103)` (`DataFrame`) | n/a | `"base"` + 12 deterministic row-wise `TEXT_META_COLS` |
| `"tfidf"` | `(1005, 13)` | `(1005, 191)` (`ndarray`, or `csr_matrix` if `sparse_output=True`) | `(1005, 111)` (`ndarray`) | `"base"` + `text_combined` vectorized inside fold via `TfidfVectorizer` |
| `"text_meta_tfidf"` | `(1005, 25)` | `(1005, 203)` (`ndarray`, or `csr_matrix` if `sparse_output=True`) | `(1005, 123)` (`ndarray`) | `"text_meta"` + `text_combined` vectorized inside fold via `TfidfVectorizer` |

### 7.2 Row-Wise Text Metadata & Domain Keyword Features (`TEXT_META_COLS`, 12 cols)

All 12 features are 100% deterministic, row-wise transforms of `title_clean` and `description_clean` (zero cross-row statistics, zero nulls):

| Feature | Type | Definition | `train_mature` Summary (`n = 1,005`) |
|---|---|---|---|
| `title_chars` | Continuous | Character length of `title_clean` | mean `51.79`, median `47.00`, max `157.00` |
| `description_chars` | Continuous | Character length of `description_clean` (`0` if missing) | mean `334.01`, median `0.00`, max `19,671.00` |
| `title_avg_word_len` | Continuous | `title_chars / max(title_words, 1)` (captures long package/class identifiers) | mean `8.14`, median `7.60`, max `57.50` |
| `title_upper_ratio` | Continuous | Uppercase / alphabetic char ratio in `title_clean` (acronyms, e.g. `NPE`, `API`, `CLONE`) | mean `0.09`, median `0.09`, max `0.58` |
| `title_has_digit` | Binary (0/1) | `title_clean` contains `\d` (version numbers, CVE/ticket refs) | `269` (`26.8%`) |
| `kw_upgrade_dep` | Binary (0/1) | `\b(?:upgrade\|bump\|update\|version\|dependency\|dependencies\|maven\|pom\|plugin\|release)\b` | `326` (`32.4%`) |
| `kw_fix_bug` | Binary (0/1) | `\b(?:fix\|bug\|error\|npe\|nullpointer\|exception\|fail\|failure\|broken\|crash\|issue)\b` | `159` (`15.8%`) |
| `kw_test_ci` | Binary (0/1) | `\b(?:test\|tests\|testing\|junit\|jenkins\|ci\|flaky\|mock\|coverage\|integration)\b` | `156` (`15.5%`) |
| `kw_doc` | Binary (0/1) | `\b(?:doc\|docs\|documentation\|readme\|javadoc\|typo\|comment\|changelog\|site)\b` | `46` (`4.6%`) |
| `kw_refactor` | Binary (0/1) | `\b(?:refactor\|clean\|cleanup\|remove\|deprecate\|deprecated\|unused\|rename\|simplify)\b` | `291` (`29.0%`) |
| `has_url` | Binary (0/1) | `https?://` in `title_clean + " " + description_clean` | `133` (`13.2%`) |
| `has_code_block` | Binary (0/1) | `(?:\{code\|\{noformat\|\`\`\`\|stacktrace\|at org\.\|at java\.)` | `106` (`10.5%`) |

All binary flags in `TEXT_META_BINARY_COLS` are automatically included in `ALL_CAP_EXCLUDE` so `OutlierCapper` never clips binary indicators.

### 7.3 Fold-Internal TF-IDF & Picklable Helpers

- **`TextColumnSqueezer(BaseEstimator, TransformerMixin)`**: Top-level picklable transformer (no lambdas) that converts a 1-column DataFrame / Series / ndarray of `text_combined` into a 1D NaN-safe string array for `TfidfVectorizer`.
- **`SafeTruncatedSVD(n_components=20, random_state=42)`**: Top-level picklable `TruncatedSVD` wrapper that safely clamps `n_components` if a small CV training fold has fewer features/samples.
- **`make_preprocessor(...)` signature:**
  ```python
  make_preprocessor(
      feature_set="base",              # "base" | "text_meta" | "tfidf" | "text_meta_tfidf"
      cap_method=None,                 # None | "percentile" | "iqr"
      scale_numeric=True,
      tfidf_max_features=100,
      tfidf_ngram_range=(1, 2),
      tfidf_min_df=3,
      tfidf_svd_components=None,       # optional int, e.g. 20 for compact dense SVD
      sparse_output=False,             # False -> dense matrix (works directly with HGB & linear)
  )
  ```
- **TfidfVectorizer config inside fold:** `sublinear_tf=True`, `stop_words="english"`, `max_features`, `ngram_range`, `min_df` — strictly fitted inside each CV training fold only.

### 7.4 Verification Summary (Strictly on `train_mature`)

Verified across all 4 feature sets (9 configurations covering `cap_method=None/"percentile"`, `tfidf_svd_components=None/20`, and `sparse_output=False/True`):
- **Backwards compatibility:** `build_base_features(train_df)` equals `build_feature_set(train_df, "base")`; `make_base_preprocessor()` matches `make_preprocessor("base")`.
- **Train-only sub-split fit/transform (`700` fit -> `305` transform):** zero NaNs/infs, matching column counts (`81`, `93`, `181`, `101`, `193`, `113` across configs).
- **`sklearn.base.clone()` & `joblib.dump/load` round-trip:** passed (`atol=1e-12`) for both `Ridge` and `DenseTransformer + HistGradientBoostingRegressor` pipelines across all 9 configs.

### 7.5 Ready-to-Use Integration Snippet for `model-member` (`run_time_ordered_cv`)

```python
from functools import partial
from ml_pipeline.data_pipeline import (
    FEATURE_SETS,
    load_train_data,
    build_feature_set,
    make_preprocessor,
)
from ml_pipeline.models import run_time_ordered_cv

train_df = load_train_data()

for fset in FEATURE_SETS:
    res = run_time_ordered_cv(
        train_df=train_df,
        X_builder=partial(build_feature_set, feature_set=fset),
        preprocessor_factory=partial(make_preprocessor, feature_set=fset),
        n_splits=5,
    )
    # Keep text features ONLY if time-ordered CV improves over "base"!
```

---

## 8. Stage 6 — Clean Notebook Run & Reproducibility Verification (`experiment/eda_preprocessing.ipynb`)

Performed a full clean-kernel audit and reproducibility verification of `experiment/eda_preprocessing.ipynb` using Python 3.11 (`ipykernel` / `jupyter_client`) after Stages 3–5 locked `frozen_config.json`.

### 8.1 Final Feature Engineering Disposition (Per Stage 2/3 Time-Ordered CV & `frozen_config.json`)

- **KEPT — `feature_set = "tfidf"` (13 raw → 191 preprocessed columns on `train_mature`):**
  - 12 base prediction-time features (`7 BASE_NUM_COLS` + `5 BASE_CAT_COLS`) + `text_combined` (`title_clean + " " + description_clean`) transformed strictly inside training folds via `TfidfVectorizer(max_features=100, ngram_range=(1, 2), min_df=3, sublinear_tf=True, stop_words="english")` (`cap_method=None`, `scale_numeric=True`, `tfidf_svd_components=None`, `sparse_output=False`).
  - Improved tuned `hist_gbm_mae` 5-fold time-ordered CV MAE from `1.3362` (`base`) to `1.3200` (`-0.0162 d`, beating `baseline_median` `1.3633` by `-0.0434 d` / `+3.18%` across 4/5 folds) and cut RMSE from `2.2855` to `2.2035`.
- **DROPPED — `text_meta`, `text_meta_tfidf`, and standalone `tfidf_svd20`:**
  - Did not reliably improve time-ordered CV MAE over `"base"` / `"tfidf"` on the top candidate models (retained in `ml_pipeline/data_pipeline.py` only for ablation auditability; excluded from the frozen pipeline).

### 8.2 Path, Execution Order, Seed & Test-Label Isolation Fixes Applied

1. **Relative path portability (zero hardcoded paths):** Verified zero absolute paths (`C:\` / `D:\`) in cell sources; notebook resolves `Path("../Data/cleaned_data_max10days.csv")` with fallback `Path("Data/cleaned_data_max10days.csv")` and dynamically computes `REPO_ROOT` and `FIG_DIR = REPO_ROOT / "artifacts" / "figures"`.
2. **Dual RNG seeding:** Added `random.seed(RANDOM_STATE)` alongside `np.random.seed(RANDOM_STATE)` (`RANDOM_STATE = 42`) in Cell 2.
3. **Final `"tfidf"` preprocessor consistency:** Updated Sections 5–6 of `experiment/eda_preprocessing.ipynb` to import `build_feature_set` and `make_preprocessor` from `ml_pipeline.data_pipeline` and verify BOTH `[base]` (`12 → 91`) and the CV-selected `[tfidf]` (`13 → 191`, `vocab=100`) preprocessors fitted strictly on `train_mature` and transformed on `val_mature` features.
4. **Structural `y_test` isolation:** Immediately after splitting in Section 3, `TARGET` is dropped from `test_df` (`test_features_only_df = test_df_raw.drop(columns=[TARGET])`, deleting raw test references). Confirmed `y_test` does not exist in kernel globals (`y_test_exists == False`) and is never printed, plotted, or summarized anywhere in the notebook.
5. **Execution order:** Split happens in Section 3 strictly **before** all EDA (Section 4) and all preprocessing fits (Sections 5–6).

### 8.3 Fresh-Kernel Execution & Determinism Results

Executed all **26 cells (11 markdown + 15 code cells)** top-to-bottom in **3 independent brand-new restarted IPython kernels** with **0 errors/exceptions**:

| Verification Run | Working Directory (`cwd`) | Code Cells Executed | Execution Counts | Wall Time | Errors | `y_test` in Globals |
|---|---|---:|---|---:|---:|---|
| Run 1 | `experiment/` | 15 / 15 | `1..15` (sequential) | `8.41 s` | `0` | `False` |
| Run 2 *(saved canonical)* | `experiment/` | 15 / 15 | `1..15` (sequential) | `7.96 s` | `0` | `False` |
| Run 3 *(portability test)* | Repo root (`Intelligent-Task-Duration-Estimation/`) | 15 / 15 | `1..15` (sequential) | `7.92 s` | `0` | `False` |

**Bit-for-bit determinism across all 3 runs (`atol = 1e-12`, `rtol = 0.0`):**
- `[base]` shapes: `X_train (1005, 12) -> (1005, 91)`, `X_test (213, 12) -> (213, 91)` | L2 norms: `109.818031306339` (train), `56.886569757309` (test) | train sum: `5025.0000000000`.
- `[tfidf]` shapes: `X_train (1005, 13) -> (1005, 191)` (`vocab=100`), `X_test (213, 13) -> (213, 191)` | L2 norms: `113.973681172453` (train), `58.609571050752` (test) | sums: `6990.4229228678` (train), `1773.2443135861` (test).
- All 5 training-only EDA figures in `artifacts/figures/` regenerated cleanly with zero warnings or errors.
