"""Reusable leak-free data loading, cohort splitting, and preprocessing pipeline.

Designed for the Intelligent Task Duration Estimation project using the
10-day dataset (`Data/cleaned_data_max10days.csv`) and the mature cohort split
(`train_mature` -> train, `val_mature` -> test; immature cohorts excluded).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "Data" / "cleaned_data_max10days.csv"
TARGET = "actual_completion_duration_days"
RANDOM_STATE = 42

# Strictly leak-free prediction-time base feature groups
BASE_NUM_COLS: list[str] = [
    "priority_value",
    "has_description",
    "days_created_to_prediction",
    "prediction_hour",
    "is_weekend",
    "title_words",
    "description_words",
]

BASE_CAT_COLS: list[str] = [
    "project_id",
    "task_type_standard",
    "assignee_id",
    "prediction_month",
    "prediction_weekday",
]

TEXT_RAW_COLS: list[str] = [
    "title_clean",
    "description_clean",
]

FEATURE_SETS: tuple[str, ...] = (
    "base",
    "text_meta",
    "tfidf",
    "text_meta_tfidf",
)

TEXT_META_CONTINUOUS_COLS: list[str] = [
    "title_chars",
    "description_chars",
    "title_avg_word_len",
    "title_upper_ratio",
]

TEXT_META_BINARY_COLS: list[str] = [
    "title_has_digit",
    "kw_upgrade_dep",
    "kw_fix_bug",
    "kw_test_ci",
    "kw_doc",
    "kw_refactor",
    "has_url",
    "has_code_block",
]

TEXT_META_COLS: list[str] = TEXT_META_CONTINUOUS_COLS + TEXT_META_BINARY_COLS

TEXT_COMBINED_COL: str = "text_combined"

TEXT_KEYWORD_PATTERNS: dict[str, str] = {
    "kw_upgrade_dep": r"\b(?:upgrade|bump|update|version|dependency|dependencies|maven|pom|plugin|release)\b",
    "kw_fix_bug": r"\b(?:fix|bug|error|npe|nullpointer|exception|fail|failure|broken|crash|issue)\b",
    "kw_test_ci": r"\b(?:test|tests|testing|junit|jenkins|ci|flaky|mock|coverage|integration)\b",
    "kw_doc": r"\b(?:doc|docs|documentation|readme|javadoc|typo|comment|changelog|site)\b",
    "kw_refactor": r"\b(?:refactor|clean|cleanup|remove|deprecate|deprecated|unused|rename|simplify)\b",
    "has_url": r"https?://",
    "has_code_block": r"(?:\{code|\{noformat|```|stacktrace|at org\.|at java\.)",
}

# Columns excluded from model inputs (audit trail)
LEAKAGE_COLS: tuple[str, ...] = (
    "resolved_at",
    "Resolution",
    "suspected_reopened_flag",
)
IDENTIFIER_AND_SPLIT_COLS: tuple[str, ...] = (
    "issue_key",
    "cohort_partition",
    "created_at",
    "prediction_at",
    TARGET,
)
REDUNDANT_COLS: tuple[str, ...] = (
    "task_type",
    "Priority",
    "priority_standard",
    "title",
    "Description",
    "description_missing",
)

DEFAULT_CAP_EXCLUDE: tuple[str, ...] = (
    "priority_value",
    "has_description",
    "is_weekend",
)

ALL_CAP_EXCLUDE: tuple[str, ...] = DEFAULT_CAP_EXCLUDE + tuple(TEXT_META_BINARY_COLS)

REQUIRED_RAW_COLS: tuple[str, ...] = (
    "issue_key",
    "project_id",
    "assignee_id",
    "created_at",
    "prediction_at",
    "resolved_at",
    "task_type_standard",
    "priority_value",
    "title_clean",
    "description_clean",
    "has_description",
    "days_created_to_prediction",
    TARGET,
    "cohort_partition",
)


class OutlierCapper(BaseEstimator, TransformerMixin):
    """Clip numeric columns to lower/upper bounds learned strictly in fit().

    Parameters
    ----------
    method : {None, "percentile", "iqr"}, default=None
        Capping strategy. `None` acts as a no-op passthrough.
    percentiles : tuple of (float, float), default=(0.01, 0.99)
        Lower and upper quantiles when `method="percentile"`.
    factor : float, default=1.5
        IQR multiplier when `method="iqr"`.
    exclude : iterable of str, default=()
        Column names exempted from clipping (e.g., ordinal/binary indicators).
    """

    def __init__(
        self,
        method: str | None = None,
        percentiles: tuple[float, float] = (0.01, 0.99),
        factor: float = 1.5,
        exclude: Iterable[str] = (),
    ) -> None:
        self.method = method
        self.percentiles = percentiles
        self.factor = factor
        self.exclude = exclude

    def _to_dataframe(self, X: Any, columns: np.ndarray | None = None) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X.copy()
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if columns is None:
            cols = [f"x{i}" for i in range(arr.shape[1])]
        else:
            cols = list(columns)
        return pd.DataFrame(arr, columns=cols)

    def fit(self, X: Any, y: Any = None) -> "OutlierCapper":
        df = self._to_dataframe(X)
        self.n_features_in_ = df.shape[1]
        self.feature_names_in_ = np.asarray(df.columns, dtype=object)

        if self.method is None:
            low = pd.Series(-np.inf, index=df.columns, dtype=float)
            high = pd.Series(np.inf, index=df.columns, dtype=float)
        elif self.method == "percentile":
            low = df.quantile(self.percentiles[0]).astype(float)
            high = df.quantile(self.percentiles[1]).astype(float)
        elif self.method == "iqr":
            q1 = df.quantile(0.25).astype(float)
            q3 = df.quantile(0.75).astype(float)
            iqr = q3 - q1
            low = q1 - self.factor * iqr
            high = q3 + self.factor * iqr
        else:
            raise ValueError("method must be None, 'percentile', or 'iqr'")

        for col in self.exclude:
            if col in df.columns:
                low[col] = -np.inf
                high[col] = np.inf

        self.lower_ = low
        self.upper_ = high
        return self

    def transform(self, X: Any) -> pd.DataFrame | np.ndarray:
        check_is_fitted(self, attributes=["lower_", "upper_", "feature_names_in_"])
        is_df = isinstance(X, pd.DataFrame)
        df = self._to_dataframe(X, columns=self.feature_names_in_)
        clipped = df.clip(lower=self.lower_, upper=self.upper_, axis=1)
        if is_df:
            clipped.index = X.index
            return clipped
        return clipped.to_numpy(dtype=float)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, attributes=["feature_names_in_"])
        return self.feature_names_in_


class TextColumnSqueezer(BaseEstimator, TransformerMixin):
    """Picklable transformer converting a 1-column DataFrame/array into a 1D string array.

    Required before `TfidfVectorizer` inside a `ColumnTransformer` / `Pipeline`
    so text inputs (including NaN/None values) are safely squeezed without lambdas.
    """

    def fit(self, X: Any, y: Any = None) -> "TextColumnSqueezer":
        self.is_fitted_ = True
        return self

    def transform(self, X: Any) -> np.ndarray:
        check_is_fitted(self, attributes=["is_fitted_"])
        if isinstance(X, pd.DataFrame):
            if X.shape[1] != 1:
                raise ValueError(
                    f"TextColumnSqueezer expects a single text column, got shape {X.shape}"
                )
            series = X.iloc[:, 0]
        elif isinstance(X, pd.Series):
            series = X
        else:
            arr = np.asarray(X, dtype=object)
            if arr.ndim == 2:
                if arr.shape[1] != 1:
                    raise ValueError(
                        f"TextColumnSqueezer expects a single text column, got shape {arr.shape}"
                    )
                arr = arr[:, 0]
            series = pd.Series(arr)
        return series.fillna("").astype(str).to_numpy(dtype=object)


class SafeTruncatedSVD(BaseEstimator, TransformerMixin):
    """Picklable TruncatedSVD wrapper that safely caps n_components on small folds."""

    def __init__(
        self,
        n_components: int = 20,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None) -> "SafeTruncatedSVD":
        n_samples, n_features = X.shape
        max_valid = min(n_samples - 1, n_features - 1)
        if max_valid < 1:
            self.svd_ = None
            self.n_components_ = n_features
            return self
        effective_components = min(int(self.n_components), max_valid)
        self.svd_ = TruncatedSVD(
            n_components=effective_components,
            random_state=self.random_state,
        )
        self.svd_.fit(X)
        self.n_components_ = effective_components
        return self

    def transform(self, X: Any) -> np.ndarray:
        check_is_fitted(self, attributes=["n_components_"])
        if self.svd_ is None:
            return X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)
        return self.svd_.transform(X)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, attributes=["n_components_"])
        return np.asarray([f"svd_{i}" for i in range(self.n_components_)], dtype=object)


def _parse_utc_iso(series: pd.Series) -> pd.Series:
    """Parse ISO-8601 timestamps (with or without fractional seconds) to UTC."""
    return pd.to_datetime(series, utc=True, format="ISO8601")


def resolve_data_path(path: str | Path | None = None) -> Path:
    """Resolve the path to `cleaned_data_max10days.csv` cleanly."""
    if path is not None:
        resolved = Path(path)
        if not resolved.exists():
            raise FileNotFoundError(f"Dataset not found at: {resolved}")
        return resolved

    candidates = [
        DATA_PATH,
        Path("Data/cleaned_data_max10days.csv"),
        Path("../Data/cleaned_data_max10days.csv"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(
        "Could not locate cleaned_data_max10days.csv in expected locations: "
        + ", ".join(str(c) for c in candidates)
    )


def load_raw_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load `cleaned_data_max10days.csv` and validate required schema."""
    csv_path = resolve_data_path(path)
    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_RAW_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {missing}")
    return df


def split_cohort_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split dataset using the causal cohort partition.

    Maps:
      - `train_mature` -> `train_df` (sorted by `prediction_at`, `issue_key`)
      - `val_mature`   -> `test_df`  (sorted by `prediction_at`, `issue_key`)
      - `train_immature`, `val_immature` -> excluded from train/test, reported in summary

    Note: `split_summary_dict` intentionally excludes target statistics so
    inspecting split metadata never exposes test labels.
    """
    work = df.copy()
    work["_created_dt"] = _parse_utc_iso(work["created_at"])
    work["_prediction_dt"] = _parse_utc_iso(work["prediction_at"])
    work["_resolved_dt"] = _parse_utc_iso(work["resolved_at"])

    partitions_summary: dict[str, dict[str, Any]] = {}
    all_partitions = ["train_mature", "val_mature", "train_immature", "val_immature"]
    extra_partitions = [
        p for p in work["cohort_partition"].dropna().unique() if p not in all_partitions
    ]
    for part in all_partitions + sorted(extra_partitions):
        grp = work[work["cohort_partition"] == part]
        partitions_summary[part] = {
            "rows": int(len(grp)),
            "pct_of_total": round(100.0 * len(grp) / len(work), 2) if len(work) else 0.0,
            "created_at_min": grp["_created_dt"].min().isoformat() if len(grp) else None,
            "created_at_max": grp["_created_dt"].max().isoformat() if len(grp) else None,
            "prediction_at_min": grp["_prediction_dt"].min().isoformat() if len(grp) else None,
            "prediction_at_max": grp["_prediction_dt"].max().isoformat() if len(grp) else None,
            "resolved_at_min": grp["_resolved_dt"].min().isoformat() if len(grp) else None,
            "resolved_at_max": grp["_resolved_dt"].max().isoformat() if len(grp) else None,
        }

    train_work = (
        work[work["cohort_partition"] == "train_mature"]
        .sort_values(["_prediction_dt", "issue_key"], kind="mergesort")
        .reset_index(drop=True)
    )
    test_work = (
        work[work["cohort_partition"] == "val_mature"]
        .sort_values(["_prediction_dt", "issue_key"], kind="mergesort")
        .reset_index(drop=True)
    )

    overlap_keys = set(train_work["issue_key"]).intersection(set(test_work["issue_key"]))
    if overlap_keys:
        raise ValueError(f"Train/test issue_key overlap detected: {len(overlap_keys)} keys")

    if len(train_work) > 0 and len(test_work) > 0:
        val_min_pred = test_work["_prediction_dt"].min()
        train_max_pred = train_work["_prediction_dt"].max()
        train_max_res = train_work["_resolved_dt"].max()
        resolved_after_val_start = int((train_work["_resolved_dt"] > val_min_pred).sum())
        pred_on_or_after_val_start = int((train_work["_prediction_dt"] >= val_min_pred).sum())
        gap_hours = (val_min_pred - train_max_res).total_seconds() / 3600.0
    else:
        resolved_after_val_start = 0
        pred_on_or_after_val_start = 0
        gap_hours = None
        train_max_pred = None
        train_max_res = None
        val_min_pred = None

    helper_cols = ["_created_dt", "_prediction_dt", "_resolved_dt"]
    train_df = train_work.drop(columns=helper_cols).copy()
    test_df = test_work.drop(columns=helper_cols).copy()

    split_summary: dict[str, Any] = {
        "total_rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "excluded_immature_rows": int(len(df) - len(train_df) - len(test_df)),
        "partitions": partitions_summary,
        "issue_key_overlap": len(overlap_keys),
        "train_max_prediction_at": train_max_pred.isoformat() if train_max_pred is not None else None,
        "train_max_resolved_at": train_max_res.isoformat() if train_max_res is not None else None,
        "test_min_prediction_at": val_min_pred.isoformat() if val_min_pred is not None else None,
        "train_resolved_after_test_start": resolved_after_val_start,
        "train_prediction_on_or_after_test_start": pred_on_or_after_val_start,
        "causal_gap_hours": round(gap_hours, 4) if gap_hours is not None else None,
        "raw_columns": list(df.columns),
    }

    return train_df, test_df, split_summary


def load_train_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load ONLY the mature training split (`train_mature`).

    Use this entry point during model development and CV so test data
    (`val_mature`) is never loaded or touched.
    """
    df = load_raw_data(path)
    train_df, _, _ = split_cohort_data(df)
    return train_df


def build_features(
    df: pd.DataFrame,
    include_text_raw: bool = False,
) -> pd.DataFrame:
    """Build strictly leak-free prediction-time features (row-wise only).

    All features are derived solely from information available at `prediction_at`
    for each individual row. No cross-row aggregations, target-derived fields,
    or post-completion columns (`resolved_at`, `Resolution`, `suspected_reopened_flag`)
    are used.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame (e.g., `train_df` or `test_df`).
    include_text_raw : bool, default=False
        If True, appends `title_clean` and `description_clean` (with NaN filled
        as empty string) for downstream text-feature / TF-IDF ablation.
    """
    created = _parse_utc_iso(df["created_at"])
    predicted = _parse_utc_iso(df["prediction_at"])

    title_clean = df["title_clean"].fillna("").astype(str)
    desc_clean = df["description_clean"].fillna("").astype(str)

    # Use precomputed days_created_to_prediction if present, else compute from timestamps
    if "days_created_to_prediction" in df.columns:
        days_wait = pd.to_numeric(df["days_created_to_prediction"], errors="coerce")
    else:
        days_wait = (predicted - created).dt.total_seconds() / 86400.0

    # Derive has_description deterministically if absent
    if "has_description" in df.columns:
        has_desc = pd.to_numeric(df["has_description"], errors="coerce").astype("Int64")
    else:
        has_desc = (desc_clean.str.strip().str.len() > 0).astype("Int64")

    features = pd.DataFrame(index=df.index)
    # Numeric features (BASE_NUM_COLS)
    features["priority_value"] = pd.to_numeric(df["priority_value"], errors="coerce").astype(float)
    features["has_description"] = has_desc.astype(float)
    features["days_created_to_prediction"] = days_wait.astype(float)
    features["prediction_hour"] = predicted.dt.hour.astype(float)
    features["is_weekend"] = (predicted.dt.weekday >= 5).astype(float)
    features["title_words"] = title_clean.str.split().str.len().astype(float)
    features["description_words"] = desc_clean.str.split().str.len().astype(float)

    # Categorical features (BASE_CAT_COLS)
    features["project_id"] = df["project_id"].astype("object")
    features["task_type_standard"] = df["task_type_standard"].astype("object")
    features["assignee_id"] = df["assignee_id"].astype("object")
    features["prediction_month"] = predicted.dt.month.astype(str).astype("object")
    features["prediction_weekday"] = predicted.dt.day_name().astype("object")

    if include_text_raw:
        features["title_clean"] = title_clean
        features["description_clean"] = desc_clean

    # Safety assertion: ensure zero forbidden leakage columns ever sneak in
    forbidden_present = set(features.columns).intersection(
        set(LEAKAGE_COLS) | {TARGET, "cohort_partition", "issue_key"}
    )
    if forbidden_present:
        raise RuntimeError(f"Leakage columns detected in feature matrix: {forbidden_present}")

    return features


def build_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the 12 leak-free base tabular features (7 numeric + 5 categorical)."""
    return build_features(df, include_text_raw=False)


def _compute_text_meta_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly row-wise deterministic metadata & keyword features from text."""
    title_clean = df["title_clean"].fillna("").astype(str)
    desc_clean = df["description_clean"].fillna("").astype(str)
    combined_lower = (title_clean + " " + desc_clean).str.lower()

    meta = pd.DataFrame(index=df.index)
    title_chars = title_clean.str.len().astype(float)
    desc_chars = desc_clean.str.len().astype(float)
    title_words = title_clean.str.split().str.len().astype(float)

    meta["title_chars"] = title_chars
    meta["description_chars"] = desc_chars
    meta["title_avg_word_len"] = np.where(title_words > 0, title_chars / np.maximum(title_words, 1.0), 0.0)

    # Fraction of alphabetic characters in title_clean that are uppercase
    alpha_counts = title_clean.str.count(r"[A-Za-z]").astype(float)
    upper_counts = title_clean.str.count(r"[A-Z]").astype(float)
    meta["title_upper_ratio"] = np.where(alpha_counts > 0, upper_counts / np.maximum(alpha_counts, 1.0), 0.0)

    meta["title_has_digit"] = title_clean.str.contains(r"\d", regex=True).astype(float)

    for col_name, pattern in TEXT_KEYWORD_PATTERNS.items():
        meta[col_name] = combined_lower.str.contains(pattern, regex=True).astype(float)

    return meta[TEXT_META_COLS]


def build_feature_set(
    df: pd.DataFrame,
    feature_set: str = "base",
) -> pd.DataFrame:
    """Build one of the candidate leak-free feature sets for CV ablation.

    Parameters
    ----------
    df : pd.DataFrame
        Input slice (e.g., training fold or validation fold). All features are
        computed strictly row-wise with zero cross-row statistics.
    feature_set : {"base", "text_meta", "tfidf", "text_meta_tfidf"}, default="base"
        - `"base"`: 12 base tabular features (7 numeric + 5 categorical).
        - `"text_meta"`: base + 12 deterministic row-wise text metadata & keyword flags.
        - `"tfidf"`: base + `text_combined` (`title_clean + " " + description_clean`)
          for fold-internal TF-IDF vectorization.
        - `"text_meta_tfidf"`: `text_meta` + `text_combined`.
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {FEATURE_SETS}, got {feature_set!r}")

    features = build_base_features(df)

    if feature_set in ("text_meta", "text_meta_tfidf"):
        text_meta = _compute_text_meta_features(df)
        features = pd.concat([features, text_meta], axis=1)

    if feature_set in ("tfidf", "text_meta_tfidf"):
        title_clean = df["title_clean"].fillna("").astype(str).str.strip()
        desc_clean = df["description_clean"].fillna("").astype(str).str.strip()
        features[TEXT_COMBINED_COL] = (title_clean + " " + desc_clean).str.strip()

    forbidden_present = set(features.columns).intersection(
        set(LEAKAGE_COLS) | {TARGET, "cohort_partition", "issue_key"}
    )
    if forbidden_present:
        raise RuntimeError(f"Leakage columns detected in feature matrix: {forbidden_present}")

    return features


def make_base_preprocessor(
    num_cols: Sequence[str] | None = None,
    cat_cols: Sequence[str] | None = None,
    cap_method: str | None = None,
    scale_numeric: bool = True,
    cap_percentiles: tuple[float, float] = (0.01, 0.99),
    iqr_factor: float = 1.5,
    cap_exclude: Iterable[str] = DEFAULT_CAP_EXCLUDE,
    sparse_output: bool = False,
) -> ColumnTransformer:
    """Create an UNFITTED sklearn ColumnTransformer for base tabular features.

    Designed to be placed inside an sklearn `Pipeline` so all imputation,
    outlier capping, scaling, and one-hot encoding statistics are fitted
    strictly inside each training fold.
    """
    selected_num = list(BASE_NUM_COLS if num_cols is None else num_cols)
    selected_cat = list(BASE_CAT_COLS if cat_cols is None else cat_cols)

    num_steps: list[tuple[str, Any]] = [
        ("impute", SimpleImputer(strategy="median")),
        (
            "cap",
            OutlierCapper(
                method=cap_method,
                percentiles=cap_percentiles,
                factor=iqr_factor,
                exclude=tuple(cap_exclude),
            ),
        ),
    ]
    if scale_numeric:
        num_steps.append(("scale", StandardScaler()))

    numeric_pipeline = Pipeline(num_steps)
    categorical_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=sparse_output,
                ),
            ),
        ]
    )

    transformers = []
    if selected_num:
        transformers.append(("num", numeric_pipeline, selected_num))
    if selected_cat:
        transformers.append(("cat", categorical_pipeline, selected_cat))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.3 if sparse_output else 0.0,
    )
    if not sparse_output:
        numeric_pipeline.set_output(transform="pandas")
        categorical_pipeline.set_output(transform="pandas")
        preprocessor.set_output(transform="pandas")
    return preprocessor


def make_preprocessor(
    feature_set: str = "base",
    cap_method: str | None = None,
    scale_numeric: bool = True,
    tfidf_max_features: int = 100,
    tfidf_ngram_range: tuple[int, int] = (1, 2),
    tfidf_min_df: int = 3,
    tfidf_svd_components: int | None = None,
    sparse_output: bool = False,
    cap_percentiles: tuple[float, float] = (0.01, 0.99),
    iqr_factor: float = 1.5,
    cap_exclude: Iterable[str] | None = None,
) -> ColumnTransformer:
    """Create an UNFITTED ColumnTransformer matching `build_feature_set(df, feature_set)`.

    All statistics—imputation medians/modes, outlier bounds, scalers, one-hot
    vocabularies, TF-IDF vocabularies/IDF weights, and optional TruncatedSVD
    projections—are fitted strictly inside each CV training fold.

    Parameters
    ----------
    feature_set : {"base", "text_meta", "tfidf", "text_meta_tfidf"}, default="base"
        Candidate feature set to preprocess.
    cap_method : {None, "percentile", "iqr"}, default=None
        Optional numeric outlier capping strategy.
    scale_numeric : bool, default=True
        Whether to apply `StandardScaler` to numeric features.
    tfidf_max_features : int, default=100
        Maximum TF-IDF vocabulary size (used when `feature_set` includes `"tfidf"`).
    tfidf_ngram_range : tuple of (int, int), default=(1, 2)
        N-gram range for `TfidfVectorizer`.
    tfidf_min_df : int, default=3
        Minimum document frequency in the training fold for `TfidfVectorizer`.
    tfidf_svd_components : int or None, default=None
        If set, applies `SafeTruncatedSVD(n_components=..., random_state=42)`
        after TF-IDF inside the fold.
    sparse_output : bool, default=False
        If False, returns a dense numeric matrix (pandas DataFrame for non-TF-IDF
        sets; dense float ndarray for TF-IDF sets) compatible with both linear
        models and `HistGradientBoostingRegressor`. If True, allows sparse CSR output.
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {FEATURE_SETS}, got {feature_set!r}")

    effective_exclude = ALL_CAP_EXCLUDE if cap_exclude is None else tuple(cap_exclude)
    num_cols = list(BASE_NUM_COLS)
    if feature_set in ("text_meta", "text_meta_tfidf"):
        num_cols = num_cols + list(TEXT_META_COLS)
    cat_cols = list(BASE_CAT_COLS)

    if feature_set in ("base", "text_meta"):
        return make_base_preprocessor(
            num_cols=num_cols,
            cat_cols=cat_cols,
            cap_method=cap_method,
            scale_numeric=scale_numeric,
            cap_percentiles=cap_percentiles,
            iqr_factor=iqr_factor,
            cap_exclude=effective_exclude,
            sparse_output=sparse_output,
        )

    # Feature sets including TF-IDF ("tfidf" or "text_meta_tfidf")
    num_steps: list[tuple[str, Any]] = [
        ("impute", SimpleImputer(strategy="median")),
        (
            "cap",
            OutlierCapper(
                method=cap_method,
                percentiles=cap_percentiles,
                factor=iqr_factor,
                exclude=effective_exclude,
            ),
        ),
    ]
    if scale_numeric:
        num_steps.append(("scale", StandardScaler()))
    numeric_pipeline = Pipeline(num_steps)

    categorical_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=sparse_output,
                ),
            ),
        ]
    )

    text_steps: list[tuple[str, Any]] = [
        ("squeeze", TextColumnSqueezer()),
        (
            "tfidf",
            TfidfVectorizer(
                max_features=tfidf_max_features,
                ngram_range=tfidf_ngram_range,
                min_df=tfidf_min_df,
                sublinear_tf=True,
                stop_words="english",
            ),
        ),
    ]
    if tfidf_svd_components is not None:
        text_steps.append(
            (
                "svd",
                SafeTruncatedSVD(
                    n_components=tfidf_svd_components,
                    random_state=RANDOM_STATE,
                ),
            )
        )
    text_pipeline = Pipeline(text_steps)

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols),
            ("text", text_pipeline, [TEXT_COMBINED_COL]),
        ],
        remainder="drop",
        sparse_threshold=0.3 if sparse_output else 0.0,
    )
