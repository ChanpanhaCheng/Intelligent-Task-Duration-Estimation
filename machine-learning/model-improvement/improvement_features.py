"""Fit the experiment's feature blocks and score raw work-start snapshots."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ML = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ML / "text-feature-comparison"), str(ML)]

from preprocessing import (  # noqa: E402
    CATEGORY_FEATURES, PRIORITY_MAPPING, TYPE_MAPPING, _categories, _clean_text,
    _column, _projects, _string, _timestamp,
)
from preprocessing_features import FeaturePreprocessor  # noqa: E402
from shared.data_preprocessing import TEXT, historical_features  # noqa: E402
from shared.feature_engineering import TFIDF_WEIGHT, VOCABULARY_LIMITS  # noqa: E402

NUMERIC = (
    "assignee_average_completion_days", "log_prior_completed_tasks",
    "start_day_of_week", "start_month", "is_weekend",
)
FEATURES = {
    "Structured": ("Structured",),
    "TF-IDF": ("TF-IDF",),
    "MiniLM": ("MiniLM",),
    "TF-IDF + MiniLM": ("TF-IDF", "MiniLM"),
    "TF-IDF + Structured": ("TF-IDF", "Structured"),
    "MiniLM + Structured": ("MiniLM", "Structured"),
    "TF-IDF + MiniLM + Structured": ("TF-IDF", "MiniLM", "Structured"),
}
MODEL_CACHE = ML.parent / "artifacts/preprocessing/model_cache"
CACHE = ML.parent / "artifacts/model-improvement/embeddings"


def with_history(rows, outcomes):
    result = rows.join(historical_features(rows, outcomes), validate="one_to_one")
    starts = result["prediction_at"].dt
    return result.assign(
        log_prior_completed_tasks=np.log1p(result["prior_completed_tasks_used"]),
        start_day_of_week=starts.dayofweek,
        start_month=starts.month,
        is_weekend=starts.dayofweek.ge(5).astype(int),
    )


def embed(rows, encoder):
    blocks = {}
    truncation = {}
    for field in TEXT:
        texts = rows[field].tolist()
        vectors, counts = encoder._encode(texts, CACHE)
        vectors[rows[field].eq("").to_numpy()] = 0
        blocks[field] = vectors
        truncation[field] = int((counts > encoder.embedding_config["max_sequence_length"]).sum())
    return blocks, truncation


def make_encoder(offline, model_cache=MODEL_CACHE):
    encoder = FeaturePreprocessor(model_cache_dir=str(model_cache), local_files_only=offline)
    encoder.embedding_config_ = encoder.embedding_config
    return encoder


class FeatureBlocks:
    """Learn corpus and tabular statistics from one training subset."""

    def __init__(self, blocks):
        self.blocks = blocks

    def fit(self, rows):
        if "Structured" in self.blocks:
            self.categories = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
            self.categories.fit(rows[CATEGORY_FEATURES])
            self.scaler = StandardScaler().fit(rows[list(NUMERIC)])
        if "TF-IDF" in self.blocks:
            self.vectorizers = {}
            for field, limit in VOCABULARY_LIMITS.items():
                vectorizer = TfidfVectorizer(
                    ngram_range=(1, 2), max_features=limit, min_df=2,
                    sublinear_tf=True, norm="l2", dtype=np.float32,
                )
                try:
                    self.vectorizers[field] = vectorizer.fit(rows[field])
                except ValueError as error:
                    if not str(error).startswith(("empty vocabulary", "After pruning, no terms remain")):
                        raise
        return self

    def transform(self, rows, embeddings=None):
        # Dense zeroes preserve true lexical absences for XGBoost.
        blocks = {}
        if "Structured" in self.blocks:
            categories = self.categories.transform(rows[CATEGORY_FEATURES])
            widths = np.cumsum([len(values) for values in self.categories.categories_])
            numbers = self.scaler.transform(rows[list(NUMERIC)]).astype(np.float32)
            blocks["Structured"] = {
                **dict(zip(CATEGORY_FEATURES, np.split(categories, widths[:-1], axis=1))),
                **dict(zip(NUMERIC, np.hsplit(numbers, len(NUMERIC)))),
            }
        if "TF-IDF" in self.blocks:
            blocks["TF-IDF"] = {
                field: vectorizer.transform(rows[field]).toarray() * np.float32(TFIDF_WEIGHT)
                for field, vectorizer in self.vectorizers.items()
            }
        if "MiniLM" in self.blocks:
            blocks["MiniLM"] = embeddings
        return blocks


def assemble(blocks, variant):
    matrices = []
    groups = {}
    start = 0
    for block in FEATURES[variant]:
        for field, matrix in blocks[block].items():
            width = matrix.shape[1]
            groups[f"{block} / {field}"] = slice(start, start + width)
            matrices.append(matrix)
            start += width
    return np.column_stack(matrices), groups


def prepare_requests(raw):
    """Normalize snapshot fields using exactly the training mappings."""
    rows = pd.DataFrame(index=raw.index)
    rows["issue_key"] = _string(_column(raw, "issue_key")).str.upper()
    starts = raw["prediction_at"] if "prediction_at" in raw else _column(raw, "actual_start_date")
    rows["prediction_at"] = _timestamp(starts)
    if rows["prediction_at"].isna().any() or rows["issue_key"].eq("").any():
        raise ValueError("Each estimate requires an issue key and a valid work-start timestamp.")
    project = _string(_column(raw, "project_id"))
    rows["project_id"] = project.mask(project.eq(""), _projects(rows["issue_key"])).fillna("")
    rows["assignee_id"] = _string(_column(raw, "assignee_id"))
    rows[TEXT[0]] = _column(raw, "title").map(_clean_text)
    rows[TEXT[1]] = _column(raw, "Description").map(_clean_text)
    rows["task_type_standard"] = _categories(_column(raw, "task_type"), TYPE_MAPPING, "Other")
    rows["priority_standard"] = _categories(_column(raw, "Priority"), PRIORITY_MAPPING, "Unknown")
    return rows


def predict_days(model, matrix, target):
    values = model.predict(matrix)
    if target == "log1p":
        values = np.expm1(values)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite duration prediction.")
    return np.maximum(values, 0), int(np.count_nonzero(values < 0))


class DurationPipeline:
    """Inference package with a frozen, pre-holdout completion store."""

    def __init__(self, model, preprocessor, variant, target, outcomes, fit_before, encoder):
        self.model = model
        self.preprocessor = preprocessor
        self.variant = variant
        self.target = target
        self.outcomes = outcomes
        self.fit_before = fit_before
        self.encoder = encoder

    def predict(self, raw):
        rows = prepare_requests(raw)
        if rows["prediction_at"].lt(self.fit_before).any():
            raise ValueError("Requests must start at or after the model's training cutoff.")
        if "Structured" in FEATURES[self.variant]:
            rows = with_history(rows, self.outcomes)
        embeddings = embed(rows, self.encoder)[0] if self.encoder is not None else None
        matrix, _ = assemble(self.preprocessor.transform(rows, embeddings), self.variant)
        return predict_days(self.model, matrix, self.target)[0]
