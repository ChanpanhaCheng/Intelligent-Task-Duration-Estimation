"""Point-in-time history, text feature blocks, and saved-model inference."""

from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ML = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ML / "model-improvement"), str(ML / "text-feature-comparison")]

from improvement_features import NUMERIC, make_encoder, predict_days, with_history
from preprocessing import (
    CATEGORY_FEATURES, PRIORITY_MAPPING, TYPE_MAPPING, _categories, _clean_text,
    _column, _projects, _string, _timestamp,
)

TITLE, DESCRIPTION, COMBINED = "title_clean", "description_clean", "combined_text"
EXPERIMENTS = {
    "E1": ((TITLE,), False),
    "E2": ((COMBINED,), False),
    "E3": ((COMBINED,), True),
    "E4": ((TITLE, DESCRIPTION), True),
}
REPRESENTATIONS = ("TF-IDF", "MiniLM", "Hybrid")
TEXT_COUNTS = ("has_description", "description_length", "title_length")
LEXICAL_BUDGET = 1200
inference_encoder = lru_cache(maxsize=4)(make_encoder)


def text_features(rows):
    """Derive counts and combined text from normalized fields."""
    title = _string(rows[TITLE])
    description = _string(rows[DESCRIPTION])
    return rows.assign(**{
        TITLE: title,
        DESCRIPTION: description,
        COMBINED: (title + " " + description).str.strip(),
        "has_description": description.ne("").astype(int),
        "description_length": description.str.split().str.len(),
        "title_length": title.str.split().str.len(),
    })


def request_features(raw):
    starts = raw["prediction_at"] if "prediction_at" in raw else _column(raw, "actual_start_date")
    starts = _timestamp(starts)
    if starts.isna().any():
        raise ValueError("Each estimate requires a valid work-start timestamp.")
    issue_keys = _string(_column(raw, "issue_key")).str.upper()
    projects = _string(_column(raw, "project_id"))
    rows = pd.DataFrame({
        "prediction_at": starts,
        "project_id": projects.mask(projects.eq(""), _projects(issue_keys)).fillna(""),
        "assignee_id": _string(_column(raw, "assignee_id")),
        TITLE: _column(raw, "title").map(_clean_text),
        DESCRIPTION: _column(raw, "Description").map(_clean_text),
        "task_type_standard": _categories(_column(raw, "task_type"), TYPE_MAPPING, "Other"),
        "priority_standard": _categories(_column(raw, "Priority"), PRIORITY_MAPPING, "Unknown"),
    }, index=raw.index)
    return text_features(rows)


def embed_fields(rows, fields, encoder, cache=None):
    blocks, truncated = {}, {}
    dimension = encoder.embedding_config["embedding_dimension"]
    for field in fields:
        # Blank text never reaches MiniLM. Encode each distinct nonblank string once.
        codes, texts = pd.factorize(rows[field], sort=False)
        nonblank = np.asarray(texts != "")
        vectors, counts = encoder._encode(texts[nonblank].tolist(), cache)
        lookup = np.zeros((len(texts), dimension), dtype=np.float32)
        lookup[nonblank] = vectors
        blocks[field] = lookup[codes]
        over_limit = np.zeros(len(texts), dtype=bool)
        over_limit[nonblank] = counts > encoder.embedding_config["max_sequence_length"]
        truncated[field] = int(over_limit[codes].sum())
    return blocks, truncated


class TextPreprocessor:
    def __init__(self, experiment, representation):
        self.fields, count_features = EXPERIMENTS[experiment]
        self.numeric = (*NUMERIC, *TEXT_COUNTS) if count_features else NUMERIC
        self.representation = representation

    def fit(self, rows):
        self.categories = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
        self.categories.fit(rows[CATEGORY_FEATURES])
        self.scaler = StandardScaler().fit(rows[list(self.numeric)])
        self.vectorizers = {}
        if self.representation != "MiniLM":
            for field in self.fields:
                vectorizer = TfidfVectorizer(
                    ngram_range=(1, 2), max_features=LEXICAL_BUDGET // len(self.fields),
                    min_df=2, sublinear_tf=True, norm="l2", dtype=np.float32,
                )
                try:
                    self.vectorizers[field] = vectorizer.fit(rows[field])
                except ValueError as error:
                    if not str(error).lower().startswith(("empty vocabulary", "after pruning")):
                        raise
        return self

    def transform(self, rows, embeddings):
        matrices, names, groups = [], [], {}

        def append(group, matrix, labels):
            groups[group] = slice(len(names), len(names) + matrix.shape[1])
            matrices.append(matrix)
            names.extend(labels)

        categories = self.categories.transform(rows[CATEGORY_FEATURES])
        ends = np.cumsum([0, *map(len, self.categories.categories_)])
        category_names = self.categories.get_feature_names_out()
        for index, field in enumerate(CATEGORY_FEATURES):
            columns = slice(ends[index], ends[index + 1])
            append(field, categories[:, columns], category_names[columns])

        numeric = self.scaler.transform(rows[list(self.numeric)]).astype(np.float32)
        for index, field in enumerate(self.numeric):
            append(field, numeric[:, index:index + 1], [field])

        # Match modality scales and avoid doubling nominal weight in E4.
        weight = np.float32(len(self.fields) ** -0.5)
        for field, vectorizer in self.vectorizers.items():
            group = f"TF-IDF / {field}"
            append(group, vectorizer.transform(rows[field]).toarray() * weight,
                   [f"{group} / {word}" for word in vectorizer.get_feature_names_out()])
        if self.representation != "TF-IDF":
            for field in self.fields:
                group = f"MiniLM / {field}"
                block = embeddings[field]
                append(group, block * weight, [f"{group} / {i}" for i in range(block.shape[1])])
        return np.column_stack(matrices), names, groups


class DurationModel:
    """Score work-start snapshots, including a title and timestamp alone."""

    def __init__(self, model, preprocessor, scale, outcomes, cutoff):
        self.model = model
        self.preprocessor = preprocessor
        self.scale = scale
        self.outcomes = outcomes
        self.cutoff = cutoff

    def predict(self, raw, *, local_files_only=False, model_cache=None):
        if raw.empty:
            return np.array([], dtype=float)
        rows = request_features(raw.reset_index(drop=True))
        if rows["prediction_at"].lt(self.cutoff).any():
            raise ValueError("Requests must start at or after the training cutoff.")
        rows = with_history(rows, self.outcomes)
        embeddings = {}
        if self.preprocessor.representation != "TF-IDF":
            options = {"model_cache": model_cache} if model_cache is not None else {}
            embeddings, _ = embed_fields(
                rows, self.preprocessor.fields, inference_encoder(local_files_only, **options)
            )
        matrix, _, _ = self.preprocessor.transform(rows, embeddings)
        return predict_days(self.model, matrix, self.scale)[0]
