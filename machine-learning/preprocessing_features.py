"""Training-fitted tabular features and frozen text embeddings."""

import hashlib
import json
import tempfile
from importlib.metadata import version
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.utils.validation import check_is_fitted


MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EMBEDDING_DIMENSION = 384
TOKEN_LIMIT = 256
TEXT_COLUMN = "combined_text"
CATEGORICAL_COLUMNS = ("task_type_standard", "average_source")
PRIORITY_COLUMN = "priority_standard"
PRIORITY_ORDER = ("Lowest", "Low", "Normal", "High", "Highest")
NUMERICAL_COLUMNS = ("has_description", "title_word_count", "description_word_count")
START_COLUMNS = ("start_day_of_week", "start_month", "is_weekend")
HISTORY_COLUMNS = ("assignee_average_completion_days", "prior_completed_tasks_used")


class FeaturePreprocessor(TransformerMixin, BaseEstimator):
    """Transform prediction-time features while preserving their original index.

    Inputs are already standardized by the pipeline's feature engineering step.
    Missing history uses a fixed zero with the separate source and count features.
    All other numeric imputation and nominal vocabularies are fitted on training.
    """

    def __init__(
        self,
        priority_encoding="onehot",
        include_start_features=True,
        batch_size=32,
        device="cpu",
        model_cache_dir=None,
        local_files_only=False,
    ):
        self.priority_encoding = priority_encoding
        self.include_start_features = include_start_features
        self.batch_size = batch_size
        self.device = device
        self.model_cache_dir = model_cache_dir
        self.local_files_only = local_files_only

    @property
    def embedding_config(self):
        """Return settings that define the frozen Sentence Transformer features."""
        return dict(getattr(self, "embedding_config_", self._embedding_settings()))

    def _embedding_settings(self):
        return {
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "embedding_dimension": EMBEDDING_DIMENSION,
            "max_sequence_length": TOKEN_LIMIT,
            "normalize_embeddings": True,
            "precision": "float32",
            "batch_size": self.batch_size,
            "device": self.device,
            "backend": "torch",
            "truncation_side": "right",
            "input_column": TEXT_COLUMN,
        }

    def _prepare_tabular(self, frame):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("FeaturePreprocessor expects an engineered pandas DataFrame.")
        numerical = NUMERICAL_COLUMNS + (START_COLUMNS if self.include_start_features else ())
        categorical = CATEGORICAL_COLUMNS + (PRIORITY_COLUMN,)
        required = (*numerical, *HISTORY_COLUMNS, *categorical, TEXT_COLUMN)
        missing = set(required).difference(frame.columns)
        if missing:
            raise ValueError(f"Missing engineered feature columns: {sorted(missing)}")

        tabular = frame.loc[:, [*numerical, *HISTORY_COLUMNS, *categorical]].copy()
        for column in (*numerical, *HISTORY_COLUMNS):
            numeric = pd.to_numeric(tabular[column], errors="coerce").astype("float64")
            tabular[column] = numeric.replace([np.inf, -np.inf], np.nan)
        for column in categorical:
            tabular[column] = (
                tabular[column].astype("string").fillna("Unknown").replace("", "Unknown")
            )
        return tabular

    def fit(self, X, y=None):
        if not isinstance(self.batch_size, int) or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        tabular = self._prepare_tabular(X)
        numerical = NUMERICAL_COLUMNS + (START_COLUMNS if self.include_start_features else ())
        nominal = list(CATEGORICAL_COLUMNS)
        transformers = [
            ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), list(numerical)),
            (
                "history",
                SimpleImputer(strategy="constant", fill_value=0, keep_empty_features=True),
                list(HISTORY_COLUMNS),
            ),
        ]
        if self.priority_encoding == "onehot":
            nominal.append(PRIORITY_COLUMN)
        elif self.priority_encoding == "ordinal":
            transformers.append(
                (
                    "ordinal",
                    OrdinalEncoder(
                        categories=[list(PRIORITY_ORDER)],
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                    [PRIORITY_COLUMN],
                )
            )
        else:
            raise ValueError("priority_encoding must be 'onehot' or 'ordinal'.")
        transformers.append(
            ("nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominal)
        )
        self.tabular_ = ColumnTransformer(transformers, verbose_feature_names_out=False).fit(tabular)
        self.embedding_config_ = self._embedding_settings()
        self.__dict__.pop("_model", None)
        return self

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "tabular_")
        dimension = self.embedding_config_["embedding_dimension"]
        embedding_names = [f"embedding_{index:03d}" for index in range(dimension)]
        return np.append(self.tabular_.get_feature_names_out(), embedding_names)

    def _load_model(self):
        if not hasattr(self, "_model"):
            from sentence_transformers import SentenceTransformer

            config = self.embedding_config
            model = SentenceTransformer(
                config["model_id"],
                revision=config["revision"],
                device=config["device"],
                cache_folder=self.model_cache_dir,
                local_files_only=self.local_files_only,
                backend=config["backend"],
                trust_remote_code=False,
                model_kwargs={"use_safetensors": True},
            )
            embedding_dimension = getattr(model, "get_embedding_dimension", None)
            if embedding_dimension is None:
                embedding_dimension = model.get_sentence_embedding_dimension
            if (
                model.max_seq_length != config["max_sequence_length"]
                or embedding_dimension() != config["embedding_dimension"]
                or model.tokenizer.truncation_side != config["truncation_side"]
            ):
                raise ValueError("The loaded Sentence Transformer differs from the embedding configuration.")
            self._model = model
        return self._model

    def __getstate__(self):
        state = super().__getstate__()
        state.pop("_model", None)
        return state

    def _cache_path(self, cache_dir, texts):
        runtime = {
            package: version(package)
            for package in ("sentence-transformers", "transformers", "tokenizers", "torch")
        }
        cache_key = json.dumps([self.embedding_config, runtime, texts], ensure_ascii=False)
        digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
        return Path(cache_dir) / f"{digest}.npz"

    def _encode(self, texts, cache_dir):
        config = self.embedding_config
        dimension = config["embedding_dimension"]
        if not texts:
            return np.empty((0, dimension), dtype=np.float32), np.zeros(0, dtype=np.int64)
        cache_path = self._cache_path(cache_dir, texts) if cache_dir is not None else None
        if cache_path is not None and cache_path.is_file():
            try:
                with np.load(cache_path, allow_pickle=False) as cache:
                    embeddings, token_counts = cache["embeddings"], cache["token_counts"]
                if (
                    embeddings.shape == (len(texts), dimension)
                    and embeddings.dtype == np.float32
                    and np.isfinite(embeddings).all()
                    and token_counts.shape == (len(texts),)
                    and token_counts.dtype == np.int64
                    and (token_counts >= 0).all()
                ):
                    return embeddings, token_counts
            except (BadZipFile, EOFError, KeyError, OSError, ValueError):
                # Rebuild unreadable cache entries using the same pinned model.
                pass

        model = self._load_model()
        token_counts = []
        batch_size = config["batch_size"]
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            tokens = model.tokenizer(batch, truncation=False, return_length=True, verbose=False)
            token_counts.extend(tokens["length"])
        token_counts = np.asarray(token_counts, dtype=np.int64)
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=config["normalize_embeddings"],
            precision=config["precision"],
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=cache_path.parent, delete=False) as temporary:
                temporary_path = Path(temporary.name)
                try:
                    np.savez_compressed(temporary, embeddings=embeddings, token_counts=token_counts)
                    temporary.close()
                    temporary_path.replace(cache_path)
                finally:
                    temporary_path.unlink(missing_ok=True)
        return embeddings, token_counts

    def encode_texts(self, texts):
        """Return frozen row-wise vectors and token counts without fitting tabular features."""
        return self._encode(texts, cache_dir=None)

    def transform(self, X, cache_dir=None):
        check_is_fitted(self, "tabular_")
        tabular_input = self._prepare_tabular(X)
        if len(X):
            tabular = self.tabular_.transform(tabular_input).astype(np.float32, copy=False)
        else:
            tabular = np.empty((0, len(self.tabular_.get_feature_names_out())), dtype=np.float32)
        texts = X[TEXT_COLUMN].astype("string").fillna("").str.strip().tolist()
        embeddings, token_counts = self._encode(texts, cache_dir)
        dimension = self.embedding_config_["embedding_dimension"]
        token_limit = self.embedding_config_["max_sequence_length"]
        if embeddings.shape != (len(X), dimension) or token_counts.shape != (len(X),):
            raise ValueError("Embeddings or token counts do not match the input row count.")
        truncated = int(np.count_nonzero(token_counts > token_limit))
        self.last_truncation_ = {
            "rows": len(X),
            "truncated_rows": truncated,
            "truncated_percent": 100 * truncated / len(X) if len(X) else 0.0,
            "maximum_input_tokens": int(token_counts.max(initial=0)),
            "token_limit": token_limit,
        }
        features = np.concatenate([tabular, embeddings], axis=1)
        if not np.isfinite(features).all():
            raise ValueError("Transformed features must contain only finite numerical values.")
        return pd.DataFrame(features, index=X.index, columns=self.get_feature_names_out())
