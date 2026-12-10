"""Create shared structured and frozen MiniLM features, plus optional TF-IDF."""

from time import perf_counter

import numpy as np
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from shared.data_preprocessing import CATEGORICAL, NUMERIC, TEXT
from preprocessing_features import EMBEDDING_DIMENSION, FeaturePreprocessor

VOCABULARY_LIMITS = dict(zip(TEXT, (2000, 4000)))
TFIDF_WEIGHT = 1 / np.sqrt(2)


class ComparisonFeatures:
    def __init__(self, hybrid, model_cache, offline):
        self.hybrid = hybrid
        self.encoder = FeaturePreprocessor(model_cache_dir=str(model_cache), local_files_only=offline)

    def fit(self, train):
        self.structured_ = ColumnTransformer([
            ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("history_days", StandardScaler(), NUMERIC[:1]),
            ("history_count", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), NUMERIC[1:]),
        ])
        # Keep the structured block identical across both branches.
        self.structured_.fit(train)
        self.encoder.embedding_config_ = self.encoder.embedding_config
        self.vectorizers_ = {}
        if self.hybrid:
            for field, limit in VOCABULARY_LIMITS.items():
                vectorizer = TfidfVectorizer(
                    ngram_range=(1, 2), max_features=limit, min_df=2,
                    sublinear_tf=True, norm="l2", dtype=np.float64,
                )
                tokens = vectorizer.build_analyzer()
                seen = set()
                for text in train[field]:
                    document = set(tokens(text))
                    if seen.intersection(document):
                        self.vectorizers_[field] = vectorizer.fit(train[field])
                        break
                    seen.update(document)
        return self

    def dimensions(self):
        check_is_fitted(self.structured_)
        categories = self.structured_.named_transformers_["categories"]
        dimensions = {f"minilm_{field}": EMBEDDING_DIMENSION for field in TEXT}
        dimensions.update({field: len(values) for field, values in zip(CATEGORICAL, categories.categories_)})
        dimensions.update(dict.fromkeys(NUMERIC, 1))
        if self.hybrid:
            for field in TEXT:
                vectorizer = self.vectorizers_.get(field)
                dimensions[f"tfidf_{field}"] = len(vectorizer.vocabulary_) if vectorizer else 0
        return dimensions

    def transform(self, rows, cache_dir=None):
        started = perf_counter()
        embeddings = []
        truncated = {}
        hits = 0
        for field in TEXT:
            texts = rows[field].tolist()
            cache_file = self.encoder._cache_path(cache_dir, texts) if cache_dir else None
            hits += int(cache_file is not None and cache_file.is_file())
            vectors, token_counts = self.encoder._encode(texts, cache_dir)
            if vectors.shape != (len(rows), EMBEDDING_DIMENSION):
                raise ValueError(f"Unexpected embedding shape for {field}: {vectors.shape}")
            # Blank text contributes no semantic or lexical signal.
            vectors[np.asarray(texts, dtype=str) == ""] = 0
            embeddings.append(vectors)
            truncated[field] = int((token_counts > self.encoder.embedding_config["max_sequence_length"]).sum())
        encoding_seconds = perf_counter() - started

        started = perf_counter()
        tabular = self.structured_.transform(rows)
        if sparse.issparse(tabular):
            tabular = tabular.toarray()
        common = np.column_stack([*embeddings, tabular])
        matrix = common
        if self.hybrid:
            lexical = [
                vectorizer.transform(rows[field]).multiply(TFIDF_WEIGHT)
                for field, vectorizer in self.vectorizers_.items()
            ]
            matrix = sparse.hstack([sparse.csr_matrix(common), *lexical], format="csr")
        values = matrix.data if sparse.issparse(matrix) else matrix
        if matrix.shape != (len(rows), sum(self.dimensions().values())) or not np.isfinite(values).all():
            raise ValueError("Feature dimensions or values are invalid.")
        return matrix, {
            "minilm_seconds": encoding_seconds,
            "assembly_seconds": perf_counter() - started,
            "cache_files_present": hits,
            "truncated": truncated,
        }
