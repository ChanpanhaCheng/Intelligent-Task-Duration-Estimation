"""Construct the four tree feature sets from the Ridge representation."""

import numpy as np

from shared.feature_engineering import ComparisonFeatures

VARIANTS = (("MiniLM", False), ("TF-IDF + MiniLM", False),
            ("MiniLM", True), ("TF-IDF + MiniLM", True))
STRUCTURED = ("task_type_standard", "priority_standard", "assignee_average_completion_days")
DATE_FIELDS = ("start_day_of_week", "start_month")


class TreeFeatures:
    def __init__(self, model_cache, offline):
        self.shared = ComparisonFeatures(True, model_cache, offline)

    def fit(self, train):
        self.shared.fit(train)
        self.columns = {}
        offset = 0
        for field, size in self.shared.dimensions().items():
            self.columns[field] = slice(offset, offset + size)
            offset += size
        return self

    def groups(self, representation, structured):
        fields = ["minilm_title_clean", "minilm_description_clean"]
        if representation == "TF-IDF + MiniLM":
            fields.extend(("tfidf_title_clean", "tfidf_description_clean"))
        if structured:
            fields.extend((*STRUCTURED, *DATE_FIELDS))
        groups = {}
        offset = 0
        for field in fields:
            column = self.columns.get(field)
            width = column.stop - column.start if column is not None else 1
            if width:
                groups[field] = slice(offset, offset + width)
                offset += width
        return groups

    def extract(self, rows, cache_dir):
        common, audit = self.shared.transform(rows, cache_dir)
        return common, rows["prediction_at"], audit

    def matrix(self, extracted, representation, structured):
        common, starts, _ = extracted
        date_values = {
            "start_day_of_week": starts.dt.dayofweek.to_numpy(),
            "start_month": starts.dt.month.to_numpy(),
        }
        blocks = []
        for field in self.groups(representation, structured):
            if field in date_values:
                blocks.append(date_values[field][:, None])
            else:
                blocks.append(common[:, self.columns[field]].astype(np.float32).toarray())
        # XGBoost interprets omitted sparse entries as missing. Keep TF-IDF
        # absences, inactive categories and blank embeddings as numeric zeros.
        return np.column_stack(blocks).astype(np.float32, copy=False)
