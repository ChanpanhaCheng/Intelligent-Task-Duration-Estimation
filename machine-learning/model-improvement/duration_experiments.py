"""Run chronological feature screening, tuning and evaluation for task duration."""

import hashlib
import json
import platform
from dataclasses import dataclass
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import ParameterSampler, TimeSeriesSplit
from xgboost import XGBRegressor

from improvement_features import (
    FEATURES, DurationPipeline, FeatureBlocks, assemble, embed, make_encoder,
    predict_days, with_history,
)
from preprocessing import OUTPUT as PREPROCESSING_OUTPUT, TARGET, missing_table, split_tasks
from shared.data_preprocessing import HISTORY_COLUMNS, history_audit

SEED = 42
CLEANED_DATASET = PREPROCESSING_OUTPUT / "cleaned.csv"
OUTPUT = PREPROCESSING_OUTPUT.with_name("model-improvement")
BASELINE = "Training median"
SOURCE_COLUMNS = [
    "title", "Description", "task_type", "Priority", "priority_value", "assignee_average_exported",
    "actual_start_date", "target_exported", "issue_key", "assignee_id", "average_source_exported",
    "prior_count_exported", "Created", "Resolved", "Resolution",
]
EXPORTED_NAMES = {
    "assignee_average_exported": "assignee_average_completion_days",
    "target_exported": TARGET,
    "average_source_exported": "average_source",
    "prior_count_exported": "prior_completed_tasks_used",
}
ESTIMATORS = {
    "Ridge": Ridge, "Random Forest": RandomForestRegressor,
    "Gradient Boosting": GradientBoostingRegressor, "XGBoost": XGBRegressor,
}
TARGETS = ("days", "log1p")
DEFAULTS = {
    "Ridge": dict(alpha=10., solver="lsqr"),
    "Random Forest": dict(n_estimators=50, max_depth=6, min_samples_split=4,
                          min_samples_leaf=6, max_features=0.10, n_jobs=1),
    "Gradient Boosting": dict(n_estimators=50, max_depth=2, learning_rate=0.06,
                              min_samples_split=4, min_samples_leaf=6, subsample=0.85,
                              max_features=0.10),
    "XGBoost": dict(n_estimators=60, max_depth=2, learning_rate=0.06, min_child_weight=4,
                    subsample=0.85, colsample_bytree=0.25, reg_alpha=0., reg_lambda=2.,
                    tree_method="hist", max_bin=64, n_jobs=1),
}
LOSSES = {
    "Ridge": ("", {"Squared error": None}),
    "Random Forest": ("criterion", {"Squared error": "squared_error", "Absolute error": "absolute_error"}),
    "Gradient Boosting": ("loss", {"Squared error": "squared_error", "Absolute error": "absolute_error",
                                   "Huber": "huber"}),
    "XGBoost": ("objective", {"Squared error": "reg:squarederror", "Absolute error": "reg:absoluteerror",
                              "Pseudo-Huber": "reg:pseudohubererror"}),
}
SEARCH = {
    "Ridge": dict(alpha=[0.01, 0.1, 1., 10., 100., 1000.]),
    "Random Forest": dict(n_estimators=[60, 100], max_depth=[3, 6, 10],
                          min_samples_split=[4, 10, 20], min_samples_leaf=[4, 8, 15],
                          max_features=[0.06, 0.12, 0.25]),
    "Gradient Boosting": dict(n_estimators=[60, 100, 140], learning_rate=[0.025, 0.05, 0.10],
                              max_depth=[1, 2, 3], min_samples_split=[4, 10, 20],
                              min_samples_leaf=[4, 8, 15], subsample=[0.7, 0.85, 1.]),
    "XGBoost": dict(n_estimators=[60, 100, 140], learning_rate=[0.025, 0.05, 0.10],
                    max_depth=[1, 2, 3], min_child_weight=[2, 4, 8], subsample=[0.7, 0.85, 1.],
                    colsample_bytree=[0.12, 0.25, 0.50], reg_alpha=[0., 0.1, 1.],
                    reg_lambda=[1., 2., 8.]),
}
DRAW_COUNT = {"Ridge": 6, "Random Forest": 8, "Gradient Boosting": 9, "XGBoost": 9}


@dataclass
class Candidate:
    id: str
    stage: str
    model: str
    feature_set: str
    target: str
    loss: str
    params: dict

    def metadata(self):
        return {
            "candidate": self.id, "stage": self.stage, "model": self.model,
            "feature_set": self.feature_set, "target": self.target, "loss": self.loss,
            "parameters": json.dumps(self.params, sort_keys=True),
        }


@dataclass
class Window:
    name: str
    cutoff: pd.Timestamp
    train: pd.DataFrame
    score: pd.DataFrame
    train_blocks: dict
    score_blocks: dict
    tail_threshold: float

    @property
    def baseline(self):
        return float(self.train[TARGET].median())


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False, default=str) + "\n")


def load_cleaned_tasks(path):
    """Restore the types stored in the preprocessing notebook's CSV export."""
    from cohorts import archive_legacy_workflow

    archive_legacy_workflow()
    try:
        content = path.read_bytes()
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Cleaned dataset is missing at {path}. Run machine-learning/data_preprocessing.ipynb first."
        ) from error

    timestamps = ["created_at", "prediction_at", "resolved_at"]
    text_fields = [
        "issue_key", "project_id", "assignee_id", "title_clean", "description_clean",
        "task_type_standard", "priority_standard",
    ]
    rows = pd.read_csv(
        BytesIO(content), index_col="source_row", keep_default_na=False, float_precision="round_trip",
        dtype=dict.fromkeys(text_fields, "string"),
    )
    if missing := set([TARGET, *SOURCE_COLUMNS, *timestamps, *text_fields]) - set(rows.columns):
        raise ValueError(f"Missing columns in {path}: {', '.join(sorted(missing))}")
    for column in timestamps:
        rows[column] = pd.to_datetime(rows[column], format="mixed", utc=True)
    if (not rows.index.is_unique or not rows["issue_key"].is_unique
            or rows[timestamps].isna().any().any()
            or rows["created_at"].gt(rows["prediction_at"]).any()
            or rows["resolved_at"].lt(rows["prediction_at"]).any()):
        raise ValueError(f"{path} contains duplicate identities or invalid timestamps.")
    rows[TARGET] = pd.to_numeric(rows[TARGET])
    if not np.isfinite(rows[TARGET]).all() or rows[TARGET].lt(0).any():
        raise ValueError(f"{path} contains invalid duration labels.")
    return rows, hashlib.sha256(content).hexdigest()


def duration_metrics(actual, predicted, baseline, threshold):
    mae = mean_absolute_error(actual, predicted)
    baseline_mae = mean_absolute_error(actual, baseline)
    tail = actual >= threshold
    return {
        "rows": len(actual), "mae_days": mae, "rmse_days": root_mean_squared_error(actual, predicted),
        "r2": r2_score(actual, predicted) if len(actual) >= 2 else np.nan,
        "baseline_mae_days": baseline_mae,
        "improvement_pct": 100 * (1 - mae / baseline_mae) if baseline_mae else np.nan,
        "tail_threshold_days": threshold, "tail_rows": int(tail.sum()),
        "tail_mae_days": mean_absolute_error(actual[tail], predicted[tail]) if tail.any() else np.nan,
    }


def estimator(candidate):
    if candidate.model == BASELINE:
        return DummyRegressor(strategy="median")
    return ESTIMATORS[candidate.model](random_state=SEED, **candidate.params)


def fit_candidate(candidate, matrix, actual):
    target = np.log1p(actual) if candidate.target == "log1p" else actual
    return estimator(candidate).fit(matrix, target)


def evaluate(candidate, window):
    started = perf_counter()
    train_y, score_y = (frame[TARGET].to_numpy() for frame in (window.train, window.score))
    if candidate.model == BASELINE:
        train_x = np.zeros((len(train_y), 1))
        score_x = np.zeros((len(score_y), 1))
    else:
        train_x, _ = assemble(window.train_blocks, candidate.feature_set)
        score_x, _ = assemble(window.score_blocks, candidate.feature_set)
    model = fit_candidate(candidate, train_x, train_y)
    records = []
    for sample, actual, matrix in (("fit", train_y, train_x), ("score", score_y, score_x)):
        predictions, clipped = predict_days(model, matrix, candidate.target)
        records.append({
            **candidate.metadata(), "window": window.name, "sample": sample, "status": "ok",
            "clipped": clipped,
            **duration_metrics(actual, predictions, np.full(len(actual), window.baseline), window.tail_threshold),
        })
    records[-1]["seconds"] = perf_counter() - started
    return records


class Experiments:
    def __init__(self, output=OUTPUT, offline=False):
        from cohorts import archive_legacy_workflow

        archive_legacy_workflow()
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.encoder = make_encoder(offline)
        self.tasks, self.dataset_sha256 = load_cleaned_tasks(CLEANED_DATASET)
        self.tasks = self.tasks.sort_values(["prediction_at", "issue_key"])
        self.splits, self.split_audit = split_tasks(self.tasks)
        self.validation_start = pd.Timestamp(self.split_audit["validation_starts"])
        self.test_start = pd.Timestamp(self.split_audit["test_starts"])
        self.development = self.tasks.loc[self.tasks["prediction_at"] < self.test_start]
        self.missing = missing_table(self.development[SOURCE_COLUMNS].rename(columns=EXPORTED_NAMES))
        self.baseline = Candidate("baseline", "baseline", BASELINE, "None", "days", "Absolute error", {})
        self.candidates = {self.baseline.id: self.baseline}
        self.records = []
        self.fold_audit = []

    def outcomes_before(self, timestamp):
        return self.tasks.loc[self.tasks["resolved_at"] < timestamp, HISTORY_COLUMNS]

    def prepare_windows(self):
        self.dev_embeddings, self.dev_truncation = embed(self.development, self.encoder)
        starts = self.development["prediction_at"]
        early = self.development.loc[starts < self.validation_start]
        # Split distinct instants so every row sharing a start stays together.
        timestamps = early["prediction_at"].drop_duplicates().reset_index(drop=True)
        self.folds = []
        for number, (fit, score) in enumerate(TimeSeriesSplit(n_splits=5).split(timestamps), 1):
            cutoff = timestamps.iloc[score[0]]
            started_fit = early.loc[early["prediction_at"].isin(timestamps.iloc[fit])]
            train = started_fit.loc[started_fit["resolved_at"] < cutoff]
            started_score = early.loc[early["prediction_at"].isin(timestamps.iloc[score])]
            score_rows = started_score.loc[started_score["resolved_at"] < self.validation_start]
            self.folds.append(self.window(f"CV {number}", cutoff, train, score_rows))
            self.fold_audit.append({
                "fold": number, "fit_cutoff_utc": cutoff, "score_last_start_utc": timestamps.iloc[score[-1]],
                "score_label_cutoff_utc": self.validation_start, "fit_rows": len(train),
                "score_rows": len(score_rows), "fit_labels_unavailable": len(started_fit) - len(train),
                "score_labels_unavailable": len(started_score) - len(score_rows),
            })
        self.validation = self.window("validation", self.validation_start, self.splits["train"], self.splits["val"])

    def window(self, name, cutoff, train, score):
        assert train["resolved_at"].lt(cutoff).all()
        assert train["prediction_at"].lt(cutoff).all() and score["prediction_at"].ge(cutoff).all()
        assert train.index.intersection(score.index).empty
        assert len(train) >= 2 and len(score) >= 2
        outcomes = self.outcomes_before(cutoff)
        train_features = with_history(train, outcomes)
        score_features = with_history(score, outcomes)
        features = FeatureBlocks(("Structured", "TF-IDF", "MiniLM"))
        features.fit(train_features)
        indices = self.development.index
        train_embed = {key: values[indices.get_indexer(train.index)] for key, values in self.dev_embeddings.items()}
        score_embed = {key: values[indices.get_indexer(score.index)] for key, values in self.dev_embeddings.items()}
        return Window(name, cutoff, train, score, features.transform(train_features, train_embed),
                      features.transform(score_features, score_embed), float(train[TARGET].quantile(0.9)))

    def candidate(self, stage, family, variant, target, loss="Squared error", adjustments=None):
        loss_key, losses = LOSSES[family]
        params = {**DEFAULTS[family], **(adjustments or {})}
        if loss_key:
            params[loss_key] = losses[loss]
        item = Candidate(f"{stage}-{len(self.candidates):03d}", stage, family, variant, target, loss, params)
        self.candidates[item.id] = item
        return item

    def score(self, candidate, windows):
        for window in windows:
            try:
                self.records.extend(evaluate(candidate, window))
            except (ArithmeticError, ValueError, RuntimeError) as error:
                if candidate.model == BASELINE:
                    raise
                self.records.append({
                    **candidate.metadata(), "window": window.name, "sample": "score",
                    "status": "failed", "error": f"{type(error).__name__}: {error}",
                })

    def cv_summary(self):
        scores = pd.DataFrame(self.records)
        scores = scores.loc[scores["window"].str.startswith("CV") & scores["sample"].eq("score")]
        metrics = ["mae_days", "rmse_days", "r2", "improvement_pct", "tail_mae_days"]
        aggregation = {f"{m}_{stat}": (m, stat) for m in metrics for stat in ("mean", "std")}
        keys = list(self.baseline.metadata())
        summary = scores.groupby(keys, sort=False).agg(
            folds_ok=("mae_days", "count"), **aggregation,
        ).reset_index()
        return summary.sort_values(["mae_days_mean", "candidate"])

    def best_cv(self, family, stages):
        summary = self.cv_summary()
        eligible = summary.loc[summary["model"].eq(family) & summary["stage"].isin(stages)
                               & summary["folds_ok"].eq(len(self.folds))]
        if eligible.empty:
            raise ValueError(f"No complete CV results for {family} in {stages}.")
        return self.candidates[eligible.iloc[0]["candidate"]]

    def screen(self):
        self.score(self.baseline, self.folds)
        for family in ESTIMATORS:
            for variant in FEATURES:
                for target in TARGETS:
                    self.score(self.candidate("screen", family, variant, target), self.folds)
            print(f"Screened {family}: seven feature sets × two target scales.", flush=True)
        self.screened = {family: self.best_cv(family, ["screen"]) for family in ESTIMATORS}

    def compare_losses(self):
        for family, screened in self.screened.items():
            for target in TARGETS:
                for loss in LOSSES[family][1]:
                    if loss != "Squared error":
                        candidate = self.candidate("loss", family, screened.feature_set, target, loss)
                        self.score(candidate, self.folds)
            print(f"Completed matched loss comparisons for {family}.", flush=True)

    def tune(self):
        for family, screened in self.screened.items():
            original = self.best_cv(family, ["screen", "loss"])
            # Search the screened feature set and best pre-tuning target scale.
            losses = list(LOSSES[family][1])
            draws = ParameterSampler(SEARCH[family], n_iter=DRAW_COUNT[family], random_state=SEED)
            for index, parameters in enumerate(draws):
                candidate = self.candidate("tune", family, screened.feature_set, original.target,
                                           losses[index % len(losses)], parameters)
                self.score(candidate, self.folds)
            print(f"Searched {DRAW_COUNT[family]} {family} configurations.", flush=True)

    def select(self):
        # Validation compares preregistered CV finalists, including the median.
        self.finalists = [self.baseline]
        self.finalists += [self.best_cv(family, ["screen", "loss", "tune"]) for family in ESTIMATORS]
        for finalist in self.finalists:
            self.score(finalist, [self.validation])
        scores = pd.DataFrame(self.records)
        validation = scores.loc[scores["window"].eq("validation") & scores["sample"].eq("score")
                                & scores["status"].eq("ok")]
        ranked = validation.sort_values(["mae_days", "candidate"])
        self.winner = self.candidates[ranked.loc[ranked["model"].ne(BASELINE)].iloc[0]["candidate"]]
        self.validation_winner = self.candidates[ranked.iloc[0]["candidate"]]
        print(f"Selected learned candidate {self.winner.id} ({self.winner.model}); "
              f"best overall on validation: {self.validation_winner.model}.", flush=True)

    def evaluate_test(self):
        candidate = self.winner
        train = self.development.loc[self.development["resolved_at"] < self.test_start]
        test = self.splits["test"]
        assert train.index.intersection(test.index).empty
        assert train["resolved_at"].lt(self.test_start).all()
        outcomes = self.outcomes_before(self.test_start)
        self.refit_train = train
        feature_names = FEATURES[candidate.feature_set]
        train_rows, test_rows = (with_history(frame, outcomes) for frame in (train, test))
        preprocessor = FeatureBlocks(feature_names).fit(train_rows)
        encoder = self.encoder if "MiniLM" in feature_names else None
        train_embeddings = None
        test_embeddings = None
        if encoder:
            offsets = self.development.index.get_indexer(train.index)
            train_embeddings = {field: values[offsets] for field, values in self.dev_embeddings.items()}
            test_embeddings, self.test_truncation = embed(test, encoder)
        train_x, _ = assemble(preprocessor.transform(train_rows, train_embeddings), candidate.feature_set)
        test_x, _ = assemble(preprocessor.transform(test_rows, test_embeddings), candidate.feature_set)
        train_y, actual = (frame[TARGET].to_numpy() for frame in (train, test))
        baseline_model = fit_candidate(self.baseline, np.zeros((len(train_y), 1)), train_y)
        median_predictions = baseline_model.predict(np.zeros((len(actual), 1)))
        model = fit_candidate(candidate, train_x, train_y)
        predicted, clipped = predict_days(model, test_x, candidate.target)
        for item, values, count in ((self.baseline, median_predictions, 0), (candidate, predicted, clipped)):
            self.records.append({
                **item.metadata(), "window": "test", "sample": "score", "status": "ok", "clipped": count,
                **duration_metrics(actual, values, median_predictions, float(train[TARGET].quantile(0.9))),
            })
        self.predictions = test[["issue_key", "prediction_at", "project_id", TARGET]].assign(
            predicted_days=predicted, baseline_days=median_predictions, residual_days=actual - predicted,
            paired_mae_difference_days=np.abs(actual - predicted) - np.abs(actual - median_predictions),
        )
        self.pipeline = DurationPipeline(model, preprocessor, candidate.feature_set,
                                         candidate.target, outcomes, self.test_start, encoder)
        self.test_truncation = embed(test, self.encoder)[1] if encoder is None else self.test_truncation
        bundle = self.output / "best_model.joblib"
        joblib.dump(self.pipeline, bundle, compress=3)
        # Verify the serialized inference path using snapshot fields in the cleaned export.
        restored = joblib.load(bundle)
        np.testing.assert_allclose(restored.predict(test), predicted, rtol=1e-6, atol=1e-6)

    def save(self, results):
        results = Path(results)
        results.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.records).to_csv(results / "experiment_results.csv", index=False)
        self.cv_summary().to_csv(results / "cross_validation_summary.csv", index=False)
        pd.DataFrame(self.fold_audit).to_csv(results / "folds.csv", index=False)
        self.predictions.to_csv(results / "test_predictions.csv", index=False)
        write_json(results / "best_hyperparameters.json", self.winner.metadata() | {"parameters": self.winner.params})
        write_json(results / "configuration.json", {
            "seed": SEED, "dataset": str(CLEANED_DATASET.relative_to(PREPROCESSING_OUTPUT.parents[1])),
            "dataset_sha256": self.dataset_sha256, "cleaned_records": len(self.tasks),
            "splits": self.split_audit,
            "final_refit_rows": len(self.refit_train), "validation_overall_winner": self.validation_winner.id,
            "validation_history_audit": history_audit(
                self.splits["val"], with_history(self.splits["val"], self.outcomes_before(self.validation_start)),
            ),
            "features": FEATURES, "embedding": self.encoder.embedding_config,
            "development_truncation": self.dev_truncation, "test_truncation": self.test_truncation,
            "screen_defaults": DEFAULTS, "search_values": SEARCH, "tuning_draws": DRAW_COUNT,
            "losses_by_family": LOSSES, "prediction_floor_days": 0,
            "test_previously_scored": True, "test_history": "frozen at test start",
            "python": platform.python_version(),
            "packages": {name: version(name) for name in (
                "numpy", "pandas", "scipy", "scikit-learn", "xgboost", "joblib", "matplotlib",
                "sentence-transformers", "transformers", "tokenizers", "torch",
            )},
        })
