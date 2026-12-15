"""Chronological follow-up to the work-start duration improvement study."""

from dataclasses import asdict, dataclass, replace
from functools import cached_property
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
import json
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import HuberRegressor, LogisticRegression, QuantileRegressor, Ridge
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score,
    mean_absolute_error, precision_score, r2_score, recall_score, roc_auc_score, root_mean_squared_error,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import RobustScaler, StandardScaler
from threadpoolctl import threadpool_limits

from development_experiment import RIDGE_PARAMS, SEED, TFIDF_PARAMS
from duration_features import (
    CALENDAR, CATEGORY, ROOT, TEXT_COUNTS, TEXT_FIELDS, category_blocks, completion_mask,
    encode_in_worker, historical_blocks, normalized_inputs, similarity_features, training_mask,
    verified_assignees,
)
from preprocessing import TARGET
from subset_data import prepare_subset
from subset_experiment import MODEL_CACHE, MODEL_REVISION, _checkpoint_files

TITLE, DESCRIPTION = "title", "description"
TEXT = (TITLE, DESCRIPTION)
HISTORY = ("category_history", "assignee_history")
ALL_FEATURES = (*TEXT, "counts", "categories", "calendar", *HISTORY, "similarity")
FEATURE_SETS = {
    "F1": ("Title TF-IDF", (TITLE,)),
    "F2": ("Description TF-IDF", (DESCRIPTION,)),
    "F3": ("Title + description TF-IDF", TEXT),
    "F4": ("Text counts and missingness", ("counts",)),
    "F5": ("Task type + priority", ("categories",)),
    "F6": ("Assignee history", ("assignee_history",)),
    "F7": ("Historical text similarity", ("similarity",)),
    "F8": ("TF-IDF + text counts", (*TEXT, "counts")),
    "F9": ("TF-IDF + type, priority and calendar", (*TEXT, "categories", "calendar")),
    "F10": ("TF-IDF + historical features", (*TEXT, *HISTORY)),
    "F11": ("TF-IDF + similarity", (*TEXT, "similarity")),
    "F12": ("All tested feature groups", ALL_FEATURES),
    "F13": ("All except assignee history", tuple(x for x in ALL_FEATURES if x != "assignee_history")),
    "F14": ("All except similarity", tuple(x for x in ALL_FEATURES if x != "similarity")),
    "F15": ("All except description and its derivatives",
            (TITLE, "title_count", "categories", "calendar", *HISTORY, "title_similarity")),
}
PRACTICAL_GAIN = .5
BASELINE = "Median"
INCUMBENT = "A3"
SIM_K = 20
MIN_SEGMENT = 20
THREADS = 4


@dataclass(frozen=True)
class Model:
    name: str
    label: str
    features: tuple = TEXT
    regime: str = "all"
    target: str = "raw"
    model: str = "Ridge"
    alpha: float = 1.
    ngram: tuple = (1, 2)
    min_df: int = 1
    max_df: float = 1.
    sublinear: bool = True
    title_weight: float = 1.
    description_weight: float = 1.
    scaling: str = "standard"
    all_fit_for_vocabulary: bool = False
    threshold: int = 0
    gate: str = ""


class StudyWindow:
    """Hold fit labels separately. Score labels are read only by the evaluator."""

    def __init__(self, fit, score, cutoff, inputs, assignees, embeddings):
        if (not fit.index.intersection(score.index).empty or not score["prediction_at"].ge(cutoff).all()
                or not fit["prediction_at"].lt(cutoff).all() or not fit["resolved_at"].lt(cutoff).all()):
            raise ValueError("Window violates split chronology or label maturity.")
        self.fit = fit
        meta = ["issue_key", "prediction_at"]
        self.requests = pd.concat([fit[meta], score[meta]], verify_integrity=True)
        self.cutoff = cutoff
        self.size = len(fit)
        self.actual = fit[TARGET].to_numpy()
        self.inputs = inputs.loc[self.requests.index]
        self.ids = assignees.loc[self.requests.index]
        self.embeddings = embeddings
        self.matrices = {}
        self.lexical_cache = {}
        self.two_stage_cache = {}
        self.iqr_mask, self.fence = training_mask(self.actual, True)

    def training(self, regime):
        if regime == "iqr":
            return np.flatnonzero(self.iqr_mask), self.actual[self.iqr_mask], int((~self.iqr_mask).sum())
        if regime == "winsor":
            clipped = np.clip(self.actual, *self.fence)
            return np.arange(self.size), clipped, int(np.count_nonzero(self.actual != clipped))
        return np.arange(self.size), self.actual, 0

    @cached_property
    def eligibility(self):
        mask = completion_mask(self.requests, self.fit, self.cutoff)
        request_times = self.requests["prediction_at"].array.asi8
        resolved = self.fit["resolved_at"].array.asi8
        request_ids = self.requests["issue_key"].to_numpy()
        fit_ids = self.fit["issue_key"].to_numpy()
        if np.any(mask & ((resolved[None, :] >= request_times[:, None])
                          | (request_ids[:, None] == fit_ids[None, :]))):
            raise AssertionError("History or retrieval includes a future or self outcome.")
        return mask

    @cached_property
    def histories(self):
        return historical_blocks(
            self.inputs, self.inputs.iloc[:self.size], self.ids, self.ids.iloc[:self.size],
            self.eligibility, self.actual,
        )

    @cached_property
    def similarity(self):
        result = {}
        full = {field: vectors.loc[self.requests.index].to_numpy() for field, vectors in self.embeddings.items()}
        for name, fields in [("similarity", TEXT_FIELDS), ("title_similarity", TEXT_FIELDS[:1])]:
            # Cosine of row-normalized frozen MiniLM vectors. Missing descriptions contribute no pairs.
            accum = np.zeros((len(self.requests), self.size))
            count = np.zeros_like(accum)
            for field in fields:
                matrix = full[field]
                available = np.linalg.norm(matrix, axis=1) > 0
                accum += matrix @ matrix[:self.size].T
                count += available[:, None] & available[:self.size][None, :]
            cosine = np.divide(accum, count, out=accum, where=count > 0)
            result[name] = similarity_features(cosine, self.eligibility, self.actual, self.histories[2])[SIM_K]
        return result

    def lexical(self, field, positions, spec):
        tuning = (field, tuple(positions), spec.ngram, spec.min_df, spec.max_df, spec.sublinear)
        if tuning not in self.lexical_cache:
            params = {**TFIDF_PARAMS, "ngram_range": spec.ngram, "min_df": spec.min_df,
                      "max_df": spec.max_df, "sublinear_tf": spec.sublinear}
            vectorizer = TfidfVectorizer(**params, dtype=np.float64)
            raw = self.inputs[field]
            learn = raw.iloc[positions]
            try:
                vectorizer.fit(learn)
            except ValueError as error:
                if not any(fragment in str(error) for fragment in ("empty vocabulary", "no terms remain")):
                    raise
                matrix = sparse.csr_matrix((len(raw), 0), dtype=float)
            else:
                matrix = vectorizer.transform(raw)
            self.lexical_cache[tuning] = matrix
        return self.lexical_cache[tuning]

    def matrix(self, spec):
        key = (spec.features, spec.regime == "iqr", spec.all_fit_for_vocabulary, spec.ngram, spec.min_df,
               spec.max_df, spec.sublinear, spec.title_weight, spec.description_weight, spec.scaling)
        if key in self.matrices:
            return self.matrices[key]
        active, _, _ = self.training(spec.regime)
        text_fit = np.arange(self.size) if spec.all_fit_for_vocabulary else active
        blocks = []
        for field, input_field, weight in zip(TEXT, TEXT_FIELDS, (spec.title_weight, spec.description_weight)):
            if field in spec.features:
                blocks.append(self.lexical(input_field, text_fit, spec) * weight)
        if "categories" in spec.features:
            structure, _ = category_blocks(self.inputs.iloc[active], self.inputs)
            blocks.append(sparse.csr_matrix(structure[:, len(CALENDAR):]))
        numeric = {
            "counts": lambda: self.inputs[TEXT_COUNTS].to_numpy(),
            "title_count": lambda: self.inputs[["title_length"]].to_numpy(),
            "calendar": lambda: self.inputs[CALENDAR].to_numpy(),
            "category_history": lambda: self.histories[0].to_numpy(),
            "assignee_history": lambda: self.histories[1].to_numpy(),
            "similarity": lambda: self.similarity["similarity"],
            "title_similarity": lambda: self.similarity["title_similarity"],
        }
        values = [numeric[name]() for name in spec.features if name in numeric]
        if values:
            combined = np.column_stack(values)
            if spec.scaling != "none":
                scaler = StandardScaler() if spec.scaling == "standard" else RobustScaler()
                combined = scaler.fit(combined[active]).transform(combined)
            blocks.append(sparse.csr_matrix(combined))
        matrix = sparse.hstack(blocks, format="csr")
        if matrix.shape[1] == 0:
            matrix = sparse.csr_matrix((len(self.requests), 1), dtype=float)
        self.matrices[key] = matrix
        return matrix


def regressor(spec):
    if spec.model in {"Ridge", "Calibrated Ridge", "Two-stage"}:
        return Ridge(**{**RIDGE_PARAMS, "alpha": spec.alpha}, random_state=SEED)
    if spec.model == "Quantile":
        return QuantileRegressor(quantile=.5, alpha=spec.alpha, solver="highs")
    if spec.model == "Huber":
        return HuberRegressor(epsilon=1.35, alpha=spec.alpha, max_iter=1000, tol=1e-5)
    raise ValueError(spec.model)


def regression_predictions(spec, matrix, positions, targets, *, floor=True):
    with warnings.catch_warnings(record=True) as warning_log:
        warnings.simplefilter("always", ConvergenceWarning)
        model = regressor(spec).fit(matrix[positions], np.log1p(targets) if spec.target == "log1p" else targets)
    predicted = model.predict(matrix)
    if spec.target == "log1p":
        predicted = np.expm1(predicted)
    if not np.isfinite(predicted).all():
        raise ValueError(f"{spec.name} generated nonfinite predictions.")
    converged = not any(issubclass(warning.category, ConvergenceWarning) for warning in warning_log)
    return np.maximum(predicted, 0) if floor else predicted, converged


def inner_windows(fit, inputs, assignees, embeddings):
    """Nest calibration folds inside a single authorized fitting window."""
    starts = fit["prediction_at"].drop_duplicates().reset_index(drop=True)
    for fit_indices, score_indices in TimeSeriesSplit(n_splits=3).split(starts):
        cutoff = starts.iloc[score_indices[0]]
        inner_fit = fit.loc[fit["prediction_at"].isin(starts.iloc[fit_indices]) & fit["resolved_at"].lt(cutoff)]
        inner_score = fit.loc[fit["prediction_at"].isin(starts.iloc[score_indices])]
        if len(inner_fit) < 10:
            raise ValueError("Too few mature rows for nested calibration.")
        yield StudyWindow(inner_fit, inner_score, cutoff, inputs, assignees, embeddings), inner_score


def calibrated_offset(spec, window, inputs, assignees, embeddings):
    errors, seen = [], set()
    for inner, score in inner_windows(window.fit, inputs, assignees, embeddings):
        if (not score["resolved_at"].lt(window.cutoff).all()
                or seen.intersection(score["issue_key"])):
            raise AssertionError("Calibration labels are immature or repeated.")
        seen.update(score["issue_key"])
        positions, targets, _ = inner.training(spec.regime)
        prediction, _ = regression_predictions(spec, inner.matrix(spec), positions, targets, floor=False)
        errors.extend(score[TARGET].to_numpy() - prediction[inner.size:])
    return float(np.median(errors)), len(errors)


def gate_predictions(spec, matrix, window):
    """Fit a classifier and two experts using the whole mature fit window."""
    key = (spec.features, spec.threshold, spec.alpha, spec.ngram, spec.min_df, spec.max_df,
           spec.sublinear, spec.title_weight, spec.description_weight, spec.scaling, spec.target)
    if key in window.two_stage_cache:
        return window.two_stage_cache[key]
    actual = window.actual
    long = actual > spec.threshold
    if not long.any() or long.all():
        raise ValueError(f"Missing a fitting class at the {spec.threshold}-day threshold.")
    started = perf_counter()
    gate = LogisticRegression(C=1., max_iter=1000, random_state=SEED).fit(matrix[:window.size], long)
    probability = gate.predict_proba(matrix)[:, 1]
    predictions = []
    for group in (~long, long):
        forecast, _ = regression_predictions(spec, matrix, np.flatnonzero(group), actual[group])
        predictions.append(forecast)
    short, long_prediction = predictions
    # Keep specialist predictions within their training class support boundary.
    short = np.minimum(short, spec.threshold)
    long_prediction = np.maximum(long_prediction, spec.threshold)
    result = {
        "probability": probability, "short": short, "long": long_prediction,
        "training_long_n": int(long.sum()), "training_short_n": int((~long).sum()),
        "gate_and_expert_seconds": perf_counter() - started,
        "converged": int(gate.n_iter_.max()) < gate.max_iter,
    }
    window.two_stage_cache[key] = result
    return result


def predict(spec, window, inputs, assignees, embeddings):
    started = perf_counter()
    if spec.model == "Median":
        return np.full(len(window.requests), np.median(window.actual)), {
            "training_seconds": 0., "affected_n": 0, "fit_n": window.size, "converged": True,
        }, None
    matrix = window.matrix(spec)
    positions, targets, affected = window.training(spec.regime)
    extras = {"fit_n": len(positions), "affected_n": affected, "converged": True}
    probability = None
    if spec.model == "Two-stage":
        stage = gate_predictions(spec, matrix, window)
        probability = stage["probability"]
        short, long = stage["short"], stage["long"]
        forecast = np.where(probability >= .5, long, short) if spec.gate == "hard" else (
            (1 - probability) * short + probability * long)
        extras.update({name: value for name, value in stage.items()
                       if name not in {"probability", "short", "long"}})
    elif spec.model == "Calibrated Ridge":
        forecast, converged = regression_predictions(spec, matrix, positions, targets, floor=False)
        offset, n = calibrated_offset(spec, window, inputs, assignees, embeddings)
        forecast = np.maximum(forecast + offset, 0)
        extras.update(calibration_offset_days=offset, calibration_oof_n=n, converged=converged)
    else:
        forecast, extras["converged"] = regression_predictions(spec, matrix, positions, targets)
    extras["training_seconds"] = perf_counter() - started
    if spec.model == "Two-stage":
        extras["training_seconds"] = max(extras["training_seconds"], stage["gate_and_expert_seconds"])
    return forecast, extras, probability


def classification_metrics(actual, probability, threshold):
    long = actual > threshold
    predicted = probability >= .5
    varies = long.any() and not long.all()
    return {
        "threshold_days": threshold, "score_long_n": int(long.sum()), "score_short_n": int((~long).sum()),
        "score_predicted_long_n": int(predicted.sum()), "accuracy": accuracy_score(long, predicted),
        "balanced_accuracy": balanced_accuracy_score(long, predicted) if varies else np.nan,
        "precision_long": precision_score(long, predicted, zero_division=0),
        "recall_long": recall_score(long, predicted, zero_division=0),
        "f1_long": f1_score(long, predicted, zero_division=0),
        "roc_auc": roc_auc_score(long, probability) if varies else np.nan,
        "average_precision": average_precision_score(long, probability) if varies else np.nan,
        "brier": brier_score_loss(long, probability),
    }


def evaluate(spec, window, score, inputs, assignees, embeddings):
    predicted, extra, probability = predict(spec, window, inputs, assignees, embeddings)
    holdout = predicted[window.size:]
    actual = score[TARGET].to_numpy()
    scores = dict(
        experiment=spec.name, mae=mean_absolute_error(actual, holdout),
        rmse=root_mean_squared_error(actual, holdout), r2=r2_score(actual, holdout),
        spearman=spearmanr(actual, holdout).statistic if np.ptp(holdout) > 0 else np.nan,
        training_mae=mean_absolute_error(window.actual, predicted[:window.size]),
        common_training_n=window.size, score_n=len(actual), cutoff_utc=window.cutoff.isoformat(),
        affected_pct=100 * extra["affected_n"] / window.size,
        lower_iqr_days=window.fence[0] if spec.regime != "all" else np.nan,
        upper_iqr_days=window.fence[1] if spec.regime != "all" else np.nan, **extra,
    )
    classes = ({"experiment": spec.name, **classification_metrics(actual, probability[window.size:], spec.threshold),
                "fit_long_n": extra["training_long_n"], "fit_short_n": extra["training_short_n"]}
               if probability is not None else None)
    return scores, holdout, classes, probability[window.size:] if probability is not None else None


def run(output):
    from ridge_reporting import publish

    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    config, partitions, splits, boundaries, manifest, source, cohorts = prepare_subset()
    train, validation = partitions["train"], partitions["val"]
    assigned = verified_assignees(cohorts["Validated candidates"], config)
    train_inputs = normalized_inputs(train, config)
    registry, cv_rows, class_rows = {}, [], []

    with threadpool_limits(limits=THREADS):
        embeddings = encode_in_worker(train_inputs)
        windows = [(StudyWindow(fit, score, cutoff, train_inputs, assigned, embeddings), score)
                   for fit, score, cutoff in splits]

        def screen(spec):
            if spec.name in registry:
                raise ValueError(f"Duplicate experiment {spec.name}.")
            registry[spec.name] = spec
            for fold, (window, score) in enumerate(windows, 1):
                metrics, _, classes, _ = evaluate(spec, window, score, train_inputs, assigned, embeddings)
                cv_rows.append({"fold": fold, **metrics})
                if classes is not None:
                    class_rows.append({"partition": "CV", "fold": fold, **classes})

        def best(names):
            accepted = pd.DataFrame(cv_rows)
            eligible = accepted.loc[accepted["experiment"].isin(names)]
            ranked = eligible.groupby("experiment").agg(mae=("mae", "mean"), converged=("converged", "all"))
            ranked = ranked.loc[ranked["converged"]]
            if ranked.empty:
                raise ValueError("No converged candidates were available for selection.")
            return registry[ranked.sort_values("mae", kind="stable").index[0]]

        screen(Model(BASELINE, "Unfiltered global training median", features=(), model="Median"))
        for name, regime, target in [("A0", "all", "raw"), ("A1", "all", "log1p"),
                                      ("A2", "iqr", "raw"), ("A3", "iqr", "log1p"),
                                      ("A4", "winsor", "raw"), ("A5", "winsor", "log1p")]:
            screen(Model(name, f"{regime} / {target}", regime=regime, target=target))
        for base in ("A2", "A3"):
            screen(replace(registry[base], name=f"{base}V", label=f"{base} with all-fit vocabulary and IDF",
                           all_fit_for_vocabulary=True))
        best_ablation = best([f"A{i}" for i in range(6)])
        for name, (label, features) in FEATURE_SETS.items():
            screen(replace(best_ablation, name=name, label=label, features=features))

        # One-factor screens retain a common anchor within each search. Only a CV winner
        # proceeds from the alpha screen to the text-vectorizer screen.
        tuning_base = best([name for name, (_, fields) in FEATURE_SETS.items()
                            if all(field in fields for field in TEXT)])
        alpha_names = [tuning_base.name]
        for number, value in enumerate((.01, .1, 10, 100, 1000), 1):
            key = f"Tα{number}"
            screen(replace(tuning_base, name=key, label=f"{tuning_base.name} alpha={value:g}", alpha=value))
            alpha_names.append(key)
        text_base = best(alpha_names)
        text_search = [("ngram", (1, 1)), ("ngram", (1, 3)), ("min_df", 2), ("min_df", 3),
                       ("min_df", 5), ("max_df", .8), ("max_df", .9), ("sublinear", False),
                       ("title_weight", .5), ("description_weight", .5),
                       ("title_weight", 2.), ("description_weight", 2.)]
        text_names = [text_base.name]
        for number, (field, value) in enumerate(text_search, 1):
            key = f"T{number:02}"
            screen(replace(text_base, name=key, label=f"{text_base.name} {field}={value}", **{field: value}))
            text_names.append(key)
        text_winner = best(text_names)
        scaling_base = best(["F4", "F6", "F7", "F8", "F9", "F10", "F11", "F12", "F13", "F14", "F15"])
        for number, scaling in enumerate(("robust", "none"), 1):
            screen(replace(scaling_base, name=f"S{number}", label=f"{scaling_base.name} scaling={scaling}",
                           scaling=scaling))
        ridge_winner = best([key for key, spec in registry.items() if spec.model == "Ridge"])
        for number, target in enumerate(("raw", "log1p")):
            screen(replace(ridge_winner, name=f"L{number}", label=f"{ridge_winner.name} Ridge with {target} target",
                           target=target))
            screen(replace(ridge_winner, name=f"Q{number}", label=f"{ridge_winner.name} median quantile / {target}",
                           model="Quantile", alpha=.001, target=target))
            screen(replace(ridge_winner, name=f"H{number}", label=f"{ridge_winner.name} Huber / {target}",
                           model="Huber", alpha=.0001, target=target))
        calibration_base = best([ridge_winner.name, "L0", "L1"])
        screen(replace(calibration_base, name="C1", label=f"{calibration_base.name} + nested OOF calibration",
                       model="Calibrated Ridge"))

        # All mature labels are used to learn the long class and fit specialists.
        # A direct Ridge shares this representation and target transform.
        stage_base = replace(text_winner, name="P0", label="Two-stage matched direct Ridge control",
                             regime="all", target="log1p", all_fit_for_vocabulary=False)
        screen(stage_base)
        for threshold in (1, 3, 7):
            for gate in ("hard", "weighted"):
                screen(replace(stage_base, name=f"P{threshold}{gate[0].upper()}", label=f"{threshold}d {gate} gate",
                               model="Two-stage", threshold=threshold, gate=gate))

        cv = pd.DataFrame(cv_rows)
        cv_ranking = cv.groupby("experiment")["mae"].mean().sort_index().sort_values(kind="stable")
        pick = best(list(registry)).name
        reference = cv.pivot(index="fold", columns="experiment", values="mae")
        gate_names = [key for key, spec in registry.items() if spec.model == "Two-stage"]
        gate_pick = best(gate_names).name
        protocol = {
            "manifest": manifest, "boundary": boundaries, "cohort_counts": source["cohort_counts"],
            "seed": SEED, "packages": {name: version(name) for name in
                                      ("numpy", "scipy", "pandas", "scikit-learn", "torch", "sentence-transformers")},
            "ranking": cv_ranking.index.tolist(), "selected_cv": pick,
            "best_ablation_cv": best_ablation.name, "text_tuning_base": tuning_base.name,
            "text_tuning_alpha_base": text_base.name, "text_winner_cv": text_winner.name,
            "scaling_base": scaling_base.name, "best_ridge_cv": ridge_winner.name,
            "calibration_base": calibration_base.name, "best_two_stage_cv": gate_pick,
            "best_non_reference_cv": best([key for key in registry if key not in (BASELINE, INCUMBENT)]).name,
            "minimum_practical_gain_days": PRACTICAL_GAIN,
            "two_stage_fold_rule": {"minimum_wins_of_5": 4,
                                    "wins_vs_median": int((reference[gate_pick] < reference[BASELINE]).sum()),
                                    "wins_vs_incumbent": int((reference[gate_pick] < reference[INCUMBENT]).sum())},
            "models": {key: asdict(spec) for key, spec in registry.items()},
            "minilm_revision": MODEL_REVISION, "checkpoint_sha256": _checkpoint_files(MODEL_CACHE),
            "retrieval": {"k": SIM_K, "min_cosine": .05},
            "matched_columns": ["issue_key", "prediction_at"],
            "fixed_estimator_settings": {
                "ridge": {**RIDGE_PARAMS, "random_state": SEED},
                "quantile": {"quantile": .5, "solver": "highs", "alpha": .001},
                "huber": {"epsilon": 1.35, "alpha": .0001, "max_iter": 1000, "tol": 1e-5},
                "classifier": {"class": "LogisticRegression", "C": 1., "max_iter": 1000,
                               "random_state": SEED, "hard_probability_threshold": .5},
                "tfidf": TFIDF_PARAMS, "numeric_scalers": ["standard", "robust", "none"],
                "inner_calibration_folds": 3,
            },
        }
        (directory / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")

        validation_inputs = normalized_inputs(validation, config)
        val_vectors = encode_in_worker(validation_inputs)
        all_inputs = pd.concat([train_inputs, validation_inputs], verify_integrity=True)
        all_embeddings = {key: pd.concat([vectors, val_vectors[key]], verify_integrity=True)
                          for key, vectors in embeddings.items()}
        window = StudyWindow(train, validation, pd.Timestamp(boundaries["validation_start_utc"]),
                             all_inputs, assigned, all_embeddings)
        forecasts, probabilities, validation_rows = {}, {}, []
        for key, spec in registry.items():
            metrics, predicted, classes, probability = evaluate(
                spec, window, validation, all_inputs, assigned, all_embeddings,
            )
            forecasts[key] = predicted
            validation_rows.append(metrics)
            if classes is not None:
                class_rows.append({"partition": "Validation", "fold": 0, **classes})
                probabilities[key] = probability
        predictions = pd.DataFrame(forecasts, index=validation.index)
        replay_columns = {BASELINE: "E0 Global median | all | raw", INCUMBENT: "B2 Ridge both | iqr | log1p"}
        previous = pd.read_csv(ROOT / "experiment" / "duration_improvement" / "validation_predictions.csv")
        if previous["issue_key"].tolist() != validation["issue_key"].tolist():
            raise ValueError("Validation issue membership differs from the earlier study.")
        for key, source_column in replay_columns.items():
            np.testing.assert_allclose(predictions[key], previous[source_column], rtol=0, atol=1e-10)

        return publish(directory, protocol, registry, cv, pd.DataFrame(validation_rows), predictions,
                       validation, window, pd.DataFrame(class_rows), pd.DataFrame(probabilities, index=validation.index))
