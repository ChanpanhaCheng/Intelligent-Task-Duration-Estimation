"""Chronological work-start experiments. No independent test scoring entry point."""

from dataclasses import asdict, replace
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from platform import python_version
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.stats import spearmanr
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, QuantileRegressor, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier, XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
for name in ("machine-learning", "experiment/hybrid_duration", "experiment/duration_improvement",
             "experiment/ridge_validation"):
    if str(ROOT / name) not in sys.path:
        sys.path.insert(0, str(ROOT / name))

from duration_features import completion_mask, verified_assignees
from hybrid_features import FittedFeatures, Representation, task_features
from preprocessing import HISTORICAL_KEYS, TARGET
from run_duration import paired_intervals
from run_hybrid import FIT_CACHE, SEED, Trial, Window, combined_assets, evaluate, make_bundle, predict_verified
from semantic import encode
from subset_data import manifest_sha256, prepare_subset
from subset_experiment import MODEL_CACHE, MODEL_REVISION, _checkpoint_files

OUTPUT = Path(__file__).resolve().parent
PRIOR = ROOT / "experiment/hybrid_duration"
TRAINERS = ("ridge", "ridge10", "median_quantile", "forest", "boosting", "xgboost", "catboost")
CLASSIFIERS = ("dummy", "logistic", "forest", "xgboost", "catboost")
TASKS = {"PD-E5-gt1": (1,), "PD-E5-gt7": (7,), "PD-E5-gt20": (20,), "PD-E6": (1, 7)}
QUANTILES = (.1, .5, .9)
INTERVALS = ("historical", "linear", "boosting", "catboost", "boosting_calibration_control", "cqr")
RECOVERED = ("age", "developer_history", "project_history")
MIN_EXPERT = 20
MIN_CAL = 25
PROPER_FRACTION = .75
GATE = "logistic"
BASELINE, A3, E6, Q1 = (f"PD-E{i}" for i in range(4))
EXTRA_ARTIFACTS = ("feature_availability_audit", "feature_ablation", "classification_results",
                   "duration_segment_metrics", "long_duration_analysis", "prediction_interval_metrics",
                   "fold_metrics", "validation_predictions", "experiment_results")


def classes(durations, bounds):
    return np.searchsorted(bounds, durations, side="left")


def chronological_calibration(fit, cutoff):
    # The date is chosen using start times. Labels affect only maturity eligibility.
    fit = fit.sort_values("prediction_at", kind="stable")
    boundary = fit["prediction_at"].iloc[int(PROPER_FRACTION * len(fit))]
    proper = fit.loc[fit["prediction_at"].lt(boundary) & fit["resolved_at"].lt(boundary)]
    calibration = fit.loc[fit["prediction_at"].ge(boundary) & fit["resolved_at"].lt(cutoff)]
    if len(proper) < MIN_CAL or len(calibration) < MIN_CAL:
        raise ValueError("Insufficient chronological proper-fit or calibration data.")
    assert proper["resolved_at"].lt(calibration["prediction_at"].min()).all()
    assert calibration["resolved_at"].lt(cutoff).all()
    return proper, calibration, boundary


def history_stats(mask, labels):
    values = labels[mask]
    if not len(values):
        return np.zeros(5)
    return np.array([len(values), np.mean(values), np.median(values), np.std(values), np.mean(values > 7)])


def extras_for(groups, rows, frame, ids, reference, ref_frame, ref_ids, cutoff):
    extra = {}
    if "age" in groups:
        age = (rows["prediction_at"] - rows["created_at"]).dt.total_seconds().div(86400)
        if not (age.notna() & age.ge(0)).all():
            raise ValueError("Missing or invalid creation-to-start age.")
        extra["age"] = np.log1p(age.to_numpy())[:, None]
    if not set(groups).intersection(RECOVERED[1:]):
        return extra
    eligible = completion_mask(rows, reference, cutoff)
    labels = reference[TARGET].to_numpy()
    project = ref_frame["project_id"].to_numpy()
    task_type = ref_frame["task_type_standard"].to_numpy()
    identity = ref_ids.fillna("").to_numpy()
    projects, people = [], []
    for past, current, person in zip(eligible, frame.itertuples(), ids, strict=True):
        global_stats = history_stats(past, labels)
        scope = past & (project == current.project_id)
        project_stats = history_stats(scope, labels)
        typed = history_stats(scope & (task_type == current.task_type_standard), labels)
        person_stats = history_stats(past & (identity == person), labels) if pd.notna(person) else np.zeros(5)

        def smooth(local, anchor):
            n = local[0]
            return np.r_[np.log1p(n), (n * local[1:] + 5 * anchor[1:]) / (n + 5)]

        scoped = smooth(project_stats, global_stats)
        projects.append(np.r_[scoped, smooth(typed, np.r_[project_stats[0], scoped[1:]])])
        people.append(np.r_[smooth(person_stats, np.r_[project_stats[0], scoped[1:]]), pd.notna(person)])
    if "project_history" in groups:
        extra["project_history"] = np.asarray(projects)
    if "developer_history" in groups:
        extra["developer_history"] = np.asarray(people)
    return extra


class FeatureWindow(Window):
    def __init__(self, fit, score, cutoff, features, vectors, assigned):
        super().__init__(fit, score, cutoff, features, vectors, assigned, None)
        self.score = score
        self.requests = self.requests.join(pd.concat([fit["created_at"], score["created_at"]]))

    def matrix(self, trial):
        if not set(trial.groups).intersection(RECOVERED):
            return super().matrix(trial)
        key = trial.rep, trial.groups, trial.regime
        if key not in self.matrices:
            active, _ = self.training(trial)
            extra = extras_for(trial.groups, self.requests, self.frame, self.assigned, self.fit,
                               self.frame.iloc[:self.n], self.assigned.iloc[:self.n], self.cutoff)
            fitted = FittedFeatures(self.frame.iloc[active], self.vectors,
                                    {name: block[active] for name, block in extra.items()}, trial.groups, trial.rep)
            self.matrices[key] = fitted.transform(self.frame, self.vectors, extra), fitted, None
        return self.matrices[key]

    def feature_bundle(self, trial, config, checkpoint):
        _, fitted, _ = self.matrix(trial)
        return {
            "trial": trial, "config": config, "checkpoint": checkpoint, "transformer": fitted,
            "reference": self.fit[["prediction_at", "resolved_at", "issue_key", TARGET]].copy(),
            "reference_features": self.frame.iloc[:self.n][["project_id", "task_type_standard"]].copy(),
            "reference_ids": self.assigned.iloc[:self.n].copy(), "cutoff": self.cutoff,
        }


def matrix_for_requests(bundle, rows, assignees=None):
    rows = rows.assign(prediction_at=pd.to_datetime(rows["prediction_at"], utc=True, format="mixed"))
    if not rows["prediction_at"].ge(bundle["cutoff"]).all():
        raise ValueError("Request predates fitted cutoff.")
    trial = bundle["trial"]
    if "age" in trial.groups:
        rows = rows.assign(created_at=pd.to_datetime(rows["created_at"], utc=True, format="mixed"))
    features = task_features(rows, bundle["config"], development_only=False)
    vectors = encode(features, FIT_CACHE, bundle["checkpoint"]) if "semantic" in trial.groups else {}
    ids = assignees.reindex(rows.index) if assignees is not None else pd.Series(pd.NA, index=rows.index)
    extra = extras_for(trial.groups, rows, features, ids, bundle["reference"], bundle["reference_features"],
                       bundle["reference_ids"], bundle["cutoff"])
    return bundle["transformer"].transform(features, vectors, extra)


def classifier_for(name, categories):
    if name == "dummy":
        return DummyClassifier(strategy="prior")
    if name == "logistic":
        return LogisticRegression(C=.1, max_iter=2000, random_state=SEED)
    if name == "forest":
        return RandomForestClassifier(n_estimators=48, max_depth=4, min_samples_leaf=8,
                                      random_state=SEED, n_jobs=1)
    if name == "xgboost":
        return XGBClassifier(n_estimators=48, max_depth=3, learning_rate=.05, min_child_weight=5,
                             random_state=SEED, n_jobs=1, objective="binary:logistic" if categories == 2 else "multi:softprob")
    return CatBoostClassifier(iterations=48, depth=3, learning_rate=.05, random_seed=SEED,
                              thread_count=1, allow_writing_files=False, verbose=False)


def regression_for(name, quantile=.5):
    if name in ("ridge", "ridge10"):
        return Ridge(alpha=1. if name == "ridge" else 10.)
    if name in ("linear", "median_quantile"):
        return QuantileRegressor(quantile=quantile, alpha=.001, solver="highs")
    if name == "forest":
        return RandomForestRegressor(n_estimators=48, max_depth=3, min_samples_leaf=8,
                                     random_state=SEED, n_jobs=1)
    if name == "boosting":
        return GradientBoostingRegressor(loss="quantile", alpha=quantile, n_estimators=48, max_depth=3,
                                         min_samples_leaf=8, learning_rate=.05, random_state=SEED)
    if name == "xgboost":
        return XGBRegressor(objective="reg:absoluteerror", n_estimators=48, max_depth=3,
                            learning_rate=.05, min_child_weight=5, random_state=SEED, n_jobs=1)
    return CatBoostRegressor(loss_function=f"Quantile:alpha={quantile}", iterations=48, depth=3,
                             learning_rate=.05, random_seed=SEED, thread_count=1,
                             allow_writing_files=False, verbose=False)


def fit_model(name, matrix, actual, quantile=.5):
    return regression_for(name, quantile).fit(matrix, np.log1p(actual))


def predict_model(model, matrix):
    if isinstance(model, float):
        return np.full(matrix.shape[0], model)
    return np.maximum(0., np.expm1(model.predict(matrix)))


def expert_support(labels, maximum=99):
    # Training class empirical support in log-days, centered at its median.
    grid = np.quantile(np.log1p(labels), (np.arange(maximum) + .5) / maximum)
    return grid - np.median(np.log1p(labels))


def fit_experts(name, matrix, actual, bounds):
    labels_by_class = classes(actual, bounds)
    experts, supports, counts = [], [], []
    for label in range(len(bounds) + 1):
        group = labels_by_class == label
        values = actual[group]
        if not len(values):
            raise ValueError("Expert class has no fit support.")
        experts.append(fit_model(name, matrix[group], values) if len(values) >= MIN_EXPERT else float(np.median(values)))
        supports.append(expert_support(values))
        counts.append(len(values))
    return {"experts": experts, "supports": supports, "counts": counts, "bounds": bounds}


def mixture_predictions(bundle, matrix, probabilities):
    bounds = bundle["bounds"]
    lower = np.r_[0., np.nextafter(np.asarray(bounds, dtype=float), np.inf)]
    upper = np.r_[bounds, np.inf]
    conditional = np.clip(np.column_stack([predict_model(model, matrix) for model in bundle["experts"]]), lower, upper)
    hard = conditional[np.arange(len(probabilities)), probabilities.argmax(axis=1)]
    mean = np.sum(probabilities * conditional, axis=1)
    shifted = np.expm1(np.log1p(conditional[:, :, None]) + np.asarray(bundle["supports"])[None, :, :])
    support = np.clip(shifted, lower[None, :, None], upper[None, :, None]).reshape(len(hard), -1)
    weights = np.repeat(probabilities / len(bundle["supports"][0]), len(bundle["supports"][0]), axis=1)
    order = np.argsort(support, axis=1)
    cdf = np.cumsum(np.take_along_axis(weights, order, axis=1), axis=1)
    median = support[np.arange(len(hard)), order[np.arange(len(hard)), (cdf >= .5).argmax(axis=1)]]
    return hard, mean, median, conditional


def quantile_forecasts(models, matrix):
    raw = np.column_stack([predict_model(model, matrix) for model in models])
    return np.sort(raw, axis=1), (np.diff(raw, axis=1) < 0).any(axis=1)


def calibrate(quantile, actual):
    scores = np.maximum(quantile[:, 0] - actual, actual - quantile[:, 2])
    rank = int(np.ceil((len(scores) + 1) * (QUANTILES[-1] - QUANTILES[0])))
    return max(0., float(np.partition(scores, rank - 1)[rank - 1]))


def widen(quantile, adjustment):
    return np.column_stack([np.maximum(0., quantile[:, 0] - adjustment), quantile[:, 1],
                            quantile[:, 2] + adjustment])


def summarize(actual, predictions):
    tail = actual > 20
    return {
        "mae": mean_absolute_error(actual, predictions),
        "rmse": root_mean_squared_error(actual, predictions),
        "r2": r2_score(actual, predictions),
        "spearman": spearmanr(actual, predictions).statistic if np.ptp(predictions) else np.nan,
        "tail_n": tail.sum(),
        "tail_mae": np.abs(actual[tail] - predictions[tail]).mean() if tail.any() else np.nan,
        "tail_underprediction": (predictions[tail] < actual[tail]).mean() if tail.any() else np.nan,
    }


def load_references():
    prior = json.loads((PRIOR / "experiment_config.json").read_text())
    refs = {}
    for key, old in zip((BASELINE, A3, E6, Q1), ("E0", "E1", "E6", "Q1"), strict=True):
        payload = prior["trials"][old].copy()
        representation = payload.pop("rep")
        for field in ("word_ngram", "char_ngram"):
            representation[field] = tuple(representation[field])
        payload["groups"] = tuple(payload["groups"])
        refs[key] = replace(Trial(rep=Representation(**representation), **payload), key=key)
    return prior, refs


def trial_design(refs):
    base = refs[E6]
    structured = (*base.groups, "structured")
    return {
        **refs,
        "PD-NLP-lexical": replace(base, key="PD-NLP-lexical", label="Matched TF-IDF only", groups=("lexical",)),
        "PD-NLP-semantic": replace(base, key="PD-NLP-semantic", label="Matched MiniLM only", groups=("semantic",)),
        "PD-NLP-unweighted": replace(base, key="PD-NLP-unweighted", label="Unit-weight TF-IDF + MiniLM",
                                     rep=replace(base.rep, description_weight=1., lexical_weight=1., semantic_weight=1.)),
        "PD-NLP-structured": replace(base, key="PD-NLP-structured", label="E6 + structured", groups=structured),
        **{
            f"PD-ablate-{group}": replace(base, key=f"PD-ablate-{group}", label=f"E6 + {group}",
                                         groups=(*base.groups, group))
            for group in (*RECOVERED, "complexity")
        },
        "PD-E4": replace(base, key="PD-E4", label="E6 + structured, age and histories",
                          groups=(*structured, *RECOVERED)),
        **{
            f"PD-E4-drop-{group}": replace(base, key=f"PD-E4-drop-{group}", label=f"E4 without {group}",
                                          groups=tuple(item for item in (*structured, *RECOVERED) if item != group))
            for group in ("structured", *RECOVERED)
        },
    }


def benchmark_window(window, trials):
    actual = window.score[TARGET].to_numpy()
    rows, predictions, fitted_models = [], {}, {}
    for key, trial in trials.items():
        original, predictions[key], fitted_models[key] = evaluate(trial, window, window.score)
        rows.append({"experiment": key, "label": trial.label, "training_mae": original["training_mae"],
                     **summarize(actual, predictions[key])})
    return rows, predictions, fitted_models


def architecture_window(window, reduced, proper_window):
    from predictive_reporting import classification_metrics, interval_metrics

    matrix, _, _ = window.matrix(reduced)
    train, score = matrix[:window.n], matrix[window.n:]
    y, actual = window.actual, window.score[TARGET].to_numpy()
    metrics, pred, models = [], {}, {}
    class_rows, probabilities, classifiers = [], {}, {}
    interval_rows, intervals, interval_models = [], {}, {}

    def record(key, label, fit_pred, score_pred, support=None):
        pred[key] = score_pred
        metrics.append({"experiment": key, "label": label, "training_mae": mean_absolute_error(y, fit_pred),
                        "expert_fit_counts": json.dumps(support) if support else "", **summarize(actual, score_pred)})

    for task, bounds in TASKS.items():
        train_label = classes(y, bounds)
        score_label = classes(actual, bounds)
        for name in CLASSIFIERS:
            classifier = classifier_for(name, len(bounds) + 1).fit(train, train_label)
            if not np.array_equal(classifier.classes_, np.arange(len(bounds) + 1)):
                raise ValueError("A gate training class is absent.")
            prob = classifier.predict_proba(score)
            assert np.isfinite(prob).all() and np.allclose(prob.sum(axis=1), 1)
            classifiers[task, name] = classifier
            probabilities[task, name] = prob
            class_rows.extend(classification_metrics(task, name, score_label, prob))

    for name in TRAINERS:
        key = f"PD-single-{name}"
        global_model = fit_model(name, train, y)
        models[key] = global_model
        record(key, f"Matched single-stage {name}", predict_model(global_model, train), predict_model(global_model, score))
        for task, designs in (("PD-E6", ("PD-E7", "PD-E8-mean", "PD-E8-median", "PD-oracle")),
                              ("PD-E5-gt1", ("PD-E9",))):
            bounds = TASKS[task]
            expert = fit_experts(name, train, y, bounds)
            models[task, name] = expert
            fit_output = mixture_predictions(expert, train, classifiers[task, GATE].predict_proba(train))
            score_output = mixture_predictions(expert, score, probabilities[task, GATE])
            for index, design in enumerate(designs):
                if design == "PD-oracle":
                    train_pred = fit_output[3][np.arange(len(y)), classes(y, bounds)]
                    score_pred = score_output[3][np.arange(len(actual)), classes(actual, bounds)]
                else:
                    train_pred, score_pred = fit_output[index], score_output[index]
                record(f"{design}-{name}", f"{design} · {name}", train_pred, score_pred, expert["counts"])

    for name in INTERVALS[:4]:
        if name == "historical":
            models_q = list(map(float, np.quantile(y, QUANTILES)))
        else:
            models_q = [fit_model(name, train, y, level) for level in QUANTILES]
        interval_models[name] = models_q
        fit_q, _ = quantile_forecasts(models_q, train)
        score_q, crossing = quantile_forecasts(models_q, score)
        intervals[name] = score_q
        record(f"PD-E10-{name}", f"Interval median · {name}", fit_q[:, 1], score_q[:, 1])
        interval_rows.extend(interval_metrics(name, actual, score_q, crossing))

    inner_matrix, _, _ = proper_window.matrix(reduced)
    proper = inner_matrix[:proper_window.n]
    calibration = inner_matrix[proper_window.n:]
    proper_models = [fit_model("boosting", proper, proper_window.actual, level) for level in QUANTILES]
    calibration_q, _ = quantile_forecasts(proper_models, calibration)
    calibration_y = proper_window.score[TARGET].to_numpy()
    correction = calibrate(calibration_q, calibration_y)
    # The final score set never enters the proper-fit or calibration window.
    feature_bundle = proper_window.feature_bundle(reduced, None, None)
    score_q, crossing = quantile_forecasts(proper_models, feature_bundle["transformer"].transform(
        window.frame.iloc[window.n:], window.vectors, {}))
    fit_q, _ = quantile_forecasts(proper_models, feature_bundle["transformer"].transform(
        window.frame.iloc[:window.n], window.vectors, {}))
    for name, adjustment in (("boosting_calibration_control", 0.), ("cqr", correction)):
        score_q_adjusted = widen(score_q, adjustment)
        intervals[name] = score_q_adjusted
        interval_rows.extend(interval_metrics(name, actual, score_q_adjusted, crossing,
                                              calibration_n=len(calibration_y), adjustment=adjustment))
    record("PD-E11-cqr", "Conformalized boosting median", fit_q[:, 1], score_q[:, 1])
    interval_models["cqr"] = {"models": proper_models, "adjustment": correction}
    return metrics, pred, models, class_rows, probabilities, classifiers, interval_rows, intervals, interval_models


def score_saved(bundle, rows, assignees=None):
    """Score verified work-start requests without resolution data or target labels."""
    mode = bundle["kind"]
    if mode == "reference":
        return predict_verified(bundle["pipeline"], rows, assignees)
    matrix = matrix_for_requests(bundle["features"], rows, assignees)
    if mode == "regression":
        return predict_model(bundle["model"], matrix)
    if mode == "feature_regression":
        from run_hybrid import forecast

        return forecast(bundle["model"], matrix, bundle["features"]["trial"].target)
    if mode == "classification":
        return bundle["model"].predict_proba(matrix)
    if mode == "interval":
        ordered, _ = quantile_forecasts(bundle["model"], matrix)
        return widen(ordered, bundle.get("adjustment", 0.))
    predictions = mixture_predictions(bundle["model"], matrix, bundle["gate"].predict_proba(matrix))
    return predictions[("hard", "mean", "median").index(mode)]


def fit_eval(window, trials, reduced, features, vectors, ids):
    proper, calibration, boundary = chronological_calibration(window.fit, window.cutoff)
    inner = FeatureWindow(proper, calibration, boundary, features, vectors, ids)
    references, pred, estimators = benchmark_window(window, trials)
    scored = architecture_window(window, reduced, inner)
    chronology = {"outer_cutoff": window.cutoff.isoformat(), "proper_cutoff": boundary.isoformat(),
                  "proper_n": len(proper), "calibration_n": len(calibration),
                  "maturity_gap_n": len(window.fit) - len(proper) - len(calibration),
                  "max_proper_resolved": proper["resolved_at"].max().isoformat(),
                  "max_calibration_resolved": calibration["resolved_at"].max().isoformat()}
    return references, pred, estimators, scored, chronology, inner


def save_candidates(directory, trials, reduced, window, inner, fitted, scored, choices, config, checkpoint,
                    held, ids, point_predictions):
    _, _, models, _, probs, classifiers, _, intervals, interval_models = scored
    feature_matrix = window.feature_bundle(reduced, config, checkpoint)
    inner_matrix = inner.feature_bundle(reduced, config, checkpoint)
    bundles, expected = {}, {}
    for key in {*choices["point_candidates"], *choices["retained_additions"], BASELINE, A3, E6, Q1}:
        if key in trials:
            trial = trials[key]
            model = fitted[key]
            if set(trial.groups).intersection(RECOVERED):
                bundles[key] = {"kind": "feature_regression", "features": window.feature_bundle(trial, config, checkpoint),
                                "model": model[0]}
            else:
                bundles[key] = {"kind": "reference", "pipeline": make_bundle(trial, model, window, config, checkpoint)}
        elif key.startswith("PD-single-"):
            bundles[key] = {"kind": "regression", "features": feature_matrix, "model": models[key]}
        elif key.startswith(("PD-E10-", "PD-E11-")):
            continue
        else:
            name = key.rsplit("-", 1)[-1]
            hurdle = key.startswith("PD-E9-")
            task = "PD-E5-gt1" if hurdle else "PD-E6"
            method = "hard" if hurdle or key.startswith("PD-E7-") else key.split("-")[2]
            bundles[key] = {"kind": method, "features": feature_matrix, "model": models[task, name],
                            "gate": classifiers[task, GATE]}
        expected[key] = point_predictions[key].to_numpy()

    for task, name in set(choices["classifiers"].items()) | {("PD-E5-gt7", GATE), ("PD-E6", GATE), ("PD-E5-gt1", GATE)}:
        key = f"{task}-{name}"
        bundles[key] = {"kind": "classification", "features": feature_matrix, "model": classifiers[task, name]}
        expected[key] = probs[task, name]

    for name in (*INTERVALS[:4], "cqr"):
        key = f"interval-{name}"
        cqr = name == "cqr"
        bundles[key] = {"kind": "interval", "features": inner_matrix if cqr else feature_matrix,
                        "model": interval_models[name]["models"] if cqr else interval_models[name],
                        "adjustment": interval_models[name]["adjustment"] if cqr else 0.}
        expected[key] = intervals[name]

    model_path = directory / "candidate_pipelines.joblib"
    joblib.dump(bundles, model_path, compress=3)
    restored = joblib.load(model_path)
    flags = window.frame.loc[held.index, "has_description"]
    sample = [np.flatnonzero(flags.eq(has_description).to_numpy())[0] for has_description in (0, 1)]
    request = held.iloc[sample].drop(columns=[TARGET, "resolved_at"])
    verification = {}
    for key in sorted(restored):
        target = expected[key][sample]
        replay = score_saved(restored[key], request, ids)
        # Float32 projections may round differently with a two-row request batch.
        np.testing.assert_allclose(replay, target, atol=1e-5, rtol=1e-7, err_msg=key)
        verification[key] = {"max_absolute_difference": float(np.max(np.abs(replay - target))), "requests": 2,
                             "atol": 1e-5, "rtol": 1e-7}
    (directory / "saved_model_verification.json").write_text(json.dumps(verification, indent=2) + "\n")


def classify_selection(cv_class):
    # Macro F1 is selected on training folds, using a class-aware dummy as a diagnostic.
    overall = cv_class.loc[cv_class["class"].eq("overall")]
    scored = overall.groupby(["task", "classifier"])["macro_f1"].mean()
    return {task: scored.loc[task].sort_values(ascending=False, kind="stable").index[0] for task in TASKS}


def run(directory=OUTPUT):
    """Run development-only experiments and persist a pre-validation frozen configuration."""
    from cohorts import cohort_membership
    from feature_recovery import reconstruct_development
    from predictive_reporting import publish

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    prior, references = load_references()
    trials = trial_design(references)
    reduced = replace(references[E6], key="PD-reduced", label="All-label reduced E6 + structured",
                      groups=("lexical", "semantic", "structured"), regime="all",
                      rep=replace(references[E6].rep, mini_pca=32, tree=True))
    config, partitions, folds, split, manifest, source, cohorts = prepare_subset()
    fit, held = partitions["train"], partitions["val"]
    cut = pd.Timestamp(split["validation_start_utc"])
    assert fit.index.intersection(held.index).empty and fit["resolved_at"].lt(cut).all()
    for frame in (fit, held, *(frame for train, score, _ in folds for frame in (train, score))):
        assert cohort_membership(frame["issue_key"], frame["prediction_at"]).eq("development").all()
        assert frame[TARGET].ge(0).all() and np.isfinite(frame[TARGET]).all()
    candidates = cohorts["Validated candidates"]
    ids = verified_assignees(candidates, config)
    archive, digest = next((name, digest) for name, digest in config["reviewed_archives"].items() if "/jira-expanded/" in name)
    assignments, _ = reconstruct_development(candidates, ROOT / archive, reviewed_sha256=digest)
    status = pd.Series(np.select([ids.notna(), assignments["assignee_id_evidence"].notna()],
                                 ["Verified assignee", "Verified unassigned"], default="Unknown assignment"),
                       index=ids.index)
    files = _checkpoint_files(MODEL_CACHE)
    checkpoint = sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    assert checkpoint == prior["checkpoint_hash"]
    train_features = task_features(fit, config)
    folds_metrics, cv_class_rows, cv_interval_rows, windows = [], [], [], []
    with threadpool_limits(limits=4):
        vectors = encode(train_features, FIT_CACHE, checkpoint)
        for fold, (train, score, cutoff) in enumerate(folds, 1):
            window = FeatureWindow(train, score, cutoff, train_features, vectors, ids)
            benchmark, _, _, panel, chronology, _ = fit_eval(window, trials, reduced, train_features, vectors, ids)
            windows.append({"fold": fold, **chronology, "train_n": len(train), "score_n": len(score),
                            "threshold_train_counts": {task: np.bincount(classes(window.actual, bounds)).tolist()
                                                       for task, bounds in TASKS.items()}})
            folds_metrics.extend({"fold": fold, "train_n": len(train), "score_n": len(score),
                                  "cutoff": cutoff.isoformat(), **metrics} for metrics in [*benchmark, *panel[0]])
            cv_class_rows.extend({"fold": fold, "partition": "training_cv", **metrics} for metrics in panel[3])
            cv_interval_rows.extend({"fold": fold, "partition": "training_cv", **metrics} for metrics in panel[6])
            print(f"Completed training fold {fold}/5", flush=True)

        cv = pd.DataFrame(folds_metrics)
        means = cv.groupby("experiment")["mae"].mean().sort_values()
        point_means = means.loc[~means.index.str.startswith("PD-oracle")]
        point_means = point_means.drop(index="PD-E10-historical")
        splits = cv.pivot(index="fold", columns="experiment", values="mae")
        addition_ids = [key for key in trials if key.startswith(("PD-E4", "PD-ablate-"))]
        addition_ids.append("PD-NLP-structured")
        retained = [key for key in addition_ids if means[key] < means[E6] and (splits[key] < splits[E6]).sum() >= 4]
        eligible = point_means.drop(index=set(addition_ids) - set(retained))
        families = ("PD-single-", "PD-E7-", "PD-E8-mean-", "PD-E8-median-", "PD-E9-")
        architecture_leaders = {family.rstrip("-"): means.loc[means.index.str.startswith(family)].index[0] for family in families}
        advanced = point_means.drop(index=[BASELINE, A3, E6, Q1])
        interval_cv = pd.DataFrame(cv_interval_rows)
        pinball = interval_cv.loc[interval_cv["segment"].eq("all")].groupby("method")["mean_pinball"].mean()
        interval_choice = pinball.reindex(INTERVALS[:4]).sort_values().index[0]
        choices = {
            "point_leader": eligible.index[0], "new_point_leader": advanced.index[0],
            "retained_additions": retained, "architectures": architecture_leaders,
            "point_candidates": sorted({*architecture_leaders.values(), eligible.index[0], advanced.index[0]}),
            "classifiers": classify_selection(pd.DataFrame(cv_class_rows)), "interval": interval_choice,
            "routing_classifier": GATE,
        }
        protocol = {
            "seed": SEED, "minilm_revision": MODEL_REVISION, "checkpoint_hash": checkpoint, "checkpoint_files": files,
            "manifest_sha256": manifest_sha256(manifest), "dataset_sha256": source["dataset_sha256"],
            "split": split, "cohort": {"train": len(fit), "validation": len(held), "training_folds": windows},
            "thresholds": TASKS, "threshold_policy": "Prespecified 1, 7 and 20 days; 1/7 fixed for routing, training support verified.",
            "min_expert_n": MIN_EXPERT, "cqr_min_calibration_n": MIN_CAL, "cqr_proper_fraction": PROPER_FRACTION,
            "quantiles": QUANTILES, "families": TRAINERS, "classifier_families": CLASSIFIERS,
            "ridge_alpha_grid": [1., 10.],
            "advancement": {"median_fold_wins_at_least": 4, "weekly_lower_gt": .5, "fortnightly_lower_gt": 0.,
                            "bootstrap_draws_per_block_scheme": 5000},
            "selection": choices, "trials": {key: asdict(trial) for key, trial in trials.items()},
            "shared_routing_trial": asdict(reduced),
            "versions": {"python": python_version(), **{name: version(name) for name in (
                "numpy", "pandas", "scipy", "scikit-learn", "xgboost", "catboost", "joblib", "matplotlib",
                "sentence-transformers", "transformers", "torch", "threadpoolctl", "nbformat", "nbclient")}},
            "code_sha256": {name: sha256((OUTPUT / name).read_bytes()).hexdigest()
                            for name in ("predictive_pipeline.py", "predictive_reporting.py")},
            "independent_test": "unscored",
        }
        (directory / "experiment_config.json").write_text(json.dumps(protocol, indent=2) + "\n")
        print("Froze training-CV selections before validation scoring.", flush=True)

        held_features = task_features(held, config)
        all_features = pd.concat([train_features, held_features], verify_integrity=True)
        all_vectors = combined_assets(vectors, encode(held_features, FIT_CACHE, checkpoint))
        outer = FeatureWindow(fit, held, cut, all_features, all_vectors, ids)
        references, predictions, estimated, panel, chronology, inner = fit_eval(
            outer, trials, reduced, all_features, all_vectors, ids,
        )
        point_rows, point_pred, _, c_rows, probabilities, _, i_rows, interval_pred, _ = panel
        prediction_df = pd.DataFrame({**predictions, **point_pred}, index=held.index)
        old_predictions = pd.read_csv(PRIOR / "validation_predictions.csv")
        for key, old in zip((BASELINE, A3, E6, Q1), ("E0", "E1", "E6", "Q1"), strict=True):
            previous = old_predictions.loc[old_predictions.experiment.eq(old)]
            assert previous.issue_key.tolist() == held["issue_key"].tolist()
            np.testing.assert_allclose(previous.prediction_days, prediction_df[key], rtol=1e-9, atol=1e-9)
        assert np.isfinite(prediction_df).all().all() and prediction_df.ge(0).all().all()
        assert all(np.isfinite(values).all() and np.diff(values, axis=1).min() >= 0 and values.min() >= 0
                   for values in interval_pred.values())
        score_class = pd.DataFrame([*cv_class_rows, *({"fold": np.nan, "partition": "validation", **r} for r in c_rows)])
        score_interval = pd.DataFrame([*cv_interval_rows, *({"fold": np.nan, "partition": "validation", **r}
                                                         for r in i_rows)])
        publish(directory, protocol, partitions, cohorts, ids, status, outer, chronology, cv, prediction_df,
                pd.DataFrame([*references, *point_rows]), score_class, probabilities, score_interval, interval_pred)
        save_candidates(directory, trials, reduced, outer, inner, estimated, panel, choices, config, checkpoint,
                        held, ids, prediction_df)
        print(f"Published results for {len(held)} validation tasks and verified saved model replay.", flush=True)
    return directory


if __name__ == "__main__":
    run()
