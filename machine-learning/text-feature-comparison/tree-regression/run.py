"""Tune 12 tree regressors and evaluate the selected tree on the Ridge holdout."""

import argparse
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from shared.data_preprocessing import historical_features, load_tasks
from shared.data_split import prepare_partitions, split_tasks
from shared.experiment import (
    ARTIFACTS, CACHE, DATASET, MODEL_CACHE, PREDICTION_COLUMNS, ROOT, TARGET,
    metrics, predict, save_json,
)
from shared.feature_engineering import TFIDF_WEIGHT, VOCABULARY_LIMITS
from tree_features import TreeFeatures, VARIANTS

SEED = 42
GRIDS = {
    "Random Forest": (
        dict(n_estimators=80, max_depth=5, min_samples_leaf=12, max_features=0.08),
        dict(n_estimators=120, max_depth=10, min_samples_leaf=4, max_features=0.12),
        dict(n_estimators=80, max_depth=4, min_samples_leaf=12, max_features=0.05, criterion="absolute_error"),
        dict(n_estimators=100, max_depth=8, min_samples_leaf=6, max_features=0.06, criterion="absolute_error"),
        dict(n_estimators=120, max_depth=10, min_samples_leaf=5, max_features=0.12, log_target=True),
    ),
    "Gradient Boosting": (
        dict(n_estimators=70, max_depth=2, learning_rate=0.05, loss="squared_error"),
        dict(n_estimators=120, max_depth=2, learning_rate=0.05, loss="huber"),
        dict(n_estimators=80, max_depth=2, learning_rate=0.05, loss="absolute_error"),
        dict(n_estimators=150, max_depth=3, learning_rate=0.04, loss="absolute_error"),
        dict(n_estimators=100, max_depth=1, learning_rate=0.04, loss="absolute_error"),
    ),
    "XGBoost": (
        dict(n_estimators=100, max_depth=2, learning_rate=0.05, objective="reg:squarederror"),
        dict(n_estimators=60, max_depth=2, learning_rate=0.04, objective="reg:absoluteerror"),
        dict(n_estimators=140, max_depth=3, learning_rate=0.05, objective="reg:absoluteerror"),
        dict(n_estimators=200, max_depth=5, learning_rate=0.04, objective="reg:absoluteerror"),
        dict(n_estimators=100, max_depth=1, learning_rate=0.04, objective="reg:absoluteerror"),
    ),
}


def make_model(family, params):
    options = dict(random_state=SEED, **params)
    if family == "Random Forest":
        log_target = options.pop("log_target", False)
        forest = RandomForestRegressor(n_jobs=1, **options)
        if log_target:
            return TransformedTargetRegressor(regressor=forest, func=np.log1p, inverse_func=np.expm1)
        return forest
    if family == "Gradient Boosting":
        return GradientBoostingRegressor(min_samples_leaf=8, max_features=0.1, subsample=0.8, **options)
    return XGBRegressor(
        n_jobs=1, tree_method="hist", device="cpu", colsample_bytree=0.25,
        subsample=0.8, min_child_weight=6, reg_lambda=2.0, max_bin=64, **options,
    )


def reference_scores(report, partitions):
    records = []
    for name, representation in (("minilm", "MiniLM"), ("hybrid", "TF-IDF + MiniLM")):
        directory = ROOT / f"{name}-ridge" / "results"
        training = json.loads((directory / "training.json").read_text())
        if training["dataset"] != report:
            raise ValueError(f"The dataset and split differ from the saved {name} Ridge run.")
        scores = json.loads((directory / "metrics.json").read_text())["scores"]
        for split, rows in partitions.items():
            saved = pd.read_csv(directory / f"{split}_predictions.csv", usecols=PREDICTION_COLUMNS)
            if (saved["issue_key"].tolist() != rows["issue_key"].tolist()
                    or not pd.to_datetime(saved["prediction_at"], utc=True).eq(
                        rows["prediction_at"].reset_index(drop=True)).all()
                    or not np.allclose(saved[TARGET], rows[TARGET], atol=1e-10, rtol=0)):
                raise ValueError(f"Saved Ridge predictions use different rows in {split}.")
            records.append(metric_row(
                f"Ridge ({name})", "Ridge", representation, True, split, scores[split]["ridge"],
            ))
    return records


def metric_row(experiment, model, representation, structured, split, scores):
    return dict(experiment=str(experiment), model=model, text_representation=representation,
                structured_features=structured, split=split, **scores)


def search_experiment(experiment, family, variant, matrices, targets, feature_groups):
    candidates = []
    best = None
    for number, params in enumerate(GRIDS[family], 1):
        model = make_model(family, params)
        start = perf_counter()
        model.fit(matrices["train"], targets["train"])
        elapsed = perf_counter() - start
        scores = {split: metrics(targets[split], predict(model, matrix)) for split, matrix in matrices.items()}
        estimator = model.regressor_ if isinstance(model, TransformedTargetRegressor) else model
        full_params = {key: "NaN" if isinstance(value, float) and np.isnan(value) else value
                       for key, value in estimator.get_params().items()}
        candidate = dict(candidate=number, parameters=full_params, grid_parameters=params,
                         target_transform="log1p" if isinstance(model, TransformedTargetRegressor) else "identity",
                         fit_seconds=elapsed, scores=scores)
        candidates.append(candidate)
        if best is None or scores["val"]["mae_days"] < best["scores"]["val"]["mae_days"]:
            best, best_model = candidate, model
        print(f"Experiment {experiment:02}, candidate {number}: validation MAE {scores['val']['mae_days']:.4f}", flush=True)
    config = dict(experiment=experiment, model=family, text_representation=variant[0],
                  structured_features=variant[1], features=feature_groups,
                  selected_candidate=best["candidate"], candidates=candidates)
    return best_model, config, best["scores"]


def permutation_importance(model, matrix, actual, groups, repeats=30):
    rng = np.random.default_rng(SEED)
    permutations = [rng.permutation(len(actual)) for _ in range(repeats)]
    original = metrics(actual, predict(model, matrix))["mae_days"]
    working = matrix.copy()
    rows = []
    for feature, columns in groups.items():
        changes = []
        for order in permutations:
            working[:, columns] = matrix[order, columns]
            score = metrics(actual, predict(model, working))["mae_days"]
            changes.append(score - original)
        working[:, columns] = matrix[:, columns]
        rows.append(dict(feature=feature, columns=columns.stop - columns.start, repeats=repeats,
                         mean_mae_increase_days=np.mean(changes), std_mae_increase_days=np.std(changes)))
    return pd.DataFrame(rows).sort_values("mean_mae_increase_days", ascending=False)


def run(args):
    from cohorts import archive_legacy_workflow

    archive_legacy_workflow()
    partitions, completions, report = prepare_partitions(DATASET)
    records = reference_scores(report, partitions)
    targets = {split: rows[TARGET].to_numpy() for split, rows in partitions.items()}
    median = float(np.median(targets["train"]))
    for split, actual in targets.items():
        records.append(metric_row("Baseline", "Training median", "None", False, split,
                                  metrics(actual, np.full(len(actual), median))))

    features = TreeFeatures(args.model_cache, args.offline).fit(partitions["train"])
    extracted = {split: features.extract(rows, CACHE) for split, rows in partitions.items()}
    configs = []
    winner = None
    for variant_index, variant in enumerate(VARIANTS, 1):
        groups = features.groups(*variant)
        widths = {field: columns.stop - columns.start for field, columns in groups.items()}
        matrices = {split: features.matrix(values, *variant) for split, values in extracted.items()}
        for family_index, family in enumerate(GRIDS):
            experiment = family_index * len(VARIANTS) + variant_index
            model, config, scores = search_experiment(experiment, family, variant, matrices, targets, widths)
            configs.append(config)
            for split, values in scores.items():
                records.append(metric_row(experiment, family, *variant, split, values))
            rank = (scores["val"]["mae_days"], experiment)
            if winner is None or rank < winner[0]:
                winner = rank, model, family, variant, matrices["val"], groups

    (_, experiment), model, family, variant, validation_matrix, groups = winner
    print(f"Selected experiment {experiment} on validation. Scoring held-out test.", flush=True)
    importance = permutation_importance(model, validation_matrix, targets["val"], groups)
    # Maintain a frozen pre-test outcome store throughout the holdout. The
    # test labels first enter model evaluation after the winner has been fixed.
    tasks, _ = load_tasks(DATASET)
    splits, _ = split_tasks(tasks)
    test = splits["test"]
    history = historical_features(test, completions)
    test = test.join(history, validate="one_to_one")
    test_features = features.extract(test, CACHE)
    actual = test[TARGET].to_numpy()
    predicted = predict(model, features.matrix(test_features, *variant))
    median_predictions = np.full(len(actual), median)
    records.append(metric_row(experiment, family, *variant, "test", metrics(actual, predicted)))
    records.append(metric_row("Baseline", "Training median", "None", False, "test",
                              metrics(actual, median_predictions)))
    predictions = test[PREDICTION_COLUMNS].assign(
        predicted_days=predicted, median_baseline_days=median_predictions,
        residual_days=actual - predicted,
    )

    args.results.mkdir(parents=True, exist_ok=True)
    args.bundle.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(model=model, features=features, variant=variant, experiment=experiment,
                     training_median_days=median, historical_completions=completions,
                     dataset_sha256=report["dataset_sha256"]), args.bundle)
    order = [str(i) for i in range(1, 13)] + ["Baseline", "Ridge (minilm)", "Ridge (hybrid)"]
    scores = pd.DataFrame(records)
    scores["experiment"] = pd.Categorical(scores["experiment"], categories=order, ordered=True)
    scores["split"] = pd.Categorical(scores["split"], categories=["train", "val", "test"], ordered=True)
    scores = scores.sort_values(["experiment", "split"])
    scores.to_csv(args.results / "metrics.csv", index=False)
    predictions.to_csv(args.results / "test_predictions.csv", index=False)
    importance.to_csv(args.results / "feature_importance.csv", index=False)
    save_json(args.results / "configurations.json", {
        "dataset": report,
        "seed": SEED,
        "selection_metric": "validation MAE in days",
        "candidate_tie_breaker": "first listed candidate",
        "experiment_tie_breaker": "lowest experiment ID",
        "prediction_floor_days": 0,
        "winner_experiment": experiment,
        "train_median_days": median,
        "test": {
            "scored": True, "strategy": "frozen pre-test completions",
            "model_refit": False, "history_latest_resolved_at": completions["resolved_at"].max().isoformat(),
            "rows": len(test),
        },
        "minilm": features.shared.encoder.embedding_config,
        "tfidf": {
            "ngram_range": [1, 2], "min_df": 2, "norm": "l2", "sublinear_tf": True,
            "max_features": VOCABULARY_LIMITS, "field_weight": TFIDF_WEIGHT,
        },
        "features": {
            "structured": ["task type", "priority", "assignee average completion days", "UTC weekday", "UTC month"],
            "missing_history_fallback": "past global median, or zero if no past completions",
            "matrix_dtype": "float32",
            "encoding": {**{split: values[2] for split, values in extracted.items()}, "test": test_features[2]},
        },
        "experiments": sorted(configs, key=lambda config: config["experiment"]),
        "runtime": {
            "python": platform.python_version(), "platform": platform.platform(), "cpu_threads": 1,
            "packages": {name: version(name) for name in (
                "numpy", "pandas", "scipy", "scikit-learn", "xgboost", "joblib", "matplotlib",
                "sentence-transformers", "transformers", "tokenizers", "torch",
            )},
        },
    })

    from plots import write_plots
    from report import write_report

    write_plots(args.results / "plots", scores, predictions, importance, experiment)
    write_report(args.results, scores, experiment)
    print(f"Saved experiment results in {args.results}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--bundle", type=Path, default=ARTIFACTS / "tree-regression" / "selected_model.joblib")
    parser.add_argument("--model-cache", type=Path, default=MODEL_CACHE)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    import torch

    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args)


if __name__ == "__main__":
    main()
