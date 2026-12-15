"""Train and evaluate the two controlled Ridge experiments."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from threadpoolctl import threadpool_limits

from shared.data_preprocessing import DATASET, TARGET
from shared.data_split import prepare_partitions
from shared.feature_engineering import ComparisonFeatures, TFIDF_WEIGHT, VOCABULARY_LIMITS

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT.parents[1] / "artifacts"
CACHE = ARTIFACTS / "text-feature-comparison" / "embeddings"
MODEL_CACHE = ARTIFACTS / "preprocessing" / "model_cache"
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
PREDICTION_COLUMNS = ["issue_key", "prediction_at", TARGET]


def metrics(actual, predicted):
    return {
        "mae_days": float(mean_absolute_error(actual, predicted)),
        "rmse_days": float(root_mean_squared_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else None,
    }


def predict(model, features):
    # Apply the same fixed physical lower bound before selection and evaluation.
    return np.maximum(model.predict(features), 0)


def save_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def train(dataset, results, hybrid, model_cache, offline):
    partitions, completions, report = prepare_partitions(dataset)
    targets = {name: rows[TARGET].to_numpy() for name, rows in partitions.items()}
    extractor = ComparisonFeatures(hybrid, model_cache, offline)
    started = perf_counter()
    extractor.fit(partitions["train"])
    fit_features_seconds = perf_counter() - started
    matrices = {}
    transform_times = {}
    for name, rows in partitions.items():
        matrices[name], transform_times[name] = extractor.transform(rows, CACHE)

    search = []
    models = []
    for alpha in ALPHAS:
        model = Ridge(alpha=alpha, solver="lsqr", tol=1e-8, max_iter=10000)
        started = perf_counter()
        model.fit(matrices["train"], targets["train"])
        seconds = perf_counter() - started
        if int(model.n_iter_[0]) >= model.max_iter:
            raise RuntimeError(f"Ridge reached its iteration limit at alpha {alpha}")
        models.append(model)
        search.append({
            "alpha": alpha,
            "training_seconds": seconds,
            "validation_mae_days": float(mean_absolute_error(
                targets["val"], predict(model, matrices["val"])
            )),
        })
    best = min(range(len(search)), key=lambda index: search[index]["validation_mae_days"])
    model = models[best]
    results.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model,
        "features": extractor,
        "train_median_days": float(np.median(targets["train"])),
        "historical_completions": completions,
        "dataset": report,
    }, results / "model.joblib")
    save_json(results / "training.json", {
        "dataset": report,
        "representation": "hybrid" if hybrid else "minilm",
        "feature_dimensions": extractor.dimensions(),
        "feature_count": sum(extractor.dimensions().values()),
        "minilm": extractor.encoder.embedding_config,
        "tfidf": {
            "ngram_range": [1, 2], "min_df": 2, "norm": "l2", "sublinear_tf": True,
            "max_features": VOCABULARY_LIMITS, "field_weight": TFIDF_WEIGHT,
        } if hybrid else None,
        "ridge": {
            "selected_alpha": model.alpha,
            "solver": model.solver,
            "tol": model.tol,
            "max_iter": model.max_iter,
            "selected_fit_seconds": search[best]["training_seconds"],
            "search_fit_seconds": sum(row["training_seconds"] for row in search),
            "search": search,
        },
        "feature_fit_seconds": fit_features_seconds,
        "transforms": transform_times,
        "feature_extraction_seconds": fit_features_seconds + sum(
            row["minilm_seconds"] + row["assembly_seconds"] for row in transform_times.values()
        ),
        "runtime": {
            "python": platform.python_version(), "platform": platform.platform(), "cpu_threads": 1,
            "packages": {name: version(name) for name in (
                "numpy", "pandas", "scipy", "scikit-learn", "joblib", "matplotlib",
                "sentence-transformers", "transformers", "tokenizers", "torch",
            )},
        },
    })
    print(f"{results}: alpha={model.alpha:g}, validation MAE={search[best]['validation_mae_days']:.6f}")


def evaluate(dataset, results, hybrid, model_cache, offline):
    from cohorts import archive_legacy_workflow

    archive_legacy_workflow()
    from shared.plots import prediction_plots

    bundle = joblib.load(results / "model.joblib")
    partitions, _, report = prepare_partitions(dataset)
    if report != bundle["dataset"] or bundle["features"].hybrid != hybrid:
        raise ValueError("Dataset, split, or feature representation differs from the fitted run.")
    extractor = bundle["features"]
    extractor.encoder.model_cache_dir = str(model_cache)
    extractor.encoder.local_files_only = offline
    evaluations = {}
    timings = {}
    predictions = {}
    for name, rows in partitions.items():
        matrix, _ = extractor.transform(rows, CACHE)
        # Batch latency over repeated calls is less sensitive to timer noise.
        durations = []
        for _ in range(20):
            started = perf_counter()
            predicted = predict(bundle["model"], matrix)
            durations.append(perf_counter() - started)
        timings[name] = float(np.median(durations))
        actual = rows[TARGET].to_numpy()
        baseline = np.full(len(rows), bundle["train_median_days"])
        evaluations[name] = {"ridge": metrics(actual, predicted), "median": metrics(actual, baseline)}
        frame = rows[PREDICTION_COLUMNS].assign(
            predicted_days=predicted, median_baseline_days=baseline, residual_days=actual - predicted,
        )
        frame.to_csv(results / f"{name}_predictions.csv", index=False)
        predictions[name] = frame

    save_json(results / "metrics.json", {
        "scores": evaluations,
        "median_baseline_days": bundle["train_median_days"],
        "prediction_batch_seconds": timings,
        "prediction_repetitions": 20,
        "reserved_test_scored": False,
    })
    prediction_plots(predictions, evaluations, results)
    print(f"{results}: wrote training and validation metrics, predictions, and plots")


def run_cli(action, hybrid, results):
    parser = argparse.ArgumentParser(description=f"{action.__name__.title()} the Ridge comparison model")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--model-cache", type=Path, default=MODEL_CACHE)
    parser.add_argument("--results", type=Path, default=results)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    import torch

    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        action(args.dataset, args.results, hybrid, args.model_cache, args.offline)
