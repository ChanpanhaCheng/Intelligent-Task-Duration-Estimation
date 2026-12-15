"""Prepare or explicitly run a fixed-parameter, development-only experiment."""

import argparse
from functools import partial
import platform
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from cohorts import VALIDATION_START
from data_quality import describe, scopes
from experiment_records import _write_new_json, finish_run, start_run
from feature_configuration import load_config
from feature_recovery import reconstruct_development
from preprocessing import (
    DATASET, OUTPUT, TARGET, _column, _timestamp, _verify_snapshot, chronological_folds, development_partitions,
    load_development, prepare_features,
)

RIDGE_PARAMS = {"alpha": 1.0, "solver": "lsqr", "tol": 0.0001}
TFIDF_PARAMS = {"ngram_range": (1, 2), "min_df": 1, "max_features": 1200, "sublinear_tf": True}
SEED = 42
FOLDS = 5
DEFAULT_OUTPUT = OUTPUT.with_name("development-experiments")


def _model_pipeline(config, seed):
    columns = [("numeric", StandardScaler(), config["numeric"])]
    if config["categorical"]:
        columns.append((
            "categories", OneHotEncoder(handle_unknown="ignore"), config["categorical"],
        ))
    if config["text"]:
        columns.append(("tfidf", TfidfVectorizer(**TFIDF_PARAMS), config["text"]))
    extract = partial(prepare_features, verified_fields=tuple(config["snapshot_fields"]))
    return Pipeline([
        ("work_start_features", FunctionTransformer(extract, validate=False)),
        ("encode", ColumnTransformer(columns, remainder="drop")),
        ("model", Ridge(**RIDGE_PARAMS, random_state=seed)),
    ])


def _window_metadata(train, score, cutoff):
    return {
        "fit_before_utc": cutoff.isoformat(),
        "last_fit_start_utc": train["prediction_at"].max().isoformat(),
        "last_fit_resolution_utc": train["resolved_at"].max().isoformat(),
        "first_score_start_utc": score["prediction_at"].min().isoformat(),
        "last_score_start_utc": score["prediction_at"].max().isoformat(),
        "fit_count": len(train), "score_count": len(score),
    }


def prepare_experiment(config_id="A", *, dataset=DATASET, archive_path=None, reviewed_sha256=None):
    config = load_config(config_id)
    if config_id == "B":
        raise ValueError("Configuration B is exploratory audit only. Use data_quality.py.")
    if config_id == "C-Subset":
        raise ValueError("C-Subset uses the separate, pinned Phase 4 runner.")
    if config_id == "C" and (archive_path is None or reviewed_sha256 is None):
        raise ValueError("Configuration C requires a reviewed revision archive and its SHA-256.")
    if config_id == "A" and (archive_path is not None or reviewed_sha256 is not None):
        raise ValueError("Configuration A cannot take revision data.")
    tasks, audit = load_development(dataset)
    recovery = None
    if config_id == "C":
        snapshots, recovery = reconstruct_development(tasks, archive_path, reviewed_sha256=reviewed_sha256)
        selected = config["snapshot_fields"]
        tasks = tasks.join(
            snapshots[["snapshot_at", *selected, *(f"{field}_evidence" for field in selected)]],
            validate="one_to_one",
        )
    partitions, split = development_partitions(tasks)
    if config_id == "C":
        selected = config["snapshot_fields"]
        for name, rows in partitions.items():
            complete = rows[[f"{field}_evidence" for field in selected]].notna().all(axis=1)
            if not complete.all():
                raise ValueError(
                    f"Configuration C coverage for {name}: {int(complete.sum())}/{len(rows)}. "
                    "Full coverage of the existing mature partition is required."
                )
            _verify_snapshot(rows, rows["prediction_at"], selected)
    folds = list(chronological_folds(partitions["train"], n_splits=FOLDS))
    evidence_columns = [f"{field}_evidence" for field in config["snapshot_fields"]]
    quality = {
        name: describe(rows.loc[rows[evidence_columns].notna().all(axis=1)], config["snapshot_fields"])
        for name, rows in scopes(tasks).items()
    }
    return config, partitions, split, folds, audit, recovery, quality


def _scores(actual, predicted, baseline):
    mae = float(mean_absolute_error(actual, predicted))
    baseline_mae = float(mean_absolute_error(actual, baseline))
    return {
        "rows": len(actual), "mae_days": mae,
        "rmse_days": float(root_mean_squared_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else None,
        "baseline_mae_days": baseline_mae,
        "baseline_rmse_days": float(root_mean_squared_error(actual, baseline)),
        "baseline_r2": float(r2_score(actual, baseline)) if len(actual) > 1 else None,
        "mae_difference_days": baseline_mae - mae,
        "mae_improvement_pct": (baseline_mae - mae) / baseline_mae * 100 if baseline_mae else None,
    }


def _fit_inputs(rows):
    # Exclude labels, chronology auxiliaries and archival export fields at the model boundary.
    return rows.drop(columns=[TARGET, "created_at", "resolved_at", "project_id"])


def _evaluate_window(config, train, score, seed, *, also_train=False):
    model = _model_pipeline(config, seed)
    training_targets = train[TARGET].to_numpy()
    train_x = _fit_inputs(train)
    model.fit(train_x, training_targets)
    median = float(np.median(training_targets))

    def score_rows(inputs, targets):
        # A duration is nonnegative. Evaluate original days with this fixed floor.
        predicted = np.maximum(model.predict(inputs), 0)
        return _scores(targets, predicted, np.full(len(inputs), median))

    return (
        model, median,
        score_rows(_fit_inputs(score), score[TARGET].to_numpy()),
        score_rows(train_x, training_targets) if also_train else None,
    )


def run_experiment(*, approved=False, config_id="A", dataset=DATASET, output=DEFAULT_OUTPUT,
                   seed=SEED, archive_path=None, reviewed_sha256=None, diagnostics=False):
    """Fit only after explicit authorization, using isolated development data."""
    if not approved:
        raise ValueError("Training has not been approved. Use plan mode.")
    if diagnostics and config_id != "A":
        raise ValueError("Phase 3 diagnostics are for Configuration A only.")
    config, partitions, split, folds, audit, recovery, quality = prepare_experiment(
        config_id, dataset=dataset, archive_path=archive_path, reviewed_sha256=reviewed_sha256,
    )
    definitions = [_window_metadata(train, score, cutoff) for train, score, cutoff in folds]
    features = [*config["numeric"], *config["categorical"]]
    if config["text"]:
        features.append(config["text"])
    directory = start_run(
        output, dataset_sha256=audit["dataset_sha256"], split_boundaries=split,
        folds=definitions, features=features, model="Ridge",
        hyperparameters={
            "ridge": _model_pipeline(config, seed).named_steps["model"].get_params(),
            "baseline": "Median of target days from the same fitting rows",
            "tfidf": TFIDF_PARAMS if config["text"] else None,
            "prediction_floor_days": 0, "python": platform.python_version(),
            "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn_version,
        },
        seed=seed, target_transform="days", feature_configuration=config,
        evidence_sha256=recovery["archive_sha256"] if recovery else None,
    )
    _write_new_json(directory / "data_quality.json", {
        "input_audit": audit, "cohorts": quality, "revision_recovery": recovery,
    })
    started = perf_counter()
    cv = [
        {**definition, **_evaluate_window(config, train, score, seed)[2]}
        for definition, (train, score, _) in zip(definitions, folds, strict=True)
    ]
    model, median, validation, training = _evaluate_window(
        config, partitions["train"], partitions["val"], seed, also_train=True,
    )
    model_name = "development_model.joblib"
    with (directory / model_name).open("xb") as handle:
        joblib.dump({
            "pipeline": model, "training_median_days": median,
            "configuration": config, "trained_before_utc": VALIDATION_START.isoformat(),
            "prediction_floor_days": 0,
        }, handle)
    summary = {}
    for key in ("mae_days", "rmse_days", "r2", "baseline_mae_days", "baseline_rmse_days", "baseline_r2",
                "mae_difference_days", "mae_improvement_pct"):
        values = [fold[key] for fold in cv if fold[key] is not None]
        summary[key] = {
            "mean": float(np.mean(values)) if values else None,
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        }
    artifacts = {"model": model_name, "data_quality": "data_quality.json"}
    if diagnostics:
        from phase3_diagnostics import write_diagnostics

        artifacts.update(write_diagnostics(
            directory, partitions, model, median, training, validation,
            fit_window=partial(_evaluate_window, config, seed=seed), fit_inputs=_fit_inputs,
        ))
    finish_run(
        directory, metrics={
            "train": training, "validation": validation, "cv": {"folds": cv, "summary": summary},
        },
        artifacts=artifacts,
        runtime_seconds=perf_counter() - started,
    )
    return directory


def predict_work_start(bundle, requests):
    """Apply the saved preprocessing and model to a work-start request."""
    starts = requests["prediction_at"] if "prediction_at" in requests else _column(requests, "actual_start_date")
    cutoff = _timestamp(pd.Series([bundle["trained_before_utc"]])).iloc[0]
    if not _timestamp(starts).ge(cutoff).all():
        raise ValueError("Inference requires a valid work start at or after the fitting cutoff.")
    return np.maximum(bundle["pipeline"].predict(requests), bundle["prediction_floor_days"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=("A", "C"), default="A")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--reviewed-sha256")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--approved-training", action="store_true")
    parser.add_argument("--phase3-diagnostics", action="store_true")
    args = parser.parse_args()
    options = {
        "dataset": args.dataset, "archive_path": args.archive, "reviewed_sha256": args.reviewed_sha256,
    }
    if args.approved_training:
        print(run_experiment(approved=True, config_id=args.config, output=args.output, seed=args.seed,
                             diagnostics=args.phase3_diagnostics, **options))
    else:
        config, _, split, folds, _, _, _ = prepare_experiment(args.config, **options)
        print(f"{config['name']}: {split['sizes']}; {len(folds)} chronological folds. Plan only.")


if __name__ == "__main__":
    main()
