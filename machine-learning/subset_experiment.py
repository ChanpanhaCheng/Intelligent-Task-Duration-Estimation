"""Run the approved matched C-Subset comparison with original-day Ridge fits."""

import argparse
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from cohorts import VALIDATION_START
from development_experiment import RIDGE_PARAMS, SEED, TFIDF_PARAMS, _window_metadata
from experiment_records import _sha256, _write_new_json, finish_run, start_run
from preprocessing import DATASET, OUTPUT, TARGET, _require_development, prepare_features
from preprocessing_features import FeaturePreprocessor, MODEL_ID, MODEL_REVISION
from subset_data import audit_subset, manifest_sha256, prepare_subset
from subset_evaluation import comparisons, summarize_cv, window_scores, write_evaluation

TITLE = "title_clean"
COMBINED = "combined_text"
EXPERIMENTS = {
    "E0": {"label": "Training median"},
    "E1": {"label": "Training mean"},
    "E2": {"label": "Structured", "structured": True},
    "E3": {"label": "Title TF-IDF", "tfidf": TITLE},
    "E4": {"label": "Title MiniLM", "minilm": TITLE},
    "E5": {"label": "Title + description TF-IDF", "tfidf": COMBINED},
    "E6": {"label": "Title + description MiniLM", "minilm": COMBINED},
    "E7": {"label": "TF-IDF + MiniLM", "tfidf": COMBINED, "minilm": COMBINED},
    "E8": {"label": "TF-IDF + structured", "tfidf": COMBINED, "structured": True},
    "E9": {"label": "MiniLM + structured", "minilm": COMBINED, "structured": True},
    "E10": {"label": "TF-IDF + MiniLM + structured", "tfidf": COMBINED, "minilm": COMBINED, "structured": True},
}
MODEL_CACHE = OUTPUT / "model_cache"
DEFAULT_OUTPUT = OUTPUT.with_name("subset-experiments")
PRACTICAL_GAIN_DAYS = .5
BOOTSTRAP_REPLICATES = 5000
THREADS = 4


@lru_cache(maxsize=2)
def frozen_encoder(cache):
    return FeaturePreprocessor(model_cache_dir=str(cache), local_files_only=True, device="cpu")


def embedding_columns(field, dimension):
    return [f"{field}_minilm_{index:03d}" for index in range(dimension)]


def feature_inputs(rows, config):
    # Validate before transformation. Chronology auxiliaries and labels never enter feature code.
    _require_development(rows)
    if not rows["issue_key"].str.fullmatch(r"(OAK|MYFACES|OFBIZ|SLING|WW|TAP5)-\d+").all():
        raise ValueError("C-Subset inputs must be verified Jira development issues.")
    fields = config["snapshot_fields"]
    columns = ["issue_key", "prediction_at", "snapshot_at", *fields, *(f"{field}_evidence" for field in fields)]
    return prepare_features(rows[columns], verified_fields=fields)


def with_embeddings(features, fields, encoder):
    summary = {}
    blocks = [features]
    settings = encoder.embedding_config
    for field in fields:
        codes, unique = pd.factorize(features[field], sort=False)
        vectors, lengths = encoder.encode_texts(unique.tolist())
        if (vectors.shape != (len(unique), settings["embedding_dimension"])
                or lengths.shape != (len(unique),) or not np.isfinite(vectors).all()):
            raise ValueError("Frozen embeddings do not match the requested text.")
        tokens = lengths[codes]
        columns = embedding_columns(field, settings["embedding_dimension"])
        blocks.append(pd.DataFrame(vectors[codes], index=features.index, columns=columns))
        summary[field] = {
            "rows": len(tokens), "unique_texts_encoded": len(unique),
            "truncated_rows": int((tokens > settings["max_sequence_length"]).sum()),
            "maximum_input_tokens": int(tokens.max()),
        }
    return pd.concat(blocks, axis=1, verify_integrity=True), summary


def model_pipeline(spec, config, dimension):
    transforms = []
    if spec.get("structured"):
        transforms.extend([
            ("numeric", StandardScaler(), config["numeric"]),
            ("categories", OneHotEncoder(handle_unknown="ignore"), config["categorical"]),
        ])
    if field := spec.get("tfidf"):
        transforms.append(("tfidf", TfidfVectorizer(**TFIDF_PARAMS), field))
    if field := spec.get("minilm"):
        transforms.append(("minilm", "passthrough", embedding_columns(field, dimension)))
    return Pipeline([
        ("features", ColumnTransformer(transforms, remainder="drop", sparse_threshold=1.0)),
        ("ridge", Ridge(**RIDGE_PARAMS, random_state=SEED)),
    ])


def fit_window(inputs, targets, config, dimension):
    fitted = {"E0": float(np.median(targets)), "E1": float(np.mean(targets))}
    for key, spec in list(EXPERIMENTS.items())[2:]:
        fitted[key] = model_pipeline(spec, config, dimension).fit(inputs, targets)
    return fitted


def score_window(fitted, inputs):
    predictions = {
        key: np.full(len(inputs), model) if isinstance(model, float) else np.maximum(model.predict(inputs), 0)
        for key, model in fitted.items()
    }
    return pd.DataFrame(predictions, index=inputs.index)


def predict_verified(bundle, rows, *, cache=MODEL_CACHE):
    """Replay a saved fit on verified Jira development requests after its cutoff."""
    if not rows["prediction_at"].ge(pd.Timestamp(bundle["trained_before_utc"])).all():
        raise ValueError("Score requests must follow the recorded fitting cutoff.")
    # Accept prediction-time rows without requiring the label or resolution timestamp.
    config = bundle["configuration"]
    features = feature_inputs(rows, config)
    inputs, _ = with_embeddings(features, (TITLE, COMBINED), frozen_encoder(cache))
    return score_window(bundle["models"], inputs)


def _checkpoint_files(cache):
    vendor = "models--" + MODEL_ID.replace("/", "--")
    snapshot = cache / vendor / "snapshots" / MODEL_REVISION
    files = {path.relative_to(snapshot).as_posix(): _sha256(path)
             for path in sorted(snapshot.rglob("*")) if path.is_file()}
    if not {"model.safetensors", "tokenizer.json"} <= files.keys():
        raise ValueError("The pinned local MiniLM weights and tokenizer must be available.")
    return files


def run_comparison(*, approved=False, dataset=DATASET, output=DEFAULT_OUTPUT, cache=MODEL_CACHE):
    if not approved:
        raise ValueError("C-Subset model fitting requires explicit approval.")
    config, partitions, folds, split, manifest, source, cohorts = prepare_subset(dataset)
    audit = audit_subset(config, source, cohorts, manifest)
    encoder = frozen_encoder(cache)
    embedding = encoder.embedding_config
    dimension = embedding["embedding_dimension"]
    directory = start_run(
        output, dataset_sha256=source["dataset_sha256"],
        split_boundaries={**split, "verified_subset_sizes": config["partition_sizes"]},
        folds=[_window_metadata(fit, score, cutoff) for fit, score, cutoff in folds],
        features=[*config["numeric"], *config["categorical"], TITLE, COMBINED],
        model="E0 median, E1 mean, E2–E10 fixed Ridge",
        hyperparameters={
            "experiments": EXPERIMENTS, "ridge": Ridge(**RIDGE_PARAMS, random_state=SEED).get_params(),
            "tfidf": {**TFIDF_PARAMS, "norm": "l2"}, "minilm": embedding,
            "checkpoint_files_sha256": _checkpoint_files(cache),
            "structured": {"numeric": "StandardScaler", "categorical": "OneHotEncoder(handle_unknown=ignore)"},
            "block_weights": "one per block; TF-IDF and MiniLM L2 normalized per row",
            "prediction_floor_days": 0, "practical_gain_days": PRACTICAL_GAIN_DAYS,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "packages": {name: version(name) for name in (
                "numpy", "pandas", "scikit-learn", "sentence-transformers", "transformers", "tokenizers", "torch")},
        },
        seed=SEED, target_transform="days", feature_configuration=config,
        evidence_sha256=manifest_sha256(manifest),
    )
    _write_new_json(directory / "cohort_manifest.json", manifest)
    _write_new_json(directory / "data_quality.json", audit)
    started = perf_counter()
    train, val = partitions["train"], partitions["val"]

    import torch

    torch.set_num_threads(THREADS)
    with threadpool_limits(limits=THREADS):
        embed_started = perf_counter()
        train_features = feature_inputs(train, config)
        train_x, train_embedding = with_embeddings(train_features, (TITLE, COMBINED), encoder)
        train_encoding_seconds = perf_counter() - embed_started
        cv = []
        for fit, score, cutoff in folds:
            fold_started = perf_counter()
            models = fit_window(train_x.loc[fit.index], fit[TARGET], config, dimension)
            predicted = score_window(models, train_x.loc[score.index])
            cv.append({
                **_window_metadata(fit, score, cutoff), "metrics": window_scores(score[TARGET], predicted),
                "fit_and_score_seconds": perf_counter() - fold_started,
            })
        cv_summary, ranking = summarize_cv(cv)
        _write_new_json(directory / "cv_ranking.json", {"ranking": ranking, "summary": cv_summary})

        models = fit_window(train_x, train[TARGET], config, dimension)
        train_predictions = score_window(models, train_x)
        val_features = feature_inputs(val, config)
        embed_started = perf_counter()
        val_x, val_embedding = with_embeddings(val_features, (TITLE, COMBINED), encoder)
        val_encoding_seconds = perf_counter() - embed_started
        val_predictions = score_window(models, val_x)
        training = window_scores(train[TARGET], train_predictions)
        validation = window_scores(val[TARGET], val_predictions)
        learning = []
        for fraction in (.25, .5, .75, 1.):
            cutoff = train["prediction_at"].iloc[int(np.ceil(fraction * len(train))) - 1]
            prefix = train.loc[train["prediction_at"].le(cutoff)]
            if fraction == 1:
                prefix_train, prefix_val = training, validation
            else:
                prefix_x = train_x.loc[prefix.index]
                prefix_models = fit_window(prefix_x, prefix[TARGET], config, dimension)
                prefix_train = window_scores(prefix[TARGET], score_window(prefix_models, prefix_x))
                prefix_val = window_scores(val[TARGET], score_window(prefix_models, val_x))
            learning.append({"rows": len(prefix), "last_start_utc": cutoff.isoformat(),
                             "train": prefix_train, "validation": prefix_val})

    intervals = comparisons(val, val_predictions, seed=SEED, replicates=BOOTSTRAP_REPLICATES)
    with (directory / "fitted_models.joblib").open("xb") as handle:
        joblib.dump({
            "models": models, "configuration": config, "trained_before_utc": VALIDATION_START.isoformat(),
            "embedding": embedding, "prediction_floor_days": 0,
        }, handle)
    _write_new_json(directory / "encoding.json", {
        "train": train_embedding, "validation": val_embedding,
        "train_encoding_seconds": train_encoding_seconds, "validation_encoding_seconds": val_encoding_seconds,
        "cache": "pinned model files on disk; frozen vectors reused in memory; no text cache read",
        "feature_dimensions": {key: int(model.named_steps["ridge"].n_features_in_)
                               for key, model in models.items() if not isinstance(model, float)},
    })
    artifacts = {
        "manifest": "cohort_manifest.json", "data_quality": "data_quality.json",
        "model": "fitted_models.joblib", "encoding": "encoding.json", "ranking": "cv_ranking.json",
    }
    artifacts.update(write_evaluation(
        directory, partitions, {"train": train_features, "val": val_features},
        {"train": train_predictions, "val": val_predictions},
        validation, cv_summary, learning, ranking, intervals, EXPERIMENTS,
    ))
    finish_run(
        directory, metrics={"train": training, "validation": validation, "cv": {"folds": cv, "summary": cv_summary}},
        artifacts=artifacts, warnings=["Retrospective verified Jira issues only."],
        runtime_seconds=perf_counter() - started,
    )
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approved-training", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.approved_training:
        print(run_comparison(approved=True, output=args.output))
    else:
        _, partitions, folds, _, manifest, _, _ = prepare_subset()
        print(f"C-Subset plan: {len(partitions['train'])} train, {len(partitions['val'])} validation, "
              f"{len(folds)} frozen folds, {manifest_sha256(manifest)}. No fitting.")


if __name__ == "__main__":
    main()
