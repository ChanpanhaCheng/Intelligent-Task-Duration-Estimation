"""Compare aligned validation results and test sensitivity to paraphrases."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.data_preprocessing import clean_text
from shared.experiment import CACHE, MODEL_CACHE, PREDICTION_COLUMNS, predict, save_json
from shared.plots import comparison_plots

EXAMPLES = {
    "Authentication error": ("Bug Fix", [
        ("Fix login bug", "Users with valid credentials get an error when signing in."),
        ("Resolve authentication issue", "Correct the error when users authenticate with valid credentials."),
        ("Repair sign-in error", "Valid credentials are rejected during sign-in."),
    ]),
    "CSV reporting": ("Feature Development", [
        ("Add CSV export to the activity report", "Let users download filtered activity rows as a CSV file."),
        ("Enable comma-separated report downloads", "Allow the current activity report results to be saved as CSV."),
        ("Download filtered activity as CSV", "Add an export action for the activity rows shown in the report."),
    ]),
    "Timeout configuration": ("Documentation", [
        ("Document the API timeout option", "Explain how to set the request timeout and include an example value."),
        ("Explain request timeout configuration", "Update the API guide with an example of changing the timeout."),
        ("Add an API timeout example", "Show in the documentation how to configure the request timeout."),
    ]),
    "Retry regression test": ("Test", [
        ("Test retry after a temporary network error", "Add regression coverage verifying a transient failure is retried once."),
        ("Cover a single retry on transient failure", "Write a test that checks the client retries once after a network error."),
        ("Add a regression test for network retries", "Assert that a temporary network failure triggers exactly one retry."),
    ]),
    "Pagination performance": ("Improvement", [
        ("Speed up large issue lists", "Paginate issue records in the database to avoid loading every row."),
        ("Move issue pagination to the database", "Query one page of issues at a time to improve list performance."),
        ("Avoid fetching the entire issue list", "Apply pagination at query time to speed up large lists."),
    ]),
}


def paraphrase_examples():
    return pd.DataFrame([
        {
            "scenario": scenario, "variant": variant, "title_clean": clean_text(title),
            "description_clean": clean_text(description), "task_type_standard": kind,
            "priority_standard": "Normal", "assignee_average_completion_days": 2.0,
            "prior_completed_tasks_used": 5, "average_source": "assignee",
        }
        for scenario, (kind, pairs) in EXAMPLES.items()
        for variant, (title, description) in enumerate(pairs, start=1)
    ])


def improvements(reference, hybrid):
    output = {}
    for key in reference:
        baseline = reference[key]
        candidate = hybrid[key]
        if baseline is None or candidate is None:
            output[key] = {"absolute": None, "percent": None}
            continue
        delta = candidate - baseline if key == "r2" else baseline - candidate
        output[key] = {"absolute": delta, "percent": 100 * delta / baseline if baseline > 0 else None}
    return output


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(args):
    from cohorts import archive_legacy_workflow

    archive_legacy_workflow()
    paths = [args.minilm_results, args.hybrid_results]
    labels = ["MiniLM", "Hybrid"]
    runs = [read_json(path / "training.json") for path in paths]
    if [run["representation"] for run in runs] != ["minilm", "hybrid"]:
        raise ValueError("Expected MiniLM and Hybrid results in that order.")
    if runs[0]["dataset"] != runs[1]["dataset"]:
        raise ValueError("Experiments used different datasets or splits.")
    for split in ("train", "val"):
        first, second = [
            pd.read_csv(path / f"{split}_predictions.csv", usecols=PREDICTION_COLUMNS) for path in paths
        ]
        pd.testing.assert_frame_equal(first, second, check_exact=True)

    reports = [read_json(path / "metrics.json") for path in paths]
    scores = [report["scores"]["val"]["ridge"] for report in reports]
    baseline = reports[0]["scores"]["val"]["median"]
    if baseline != reports[1]["scores"]["val"]["median"]:
        raise ValueError("Median baseline differs between the two runs.")

    examples = paraphrase_examples()
    predictions = examples.copy()
    for label, path in zip(labels, paths):
        bundle = joblib.load(path / "model.joblib")
        extractor = bundle["features"]
        extractor.encoder.model_cache_dir = str(args.model_cache)
        extractor.encoder.local_files_only = args.offline
        matrix, _ = extractor.transform(examples, CACHE)
        predictions[label] = predict(bundle["model"], matrix)

    spread = []
    for scenario, group in predictions.groupby("scenario", sort=False):
        for label in labels:
            spread.append({
                "scenario": scenario, "model": label,
                "range_days": float(np.ptp(group[label])),
                "std_days": float(group[label].std(ddof=0)),
            })
    robustness = pd.DataFrame(spread)
    timing = {
        "Feature extraction": [run["feature_extraction_seconds"] for run in runs],
        "Selected Ridge fit": [run["ridge"]["selected_fit_seconds"] for run in runs],
        "Validation batch prediction": [report["prediction_batch_seconds"]["val"] for report in reports],
    }
    cache_states = [
        {split: details["cache_files_present"] for split, details in run["transforms"].items()}
        for run in runs
    ]
    winner = labels[int(scores[1]["mae_days"] < scores[0]["mae_days"])]
    args.results.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.results / "paraphrase_predictions.csv", index=False)
    robustness.to_csv(args.results / "paraphrase_spread.csv", index=False)
    save_json(args.results / "comparison.json", {
        "validation": dict(zip(["Median baseline", *labels], [baseline, *scores])),
        "hybrid_validation_improvement": improvements(*scores),
        "selected_on_validation_mae": winner,
        "feature_counts": {label: run["feature_count"] for label, run in zip(labels, runs)},
        "times_seconds": timing,
        "minilm_cache_files_present_by_split": dict(zip(labels, cache_states)),
        "feature_timing_cache_states_match": cache_states[0] == cache_states[1],
        "mean_paraphrase_range_days": robustness.groupby("model")["range_days"].mean().to_dict(),
        "mean_paraphrase_std_days": robustness.groupby("model")["std_days"].mean().to_dict(),
        "reserved_test_scored": False,
    })
    comparison_plots(
        ["Median baseline", *labels], [baseline, *scores],
        [run["feature_count"] for run in runs], timing, args.results,
    )
    print(f"{winner} selected by validation MAE. Results saved to {args.results}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minilm-results", type=Path, default=ROOT / "minilm-ridge" / "results")
    parser.add_argument("--hybrid-results", type=Path, default=ROOT / "hybrid-ridge" / "results")
    parser.add_argument("--results", type=Path, default=ROOT / "comparison" / "results")
    parser.add_argument("--model-cache", type=Path, default=MODEL_CACHE)
    parser.add_argument("--offline", action="store_true")

    import torch

    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        compare(parser.parse_args())
