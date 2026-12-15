"""Write a new, versioned directory for each development experiment."""

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd

from cohorts import DEVELOPMENT_END, VALIDATION_START
from preprocessing import ROOT, TARGET, _timestamp


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _code_version():
    """Fingerprint the working source, including uncommitted and untracked code."""
    sources = [
        *ROOT.joinpath("machine-learning").rglob("*.py"),
        *ROOT.joinpath("machine-learning").rglob("*.ipynb"),
        ROOT / "machine-learning/cohort_plan.json",
        *ROOT.joinpath("machine-learning/feature_configs").glob("*.json"),
        ROOT / "requirements.txt",
    ]
    hashes = {
        path.relative_to(ROOT).as_posix(): _sha256(path)
        for path in sorted(sources) if ".ipynb_checkpoints" not in path.parts
    }
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout.strip()
    return {
        "git_commit": commit,
        "working_source_sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        "source_hashes": hashes,
    }


def _write_new_json(path, payload):
    content = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as handle:
        handle.write(content)


def start_run(output_root, *, dataset_sha256, split_boundaries, folds, features,
              model, hyperparameters, seed, target_transform, feature_configuration=None,
              evidence_sha256=None):
    """Reserve a unique directory and write configuration before fitting."""
    if len(dataset_sha256) != 64 or any(c not in "0123456789abcdef" for c in dataset_sha256):
        raise ValueError("Use the SHA-256 from the development data loader.")
    boundaries = _timestamp(pd.Series([
        split_boundaries.get("validation_start_utc"), split_boundaries.get("development_end_utc"),
    ]))
    if tuple(boundaries) != (VALIDATION_START, DEVELOPMENT_END):
        raise ValueError("Record the frozen development split boundaries.")
    started = datetime.now(timezone.utc)
    run_id = f"{started:%Y%m%dT%H%M%S%fZ}-{uuid4().hex}"
    configuration = {
        "run_id": run_id,
        "started_at_utc": started.isoformat(),
        "dataset_sha256": dataset_sha256,
        "code_version": _code_version(),
        "split_boundaries": split_boundaries,
        "cohort_plan_sha256": _sha256(ROOT / "machine-learning/cohort_plan.json"),
        "folds": folds,
        "target": TARGET,
        "target_transform": target_transform,
        "features": list(features),
        "feature_configuration": feature_configuration,
        "evidence_sha256": evidence_sha256,
        "model": model,
        "hyperparameters": hyperparameters,
        "seed": seed,
    }
    # Validate metadata before reserving the path. mkdir is the exclusive claim.
    json.dumps(configuration, allow_nan=False)
    directory = Path(output_root) / run_id
    directory.mkdir(parents=True, exist_ok=False)
    _write_new_json(directory / "configuration.json", configuration)
    return directory


def finish_run(directory, *, metrics, artifacts=None, warnings=(), runtime_seconds=None):
    """Write the development metrics once. A second write fails explicitly."""
    directory = Path(directory)
    configuration = directory / "configuration.json"
    if not configuration.is_file():
        raise ValueError("Run configuration must be recorded before metrics.")
    if json.loads(configuration.read_text(encoding="utf-8")).get("run_id") != directory.name:
        raise ValueError("Run configuration must identify this experiment directory.")
    if not metrics or set(metrics) - {"train", "validation", "cv"}:
        raise ValueError("Development runs may record train, validation and CV metrics only.")
    _write_new_json(directory / "metrics.json", {
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "artifacts": artifacts or {},
        "warnings": list(warnings),
        "runtime_seconds": runtime_seconds,
    })
