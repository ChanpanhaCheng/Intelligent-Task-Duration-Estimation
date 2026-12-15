"""Reconstruct and audit the frozen, approved C-Subset development cohort."""

import hashlib
import json

import pandas as pd

from data_quality import describe
from development_experiment import FOLDS
from feature_configuration import load_config
from feature_recovery import reconstruct_development
from preprocessing import (
    DATASET, PRIORITY_MAPPING, ROOT, TARGET, TYPE_MAPPING, _categories, _clean_text,
    chronological_folds, development_partitions, load_development, prepare_features,
)

MIN_FOLD_ROWS = 100
MIN_VALIDATION_ROWS = 150
MIN_VALIDATION_WEEKS = 20


def utc_weeks(starts):
    return starts.dt.tz_localize(None).dt.to_period("W-SUN")


def _verified_fields(tasks, config):
    fields = config["snapshot_fields"]
    refs = [f"{field}_evidence" for field in fields]
    merged = tasks.assign(snapshot_at=tasks["prediction_at"])
    for field in [*fields, *refs]:
        merged[field] = pd.Series(pd.NA, index=tasks.index, dtype="string")
    for path, digest in config["reviewed_archives"].items():
        snapshot, audit = reconstruct_development(tasks, ROOT / path, reviewed_sha256=digest)
        if any(audit["rejected_evidence_chains"][field] for field in fields):
            raise ValueError("A reviewed C-Subset evidence chain no longer passes replay.")
        for field, ref in zip(fields, refs, strict=True):
            verified = snapshot[ref].notna()
            if merged.loc[verified, ref].notna().any():
                raise ValueError("Duplicate C-Subset field evidence.")
            merged.loc[verified, [field, ref]] = snapshot.loc[verified, [field, ref]]
    return merged, merged[refs].notna().all(axis=1) & merged["project_id"].str.startswith("apache_")


def prepare_subset(dataset=DATASET):
    config = load_config("C-Subset")
    tasks, source = load_development(dataset)
    if source["dataset_sha256"] != config["dataset_sha256"]:
        raise ValueError("Dataset does not match approved C-Subset source.")
    full, split = development_partitions(tasks)
    merged, eligible = _verified_fields(tasks, config)

    def intersect(window):
        return merged.loc[window.index[eligible.loc[window.index]]]

    partitions = {name: intersect(rows) for name, rows in full.items()}
    folds = [(intersect(fit), intersect(score), cutoff) for fit, score, cutoff in chronological_folds(full["train"], FOLDS)]
    if {name: len(rows) for name, rows in partitions.items()} != config["partition_sizes"]:
        raise ValueError("C-Subset partition size differs from the approved cohort.")
    fold_sizes = [[len(fit), len(score)] for fit, score, _ in folds]
    if fold_sizes != config["fold_sizes"] or any(min(size) < MIN_FOLD_ROWS for size in fold_sizes):
        raise ValueError("Original fold intersections failed the C-Subset feasibility check.")
    if len(partitions["val"]) < MIN_VALIDATION_ROWS or utc_weeks(partitions["val"]["prediction_at"]).nunique() < MIN_VALIDATION_WEEKS:
        raise ValueError("C-Subset validation coverage failed the feasibility check.")
    for rows in partitions.values():
        features = prepare_features(rows, verified_fields=config["snapshot_fields"])
        if features["title_clean"].eq("").any():
            raise ValueError("A verified title is empty after text normalization.")

    manifest = {
        "configuration": config["id"], "dataset_sha256": source["dataset_sha256"],
        "reviewed_archives": config["reviewed_archives"],
        "partitions": {name: rows["issue_key"].tolist() for name, rows in partitions.items()},
        "folds": [
            {"fit_before_utc": cutoff.isoformat(), "fit": fit["issue_key"].tolist(), "score": score["issue_key"].tolist()}
            for fit, score, cutoff in folds
        ],
    }
    if manifest_sha256(manifest) != config["manifest_sha256"]:
        raise ValueError("C-Subset issue membership or fold order differs from the approved evidence.")
    mature = merged.loc[full["train"].index.union(full["val"].index)]
    cohorts = {"Validated candidates": merged, "Mature combined": mature}
    for name, rows in full.items():
        all_rows = merged.loc[rows.index]
        label = {"train": "Train", "val": "Validation"}[name]
        cohorts.update({f"{label} · full": all_rows, f"{label} · C-Subset": partitions[name],
                        f"{label} · excluded": all_rows.drop(index=partitions[name].index)})
    return config, partitions, folds, split, manifest, source, cohorts


def manifest_sha256(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _count(values):
    return {str(key): int(count) for key, count in values.value_counts(sort=False).sort_index().items()}


def _audit(rows, fields):
    summary = describe(rows)
    verified = {field: rows[f"{field}_evidence"].notna() for field in fields}
    description_blank = rows["Description"].map(_clean_text).eq("")
    summary["description_status"] = {
        "Verified blank": int((verified["Description"] & description_blank).sum()),
        "Verified content": int((verified["Description"] & ~description_blank).sum()),
        "Historical value unverified": int((~verified["Description"]).sum()),
    }
    summary["missing_or_blank_verified"] = {
        field: int((valid & rows[field].map(_clean_text).eq("")).sum()) for field, valid in verified.items()
    }
    summary["unverified_fields"] = {field: int((~valid).sum()) for field, valid in verified.items()}
    summary["task_type"] = _count(_categories(rows["task_type"], TYPE_MAPPING, "Other").where(
        verified["task_type"], "Historical value unverified"))
    summary["priority"] = _count(_categories(rows["Priority"], PRIORITY_MAPPING, "Unknown").where(
        verified["Priority"], "Historical value unverified"))
    quarter = rows["prediction_at"].dt.tz_localize(None).dt.to_period("Q").astype(str)
    summary["start_quarters"] = {
        key: {"n": len(group), "median_days": float(group[TARGET].median()),
              "over_20": int(group[TARGET].gt(20).sum()),
              "description_unknown": int((~verified["Description"].loc[group.index]).sum())}
        for key, group in rows.groupby(quarter, sort=True)
    }
    return summary


def audit_subset(config, source, cohorts, manifest):
    return {
        "source": source, "manifest_sha256": manifest_sha256(manifest),
        "cohorts": {name: _audit(rows, config["snapshot_fields"]) for name, rows in cohorts.items()},
    }


def render_quality(audit):
    cohorts = audit["cohorts"]
    source = audit["source"]
    numeric_audit = source["numeric_fields"]["target_exported"]
    lines = [
        "# Phase 4 · Verified-subset data quality and selection bias", "",
        "C-Subset uses only verified mature Jira development issues. Full denotes the original mature split "
        "across trackers, including issues without verified historical features. Excluded denotes mature rows "
        "missing at least one required verified field or outside Jira. The 28 maturity exclusions remain among "
        "validated candidates only. The historical and prospective test cohorts are outside this audit.", "",
        f"Dataset SHA-256 `{source['dataset_sha256']}`. Canonical membership manifest SHA-256 "
        f"`{audit['manifest_sha256']}`.", "",
        f"Development validation retained {source['final_records']} of {source['original_records']} records. "
        f"Exclusions by reason {source['removal_reasons']}. Exact duplicate rows can be removed and ambiguous "
        "duplicate normalized issue keys are excluded by the existing loader. The original start and resolution "
        "timestamps determine label maturity and elapsed days.",
        f"Exported labels had {numeric_audit['non_numeric']} nonnumeric, {numeric_audit['infinite']} infinite, "
        f"{numeric_audit['negative']} negative values and {numeric_audit['missing']} blanks in the validation audit. "
        f"The loader recovered {source['targets_recovered_from_timestamps']} targets and reconciled "
        f"{source['targets_reconciled_to_timestamps']} to the timestamp-derived outcome. Eligible labels are finite and nonnegative.",
        "", "## Target distribution", "",
        "| Cohort | n | Unique | Min | P25 | Median | P75 | P90 | P95 | P99 | Max | Mean | SD | Zero | >20d |",
        "| --- | " + " | ".join(["---:"] * 14) + " |",
    ]
    for name, stats in cohorts.items():
        target = stats["target"]
        values = " | ".join(f"{target[key]:.3f}" for key in ("min", "p25", "median", "p75", "p90", "p95", "p99", "max", "mean", "sd"))
        lines.append(f"| {name} | {stats['rows']} | {stats['unique_issues']} | {values} | {target['zero']} | {target['over_20']} |")
    lines.extend(["", "## Work-start date range (UTC)", "", "| Cohort | Earliest | Latest |", "| --- | --- | --- |"])
    for name, stats in cohorts.items():
        lines.append(f"| {name} | {stats['first_start_utc']} | {stats['last_start_utc']} |")
    sections = {
        "Actual-duration buckets (days)": "target_histogram", "Project distribution": "project_counts",
        "Task type from reviewed evidence": "task_type", "Priority from reviewed evidence": "priority",
        "Description availability after text normalization": "description_status",
        "Unknown historical values by field": "unverified_fields",
        "Missing or blank among verified fields": "missing_or_blank_verified",
    }
    comparison = {name: stats for name, stats in cohorts.items() if " · " in name}
    lines.extend(["", "Historical categories are counted only where field evidence exists, even for full and excluded groups. "
                  "Unknown historical values have a distinct category. The three calendar features are complete for all cohorts."])
    for title, key in sections.items():
        categories = dict.fromkeys(category for stats in comparison.values() for category in stats[key])
        lines.extend(["", f"## {title}", "", "| Group | " + " | ".join(comparison) + " |",
                      "| --- | " + " | ".join(["---:"] * len(comparison)) + " |"])
        for category in categories:
            values = []
            for stats in comparison.values():
                count = stats[key].get(category, 0)
                values.append(f"{count} ({count / stats['rows']:.1%})")
            lines.append(f"| {category} | " + " | ".join(values) + " |")
    lines.extend(["", "## UTC start-quarter distribution", "",
                  "| Cohort | Quarter | Rows | Share | Median days | >20d | Unknown description |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for name, stats in comparison.items():
        for quarter, row in stats["start_quarters"].items():
            lines.append(f"| {name} | {quarter} | {row['n']} | {row['n'] / stats['rows']:.1%} | "
                         f"{row['median_days']:.3f} | {row['over_20']} | {row['description_unknown']} |")
    return "\n".join(lines) + "\n"
