"""Describe development data across the three feature configurations without fitting."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cohorts import DEVELOPMENT_END, VALIDATION_START
from feature_configuration import load_config
from feature_recovery import reconstruct_development
from preprocessing import (
    DATASET, PRIORITY_MAPPING, TARGET, TYPE_MAPPING,
    _categories, _clean_text, _column, _read_development_rows, _string, validate_tasks,
)

FIELDS = ("title", "Description", "task_type", "Priority", "assignee_id")
DURATION_EDGES = [-np.inf, 1, 7, 20, 90, 365, np.inf]
SCOPES = ("Candidates", "Mature train", "Mature validation")
DURATION_BINS = ["≤1", ">1–7", ">7–20", ">20–90", ">90–365", ">365"]


def _counts(values):
    return {str(key): int(value) for key, value in values.value_counts().items()}


def scopes(tasks):
    earlier = tasks["prediction_at"].lt(VALIDATION_START)
    return {
        "Candidates": tasks,
        "Mature train": tasks.loc[earlier & tasks["resolved_at"].lt(VALIDATION_START)],
        "Mature validation": tasks.loc[~earlier & tasks["resolved_at"].lt(DEVELOPMENT_END)],
    }


def describe(rows, snapshot_fields=(), *, audit_assignee=False):
    """Use explicit field provenance from the calling configuration."""
    fields = set(snapshot_fields)
    target = rows[TARGET]
    missing = {}
    title_only = None
    for field in FIELDS:
        if field in fields or (field == "assignee_id" and audit_assignee):
            clean = _clean_text if field in {"title", "Description"} else lambda value: value
            missing[field] = int(_string(_column(rows, field).map(clean)).eq("").sum())
    if {"title", "Description"} <= fields:
        title = _column(rows, "title").map(_clean_text)
        description = _column(rows, "Description").map(_clean_text)
        title_only = int((title.ne("") & description.eq("")).sum())
    stats = None
    if len(rows):
        stats = {
            "min": float(target.min()), "p25": float(target.quantile(.25)),
            "median": float(target.median()), "p75": float(target.quantile(.75)),
            "p90": float(target.quantile(.90)), "p95": float(target.quantile(.95)),
            "p99": float(target.quantile(.99)), "max": float(target.max()),
            "mean": float(target.mean()), "sd": float(target.std()) if len(rows) > 1 else None,
            "zero": int(target.eq(0).sum()), "over_20": int(target.gt(20).sum()),
        }
    return {
        "rows": len(rows), "unique_issues": rows["issue_key"].nunique(),
        "first_start_utc": rows["prediction_at"].min().isoformat() if len(rows) else None,
        "last_start_utc": rows["prediction_at"].max().isoformat() if len(rows) else None,
        "missing_count": missing,
        "missing_pct": {name: count / len(rows) * 100 if len(rows) else None for name, count in missing.items()},
        "title_only": title_only,
        "verified_assignee_history_coverage": 0,
        "target": stats,
        "target_histogram": _counts(pd.cut(target, DURATION_EDGES, labels=DURATION_BINS)),
        "task_type": _counts(_categories(rows["task_type"], TYPE_MAPPING, "Other")) if "task_type" in fields else None,
        "priority": _counts(_categories(rows["Priority"], PRIORITY_MAPPING, "Unknown")) if "Priority" in fields else None,
        "project_counts": _counts(rows["project_id"]),
    }


def _coverage(snapshots):
    return {field: int(snapshots[f"{field}_evidence"].notna().sum()) for field in FIELDS}


def audit_development(path=DATASET, *, archive_path=None, reviewed_sha256=None):
    raw, source = _read_development_rows(path)
    tasks, validation = validate_tasks(raw)
    b_fields = load_config("B")["snapshot_fields"]
    c_fields = load_config("C")["snapshot_fields"]
    c_coverage = dict.fromkeys(FIELDS, 0)
    c_tasks = tasks.iloc[:0]
    recovery = None
    if archive_path is not None:
        snapshots, recovery = reconstruct_development(tasks, archive_path, reviewed_sha256=reviewed_sha256)
        c_coverage = _coverage(snapshots)
        complete = snapshots[[f"{field}_evidence" for field in c_fields]].notna().all(axis=1)
        c_tasks = tasks.loc[complete].drop(columns=list(FIELDS), errors="ignore").join(
            snapshots.loc[complete, c_fields], validate="one_to_one",
        )
    return {
        "source": source, "validation": validation,
        "coverage": c_coverage, "recovery": recovery,
        "A": {name: describe(rows) for name, rows in scopes(tasks).items()},
        "B": {name: describe(rows, b_fields, audit_assignee=True) for name, rows in scopes(tasks).items()},
        "C": {name: describe(rows, c_fields) for name, rows in scopes(c_tasks).items()},
        "B_by_year": {
            int(year): describe(rows, b_fields, audit_assignee=True)
            for year, rows in tasks.groupby(tasks["prediction_at"].dt.year)
        },
    }


def _fmt_map(counts):
    if counts is None:
        return "—"
    if not counts:
        return "—"
    return ", ".join(f"{key} {count}" for key, count in counts.items())


def render(audit):
    lines = [
        "# Development data quality by configuration", "",
        "Generated by `machine-learning/data_quality.py`. Historical evaluation and prospective test "
        "rows are excluded before label validation. B is an exploratory snapshot audit.",
        "",
        f"Modeling source SHA-256 `{audit['source']['dataset_sha256']}`.",
        f"Source cohort counts are {_fmt_map(audit['source']['cohort_counts'])}.",
        "",
        "## Sample availability", "",
        "| Config | Candidate rows | Mature train | Mature validation | Candidate title-only |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for mode in ("A", "B", "C"):
        stats = audit[mode]
        title_only = stats["Candidates"]["title_only"] if stats["Candidates"]["rows"] else None
        lines.append(
            f"| {mode} | {stats['Candidates']['rows']} | {stats['Mature train']['rows']} | "
            f"{stats['Mature validation']['rows']} | {title_only if title_only is not None else '—'} |"
        )
    validation = audit["validation"]
    if recovery := audit["recovery"]:
        lines.extend(["", f"Reviewed archive SHA-256 `{recovery['archive_sha256']}`. "
                      f"Rejected evidence chains are {_fmt_map(recovery['rejected_evidence_chains'])}."])
    lines.extend([
        "", f"Development chronology validation retained {validation['final_records']} of "
        f"{validation['original_records']} input rows. Issue keys are normalized, exact duplicates "
        "are removed before validation, and ambiguous duplicate issue identities are excluded.",
        f"Validation exclusions by reason are {_fmt_map(validation['removal_reasons'])}.",
        f"Non-numeric, infinite and negative exported targets are "
        f"{validation['numeric_fields']['target_exported']['non_numeric']}, "
        f"{validation['numeric_fields']['target_exported']['infinite']} and "
        f"{validation['numeric_fields']['target_exported']['negative']}.",
        f"Recovered or reconciled targets total {validation['targets_recovered_from_timestamps'] + validation['targets_reconciled_to_timestamps']}.",
        "", "## Missingness and coverage", "",
        "| Snapshot field | A | B candidates missing | B mature train missing | B mature validation missing | C candidates verified |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    total = audit["A"]["Candidates"]["rows"]
    for field in FIELDS:
        counts = []
        for scope in SCOPES:
            stats = audit["B"][scope]
            pct = stats["missing_pct"][field]
            counts.append(f"{stats['missing_count'][field]} ({pct:.1f}%)" if pct is not None else "—")
        verified = audit["coverage"][field]
        coverage = f"{verified}/{total} ({verified / total:.1%})" if total else "—"
        lines.append(
            f"| {field} | Out of scope | {' | '.join(counts)} | {coverage} |"
        )
    lines.extend([
        "", "| Config and population | Title-only | Title missing | Description missing | Task type missing | Priority missing |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for mode in ("B", "C"):
        for name, stats in audit[mode].items():
            counts = [
                f"{stats['missing_count'][field]} ({stats['missing_pct'][field]:.1f}%)"
                if stats["rows"] else "—"
                for field in FIELDS[:-1]
            ]
            title_only = stats["title_only"] if stats["rows"] else "—"
            lines.append(f"| {mode} {name} | {title_only} | {' | '.join(counts)} |")
    lines.extend([
        "", "The three A calendar inputs have zero missing values on the validated population. "
        "Calendar inputs in B and any eligible C row share that property. "
        "The raw B assignee ID is counted for data quality. Usable verified historical assignee "
        "coverage is 0% for A and B. C history is disabled.",
        "A title-only status and A task type and priority distributions are out of scope. "
        "Where C has zero eligible rows, missingness, title-only count and outcome or category "
        "distributions are undefined. A verified blank description counts as missing text.",
        "", "## Outcome distributions in calendar days", "",
        "A and B use the same issue IDs and targets in each split. C would use only rows with "
        "verified evidence for every selected field.",
        "", "| Config | Population | n | Min | P25 | Median | Mean | SD | P75 | P90 | P95 | P99 | Max | Zero | >20 days |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for mode in ("A / B", "C"):
        for name, stats in audit[mode[0]].items():
            target = stats["target"]
            if target is None:
                cells = ["—"] * 12
            else:
                cells = [f"{target[key]:.3f}" if target[key] is not None else "—"
                         for key in ("min", "p25", "median", "mean", "sd", "p75", "p90", "p95", "p99", "max")]
                cells[0] = f"{target['min']:.4g}"
                cells.extend([str(target["zero"]), str(target["over_20"])])
            lines.append(f"| {mode} | {name} | {stats['rows']} | {' | '.join(cells)} |")
    lines.extend([
        "", "| Config and population | " + " | ".join(DURATION_BINS) + " |",
        "| --- | " + " | ".join(["---:"] * len(DURATION_BINS)) + " |",
    ])
    for mode in ("A / B", "C"):
        for name, stats in audit[mode[0]].items():
            counts = [str(stats["target_histogram"].get(label, 0)) if stats["rows"] else "—"
                      for label in DURATION_BINS]
            lines.append(f"| {mode} {name} | {' | '.join(counts)} |")
    lines.extend([
        "", "## Type, priority and time coverage", "",
        "| Config | Population | Task type counts | Priority counts |",
        "| --- | --- | --- | --- |",
    ])
    for mode in ("B", "C"):
        for name, stats in audit[mode].items():
            lines.append(f"| {mode} | {name} | {_fmt_map(stats['task_type']) if stats['rows'] else '—'} "
                         f"| {_fmt_map(stats['priority']) if stats['rows'] else '—'} |")
    stats = audit["B"]["Candidates"]
    lines.extend([
        "", f"A/B starts span {stats['first_start_utc']} to {stats['last_start_utc']}. "
        f"Project counts are {_fmt_map(stats['project_counts'])}.",
        "", "| Work-start year UTC | A/B candidates | B snapshot missingness by field | B title-only | A/B median days | A/B >20 days |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ])
    for year, stats in audit["B_by_year"].items():
        missing = ", ".join(f"{key} {value:.1f}%" for key, value in stats["missing_pct"].items())
        lines.append(f"| {year} | {stats['rows']} | {missing} | {stats['title_only']} | "
                     f"{stats['target']['median']:.3f} | {stats['target']['over_20']} |")
    lines.extend([
        "", "## Selection bias", "",
        "- A and B inherit completed-issue sampling, project concentration and the Phase 1 label-maturity policy. "
        "A task length can influence whether its outcome is mature at the cutoff. Inspect the all-candidate "
        "and mature-split distributions before interpreting validation error.",
        "- B can reflect edits made after prediction, including category and assignment changes and rewritten "
        "text. Its missingness and title-only counts describe the export snapshots.",
        "- C can favor trackers, time periods and issues with documented edits. Report evidence coverage "
        "before any matched comparison. A smaller verified subset would require a separate design decision.",
        "- Valid long outcomes remain in the data. The reported thresholds summarize the tail and do not "
        "truncate outcomes or change maturity eligibility.",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--reviewed-sha256")
    args = parser.parse_args()
    print(render(audit_development(
        args.dataset, archive_path=args.archive, reviewed_sha256=args.reviewed_sha256,
    )), end="")


if __name__ == "__main__":
    main()
