"""Replay reviewed tracker revision archives for development issues only."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from preprocessing import DATASET, ROOT, SNAPSHOT_FIELDS, _projects, _require_development, load_development

ARCHIVE_SCHEMA = "work-start-field-revisions-v1"
RAW_PROJECTS = ROOT / "web_development_completion_2024_plus"


def _utc(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("Revision timestamps must specify a timezone.")
    return stamp.tz_convert("UTC")


def _reference(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Revision evidence must reference a source artifact.")
    return value


def _field_value(value):
    if value is not None and not isinstance(value, str):
        raise ValueError("Expected a normalized string or an explicitly verified null.")
    return value


def _recover_field(chain, created, start, *, export_description=None):
    coverage_ref = _reference(chain["coverage_evidence"])
    source_created = _utc(chain["created_at"])
    precision = chain.get("created_at_precision", "exact")
    comparison = {
        "exact": source_created,
        "source_milliseconds_export_seconds_floor": source_created.floor("s"),
    }
    if comparison.get(precision) != created or _utc(chain["covered_through"]) < start:
        raise ValueError("Tracker creation or revision coverage does not match the development row.")
    if match := chain.get("as_of_description_digest"):
        last_change = match["last_change_at"]
        if last_change is not None and not source_created <= _utc(last_change) < start:
            raise ValueError("Description revision is outside the verified work-start interval.")
        if export_description is None or hashlib.sha256(export_description.encode("utf-8")).hexdigest() != match["sha256"]:
            raise ValueError("Raw export description does not match verified work-start text.")
        return export_description, [coverage_ref, _reference(match["evidence"])]

    if match := chain.get("work_start_value"):
        if "initial" in chain or "changes" in chain:
            raise ValueError("Work-start evidence must use one reconstruction method.")
        return _field_value(match["value"]), [coverage_ref, _reference(match["evidence"])]

    initial = chain["initial"]
    value = _field_value(initial["value"])
    refs = [_reference(initial["evidence"])]
    revisions = {}
    for event in chain["changes"]:
        at = _utc(event["at"])
        if at > start:
            continue
        # No tracker event ordering proof is available for same-instant changes.
        if at < source_created or at == start or at in revisions:
            raise ValueError("Revision order at or before work start is ambiguous.")
        revisions[at] = (_field_value(event["value"]), _reference(event["evidence"]))
    for at in sorted(revisions):
        value, ref = revisions[at]
        refs.append(ref)
    return value, [coverage_ref, *refs]


def _verify_projection(entry, archive_directory):
    coverage = entry.get("source_coverage", {})
    if "projection_sha256" not in coverage:
        return
    name = coverage["first_work_start"].partition("#")[0]
    projection = (archive_directory / name).resolve()
    if projection.parent != archive_directory or not projection.is_file():
        raise ValueError("Referenced source projection is missing from the archive directory.")
    if hashlib.sha256(projection.read_bytes()).hexdigest() != coverage["projection_sha256"]:
        raise ValueError("Referenced source projection does not match its recorded SHA-256.")


def _export_descriptions(issues, raw_directory):
    requested = pd.Series(
        [key for key, entry in issues.items()
         if "as_of_description_digest" in entry["fields"].get("Description", {})],
        dtype="string",
    )
    descriptions = {}
    for project, keys in requested.groupby(_projects(requested)):
        source = pd.read_csv(
            Path(raw_directory) / f"{project}.csv", usecols=["issue_key", "Description"], keep_default_na=False,
        )
        identity = source["issue_key"].str.strip().str.upper()
        selected = source.loc[identity.isin(keys)].set_index(identity.loc[identity.isin(keys)])
        if not selected.index.is_unique:
            raise ValueError("Ambiguous descriptions in the raw project export.")
        descriptions.update(selected["Description"].to_dict())
    return descriptions


def reconstruct_development(tasks, archive_path, *, reviewed_sha256, raw_directory=RAW_PROJECTS):
    """Return feature evidence keyed by development row, with no outcome columns.

    The hash must be supplied by the evidence reviewer after checking source
    permissions, completeness, field mapping and normalization. It is a pin
    for that review, independent of the source's own assertions.
    """
    _require_development(tasks)
    archive_path = Path(archive_path).resolve()
    payload = archive_path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != reviewed_sha256:
        raise ValueError("Revision archive does not match the reviewed SHA-256.")
    archive = json.loads(payload)
    if archive["schema"] != ARCHIVE_SCHEMA:
        raise ValueError("Unsupported revision archive schema.")
    approved_keys = set(tasks["issue_key"])
    by_issue = {}
    for entry in archive["issues"]:
        key = entry["issue_key"].strip().upper()
        if key not in approved_keys or key in by_issue:
            raise ValueError("Revision archive contains an out-of-scope or duplicate issue.")
        if unknown := set(entry["fields"]) - SNAPSHOT_FIELDS:
            raise ValueError(f"Unrecognized revision fields: {sorted(unknown)}")
        _verify_projection(entry, archive_path.parent)
        by_issue[key] = entry

    descriptions = _export_descriptions(by_issue, raw_directory)
    snapshots = tasks[["issue_key", "prediction_at"]].copy()
    snapshots["snapshot_at"] = snapshots["prediction_at"]
    for field in sorted(SNAPSHOT_FIELDS):
        snapshots[field] = pd.Series(pd.NA, index=tasks.index, dtype="string")
        snapshots[f"{field}_evidence"] = pd.Series(pd.NA, index=tasks.index, dtype="string")
    failures = {field: 0 for field in sorted(SNAPSHOT_FIELDS)}
    for index, task in tasks.iterrows():
        entry = by_issue.get(task["issue_key"])
        if entry is None:
            continue
        if _utc(entry["work_start_at"]) != task["prediction_at"]:
            raise ValueError("Verified tracker work start does not match the recorded prediction boundary.")
        start_ref = _reference(entry["work_start_evidence"])
        for field, chain in entry["fields"].items():
            try:
                value, refs = _recover_field(
                    chain, task["created_at"], task["prediction_at"],
                    export_description=descriptions.get(task["issue_key"]) if field == "Description" else None,
                )
            except (KeyError, ValueError, TypeError):
                failures[field] += 1
                continue
            snapshots.at[index, field] = value
            snapshots.at[index, f"{field}_evidence"] = json.dumps({
                "archive_sha256": digest, "sources": [start_ref, *refs],
            })
    return snapshots, {
        "archive_sha256": digest,
        "rejected_evidence_chains": failures,
        "verified_fields": {
            field: int(snapshots[f"{field}_evidence"].notna().sum()) for field in sorted(SNAPSHOT_FIELDS)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--reviewed-sha256", required=True)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--snapshots", type=Path, help="Optional new CSV of recovered fields and evidence")
    args = parser.parse_args()
    tasks, _ = load_development(args.dataset)
    snapshots, audit = reconstruct_development(tasks, args.archive, reviewed_sha256=args.reviewed_sha256)
    if args.snapshots:
        usable = snapshots[[f"{field}_evidence" for field in SNAPSHOT_FIELDS]].notna().any(axis=1)
        snapshots.loc[usable].to_csv(args.snapshots, index=False, mode="x")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
