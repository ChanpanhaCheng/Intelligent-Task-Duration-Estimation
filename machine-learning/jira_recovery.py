"""Collect conservative work-start evidence from public ASF Jira development issues."""

import argparse
from datetime import datetime, timezone
import hashlib
import hmac
from itertools import batched
import json
from pathlib import Path
import re
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from experiment_records import _write_new_json
from feature_recovery import ARCHIVE_SCHEMA, _utc
from preprocessing import DATASET, PRIORITY_MAPPING, TYPE_MAPPING, development_partitions, load_development

FIELDS = {
    "title": ("summary",), "Description": ("description",),
    "task_type": ("issuetype", "issue type"), "Priority": ("priority",), "assignee_id": ("assignee",),
}
SOURCE = "https://issues.apache.org/jira/rest/api/2/issue/"
SEARCH = "https://issues.apache.org/jira/rest/api/2/search"
QUERY_FIELDS = {"expand": "changelog", "fields": "summary,description,issuetype,priority,assignee,created"}


def _url(key):
    return f"{SOURCE}{key}?{urlencode(QUERY_FIELDS)}"


def _sample(partitions, per_stratum, exclude):
    for partition, rows in partitions.items():
        jira = rows.loc[rows["issue_key"].str.fullmatch(r"(OAK|MYFACES|OFBIZ|SLING|WW|TAP5)-\d+")]
        quarter = jira["prediction_at"].dt.tz_localize(None).dt.to_period("Q")
        for (_, period), group in jira.groupby(["project_id", quarter], sort=True):
            eligible = group.loc[~group["issue_key"].isin(exclude)]
            count = min(per_stratum, len(eligible)) if per_stratum is not None else len(eligible)
            for i in range(count):
                yield partition, str(period), eligible.iloc[(2 * i + 1) * len(eligible) // (2 * count)]


def _field_value(field, value, project, secret):
    if field in ("title", "Description") and (value is None or isinstance(value, str)):
        if field == "title" and not value:
            raise ValueError("missing title")
        return value
    if field == "assignee_id":
        if value is None:
            return None
        if isinstance(value, dict) and value.get("key"):
            digest = hmac.new(secret, f"{project}:{value['key']}".encode(), "sha256").hexdigest()
            return "jira-phase3-hmac:" + digest
    if field in ("task_type", "Priority") and isinstance(value, dict) and value.get("name"):
        mapping = TYPE_MAPPING if field == "task_type" else PRIORITY_MAPPING
        return mapping.get(value["name"].casefold(), value["name"])
    raise ValueError("unsupported source value")


def _project(task, payload, captured, secret):
    fields = payload["fields"]
    if payload["key"] != task.issue_key:
        raise ValueError("issue identity mismatch")
    created = _utc(fields["created"])
    if created != task.created_at and created.floor("s") != task.created_at:
        raise ValueError("creation timestamp mismatch")
    precision = "exact" if created == task.created_at else "source_milliseconds_export_seconds_floor"
    changelog = payload["changelog"]
    groups = changelog["histories"]
    ids = {str(group["id"]) for group in groups}
    if changelog["startAt"] != 0 or len(groups) != changelog["total"] or len(ids) != len(groups) or not groups:
        raise ValueError("incomplete expanded changelog")
    events = []
    for group in groups:
        at = _utc(group["created"])
        if not created <= at <= captured:
            raise ValueError("history timestamp outside coverage")
        events.extend((at, str(group["id"]), item) for item in group["items"])
    starts = [(at, event_id) for at, event_id, item in events
              if item["field"].casefold() == "status" and item.get("toString") == "In Progress"]
    first = min(starts, default=None)
    if first is None or first[0] != task.prediction_at or sum(at == first[0] for at, _ in starts) != 1:
        raise ValueError("first In Progress event mismatch")
    if first[0] > captured:
        raise ValueError("work start after capture")
    projection = {
        "schema": "jira-work-start-source-projection-v2", "issue_key": task.issue_key,
        "project_id": task.project_id, "source_url": _url(task.issue_key), "tracker_issue_id": payload["id"],
        "captured_at": captured.isoformat(), "created_at": created.isoformat(),
        "creation_precision": precision,
        "first_work_start": {"at": first[0].isoformat(), "group_id": first[1], "to_status": "In Progress"},
        "changelog": {
            "start_at": changelog["startAt"], "reported_groups": changelog["total"],
            "returned_groups": len(groups), "unique_group_ids": len(ids), "field_changes": {},
        },
        "verified_snapshot": {}, "unverified_fields": {},
    }
    for field, aliases in FIELDS.items():
        changes = [{"at": at.isoformat(), "group_id": event_id, "field": item["field"]}
                   for at, event_id, item in events if item["field"].casefold() in aliases]
        projection["changelog"]["field_changes"][field] = changes
        if any(_utc(change["at"]) >= first[0] for change in changes):
            projection["unverified_fields"][field] = "field changed at or after work start"
            continue
        try:
            projection["verified_snapshot"][field] = _field_value(field, fields[aliases[0]], task.project_id, secret)
        except (ValueError, KeyError) as error:
            projection["unverified_fields"][field] = str(error)
    return projection


def _archive_entry(directory, projection):
    path = directory / (projection["issue_key"].lower() + "-phase3-jira.json")
    _write_new_json(path, projection)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    def ref(pointer):
        return f"{path.name}#{pointer} (sha256:{digest})"

    return {
        "issue_key": projection["issue_key"],
        "work_start_at": projection["first_work_start"]["at"],
        "work_start_evidence": ref("/first_work_start"),
        "source_coverage": {
            "source_url": projection["source_url"], "projection_sha256": digest,
            "first_work_start": ref("/first_work_start"),
        },
        "fields": {
            field: {
                "created_at": projection["created_at"],
                "created_at_precision": projection["creation_precision"],
                "covered_through": projection["captured_at"],
                "coverage_evidence": ref("/changelog"),
                # With no changes at or after start, this snapshot directly certifies
                # the start value. This does not assert a value at issue creation.
                "work_start_value": {"value": value, "evidence": ref(f"/verified_snapshot/{field}")},
            }
            for field, value in projection["verified_snapshot"].items()
        },
    }


def _batch_query(keys):
    query = urlencode({**QUERY_FIELDS, "jql": f"key in ({','.join(keys)})", "maxResults": len(keys)})
    for attempt in range(3):
        try:
            with urlopen(f"{SEARCH}?{query}", timeout=35) as response:
                result = json.load(response)
            break
        except HTTPError as error:
            if error.code not in (500, 502, 504) or attempt == 2:
                raise
            sleep(attempt + 1)
    issues = result["issues"]
    by_key = {issue["key"]: issue for issue in issues}
    if (result["startAt"] != 0 or result["total"] != len(issues) or len(by_key) != len(issues)
            or set(by_key) - set(keys)):
        raise ValueError("Incomplete or out-of-scope Jira search page.")
    return by_key


def _responses(sample, batch_size, delay):
    for batch in batched(sample, batch_size):
        if batch_size == 1:
            _, _, task = batch[0]
            try:
                with urlopen(_url(task.issue_key), timeout=15) as response:
                    yield batch[0], json.load(response), None
            except (URLError, TimeoutError, ValueError) as error:
                yield batch[0], None, error
        else:
            try:
                by_key = _batch_query([task.issue_key for _, _, task in batch])
            except (URLError, TimeoutError, ValueError, KeyError, TypeError) as error:
                for item in batch:
                    yield item, None, error
            else:
                for item in batch:
                    yield item, by_key.get(item[2].issue_key), None
        sleep(delay)


def collect(dataset, directory, secret, *, per_stratum, exclude, delay, retry_log=None, batch_size=1):
    tasks, audit = load_development(dataset)
    partitions, _ = development_partitions(tasks)
    sample = _sample(partitions, per_stratum, exclude)
    if retry_log is not None:
        prior = json.loads(retry_log.read_text(encoding="utf-8"))
        if prior["dataset_sha256"] != audit["dataset_sha256"]:
            raise ValueError("Retry log refers to a different development dataset.")
        failed = {row["issue_key"] for row in prior["attempts"] if row["status"] != "matched"}
        sample = (item for item in sample if item[2].issue_key in failed)
    directory.mkdir(parents=True, exist_ok=False)
    entries, attempts = [], []
    for (partition, quarter, task), payload, fetch_error in _responses(sample, batch_size, delay):
        row = {"issue_key": task.issue_key, "partition": partition, "quarter": quarter, "project": task.project_id}
        try:
            if fetch_error:
                raise fetch_error
            if payload is None:
                raise ValueError("Requested development issue absent from Jira search.")
            projection = _project(task, payload, datetime.now(timezone.utc), secret)
            projection["retrieved_via"] = SEARCH if batch_size > 1 else SOURCE
        except HTTPError as error:
            row["status"] = f"HTTP {error.code}"
            attempts.append(row)
            if error.code in (429, 503):
                break
        except (URLError, TimeoutError, ValueError, TypeError, KeyError) as error:
            row["status"] = f"{type(error).__name__}: {error}"
            attempts.append(row)
        else:
            entries.append(_archive_entry(directory, projection))
            row.update(status="matched", verified=list(projection["verified_snapshot"]),
                       unverified=projection["unverified_fields"])
            attempts.append(row)
    _write_new_json(directory / "attempts.json", {
        "dataset_sha256": audit["dataset_sha256"], "per_project_partition_quarter": per_stratum,
        "excluded_prior_pilot": sorted(exclude), "attempts": attempts,
        "retry_log_sha256": hashlib.sha256(retry_log.read_bytes()).hexdigest() if retry_log else None,
        "batch_size": batch_size,
    })
    archive = directory / "jira-phase3-candidate.json"
    _write_new_json(archive, {"schema": ARCHIVE_SCHEMA, "issues": entries})
    print(f"{len(entries)}/{len(attempts)} matched. Candidate SHA-256 {hashlib.sha256(archive.read_bytes()).hexdigest()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for public tracker evidence")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--assignee-key-file", required=True, type=Path, help="Local 32-byte secret, kept out of evidence")
    parser.add_argument("--per-stratum", type=int, default=2)
    parser.add_argument("--all-mature", action="store_true", help="Request every eligible unexcluded Jira issue")
    parser.add_argument("--batch-size", type=int, default=1, choices=range(1, 51), metavar="1–50")
    parser.add_argument("--exclude-reviewed", type=Path, action="append", default=[],
                        help="Existing archive to avoid redundant requests. Repeat for multiple archives.")
    parser.add_argument("--retry-log", type=Path, help="Repeat failed attempts from the same sample in a new directory")
    parser.add_argument("--delay", type=float, default=.3)
    args = parser.parse_args()
    secret = args.assignee_key_file.read_bytes()
    if len(secret) < 32 or args.per_stratum < 1 or args.delay < 0:
        parser.error("Use at least 32 bytes of secret, a positive sample size and a nonnegative delay.")
    exclude = set()
    for archive in args.exclude_reviewed:
        exclude.update(entry["issue_key"] for entry in json.loads(archive.read_text())["issues"])
        if any(not re.fullmatch(r"[A-Z][A-Z0-9]*-\d+", key) for key in exclude):
            parser.error("Expected Jira issue keys in the prior pilot archive.")
    collect(args.dataset, args.output, secret, per_stratum=None if args.all_mature else args.per_stratum,
            exclude=exclude, delay=args.delay, retry_log=args.retry_log, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
