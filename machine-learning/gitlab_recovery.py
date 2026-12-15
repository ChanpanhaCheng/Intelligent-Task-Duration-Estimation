"""Audit public GitLab work-item history for the validated development cohort."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import urlopen

import pandas as pd

from feature_recovery import RAW_PROJECTS
from preprocessing import DATASET, load_development

API = "https://gitlab.com/api/graphql"
PROJECT = "gitlab-org/gitlab"
PROJECT_ID = "gitlab_frontend"
WORKFLOW_LABEL_ID = "2526320"
WORKFLOW_LABEL_NAME = "workflow::in dev"
QUERY = """
query ($iid: String!, $after: String) {
  project(fullPath: "gitlab-org/gitlab") {
    workItems(iids: [$iid], first: 1) {
      nodes {
        id iid webUrl createdAt updatedAt title
        widgets(onlyTypes: [DESCRIPTION, NOTES]) {
          type
          ... on WorkItemWidgetDescription { description edited lastEditedAt }
          ... on WorkItemWidgetNotes {
            discussions(filter: ONLY_ACTIVITY, first: 50, after: $after) {
              pageInfo { hasNextPage endCursor }
              nodes {
                notes(first: 10) {
                  pageInfo { hasNextPage }
                  nodes {
                    id createdAt body bodyHtml system
                    systemNoteMetadata {
                      action descriptionDiffAvailable descriptionVersion { id deleted }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}
"""


def _public_page(iid, cursor):
    parameters = urlencode({"query": QUERY, "variables": json.dumps({"iid": iid, "after": cursor})})
    with urlopen(f"{API}?{parameters}", timeout=20) as response:
        data = json.load(response)
    if data.get("errors"):
        raise ValueError("GitLab rejected the work-item query.")
    items = data["data"]["project"]["workItems"]["nodes"]
    if len(items) != 1 or items[0]["iid"] != iid:
        raise ValueError("Public work item does not match the development issue.")
    return items[0]


def _read_issue(iid):
    cursor = None
    cursors = set()
    notes = {}
    snapshot = None
    while True:
        issue = _public_page(iid, cursor)
        widgets = {widget["type"]: widget for widget in issue.pop("widgets")}
        page_snapshot = {**issue, **widgets["DESCRIPTION"]}
        if snapshot is not None and snapshot != page_snapshot:
            raise ValueError("GitLab work item changed during pagination.")
        snapshot = page_snapshot
        page = widgets["NOTES"]["discussions"]
        for discussion in page["nodes"]:
            connection = discussion["notes"]
            if connection["pageInfo"]["hasNextPage"]:
                raise ValueError("Nested discussion pagination requires a separate source audit.")
            for note in connection["nodes"]:
                if not note["system"] or note["id"] in notes:
                    raise ValueError("Unexpected or duplicate note in public system activity.")
                notes[note["id"]] = note
        page_info = page["pageInfo"]
        if not page_info["hasNextPage"]:
            return snapshot, list(notes.values()), len(cursors) + 1
        cursor = page_info["endCursor"]
        if not cursor or cursor in cursors:
            raise ValueError("GitLab activity pagination failed to advance.")
        cursors.add(cursor)


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _RenderedLabels(HTMLParser):
    """Read public label IDs and names from the tracker-rendered activity."""

    def __init__(self):
        super().__init__()
        self.names_by_id = {}

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        metadata = dict(attrs)
        label_id = metadata.get("data-label")
        label_names = parse_qs(urlsplit(metadata.get("href") or "").query).get("label_name", [])
        if label_id and len(label_names) == 1:
            self.names_by_id[label_id] = label_names[0]


def _labels_in_note(note):
    rendered = _RenderedLabels()
    rendered.feed(note["bodyHtml"] or "")
    changes = []
    for action in ("added", "removed"):
        match = re.search(rf"\b{action} (.+?) labels?\b", note["body"] or "")
        if match is None:
            continue
        for label_id in re.findall(r"~(\d+)\b", match[1]):
            changes.append({
                "action": action, "label_id": label_id,
                "rendered_label_name": rendered.names_by_id.get(label_id),
            })
    return changes


def _project_issue(task, raw):
    iid = re.fullmatch(r"GITLAB#([0-9]+)", task.issue_key)
    if iid is None:
        raise ValueError("Unsupported GitLab issue key in development.")
    snapshot, notes, pages = _read_issue(iid[1])
    created = pd.Timestamp(snapshot["createdAt"])
    start_second = task.prediction_at.floor("s")
    action_rows = [
        (note, (note["systemNoteMetadata"] or {}).get("action"))
        for note in notes
    ]
    label_notes = [
        {"note_id": note["id"], "at": note["createdAt"], "changes": _labels_in_note(note)}
        for note, action in action_rows if action == "label"
    ]
    workflow_additions = [
        {"note_id": note["note_id"], "at": note["at"]}
        for note in label_notes
        if any(change == {
            "action": "added", "label_id": WORKFLOW_LABEL_ID,
            "rendered_label_name": WORKFLOW_LABEL_NAME,
        } for change in note["changes"])
    ]
    workflow_additions.sort(key=lambda event: pd.Timestamp(event["at"]))
    first_visible = workflow_additions[0] if workflow_additions else None
    first_start_matches_to_second = bool(
        first_visible
        and sum(event["at"] == first_visible["at"] for event in workflow_additions) == 1
        and pd.Timestamp(first_visible["at"]).floor("s") == start_second
    )
    description_notes = [
        {"note_id": note["id"], "at": note["createdAt"],
         "diff_available": note["systemNoteMetadata"]["descriptionDiffAvailable"],
         "version": note["systemNoteMetadata"]["descriptionVersion"]}
        for note, action in action_rows if action == "description"
    ]
    title_match = snapshot["title"] == raw["title"]
    description = snapshot["description"] or ""
    description_match = description == raw["Description"]
    edited_at = snapshot["lastEditedAt"]
    corroborated_pre_start_description = (
        (snapshot["edited"] is False and edited_at is None and not description_notes)
        or (snapshot["edited"] is True and edited_at is not None and bool(description_notes)
            and created <= pd.Timestamp(edited_at) < start_second
            and all(pd.Timestamp(event["at"]) < start_second for event in description_notes))
    )
    chronology_candidate = created == task.created_at and first_start_matches_to_second
    return {
        "issue_key": task.issue_key,
        "work_item_url": snapshot["webUrl"],
        "tracker_work_item_id": snapshot["id"],
        "source_created_at": snapshot["createdAt"],
        "export_created_at": task.created_at.isoformat(),
        "export_work_start": task.prediction_at.isoformat(),
        "source_timestamp_precision": "seconds",
        "first_visible_workflow_in_dev_add": first_visible,
        "first_visible_workflow_add_matches_export_second": first_start_matches_to_second,
        "first_visible_workflow_add_exact_timestamp_equal": bool(
            first_visible and pd.Timestamp(first_visible["at"]) == task.prediction_at
        ),
        "public_activity_pages": pages,
        "public_system_activity_notes": len(notes),
        "public_actions": dict(sorted(Counter(action or "unclassified" for _, action in action_rows).items())),
        "public_label_notes_before_or_at_start_second": [
            note for note in label_notes if pd.Timestamp(note["at"]).floor("s") <= start_second
        ],
        "public_assignment_notes": [
            {"note_id": note["id"], "at": note["createdAt"]}
            for note, action in action_rows if action == "assignee"
        ],
        "title_matches_raw_export": title_match,
        "title_sha256": _digest(snapshot["title"]),
        "description_matches_raw_export": description_match,
        "description_sha256": _digest(description),
        "description_snapshot_is_blank": description == "",
        "description_edited": snapshot["edited"],
        "description_last_edited_at": edited_at,
        "description_notes": description_notes,
        "candidate_fields": {
            "title": chronology_candidate and title_match and all(action != "title" for _, action in action_rows),
            "Description": chronology_candidate and description_match and corroborated_pre_start_description,
            "task_type": False,
            "Priority": False,
            "assignee_id": False,
        },
    }


def audit_gitlab(dataset=DATASET, raw_directory=RAW_PROJECTS):
    tasks, audit = load_development(dataset)
    gitlab = tasks.loc[tasks["project_id"].eq(PROJECT_ID), ["issue_key", "created_at", "prediction_at"]]
    keys = set(gitlab["issue_key"])
    raw = {}
    with (Path(raw_directory) / f"{PROJECT_ID}.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["issue_key"].strip().upper()
            if key in keys:
                if key in raw:
                    raise ValueError("Duplicate GitLab issue in the raw export.")
                raw[key] = {"title": row["title"], "Description": row["Description"]}
    if set(raw) != keys:
        raise ValueError("Raw GitLab export is missing development issue identities.")
    return {
        "schema": "gitlab-public-work-start-candidates-v1",
        "source_api": API,
        "project": PROJECT,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": audit["dataset_sha256"],
        "workflow_transition_label": WORKFLOW_LABEL_NAME,
        "workflow_transition_label_id": WORKFLOW_LABEL_ID,
        "evidence_status": "source audit only, requires exact work-start and field provenance review",
        "unverified_fields": {
            "task_type": "Historical label semantics and collector mapping require review.",
            "Priority": "Historical label semantics and collector mapping require review.",
            "assignee_id": "Public assignment activity lacks a reviewed initial state and identity mapping.",
        },
        "issues": [_project_issue(task, raw[task.issue_key]) for task in gitlab.itertuples(index=False)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(audit_gitlab(args.dataset), indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(result, end="")
    else:
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(result)


if __name__ == "__main__":
    main()
