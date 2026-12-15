"""Report development feature coverage from explicitly reviewed archive digests."""

import argparse
from pathlib import Path

import pandas as pd

from data_quality import FIELDS
from feature_recovery import reconstruct_development
from preprocessing import DATASET, TARGET, chronological_folds, development_partitions, load_development

HEADERS = ("Title", "Description", "Task type", "Priority", "Assignee")


def build_coverage(tasks, archives):
    columns = [f"{field}_evidence" for field in FIELDS]
    combined = pd.DataFrame(False, index=tasks.index, columns=columns)
    blank = pd.Series(False, index=tasks.index)
    digests = []
    for path, digest in archives:
        snapshots, audit = reconstruct_development(tasks, path, reviewed_sha256=digest)
        verified = snapshots[columns].notna()
        if (combined & verified).any().any():
            raise ValueError("Reviewed archives overlap on a verified issue field.")
        blank |= verified["Description_evidence"] & snapshots["Description"].fillna("").str.strip().eq("")
        combined |= verified
        digests.append((Path(path).as_posix(), audit["archive_sha256"]))
    partitions, _ = development_partitions(tasks)
    frame = tasks[["project_id", TARGET]].join(combined)
    frame["quarter"] = tasks["prediction_at"].dt.tz_localize(None).dt.to_period("Q").astype(str)
    frame["partition"] = "maturity_excluded"
    for name, group in partitions.items():
        frame.loc[group.index, "partition"] = name
    frame["all_five"] = frame[columns].all(axis=1)
    frame["configuration_c"] = frame[columns[:-1]].all(axis=1)
    frame["verified_blank_description"] = blank
    frame["unknown_description"] = ~frame["Description_evidence"]
    return frame, digests


def _row(label, rows):
    columns = [*(f"{field}_evidence" for field in FIELDS), "configuration_c", "all_five",
               "verified_blank_description", "unknown_description"]
    return {"group": label, "rows": len(rows), **{column: int(rows[column].sum()) for column in columns}}


def _breakdown(frame, groups):
    return [
        _row(" / ".join(label) if isinstance(label, tuple) else label, rows)
        for label, rows in frame.groupby(groups, sort=True, observed=True)
    ]


def render(frame, digests, folds):
    mature = frame.loc[frame["partition"].isin(("train", "val"))]
    sections = {
        "Development candidates and partitions": [
            _row("All development candidates", frame), _row("All mature", mature), *_breakdown(frame, "partition"),
        ],
        "Mature rows by project": _breakdown(mature, "project_id"),
        "Mature rows by UTC start quarter": _breakdown(mature, "quarter"),
        "Mature rows by partition and project": _breakdown(mature, ["partition", "project_id"]),
        "Mature rows by partition and UTC start quarter": _breakdown(mature, ["partition", "quarter"]),
        "Existing chronological fold intersections": [
            _row(f"Fold {number} / {name}", frame.loc[rows.index])
            for number, (fit, score, _) in enumerate(folds, start=1)
            for name, rows in (("fit", fit), ("score", score))
        ],
    }
    lines = [
        "# Phase 3 historical feature coverage", "",
        "Each feature cell reports the number verified and its share of the row group. "
        "Description coverage includes verified blanks. Unknown means evidence of the work-start value is absent. "
        "Assignee coverage counts verified start attribution, including explicitly unassigned issues. "
        "The C fields are title, description, type and priority.",
        "",
        "## Reviewed archives", "",
        *(f"- `{name}` with SHA-256 `{digest}`." for name, digest in digests),
    ]
    for title, rows in sections.items():
        lines.extend([
            "", f"## {title}", "",
            "| Group | Rows | " + " | ".join(HEADERS) + " | All C fields | All five | Verified blank description | Unknown description |",
            "| --- | ---: | " + " | ".join(["---:"] * 9) + " |",
        ])
        for row in rows:
            n = row["rows"]
            counts = [v for k, v in row.items() if k not in ("group", "rows")]
            cells = " | ".join(f"{value} ({100 * value / n:.1f}%)" if n else "—" for value in counts)
            lines.append(f"| {row['group']} | {n} | {cells} |")
    lines.extend([
        "", "## Complete-case subset and duration", "",
        "| Group | Rows | Median days | >20 days | Maximum days |", "| --- | ---: | ---: | ---: | ---: |",
    ])
    for name, rows in mature.groupby("partition"):
        for label, group in (("All mature", rows), ("All C fields", rows.loc[rows["configuration_c"]]),
                             ("All five verified", rows.loc[rows["all_five"]])):
            median = f"{group[TARGET].median():.3f}" if len(group) else "—"
            maximum = f"{group[TARGET].max():.3f}" if len(group) else "—"
            long = f"{group[TARGET].gt(20).sum()} ({group[TARGET].gt(20).mean():.1%})" if len(group) else "—"
            lines.append(f"| {name} / {label} | {len(group)} | {median} | {long} | {maximum} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="append", nargs=2, required=True, metavar=("PATH", "REVIEWED_SHA256"))
    parser.add_argument("--dataset", default=DATASET, type=Path)
    parser.add_argument("--strata-csv", type=Path, help="New CSV of partition × project × quarter cells")
    args = parser.parse_args()
    tasks, _ = load_development(args.dataset)
    frame, digests = build_coverage(tasks, args.archive)
    if args.strata_csv:
        columns = ["partition", "project_id", "quarter"]
        breakdown = [_row(" / ".join(label), rows) for label, rows in frame.groupby(columns, sort=True)]
        pd.DataFrame(breakdown).to_csv(args.strata_csv, mode="x", index=False)
    partitions, _ = development_partitions(tasks)
    print(render(frame, digests, chronological_folds(partitions["train"], n_splits=5)), end="")


if __name__ == "__main__":
    main()
