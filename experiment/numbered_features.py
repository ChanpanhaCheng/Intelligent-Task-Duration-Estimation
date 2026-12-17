"""Experiment 2. Build each extra block independently for a single time split."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

DESCRIPTIONS = {
    "FE2": "Recent assignee medians (5, 10, 20 tasks) and daily completion rates (7, 30, 60, 90 days)",
    "FE3": "Past share over 2, 10 and 20 days for the assignee and over 10 and 20 days for project and type",
    "FE4": "Typical duration for five pairs of assignee, type, project and priority",
    "FE5": "Assignee and project trends from the last 10 completed tasks",
    "FE6": "Project and overall completion rates over 7, 30, 60 and 90 days",
    "FE7": "Six counts of patterns in verified titles and descriptions",
}

# These patterns are only proxies for complexity. Never fetch linked issues.
PATTERNS = {
    "requirements": r"(?im)\b(?:must|shall|required|should)\b|^\s*[-*+]\s+",
    "criteria": r"(?im)\bacceptance criteria\b|^\s*(?:given|when|then)\b",
    "code": r"(?is)```.*?```|\{code[^}]*\}.*?\{code\}",
    "errors": r"(?i)\b(?:error|exception|failed|failure|crash|traceback|\w+exception)\b",
    "issues": r"\b[A-Z][A-Z0-9_]+-\d+\b",
    "files": r"(?i)\b[\w-]+\.(?:py|js|jsx|ts|tsx|java|kt|cpp|go|rs|php|sql|xml|html|css|json|ya?ml)\b",
}


def _smooth(values, prior, statistic=np.median):
    """Use the same weight of five prior observations as rich_history."""
    if not len(values):
        return prior
    return (len(values) * statistic(values) + 5 * prior) / (len(values) + 5)


def _histories(data, rows, fit, cutoff):
    from duration_features import completion_mask
    from preprocessing import TARGET

    allowed = completion_mask(rows, fit, cutoff)
    starts = rows.prediction_at.dt.as_unit("ns").array.asi8
    ends = fit.resolved_at.dt.as_unit("ns").array.asi8
    order = np.argsort(ends, kind="stable")
    labels = fit[TARGET].to_numpy()
    fields = data.categories.loc[rows.index, ["task_type_standard", "priority_standard", "project_id"]].copy()
    fields["assignee"] = data.ids.loc[rows.index].fillna("")
    values = fields.to_numpy()
    references = values[:len(fit)]
    blocks = {key: [] for key in DESCRIPTIONS if key != "FE7"}
    for i, past in enumerate(allowed):
        age = (starts[i] - ends) / 86_400_000_000_000
        if (age[past] <= 0).any():
            raise ValueError("History includes an unfinished task")
        kind, priority, project, person = [
            past & (reference == value) & (value not in ("", "Unverified"))
            for reference, value in zip(references.T, values[i], strict=True)
        ]
        all_y = labels[past]
        base_median = np.median(all_y) if len(all_y) else 0.
        priors = {days: np.mean(all_y > days) if len(all_y) else 0. for days in (2, 10, 20)}
        blocks["FE2"].append([np.count_nonzero(person & (age <= d)) / d for d in (60, 90)])
        blocks["FE3"].append([
            _smooth(labels[group] > days, priors[days], np.mean)
            for group, limits in ((person, (2, 10, 20)), (project, (10, 20)), (kind, (10, 20)))
            for days in limits
        ])
        pairs = ((person, kind), (person, project), (project, kind), (priority, kind), (project, priority))
        medians = []
        for a, b in pairs:
            both = labels[a & b]
            fallback = (_smooth(labels[a], base_median) + _smooth(labels[b], base_median)) / 2
            medians.append(_smooth(both, fallback) if len(both) >= 3 else fallback)
        blocks["FE4"].append(np.log1p(medians))

        trends = []
        for group in (person, project):
            full = labels[order[group[order]]]
            recent = full[-10:]
            median = _smooth(full, base_median)
            rate = _smooth(full > 10, priors[10], np.mean)
            trends.extend([
                np.log1p(_smooth(recent, median)) - np.log1p(median),
                np.log1p(np.std(recent)) if len(recent) > 1 else 0.,
                _smooth(recent > 10, rate, np.mean) - rate,
            ])
        blocks["FE5"].append(trends)
        # Only completed fitting issues are visible, even for later scoring dates.
        blocks["FE6"].append([np.count_nonzero(group & (age <= d)) / d
                              for group in (project, past) for d in (7, 30, 60, 90)])
    return blocks


def feature_blocks(data, rows, fit, cutoff, history):
    """Return standardized matrices aligned with the original F4 train-then-score order."""
    n = len(fit)
    if not rows.index[:n].equals(fit.index) or not history.index.equals(rows.index):
        raise ValueError("The fitting rows must come first and match the F4 history index.")
    blocks = _histories(data, rows, fit, cutoff)
    recent = [f"assignee_recent_{m}_median" for m in (5, 10, 20)]
    counts = [f"assignee_completions_per_day_{d}d" for d in (7, 30)]
    blocks["FE2"] = np.column_stack((np.log1p(history[recent]), history[counts], blocks["FE2"]))
    text = data.title.loc[rows.index] + "\n" + data.desc.loc[rows.index]
    blocks["FE7"] = np.log1p(pd.DataFrame({k: text.str.count(p) for k, p in PATTERNS.items()}))
    result = {}
    for key, block in blocks.items():
        matrix = np.asarray(block, dtype=float)
        if not np.isfinite(matrix).all():
            raise ValueError(f"Missing or infinite values in {key}")
        scaler = StandardScaler().fit(matrix[:n])
        result[key] = np.clip(scaler.transform(matrix), -8, 8)
    return result
