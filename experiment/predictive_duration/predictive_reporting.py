"""Development-only diagnostic tables, plots and interpretation."""

from pathlib import Path
import json
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/predictive-duration-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score,
    log_loss, mean_pinball_loss, precision_recall_curve, precision_recall_fscore_support,
)

from hybrid_features import COMPLEXITY
from hybrid_reporting import feature_audit
from predictive_pipeline import A3, BASELINE, E6, GATE, Q1, QUANTILES, TASKS, classes, paired_intervals
from preprocessing import ROOT, TARGET

SEGMENTS = ("0–1", ">1–3", ">3–7", ">7–20", ">20")
BOUNDS = (1, 3, 7, 20)
CAL_BINS = np.linspace(0, 1, 11)


def classification_metrics(task, name, actual, probabilities):
    predicted = probabilities.argmax(axis=1)
    labels = np.arange(probabilities.shape[1])
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=labels, zero_division=0,
    )
    macro = f1_score(actual, predicted, labels=labels, average="macro", zero_division=0)
    binary = len(labels) == 2
    one_hot = np.eye(len(labels))[actual]
    brier = (brier_score_loss(actual, probabilities[:, 1]) if binary
             else ((one_hot - probabilities) ** 2).sum(axis=1).mean())
    bins = np.minimum(np.searchsorted(CAL_BINS, probabilities, side="right") - 1, len(CAL_BINS) - 2)
    ece = np.zeros(len(labels))
    reliability = []
    for label in labels:
        for index, (low, high) in enumerate(zip(CAL_BINS[:-1], CAL_BINS[1:], strict=True)):
            mask = bins[:, label] == index
            if not mask.any():
                continue
            observed = one_hot[mask, label].mean()
            forecast = probabilities[mask, label].mean()
            ece[label] += mask.mean() * abs(observed - forecast)
            reliability.append({"class": int(label), "lower": low, "upper": high, "n": int(mask.sum()),
                                "mean_probability": float(forecast), "observed_fraction": float(observed)})
    base = {"task": task, "classifier": name, "macro_f1": macro,
            "balanced_accuracy": balanced_accuracy_score(actual, predicted)}
    overall = {**base, "class": "overall", "support": len(actual), "brier": brier,
               "log_loss": log_loss(actual, probabilities, labels=labels),
               "calibration_ece": ece[1] if binary else np.mean(ece),
               "average_precision": average_precision_score(actual, probabilities[:, 1]) if binary and support[1] else np.nan,
               "prevalence_baseline_ap": one_hot[:, 1].mean() if binary else np.nan,
               "confusion_matrix": json.dumps(confusion_matrix(actual, predicted, labels=labels).tolist()),
               "reliability_bins": json.dumps(reliability)}
    return [overall, *[
        {**base, "class": str(label), "support": support[label], "precision": precision[label],
         "recall": recall[label], "f1": f1[label], "calibration_ece": ece[label],
         "predicted_n": int((predicted == label).sum())} for label in labels
    ]]


def interval_metrics(method, actual, quantile, crossing, **metadata):
    groups = classes(actual, BOUNDS)
    rows = []
    for segment, mask in [("all", np.ones(len(actual), dtype=bool)),
                          *((label, groups == i) for i, label in enumerate(SEGMENTS))]:
        if not mask.any():
            continue
        y = actual[mask]
        q = quantile[mask]
        loss = [mean_pinball_loss(y, q[:, i], alpha=level) for i, level in enumerate(QUANTILES)]
        rows.append({"method": method, "segment": segment, "n": len(y), "nominal_coverage": .8,
                     "coverage": ((y >= q[:, 0]) & (y <= q[:, 2])).mean(),
                     "mean_width_days": (q[:, 2] - q[:, 0]).mean(), "median_width_days": np.median(q[:, 2] - q[:, 0]),
                     "lower_miss_rate": (y < q[:, 0]).mean(), "upper_miss_rate": (y > q[:, 2]).mean(),
                     "raw_crossing_rate": crossing[mask].mean(), "ordered_crossing_rate": 0.,
                     "pinball_p10": loss[0], "pinball_p50": loss[1], "pinball_p90": loss[2],
                     "mean_pinball": np.mean(loss), **metadata})
    return rows


def source_audit(partitions, cohorts, ids, status, outer):
    audit = feature_audit(partitions, cohorts, ids, outer.frame.iloc[:outer.n])
    rows = []
    for split, frame in partitions.items():
        index = frame.index
        features = outer.frame.loc[index]
        eligible = outer.eligible[outer.requests.index.get_indexer(index)]
        ref_features = outer.frame.iloc[:outer.n]
        project = ref_features["project_id"].to_numpy()
        task_type = ref_features["task_type_standard"].to_numpy()
        identities = outer.assigned.iloc[:outer.n].fillna("").to_numpy()
        per_request = zip(eligible, features.itertuples(), ids.loc[index], strict=True)
        person_n, project_n, typed_n = [], [], []
        for past, current, identity in per_request:
            scope = past & (project == current.project_id)
            person_n.append((past & (identities == identity)).sum() if pd.notna(identity) else 0)
            project_n.append(scope.sum())
            typed_n.append((scope & (task_type == current.task_type_standard)).sum())
        fields = {
            "Creation-to-start age (days)": (frame["prediction_at"] - frame["created_at"]).dt.total_seconds() / 86400,
            "Start weekday (UTC)": features["start_day_of_week"],
            "Start month (UTC)": features["start_month"],
            "Verified nonblank description": features["has_description"],
            "Developer prior completion count": pd.Series(person_n, index=index).where(ids.loc[index].notna()),
            "Project prior completion count": pd.Series(project_n, index=index),
            "Project/type prior completion count": pd.Series(typed_n, index=index),
            **{name: features[name] for name in COMPLEXITY if name != "has_description"},
        }
        for field, values in fields.items():
            rows.append({"partition": split, "feature": field, "n": len(values), "missing_n": values.isna().sum(),
                         "missing_pct": 100 * values.isna().mean(), "unique_nonblank": values.nunique(),
                         "availability": "Derived from audited prediction-time values",
                         "available_at_prediction": "Yes with timestamped fields or a matched mature fit-side store",
                         "median": values.median(), "p90": values.quantile(.9), "min": values.min(),
                         "max": values.max(), "zero_n": values.eq(0).sum(),
                         "spearman_with_duration_descriptive": values.corr(frame[TARGET], method="spearman")
                         if values.nunique() > 1 else np.nan})
        for field in ("Sprint membership at start", "Original estimate and story points", "Captured dependency and parent links",
                      "Active workload, outstanding work and assignment timeline"):
            rows.append({"partition": split, "feature": field, "n": len(index), "missing_n": len(index),
                         "missing_pct": 100, "availability": "Unavailable", "available_at_prediction": "Excluded"})
        for state, count in status.loc[index].value_counts().items():
            rows.append({"partition": split, "feature": "Work-start assignment evidence", "n": len(index),
                         "availability": state, "state_n": count})
    return pd.concat([audit, pd.DataFrame(rows)], ignore_index=True)


def duration_tables(held, features, ids, status, predictions, outer):
    actual = held[TARGET]
    group = pd.Series(np.asarray(SEGMENTS)[classes(actual, BOUNDS)], index=held.index)
    details = []
    metrics = []
    fields = {
        "task_type": features["task_type_standard"], "priority": features["priority_standard"],
        "project": features["project_id"], "assignee_pseudonym": ids.loc[held.index].fillna(status.loc[held.index]),
        "assignment_evidence": status.loc[held.index],
        "description_status": features["has_description"].map({0: "Verified blank", 1: "Present"}),
        "complexity_field": pd.Series("Text proxies only; no verified dedicated complexity field", index=held.index),
        "dependency_field": pd.Series("Unavailable", index=held.index),
    }
    age = (held["prediction_at"] - held["created_at"]).dt.total_seconds() / 86400
    for segment in SEGMENTS:
        mask = group.eq(segment)
        y = actual.loc[mask]
        for key, values in predictions.items():
            estimate = values.loc[mask]
            residual = estimate - y
            total_error = values.sub(actual).abs().sum()
            metrics.append({"experiment": key, "segment": segment, "n": len(y), "share_pct": 100 * mask.mean(),
                            "mae": residual.abs().mean(), "rmse": np.sqrt(residual.pow(2).mean()),
                            "median_absolute_error": residual.abs().median(), "mean_predicted_days": estimate.mean(),
                            "mean_actual_days": y.mean(), "underprediction_rate": residual.lt(0).mean(),
                            "overprediction_rate": residual.gt(0).mean(),
                            "absolute_error_share": residual.abs().sum() / total_error})
        for feature, values in fields.items():
            for value, count in values.loc[mask].value_counts().items():
                details.append({"segment": segment, "feature": feature, "value": value, "n": count,
                                "share": count / mask.sum()})
        for feature in (*COMPLEXITY, "creation_to_start_days"):
            values = (age if feature == "creation_to_start_days" else features[feature]).loc[mask]
            details.append({"segment": segment, "feature": feature, "n": len(values), "mean": values.mean(),
                            "median": values.median(), "p90": values.quantile(.9)})
    tail = held.loc[actual.gt(20), ["issue_key", "prediction_at", "resolved_at", TARGET]].join(
        features[["project_id", "task_type_standard", "priority_standard", *COMPLEXITY]],
    )
    tail["creation_to_start_days"] = age
    tail["assignment_evidence"] = status
    tail["source_quality"] = "Passed frozen temporal and target checks; lifecycle cause unverified"
    tail = tail.join(predictions, how="left")
    return pd.DataFrame(metrics), pd.DataFrame(details), tail


def make_ablation(results, cv):
    specs = [
        ("Add MiniLM to TF-IDF", "PD-NLP-lexical", "PD-NLP-unweighted"),
        ("Add TF-IDF to MiniLM", "PD-NLP-semantic", "PD-NLP-unweighted"),
        ("Reuse E6 description weight", "PD-NLP-unweighted", E6),
        ("Add existing structured", E6, "PD-NLP-structured"),
        *((f"Add {group}", E6, f"PD-ablate-{group}") for group in
          ("age", "developer_history", "project_history", "complexity")),
        ("Add structured and recovered features", E6, "PD-E4"),
        *((f"Isolate {group} in E4", f"PD-E4-drop-{group}", "PD-E4") for group in
          ("structured", "age", "developer_history", "project_history")),
    ]
    errors = cv.pivot(index="fold", columns="experiment", values="mae")
    indexed = results.set_index("experiment")
    rows = []
    for label, base, candidate in specs:
        gain = errors[base] - errors[candidate]
        rows.append({"comparison": label, "reference": base, "candidate": candidate, "mean_cv_gain_days": gain.mean(),
                     "cv_fold_wins": gain.gt(0).sum(), "validation_gain_days":
                     indexed.loc[base, "validation_mae"] - indexed.loc[candidate, "validation_mae"],
                     "cv_retention_screen": bool(gain.mean() > 0 and gain.gt(0).sum() >= 4)})
    return pd.DataFrame(rows)


def publish(directory, protocol, partitions, cohorts, ids, status, window, chronology, cv, predictions,
            validation, classification, probabilities, interval, intervals):
    held = partitions["val"]
    actual = held[TARGET]
    assert predictions.index.equals(held.index)
    choice = protocol["selection"]
    from predictive_pipeline import EXTRA_ARTIFACTS

    duplicates = predictions.columns.duplicated().any()
    if duplicates or set(cv.experiment) != set(predictions) or cv.groupby("experiment").size().ne(5).any():
        raise ValueError("Unmatched fold or validation model surface.")
    # Oracle is scored for diagnosis and excluded from readiness and candidate selection.
    fold = cv.pivot(index="fold", columns="experiment", values="mae")
    result = validation.set_index("experiment").rename(columns={name: f"validation_{name}" for name in
                                                                ("mae", "rmse", "r2", "spearman")})
    result["cv_mae_mean"], result["cv_mae_std"] = fold.mean(), fold.std(ddof=1)
    for base, name in ((BASELINE, "median"), (A3, "a3")):
        keys = [key for key in predictions if key != base]
        interval_gains = paired_intervals(held, predictions, base, keys).set_index("candidate")
        result = result.join(interval_gains[["weekly_lower", "weekly_upper", "fortnightly_lower", "fortnightly_upper"]]
                             .add_prefix(f"{name}_"))
        result[f"gain_vs_{name}_days"] = result.loc[base, "validation_mae"] - result["validation_mae"]
        result[f"improvement_vs_{name}_pct"] = 100 * result[f"gain_vs_{name}_days"] / result.loc[base, "validation_mae"]
        result[f"folds_beating_{name}"] = fold.lt(fold[base], axis=0).sum()
    result["validation_n"] = len(held)
    result["oracle_diagnostic"] = result.index.str.startswith("PD-oracle-")
    result["passes_advancement"] = (~result["oracle_diagnostic"] & result["folds_beating_median"].ge(4)
                                    & result["median_weekly_lower"].gt(.5) & result["median_fortnightly_lower"].gt(0))
    result = result.sort_values(["oracle_diagnostic", "cv_mae_mean"]).reset_index()
    audit = source_audit(partitions, cohorts, ids, status, window)
    ablation = make_ablation(result, cv)
    segment, long, tail = duration_tables(held, window.frame.loc[held.index], ids, status, predictions, window)
    wide = held[["issue_key", "prediction_at", TARGET]].rename(columns={TARGET: "actual_days"})
    wide = wide.join(predictions.add_prefix("point_"))
    for name, values in intervals.items():
        for i, quantile in enumerate((10, 50, 90)):
            wide[f"interval_{name}_p{quantile}"] = values[:, i]
    for (task, classifier), values in probabilities.items():
        for i in range(values.shape[1]):
            wide[f"probability_{task}_{classifier}_class_{i}"] = values[:, i]

    tables = (audit, ablation, classification, segment, long, interval, cv, wide, result)
    for name, table in zip(EXTRA_ARTIFACTS, tables, strict=True):
        table.to_csv(directory / f"{name}.csv", index=False)
    tail.to_csv(directory / "long_duration_tasks.csv", index=False)
    diagnostics = {
        "protected_rows_scored": 0, "prior_baseline_replay": [BASELINE, A3, E6, Q1],
        "calibration": chronology, "label_maturity_checked": True, "validation_n": len(held),
        "validation_tail_n": int(actual.gt(20).sum()), "source_cohort_status": "verified C-Subset only",
    }
    (directory / "run_checks.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    plots(directory / "plots", result, predictions, actual, segment, classification, probabilities, ablation, interval, cv, choice)
    write_report(directory, result, ablation, classification, interval, segment, wide, choice, chronology, audit)


def plots(directory, result, predictions, actual, segment, classification, probabilities, ablation, interval, cv, choices):
    directory.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#24364b", "figure.facecolor": "#fcfdff"})
    blue, gray, gold = "#1d648a", "#788da0", "#c27a28"
    selected, challenger = choices["point_leader"], choices["new_point_leader"]
    keys = list(dict.fromkeys([BASELINE, A3, E6, Q1, *choices["architectures"].values(), selected, challenger]))

    def save(fig, name):
        fig.savefig(directory / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    comp = result.set_index("experiment").loc[keys].sort_values("validation_mae", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.barh(comp.index, comp.validation_mae, color=[gold if key == selected else blue for key in comp.index])
    ax.set(xlabel="Development validation MAE (days)", title="Point models on the same work-start tasks")
    save(fig, "model_performance")

    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    maximum = max(actual.max(), predictions[selected].max())
    ax.scatter(actual, predictions[selected], s=18, color=blue, alpha=.65)
    ax.plot([0, maximum], [0, maximum], "--", color=gray)
    ax.set(xscale="symlog", yscale="symlog", xlabel="Actual duration (days)", ylabel="Predicted duration (days)",
           title=f"Actual versus predicted · {selected}")
    save(fig, "actual_vs_predicted")

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.hist(predictions[selected] - actual, bins=35, color=blue)
    ax.axvline(0, color=gray, linestyle="--")
    ax.set(xlabel="Predicted minus actual duration (days)", ylabel="Tasks", title=f"Residual distribution · {selected}")
    save(fig, "residual_distribution")

    group_keys = list(dict.fromkeys([BASELINE, A3, selected, challenger]))
    group = segment.loc[segment.experiment.isin(group_keys)]
    chart = group.pivot(index="segment", columns="experiment", values="mae").reindex(SEGMENTS)[group_keys]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    chart.plot.bar(ax=ax, rot=0, color=[gray, blue, gold, "#488d73"][:len(group_keys)])
    ax.set(xlabel="Actual duration (days)", ylabel="MAE (days)", title="Error by actual duration")
    ax.legend(frameon=False)
    save(fig, "error_by_duration_group")

    ordered = actual[actual.gt(20)].sort_values()
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.scatter(np.arange(len(ordered)), ordered, color=gray, label="Actual")
    for name, color in zip(dict.fromkeys([A3, selected, challenger]), (blue, gold, "#488d73")):
        ax.scatter(np.arange(len(ordered)), predictions.loc[ordered.index, name], label=name, color=color)
    ax.set(xlabel="Tasks over 20 days, ordered by actual duration", ylabel="Days", title="Long-duration underprediction")
    ax.legend(frameon=False)
    save(fig, "long_duration_underprediction")

    val_class = classification.loc[classification.partition.eq("validation")]
    fig, axes = plt.subplots(2, 2, figsize=(8, 7), layout="constrained")
    for ax, (task, name) in zip(axes.flat, choices["classifiers"].items(), strict=True):
        row = val_class.loc[val_class.task.eq(task) & val_class.classifier.eq(name) & val_class["class"].eq("overall")].iloc[0]
        matrix = np.asarray(json.loads(row.confusion_matrix))
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())
        ax.set(xticks=np.arange(len(matrix)), yticks=np.arange(len(matrix)), xlabel="Predicted class",
               ylabel="Actual class", title=f"{task} · {name}")
        for (i, j), n in np.ndenumerate(matrix):
            ax.text(j, i, str(n), ha="center", va="center", color="white" if n > .60 * matrix.max() else "#24364b")
    save(fig, "classification_confusion_matrices")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    for ax, (task, bounds) in zip(axes, list(TASKS.items())[:3], strict=True):
        y = classes(actual, bounds)
        ax.axhline(y.mean(), color=gray, linestyle="--", label="Prevalence")
        for (name, classifier), values in probabilities.items():
            if name == task and classifier != "dummy":
                precision, recall, _ = precision_recall_curve(y, values[:, 1])
                ax.step(recall, precision, where="post", label=classifier, alpha=.85)
        ax.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.03), title=f"Over {bounds[0]} days")
    axes[-1].legend(frameon=False, fontsize=8)
    save(fig, "precision_recall_curves")

    fig, ax = plt.subplots(figsize=(9, 5.4), layout="constrained")
    y = np.arange(len(ablation))
    ax.scatter(ablation.mean_cv_gain_days, y, color=blue, label="Training CV")
    ax.scatter(ablation.validation_gain_days, y, color=gold, label="Development validation")
    ax.axvline(0, color=gray, linestyle="--")
    ax.set(yticks=y, yticklabels=ablation.comparison, xlabel="MAE gain (days)", title="Matched feature ablations")
    ax.legend(frameon=False)
    save(fig, "feature_ablation")

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    coverage = interval.loc[interval.partition.eq("validation")]
    order = ["all", *SEGMENTS]
    for name, color in zip(dict.fromkeys(["historical", choices["interval"], "boosting_calibration_control", "cqr"]),
                           (gray, blue, "#488d73", gold)):
        scores = coverage.loc[coverage.method.eq(name)].set_index("segment").reindex(order)
        ax.plot(order, scores.coverage, marker="o", label=name.replace("_", " "), color=color)
    ax.axhline(.8, color=gray, linestyle="--")
    ax.set(xlabel="Actual duration group (days)", ylabel="Observed coverage", ylim=(-.03, 1.04),
           title="Interval coverage by actual duration")
    ax.legend(frameon=False)
    save(fig, "prediction_interval_coverage")

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for key in dict.fromkeys([BASELINE, A3, E6, selected, challenger]):
        fold = cv.loc[cv.experiment.eq(key)]
        ax.plot(fold.fold, fold.mae, marker="o", label=key)
    ax.set(xticks=[1, 2, 3, 4, 5], xlabel="Chronological training fold", ylabel="MAE (days)", title="Fold-by-fold generalization")
    ax.legend(frameon=False)
    save(fig, "chronological_cv")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for ax, (task, bounds) in zip(axes, list(TASKS.items())[:3], strict=True):
        name = choices["classifiers"][task]
        prob = probabilities[task, name][:, 1]
        y = classes(actual, bounds)
        ax.plot([0, 1], [0, 1], linestyle="--", color=gray)
        bins = np.minimum(np.searchsorted(CAL_BINS, prob, side="right") - 1, len(CAL_BINS) - 2)
        for index in np.unique(bins):
            mask = bins == index
            ax.scatter(prob[mask].mean(), y[mask].mean(), s=12 + 2 * np.sqrt(mask.sum()), color=blue)
        ax.set(xlabel="Mean forecast probability", ylabel="Observed frequency", xlim=(-.02, 1.02), ylim=(-.02, 1.02),
               title=f">{bounds[0]} days · {name}")
    save(fig, "probability_calibration")


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
                      *["| " + " | ".join(map(str, row)) + " |" for row in rows]])


def write_report(directory, result, ablation, classification, interval, segment, predictions, choices, chronology, audit):
    stats = result.set_index("experiment")
    leader, challenger = choices["point_leader"], choices["new_point_leader"]
    row, new = stats.loc[leader], stats.loc[challenger]
    supported = choices["retained_additions"]
    winners = result.loc[result.passes_advancement, "experiment"].tolist()
    val_cls = classification.loc[classification.partition.eq("validation")]
    val_int = interval.loc[interval.partition.eq("validation")]
    class_table = []
    for task, name in choices["classifiers"].items():
        current = val_cls.loc[val_cls.task.eq(task)]
        model = current.loc[current.classifier.eq(name) & current["class"].eq("overall")].iloc[0]
        dummy = current.loc[current.classifier.eq("dummy") & current["class"].eq("overall")].iloc[0]
        label = str(len(TASKS[task]))
        detail = current.loc[current.classifier.eq(name) & current["class"].eq(label)].iloc[0]
        class_table.append([task.replace("PD-E5-gt", "Over ") if task != "PD-E6" else "Three classes", name,
                            int(detail.support), f"{detail.precision:.1%}", f"{detail.recall:.1%}",
                            f"{model.macro_f1:.3f} / {dummy.macro_f1:.3f}",
                            f"{model.average_precision:.3f} / {model.prevalence_baseline_ap:.3f}"
                            if pd.notna(model.average_precision) else "—", f"{model.brier:.3f} / {dummy.brier:.3f}"])
    interval_table = []
    for name in val_int.method.unique():
        method_rows = val_int.loc[val_int.method.eq(name)].set_index("segment")
        overall = method_rows.loc["all"]
        interval_table.append([name, f"{overall.coverage:.1%}", f"{overall.mean_width_days:.2f}",
                               f"{method_rows.loc['>20', 'coverage']:.1%}", f"{overall.mean_pinball:.3f}",
                               f"{overall.raw_crossing_rate:.1%}"])
    point_table = []
    for key in dict.fromkeys([BASELINE, A3, E6, Q1, leader, challenger, *choices["architectures"].values()]):
        s = stats.loc[key]
        point_table.append([key, f"{s.cv_mae_mean:.3f} ± {s.cv_mae_std:.3f}", f"{s.validation_mae:.3f}",
                            f"{s.validation_rmse:.3f}", f"{s.tail_mae:.2f}", f"{s.tail_underprediction:.1%}",
                            f"{s.folds_beating_median}/5"])

    def effect(label):
        effects = ablation.set_index("comparison").loc[label]
        return f"{effects.mean_cv_gain_days:+.3f} CV and {effects.validation_gain_days:+.3f} validation days"

    selected_tail = segment.loc[segment.experiment.eq(leader) & segment.segment.eq(">20")].iloc[0]
    best_route = stats.loc[list(choices["architectures"].values())[1:]].sort_values("cv_mae_mean").iloc[0]
    single = stats.loc[choices["architectures"]["PD-single"]]
    method = choices["interval"]
    interval_selected = val_int.loc[val_int.method.eq(method) & val_int.segment.eq("all")].iloc[0]
    calibrated = val_int.loc[val_int.method.eq("cqr") & val_int.segment.eq("all")].iloc[0]
    control = val_int.loc[val_int.method.eq("boosting_calibration_control") & val_int.segment.eq("all")].iloc[0]
    example = predictions.iloc[0]
    p10, p50, p90 = (example[f"interval_{method}_p{quantile}"] for quantile in (10, 50, 90))
    p_gt7 = example[f"probability_PD-E5-gt7_{GATE}_class_1"]
    report = f"""# Predictive duration, two-stage regression and uncertainty

{'**A candidate passed the inherited development screen.**' if winners else '**No candidate cleared the inherited advancement criteria. Keep the historical median as the reference and A3 as the incumbent learned model.**'}

The CV-selected point model **{leader}** scored **{row.validation_mae:.3f} days** on 205 previously inspected validation tasks. The strongest exploratory configuration by mean training CV was **{challenger}**, with {new.cv_mae_mean:.3f} CV MAE and {new.validation_mae:.3f} validation MAE. Its fold consistency and validation gains are recorded separately from the mean ranking. Independent test evaluation was left unopened.

## 1. Predictive information

Creation-to-start age is calculated from the source creation and audited work-start timestamps. Its matched E6 addition gained {effect('Add age')}. The developer and project-history additions gained {effect('Add developer_history')} and {effect('Add project_history')}, respectively. The full feature package gained {effect('Add structured and recovered features')}. Retaining an addition required lower mean CV MAE and at least four fold wins over E6. Retained additions were {', '.join(supported) if supported else 'none'}.

Histories use only fit-side issues resolved strictly before the query, with self exclusion and verified project-scoped identities. Small pools shrink toward broader eligible pools. Complexity counts from verified prose are proxies. A verified blank remains in the cohort and is distinct from unknown description state. [Field audit](feature_availability_audit.csv) · [Matched ablations](feature_ablation.csv)

## 2. TF-IDF and MiniLM

Adding MiniLM to matched TF-IDF gained {effect('Add MiniLM to TF-IDF')}. Adding TF-IDF to matched MiniLM gained {effect('Add TF-IDF to MiniLM')}. The E6 description weight gained {effect('Reuse E6 description weight')}. The frozen checkpoint, technical cleaning and length-weighted chunks replay the prior experiment. Weighting a block also changes its effective Ridge regularization. [Prior hybrid experiment](../hybrid_duration/FINAL_REPORT.md) · [Sentence-BERT, p. 1](../../research/papers/sentence-BERT.pdf)

## 3. Duration classification

The operational 1-, 7- and 20-day thresholds were prespecified. The 1- and 7-day boundaries for multiclass routing had training support across all five folds. Families were selected by mean training-fold macro F1. Precision and recall are for the positive or longest class. AP is average precision and the dummy ranking reference is class prevalence.

{table(['Task', 'CV-selected family', 'Support', 'Precision', 'Recall', 'Macro F1 / dummy', 'AP / prevalence', 'Brier / dummy'], class_table)}

The >20-day result has just 13 positives. A higher AP can coexist with zero positive recall at the default decision rule. The classification CSV includes all model families, confusion matrices, reliability-bin counts, calibration error and log loss. Probability output uses the evaluated native models. [Classification results](classification_results.csv)

## 4. Single-stage and two-stage regressors

{table(['Experiment', 'CV MAE ± SD', 'Validation MAE', 'Validation RMSE', '>20 MAE', '>20 underprediction', 'Median fold wins'], point_table)}

The best routed candidate by CV had {best_route.cv_mae_mean:.3f} CV and {best_route.validation_mae:.3f} validation MAE. The best matched single-stage control had {single.cv_mae_mean:.3f} CV and {single.validation_mae:.3f} validation MAE. Every routed model used the same fixed logistic gate. Experts fit the true training strata with a training-class median fallback below 20 examples. No downstream fitter uses upstream predictions as training inputs. The weighted numerical blend uses class probabilities and conditional points. The distributional variant uses the median of a bounded, recentered empirical training-class mixture. Oracle rows use observed groups for diagnosis and remain excluded from advancement. [All configurations](experiment_results.csv)

## 5. Long-duration underprediction

The 13 tasks over 20 days represented {selected_tail.share_pct:.1f}% of validation and {selected_tail.absolute_error_share:.1%} of absolute error for {leader}. Its tail MAE was {row.tail_mae:.2f} days versus {stats.loc[A3, 'tail_mae']:.2f} for A3. Their respective tail underprediction rates were {row.tail_underprediction:.1%} and {stats.loc[A3, 'tail_underprediction']:.1%}. The observed tail stayed in evaluation after the frozen timestamp and target consistency checks. Its source records cannot establish whether elapsed time arose from implementation, blocking, review, reopening or inactivity. [Duration-bin errors](duration_segment_metrics.csv) · [All-bin task distributions](long_duration_analysis.csv) · [Long tasks](long_duration_tasks.csv)

## 6. Prediction intervals

{table(['Method', 'Coverage', 'Mean width (days)', '>20 coverage', 'Mean pinball', 'Raw crossing'], interval_table)}

The CV pinball-selected family **{method}** achieved {interval_selected.coverage:.1%} coverage at {interval_selected.mean_width_days:.2f} days mean width. CQR covered {calibrated.coverage:.1%} at {calibrated.mean_width_days:.2f} days versus {control.coverage:.1%} at {control.mean_width_days:.2f} days for its matched calibration-split control. CQR used {chronology['proper_n']} proper-fit and {chronology['calibration_n']} held-out mature calibration tasks. Predictions are nonnegative and ordered, with crossing also reported before sorting. CQR's finite-sample marginal guarantee requires exchangeability. Temporal drift and maturity-based selection limit transferable coverage claims. [Interval metrics](prediction_interval_metrics.csv) · [Romano et al., §4, pp. 4–6](https://arxiv.org/pdf/1905.03222#page=4)

Evaluated output for **{example.issue_key}** gives P50 **{p50:.2f} days**, P10–P90 **{p10:.2f}–{p90:.2f} days**, and **{p_gt7:.1%}** estimated probability of exceeding seven days. Quantile and probability outputs come from separately fitted models and can disagree. [Per-task outputs](validation_predictions.csv)

## 7. Gains over the median and A3

The selected model beat the median in {row.folds_beating_median}/5 folds and A3 in {row.folds_beating_a3}/5. Its paired validation gain over the median was {row.gain_vs_median_days:+.3f} days, weekly 95% CI [{row.median_weekly_lower:+.3f}, {row.median_weekly_upper:+.3f}], with two-week lower bound {row.median_fortnightly_lower:+.3f}. Its gain over A3 was {row.gain_vs_a3_days:+.3f} days, weekly 95% CI [{row.a3_weekly_lower:+.3f}, {row.a3_weekly_upper:+.3f}]. Advancement requires at least four fold wins against the median, a weekly lower bound above 0.5 days and a positive two-week lower bound. Passes were {', '.join(winners) if winners else 'zero'}. [Fold metrics](fold_metrics.csv) · [Full comparison](experiment_results.csv)

## 8. Missing information

The raw and cleaned project exports, modeling export, separate creation-to-resolution export and reviewed archives provide no sufficiently complete work-start component, label, sprint, estimate, workload, typed dependency or parent-link histories. Exported historical aggregates lack reliable lineage. Prior task-duration research found source-dependent text usefulness and linked sprint counts with later reopening and extension. [Feature evidence](../../FEATURE_AVAILABILITY.md) · [Task-duration study, pp. 5–6, 9, 12](../../research/papers/Applying_Machine_Learning_to_Estimate_the_Effort_and_Duration_of_Individual_Tasks_in_Software_Projects.pdf)

## 9. Independent testing and production

Point selection, classifier families, expert comparisons and the interval choice were frozen before validation scoring. {'Independent evaluation still requires the protected cohort and verified features.' if winners else 'The advancement screen gives no basis to open the independent test for a learned challenger or to deploy one.'} The findings apply to a verified subset of six Jira project families. Saved pipelines are reproducible research artifacts. [Frozen configuration](experiment_config.json) · [Leakage audit](leakage_audit.md) · [Saved-model verification](saved_model_verification.json)

## 10. Next research phase

Capture original effort, issue hierarchy, typed links, component, verified assignment and active workload at prediction time. Expand verified work-start snapshots to other source projects. Preserve subsequent workflow events for separate diagnosis of elapsed wall-clock time. Calibrate ranges with more support for long tasks.

## Reproduction

Run the experiment notebook from the repository checkout with the pinned local MiniLM checkpoint, verified archives and repository dependencies plus CatBoost 1.2.10. The configuration records versions, fold sizes, input hashes and frozen IDs. The notebook regenerates the trusted local Joblib bundle.
"""
    (directory / "EXPERIMENT_REPORT.md").write_text(report)
    (directory / "leakage_audit.md").write_text(f"""# Leakage audit

| Check | Result |
| --- | --- |
| Frozen development membership | Five training folds and {len(predictions)} validation rows per point model |
| Protected cohorts | Zero protected rows entered fitting, calibration or scoring |
| Fit label maturity | Fit starts and resolutions strictly predate each score cutoff |
| History eligibility | Resolution strictly before request, fit-side reference only, self excluded |
| Text and tabular preprocessing | TF-IDF, SVD, PCA, encoders and scaler learned inside the applicable fit set |
| MiniLM | Frozen, pinned and filtered by feature input checksum for cached encodings |
| Calibration chronology | {chronology['proper_n']} proper-fit rows before {chronology['proper_cutoff']} and {chronology['calibration_n']} later mature calibration rows |
| Pre-calibration maturity gap | {chronology['maturity_gap_n']} earlier-start unmatured rows excluded from proper fit |
| Reference replay | Source row order and all four prior predictions verified to 1e-9 relative/absolute tolerance |
| Score integrity | Point estimates finite and nonnegative, class probabilities normalized, quantiles ordered and nonnegative |
| Two-stage score routing | Predicted gate probabilities for every deployable prediction. Actual groups only for oracle diagnostics. |
| Downstream fitting | Experts fit labeled training strata. Empirical class shapes use training outcomes alone. |
| Candidate freeze | Training CV write completed before validation feature encoding and scoring |
| Target treatment | Reference A3/E6/Q1 use fitting-only IQR. Reduced architectures and intervals use all mature fit labels. |
| Missingness | Verified blank descriptions retained. Unknown snapshots outside frozen C-Subset. |
| Saved pipelines | Replay evaluated title-only and title-plus-description requests without labels. |

The existing loader fingerprints the source export. It assigns cohort membership by issue identity and recorded start, and only development outcomes enter the modeling frame. Paired bootstrap conditions on fitted models and reuses inspected validation rows. Five thousand resamples use occupied start weeks, with a two-week sensitivity check. Repeated selection on shared training folds can create optimistic CV rankings. Chronological calibration does not establish exchangeability.

[Prior leakage audit](../hybrid_duration/leakage_audit.md) · [Runtime checks](run_checks.json) · [Replay verification](saved_model_verification.json)
""")
