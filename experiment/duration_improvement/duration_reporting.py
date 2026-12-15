"""Export matched metrics, plots, and an evidence-based experiment report."""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/duration-improvement-matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from development_experiment import SEED
from preprocessing import TARGET

DURATION_GROUPS = ["0–1", ">1–3", ">3–7", ">7–14", ">14–20", ">20"]


def segments(rows, window, predictions, baseline):
    actual = rows[TARGET]
    groups = {
        "Duration (days)": pd.cut(actual, [-np.inf, 1, 3, 7, 14, 20, np.inf], labels=DURATION_GROUPS),
        "Task type": window.features.loc[rows.index, "task_type_standard"],
        "Priority": window.features.loc[rows.index, "priority_standard"],
        "Assignee history": pd.Series(np.select(
            [window.assignee_counts[-len(rows):] > 0, window.has_verified_assignee[-len(rows):]],
            ["Prior verified match", "Verified identity without prior match"], default="Identity unavailable"), index=rows.index),
        "Description": window.features.loc[rows.index, "description_missing"].map(
            {0: "With description", 1: "Title only"}),
    }
    output = []
    for dimension, labels in groups.items():
        values = DURATION_GROUPS if dimension == "Duration (days)" else sorted(labels.unique())
        for label in values:
            selected = labels.eq(label)
            observed = actual[selected]
            predicted = predictions.loc[selected]
            residuals = predicted.sub(observed, axis=0)
            baseline_mae = residuals[baseline].abs().mean()
            for candidate in predicted:
                error = residuals[candidate]
                mae = error.abs().mean()
                output.append({
                    "dimension": dimension, "group": label, "n": len(observed), "candidate": candidate,
                    "mae": mae, "rmse": np.sqrt((error ** 2).mean()), "actual_mean": observed.mean(),
                    "predicted_mean": predicted[candidate].mean(),
                    "overprediction_rate": error.gt(0).mean(), "underprediction_rate": error.lt(0).mean(),
                    "median_baseline_mae": baseline_mae, "gain_vs_median_days": baseline_mae - mae,
                })
    return pd.DataFrame(output)


def matched_comparisons(results, protocol):
    by_key = results.set_index("candidate")
    pairs = []

    def match(kind, name, reference, candidate):
        anchor, comparison = by_key.loc[reference], by_key.loc[candidate]
        pairs.append({
            "comparison": kind, "change": name, "reference": reference, "candidate": candidate,
            "cv_gain_days": anchor["cv_mae_mean"] - comparison["cv_mae_mean"],
            "validation_gain_days": anchor["validation_mae"] - comparison["validation_mae"],
        })

    baseline = results[results["regime"].eq("all")]
    for row in baseline.itertuples():
        match("Training IQR", row.candidate, row.candidate, row.candidate.replace(" | all | ", " | iqr | "))
    for row in results.loc[results["target"].eq("log1p")].itertuples():
        match("Target transform", row.candidate, row.candidate.replace(" | log1p", " | raw"), row.candidate)
    absolute_trees = results.loc[results["experiment"].isin(["E6", "E7", "E8"]) &
                                 results["loss"].eq("absolute") & results["target"].eq("raw")]
    for row in absolute_trees.itertuples():
        match("Absolute loss", row.candidate, row.candidate.replace(" absolute depth=", " squared depth="),
              row.candidate)
    match("Loss family", "Title Ridge → title quantile", "B2 Ridge title | all | raw",
          "E5 Quantile title alpha=0.01 | all | raw")
    match("Loss family", "Full-text Ridge → full-text quantile", "B2 Ridge both | all | raw",
          "E5 Quantile both alpha=0.01 | all | raw")

    tree, text, complete = (protocol[name] for name in ("tree", "text", "all_features"))

    def key(experiment, label):
        return f"{experiment} {label} | all | raw"

    category = key("E9C", "Category history")
    history = key("E9", "Category + assignee history")
    counts = key("E10C", "Text counts and missingness")
    similar = key("E11", "History + similarity")
    variants = [
        ("Category history", tree, category),
        ("Assignee history", category, history),
        ("Text counts and missingness", tree, counts),
        ("TF-IDF beyond text counts", counts, key("E10", "Text counts + TF-IDF")),
        ("MiniLM beyond text counts", counts, key("E10", "Text counts + MiniLM")),
        ("Hybrid beyond text counts", counts, key("E10", "Text counts + hybrid")),
        ("Similarity beyond structured inputs", tree, key("E11S", "Similarity")),
        ("Similarity beyond history", history, similar),
        ("Text beyond history and similarity", similar, complete),
        ("History beyond text and similarity", key("E12H", "Text + similarity"), complete),
        ("Similarity beyond history and text", key("E12S", "History + text"), complete),
        ("History and similarity beyond text", text, complete),
    ]
    for name, reference, candidate in variants:
        match("Feature ablation", name, reference, candidate)
    return pd.DataFrame(pairs)


def block_importance(window, model, matrix, candidate, actual):
    from run_duration import predict_days

    rng = np.random.default_rng(SEED)
    reference = mean_absolute_error(actual, predict_days(model, matrix, candidate.target))
    cursor = 0
    output = []
    for block in candidate.blocks:
        width = window.blocks[block][0].shape[1] if block != "similarity" else 7
        columns = slice(cursor, cursor + width)
        changes = []
        for _ in range(25):
            shuffled = matrix.copy()
            shuffled[:, columns] = matrix[rng.permutation(len(matrix)), columns]
            changes.append(mean_absolute_error(actual, predict_days(model, shuffled, candidate.target)) - reference)
        output.append({"feature_group": block, "mean_mae_increase": np.mean(changes), "sd": np.std(changes, ddof=1)})
        cursor += width
    return pd.DataFrame(output)


def plots(directory, results, predictions, rows, windows, protocol, subgroup, contrasts, importance):
    directory.mkdir(exist_ok=True)
    plt.rcParams.update({"figure.dpi": 125, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .22, "axes.axisbelow": True})
    colors = ["#657481", "#176e9c", "#ce762f"]

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(directory / f"{name}.png", bbox_inches="tight")
        plt.close(fig)

    outer = windows["all"]
    targets = outer.target[:outer.n_fit]
    filtered = targets[windows["iqr"].fit_positions]
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0, np.log1p(targets.max()), 35)
    ax.hist(np.log1p(targets), bins=bins, alpha=.6, color=colors[0], label=f"All fits (n={len(targets)})")
    ax.hist(np.log1p(filtered), bins=bins, histtype="step", linewidth=2, color=colors[1],
            label=f"IQR fits (n={len(filtered)})")
    ax.set(xlabel="log(1 + elapsed days)", ylabel="Training tasks", title="Training durations and IQR filtering")
    ax.legend()
    save(fig, "target_distribution")

    # One CV-ranked configuration per experiment ID. The CSV retains every setting.
    leaders = results.drop_duplicates("experiment")
    for metric, label, file in [("cv_mae_mean", "Five-fold mean MAE (days)", "cross_validation_mae"),
                                ("validation_mae", "Validation MAE (days)", "validation_mae")]:
        fig, ax = plt.subplots(figsize=(10, 7))
        data = leaders.sort_values(metric, ascending=False)
        ax.barh(data["experiment"] + " " + data["variant"], data[metric], color=[
            colors[0] if experiment == "E0" else colors[1] for experiment in data["experiment"]],
            xerr=data["cv_mae_std"] if metric == "cv_mae_mean" else None,
            error_kw={"alpha": .5, "capsize": 2, "elinewidth": 1})
        ax.axvline(results.set_index("candidate").at[protocol["baseline"], metric], color="#333333", linestyle="--")
        ax.set(xlabel=label, title="Best training-CV configuration per experiment")
        save(fig, file)

    baseline, challenger = protocol["baseline"], protocol["cv_challengers"][0]
    chosen = [baseline, challenger]
    labels = ["Unfiltered median", f"CV challenger · {challenger}"]
    actual = rows[TARGET].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)
    limit = max(np.log1p(actual).max(), np.log1p(predictions[chosen].to_numpy()).max())
    for ax, key, label, color in zip(axes, chosen, labels, colors, strict=False):
        ax.scatter(np.log1p(actual), np.log1p(predictions[key]), s=16, color=color, alpha=.55)
        ax.plot([0, limit], [0, limit], linestyle="--", color="#333333", linewidth=1)
        ax.set(title=label, xlabel="log(1 + actual days)", ylabel="log(1 + predicted days)")
        ax.title.set_fontsize(9)
    save(fig, "actual_vs_predicted")

    fig, ax = plt.subplots(figsize=(8, 4))
    residuals = predictions[chosen].sub(actual, axis=0)
    span = np.linspace(residuals.to_numpy().min(), residuals.to_numpy().max(), 40)
    for key, label, color in zip(chosen, labels, colors, strict=False):
        ax.hist(residuals[key], bins=span, histtype="step", linewidth=1.7, label=label, color=color)
    ax.set(xlabel="Predicted minus actual (days)", ylabel="Validation tasks", title="Validation residual distribution")
    ax.legend(fontsize=8)
    save(fig, "residual_distribution")

    for dimension, filename in [("Duration (days)", "duration"), ("Task type", "task_type"), ("Priority", "priority")]:
        data = subgroup.loc[subgroup["dimension"].eq(dimension) & subgroup["candidate"].isin(chosen)]
        matrix = data.pivot(index="group", columns="candidate", values="mae")
        if dimension == "Duration (days)":
            matrix = matrix.reindex(DURATION_GROUPS)
        count = data.groupby("group")["n"].first()
        matrix.index = [f"{group} (n={count[group]})" for group in matrix.index]
        ax = matrix[chosen].rename(columns=dict(zip(chosen, labels))).plot.barh(figsize=(9, 5), color=colors[:2])
        ax.set(xlabel="MAE (days)", ylabel="", title=f"Validation error by {dimension.lower()}")
        ax.legend(fontsize=8)
        save(ax.figure, f"mae_by_{filename}")

    ablation = contrasts.loc[contrasts["comparison"].eq("Feature ablation")].set_index("change")
    ax = ablation[["cv_gain_days", "validation_gain_days"]].rename(
        columns={"cv_gain_days": "Training CV", "validation_gain_days": "Validation"}).plot.barh(
            figsize=(10, 7), color=colors[1:])
    ax.set(xlabel="MAE gain from added inputs (days)", ylabel="", title="Matched feature ablations")
    save(ax.figure, "feature_ablation")

    permutation = importance.sort_values("mean_mae_increase")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(permutation["feature_group"], permutation["mean_mae_increase"], color=colors[1],
            xerr=permutation["sd"], error_kw={"capsize": 3, "alpha": .5})
    ax.set(xlabel="Validation MAE increase after permutation (days)",
           title="E12 feature group permutation importance")
    save(fig, "feature_importance")


def write_outputs(directory, results, cv, predictions, rows, windows, protocol, intervals, fitted_tree):
    directory = Path(directory)
    group_metrics = segments(rows, windows["all"], predictions, protocol["baseline"])
    contrasts = matched_comparisons(results, protocol)
    importance = block_importance(windows["all"], *fitted_tree, rows[TARGET].to_numpy())
    files = {"experiment_results": results, "fold_metrics": cv, "segment_metrics": group_metrics,
             "matched_comparisons": contrasts, "paired_intervals": intervals, "feature_importance": importance}
    for name, frame in files.items():
        frame.to_csv(directory / f"{name}.csv", index=False)
    observed = rows[["issue_key", "prediction_at", TARGET]].join(predictions, validate="one_to_one")
    observed.to_csv(directory / "validation_predictions.csv", index=False)
    plots(directory / "plots", results, predictions, rows, windows, protocol, group_metrics, contrasts, importance)
    report = render_report(results, protocol, intervals, group_metrics, contrasts)
    (directory / "report.md").write_text(report)
    return results


def render_report(results, protocol, intervals, subgroup, contrasts):
    lookup = results.set_index("candidate")
    median = lookup.loc[protocol["baseline"]]
    selected_key = protocol["cv_selection"]
    leader_key = protocol["cv_challengers"][0]
    leader = lookup.loc[leader_key]
    interval = intervals.set_index("candidate").loc[leader_key]
    validation_best = results.loc[results["validation_mae"].idxmin(), "candidate"]
    practical = (
        selected_key != protocol["baseline"] and leader["folds_beating_median"] >= 4
        and interval["weekly_lower"] > .5 and interval["fortnightly_lower"] > 0
        and selected_key == leader_key
    )
    recommendation = (
        f"Advance **{leader_key.replace(' | ', ' / ')}** to a prospectively registered evaluation."
        if practical else "Retain the unfiltered training median as the reference estimator."
    )

    def markdown_label(value):
        return str(value).replace(" | ", " / ")

    def direction(frame):
        return (f"{int(frame['cv_gain_days'].gt(0).sum())}/{len(frame)} improved mean CV MAE and "
                f"{int(frame['validation_gain_days'].gt(0).sum())}/{len(frame)} improved validation MAE. "
                f"Median validation gain was {frame['validation_gain_days'].median():+.3f} days.")

    loss = contrasts.loc[contrasts["comparison"].eq("Absolute loss")]
    iqr = contrasts.loc[contrasts["comparison"].eq("Training IQR")]
    target = contrasts.loc[contrasts["comparison"].eq("Target transform")]
    neighbor = lookup.loc[protocol["neighbor"]]
    all_features = lookup.loc[protocol["all_features"]]
    n_better = int(results["validation_mae"].lt(median["validation_mae"]).sum())
    n_consistent = int(results["folds_beating_median"].ge(4).sum())
    fence = protocol["outer_windows"]["iqr"]["iqr_fence"][1]
    fit_n = protocol["outer_windows"]["iqr"]["fit_n"]
    lines = [
        "# Work-start duration improvement experiments", "",
        recommendation,
        f"The 205-issue median baseline scored **{median['validation_mae']:.3f} days MAE** and "
        f"**{median['cv_mae_mean']:.3f} days mean CV MAE**. The prespecified CV challenger "
        f"**{markdown_label(leader_key)}** scored **{leader['validation_mae']:.3f} days** on validation "
        f"({leader['improvement_pct']:+.2f}% vs. the median) and beat it in "
        f"**{leader['folds_beating_median']}/5** folds. Its paired validation gain was "
        f"{interval['gain_days']:+.3f} days (95% weekly interval "
        f"[{interval['weekly_lower']:+.3f}, {interval['weekly_upper']:+.3f}]).", "",
        "", f"Training CV selected **{markdown_label(selected_key)}**. The lowest observed validation MAE "
        f"came from **{markdown_label(validation_best)}** at {lookup.at[validation_best, 'validation_mae']:.3f} days. "
        f"{n_better}/{len(results)} configurations beat the unfiltered median on validation and "
        f"{n_consistent}/{len(results)} beat it in at least four training folds. "
        "The lowest observed validation score is an exploratory comparison across all tried settings.", "",
        "## Questions from the experiment brief", "",
        f"- **Absolute-error objectives.** Across matched absolute-vs-squared tree fits, {direction(loss)} "
        "Each pair holds depth, feature group, seed, estimator count and fitting rows fixed. "
        "Quantile regression and Ridge comparisons also change regularization and estimator.",
        f"- **Feature groups.** The absolute-loss structured CV leader was **{markdown_label(protocol['tree'])}**. "
        f"The selected text extension was **{markdown_label(protocol['text'])}**. The all-feature design "
        f"scored {all_features['cv_mae_mean']:.3f} mean CV MAE and {all_features['validation_mae']:.3f} validation MAE. "
        "Text representations provided the largest matched validation gains among tested additions. "
        "Historical and similarity gains were smaller and sensitive to the inputs already present. "
        "The controlled addition table gives the paired differences.",
        f"- **Historical similarity.** The CV-selected retrieval design **{markdown_label(protocol['neighbor'])}** "
        f"scored {neighbor['cv_mae_mean']:.3f} mean CV MAE and {neighbor['validation_mae']:.3f} validation MAE "
        f"({neighbor['improvement_pct']:+.2f}% vs. the global median). The matched additions below "
        "show the incremental effect of similarity conditional on the other inputs.",
        f"- **Training-only IQR.** {direction(iqr)} The outer upper fence was {fence:.3f} days with "
        f"{fit_n}/980 rows retained for fitting. All 205 validation and all 980 training rows "
        "are scored under both regimes. Historical reference pools retain legitimate prior outcomes in both regimes.",
        f"- **Target scale.** Across raw/log1p pairs, {direction(target)} Forecasts are inverse transformed "
        "and floored at zero before scoring in days.", "",
        "## Training-CV leaders by experiment", "",
        "| Experiment | CV-selected setting | Mean CV MAE ± SD | Train MAE | Val MAE | Val RMSE | Val R² | Spearman | Gain | Fold wins | Fit s |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results.drop_duplicates("experiment").itertuples():
        rank = f"{row.validation_spearman:+.3f}" if pd.notna(row.validation_spearman) else "—"
        lines.append(f"| {row.experiment} | {row.variant}, {row.regime}, {row.target} | "
                     f"{row.cv_mae_mean:.3f} ± {row.cv_mae_std:.3f} | {row.training_mae:.3f} | "
                     f"{row.validation_mae:.3f} | {row.validation_rmse:.3f} | {row.validation_r2:+.3f} | "
                     f"{rank} | {row.improvement_pct:+.2f}% | {row.folds_beating_median}/5 | {row.training_seconds:.3f} |")
    lines.extend(["", "MAE and RMSE are in elapsed days. Spearman is undefined for constant forecasts. Fit seconds "
                  "measure estimator fitting and matrix assembly. The shared feature preparation and MiniLM "
                  "encoding times are recorded separately. Fold SD describes variation across overlapping windows.",
                  "", "## Controlled feature additions", "",
                  "| Added inputs | CV MAE gain (days) | Validation MAE gain (days) |",
                  "| --- | ---: | ---: |"])
    for row in contrasts.loc[contrasts["comparison"].eq("Feature ablation")].itertuples():
        lines.append(f"| {row.change} | {row.cv_gain_days:+.3f} | {row.validation_gain_days:+.3f} |")

    if leader["family"] == "ridge":
        prefix = leader_key.split(" | ")[0]
        lines.extend(["", "## Target and IQR interaction for the CV challenger", "",
                      "| Fit regime | Raw validation MAE | Log1p validation MAE |",
                      "| --- | ---: | ---: |"])
        for regime in ("all", "iqr"):
            raw = lookup.at[f"{prefix} | {regime} | raw", "validation_mae"]
            logged = lookup.at[f"{prefix} | {regime} | log1p", "validation_mae"]
            lines.append(f"| {regime} | {raw:.3f} | {logged:.3f} |")
    lines.extend(["", "## Weekly paired uncertainty", "",
                  f"Five thousand paired cluster draws resample {int(interval['weeks'])} occupied UTC start weeks. "
                  f"The sensitivity analysis uses {int(interval['fortnights'])} nonoverlapping two-week blocks. "
                  "Estimates pool issue losses within each draw and condition on fixed fitted models and cohort. "
                  "Dependence across blocks and selection uncertainty remain. The Phase 4 practical screen requires "
                  "at least four fold wins and the weekly lower gain bound above 0.5 days. This report also requires "
                  "a positive two-week lower bound for a recommendation to advance.", "",
                  "| CV challenger | Paired gain | Weekly 95% interval | Two-week 95% interval |",
                  "| --- | ---: | ---: | ---: |"])
    for row in intervals.itertuples():
        lines.append(f"| {markdown_label(row.candidate)} | {row.gain_days:+.3f} | "
                     f"[{row.weekly_lower:+.3f}, {row.weekly_upper:+.3f}] | "
                     f"[{row.fortnightly_lower:+.3f}, {row.fortnightly_upper:+.3f}] |")

    lines.extend(["", "## Validation error by duration", "",
                  "| Actual days | Tasks | Median MAE | CV challenger MAE | Challenger RMSE | Mean actual | "
                  "Mean prediction | Overprediction | Underprediction | Gain vs median |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    durations = subgroup.loc[subgroup["dimension"].eq("Duration (days)") & subgroup["candidate"].eq(leader_key)]
    for row in durations.itertuples():
        lines.append(f"| {row.group} | {row.n} | {row.median_baseline_mae:.3f} | {row.mae:.3f} | {row.rmse:.3f} | "
                     f"{row.actual_mean:.3f} | {row.predicted_mean:.3f} | {row.overprediction_rate:.1%} | "
                     f"{row.underprediction_rate:.1%} | {row.gain_vs_median_days:+.3f} |")
    short, tail = durations.iloc[[0, -1]].itertuples()
    lines.extend(["",
                  f"The CV challenger changed MAE by {short.gain_vs_median_days:+.3f} days of gain for the "
                  f"{short.n} tasks lasting up to one day and {tail.gain_vs_median_days:+.3f} days for the "
                  f"{tail.n} tasks above 20 days. Positive values mean lower MAE. Small groups are descriptive. "
                  "The segment CSV covers all configurations, type, priority, assignee history and description status.", "",
                  "## Cohort and limitations", "",
                  "The fitting and validation membership comes from the frozen Phase 4 C-Subset. It includes "
                  "verified mature Jira cases, including title-only tasks. Coverage depends on available revision evidence "
                  "and is associated with duration. Completed-only data and the fixed maturity policy can underrepresent "
                  "long-running work. The project and category mix also limit transfer. Absolute-error objectives "
                  "favor conditional medians, and improving MAE alone can leave large misses in the long-duration tail.", "",
                  "Text and historical results apply to verified work-start inputs. Assignee histories use a single "
                  "reviewed project-scoped identity namespace. The available archives lack complete assignment, status "
                  "and open-task populations for active workload. The historical store is frozen to fitting rows in each "
                  "window, which excludes validation labels even when a preceding validation task has already resolved. "
                  "Model-family and feature searches share the same training folds, so CV ranks may be optimistic. "
                  "MiniLM pretraining overlap with issue text is unknown. Both protected test cohorts were excluded.", "",
                  "## Reproduction and audit", "",
                  "[Leakage audit](leakage_audit.md) · [All metrics](experiment_results.csv) · "
                  "[Folds](fold_metrics.csv) · [Matched comparisons](matched_comparisons.csv) · "
                  "[Segments](segment_metrics.csv) · [Paired intervals](paired_intervals.csv) · "
                  "[Run protocol](protocol.json) · [Validation MAE plot](plots/validation_mae.png) · "
                  "[Ablations plot](plots/feature_ablation.png)", ""])
    return "\n".join(lines)
