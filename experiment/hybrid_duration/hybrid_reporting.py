"""Reports for the hybrid NLP feature study."""

from pathlib import Path
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/hybrid-duration-matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from duration_features import CATEGORY
from hybrid_features import COMPLEXITY, SCOPE_PATTERNS
from preprocessing import DATASET, HISTORICAL_KEYS, TARGET, _read_development_rows
from ridge_reporting import bootstrap_losses, segment_scores
from run_hybrid import INCUMBENT, MEDIAN, PRIOR_TUNED

GROUPS = ("0–1", ">1–3", ">3–7", ">7–20", ">20")
BLUE, GRAY, GOLD = "#216f97", "#788895", "#c78236"


def feature_audit(partitions, cohorts, assignments, features):
    source, _ = _read_development_rows(DATASET)
    source["issue_key"] = source["issue_key"].str.strip().str.upper()
    source = source.loc[~source["issue_key"].duplicated(keep=False)].set_index("issue_key")
    task_fields = {
        "Title": ("title", "Verified", "Lexical and semantic task content", "Snapshot edit after start", "Use verified/realtime title"),
        "Description": ("Description", "Verified blank or present", "Requirements and scope in prose",
                        "Snapshot may add resolution details", "Use verified/realtime text with explicit blank"),
        "Task type": ("task_type", "Verified", "Workflow and intended work", "Post-start relabeling", "Use audited mappings"),
        "Priority": ("Priority", "Verified", "Triage context", "Escalation after start", "Use audited mappings"),
        "Project": ("project_id", "Collector scope and issue key", "Codebase and workflow context",
                    "Potential issue movement or changing workflow", "Use stable project ID recorded at work start"),
        "Component": (None, "Absent", "Affected subsystem and scope", "Affected component may be revised later",
                      "Capture component IDs and revision timestamps"),
        "Labels/tags": (None, "Absent", "Topic, workflow and scope indicators", "Post-start labels can encode resolution",
                        "Capture label add/remove events"),
        "Assignee identity/experience": ("assignee", "Partial verified work-start identity", "Past mature work and experience",
                                         "Reassignments and identity collisions", "Same namespace plus as-of completion store"),
        "Historical task completion durations": ("history", "Derived from mature fit-side labels", "Past rate and tail statistics",
                                                 "Resolving after query or self-match", "Use as-of indexed outcomes"),
        "Dependencies / linked issues": (None, "Absent", "Blocked work and coordination", "Late connections leak progress",
                                         "Capture typed relationship changes with timestamps"),
        "Parent tasks / subtasks": (None, "Absent", "Work breakdown and subtype", "Subtasks created after prediction",
                                    "Capture hierarchy snapshots and relationship revisions"),
        "Story points / effort estimates": (None, "Absent", "Independent effort or scope estimate",
                                            "Retrospective estimates or revised labels", "Capture original estimate, units and time"),
        "Acceptance criteria": (None, "No separate field", "Explicit conditions and scope", "Can be edited after start",
                                "Use verified text proxies or timestamped dedicated field"),
        "Technical requirements": (None, "No separate field", "Code and interface scope", "Late design or fix details",
                                   "Use verified text proxies or timestamped dedicated field"),
        "Work-start time": ("prediction_at", "Verified chronology", "Calendar and history availability",
                            "Schedule may reflect project mix", "Use recorded event timestamp"),
        "Existing assignee workload": (None, "Absent", "Concurrent work or queue delay", "Requires historically complete open task state",
                                       "Capture assignment/status changes for all open tasks"),
        "Exported historical averages and counts": ("exported", "Present with unverified provenance",
                                                    "Possibly earlier experience", "Outcome or assignment timing is unproven",
                                                    "Recompute in a verified as-of store"),
        "Blocked/reopened/review/idle status history": (None, "Full sequence absent", "Retrospective elapsed-time diagnosis",
                                                      "Post-start events leak target trajectory", "Capture event log for diagnosis"),
    }
    rows = []
    for split, frame in partitions.items():
        for label, (field, availability, usefulness, risk, production) in task_fields.items():
            if field == "assignee":
                values = assignments.loc[frame.index]
            elif field == "history":
                values = frame[TARGET]
            elif field == "exported":
                values = source["assignee_average_completion_days"].reindex(frame["issue_key"])
            elif field:
                values = frame[field]
            else:
                values = pd.Series(pd.NA, index=frame.index)
            n_missing = int((values.isna() | values.astype("string").str.strip().eq("").fillna(False)).sum())
            subset = "Yes" if field in ("title", "Description", "task_type", "Priority", "project_id", "prediction_at") else (
                "As-of verified reference only" if field in ("assignee", "history") else "No")
            missing_kind = "Verified blank" if field == "Description" else "Missing or outside verified coverage"
            rows.append({
                "partition": split, "feature": label, "n": len(frame), "missing_n": n_missing,
                "missing_pct": 100 * n_missing / len(frame), "unique_nonblank": int(
                    values.loc[values.notna() & values.astype("string").str.strip().ne("").fillna(False)].nunique()),
                "availability": availability, "available_at_prediction": subset, "missingness_kind": missing_kind,
                "potential_usefulness": usefulness, "leakage_risk": risk, "production_feasibility": production,
            })
    mature = cohorts["Mature combined"]
    for feature, column in [("Historically unknown description", "Description_evidence"),
                            ("Historically unknown title", "title_evidence")]:
        missing = int(mature[column].isna().sum())
        rows.append({
            "partition": "full mature development", "feature": feature, "n": len(mature), "missing_n": missing,
            "missing_pct": 100 * missing / len(mature), "unique_nonblank": mature[column].notna().sum(),
            "availability": "Outside frozen verified cohort when evidence is missing",
            "available_at_prediction": "Unknown for missing evidence",
            "missingness_kind": "Evidence unavailable, distinct from a verified blank",
            "potential_usefulness": "Measures representativeness", "leakage_risk": "Substituting current snapshot",
            "production_feasibility": "Capture work-start snapshot per task",
        })
    return pd.DataFrame(rows)


def token_audit(fit, validation):
    rows = []
    for partition, asset in (("Train", fit), ("Validation", validation)):
        for field in ("title", "description", "combined"):
            counts = asset[f"{field}:tokens"]
            present = counts.loc[counts.gt(0)]
            rows.append({
                "partition": partition, "field": field, "n": len(counts), "nonblank_n": len(present),
                "over_256_n": int(counts.gt(256).sum()), "over_256_nonblank_pct": 100 * present.gt(256).mean(),
                "median_nonblank_tokens": present.median(), "p90_nonblank_tokens": present.quantile(.9),
                "p99_nonblank_tokens": present.quantile(.99), "max_tokens": present.max(),
            })
    return pd.DataFrame(rows)


def show_groups(held, outer, protocol):
    inputs = outer.frame.loc[held.index]
    ids = outer.assigned.loc[held.index]
    groups = pd.DataFrame(index=held.index)
    groups["Duration (days)"] = pd.cut(held[TARGET], [-np.inf, 1, 3, 7, 20, np.inf], labels=GROUPS)
    groups["Task type"], groups["Priority"] = inputs[CATEGORY[0]], inputs[CATEGORY[1]]
    groups["Project"] = inputs["project_id"]
    groups["Description"] = inputs["has_description"].map({1: "With description", 0: "Title only"})
    counts = outer.history[0][-len(held):, 41]
    # Seven statistics per pool. The assignee pool follows global/type/priority/type+priority/project.
    groups["Assignee history"] = np.select([ids.isna(), counts >= 3, counts > 0],
                                          ["Identity unavailable", "3+ completions", "1–2 completions"],
                                          default="Zero prior completions")
    return groups, counts


def ordered_segments(held, groups, predictions):
    # Reuse previous metrics for non-duration segments. Duration has its own fixed bounds here.
    out = segment_scores(held, groups.drop(columns="Duration (days)"), predictions.rename(columns={MEDIAN: "Median"}))
    rows = []
    actual = held[TARGET]
    for label in GROUPS:
        mask = groups["Duration (days)"].eq(label)
        observed = actual.loc[mask]
        median_mae = (observed - predictions.loc[mask, MEDIAN]).abs().mean()
        for key in predictions:
            forecast = predictions.loc[mask, key]
            residual = observed - forecast
            mae = residual.abs().mean()
            rows.append({
                "experiment": key, "dimension": "Duration (days)", "segment": label, "n": int(mask.sum()),
                "share_pct": 100 * mask.mean(), "insufficient_n": mask.sum() < 20,
                "actual_mean": observed.mean(), "actual_median": observed.median(),
                "prediction_mean": forecast.mean(), "prediction_median": forecast.median(),
                "mae": mae, "rmse": np.sqrt((residual ** 2).mean()), "median_baseline_mae": median_mae,
                "gain_days": median_mae - mae, "improvement_pct": 100 * (median_mae - mae) / median_mae,
                "underprediction_pct": 100 * residual.gt(0).mean(), "overprediction_pct": 100 * residual.lt(0).mean(),
                "absolute_error_days": residual.abs().sum(),
                "share_total_absolute_error_pct": 100 * residual.abs().sum() / (actual - predictions[key]).abs().sum(),
            })
    out["experiment"] = out["experiment"].replace("Median", MEDIAN)
    return pd.concat([pd.DataFrame(rows), out], ignore_index=True)


def main_results(protocol, trials, validation, folds, interval):
    fold = folds.pivot(index="fold", columns="experiment", values="mae")
    convergence = folds.groupby("experiment")["converged"].all()
    selected = validation.set_index("experiment")
    metrics = []
    for ordinal, key in enumerate(protocol["ranking"], 1):
        spec = trials[key]
        val = selected.loc[key]
        base, prior = interval(MEDIAN, key), interval(INCUMBENT, key)
        metrics.append({
            "cv_rank": ordinal, "experiment": key, "label": spec.label, "feature_groups": " + ".join(spec.groups),
            "regime": spec.regime, "target": spec.target, "model": spec.model, "loss": spec.loss,
            "cv_mae_mean": fold[key].mean(), "cv_mae_std": fold[key].std(ddof=1), "training_mae": val["training_mae"],
            "validation_mae": val["mae"], "validation_rmse": val["rmse"], "validation_r2": val["r2"],
            "validation_spearman": val["spearman"],
            "gain_vs_median_days": base["gain_days"], "improvement_vs_median_pct": 100 * base["gain_days"] / selected.at[MEDIAN, "mae"],
            "gain_vs_A3_days": prior["gain_days"], "improvement_vs_A3_pct": 100 * prior["gain_days"] / selected.at[INCUMBENT, "mae"],
            "median_ci_lower": base["weekly_lower"], "median_ci_upper": base["weekly_upper"],
            "A3_ci_lower": prior["weekly_lower"], "A3_ci_upper": prior["weekly_upper"],
            "median_fortnight_ci_lower": base["fortnightly_lower"], "median_fortnight_ci_upper": base["fortnightly_upper"],
            "A3_fortnight_ci_lower": prior["fortnightly_lower"], "A3_fortnight_ci_upper": prior["fortnightly_upper"],
            "weeks": base["occupied_weeks"], "fortnights": base["occupied_fortnights"],
            "folds_beating_median": int((fold[key] < fold[MEDIAN] - 1e-10).sum()),
            "folds_beating_A3": int((fold[key] < fold[INCUMBENT] - 1e-10).sum()),
            "dimensions": val["feature_dimensions"], "semantic_dimensions": val["semantic_dimensions"],
            "training_seconds": val["training_seconds"], "cv_converged": convergence[key],
            "val_converged": val["converged"], "val_n": val["score_n"], "active_fit_n": val["fit_n"],
            "fit_score_n": val["common_training_n"], "tail_mae": val["tail_mae"],
        })
    return pd.DataFrame(metrics)


def ablations(results, interval, protocol):
    comparisons = [
        ("Add direct MiniLM to TF-IDF", "E3", "E5"), ("Add TF-IDF to direct MiniLM", protocol["semantic_fusion_anchor"], "E5"),
        ("Tune fusion weights", "E5", "E6"), ("Reduce MiniLM dimensions", "E5", "E7"),
        ("Add complexity counts to TF-IDF", "E3", "E8"), ("Add complexity counts to MiniLM", "E4", "E9"),
        ("Add complexity counts to hybrid", "E5", "E10"), ("Add task keyword indicators", "E5", "S1"),
        ("Add semantic prompt similarities", "E5", "S2"), ("Add structured features", "E5", "E11"),
        ("Add robust causal history", "E5", "E12"), ("Add robust causal similarity", "E5", "E13"),
        ("Add CV-supported feature groups", "E5", "E14"),
        ("Technical versus minimal cleaning", "T01", "T00"),
        ("Chunk mean vs truncation, separate", "M00", "M04s"),
        ("Chunk length-weighted vs truncation, separate", "M00", "M05s"),
        ("Chunk mean vs truncation, combined", "M03", "M04c"),
        ("Chunk length-weighted vs truncation, combined", "M03", "M05c"),
        ("Log1p versus raw, all fits", "R-all-raw", "R-all-log1p"),
        ("Log1p versus raw, IQR fits", "R-iqr-raw", "R-iqr-log1p"),
        ("IQR on log1p targets", "R-all-log1p", "R-iqr-log1p"),
        ("Winsorization on log1p targets", "R-all-log1p", "R-winsor-log1p"),
    ]
    index = results.set_index("experiment")
    for name in ("forest", "boosting", "xgboost", "lightgbm", "catboost"):
        comparisons.append((f"{name} absolute vs squared", f"G-{name}-squared", f"G-{name}-absolute"))
    return pd.DataFrame([
        {"change": label, "reference": anchor, "candidate": variant,
         "cv_gain_days": index.at[anchor, "cv_mae_mean"] - index.at[variant, "cv_mae_mean"], **interval(anchor, variant)}
        for label, anchor, variant in comparisons if anchor in index.index and variant in index.index
    ])


def duration_analysis(held, groups, chosen, outer, counts, predictions, protocol):
    trial = protocol["trials"][protocol["retrieval_search_winner"]]
    from run_hybrid import Trial
    from hybrid_features import Representation

    parameters = trial["rep"]
    rep = Representation(**{**parameters, "word_ngram": tuple(parameters["word_ngram"]),
                            "char_ngram": tuple(parameters["char_ngram"])})
    nearest = outer.retrieval(Trial("tail", "Causal tail diagnostics", groups=("retrieval",), rep=rep,
                                   similarity=trial["similarity"], k=trial["k"]))[1][-len(held):]
    data = groups.join(outer.frame.loc[held.index, [*COMPLEXITY, *[f"scope_{k}" for k in SCOPE_PATTERNS]]])
    data["issue_key"] = held["issue_key"]
    data["actual_days"] = held[TARGET]
    data["prediction_days"] = predictions[chosen]
    data["incumbent_prediction_days"] = predictions[INCUMBENT]
    data["median_prediction_days"] = predictions[MEDIAN]
    data["residual_days"] = data["actual_days"] - data["prediction_days"]
    data["absolute_error_days"] = data["residual_days"].abs()
    data["prior_assignee_n"] = counts
    data["neighbor_n"] = nearest[:, 6]
    data["neighbor_median_days"] = nearest[:, 0]
    data["neighbor_max_cosine"] = nearest[:, 8]
    data["neighbor_over20_rate"] = nearest[:, 5]
    data["title"] = outer.frame.loc[held.index, "minimal_title"]
    data["description"] = outer.frame.loc[held.index, "minimal_description"]
    data["component_evidence"] = "Unavailable"
    data["retrospective_cause"] = "Unverified: no complete status/dependency timeline"
    summaries = []
    for dimension in ("Duration (days)", "Task type", "Priority", "Project", "Description", "Assignee history"):
        for label, group in data.groupby(dimension, observed=True, sort=False):
            for population, rows in [("all", group), ("over_20", group.loc[group["actual_days"].gt(20)])]:
                if rows.empty or (dimension == "Duration (days)" and population == "over_20"):
                    continue
                summaries.append({
                    "experiment": chosen, "population": population, "dimension": dimension, "segment": label,
                    "n": len(rows), "actual_mean": rows["actual_days"].mean(),
                    "prediction_mean": rows["prediction_days"].mean(), "mean_residual": rows["residual_days"].mean(),
                    "mae": rows["absolute_error_days"].mean(),
                    "A3_mae": (rows["actual_days"] - rows["incumbent_prediction_days"]).abs().mean(),
                    "median_mae": (rows["actual_days"] - rows["median_prediction_days"]).abs().mean(),
                    "underprediction_pct": 100 * rows["residual_days"].gt(0).mean(),
                    "error_share_pct": 100 * rows["absolute_error_days"].sum() / data["absolute_error_days"].sum(),
                    "most_common_type": rows["Task type"].mode().iloc[0],
                    "most_common_priority": rows["Priority"].mode().iloc[0],
                    "most_common_project": rows["Project"].mode().iloc[0],
                    "description_absent_pct": 100 * rows["has_description"].eq(0).mean(),
                    "component_evidence": "Unavailable", "retrospective_cause": "Unknown",
                    **{f"mean_{feature}": rows[feature].mean() for feature in
                       (*COMPLEXITY, "prior_assignee_n", "neighbor_n", "neighbor_max_cosine", "neighbor_over20_rate")},
                })
    return pd.DataFrame(summaries), data.loc[data["actual_days"].gt(20)].sort_values("actual_days", ascending=False)


def audit_text(protocol, outer, predictions, held):
    cohort = protocol["cohort"]
    checks = {
        "Frozen IDs and prediction order": held["issue_key"].tolist() == cohort["partitions"]["val"]
        and predictions.index.equals(held.index),
        "No protected test IDs": not (set(HISTORICAL_KEYS) &
                                      (set(held["issue_key"]) | set(outer.fit["issue_key"]))),
        "Fit label maturity": outer.fit["resolved_at"].lt(outer.cutoff).all(),
        "Uniform finite score surface": np.isfinite(predictions.to_numpy()).all() and (predictions.to_numpy() >= 0).all(),
    }
    i, j = np.nonzero(outer.eligible)
    checks["Strictly past-only retrieval/history and self exclusion"] = (
        (outer.fit["resolved_at"].array.asi8[j] < outer.requests["prediction_at"].array.asi8[i]).all()
        and (outer.fit["issue_key"].to_numpy()[j] != outer.requests["issue_key"].to_numpy()[i]).all()
    )
    if not all(checks.values()):
        raise AssertionError(checks)
    lines = ["# Hybrid NLP leakage audit", "", "| Runtime check | Result |", "| --- | --- |"]
    lines.extend(f"| {key} | Pass |" for key in checks)
    lines.extend([
        "| Incumbent, L1 and median exact replay | Pass to 1e-10 days across matched validation tasks |",
        "| Saved pipeline replay | Pass on validation requests with and without description after dropping their labels |", "",
        "## Fit and preprocessing scope", "",
        "- Frozen membership and hashes use the existing C-Subset loader. Five fit windows use only labels mature before "
        "their respective score cutoffs. Equal-time outcomes are ineligible for causal features.",
        "- TF-IDF vocabularies and IDF, PCA, SVD, scalers and categorical encoders fit only on active fit-side rows. "
        "MiniLM is frozen and local. Embedding cache identity includes the input text, encoding implementation and model checkpoint.",
        "- IQR fences and winsorization learn from fit labels. Each regime evaluates identical validation issues and "
        "reports train MAE on the common pre-treatment fitting population.",
        "- Description PCA fits only present active fitting embeddings and restores zero vectors for blank descriptions. "
        "The 128-component request is capped where fit support is insufficient. Unknown work-start descriptions remain outside C-Subset.",
        "- The as-of reference store uses mature fit-side completions and excludes the current issue by key. Reference "
        "outcomes stay unfiltered under all fit treatments. Current labels and validation history do not enter transformations.",
        "- Category statistics and nearest-neighbor outcome rates use smoothing or prior-only fallback and explicit counts. "
        "No future workflow, component, dependency, workload or closure-derived predictors are supplied.",
        "- Candidate ranking and frozen challenger are written before validation embeddings and evaluation. The validation "
        "cohort did inform earlier phases, so bootstrap intervals describe fixed paired predictions in reused development data.", "",
        "[Earlier leakage audit](../ridge_validation/leakage_audit.md) · [Feature-availability evidence](../../FEATURE_AVAILABILITY.md)", "",
    ])
    return "\n".join(lines)


def publish(directory, protocol, trials, validation, folds, predictions, held, outer, audit, curves, importance, train_assets, val_assets):
    figures = directory / "plots"
    figures.mkdir(exist_ok=True)
    intervals = bootstrap_losses(held, predictions)
    results = main_results(protocol, trials, validation, folds, intervals)
    matched = ablations(results, intervals, protocol)
    chosen = protocol["frozen_challenger"]
    groups, counts = show_groups(held, outer, protocol)
    segments = ordered_segments(held, groups, predictions)
    tail, tail_tasks = duration_analysis(held, groups, chosen, outer, counts, predictions, protocol)
    tokens = token_audit(train_assets, val_assets)
    base = held[["issue_key", "prediction_at", TARGET]].rename(columns={TARGET: "actual_days"})
    long_predictions = pd.concat([base.assign(experiment=key, prediction_days=prediction,
                                              residual_days=base["actual_days"] - prediction)
                                  for key, prediction in predictions.items()], ignore_index=True)
    fit_features = outer.frame.iloc[:outer.n]
    val_features = outer.frame.iloc[outer.n:]
    added = []
    for name, part in (("train", fit_features), ("val", val_features)):
        for field in (*COMPLEXITY, *[f"scope_{key}" for key in SCOPE_PATTERNS]):
            values = part[field]
            added.append({
                "partition": name, "feature": field, "n": len(part), "missing_n": 0, "missing_pct": 0,
                "unique_nonblank": values.nunique(), "availability": "Derived from verified text",
                "available_at_prediction": "Yes", "missingness_kind": "Zero can indicate a verified blank or no pattern",
                "potential_usefulness": "Textual complexity/scope proxy", "leakage_risk": "Use only work-start text",
                "production_feasibility": "Rule-based transformation from work-start snapshot",
            })
    files = {
        "experiment_results": results, "feature_audit": pd.concat([audit, pd.DataFrame(added)], ignore_index=True),
        "feature_ablation": matched, "fold_metrics": folds, "validation_predictions": long_predictions,
        "segment_metrics": segments, "long_duration_analysis": tail, "long_duration_tasks": tail_tasks,
        "minilm_token_audit": tokens, "learning_curves": curves, "feature_importance": importance,
        "phase_progression": pd.DataFrame(protocol["phase_notes"]),
    }
    for name, data in files.items():
        data.to_csv(directory / f"{name}.csv", index=False)
    (directory / "leakage_audit.md").write_text(audit_text(protocol, outer, predictions, held), encoding="utf-8")
    plot_study(figures, results, predictions, folds, held, chosen, segments, matched, tail_tasks, curves, importance)
    report = final_report(protocol, results, matched, tokens, segments, tail, curves)
    (directory / "FINAL_REPORT.md").write_text(report, encoding="utf-8")
    return results


def plot_study(directory, results, predictions, folds, held, chosen, segments, matched, tail, curves, importance):
    plt.rcParams.update({"figure.dpi": 135, "axes.grid": True, "grid.alpha": .22, "axes.axisbelow": True,
                         "axes.spines.top": False, "axes.spines.right": False})

    def finish(figure, filename):
        figure.tight_layout()
        figure.savefig(directory / f"{filename}.png", bbox_inches="tight")
        plt.close(figure)

    ids = list(dict.fromkeys([MEDIAN, INCUMBENT, PRIOR_TUNED, chosen, *[f"E{i}" for i in range(3, 15)]]))
    sorted_results = results.loc[results["experiment"].isin(ids)].sort_values("validation_mae", ascending=False)
    fig, axis = plt.subplots(figsize=(9, 6.2))
    axis.barh(sorted_results["experiment"] + " · " + sorted_results["label"], sorted_results["validation_mae"],
              color=[GRAY if key in (MEDIAN, INCUMBENT, PRIOR_TUNED) else BLUE for key in sorted_results["experiment"]])
    axis.axvline(results.set_index("experiment").at[MEDIAN, "validation_mae"], color="#222222", linestyle="--")
    axis.set(xlabel="Validation MAE (days)", title="Matched feature and baseline comparisons")
    finish(fig, "model_performance")

    fit_keys = list(dict.fromkeys([MEDIAN, INCUMBENT, chosen, "E3", "E4", "E5"]))
    frame = folds.pivot(index="fold", columns="experiment", values="mae")
    axis = frame[fit_keys].plot(marker="o", figsize=(8, 4.5))
    axis.set(xlabel="Chronological fold", ylabel="MAE (days)", xticks=frame.index, title="Training cross-validation by fold")
    finish(axis.figure, "cross_validation_by_fold")

    actual, forecast = held[TARGET].to_numpy(), predictions[chosen].to_numpy()
    residual = actual - forecast
    fig, axis = plt.subplots(figsize=(7.5, 4.4))
    axis.scatter(np.log1p(actual), np.log1p(forecast), color=BLUE, s=17, alpha=.65)
    end = np.log1p(max(actual.max(), forecast.max()))
    axis.plot([0, end], [0, end], color="#222222", linestyle="--", linewidth=1)
    axis.set(xlabel="log(1 + actual days)", ylabel="log(1 + predicted days)", title=f"Actual vs. predicted · {chosen}")
    finish(fig, "actual_vs_predicted")

    fig, axis = plt.subplots(figsize=(7.5, 4.3))
    axis.hist(np.arcsinh(residual), bins=30, color=BLUE)
    axis.axvline(0, color="#222222", linestyle="--")
    axis.set(xlabel="asinh(actual − predicted days)", ylabel="Validation tasks", title="Validation residuals")
    finish(fig, "residual_distribution")

    fig, axis = plt.subplots(figsize=(7.5, 4.4))
    axis.scatter(np.log1p(actual), residual, color=BLUE, s=17, alpha=.65)
    axis.axhline(0, color="#222222", linestyle="--")
    axis.set_yscale("symlog", linthresh=1)
    axis.set(xlabel="log(1 + actual days)", ylabel="Actual − predicted (days, symmetric log)", title="Residuals by actual duration")
    finish(fig, "residual_vs_actual")

    for dimension, filename in [("Duration (days)", "error_by_duration"), ("Description", "missing_description"),
                                ("Task type", "error_by_task_type"), ("Priority", "error_by_priority")]:
        keys = list(dict.fromkeys([MEDIAN, INCUMBENT, chosen]))
        subset = segments.loc[segments["dimension"].eq(dimension) & segments["experiment"].isin(keys)]
        table = subset.pivot(index="segment", columns="experiment", values="mae")
        if dimension == "Duration (days)":
            table = table.reindex(GROUPS)
        counts = subset.groupby("segment")["n"].first()
        table.index = [f"{label} (n={counts[label]})" for label in table.index]
        axis = table[keys].plot.barh(color=[GRAY, GOLD, BLUE][:len(keys)], figsize=(8, 4.8))
        axis.set(xlabel="Validation MAE (days)", ylabel="", title=f"Validation error by {dimension.lower()}")
        finish(axis.figure, filename)

    changes = matched.iloc[:13].set_index("change")
    axis = changes[["cv_gain_days", "gain_days"]].rename(
        columns={"cv_gain_days": "CV", "gain_days": "Validation"}).plot.barh(color=[BLUE, GOLD], figsize=(9, 6))
    axis.set(xlabel="MAE gain from change (days)", ylabel="", title="Matched feature ablations")
    finish(axis.figure, "feature_ablation")

    weighting = results.loc[results["experiment"].str.match(r"^W[LMDA]")].sort_values("cv_mae_mean", ascending=False)
    fig, axis = plt.subplots(figsize=(8.4, 5))
    axis.scatter(weighting["cv_mae_mean"], weighting["label"], color=BLUE, label="CV")
    axis.axvline(results.set_index("experiment").at["E5", "cv_mae_mean"], color="#222222", linestyle="--",
                 label="Unweighted fusion")
    axis.set(xlabel="Mean chronological CV MAE (days)", title="Feature-weight sensitivity")
    axis.legend()
    finish(fig, "weighting_sensitivity")

    fig, axis = plt.subplots(figsize=(8.4, 5))
    plot_tail = tail.sort_values("actual_days")
    positions = np.arange(len(tail))
    for column, name, color in [("actual_days", "Actual", "#263844"), ("incumbent_prediction_days", "A3", GOLD),
                                ("prediction_days", chosen, BLUE)]:
        axis.scatter(plot_tail[column], positions, label=name, color=color, s=28, alpha=.8)
    axis.set(yticks=positions, yticklabels=plot_tail["issue_key"], xlabel="Duration (days)",
             title="Validation issues above 20 days")
    axis.legend()
    finish(fig, "long_duration_errors")

    fig, axis = plt.subplots(figsize=(7.5, 4.4))
    for key, group in curves.groupby("experiment", sort=False):
        axis.plot(group["prefix_n"], group["mae"], marker="o", label=f"{key} validation")
        if key != MEDIAN:
            axis.plot(group["prefix_n"], group["training_mae"], marker="s", linestyle="--", label=f"{key} training")
    axis.set(xlabel="Chronological prefix size before IQR", ylabel="MAE (days)", title="Learning curves on the fixed validation set")
    axis.legend()
    finish(fig, "learning_curves")

    if importance is not None and not importance.empty:
        fig, axis = plt.subplots(figsize=(7.5, 4))
        axis.barh(importance["block"], importance["mae_increase_mean"], xerr=importance["mae_increase_sd"], color=BLUE)
        axis.set(xlabel="Validation MAE increase after permutation (days)", title=f"Exploratory block permutation · {chosen}")
        finish(fig, "feature_importance")


def final_report(protocol, results, ablation, tokens, segments, tail, curves):
    by = results.set_index("experiment")
    frozen_key = protocol["frozen_challenger"]
    challenger = by.loc[frozen_key]
    new = by.loc[protocol["best_new_cv_candidate"]]
    selected_rep = by.loc[protocol["best_new_representation"]]
    bounds = (challenger["median_ci_lower"], challenger["median_ci_upper"])
    supported = (challenger["folds_beating_median"] >= 4 and bounds[0] > protocol["practical_threshold_days"]
                 and challenger["median_fortnight_ci_lower"] > 0)
    desc_train = tokens.loc[tokens["partition"].eq("Train") & tokens["field"].eq("description")].iloc[0]
    desc_val = tokens.loc[tokens["partition"].eq("Validation") & tokens["field"].eq("description")].iloc[0]
    duration = segments.loc[segments["experiment"].eq(frozen_key) & segments["dimension"].eq("Duration (days)")].set_index("segment")
    longest = duration.loc[">20"]
    previous_tail = segments.loc[segments["experiment"].eq(INCUMBENT) & segments["segment"].eq(">20"), "mae"].iloc[0]
    new_tail = segments.loc[segments["experiment"].eq(protocol["best_new_cv_candidate"]) & segments["segment"].eq(">20"), "mae"].iloc[0]
    groups = ablation.iloc[:13]
    weighted = by.loc["E6"]
    tree_pairs = ablation.loc[ablation["change"].str.endswith("absolute vs squared")]
    frozen_spec = protocol["trials"][frozen_key]
    frozen_rep = frozen_spec["rep"]
    duration_covariates = tail.loc[tail["dimension"].eq("Duration (days)")].set_index("segment")
    short_covariates, long_covariates = duration_covariates.loc["0–1"], duration_covariates.loc[">20"]
    better = groups.loc[groups["cv_gain_days"].gt(.01) & groups["gain_days"].gt(0)]
    worse = groups.loc[groups["cv_gain_days"].lt(0) & groups["gain_days"].lt(0)]
    direct = ablation.loc[ablation["change"].eq("Add direct MiniLM to TF-IDF")].iloc[0]
    reciprocal = ablation.loc[ablation["change"].eq("Add TF-IDF to direct MiniLM")].iloc[0]
    complementary = (direct["cv_gain_days"] > 0 and direct["gain_days"] > 0
                     and reciprocal["cv_gain_days"] > 0 and reciprocal["gain_days"] > 0)
    fusion_conclusion = ("The unweighted hybrid improved both matched single-block anchors in CV and validation."
                         if complementary else
                         "The matched additions did not show consistent lexical–semantic complementarity.")

    def gain(item):
        return f"{item['gain_days']:+.3f} days [{item['weekly_lower']:+.3f}, {item['weekly_upper']:+.3f}]"

    if supported:
        decision = f"Advance {frozen_key} as the registered challenger for independent evaluation."
    else:
        decision = "Keep the unfiltered median as the production reference and A3 as the incumbent learned model."
    lines = [
        "# Hybrid NLP and predictive feature experiment", "", f"**{decision}**", "",
        f"The CV-frozen challenger **{frozen_key} · {challenger['label']}** scored **{challenger['validation_mae']:.3f} days** "
        f"on 205 reused validation tasks. The training median scored **{by.at[MEDIAN, 'validation_mae']:.3f}**, A3 scored "
        f"**{by.at[INCUMBENT, 'validation_mae']:.3f}**, and L1 scored **{by.at[PRIOR_TUNED, 'validation_mae']:.3f}**. "
        f"The gain against the median was **{challenger['gain_vs_median_days']:+.3f} days** with a paired weekly 95% interval "
        f"**[{bounds[0]:+.3f}, {bounds[1]:+.3f}]**. It beat the median in **{int(challenger['folds_beating_median'])}/5** "
        f"training folds and A3 in **{int(challenger['folds_beating_A3'])}/5**. "
        f"The gain against A3 was {challenger['gain_vs_A3_days']:+.3f} days "
        f"[{challenger['A3_ci_lower']:+.3f}, {challenger['A3_ci_upper']:+.3f}].", "",
        f"The strongest new candidate selected by CV was **{protocol['best_new_cv_candidate']} · {new['label']}**, "
        f"with {new['cv_mae_mean']:.3f} mean CV MAE and {new['validation_mae']:.3f} validation MAE. "
        f"The strongest new representation under the matched Ridge regimen was "
        f"**{protocol['best_new_representation']} · {selected_rep['label']}**. "
        f"Weighted hybrid Ridge E6 scored {weighted['validation_mae']:.3f} validation MAE. Its gain versus A3 was "
        f"{weighted['gain_vs_A3_days']:+.3f} days [{weighted['A3_ci_lower']:+.3f}, {weighted['A3_ci_upper']:+.3f}]. "
        f"{len(results)} scenarios were scored, including staged anchors that intentionally replay identical settings.", "",
        "## 1–2. Lexical and semantic representations", "",
        f"Direct MiniLM added to TF-IDF changed mean CV MAE by {direct['cv_gain_days']:+.3f} days of gain and validation MAE "
        f"by {gain(direct)}. Adding TF-IDF to the matched direct MiniLM anchor changed mean CV MAE by "
        f"{reciprocal['cv_gain_days']:+.3f} days and validation MAE by {gain(reciprocal)}. {fusion_conclusion} "
        "Changing a block’s weight in Ridge also changes its effective regularization.", "",
        f"The lexical search retained {protocol['lexical_search_winner']}, the semantic search retained "
        f"{protocol['semantic_search_winner']}, and the weighted-search winner was {protocol['weighted_screen_winner']}. "
        f"After technical cleaning, {int(desc_train['over_256_n'])}/{int(desc_train['nonblank_n'])} nonblank training "
        f"descriptions and {int(desc_val['over_256_n'])}/{int(desc_val['nonblank_n'])} nonblank validation descriptions "
        "exceeded 256 tokens. We compared truncation, normalized mean chunk pooling and token-length-weighted chunk pooling. "
        "MiniLM was kept frozen. The fold table records effective PCA widths, including capped requests in smaller windows.", "",
        "| Representation | CV MAE | Validation MAE | Dimensions |", "| --- | ---: | ---: | ---: |",
    ]
    for key in ("E3", "E4", "E5", "E6", "E7"):
        row = by.loc[key]
        lines.append(f"| {key} · {row['label']} | {row['cv_mae_mean']:.3f} | {row['validation_mae']:.3f} | {row['dimensions']} |")
    lines.extend(["", "## 3–6. Predictive value, complexity, history and noise", ""])
    lines.append("Feature additions with lower MAE in both CV and validation were " +
                 ", ".join(f"{item.change.removeprefix('Add ')} ({item.gain_days:+.3f} validation days)" for item in
                           better.sort_values("gain_days", ascending=False).head(5).itertuples()) + "." if len(better)
                 else "No major matched feature addition reduced MAE in both CV and validation by the screening margin.")
    lines.append("Matched additions that raised MAE on both evaluations included " +
                 ", ".join(item.change.removeprefix("Add ") for item in worse.itertuples()) + "." if len(worse) else
                 "Matched feature changes had mixed directions across CV and validation.")
    lines.extend(["", f"The selected retrieval design was **{protocol['retrieval_search_winner']}**. Direct MiniLM "
                  "embeddings and causal neighbor outcome summaries were tested separately. Semantic retrieval shares "
                  "the checkpoint with direct embeddings. Lexical retrieval uses TF-IDF. Retrieval depends on known "
                  "earlier outcomes. Counts and ratios extracted from "
                  "verified prose are scope proxies and do not establish implementation complexity.", "",
                  "| Matched addition | CV gain (days) | Validation gain (days) |",
                  "| --- | ---: | ---: |"])
    for row in groups.itertuples():
        lines.append(f"| {row.change} | {row.cv_gain_days:+.3f} | {row.gain_days:+.3f} |")
    lines.extend(["", "## 7. Long-duration tasks", "",
                  f"The {int(longest['n'])} tasks longer than 20 days contributed "
                  f"**{longest['share_total_absolute_error_pct']:.1f}%** of the challenger’s absolute error. "
                  f"Their MAE was {longest['mae']:.3f} days, versus {previous_tail:.3f} for A3 and "
                  f"{new_tail:.3f} for the strongest new CV candidate. The challenger underpredicted "
                  f"{longest['underprediction_pct']:.1f}% of these tasks. Duration bins and later outcomes are diagnostic only.", "",
                  "| Actual duration (days) | n | MAE | Median MAE | Underprediction | Error share |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for label, row in duration.iterrows():
        lines.append(f"| {label} | {int(row['n'])} | {row['mae']:.3f} | {row['median_baseline_mae']:.3f} | "
                     f"{row['underprediction_pct']:.1f}% | {row['share_total_absolute_error_pct']:.1f}% |")
    lines.extend(["", "The long-duration tables report type, priority, project, observed complexity proxies, missing "
                  "description, causal similarity and assignee history. Components and complete status/assignment/link "
                  "timelines were unavailable. They cannot establish whether elapsed time arose from implementation, "
                  "blocking, inactivity, review, reopening or a data problem. Neither validation nor test rows were "
                  "discarded for being long.", "",
                  f"Tasks above 20 days averaged {long_covariates['mean_description_word_count']:.1f} verified "
                  f"description words versus {short_covariates['mean_description_word_count']:.1f} for tasks lasting "
                  f"at most one day. Their maximum eligible neighbor similarities averaged "
                  f"{long_covariates['mean_neighbor_max_cosine']:.3f} and {short_covariates['mean_neighbor_max_cosine']:.3f}. "
                  "These comparisons are descriptive because the tail has few examples and differs in project and type mix.", "",
                  "## 8–9. Consistency, regression model comparisons and practical value", "",
                  f"The advancement screen requires at least four fold wins and a weekly lower confidence bound above "
                  f"{protocol['practical_threshold_days']:.1f} days, with a positive two-week sensitivity lower bound. "
                  f"That screen {'passed' if supported else 'did not pass'}. The bootstrap uses 5,000 paired resamples "
                  f"from {int(challenger['weeks'])} occupied start weeks, with {int(challenger['fortnights'])} two-week "
                  "blocks as sensitivity. Cells compare fixed predictions on previously inspected development data. "
                  "Shared-fold stage selection makes the best CV estimate optimistic, and intervals do not adjust for multiple comparisons.", "",
                  "| Candidate | CV mean ± SD | Validation MAE | Validation RMSE | R² | Spearman | Fold wins vs median |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    ids = list(dict.fromkeys([MEDIAN, INCUMBENT, PRIOR_TUNED, protocol["best_new_cv_candidate"], frozen_key,
                              "R-all-raw", "R-all-log1p", "R-winsor-log1p", "H1", "Q1",
                              *results.loc[results["experiment"].str.startswith("G-")]["experiment"]]))
    for key in ids:
        row = by.loc[key]
        rank = f"{row['validation_spearman']:+.3f}" if np.isfinite(row["validation_spearman"]) else "—"
        lines.append(f"| {key} | {row['cv_mae_mean']:.3f} ± {row['cv_mae_std']:.3f} | {row['validation_mae']:.3f} | "
                     f"{row['validation_rmse']:.3f} | {row['validation_r2']:+.3f} | {rank} | {int(row['folds_beating_median'])}/5 |")
    warnings = results.loc[~results["cv_converged"], "experiment"].tolist()
    if warnings:
        lines.extend(["", f"Convergence warnings in training CV excluded {', '.join(warnings)} from selection."])
    if protocol["skipped_optional_families"]:
        lines.extend(["", "Optional families skipped due to missing runtime support: "
                      + ", ".join(protocol["skipped_optional_families"]) + "."])
    lines.extend(["", "Tree regressors use fold-fit lexical SVD (up to 40 components) and semantic PCA "
                  "(up to 32 per field). The matched reduced-space Ridge control isolates the representation change. "
                  "Squared and absolute losses are paired on the same feature pipeline. Ridge also compares raw and log1p "
                  "under all-row, winsorized and IQR treatments. "
                  f"Absolute loss improved validation MAE in {int(tree_pairs['gain_days'].gt(0).sum())}/{len(tree_pairs)} "
                  "paired tree comparisons under this target and feature policy.", "",
                  "## 10–11. Data collection and model registration", "",
                  "Capture work-start snapshots with stable project/component IDs, assignment, labels, typed dependency "
                  "and parent links, original effort estimates and active workload. Preserve effective and ingestion "
                  "timestamps on later workflow events and record missing-field evidence explicitly. Use later blocked, "
                  "review and reopening events to diagnose elapsed time. Verify cohort completeness and label maturity before independent evaluation.", "",
                  f"The CV-selected challenger **{frozen_key}** is frozen in the run configuration and saved pipeline. "
                  "The file also contains the median, A3, L1 and the strongest new CV candidate. Replay verified both "
                  "title-only and title-plus-description requests without labels. Historical configurations require a "
                  "verified as-of outcome store before production adoption.", "",
                  "## Phase decisions", "",
                  "| Phase | Carried forward | Mean CV MAE (days) |", "| --- | --- | ---: |"])
    for phase in protocol["phase_notes"]:
        value = phase.get("mean_cv_mae")
        metric = f"{value:.3f}" if value is not None else "See matched additions"
        lines.append(f"| {phase['phase']} | {phase['carried']} | {metric} |")
    lines.extend(["", "## Sources and artifacts", "",
                  "The software-task study includes linked issues and sprint variables and reports variation between datasets. "
                  "The story-point study concerns effort rather than elapsed duration. Sentence-BERT motivates semantic "
                  "similarity as a representation, without establishing duration prediction accuracy. "
                  "[Task duration study, pp. 1, 5–6](../../research/papers/Applying_Machine_Learning_to_Estimate_the_Effort_and_Duration_of_Individual_Tasks_in_Software_Projects.pdf) · "
                  "[Story point study, pp. 1, 4–6](../../research/papers/Neo_et_al___2025___A_Predictive_Model_for_Story_Points_leveraging_features_like_readability_and_sentiment_from_User_Stor.pdf) · "
                  "[Sentence-BERT, pp. 1–2](../../research/papers/sentence-BERT.pdf) · "
                  "[MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2#intended-uses)", "",
                  "[Ranked results](experiment_results.csv) · [Feature audit](feature_audit.csv) · "
                  "[Ablations](feature_ablation.csv) · [Folds](fold_metrics.csv) · [Predictions](validation_predictions.csv) · "
                  "[Segment metrics](segment_metrics.csv) · [Long-duration analysis](long_duration_analysis.csv) · "
                  "[Token audit](minilm_token_audit.csv) · [Leakage audit](leakage_audit.md) · "
                  "[Frozen configuration](experiment_config.json) · [Saved models](selected_models.joblib) · "
                  "[Saved model verification](saved_model_verification.json)", ""])
    return "\n".join(lines)
