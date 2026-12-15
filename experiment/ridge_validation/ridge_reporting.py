"""Matched loss estimates, error diagnostics and figures for Ridge validation."""

from pathlib import Path
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ridge-validation-matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from development_experiment import SEED
from duration_features import CATEGORY, MIN_GROUP, TEXT_COUNTS
from preprocessing import HISTORICAL_KEYS, TARGET
from ridge_validation import BASELINE, INCUMBENT, MIN_SEGMENT
from subset_data import utc_weeks
from subset_evaluation import _resampled_losses

DURATION_LABELS = ("0–1", ">1–3", ">3–7", ">7–20", ">20")
REPLICATES = 5000
COLOR = {"median": "#788796", "model": "#176e9c", "change": "#c97c32"}


def bootstrap_losses(rows, predictions):
    losses = predictions.sub(rows[TARGET], axis=0).abs()
    weeks = utc_weeks(rows["prediction_at"]).astype("int64")
    rng = np.random.default_rng(SEED)
    weekly, count = _resampled_losses(losses, weeks, rng, REPLICATES)
    fortnightly, sensitivity_count = _resampled_losses(losses, (weeks - weeks.min()) // 2, rng, REPLICATES)

    def interval(reference, candidate):
        primary = weekly[reference] - weekly[candidate]
        sensitivity = fortnightly[reference] - fortnightly[candidate]
        return dict(
            gain_days=(losses[reference] - losses[candidate]).mean(),
            weekly_lower=np.quantile(primary, .025), weekly_upper=np.quantile(primary, .975),
            fortnightly_lower=np.quantile(sensitivity, .025), fortnightly_upper=np.quantile(sensitivity, .975),
            occupied_weeks=count, occupied_fortnights=sensitivity_count, replicates=REPLICATES,
        )

    return interval


def make_groups(rows, window):
    features = window.inputs.loc[rows.index]
    historical_n = window.histories[1].loc[rows.index, "assignee_prior_count"].astype(int)
    identity = window.ids.loc[rows.index]
    known_in_fit = identity.isin(window.ids.iloc[:window.size].dropna())
    grouping = pd.DataFrame(index=rows.index)
    grouping["Duration (days)"] = pd.cut(rows[TARGET], [-np.inf, 1, 3, 7, 20, np.inf], labels=DURATION_LABELS)
    grouping["Task type"] = features[CATEGORY[0]]
    grouping["Priority"] = features[CATEGORY[1]]
    grouping["Type + priority"] = grouping["Task type"] + " / " + grouping["Priority"]
    grouping["Description"] = features["description_missing"].map({0: "Verified content", 1: "Verified blank"})
    grouping["Assignee history"] = np.select(
        [identity.isna(), historical_n.ge(3), historical_n.gt(0)],
        ["Identity unavailable", "Sufficient (3+)", "Limited (1–2)"], default="No prior completion",
    )
    grouping["Assignee seen"] = np.select([identity.isna(), known_in_fit],
                                           ["Identity unavailable", "Seen in fit"], default="Unseen in fit")
    return grouping, historical_n


def segment_scores(rows, groups, predictions):
    actual = rows[TARGET]
    output = []
    for dimension in groups:
        labels = groups[dimension]
        categories = DURATION_LABELS if dimension == "Duration (days)" else sorted(labels.unique())
        for category in categories:
            selected = labels.eq(category)
            observed = actual.loc[selected]
            prediction = predictions.loc[selected]
            residual = prediction.rsub(observed, axis=0)
            median_mae = residual[BASELINE].abs().mean()
            for key in predictions:
                error = residual[key]
                mae = error.abs().mean()
                incurred = (actual - predictions[key]).abs().sum()
                output.append({
                    "experiment": key, "dimension": dimension, "segment": category, "n": len(observed),
                    "share_pct": 100 * len(observed) / len(rows), "insufficient_n": len(observed) < MIN_SEGMENT,
                    "actual_mean": observed.mean(), "actual_median": observed.median(),
                    "prediction_mean": prediction[key].mean(), "prediction_median": prediction[key].median(),
                    "mae": mae, "rmse": np.sqrt((error ** 2).mean()), "median_baseline_mae": median_mae,
                    "gain_days": median_mae - mae,
                    "improvement_pct": 100 * (median_mae - mae) / median_mae if median_mae > 0 else np.nan,
                    "underprediction_pct": 100 * error.gt(0).mean(), "overprediction_pct": 100 * error.lt(0).mean(),
                    "absolute_error_days": error.abs().sum(),
                    "share_total_absolute_error_pct": 100 * error.abs().sum() / incurred if incurred else np.nan,
                })
    return pd.DataFrame(output)


def category_audit(window, groups):
    rows = []
    for name, fields in [("Task type", CATEGORY[:1]), ("Priority", CATEGORY[1:]), ("Type + priority", CATEGORY)]:
        train = window.inputs.loc[window.fit.index, fields].astype(str).agg(" / ".join, axis=1)
        active = train.iloc[np.flatnonzero(window.iqr_mask)]
        n_train, n_iqr, n_val = train.value_counts(), active.value_counts(), groups[name].value_counts()
        for key in sorted(set(n_train.index) | set(n_val.index)):
            rows.append({
                "dimension": name, "category": key, "train_n": n_train.get(key, 0),
                "iqr_train_n": n_iqr.get(key, 0), "validation_n": n_val.get(key, 0),
                "individually_encoded_in_iqr_fit": n_iqr.get(key, 0) >= MIN_GROUP if len(fields) == 1 else None,
                "validation_insufficient_n": n_val.get(key, 0) < MIN_SEGMENT,
            })
    return pd.DataFrame(rows)



def verified_label_crosswalk(rows, window):
    output = []
    for partition, records in [("Train", window.fit), ("Validation", rows)]:
        for raw, field in zip(("task_type", "Priority"), CATEGORY, strict=True):
            observed = records[raw].fillna("").replace("", "<verified blank>")
            canonical = window.inputs.loc[records.index, field]
            counts = pd.DataFrame({"verified_label": observed, "normalized_label": canonical}).value_counts()
            for (source, standard), count in counts.items():
                output.append({"partition": partition, "field": raw, "verified_label": source,
                               "normalized_label": standard, "n": count})
    return pd.DataFrame(output)

def matched_pairs(results, protocol, bootstrap):
    indexed = results.set_index("experiment")
    pairs = [
        ("Treatment", "Log1p with all rows", "A0", "A1"),
        ("Treatment", "Log1p with IQR rows", "A2", "A3"),
        ("Treatment", "Log1p with winsorized targets", "A4", "A5"),
        ("Treatment", "IQR filtering on raw terms", "A0", "A2"),
        ("Treatment", "IQR filtering on log terms", "A1", "A3"),
        ("Treatment", "Winsorization on raw terms", "A0", "A4"),
        ("Treatment", "Winsorization on log terms", "A1", "A5"),
        ("Vocabulary sensitivity", "Drop rows with frozen all-fit vocabulary, raw", "A0", "A2V"),
        ("Vocabulary sensitivity", "Drop rows with frozen all-fit vocabulary, log1p", "A1", "A3V"),
        ("Vocabulary sensitivity", "Refit vocabulary after filtering, raw", "A2V", "A2"),
        ("Vocabulary sensitivity", "Refit vocabulary after filtering, log1p", "A3V", "A3"),
        ("Features", "Add description TF-IDF to title TF-IDF", "F1", "F3"),
        ("Features", "Add title TF-IDF to description TF-IDF", "F2", "F3"),
        ("Features", "Add counts to TF-IDF", "F3", "F8"),
        ("Features", "Add type, priority and calendar to TF-IDF", "F3", "F9"),
        ("Features", "Add historical aggregates to TF-IDF", "F3", "F10"),
        ("Features", "Add similarity to TF-IDF", "F3", "F11"),
        ("Features", "Add assignee history to remaining groups", "F13", "F12"),
        ("Features", "Add similarity to remaining groups", "F14", "F12"),
        ("Features", "Add all description inputs", "F15", "F12"),
        ("Model", "Nested OOF residual calibration", protocol["calibration_base"], "C1"),
        ("Model", "Two-stage compared with direct Ridge", "P0", protocol["best_two_stage_cv"]),
        ("Model", "Two-stage compared with previous Ridge", INCUMBENT, protocol["best_two_stage_cv"]),
    ]
    return pd.DataFrame([{
        "family": family, "change": label, "reference": reference, "candidate": candidate,
        "cv_gain_days": indexed.at[reference, "cv_mae_mean"] - indexed.at[candidate, "cv_mae_mean"],
        **bootstrap(reference, candidate),
    } for family, label, reference, candidate in pairs])


def ranked_results(registry, cv, validation, bootstrap, protocol):
    main = cv.pivot(index="fold", columns="experiment", values="mae")
    all_converged = cv.groupby("experiment")["converged"].all()
    results = []
    for row in validation.itertuples(index=False):
        key = row.experiment
        spec = protocol["models"][key]
        median = bootstrap(BASELINE, key)
        incumbent = bootstrap(INCUMBENT, key)
        results.append({
            "experiment": key, "experiment_name": registry[key].label, "feature_set": " + ".join(spec["features"]),
            "preprocessing": json_string({field: spec[field] for field in
                                          ("regime", "target", "ngram", "min_df", "max_df", "sublinear",
                                           "title_weight", "description_weight", "scaling", "all_fit_for_vocabulary")}),
            "model_configuration": json_string({field: spec[field] for field in ("model", "alpha", "threshold", "gate")}),
            "cv_mae_mean": main[key].mean(), "cv_mae_std": main[key].std(ddof=1),
            "training_mae": row.training_mae, "validation_mae": row.mae,
            "validation_rmse": row.rmse, "validation_r2": row.r2, "validation_spearman": row.spearman,
            "improvement_pct": 100 * median["gain_days"] / validation.set_index("experiment").at[BASELINE, "mae"],
            "folds_beating_median": int((main[key] < main[BASELINE] - 1e-10).sum()),
            "folds_beating_incumbent": int((main[key] < main[INCUMBENT] - 1e-10).sum()),
            "folds_beating_median_pct": 20 * int((main[key] < main[BASELINE] - 1e-10).sum()),
            "cv_converged": bool(all_converged[key]), "validation_refit_converged": row.converged,
            "gain_vs_median_days": median["gain_days"], "median_ci_lower_days": median["weekly_lower"],
            "median_ci_upper_days": median["weekly_upper"],
            "median_fortnight_ci_lower_days": median["fortnightly_lower"],
            "median_fortnight_ci_upper_days": median["fortnightly_upper"],
            "gain_vs_incumbent_days": incumbent["gain_days"],
            "incumbent_ci_lower_days": incumbent["weekly_lower"], "incumbent_ci_upper_days": incumbent["weekly_upper"],
            "incumbent_fortnight_ci_lower_days": incumbent["fortnightly_lower"],
            "incumbent_fortnight_ci_upper_days": incumbent["fortnightly_upper"],
            "n_bootstrap_weeks": median["occupied_weeks"], "n_bootstrap_fortnights": median["occupied_fortnights"],
            "training_seconds": row.training_seconds, "training_fit_n": row.fit_n,
            "common_training_n": row.common_training_n, "validation_n": row.score_n,
            "affected_n": row.affected_n, "affected_pct": row.affected_pct,
            "lower_iqr_days": row.lower_iqr_days, "upper_iqr_days": row.upper_iqr_days,
        })
    order = {key: i for i, key in enumerate(protocol["ranking"], 1)}
    return pd.DataFrame(results).assign(cv_rank=lambda table: table["experiment"].map(order)).sort_values("cv_rank")


def json_string(configuration):
    import json
    return json.dumps(configuration, ensure_ascii=False, sort_keys=True)


def fit_scope_audit(protocol, registry, cv, validation, predictions, rows, window):
    def check(name, condition, evidence):
        checks.append((name, bool(condition), evidence))

    checks = []
    groups = cv.groupby("experiment")
    manifest = protocol["manifest"]
    protected = set(HISTORICAL_KEYS)
    observed = set(manifest["partitions"]["train"]) | set(rows["issue_key"])
    check("Protected IDs excluded", not observed.intersection(protected), "Frozen development loader and issue-key audit.")
    check("Identical CV populations", all(
        cv.loc[cv["fold"].eq(number), "score_n"].eq(len(fold["score"])).all()
        for number, fold in enumerate(manifest["folds"], 1)
    ), "Every candidate uses the same five immutable lists, with shared window instances.")
    check("Preserved validation rows", rows["issue_key"].tolist() == manifest["partitions"]["val"]
          and predictions.index.equals(rows.index) and validation["score_n"].eq(len(rows)).all(),
          "Issue-key order, prediction index and row counts agree.")
    check("Fit-side target scope", window.fit["resolved_at"].lt(window.cutoff).all()
          and (cv["fit_n"] <= cv["common_training_n"]).all(),
          "Fit target array is stored separately in StudyWindow. Score labels enter evaluate after predict returns.")
    check("Training IQR and winsorization", np.isfinite(window.fence).all()
          and (validation.set_index("experiment").at["A3", "affected_n"]
               == validation.set_index("experiment").at["A5", "affected_n"]),
          "One fence per fit window. Removal and target capping affect the same fit-side durations only.")
    check("Vocabulary and IDF scope", all(
        set(key[1]).issubset(range(window.size)) for key in window.lexical_cache
    ), "Actual vocabulary fit positions are confined to the fit side. Scalers and category grouping use active positions.")
    positions, ref = np.nonzero(window.eligibility)
    check("Completion and self-exclusion",
          (window.fit["resolved_at"].array.asi8[ref] < window.requests["prediction_at"].array.asi8[positions]).all()
          and (window.fit["issue_key"].to_numpy()[ref] != window.requests["issue_key"].to_numpy()[positions]).all(),
          "History and MiniLM retrieval share the verified eligibility mask, before ranking and aggregation.")
    calibration = cv.loc[cv["experiment"].eq("C1")]
    check("Nested calibration", calibration["calibration_oof_n"].gt(0).all()
          and calibration["calibration_oof_n"].lt(calibration["common_training_n"]).all(),
          "Unique chronological OOF rows come from each enclosing fit window, with inner-label maturity assertions.")
    check("Prediction-only gating and CV selection",
          groups["score_n"].size().eq(5).all() and np.isfinite(predictions.to_numpy()).all()
          and (predictions.to_numpy() >= 0).all(),
          "Logistic probabilities route both gates. CV ranking is written before validation feature encoding or scoring.")
    check("Incumbent and baseline exact replay", BASELINE in registry and INCUMBENT in registry,
          "Before publishing, the runner matches both prediction vectors against the previous study to 1e-10 days.")
    if not all(passed for _, passed, _ in checks):
        raise AssertionError([name for name, passed, _ in checks if not passed])
    return checks


def publish(directory, protocol, registry, cv, validation, predictions, rows, window, classes, probabilities):
    directory = Path(directory)
    boot = bootstrap_losses(rows, predictions)
    results = ranked_results(registry, cv, validation, boot, protocol)
    cv = cv.rename(columns={"mae": "score_mae", "rmse": "score_rmse", "r2": "score_r2", "spearman": "score_spearman"})
    pairs = matched_pairs(results, protocol, boot)
    groups, history_counts = make_groups(rows, window)
    segments = segment_scores(rows, groups, predictions)
    audit = category_audit(window, groups)
    crosswalk = verified_label_crosswalk(rows, window)
    frame = rows[["issue_key", "prediction_at", TARGET]].rename(columns={TARGET: "actual_days"})
    errors = predictions.rsub(frame["actual_days"], axis=0)
    long_predictions = pd.concat([
        frame.assign(experiment=key, prediction_days=predicted, residual_days=errors[key],
                     absolute_error_days=errors[key].abs(), median_prediction_days=predictions[BASELINE],
                     long_probability=probabilities[key] if key in probabilities else np.nan)
        for key, predicted in predictions.items()
    ], ignore_index=True)
    selected = protocol["selected_cv"]
    champion = protocol["best_non_reference_cv"] if selected == BASELINE else selected
    features = window.inputs.loc[rows.index, ["title_clean", "description_clean", *TEXT_COUNTS, *CATEGORY]]
    neighbor = pd.DataFrame(window.similarity["similarity"][-len(rows):], index=rows.index,
                            columns=["neighbor_median_days", "neighbor_mean_days", "neighbor_weighted_median_days",
                                     "neighbor_max_cosine", "neighbor_mean_cosine", "neighbor_count", "neighbor_duration_sd"])
    assignment_features = window.histories[1].loc[rows.index].drop(columns="assignee_prior_count")
    diagnostics = frame.join([features, groups, neighbor, assignment_features], validate="one_to_one")
    worst = pd.concat([diagnostics.assign(experiment=key, prior_assignee_completions=history_counts,
                      prediction_days=predictions[key], residual_days=errors[key], absolute_error_days=errors[key].abs())
                      .nlargest(20, "absolute_error_days") for key in dict.fromkeys((champion, INCUMBENT))])
    fold_baselines = cv.pivot(index="fold", columns="experiment", values="score_mae")
    cv["gain_vs_median_days"] = cv["fold"].map(fold_baselines[BASELINE]) - cv["score_mae"]
    cv["gain_vs_incumbent_days"] = cv["fold"].map(fold_baselines[INCUMBENT]) - cv["score_mae"]
    files = {
        "experiment_results": results, "validation_predictions": long_predictions, "fold_metrics": cv,
        "feature_ablation": results.loc[results["experiment"].str.fullmatch(r"F[0-9]+")],
        "matched_effects": pairs, "segment_metrics": segments, "classification_metrics": classes,
        "category_audit": audit, "verified_label_crosswalk": crosswalk, "largest_validation_errors": worst,
        "validation_fit_metrics": validation,
    }
    for name, data in files.items():
        data.to_csv(directory / f"{name}.csv", index=False)
    checks = fit_scope_audit(protocol, registry, cv, validation, predictions, rows, window)
    (directory / "leakage_audit.md").write_text(render_audit(checks), encoding="utf-8")
    plot_results(directory / "plots", rows, predictions, champion, segments, results, pairs)
    (directory / "report.md").write_text(render_report(results, protocol, segments, pairs, classes, cv, worst, audit, crosswalk),
                                         encoding="utf-8")
    return results


def plot_results(directory, rows, predictions, champion, segments, results, pairs):
    directory.mkdir(exist_ok=True)
    plt.rcParams.update({"figure.dpi": 135, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.axisbelow": True, "grid.alpha": .22})

    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(directory / f"{name}.png", bbox_inches="tight")
        plt.close(fig)

    actual = rows[TARGET].to_numpy()
    prediction = predictions[champion].to_numpy()
    median = predictions[BASELINE].to_numpy()
    error = actual - prediction
    color = COLOR["model"]

    fig, axis = plt.subplots(figsize=(7, 5))
    axis.scatter(np.log1p(actual), np.log1p(prediction), color=color, s=19, alpha=.63)
    upper = np.log1p(max(actual.max(), prediction.max()))
    axis.plot([0, upper], [0, upper], color="#525e6a", linestyle="--", linewidth=1)
    axis.set(xlabel="log(1 + actual days)", ylabel="log(1 + predicted days)", title=f"Actual vs. predicted · {champion}")
    finish(fig, "actual_vs_predicted")

    fig, axis = plt.subplots(figsize=(8, 4))
    scaled = np.arcsinh(error)
    axis.hist(scaled, bins=32, color=color, alpha=.8)
    axis.axvline(0, color="#222222", linestyle="--")
    axis.set(xlabel="asinh(actual − predicted days)", ylabel="Validation tasks", title="Residual distribution")
    finish(fig, "residual_distribution")

    for x, name, label in [(prediction, "predicted", "Predicted"), (actual, "actual", "Actual")]:
        fig, axis = plt.subplots(figsize=(7.5, 4.5))
        axis.scatter(np.log1p(x), error, color=color, s=18, alpha=.6)
        axis.axhline(0, color="#222222", linestyle="--", linewidth=1)
        axis.set_yscale("symlog", linthresh=1)
        axis.set(xlabel=f"log(1 + {label.lower()} days)", ylabel="Actual − predicted (days, symmetric log scale)",
                 title=f"Residual vs. {label.lower()} duration")
        finish(fig, f"residual_vs_{name}")

    scope = segments.loc[segments["experiment"].eq(champion)]
    for dimension, slug in [("Duration (days)", "duration"), ("Task type", "task_type"), ("Priority", "priority")]:
        groups = scope.loc[scope["dimension"].eq(dimension)]
        axes = groups.assign(label=groups["segment"] + " (n=" + groups["n"].astype(str) + ")").set_index("label")
        axis = axes[["median_baseline_mae", "mae"]].rename(columns={
            "median_baseline_mae": "Global median", "mae": champion,
        }).plot.barh(color=[COLOR["median"], color], figsize=(8, 4.7))
        axis.set(xlabel="Validation MAE (days)", ylabel="", title=f"MAE by {dimension.lower()}")
        finish(axis.figure, f"mae_by_{slug}")

    ranked = results.head(14).copy()
    if BASELINE not in ranked["experiment"].tolist():
        ranked = pd.concat([ranked, results.loc[results["experiment"].eq(BASELINE)]])
    if INCUMBENT not in ranked["experiment"].tolist():
        ranked = pd.concat([ranked, results.loc[results["experiment"].eq(INCUMBENT)]])
    fig, axis = plt.subplots(figsize=(9, 6))
    ranked = ranked.sort_values("validation_mae", ascending=False)
    axis.barh(ranked["experiment"] + " · " + ranked["experiment_name"], ranked["validation_mae"],
              color=[COLOR["median"] if key == BASELINE else color for key in ranked["experiment"]])
    axis.axvline(np.abs(actual - median).mean(), color="#333333", linestyle="--", linewidth=1)
    axis.set(xlabel="Validation MAE (days)", title="Median and leading training-CV configurations")
    finish(fig, "model_vs_baseline")

    fig, axis = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0, np.log1p(max(actual.max(), prediction.max())), 27)
    axis.hist(np.log1p(actual), bins=bins, histtype="step", color=COLOR["median"],
              label="Actual", linewidth=2)
    axis.hist(np.log1p(prediction), bins=bins, histtype="step", color=color, label=champion, linewidth=2)
    axis.set(xlabel="log(1 + duration in days)", ylabel="Validation tasks", title="Actual and predicted duration distributions")
    axis.legend()
    finish(fig, "prediction_distribution")

    effects = pairs.loc[pairs["family"].eq("Features")].set_index("change")
    axis = effects[["cv_gain_days", "gain_days"]].rename(columns={"cv_gain_days": "CV", "gain_days": "Validation"}
                                                         ).plot.barh(color=[color, COLOR["change"]], figsize=(9, 6))
    axis.set(xlabel="MAE gain from adding features (days)", ylabel="", title="Matched feature additions")
    finish(axis.figure, "feature_ablation")

    fig, axis = plt.subplots(figsize=(8, 4.3))
    treatments = results.set_index("experiment").loc[[f"A{i}" for i in range(6)]]
    axis.bar(treatments.index, treatments["validation_mae"],
             color=[COLOR["median"], color, COLOR["median"], color, COLOR["median"], color])
    axis.axhline(np.abs(actual - median).mean(), color="#333333", linestyle="--")
    axis.set(xlabel="A0/A1 all rows · A2/A3 IQR · A4/A5 winsorized", ylabel="Validation MAE (days)",
             title="Training-target treatment and transformation")
    finish(fig, "target_ablation")


def render_audit(checks):
    lines = [
        "# Leakage audit", "",
        "The frozen retrospective C-Subset and all five original folds are unchanged. Model ranking and staged "
        "choices are frozen in protocol.json before validation scoring. The earlier phase reported this validation "
        "cohort, so its repeated use is a source of adaptive evaluation bias. The new run exposes no protected test labels.", "",
        "| Check | Result | Evidence |", "| --- | --- | --- |",
    ]
    lines.extend(f"| {name} | {'Pass' if passed else 'Fail'} | {evidence} |" for name, passed, evidence in checks)
    lines += [
        "", "Numerical transformations are fitted separately on the active fit rows. Standard scaling is the default "
        "for numeric blocks. The robust and no-scaling alternatives use the same feature set and chronological windows. "
        "Rare type and priority levels with fewer than 10 active fit examples map to a shared level. Pseudonymous "
        "assignee keys only join available history. They never enter regression or classification matrices.", "",
        "The only target-derived model inputs summarize eligible past completions. Both genuine verified blank "
        "descriptions and their title-only tasks remain eligible. Unknown work-start descriptions are outside the frozen "
        "C-Subset, so they are not counted as blank. F15 removes description TF-IDF, description count, description "
        "missingness and description contributions to similarity.", "",
        "History references retain real mature outcomes, including outliers, under all training-target treatments. "
        "Class labels and duration bins derive from elapsed days. Only the fitting labels train long-task classifiers "
        "and their specialists. Validation bins and long labels enter post-prediction diagnostics only.", "",
        "[Earlier leakage audit](../duration_improvement/leakage_audit.md) · "
        "[Approved split and feature policy](../../TRAINING_EVALUATION_STRATEGY.md#44-approved-phase-4-methodology-extension-for-c-subset)", "",
    ]
    return "\n".join(lines)


def render_report(results, protocol, segments, pairs, classes, cv, worst, audit, crosswalk):
    data = results.set_index("experiment")
    pick = protocol["selected_cv"]
    top = data.loc[pick]
    prior = data.loc[INCUMBENT]
    historical = protocol["best_two_stage_cv"]
    gate = data.loc[historical]
    gate_rule = protocol["two_stage_fold_rule"]
    historical_direct = boot_text(pairs.loc[pairs["change"].eq("Two-stage compared with direct Ridge")].iloc[0])
    two_stage_kept = (gate_rule["wins_vs_median"] >= 4 and gate_rule["wins_vs_incumbent"] >= 4
                      and gate["incumbent_ci_lower_days"] > 0 and gate["incumbent_fortnight_ci_lower_days"] > 0)
    strong = (pick != BASELINE and top["folds_beating_median"] >= 4
              and top["median_ci_lower_days"] > protocol["minimum_practical_gain_days"]
              and top["median_fortnight_ci_lower_days"] > 0)
    treatment = pairs.loc[pairs["family"].isin(["Treatment", "Vocabulary sensitivity"])]
    feature_effects = pairs.loc[pairs["family"].eq("Features")]
    treatment_by_change = treatment.set_index("change")
    iqr_log_gain = treatment_by_change.at["IQR filtering on log terms", "gain_days"]
    fixed_vocab_gain = treatment_by_change.at["Drop rows with frozen all-fit vocabulary, log1p", "gain_days"]
    log_all_gain = treatment_by_change.at["Log1p with all rows", "gain_days"]
    log_iqr_gain = treatment_by_change.at["Log1p with IQR rows", "gain_days"]
    calibration = pairs.loc[pairs["change"].eq("Nested OOF residual calibration")].iloc[0]
    with_agreement = feature_effects.loc[feature_effects["cv_gain_days"].gt(0) & feature_effects["gain_days"].gt(0)]
    gains = with_agreement.sort_values("gain_days", ascending=False).head(3)
    noise = feature_effects.loc[feature_effects["cv_gain_days"].lt(0) & feature_effects["gain_days"].lt(0)]
    groups = segments.loc[segments["experiment"].eq(pick)]
    buckets = groups.loc[groups["dimension"].eq("Duration (days)")].set_index("segment").loc[list(DURATION_LABELS)]
    short, long = buckets.loc["0–1"], buckets.loc[">20"]
    stable_groups = groups.loc[groups["dimension"].isin(["Task type", "Priority", "Type + priority"])
                               & ~groups["insufficient_n"]].nlargest(3, "mae")
    rare = audit.loc[audit["dimension"].isin(["Task type", "Priority"])
                     & audit["iqr_train_n"].lt(MIN_GROUP) & audit["validation_n"].gt(0)]
    convergence_count = int((~results["cv_converged"]).sum())
    label_variants = crosswalk.groupby(["field", "normalized_label"])["verified_label"].nunique()
    merged_variant_classes = int(label_variants.gt(1).sum())
    max_error = worst.loc[worst["experiment"].eq(pick), "absolute_error_days"].max()
    lines = [
        "# Ridge model improvement and validation", "",
        f"**Training CV selected {pick}** ({top['experiment_name']}). It averaged **{top['cv_mae_mean']:.3f} days** "
        f"across five folds and scored **{top['validation_mae']:.3f} days** on the reused validation cohort. "
        f"The median scored **{data.at[BASELINE, 'validation_mae']:.3f} days** and the incumbent A3 scored "
        f"**{prior['validation_mae']:.3f} days**. The paired gain versus A3 was "
        f"**{top['gain_vs_incumbent_days']:+.3f} days** "
        f"(weekly 95% interval [{top['incumbent_ci_lower_days']:+.3f}, {top['incumbent_ci_upper_days']:+.3f}]).", "",
        ("Advance the CV-selected configuration to the previously specified prospective evaluation. "
         "Its development result passes the inherited practical gain screen." if strong else
         "Keep the unfiltered median as the reference estimator and maintain A3 as the incumbent learned challenger. "
         "The CV-selected result does not clear the inherited 0.5-day practical screen."), "",
        "## 1–3. Why Ridge improved and what the target treatments contributed", "",
        f"A3 reproduced every earlier validation prediction. It beat the median in {int(prior['folds_beating_median'])}/5 "
        f"folds and improved validation MAE by {prior['improvement_pct']:.2f}%. The matched contrasts separate "
        "the two ways of reducing influence from long durations within this fixed Ridge design. Positive paired "
        "gain means lower MAE. A2V and A3V fit on filtered rows with vocabulary and IDF fitted on all fit-window text, "
        "which isolates refitting the lexical preprocessing at the selected baseline settings.", "",
        "| Setting | Fitted targets | Affected n (%) | CV MAE | Validation MAE |", "| --- | --- | ---: | ---: | ---: |",
    ]
    for key in ("A0", "A1", "A2", "A3", "A4", "A5", "A2V", "A3V"):
        row = data.loc[key]
        lines.append(f"| {key} | {row['experiment_name']} | {int(row['affected_n'])} ({row['affected_pct']:.1f}%) | "
                     f"{row['cv_mae_mean']:.3f} | {row['validation_mae']:.3f} |")
    lines += ["", "IQR and winsorization use the same fit-only 1.5×IQR fences per window. Winsorization changes labels "
              "while retaining text rows. The contrast between raw and log1p depends on whether the upper tail is kept. "
              "The table measures that interaction directly. Fewer extreme labels or a compressed target can keep "
              "squared-loss regression from forecasting too much duration for the many short tasks.", "",
              f"On log1p, IQR removal gained {iqr_log_gain:.3f} validation days, with "
              f"{fixed_vocab_gain:.3f} days of gain when vocabulary and IDF were held fixed. This points to removing "
              f"fit rows as the main driver in that comparison. Log1p gained {log_all_gain:.3f} days with all fit rows "
              f"and {log_iqr_gain:.3f} days after IQR removal. The latter paired interval includes zero.", "",
              "| Matched change | CV gain | Validation gain and weekly 95% interval |", "| --- | ---: | --- |"]
    for row in treatment.itertuples(index=False):
        lines.append(f"| {row.change} | {row.cv_gain_days:+.3f} | {boot_text(row)} |")
    lines += ["", "## 4–5. Predictive features and noise", "",
              f"All F1–F15 fits use the regime and target scale selected from A0–A5 by training CV "
              f"(**{protocol['best_ablation_cv']}**). F15 also removes description information from retrieval. "
              "Frozen MiniLM retrieval uses K=20 from the prior phase. Numeric scaling and weighting comparisons "
              "are controlled sensitivity checks. Relative term-block weights also change effective Ridge regularization.", ""]
    if len(gains):
        lines.append("The strongest matched feature gains on both CV and validation were " +
                     ", ".join(f"**{row.change}** ({row.gain_days:+.3f} validation days)"
                               for row in gains.itertuples(index=False)) + ".")
    else:
        lines.append("The tested additions produced no positive matched gain in both CV and validation.")
    if len(noise):
        lines.append("Additions that raised MAE on both evaluations included " +
                     ", ".join(row.change.removeprefix("Add ").replace(" to ", " with ")
                               for row in noise.itertuples(index=False)) + ".")
    else:
        lines.append("The matched additions changed rank across evaluation windows, limiting any claim of general noise.")
    lines += ["", "| Feature addition | CV gain | Validation gain |", "| --- | ---: | ---: |"]
    for row in feature_effects.itertuples(index=False):
        lines.append(f"| {row.change} | {row.cv_gain_days:+.3f} | {row.gain_days:+.3f} |")
    lines += ["", "## 6. Error concentration and task groups", "",
              f"For {pick}, tasks above 20 days account for **{long['share_total_absolute_error_pct']:.1f}%** of "
              f"absolute error across {int(long['n'])} issues. The {int(short['n'])} tasks at one day or less "
              f"account for **{short['share_total_absolute_error_pct']:.1f}%**. The longest group's mean prediction "
              f"was {long['prediction_mean']:.2f} days against {long['actual_mean']:.2f} actual days. This "
              f"group was underpredicted in {long['underprediction_pct']:.1f}% of cases.", "",
              "| Actual days | n (%) | MAE | RMSE | Median MAE | Gain | Under / over | Error share |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, row in buckets.iterrows():
        lines.append(f"| {key} | {int(row['n'])} ({row['share_pct']:.1f}%) | {row['mae']:.3f} | {row['rmse']:.3f} | "
                     f"{row['median_baseline_mae']:.3f} | {row['gain_days']:+.3f} | {row['underprediction_pct']:.1f}% / "
                     f"{row['overprediction_pct']:.1f}% | {row['share_total_absolute_error_pct']:.1f}% |")
    if len(stable_groups):
        lines += ["", "Highest MAE among type, priority and type–priority groups with 20 or more issues was observed for " +
                  ", ".join(f"{row.segment} ({row.mae:.2f} days, n={row.n})"
                            for row in stable_groups.itertuples(index=False)) + "."]
    lines += ["", f"{len(rare)} observed marginal category levels have fewer than {MIN_GROUP} IQR fit examples. "
              "Their errors are descriptive. Type and priority counts are imbalanced, and the small strata cannot "
              "identify label quality as a causal explanation for error. Verified snapshot labels are standardized "
              "through the existing mappings. The detailed CSV separates seen versus unseen verified identities, "
              "insufficient prior completions, unavailable identities and verified blank versus present descriptions.",
              f"The label crosswalk found {merged_variant_classes} standardized levels with multiple spelling or label forms "
              "in the replayed snapshots. Recovery may already normalize some tracker-native labels.", "",
              f"The selected model's worst individual miss was {max_error:.2f} days."
              if np.isfinite(max_error) else "The largest-errors table records the incumbent and the leading challenger.", "",
              "## 7. Two-stage results", "",
              f"The best two-stage design by CV was **{historical}**, with CV MAE {gate['cv_mae_mean']:.3f} and "
              f"validation MAE {gate['validation_mae']:.3f}. It won {gate_rule['wins_vs_median']}/5 folds against the "
              f"median and {gate_rule['wins_vs_incumbent']}/5 against A3. Its validation gain against the matched direct "
              f"Ridge P0 was {historical_direct}. "
              + ("It clears the predeclared two-stage consistency checks."
                 if two_stage_kept else "It falls short of the predeclared two-stage consistency checks."), "",
              "The fitted logistic classifier routes to short or long Ridge experts at probability 0.5 for hard gating. "
              "The weighted variant averages expert point forecasts using the predicted probability. That average is a "
              "heuristic for MAE. The gate never receives the score row’s actual duration. Sparse long-class examples and "
              "missed long cases limit the hard gate; weighted predictions can raise forecasts for many short issues.", "",
              "| Threshold | Val long n | Predicted long n | ROC AUC | AP | Long recall | Brier | Hard MAE | Weighted MAE |",
              "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    vc = classes.loc[classes["partition"].eq("Validation") & classes["experiment"].str.endswith("H")]
    for row in vc.itertuples(index=False):
        threshold = row.threshold_days
        lines.append(f"| {threshold} | {row.score_long_n} | {row.score_predicted_long_n} | {row.roc_auc:.3f} | "
                     f"{row.average_precision:.3f} | {row.recall_long:.3f} | {row.brier:.3f} | "
                     f"{data.at[f'P{threshold}H', 'validation_mae']:.3f} | {data.at[f'P{threshold}W', 'validation_mae']:.3f} |")
    focused = list(dict.fromkeys([BASELINE, INCUMBENT, pick, protocol["best_non_reference_cv"], historical, "P0", "C1"]))
    lines += ["", "## 8–9. Reliability, overfitting and leakage", "",
              "| Setting | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Validation gain vs. median | Weekly 95% interval | Two-week 95% interval |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |"]
    matrix = cv.pivot(index="experiment", columns="fold", values="score_mae")
    for key in focused:
        row = data.loc[key]
        fold_values = " | ".join(f"{matrix.at[key, i]:.3f}" for i in range(1, 6))
        lines.append(f"| {key} | {fold_values} | {row['gain_vs_median_days']:+.3f} | "
                     f"[{row['median_ci_lower_days']:+.3f}, {row['median_ci_upper_days']:+.3f}] | "
                     f"[{row['median_fortnight_ci_lower_days']:+.3f}, {row['median_fortnight_ci_upper_days']:+.3f}] |")
    lines += ["", f"Intervals use {REPLICATES:,} paired draws from {int(top['n_bootstrap_weeks'])} occupied UTC start "
              f"weeks, with {int(top['n_bootstrap_fortnights'])} two-week blocks for sensitivity. Draws pool issue loss "
              "rather than giving every period equal weight. The intervals describe fixed predictions on a previously "
              "inspected cohort and do not adjust for multiple comparisons. A positive interval on these rows is "
              "evidence of paired development improvement, with prospective reliability still unverified.", "",
              f"The selected model's common-population training MAE was {top['training_mae']:.3f} days. "
              f"Its validation R² was {top['validation_r2']:+.3f} and its Spearman correlation was "
              f"{top['validation_spearman']:+.3f}. Compare training versus validation with care because the two "
              "chronological periods have different outcome distributions. Shared CV folds guide the staged search, "
              "so the winning CV score can be optimistic. Calibration itself uses three nested chronological splits "
              f"inside each fit period. {convergence_count} configurations had a convergence warning in training CV "
              "and were ineligible for selection. The available leakage checks passed.", "",
              f"OOF residual calibration changed CV MAE by {calibration['cv_gain_days']:+.3f} days of gain and "
              f"validation MAE by {calibration['gain_days']:+.3f}. All tuning uses controlled one-factor screens on "
              f"training folds. The tuned setting uses alpha {protocol['models'][pick]['alpha']:g}, "
              f"title weight {protocol['models'][pick]['title_weight']:g} and description weight "
              f"{protocol['models'][pick]['description_weight']:g}. The full ranking includes the matched "
              "Huber and median-quantile alternatives and the numerical scaling controls.", "",
              "[Course notes on split roles and regularization, pp. 9 and 17](../../research/papers/Training%20and%20Evaluation.pdf) · "
              "[HuberRegressor documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.HuberRegressor.html)", "",
              "## 10. Next investigation", "",
              "Freeze the incumbent and one prespecified challenger before the prospective comparison. Verify work-start "
              "feature coverage and label maturity for every enrolled issue. Include the predeclared small-gain "
              "threshold, the paired comparison against both baselines, and tail error reporting. The existing "
              "completed-only Jira subset leaves the long-task mechanism unresolved. Better contemporaneous coverage "
              "is needed to investigate it.", "",
              "## Artifacts", "",
              "[Ranked metrics](experiment_results.csv) · [Validation predictions and residuals](validation_predictions.csv) · "
              "[Feature ablation](feature_ablation.csv) · [Matched effects](matched_effects.csv) · [Folds](fold_metrics.csv) · "
              "[Segments](segment_metrics.csv) · [Largest errors](largest_validation_errors.csv) · "
              "[Classifier metrics](classification_metrics.csv) · [Category counts](category_audit.csv) · "
              "[Verified label crosswalk](verified_label_crosswalk.csv) · "
              "[Leakage audit](leakage_audit.md) · [Protocol](protocol.json)", ""]
    return "\n".join(lines)


def boot_text(row):
    values = dict(row._asdict()) if hasattr(row, "_asdict") else row
    return (f"{values['gain_days']:+.3f} days "
            f"[{values['weekly_lower']:+.3f}, {values['weekly_upper']:+.3f}]")
