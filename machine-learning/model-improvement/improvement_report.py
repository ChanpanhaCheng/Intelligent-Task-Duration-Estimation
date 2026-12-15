"""Export diagnostics and plots for the duration experiment."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from duration_experiments import BASELINE, ESTIMATORS, SEED, TARGET, fit_candidate, write_json
from improvement_features import FEATURES, NUMERIC, FeatureBlocks, assemble, embed, predict_days, with_history

SPLIT_COLORS = {"train": "#256b87", "val": "#cc7a29", "test": "#587b44"}
FAMILY_COLORS = ["#256b87", "#a04b6d", "#cc7a29", "#587b44"]
BASE_COLOR = "#515762"


def group_summary(frame, key):
    return frame.groupby(key)[TARGET].agg(rows="size", median_days="median", mean_days="mean").sort_values(
        ["rows", "median_days"], ascending=False,
    )


def finish(figure, plots, filename):
    figure.tight_layout()
    figure.savefig(plots / f"{filename}.png", dpi=145, bbox_inches="tight")
    plt.close(figure)


def eda(run, results, plots):
    train = run.splits["train"]
    development = run.development
    q1, q3 = train[TARGET].quantile([0.25, 0.75])
    fence = float(q3 + 1.5 * (q3 - q1))
    descriptions = []
    for name, rows in run.splits.items():
        duration = rows[TARGET]
        descriptions.append({
            "split": name, "rows": len(rows), "first_start_utc": rows["prediction_at"].min(),
            "last_start_utc": rows["prediction_at"].max(), "mean_days": duration.mean(),
            "median_days": duration.median(), "p90_days": duration.quantile(0.9),
            "p99_days": duration.quantile(0.99), "max_days": duration.max(),
            "above_training_iqr_fence": int(duration.gt(fence).sum()),
            "description_blank": int(rows["description_clean"].eq("").sum()),
        })
    pd.DataFrame(descriptions).to_csv(results / "split_distributions.csv", index=False)
    run.missing.to_csv(results / "missing_values_development.csv")
    pd.crosstab(run.tasks["project_id"], pd.concat(
        {name: pd.Series(name, index=rows.index) for name, rows in run.splits.items()},
    ).droplevel(0)).to_csv(results / "project_mix.csv")
    development.nlargest(15, TARGET)[["issue_key", "project_id", "prediction_at", "resolved_at", TARGET]].to_csv(
        results / "longest_development_tasks.csv", index=False,
    )
    features = with_history(development, run.outcomes_before(run.test_start))
    correlations = features[[*NUMERIC, TARGET]].corr(method="spearman").loc[list(NUMERIC), TARGET]
    correlations.rename("spearman_rho").to_csv(results / "structured_correlations.csv")
    assignees = development.loc[development["assignee_id"].ne("")].copy()
    assignees["project_assignee"] = assignees["issue_key"].str.split(r"[-#]", n=1).str[0] + " / " + assignees["assignee_id"]
    groups = [
        ("Priority", group_summary(development, "priority_standard")),
        ("Task type", group_summary(development, "task_type_standard")),
        ("Assignee by project", group_summary(assignees, "project_assignee")),
    ]
    for slug, (_, stats) in zip(("priority", "task_type", "assignee"), groups):
        stats.to_csv(results / f"duration_by_{slug}.csv")
    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    for axis, (title, stats) in zip(axes, groups):
        most_common = stats.head(9).sort_values("median_days")
        axis.barh([f"{name} (n={row.rows:.0f})" for name, row in most_common.iterrows()],
                  most_common["median_days"], color="#256b87")
        axis.set(title=title, xlabel="Median duration (days)")
    figure.suptitle("Duration by structured field in development, up to nine most frequent groups")
    finish(figure, plots, "duration_by_group")

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(np.log1p(development[TARGET]), bins=38, color="#256b87")
    axes[0].axvline(np.log1p(fence), color="#a04b6d", linestyle="--",
                    label=f"Training upper IQR fence ({fence:.1f} days)")
    axes[0].legend()
    axes[0].set(title="Duration distribution", xlabel="log(1 + duration in days)", ylabel="Tasks")
    axes[1].hist(development.loc[development[TARGET] > fence, TARGET], bins=25, color="#a04b6d")
    axes[1].set(title="Development tasks above the training fence", xlabel="Duration (days)", ylabel="Tasks")
    finish(figure, plots, "target_duration")

    figure, axis = plt.subplots(figsize=(8, 4))
    for name, values in run.splits.items():
        duration = np.sort(values[TARGET])
        axis.step(np.log1p(duration), np.arange(1, len(duration) + 1) / len(duration), where="post",
                  label=f"{name} (n={len(duration)})", color=SPLIT_COLORS[name])
    axis.set(title="Cumulative duration by chronological split",
             xlabel="log(1 + duration in days)", ylabel="Fraction of tasks")
    axis.legend()
    finish(figure, plots, "split_distributions")

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    missing = run.missing.loc[run.missing["missing"].gt(0)].sort_values("percent")
    axes[0].barh(missing.index, missing["percent"], color="#a04b6d")
    axes[0].set(title="Missing raw development inputs", xlabel="Development records missing (%)")
    axes[1].barh([name.replace("_", " ") for name in correlations.index], correlations,
                 color="#256b87")
    axes[1].axvline(0, color=BASE_COLOR, linewidth=0.8)
    axes[1].set(title="Rank correlation with development duration", xlabel="Spearman correlation")
    finish(figure, plots, "missing_and_relationships")


def diagnostic_tables(run, results):
    candidate = run.winner
    validation = run.validation
    train_x, _ = assemble(validation.train_blocks, candidate.feature_set)
    val_x, groups = assemble(validation.score_blocks, candidate.feature_set)
    train_y, val_y = (frame[TARGET].to_numpy() for frame in (validation.train, validation.score))
    model = fit_candidate(candidate, train_x, train_y)
    initial = np.abs(val_y - predict_days(model, val_x, candidate.target)[0]).mean()
    rng = np.random.default_rng(SEED)
    orders = [rng.permutation(len(val_y)) for _ in range(20)]
    importance = []
    for field, columns in groups.items():
        changes = []
        working = val_x.copy()
        for order in orders:
            working[:, columns] = val_x[order, columns]
            predicted, _ = predict_days(model, working, candidate.target)
            changes.append(np.abs(val_y - predicted).mean() - initial)
        importance.append({"field": field, "mae_increase_days": np.mean(changes), "std_days": np.std(changes)})
    importance = pd.DataFrame(importance).sort_values("mae_increase_days", ascending=False)
    importance.to_csv(results / "feature_importance.csv", index=False)

    # Fixed validation and cutoff. Refit learned preprocessing for each prefix.
    curves = []
    outcomes = run.outcomes_before(validation.cutoff)
    blocks = FEATURES[candidate.feature_set]
    val = with_history(validation.score, outcomes)
    val_embeddings = embed(val, run.encoder)[0] if "MiniLM" in blocks else None
    for fraction in (0.2, 0.4, 0.6, 0.8, 1.0):
        end = int(np.ceil(fraction * len(validation.train)))
        last = validation.train["prediction_at"].iloc[end - 1]
        train = with_history(validation.train.loc[validation.train["prediction_at"].le(last)], outcomes)
        train_embeddings = embed(train, run.encoder)[0] if "MiniLM" in blocks else None
        features = FeatureBlocks(blocks).fit(train)
        x, _ = assemble(features.transform(train, train_embeddings), candidate.feature_set)
        held, _ = assemble(features.transform(val, val_embeddings), candidate.feature_set)
        model = fit_candidate(candidate, x, train[TARGET])
        curves.append({
            "training_rows": len(train), "last_training_start_utc": last,
            "training_mae_days": np.abs(train[TARGET] - predict_days(model, x, candidate.target)[0]).mean(),
            "validation_mae_days": np.abs(val_y - predict_days(model, held, candidate.target)[0]).mean(),
            "median_baseline_mae_days": np.abs(val_y - train[TARGET].median()).mean(),
        })
    curves = pd.DataFrame(curves)
    curves.to_csv(results / "learning_curves.csv", index=False)

    pairs = run.predictions
    by_week = pairs.groupby(pd.Grouper(key="prediction_at", freq="W-MON"))["paired_mae_difference_days"].agg(
        ["sum", "size"],
    ).query("size > 0")
    count = len(by_week)
    bootstrap = rng.integers(0, count, size=(5000, count))
    draws = by_week["sum"].to_numpy()[bootstrap].sum(axis=1) / by_week["size"].to_numpy()[bootstrap].sum(axis=1)
    test = pd.DataFrame(run.records).query("window == 'test'")
    summary = {
        "method": "Paired bootstrap of whole calendar weeks, 5,000 replicates; descriptive on the reused period",
        "weeks": count, "mae_difference_days": pairs["paired_mae_difference_days"].mean(),
        "bootstrap_95pct_interval_days": np.quantile(draws, [0.025, 0.975]).tolist(),
        "underprediction_days_above_refit_p90": pairs.loc[
            pairs[TARGET].ge(run.refit_train[TARGET].quantile(0.9)), "residual_days",
        ].mean(),
        "failed_candidate_windows": sum(row["status"] == "failed" for row in run.records),
        "learned_test": test.loc[test["model"].ne(BASELINE), ["mae_days", "rmse_days", "r2", "improvement_pct"]]
        .iloc[0].to_dict(),
    }
    write_json(results / "diagnostics.json", summary)
    return importance, curves


def comparison_tables(run, results):
    cv = run.cv_summary()
    screen = cv.query("stage == 'screen'").copy()
    paired = screen.pivot(index=["model", "feature_set"], columns="target", values="mae_days_mean")
    paired["log_minus_original_mae_days"] = paired["log1p"] - paired["days"]
    paired.to_csv(results / "target_comparison.csv")
    losses = []
    tuning = []
    for family in ESTIMATORS:
        variant = run.screened[family].feature_set
        matched = cv.loc[cv["model"].eq(family) & cv["feature_set"].eq(variant)
                         & cv["stage"].isin(["screen", "loss"])]
        for target, group in matched.groupby("target"):
            reference = group.loc[group["loss"].eq("Squared error")].iloc[0]
            for row in group.itertuples():
                losses.append({
                    "model": family, "feature_set": variant, "target": target, "loss": row.loss,
                    "mean_cv_mae_days": row.mae_days_mean, "mean_cv_tail_mae_days": row.tail_mae_days_mean,
                    "mae_change_vs_squared_days": row.mae_days_mean - reference["mae_days_mean"],
                    "tail_mae_change_vs_squared_days": row.tail_mae_days_mean - reference["tail_mae_days_mean"],
                })
        tuned = run.best_cv(family, ["tune"])
        tuned_row = cv.loc[cv["candidate"].eq(tuned.id)].iloc[0]
        reference = matched.loc[matched["target"].eq(tuned.target) & matched["loss"].eq(tuned.loss)].iloc[0]
        tuning.append({
            "model": family, "feature_set": variant, "target": tuned.target, "loss": tuned.loss,
            "before_candidate": reference["candidate"], "after_candidate": tuned.id,
            "before_mae_days": reference["mae_days_mean"], "after_mae_days": tuned_row["mae_days_mean"],
        })
    pd.DataFrame(losses).to_csv(results / "matched_losses.csv", index=False)
    tuning = pd.DataFrame(tuning)
    tuning.to_csv(results / "tuning_comparison.csv", index=False)
    return cv, screen, tuning


def performance_plots(run, plots, cv, screen, tuning, importance, curves):
    scored = pd.DataFrame(run.records).query("sample == 'score' and status == 'ok'")
    validation = scored.query("window == 'validation'").sort_values("mae_days", ascending=False)
    figure, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for axis, column, label in zip(axes, ("mae_days", "rmse_days", "r2"), ("MAE (days)", "RMSE (days)", "R²")):
        axis.barh(validation["model"], validation[column],
                  color=[BASE_COLOR if name == BASELINE else "#256b87" for name in validation["model"]])
        axis.axvline(0, color=BASE_COLOR, linewidth=0.7)
        axis.set_xlabel(label)
    figure.suptitle("Validation performance of the median and five-fold CV finalists")
    finish(figure, plots, "model_performance")

    folds = scored.loc[scored["window"].str.startswith("CV") & scored["candidate"].isin(
        [candidate.id for candidate in run.finalists],
    )]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for (model, rows), color in zip(folds.groupby("model", sort=False), [BASE_COLOR, *FAMILY_COLORS]):
        ordered = rows.sort_values("window")
        axes[0].plot(ordered["window"], ordered["mae_days"], marker="o", label=model, color=color)
    axes[0].set(title="MAE in each chronological fold", ylabel="MAE (days)")
    axes[0].legend(fontsize=8)
    leaderboard = cv.loc[cv["candidate"].isin([candidate.id for candidate in run.finalists])]
    axes[1].barh(leaderboard["model"], leaderboard["mae_days_mean"], xerr=leaderboard["mae_days_std"],
                 color="#256b87", alpha=0.8, capsize=3)
    axes[1].set(title="Mean ± sample standard deviation", xlabel="Fold MAE (days)")
    finish(figure, plots, "cross_validation")

    figure, axis = plt.subplots(figsize=(9, 5))
    colors = ("#256b87", "#cc7a29")
    for order, label in enumerate(("before", "after")):
        axis.bar(np.arange(len(tuning)) + (order - 0.5) * 0.34, tuning[f"{label}_mae_days"],
                 width=0.34, color=colors[order], label=label.capitalize())
    axis.set(xticks=np.arange(len(tuning)), xticklabels=tuning["model"],
             title="Before and after tuning at matched feature, target and loss", ylabel="Mean CV MAE (days)")
    axis.legend()
    finish(figure, plots, "before_after_tuning")

    figure, axis = plt.subplots(figsize=(10, 5))
    for family, color in zip(ESTIMATORS, FAMILY_COLORS):
        points = screen.loc[screen["model"].eq(family)].pivot(
            index="feature_set", columns="target", values="mae_days_mean",
        ).reindex(FEATURES)
        axis.scatter(points["days"], points["log1p"], color=color, label=family)
    limits = screen["mae_days_mean"].agg(["min", "max"]).to_list()
    axis.plot(limits, limits, color=BASE_COLOR, linestyle="--", label="Equal MAE")
    axis.set(title="Original and log targets across seven matched feature sets",
             xlabel="Original-target mean CV MAE (days)", ylabel="Log-target mean CV MAE (days)")
    axis.legend()
    finish(figure, plots, "original_vs_log")

    predictions = run.predictions
    figure, axis = plt.subplots(figsize=(6, 5))
    actual = np.log1p(predictions[TARGET])
    predicted = np.log1p(predictions["predicted_days"])
    axis.scatter(actual, predicted, alpha=0.55, s=14, color="#256b87", label=run.winner.model)
    limit = max(actual.max(), predicted.max())
    axis.plot([0, limit], [0, limit], color=BASE_COLOR, linestyle="--", label="Perfect estimate")
    axis.set(title="Actual vs. estimated duration on the historical test", xlabel="log(1 + actual days)",
             ylabel="log(1 + predicted days)")
    axis.legend()
    finish(figure, plots, "actual_vs_predicted")

    figure, axis = plt.subplots(figsize=(8, 4))
    axis.hist(predictions["residual_days"], bins=32, color="#256b87")
    axis.axvline(0, color=BASE_COLOR, linestyle="--", label="Perfect estimate")
    axis.set(title="Historical test residuals", xlabel="Actual minus predicted (days)", ylabel="Tasks")
    axis.legend()
    finish(figure, plots, "residual_distribution")

    figure, axis = plt.subplots(figsize=(9, 5))
    ordered = importance.iloc[::-1]
    axis.barh(ordered["field"], ordered["mae_increase_days"], xerr=ordered["std_days"],
              capsize=3, color="#256b87")
    axis.axvline(0, color=BASE_COLOR, linewidth=0.7)
    axis.set(title="Grouped permutation importance on validation",
             xlabel="Increase in validation MAE (days), mean ± SD over 20 shuffles")
    finish(figure, plots, "feature_importance")

    figure, axis = plt.subplots(figsize=(8, 4))
    for key, title, color in (
        ("training", "Training", "#256b87"), ("validation", "Validation", "#cc7a29"),
        ("median_baseline", "Validation median", BASE_COLOR),
    ):
        axis.plot(curves["training_rows"], curves[f"{key}_mae_days"], marker="o", label=title, color=color)
    axis.set(title="Learning curve with fixed validation and expanding training prefixes",
             xlabel="Training tasks", ylabel="MAE (days)")
    axis.legend()
    finish(figure, plots, "learning_curves")


def write_report(run, results):
    results = Path(results)
    run.save(results)
    plots = results / "plots"
    plots.mkdir(exist_ok=True)
    eda(run, results, plots)
    importance, curves = diagnostic_tables(run, results)
    cv, screen, tuning = comparison_tables(run, results)
    performance_plots(run, plots, cv, screen, tuning, importance, curves)
