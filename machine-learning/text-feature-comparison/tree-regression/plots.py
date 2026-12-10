"""Render validation comparisons and diagnostics for the selected tree."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from shared.data_preprocessing import TARGET

COLORS = {"Random Forest": "#25666c", "Gradient Boosting": "#6252a2",
          "XGBoost": "#a64d2d", "Ridge": "#5d6976", "Training median": "#7b6a48"}
FEATURE_LABELS = {
    "minilm_title_clean": "Title · MiniLM",
    "minilm_description_clean": "Description · MiniLM",
    "tfidf_title_clean": "Title · TF-IDF",
    "tfidf_description_clean": "Description · TF-IDF",
    "task_type_standard": "Task type",
    "priority_standard": "Priority",
    "assignee_average_completion_days": "Assignee average completion days",
    "start_day_of_week": "Start weekday",
    "start_month": "Start month",
}


def experiment_label(row):
    if row.model == "Training median":
        return row.model
    if row.model == "Ridge":
        return f"{row.text_representation} Ridge"
    structured = " + structured" if row.structured_features else ""
    return f"{row.experiment}. {row.model} · {row.text_representation}{structured}"


def finish(fig, directory, filename):
    fig.savefig(directory / f"{filename}.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_plots(directory, scores, predictions, importance, winner):
    directory.mkdir(parents=True, exist_ok=True)
    validation = scores.loc[scores["split"] == "val"].copy()
    validation["label"] = [experiment_label(row) for row in validation.itertuples()]
    best_tree = validation.loc[validation["experiment"].eq(str(winner))].iloc[0]
    for metric, label, filename in (
        ("mae_days", "MAE (days)", "mae_comparison"),
        ("rmse_days", "RMSE (days)", "rmse_comparison"),
        ("r2", "R²", "r2_comparison"),
    ):
        ordered = validation.sort_values(metric, ascending=metric != "r2")
        fig, ax = plt.subplots(figsize=(10, 6.2), layout="constrained")
        ax.barh(ordered["label"], ordered[metric], color=ordered["model"].map(COLORS))
        ax.invert_yaxis()
        ax.set(xlabel=label, title=f"Validation {label}")
        ax.axvline(0, color="#384657", linewidth=0.7)
        ax.grid(axis="x", alpha=0.18)
        ax.set_axisbelow(True)
        finish(fig, directory, filename)

    trees = validation.loc[validation["model"].isin(("Random Forest", "Gradient Boosting", "XGBoost"))]
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    labels = []
    for i, ((model, representation), pair) in enumerate(trees.groupby(["model", "text_representation"], sort=False)):
        labels.append(f"{model} · {representation}")
        text = pair.loc[~pair["structured_features"], "mae_days"].item()
        combined = pair.loc[pair["structured_features"], "mae_days"].item()
        ax.plot([text, combined], [i, i], color="#9aa6b3", linewidth=2)
        ax.scatter(text, i, color="#63748b", marker="o", s=42, label="Text only" if i == 0 else None, zorder=3)
        ax.scatter(combined, i, color="#b34f32", marker="D", s=42, label="Text + structured" if i == 0 else None, zorder=3)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set(xlabel="Validation MAE (days)", title="Effect of adding structured features")
    ax.grid(axis="x", alpha=0.18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2, frameon=False)
    finish(fig, directory, "text_vs_combined")

    actual = predictions[TARGET]
    predicted = predictions["predicted_days"]
    color = COLORS[best_tree["model"]]
    fig, ax = plt.subplots(figsize=(6.8, 5.4), layout="constrained")
    maximum = max(actual.max(), predicted.max())
    ax.plot([0, maximum], [0, maximum], linestyle="--", color="#64748b", label="Perfect prediction")
    ax.scatter(actual, predicted, alpha=0.55, s=18, color=color, edgecolors="none")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_yscale("symlog", linthresh=1)
    ax.set(xlabel="Actual duration (days)", ylabel="Predicted duration (days)",
           title=f"Actual vs. predicted · test, experiment {winner}")
    ax.set_xlim(0, maximum * 1.1)
    ax.set_ylim(0, maximum * 1.1)
    ax.legend(frameon=False)
    finish(fig, directory, "actual_vs_predicted")

    fig, ax = plt.subplots(figsize=(7.2, 4.5), layout="constrained")
    residuals = predictions["residual_days"]
    ax.hist(residuals, bins="auto", color=color, alpha=0.85)
    ax.axvline(0, color="#2b394a", linestyle="--", linewidth=1.2)
    ax.set(xlabel="Actual − predicted (days)", ylabel="Tasks", title=f"Residuals · test, experiment {winner}")
    finish(fig, directory, "residual_distribution")

    ordered = importance.sort_values("mean_mae_increase_days")
    fig, ax = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
    positions = np.arange(len(ordered))
    ax.barh(positions, ordered["mean_mae_increase_days"],
            xerr=ordered["std_mae_increase_days"], color=color, capsize=3)
    ax.set_yticks(positions, [FEATURE_LABELS[field] for field in ordered["feature"]])
    ax.set(xlabel="Change in validation MAE after permutation (days)",
           title=f"Grouped permutation importance · experiment {winner}")
    ax.axvline(0, color="#384657", linewidth=0.8)
    ax.grid(axis="x", alpha=0.18)
    finish(fig, directory, "feature_importance")
