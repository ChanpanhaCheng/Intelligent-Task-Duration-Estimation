"""Save model diagnostics and comparison figures."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from shared.data_preprocessing import TARGET

METRIC_NAMES = {"mae_days": "MAE (days)", "rmse_days": "RMSE (days)", "r2": "R²"}
COLORS = ["#77889b", "#246e95", "#d47638"]


def save_plot(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def prediction_plots(predictions, scores, output):
    frame = predictions["val"]
    fig, ax = plt.subplots()
    ax.scatter(frame[TARGET], frame["predicted_days"], alpha=0.5, color=COLORS[1], edgecolors="none")
    limit = max(frame[TARGET].max(), frame["predicted_days"].max())
    ax.plot([0, limit], [0, limit], "--", color=COLORS[0])
    ax.set(xlabel="Actual duration (days)", ylabel="Predicted duration (days)", title="Validation actual vs. predicted")
    save_plot(fig, output / "actual_vs_predicted.png")

    fig, ax = plt.subplots()
    ax.hist(frame["residual_days"], bins=30, color=COLORS[1], edgecolor="white")
    ax.axvline(0, linestyle="--", color=COLORS[0])
    ax.set(xlabel="Actual minus predicted duration (days)", ylabel="Issues", title="Validation residuals")
    save_plot(fig, output / "residual_distribution.png")

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.5))
    for (key, label), ax in zip(METRIC_NAMES.items(), axes):
        ax.bar(["Training", "Validation"], [scores[split]["ridge"][key] for split in ["train", "val"]],
               color=COLORS[1:])
        ax.set_ylabel(label)
        ax.axhline(0, color=COLORS[0], linewidth=0.6)
    fig.suptitle("Ridge performance by split")
    save_plot(fig, output / "train_vs_validation.png")


def comparison_plots(names, score_rows, dimensions, times, output):
    filenames = {"mae_days": "mae", "rmse_days": "rmse", "r2": "r2"}
    for key, label in METRIC_NAMES.items():
        fig, ax = plt.subplots()
        bars = ax.bar(names, [row[key] for row in score_rows], color=COLORS)
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.margins(y=0.15)
        ax.axhline(0, color=COLORS[0], linewidth=0.6)
        ax.set(ylabel=label, title="Validation " + label)
        save_plot(fig, output / f"{filenames[key]}_comparison.png")

    fig, ax = plt.subplots()
    bars = ax.bar(names[1:], dimensions, color=COLORS[1:])
    ax.bar_label(bars, padding=3)
    ax.margins(y=0.15)
    ax.set(ylabel="Features", title="Input dimensions")
    save_plot(fig, output / "feature_dimension_comparison.png")

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.5))
    for (label, values), ax in zip(times.items(), axes):
        bars = ax.bar(names[1:], values, color=COLORS[1:])
        ax.bar_label(bars, fmt="%.3g", padding=3)
        ax.margins(y=0.18)
        ax.set_title(label, fontsize=9)
        ax.tick_params(axis="x", labelsize=8)
        ax.set_ylabel("Seconds")
    fig.suptitle("Feature, fit, and validation prediction times")
    save_plot(fig, output / "execution_time_comparison.png")
