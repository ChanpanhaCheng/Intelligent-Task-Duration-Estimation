"""Write Configuration A diagnostics from the frozen development partitions."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_quality import DURATION_BINS, DURATION_EDGES
from experiment_records import _write_new_json
from preprocessing import TARGET

MODELS = {"e0": ("E0 · Median", "#536788"), "e1": ("E1 · Ridge", "#b14d35")}


def _predictions(rows, model, median, fit_inputs):
    frame = rows[["prediction_at", TARGET]].copy()
    frame["e0"] = median
    frame["e1"] = np.maximum(model.predict(fit_inputs(rows)), 0)
    return frame


def _segment(rows):
    result = {"rows": len(rows)}
    for name in MODELS:
        residual = (rows[name] - rows[TARGET]).to_numpy()
        absolute = np.abs(residual)
        result[name] = {
            "mae_days": float(absolute.mean()) if len(rows) else None,
            "median_ae_days": float(np.median(absolute)) if len(rows) else None,
            "rmse_days": float(np.sqrt(np.mean(residual ** 2))) if len(rows) else None,
            "mean_signed_error_days": float(residual.mean()) if len(rows) else None,
            "underpredicted_rows": int((residual < 0).sum()),
            "absolute_error_days": float(absolute.sum()),
        }
    return result


def _tail(rows, selected):
    result = _segment(selected)
    for name in MODELS:
        total_error = (rows[name] - rows[TARGET]).abs().sum()
        result[name]["share_of_absolute_error_pct"] = (
            float(100 * result[name]["absolute_error_days"] / total_error) if total_error else None
        )
    return result


def _summaries(rows):
    buckets = pd.cut(rows[TARGET], DURATION_EDGES, labels=DURATION_BINS)
    quarters = rows["prediction_at"].dt.tz_localize(None).dt.to_period("Q").astype(str)
    longest = rows.nlargest(int(np.ceil(len(rows) * .1)), TARGET)
    return {
        "duration_buckets_days": {label: _segment(rows.loc[buckets.eq(label)]) for label in DURATION_BINS},
        "start_quarter_utc": {quarter: _segment(group) for quarter, group in rows.groupby(quarters)},
        "over_20_days": _tail(rows, rows.loc[rows[TARGET].gt(20)]),
        "longest_10_pct": _tail(rows, longest),
        "largest_ridge_errors": [
            {"actual_days": float(row[TARGET]), "e0_days": float(row["e0"]), "e1_days": float(row["e1"])}
            for _, row in rows.loc[(rows["e1"] - rows[TARGET]).abs().nlargest(5).index].iterrows()
        ],
    }


def _learning_curve(train, val, fit_window, full_train_metrics, full_validation_metrics):
    # Keep equal work-start timestamps together at each chronological prefix boundary.
    results = []
    for fraction in (.25, .5, .75, 1.):
        cutoff = train["prediction_at"].iloc[int(np.ceil(fraction * len(train))) - 1]
        prefix = train.loc[train["prediction_at"].le(cutoff)]
        if fraction == 1:
            validation, training = full_validation_metrics, full_train_metrics
        else:
            _, _, validation, training = fit_window(prefix, val, also_train=True)
        results.append({
            "nominal_fraction": fraction, "training_rows": len(prefix),
            "last_training_start_utc": cutoff.isoformat(), "train": training, "validation": validation,
        })
    return results


def _plots(directory, validation, summaries, learning):
    artifacts = {}

    def save(name, figure):
        filename = name + ".png"
        with (directory / filename).open("xb") as handle:
            figure.savefig(handle, format="png", dpi=150, bbox_inches="tight")
        plt.close(figure)
        artifacts[name] = filename

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for name, (label, color) in MODELS.items():
        metric = "baseline_mae_days" if name == "e0" else "mae_days"
        for split, style in (("train", "--"), ("validation", "-")):
            ax.plot([point["training_rows"] for point in learning], [point[split][metric] for point in learning],
                    marker="o", linestyle=style, color=color, label=f"{label} · {split}")
    ax.set(title="Learning curve on chronological training prefixes",
           xlabel="Mature fitting rows", ylabel="MAE (days)")
    ax.legend()
    save("learning_curve", fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.3), sharex=True, sharey=True)
    span = max(validation[[TARGET, *MODELS]].max())
    for ax, (name, (label, color)) in zip(axes, MODELS.items(), strict=True):
        ax.scatter(validation[TARGET], validation[name], color=color, alpha=.55, s=15)
        ax.plot([0, span], [0, span], color="#777777", linestyle="--", linewidth=1)
        ax.set(title=label, xlabel="Actual duration (days)", xscale="symlog", yscale="symlog")
    axes[0].set_ylabel("Predicted duration (days)")
    fig.suptitle("Actual vs predicted on validation · symmetric log axes")
    save("actual_vs_predicted", fig)

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    residuals = validation[list(MODELS)].sub(validation[TARGET], axis=0)
    bins = np.linspace(residuals.min().min(), residuals.max().max(), 36)
    for name, (label, color) in MODELS.items():
        ax.hist(residuals[name], bins=bins, histtype="step", linewidth=1.7, color=color, label=label)
    ax.axvline(0, color="#777777", linestyle="--", linewidth=1)
    ax.set(title="Validation residual distribution", xlabel="Predicted minus actual (days)", ylabel="Issues")
    ax.legend()
    save("residual_distribution", fig)

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.7), layout="constrained")
    for ax, (key, label) in zip(axes, (("mae_days", "MAE (days)"), ("rmse_days", "RMSE (days)"), ("r2", "R²")),
                                strict=True):
        full = learning[-1]["validation"]
        values = [full["baseline_" + key], full[key]]
        bars = ax.bar(["E0", "E1"], values, color=[color for _, color in MODELS.values()])
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.margins(y=.24)
        ax.set_title(label)
    fig.suptitle("Training median vs Ridge on validation")
    save("baseline_vs_ridge", fig)

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    populated = [(label, stats) for label, stats in summaries["duration_buckets_days"].items() if stats["rows"]]
    positions = np.arange(len(populated))
    for offset, (name, (label, color)) in zip((-.19, .19), MODELS.items(), strict=True):
        ax.bar(positions + offset, [stats[name]["mae_days"] for _, stats in populated], width=.38,
               color=color, label=label)
    ax.set_xticks(positions, [f"{label}\nn={stats['rows']}" for label, stats in populated])
    ax.set(title="Validation MAE by actual-duration bucket", xlabel="Actual duration (days)", ylabel="MAE (days)")
    ax.legend()
    save("error_by_duration_bucket", fig)
    return artifacts


def write_diagnostics(directory, partitions, model, median, training, validation, *, fit_window, fit_inputs):
    predictions = {name: _predictions(rows, model, median, fit_inputs) for name, rows in partitions.items()}
    summaries = {name: _summaries(rows) for name, rows in predictions.items()}
    learning = _learning_curve(partitions["train"], partitions["val"], fit_window, training, validation)
    _write_new_json(directory / "diagnostics.json", {
        "baseline_prediction_days": median,
        "learning_curve": learning,
        "segments": summaries,
    })
    return {"diagnostics": "diagnostics.json", **_plots(directory, predictions["val"], summaries["val"], learning)}
