"""Duration metrics, matched ablations, and plots for the saved experiment."""

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

GROUPS = {
    "All tasks": lambda rows: np.ones(len(rows), dtype=bool),
    "With description": lambda rows: rows.has_description.eq(1),
    "Without description": lambda rows: rows.has_description.eq(0),
    "≤1 day": lambda rows: rows.actual_days.le(1),
    ">1 to 7 days": lambda rows: rows.actual_days.gt(1) & rows.actual_days.le(7),
    ">7 to 20 days": lambda rows: rows.actual_days.gt(7) & rows.actual_days.le(20),
    ">20 days": lambda rows: rows.actual_days.gt(20),
}


def metrics(actual, prediction, median):
    actual = np.asarray(actual, dtype=float)
    residual = np.asarray(prediction, dtype=float) - actual
    baseline = np.abs(np.asarray(median) - actual)
    if not len(actual):
        return dict(n=0, mae_days=np.nan, rmse_days=np.nan, r2=np.nan,
                    baseline_mae_days=np.nan, improvement_pct=np.nan, mean_error_days=np.nan)
    mae = np.abs(residual).mean()
    baseline_mae = baseline.mean()
    return dict(n=len(actual), mae_days=mae, rmse_days=np.sqrt(np.mean(residual**2)),
                r2=r2_score(actual, prediction) if len(actual) > 1 and np.ptp(actual) else np.nan,
                baseline_mae_days=baseline_mae,
                improvement_pct=100 * (1 - mae / baseline_mae) if baseline_mae else np.nan,
                mean_error_days=residual.mean())


def paired_interval(rows, draws, seed):
    """Resample whole UTC calendar weeks, pairing each model with the same baseline tasks."""
    weeks = pd.to_datetime(rows.prediction_at, utc=True).dt.tz_localize(None).dt.to_period("W-SUN")
    losses = pd.DataFrame({
        "model": (rows.predicted_days - rows.actual_days).abs(),
        "median": (rows.median_days - rows.actual_days).abs(),
        "week": weeks,
    })
    totals = losses.groupby("week").agg(model=("model", "sum"), median=("median", "sum"),
                                        n=("model", "size")).to_numpy()
    blocks = len(totals)
    result = dict(weekly_blocks=blocks, bootstrap_draws=draws, valid_percent_draws=0,
                  gain_ci_low_days=np.nan, gain_ci_high_days=np.nan,
                  gain_ci_low_pct=np.nan, gain_ci_high_pct=np.nan)
    if blocks < 2:
        return result
    rng = np.random.default_rng(seed)
    model, median, counts = totals[rng.integers(blocks, size=(draws, blocks))].sum(axis=1).T
    result["gain_ci_low_days"], result["gain_ci_high_days"] = np.quantile((median - model) / counts, [.025, .975])
    valid = median > 0
    result["valid_percent_draws"] = int(valid.sum())
    if valid.any():
        result["gain_ci_low_pct"], result["gain_ci_high_pct"] = np.quantile(
            100 * (1 - model[valid] / median[valid]), [.025, .975]
        )
    return result


def evaluate_groups(predictions, draws, seed):
    records = []
    for group, mask in GROUPS.items():
        rows = predictions.loc[mask(predictions)]
        for name, values in (("Selected model", rows.predicted_days), ("Training median", rows.median_days)):
            records.append(dict(group=group, predictor=name,
                                **metrics(rows.actual_days, values, rows.median_days)))
        records[-2].update(paired_interval(rows, draws, seed))
    return pd.DataFrame(records)


def matched_ablations(fixed_validation):
    """Use the first prespecified setting of each model for controlled comparisons."""
    keys = ["representation", "model", "target"]
    matches = []
    pivot = fixed_validation.pivot(index=keys, columns="experiment", values="mae_days").reset_index()
    for left, right in (("E1", "E2"), ("E2", "E3"), ("E3", "E4")):
        subset = pivot[[*keys, left, right]].rename(columns={left: "reference_mae_days", right: "new_mae_days"})
        subset["reference_experiment"] = left
        subset["new_experiment"] = right
        subset["gain_days"] = subset.reference_mae_days - subset.new_mae_days
        matches.append(subset)
    return pd.concat(matches, ignore_index=True)


def plots(directory, comparison, predictions, groups, importance):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    blue, gray, orange = "#165a84", "#b7c1c9", "#be6926"

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(directory / f"{name}.png", dpi=170, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    best = comparison.sort_values("mae_days").groupby(["experiment", "representation"], sort=False).head(1)
    best = best.sort_values("mae_days", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.barh(best.experiment + " · " + best.representation, best.mae_days, color=blue)
    baseline_mae = comparison.baseline_mae_days.iloc[0]
    ax.axvline(baseline_mae, color=orange, linestyle="--", label=f"Training median ({baseline_mae:.3f})")
    for position, value in enumerate(best.mae_days):
        ax.text(baseline_mae + .06, position, f"{value:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, baseline_mae * 1.2)
    ax.set(title="Best validation MAE by experiment and text representation", xlabel="MAE (days)")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -.13), frameon=False)
    save(fig, "mae_comparison")

    fig, ax = plt.subplots(figsize=(6.5, 5.4))
    for has, color, label in ((0, orange, "Without description"), (1, blue, "With description")):
        rows = predictions.loc[predictions.has_description.eq(has)]
        ax.scatter(rows.actual_days, rows.predicted_days, color=color, alpha=.65, s=22, label=label)
    limit = max(predictions.actual_days.max(), predictions.predicted_days.max())
    ax.plot([0, limit], [0, limit], color="black", linestyle="--", linewidth=1, label="Perfect prediction")
    for axis in ("x", "y"):
        getattr(ax, f"set_{axis}scale")("symlog", linthresh=1)
    ax.set(title="Historical test · Actual vs. predicted duration", xlabel="Actual days", ylabel="Predicted days")
    ax.legend()
    save(fig, "actual_vs_predicted")

    fig, ax = plt.subplots(figsize=(7, 4.4))
    for column, color, label in (("median_days", gray, "Training median"),
                                 ("predicted_days", blue, "Selected model")):
        errors = np.sort(predictions[column] - predictions.actual_days)
        ax.step(errors, np.arange(1, len(errors) + 1) / len(errors), where="post", color=color, label=label)
    ax.set_xscale("symlog", linthresh=1)
    ax.axvline(0, color="black", linewidth=1, linestyle="--")
    ax.set(title="Historical test · Error distribution", xlabel="Predicted minus actual (days)",
           ylabel="Empirical cumulative proportion")
    ax.legend()
    save(fig, "error_distribution")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    by_description = groups.loc[groups.group.isin(["With description", "Without description"])]
    for shift, (label, color) in zip((-.18, .18), (("Selected model", blue), ("Training median", gray))):
        subset = by_description.loc[by_description.predictor.eq(label)]
        ax.bar(np.arange(len(subset)) + shift, subset.mae_days, width=.36, color=color, label=label)
    ax.set_xticks([0, 1], [f"{row.group}\n(n={row.n})" for row in subset.itertuples()])
    ax.set(title="Historical test · MAE by description availability", ylabel="MAE (days)")
    ax.legend()
    save(fig, "description_performance")

    fig, ax = plt.subplots(figsize=(8, 5))
    display = importance.sort_values("mae_increase_days").tail(12)
    ax.barh(display.feature_group, display.mae_increase_days, color=blue)
    ax.axvline(0, color="black", linewidth=1)
    ax.set(title="Selected model · Group permutation importance on validation",
           xlabel="Mean MAE increase after shuffling (days)")
    save(fig, "feature_importance")
