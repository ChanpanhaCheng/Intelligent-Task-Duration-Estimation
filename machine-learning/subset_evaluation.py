"""Matched C-Subset metrics, uncertainty, segment tables and figures."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from data_quality import DURATION_BINS, DURATION_EDGES
from experiment_records import _write_new_json
from preprocessing import TARGET
from subset_data import utc_weeks

ABLATIONS = (
    ("E3", "E5", "Description in TF-IDF"),
    ("E4", "E6", "Description in MiniLM"),
    ("E5", "E7", "MiniLM added to TF-IDF"),
    ("E6", "E7", "TF-IDF added to MiniLM"),
    ("E5", "E8", "Structured added to TF-IDF"),
    ("E6", "E9", "Structured added to MiniLM"),
    ("E7", "E10", "Structured added to hybrid"),
    ("E2", "E8", "TF-IDF added to structured"),
    ("E2", "E9", "MiniLM added to structured"),
    ("E2", "E10", "Hybrid text added to structured"),
)


def window_scores(actual, predictions):
    if not actual.index.equals(predictions.index):
        raise ValueError("All models must use the identical ordered evaluation rows.")
    residual = predictions.sub(actual, axis=0)
    absolute = residual.abs()
    mae = absolute.mean()
    return {
        key: {
            "rows": len(actual), "mae_days": float(mae[key]),
            "rmse_days": float(np.sqrt((residual[key] ** 2).mean())),
            "r2": float(r2_score(actual, predictions[key])) if len(actual) > 1 else None,
            "median_ae_days": float(absolute[key].median()),
            "mean_signed_error_days": float(residual[key].mean()),
            "underpredicted_rows": int(residual[key].lt(0).sum()),
            "absolute_error_days": float(absolute[key].sum()),
            **{
                f"gain_vs_{baseline.lower()}_days": float(mae[baseline] - mae[key])
                for baseline in ("E0", "E1")
            },
            **{
                f"gain_vs_{baseline.lower()}_pct": float(100 * (mae[baseline] - mae[key]) / mae[baseline])
                if mae[baseline] else None
                for baseline in ("E0", "E1")
            },
        }
        for key in predictions
    }


def summarize_cv(folds):
    summary = {}
    for key in folds[0]["metrics"]:
        summary[key] = {}
        for metric in ("mae_days", "rmse_days", "r2", "gain_vs_e0_days", "gain_vs_e0_pct",
                       "gain_vs_e1_days", "gain_vs_e1_pct"):
            values = [fold["metrics"][key][metric] for fold in folds]
            summary[key][metric] = {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1))}
        summary[key]["positive_gain_vs_e0_folds"] = sum(fold["metrics"][key]["gain_vs_e0_days"] > 0 for fold in folds)
    ranking = sorted(
        set(summary) - {"E0", "E1"},
        key=lambda key: (summary[key]["mae_days"]["mean"], int(key[1:])),
    )
    return summary, ranking


def _resampled_losses(losses, groups, rng, replicates):
    totals = losses.groupby(groups).sum().to_numpy()
    counts = losses.groupby(groups).size().to_numpy()
    sampled = rng.integers(0, len(counts), (replicates, len(counts)))
    pooled = totals[sampled].sum(axis=1) / counts[sampled].sum(axis=1)[:, None]
    return pd.DataFrame(pooled, columns=losses.columns), len(counts)


def comparisons(rows, predictions, *, seed, replicates):
    if not rows.index.equals(predictions.index):
        raise ValueError("Validation predictions and week labels must align.")
    absolute = predictions.sub(rows[TARGET], axis=0).abs()
    weekly = utc_weeks(rows["prediction_at"]).astype("int64")
    rng = np.random.default_rng(seed)
    primary, weeks = _resampled_losses(absolute, weekly, rng, replicates)
    sensitivity, fortnights = _resampled_losses(absolute, (weekly - weekly.min()) // 2, rng, replicates)

    def bounds(values):
        return [float(value) for value in np.quantile(values, [.025, .975])]

    pairs = [("E0", candidate) for candidate in predictions if candidate != "E0"]
    pairs += [("E1", candidate) for candidate in predictions if candidate not in ("E0", "E1")]
    pairs += [(ref, candidate) for ref, candidate, _ in ABLATIONS]
    return {
        "occupied_weeks": weeks, "occupied_two_week_blocks": fortnights, "replicates": replicates,
        "seed": seed, "validation_pairs": {
            f"{ref}→{candidate}": {
                "point_days": float((absolute[ref] - absolute[candidate]).mean()),
                "one_week_95_days": bounds(primary[ref] - primary[candidate]),
                "two_week_95_days": bounds(sensitivity[ref] - sensitivity[candidate]),
            }
            for ref, candidate in pairs
        },
    }


def _segments(rows, features, predictions):
    descriptions = features["description_missing"].map({0: "With description", 1: "Title only"})
    groups = {
        "description": descriptions,
        "duration": pd.cut(rows[TARGET], DURATION_EDGES, labels=DURATION_BINS),
        "project": rows["project_id"],
        "task_type": features["task_type_standard"],
        "priority": features["priority_standard"],
        "utc_quarter": rows["prediction_at"].dt.tz_localize(None).dt.to_period("Q").astype(str),
    }
    return [
        {"variable": variable, "group": str(group), "experiment": key, **metrics}
        for variable, labels in groups.items()
        for group, members in rows.groupby(labels, observed=True, sort=True)
        for key, metrics in window_scores(members[TARGET], predictions.loc[members.index]).items()
    ]


def _tail(rows, predictions):
    full = predictions.sub(rows[TARGET], axis=0).abs().sum()
    populations = {
        ">20 days": rows.loc[rows[TARGET].gt(20)],
        "Longest 10%": rows.nlargest(int(np.ceil(len(rows) / 10)), TARGET),
    }
    return [
        {"group": group, "experiment": key, **metrics,
         "absolute_error_share_pct": 100 * metrics["absolute_error_days"] / float(full[key])}
        for group, population in populations.items()
        for key, metrics in window_scores(population[TARGET], predictions.loc[population.index]).items()
    ]


def _save_plot(directory, name, figure):
    path = directory / (name + ".png")
    with path.open("xb") as handle:
        figure.savefig(handle, format="png", dpi=145, bbox_inches="tight")
    plt.close(figure)
    return path.name


def _figures(directory, rows, predicted, validation, cv, learning, ablations, segments, experiments, leader):
    files = {}
    keys = list(experiments)
    colors = ["#586b7e" if key in ("E0", "E1") else "#b34b33" if key == leader else "#337f83" for key in keys]

    def save(name, figure):
        files[name] = _save_plot(directory, name, figure)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained", sharey=True)
    for ax, values, title, error in (
        (axes[0], [cv[key]["mae_days"]["mean"] for key in keys], "Training CV mean ± sample SD",
         [cv[key]["mae_days"]["sd"] for key in keys]),
        (axes[1], [validation[key]["mae_days"] for key in keys], "Outer validation", None),
    ):
        ax.bar(keys, values, color=colors, yerr=error, capsize=2)
        ax.set_title(title)
        ax.axhline(values[0], color=colors[0], linestyle="--", linewidth=1)
    axes[0].set_ylabel("MAE (days)")
    fig.suptitle(f"Matched C-Subset model comparison · {leader} is the training-CV leader")
    save("model_comparison", fig)

    fig, axes = plt.subplots(3, 4, figsize=(13, 8.4), sharex=True, sharey=True, layout="constrained")
    for ax, key in zip(axes.flat, keys):
        for split, label, color in (("train", "Train", "#536788"), ("validation", "Validation", "#b34b33")):
            ax.plot([point["rows"] for point in learning], [point[split][key]["mae_days"] for point in learning],
                    color=color, marker="o", label=label)
        ax.set_title(key)
    axes.flat[-1].axis("off")
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Learning curves on chronological fitting prefixes")
    fig.supxlabel("Mature fitting issues")
    fig.supylabel("MAE (days)")
    save("learning_curves", fig)

    fig, axes = plt.subplots(3, 4, figsize=(13, 9.4), sharex=True, sharey=True, layout="constrained")
    span = max(float(rows[TARGET].max()), float(predicted.max().max()))
    for ax, key, color in zip(axes.flat, keys, colors):
        ax.scatter(rows[TARGET], predicted[key], color=color, alpha=.5, s=11)
        ax.plot([0, span], [0, span], linestyle="--", color="#777777", linewidth=1)
        ax.set(title=key, xscale="symlog", yscale="symlog")
    axes.flat[-1].axis("off")
    fig.suptitle("Actual vs predicted on validation · symmetric log axes")
    fig.supxlabel("Actual duration (days)")
    fig.supylabel("Predicted duration (days)")
    save("actual_vs_predicted", fig)

    residual = predicted.sub(rows[TARGET], axis=0)
    bins = np.linspace(float(residual.min().min()), float(residual.max().max()), 38)
    fig, axes = plt.subplots(3, 4, figsize=(13, 8.4), sharex=True, sharey=True, layout="constrained")
    for ax, key, color in zip(axes.flat, keys, colors):
        ax.hist(residual[key], bins=bins, color=color)
        ax.axvline(0, linestyle="--", color="#555555", linewidth=1)
        ax.set_title(key)
    axes.flat[-1].axis("off")
    fig.suptitle("Validation residual distributions")
    fig.supxlabel("Predicted minus actual duration (days)")
    fig.supylabel("Issues")
    save("residual_distributions", fig)

    durations = segments.loc[segments["split"].eq("val") & segments["variable"].eq("duration")]
    errors = durations.pivot(index="experiment", columns="group", values="mae_days").reindex(
        index=keys, columns=DURATION_BINS
    )
    counts = durations.loc[durations["experiment"].eq("E0")].set_index("group")["rows"]
    fig, ax = plt.subplots(figsize=(8.5, 6), layout="constrained")
    values = errors.to_numpy()
    positive = values[np.isfinite(values) & (values > 0)]
    heat = ax.imshow(values, aspect="auto", cmap="YlGnBu", norm=LogNorm(vmin=positive.min(), vmax=positive.max()))
    ax.set_xticks(range(len(DURATION_BINS)), [f"{bucket}\nn={counts.get(bucket, 0)}" for bucket in DURATION_BINS])
    ax.set_yticks(range(len(keys)), keys)
    for y, x in np.ndindex(values.shape):
        value = values[y, x]
        if np.isfinite(value):
            ax.text(x, y, f"{value:.1f}", va="center", ha="center",
                    color="white" if value > np.sqrt(positive.min() * positive.max()) * 2 else "#111111", fontsize=8)
    ax.set(title="Validation MAE by actual-duration bucket", xlabel="Actual duration (days)")
    fig.colorbar(heat, ax=ax, label="MAE in days · log scale")
    save("error_by_duration_bucket", fig)

    fig, ax = plt.subplots(figsize=(10, 6.3), layout="constrained")
    positions = np.arange(len(ablations))
    ax.barh(positions - .18, [row["cv_gain_days"] for row in ablations], height=.34, label="Training CV",
            color="#337f83")
    ax.barh(positions + .18, [row["validation_gain_days"] for row in ablations], height=.34,
            label="Validation", color="#b34b33")
    ax.set_yticks(positions, [f"{row['reference']} → {row['candidate']}  {row['feature_change']}" for row in ablations])
    ax.invert_yaxis()
    ax.axvline(0, color="#777777", linewidth=1)
    ax.set(title="Matched feature ablations", xlabel="MAE gain from feature addition (days)")
    ax.legend()
    save("feature_ablation", fig)
    return files


def write_evaluation(directory, partitions, features, predictions, validation, cv, learning, ranking, intervals,
                     experiments):
    train = learning[-1]["train"]
    pairs = intervals["validation_pairs"]
    table = [{
        "experiment": key, "feature_set": spec["label"],
        **{f"{split}_{metric}": metrics[key][metric]
           for split, metrics in (("train", train), ("validation", validation))
           for metric in ("mae_days", "rmse_days", "r2", "gain_vs_e0_days", "gain_vs_e0_pct", "gain_vs_e1_days")},
        **{f"cv_{metric}_{stat}": cv[key][metric][stat]
           for metric in ("mae_days", "rmse_days", "r2", "gain_vs_e0_days", "gain_vs_e0_pct", "gain_vs_e1_days")
           for stat in ("mean", "sd")},
        **dict(zip(("validation_gain_vs_e0_p025", "validation_gain_vs_e0_p975"),
                   pairs[f"E0→{key}"]["one_week_95_days"] if key != "E0" else [0., 0.], strict=True)),
    } for key, spec in experiments.items()]
    segments = pd.DataFrame([
        {"split": name, **row} for name, rows in partitions.items()
        for row in _segments(rows, features[name], predictions[name])
    ])
    tails = [{"split": name, **row} for name, rows in partitions.items() for row in _tail(rows, predictions[name])]
    ablations = [{
        "reference": ref, "candidate": candidate, "feature_change": label,
        "cv_gain_days": cv[ref]["mae_days"]["mean"] - cv[candidate]["mae_days"]["mean"],
        "validation_gain_days": pairs[f"{ref}→{candidate}"]["point_days"],
        "validation_p025": pairs[f"{ref}→{candidate}"]["one_week_95_days"][0],
        "validation_p975": pairs[f"{ref}→{candidate}"]["one_week_95_days"][1],
    } for ref, candidate, label in ABLATIONS]
    artifacts = {}
    for name, records in (
        ("baseline_comparison", table), ("segment_metrics", segments),
        ("long_duration", tails), ("ablations", ablations),
    ):
        filename = name + ".csv"
        pd.DataFrame(records).to_csv(directory / filename, index=False, mode="x")
        artifacts[name] = filename
    leader = ranking[0]
    actual = partitions["val"][TARGET]
    errors = predictions["val"][leader] - actual
    _write_new_json(directory / "diagnostics.json", {
        "learning_curve": learning, "intervals": intervals,
        "largest_validation_errors_cv_leader": [
            {"actual_days": float(actual.loc[index]), "prediction_days": float(predictions["val"].loc[index, leader]),
             "signed_error_days": float(errors.loc[index])}
            for index in errors.abs().nlargest(5).index
        ],
    })
    artifacts["diagnostics"] = "diagnostics.json"
    return {**artifacts, **_figures(
        directory, partitions["val"], predictions["val"], validation, cv, learning, ablations, segments,
        experiments, leader,
    )}
