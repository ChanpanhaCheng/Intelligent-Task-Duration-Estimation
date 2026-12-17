"""Score matched development forecasts. No training, feature selection or holdout access."""
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BANDS = ["0–1", ">1–3", ">3–7", ">7–14", ">14–20", ">20"]
FIELDS = ["duration", "project", "task_type", "priority", "description_state", "has_history"]
BLUE, TEAL = "#355c91", "#087f76"


def _metrics(y, error):
    return dict(n=len(y), mae=np.mean(abs(error)), rmse=np.sqrt(np.mean(error**2)),
                median_abs_error=np.median(abs(error)), bias=np.mean(error),
                under_pct=100 * np.mean(error < 0))


def _score(frame, model):
    y = frame.actual_days.to_numpy()
    error = frame[model].to_numpy() - y
    spread = np.sum((y - y.mean())**2)
    tail = error[y > 20]
    gate = "M3_long" if model in ("M3", "M4") else model.split("_")[0] + "_long"
    recall = np.nan
    if gate in frame and (y > 10).any():
        flags = frame.loc[y > 10, gate]
        if not pd.api.types.is_bool_dtype(flags) or flags.isna().any():
            raise ValueError(f"Expected Boolean long-task predictions in {gate}")
        recall = 100 * flags.mean()
    return dict(model=model, **_metrics(y, error),
                r2=1 - np.sum(error**2) / spread if spread else np.nan,
                n_gt20=len(tail), mae_gt20=np.mean(abs(tail)) if len(tail) else np.nan,
                bias_gt20=tail.mean() if len(tail) else np.nan,
                error_share_gt20_pct=100 * abs(tail).sum() / abs(error).sum() if abs(error).sum() else np.nan,
                recall_gt10_pct=recall)


def _groups(frame, models):
    total = frame[models].sub(frame.actual_days, axis=0).abs().sum()
    for field in FIELDS:
        for name, rows in frame.groupby(field, observed=True, dropna=False, sort=False):
            y = rows.actual_days.to_numpy()
            for model in models:
                error = rows[model].to_numpy() - y
                share = abs(error).sum() / total[model] if total[model] else np.nan
                yield dict(field=field, group=name, model=model, **_metrics(y, error),
                           error_share_pct=100 * share)


def _intervals(frame, models):
    """Draw occupied UTC weeks together across models. Each issue has equal weight."""
    losses = frame[models].sub(frame.actual_days, axis=0).abs()
    day = frame.prediction_at.dt.normalize()
    monday = day - pd.to_timedelta(day.dt.dayofweek, unit="D")
    for weeks in (1, 2):
        grouped = losses.groupby((monday - monday.min()).dt.days // (7 * weeks))
        count = grouped.size().to_numpy()
        totals = grouped.sum()
        draw = np.random.default_rng(42).integers(len(count), size=(5000, len(count)))
        n = count[draw].sum(axis=1)
        for model in models:
            refs = ["E0"]
            if model.startswith("FE") and not model.startswith("FE0_"):
                refs.append("FE0_" + model.split("_")[1])
            for reference in refs:
                if model == reference:
                    continue
                difference = (totals[reference] - totals[model]).to_numpy()
                low, high = (np.nan, np.nan)
                if len(count) >= 8:
                    low, high = np.quantile(difference[draw].sum(axis=1) / n, [.025, .975])
                yield dict(model=model, reference=reference, block_weeks=weeks, blocks=len(count),
                           gain=difference.sum() / len(frame), low=low, high=high)


def evaluate(predictions, out, experiment=1):
    """Write the five audit tables and charts. Inputs contain one row per task per window."""
    p, out = predictions.copy(), Path(out)
    p["window"] = p.window.astype(str)
    p["prediction_at"] = pd.to_datetime(p.prediction_at, utc=True)
    if experiment == 1:
        models = ["E0", "M1", "E6-median", "M3", "M4"]
        if "Ridge" in p:
            models.append("Ridge")
    elif experiment == 2:
        models = ["E0"] + sorted(c for c in p if re.fullmatch(r"FE\d+_M[34]", c))
        if not {"FE0_M3", "FE0_M4"}.issubset(models):
            raise ValueError("Both original feature sets are required")
    else:
        raise ValueError("Expected experiment 1 or 2")
    if (p[["prediction_at", "issue_key", "mature"]].isna().any().any()
            or p.duplicated(["window", "issue_key"]).any()
            or set(p.window) != {"1", "2", "3", "4", "5", "validation"}
            or not np.isfinite(p[["actual_days", *models]]).all().all()):
        raise ValueError("Incomplete or unmatched development predictions")
    validation = p.loc[p.window.eq("validation")].copy()
    validation["duration"] = pd.cut(validation.actual_days, [0, 1, 3, 7, 14, 20, np.inf],
                                    labels=BANDS, include_lowest=True)
    cohorts = {"mature": validation.loc[validation.mature], "observed": validation}
    if [len(g) for g in cohorts.values()] != [227, 231]:
        raise ValueError("Validation counts disagree with the frozen split")
    folds = pd.DataFrame([dict(window=w, **_score(rows, m))
                          for w, rows in p.loc[p.window.ne("validation")].groupby("window")
                          for m in models])
    mae = folds.pivot(index="window", columns="model", values="mae")[models]
    changes = mae.rsub(mae.E0, axis=0)
    cv = pd.DataFrame(dict(cv_mae=mae.mean(), cv_sd=mae.std(), wins_vs_E0=(changes > 0).sum(),
                           cv_gain_vs_E0=changes.mean()))
    if experiment == 2:
        for model in models[1:]:
            delta = mae["FE0_" + model.split("_")[1]] - mae[model]
            cv.loc[model, ["cv_gain_vs_FE0", "wins_vs_FE0"]] = [delta.mean(), (delta > 0).sum()]
    tables = {"folds": folds, "cv": cv.reset_index()}
    for key, calc in [("summary", lambda rows, names: (_score(rows, m) for m in names)),
                      ("groups", _groups), ("gains", _intervals)]:
        tables[key] = pd.DataFrame([dict(cohort=c, **row) for c, rows in cohorts.items()
                                    for row in calc(rows, models)])
    out.mkdir(exist_ok=True, parents=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    plots = out / "plots"
    plots.mkdir(exist_ok=True)
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "font.size": 10, "axes.axisbelow": True}):
        if experiment == 1:
            _robustness_plots(plots, tables, models, cohorts)
        else:
            _feature_plots(plots, tables)
    return tables


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=145, bbox_inches="tight")
    plt.close(fig)


def _robustness_plots(out, tables, models, cohorts):
    summary = tables["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, metric in zip(axes, ["mae", "rmse"]):
        summary.pivot(index="model", columns="cohort", values=metric).loc[models].plot.barh(
            ax=ax, color=[BLUE, TEAL], legend=False)
        ax.set(title=metric.upper() + " in days", ylabel="")
    axes[0].legend(["227 mature", "231 observed"], loc="upper left", bbox_to_anchor=(0, -.08), ncol=2)
    _save(fig, out / "1_errors.png")

    observed = cohorts["observed"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), sharex=True, sharey=True)
    for ax, m in zip(axes.flat, models):
        ax.scatter(observed.actual_days, observed[m], s=11, alpha=.55, color=BLUE)
        ax.plot([0, observed.actual_days.max()], [0, observed.actual_days.max()], "--", color=TEAL)
        ax.set(xscale="symlog", yscale="symlog", title=m)
    for ax in list(axes.flat)[len(models):]:
        ax.set_visible(False)
    fig.supxlabel("Actual days (compressed above 2 days)")
    fig.supylabel("Predicted days")
    fig.suptitle("All 231 observed tasks  •  Dashed line shows a perfect prediction")
    _save(fig, out / "2_scatter.png")

    fig, ax = plt.subplots(figsize=(9, 4))
    for m in models:
        ax.plot(np.sort(observed[m] - observed.actual_days), np.arange(1, len(observed)+1)/len(observed),
                label=m)
    ax.axvline(0, ls="--", color="gray")
    ax.set(title="Forecast errors on all 231 tasks", xlabel="Predicted minus actual days (compressed beyond ±2)",
           ylabel="Share at or below each error", xscale="symlog")
    ax.legend()
    _save(fig, out / "3_residuals.png")

    duration = tables["groups"].query("field == 'duration'")
    for metric, name, title in [("mae", "4_bands", "Mean absolute error (days)"),
                                ("error_share_pct", "5_contribution", "Share of total absolute error (%)")]:
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharey=True)
        for ax, (c, rows) in zip(axes, cohorts.items()):
            data = duration.loc[duration.cohort.eq(c)].pivot(index="group", columns="model", values=metric)
            data.reindex(BANDS)[models].plot.bar(ax=ax, rot=0, legend=False, width=.85)
            ax.set(title=f"{c.capitalize()} tasks (n={len(rows)})", xlabel="Actual duration in days")
        axes[0].legend(ncol=3)
        fig.suptitle(title)
        _save(fig, out / f"{name}.png")

    fig, ax = plt.subplots(figsize=(9, 4))
    tables["folds"].pivot(index="window", columns="model", values="mae")[models].plot(ax=ax, marker="o")
    ax.set(title="Model errors over five earlier periods", xlabel="Time fold", ylabel="MAE (days)")
    ax.legend(ncol=3)
    _save(fig, out / "6_folds.png")

    fig, ax = plt.subplots(figsize=(9, 4))
    m = summary.pivot(index="model", columns="cohort", values="mae").loc[models]
    ax.hlines(models, m.mature, m.observed, color="#aebfca")
    for c, color in zip(cohorts, [BLUE, TEAL]):
        ax.scatter(m[c], models, color=color, s=60, label=c.capitalize())
    ax.set(title="How adding 4 late outcomes changes MAE", xlabel="MAE (days)")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.19), ncol=2)
    _save(fig, out / "7_population.png")

    fig, ax = plt.subplots(figsize=(9, 4))
    for offset, (c, color) in enumerate(zip(cohorts, [BLUE, TEAL])):
        gain = tables["gains"].query("block_weeks == 1 and cohort == @c")
        y = np.arange(len(gain)) + .19 * offset
        ax.hlines(y, gain.low, gain.high, color=color)
        ax.scatter(gain.gain, y, label=c.capitalize(), color=color)
    ax.set_yticks(np.arange(len(gain)) + .095, gain.model)
    ax.axvline(0, color="gray")
    ax.axvline(.5, color=TEAL, ls="--", label="0.5-day target")
    ax.set(title="Gain over E0 with weekly 95% intervals", xlabel="Days of MAE saved (positive is better)")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=3)
    _save(fig, out / "8_intervals.png")


def _feature_plots(out, tables):
    for i, (table, metric, title) in enumerate([
            ("cv", "cv_gain_vs_FE0", "Mean gain over FE0 across five folds (days saved)"),
            ("summary", "mae", "Mean absolute error (days)"),
            ("summary", "bias_gt20", "Predicted minus actual days for tasks over 20 days")], 1):
        frame = tables[table].query("model != 'E0'").copy()
        frame[["variant", "expert"]] = frame.model.str.split("_", expand=True)
        windows = ["Training folds"] if table == "cv" else ["mature", "observed"]
        fig, axes = plt.subplots(1, len(windows), figsize=(10, 4), squeeze=False, sharey=True)
        for ax, cohort in zip(axes.flat, windows):
            data = frame if table == "cv" else frame.loc[frame.cohort.eq(cohort)]
            data.pivot(index="variant", columns="expert", values=metric).plot.bar(
                ax=ax, color=[BLUE, TEAL], rot=0)
            ax.set(title=cohort.capitalize(), xlabel="")
            ax.axhline(0, color="gray", lw=.8)
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2)
        fig.suptitle(title)
        _save(fig, out / f"{i}_{metric}.png")
