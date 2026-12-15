"""Matched validation, uncertainty estimates and prediction-time diagnostics."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_pinball_loss, r2_score

from features import FEATURES, SEED, TARGET, Window
from models import (ARCHITECTURES, QUANTILES, class_metrics, evaluate_models, experts, forecast,
                    gate_with_calibration, mae)
from reference import REFERENCES

BANDS = ["0–1", ">1–3", ">3–7", ">7–20", ">20"]
BASELINES = ("E0", "E4", "E6-median")
REFERENCE_NAMES = {"E0": "Prior training median", "E4": "Prior two experts", "E5": "Prior four experts",
                   "E6-median": "Prior conditional mixture median"}


def paired_interval(rows, model, reference, block_weeks=1, draws=5000):
    """Resample whole UTC start blocks, keeping forecast and reference losses paired."""
    start_day = rows["prediction_at"].dt.tz_localize(None).dt.normalize()
    monday = start_day - pd.to_timedelta(start_day.dt.dayofweek, unit="D")
    block = (monday - monday.min()).dt.days // (7 * block_weeks)
    weekly = pd.DataFrame({"n": 1, "ref": (rows[reference] - rows["actual_days"]).abs(),
                           "candidate": (rows[model] - rows["actual_days"]).abs()}).groupby(block).sum().to_numpy()
    if len(weekly) < 8:
        return np.nan, np.nan, np.nan, np.nan
    sampled = np.random.default_rng(SEED).integers(len(weekly), size=(draws, len(weekly)))
    n, ref, candidate = weekly[sampled].sum(axis=1).T
    low, high = np.quantile((ref - candidate) / n, [.025, .975])
    keep = ref > 0
    pct_low, pct_high = np.quantile(100 * (ref[keep] - candidate[keep]) / ref[keep], [.025, .975])
    return low, high, pct_low, pct_high


def prediction_table(data, window, score, mature, points, interval, crossing, gates):
    frame = score[["issue_key", "prediction_at", TARGET]].rename(columns={TARGET: "actual_days"}).copy()
    frame["registered_mature"] = frame.index.isin(mature.index)
    frame["description_state"] = data.state.loc[frame.index]
    frame["task_type"] = data.categories.loc[frame.index, "task_type_standard"]
    frame["priority"] = data.categories.loc[frame.index, "priority_standard"]
    frame["project"] = data.categories.loc[frame.index, "project_id"]
    frame["verified_title"] = data.title.loc[frame.index]
    frame["title_word_count"] = data.title.loc[frame.index].str.split().str.len()
    frame["description_word_count"] = data.desc.loc[frame.index].str.split().str.len()
    frame["creation_to_start_days"] = (score["prediction_at"] - score["created_at"]).dt.total_seconds() / 86400
    history = window.history.loc[frame.index]
    frame["assignee_prior_count"] = history["assignee_count"].astype(int)
    frame["assignee_history"] = np.select(
        [history["assignee_count"].gt(0), history["assignee_identity_verified"].gt(0)],
        ["Prior completions", "Verified identity, no prior completions"], default="Identity unavailable")
    frame["duration_band"] = pd.cut(frame["actual_days"], [0, 1, 3, 7, 20, np.inf], include_lowest=True, labels=BANDS)
    for name, value in points.items():
        frame[name] = value[window.n:]
    frame[["P10", "P50", "P90"]] = interval[window.n:]
    frame["quantile_crossed_before_sorting"] = crossing[window.n:]
    for name, (gate, p) in gates.items():
        frame[f"{name}_probability"] = p[window.n:]
        frame[f"{name}_boundary_days"] = gate.boundary
        frame[f"{name}_decision_cutoff"] = gate.cutoff
        frame[f"{name}_predicted_long"] = p[window.n:] >= gate.cutoff
    numeric = [*points, "P10", "P50", "P90"]
    assert frame["issue_key"].is_unique and np.isfinite(frame[numeric].to_numpy()).all()
    assert (frame[numeric] >= 0).all().all()
    assert frame.loc[frame.registered_mature, "issue_key"].tolist() == mature["issue_key"].tolist()
    assert frame["P10"].le(frame["P50"]).all() and frame["P50"].le(frame["P90"]).all()
    np.testing.assert_array_equal(frame["P50"], frame["M7"])
    return frame


def cohort_frames(frame):
    return {"Registered mature": frame.loc[frame.registered_mature], "All observed": frame}


def point_scores(rows, model):
    actual, prediction = rows["actual_days"], rows[model]
    residual = prediction - actual
    baseline = mae(actual, rows["E0"])
    loss = residual.abs().mean()
    return {"n": len(rows), "actual_median_days": actual.median(), "predicted_median_days": prediction.median(),
            "mae": loss, "rmse": np.sqrt(residual.pow(2).mean()), "bias_days": residual.mean(),
            "underprediction_rate": residual.lt(0).mean(), "gain_vs_E0_days": baseline - loss,
            "gain_vs_E0_pct": 100 * (baseline - loss) / baseline if baseline else np.nan}


def comparison(frame, points, fit_y, cv, timing, feature, best, primary, gate):
    result = []
    model_names = ARCHITECTURES | REFERENCE_NAMES
    for cohort, rows in cohort_frames(frame).items():
        actual = rows["actual_days"]
        long = actual.gt(3)
        for model in points:
            info = point_scores(rows, model)
            ref_feature = ("—" if model == "E0" else "Prior hybrid + structure/history") if model in REFERENCES else feature
            if model == "M0":
                ref_feature = "—"
            scale = ("—" if model in ("M0", "E0") else "log1p") if model not in best.index else best.loc[model, "scale"]
            family = (best.loc[model, "family"] if model in best.index else
                      "Median" if model in ("M0", "E0") else "Ridge")
            prediction = rows[model]
            routed = model in ("M3", "M4", "M5", "M6", "E4", "E5", "E6-median")
            gate_name = "reference" if model.startswith("E") else "routing"
            gate_boundary = 3 if model.startswith("E") else gate.boundary
            gate_long = actual.gt(gate_boundary)
            record = {"cohort": cohort, "model": model, "name": model_names[model], "primary": model == primary,
                      "feature_set": ref_feature, "regression_family": family, "target_transform": scale,
                      "training_mae": mae(fit_y, points[model][:len(fit_y)]),
                      "cv_mean_mae": cv[model].mean(), "cv_std_mae": cv[model].std(),
                      "folds_beating_E0": int(cv[model].lt(cv["E0"]).sum()),
                      "validation_n": len(rows), "validation_mae": info["mae"], "validation_rmse": info["rmse"],
                      "validation_r2": r2_score(actual, prediction),
                      "spearman": spearmanr(actual, prediction).statistic if prediction.nunique() > 1 else np.nan,
                      "long_task_mae_gt3": mae(actual[long], prediction[long]),
                      "point_long_recall_gt3": prediction[long].gt(3).mean(),
                      "gate_boundary_days": gate_boundary if routed else np.nan,
                      "gate_long_recall_at_boundary": rows.loc[gate_long, f"{gate_name}_predicted_long"].mean() if routed else np.nan,
                      "prediction_bias_days": info["bias_days"], "improvement_vs_E0_pct": info["gain_vs_E0_pct"],
                      "training_seconds": timing[model]}
            for reference in BASELINES:
                low, high, pct_low, pct_high = paired_interval(rows, model, reference)
                record.update({f"gain_vs_{reference}_days": mae(actual, rows[reference]) - info["mae"],
                               f"{reference}_weekly_low_days": low, f"{reference}_weekly_high_days": high,
                               f"{reference}_weekly_low_pct": pct_low, f"{reference}_weekly_high_pct": pct_high})
            record["E0_two_week_low_days"], record["E0_two_week_high_days"], _, _ = paired_interval(rows, model, "E0", 2)
            result.append(record)
    return pd.DataFrame(result)


def error_groups(frame, models):
    results = []
    fields = ["duration_band", "description_state", "task_type", "priority", "project", "assignee_history"]
    for cohort, rows in cohort_frames(frame).items():
        for field in fields:
            for label, group in rows.groupby(field, observed=True, dropna=False):
                for model in models:
                    results.append({"cohort": cohort, "group_field": field, "group": label, "model": model,
                                    **point_scores(group, model)})
    return pd.DataFrame(results)


def largest_errors(frame, model):
    tables = []
    fields = ["issue_key", "prediction_at", "registered_mature", "actual_days", model, "duration_band",
              "verified_title", "title_word_count", "description_word_count", "description_state", "task_type",
              "priority", "project", "assignee_history", "assignee_prior_count", "creation_to_start_days",
              "routing_probability", "three_day_probability", "P10", "P90"]
    for cohort, rows in cohort_frames(frame).items():
        result = rows[fields].rename(columns={model: "predicted_days"}).copy()
        result["residual_days"] = result["predicted_days"] - result["actual_days"]
        result["absolute_error_days"] = result["residual_days"].abs()
        tables.append(result.sort_values(["absolute_error_days", "issue_key"], ascending=[False, True]).head(20)
                      .assign(cohort=cohort, model=model))
    return pd.concat(tables, ignore_index=True)


def interval_metrics(frame):
    records = []
    for cohort, rows in cohort_frames(frame).items():
        for group, subset in (("All", rows), (">3 days", rows.loc[rows.actual_days.gt(3)]),
                              (">20 days", rows.loc[rows.actual_days.gt(20)])):
            actual = subset["actual_days"]
            records.append({"cohort": cohort, "group": group, "n": len(subset),
                            **{f"pinball_P{int(q * 100)}": mean_pinball_loss(actual, subset[f"P{int(q * 100)}"], alpha=q)
                               for q in QUANTILES},
                            "p50_mae": mae(actual, subset.P50),
                            "interval_coverage": actual.between(subset.P10, subset.P90).mean(),
                            "mean_interval_width_days": (subset.P90 - subset.P10).mean(),
                            "crossing_rate_before_sorting": subset.quantile_crossed_before_sorting.mean()})
    return pd.DataFrame(records)


def outer_classification(window, feature, archive, cutoff, score, mature, gates, reference_gate, reference_p, reference_points):
    gates_with_prob = {"reference": (reference_gate, reference_p)}
    results = []
    support = {"reference": 0}
    points = dict(reference_points)
    always_short = {}
    x = window.matrix(feature)
    shared, _ = forecast(x, window.y, "Ridge", "log1p")
    for name, gate in gates.items():
        p, support[name] = gate_with_calibration(window, feature, gate, archive, cutoff)
        gates_with_prob[name] = (gate, p)
        by_class = experts(window, x, gate.boundary, shared)[0]
        points[name] = by_class[np.arange(len(p)), (p >= gate.cutoff).astype(int)]
        always_short[name] = by_class[:, 0]
    for name, (gate, p) in gates_with_prob.items():
        for cohort, rows in cohort_frames(score.assign(registered_mature=score.index.isin(mature.index))).items():
            select = score.index.isin(rows.index)
            y = rows[TARGET].to_numpy()
            results.append({"cohort": cohort, "gate": name, "boundary_days": gate.boundary,
                            "decision_cutoff": gate.cutoff, "family": gate.family, "cost": gate.cost,
                            "calibration": gate.calibration, "calibration_n": support[name],
                            **class_metrics(y > gate.boundary, p[window.n:][select], gate.cutoff),
                            "duration_mae": mae(y, points[name][window.n:][select]),
                            "always_short_mae": mae(y, always_short[name][window.n:][select])
                            if name in always_short else np.nan})
    return pd.DataFrame(results), gates_with_prob


def permutation_importance(window, feature, best, repeats=12):
    """Measure group-level importance on the fifth CV score window with an M1 model fit on its training rows."""
    from scipy import sparse

    x = window.matrix(feature)
    spec = best.loc["M1"]
    original, model = forecast(x, window.y, spec["family"], spec["scale"])
    actual = window.rows[TARGET].to_numpy()[window.n:]
    base = mae(actual, original[window.n:])
    groups = FEATURES[feature]
    test = {name: window.blocks[name][window.n:] for name in groups}
    rng = np.random.default_rng(SEED)
    order = [rng.permutation(len(actual)) for _ in range(repeats)]
    records = []
    for name in groups:
        losses = []
        for perm in order:
            permuted = sparse.hstack([test[key][perm] if key == name else test[key] for key in groups], format="csr")
            predicted = model.predict(permuted)
            if spec["scale"] == "log1p":
                predicted = np.expm1(predicted)
            losses.append(mae(actual, np.maximum(0, predicted)) - base)
        records.append({"block": name, "mean_mae_increase": np.mean(losses), "sd_mae_increase": np.std(losses, ddof=1)})
    return pd.DataFrame(records).sort_values("mean_mae_increase", ascending=False)


def learning_curves(data, final_fold, feature, best, gate, archive, primary):
    fit, score, cutoff = final_fold
    models = tuple(dict.fromkeys(("M0", "M1", primary)))
    records = []
    for share in (.25, .50, .75, 1.):
        prefix_end = fit.iloc[int(len(fit) * share) - 1]["prediction_at"] if share < 1 else cutoff
        prefix = fit.loc[fit["prediction_at"].lt(prefix_end) & fit["resolved_at"].lt(prefix_end)]
        window = Window(data, prefix, score, prefix_end)
        points, *_ = evaluate_models(window, feature, best, gate, archive, prefix_end, only=models)
        records.extend({"training_fraction": share, "fit_n": len(prefix), "model": model,
                        "mae": mae(score[TARGET], point[window.n:])} for model, point in points.items())
    return pd.DataFrame(records)
