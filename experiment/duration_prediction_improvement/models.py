"""Bounded chronological comparisons for regression, routing and intervals."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (auc, average_precision_score, brier_score_loss, confusion_matrix,
                             log_loss, precision_recall_curve, roc_auc_score)
from xgboost import XGBClassifier, XGBRegressor

from features import FEATURES, SEED, TARGET

BOUNDARIES = (1, 2, 3, 7)
CUTS = np.linspace(.10, .90, 17).round(2)
FAMILIES = ("Logistic Regression", "Random Forest", "Gradient Boosting", "XGBoost")
REGRESSORS = ("Ridge", "Random Forest", "Gradient Boosting Huber", "Gradient Boosting absolute",
              "XGBoost absolute")
TARGET_SCALES = ("raw", "log1p")
ARCHITECTURES = {
    "M0": "Training median", "M1": "Single regression", "M2": "Description experts",
    "M3": "Hard duration routing", "M4": "Hard description and duration routing",
    "M5": "Probability-weighted point mixture", "M6": "Conditional mixture median",
    "M7": "Quantile regression",
}
QUANTILES = (.10, .50, .90)
MIN_EXPERT = 20


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - p)))


def regressor(family, quantile=None):
    if family == "Ridge":
        return Ridge(alpha=4.0, solver="lsqr")
    if family == "Random Forest":
        return RandomForestRegressor(n_estimators=64, max_depth=5, min_samples_leaf=12,
                                     random_state=SEED, n_jobs=1)
    if family == "XGBoost absolute":
        return XGBRegressor(objective="reg:absoluteerror", n_estimators=70, max_depth=2, min_child_weight=8,
                            learning_rate=.05, n_jobs=1, random_state=SEED)
    loss = {"Gradient Boosting Huber": "huber", "Gradient Boosting absolute": "absolute_error",
            "Quantile": "quantile"}[family]
    return GradientBoostingRegressor(loss=loss, alpha=.9 if quantile is None else quantile,
                                     n_estimators=70, max_depth=2, min_samples_leaf=12,
                                     learning_rate=.05, random_state=SEED)


def forecast(x, y, family, scale, mask=None, quantile=None):
    model = regressor(family, quantile)
    fit = x[:len(y)]
    if mask is not None:
        fit, y = fit[mask], y[mask]
    model.fit(fit, np.log1p(y) if scale == "log1p" else y)
    predicted = model.predict(x)
    if scale == "log1p":
        predicted = np.expm1(predicted)
    predicted = np.maximum(predicted, 0.)
    assert np.isfinite(predicted).all()
    return predicted, model


def feature_screen(windows):
    records = []
    for i, w in enumerate(windows, 1):
        actual = w.rows[TARGET].to_numpy()[w.n:]
        for name in FEATURES:
            x = w.matrix(name)
            predicted, _ = forecast(x, w.y, "Ridge", "log1p")
            records.append({"fold": i, "feature_set": name, "dimensions": x.shape[1],
                            "cv_mae": mae(actual, predicted[w.n:])})
    records = pd.DataFrame(records)
    table = records.groupby("feature_set", sort=False).agg(
        mean_cv_mae=("cv_mae", "mean"), std_cv_mae=("cv_mae", "std"), mean_dimensions=("dimensions", "mean"))
    anchor = records.pivot(index="fold", columns="feature_set", values="cv_mae")["F3"]
    records["gain_vs_F3_days"] = records["fold"].map(anchor) - records["cv_mae"]
    table["gain_vs_F3_days"] = (table.loc["F3", "mean_cv_mae"] - table["mean_cv_mae"])
    table["fold_wins_vs_F3"] = records.assign(win=records["gain_vs_F3_days"].gt(0)).groupby("feature_set")["win"].sum()
    candidates = [f"F{i}" for i in range(1, 9)] + ["F8-select"]
    return records, table.sort_values("mean_cv_mae"), table.loc[candidates, "mean_cv_mae"].idxmin()


def gate_estimator(family):
    if family == "Logistic Regression":
        return LogisticRegression(C=.25, max_iter=1200, random_state=SEED)
    if family == "Random Forest":
        return RandomForestClassifier(n_estimators=80, max_depth=5, min_samples_leaf=8, random_state=SEED, n_jobs=1)
    if family == "Gradient Boosting":
        return GradientBoostingClassifier(n_estimators=60, max_depth=2, min_samples_leaf=8, learning_rate=.05,
                                          random_state=SEED)
    return XGBClassifier(n_estimators=60, max_depth=2, min_child_weight=4, learning_rate=.05,
                         eval_metric="logloss", random_state=SEED, n_jobs=1)


def gate_probability(x, labels, family, cost):
    if np.unique(labels).size < 2:
        model = DummyClassifier(strategy="prior").fit(x[:len(labels)], labels)
        return np.full(x.shape[0], float(model.classes_[0]))
    weight = None
    if cost == "balanced":
        rate = labels.mean()
        weight = np.where(labels, .5 / rate, .5 / (1 - rate))
    model = gate_estimator(family).fit(x[:len(labels)], labels, sample_weight=weight)
    return model.predict_proba(x)[:, 1]


def gate_matrix(window, features):
    # Use a compact supervised-model input if the matched feature set is wide; no extra fitted projection.
    if features in ("F6", "F7"):
        blocks = tuple(k for k in FEATURES[features] if k not in ("TF-IDF", "title MiniLM", "description MiniLM"))
        blocks += ("SVD",) if features == "F6" else ("SVD", "PCA")
        from scipy.sparse import hstack
        return hstack([window.blocks[k] for k in blocks], format="csr")
    return window.matrix(features)


def calibrate(p, archive, cutoff):
    """Sigmoid calibration from earlier OOF scores with outcomes mature at this cutoff."""
    if archive:
        sample = pd.concat(archive, ignore_index=True)
        sample = sample.loc[sample["resolved_at"].lt(cutoff)]
        counts = sample["long"].value_counts()
        if len(counts) == 2 and counts.min() >= 10:
            def logits(values):
                return logit(np.clip(np.asarray(values), 1e-5, 1 - 1e-5)).reshape(-1, 1)

            model = LogisticRegression(C=1., random_state=SEED).fit(logits(sample["p"]), sample["long"])
            return model.predict_proba(logits(p))[:, 1], len(sample)
    return p, 0


def class_metrics(actual, probability, cutoff):
    route = probability >= cutoff
    tn, fp, fn, tp = confusion_matrix(actual, route, labels=[False, True]).ravel()
    both = np.unique(actual).size == 2
    precision = tp / (tp + fp) if tp + fp else 0.
    recall = tp / (tp + fn) if tp + fn else 0.
    specificity = tn / (tn + fp) if tn + fp else np.nan
    pr, re, _ = precision_recall_curve(actual, probability) if both else (None, None, None)
    return {"n": len(actual), "long_n": int(actual.sum()), "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "precision": precision, "recall": recall, "f1": 2 * precision * recall / (precision + recall)
            if precision + recall else 0., "balanced_accuracy": (recall + specificity) / 2 if both else np.nan,
            "roc_auc": roc_auc_score(actual, probability) if both else np.nan,
            "pr_auc": auc(re, pr) if both else np.nan,
            "average_precision": average_precision_score(actual, probability) if both else np.nan,
            "brier": brier_score_loss(actual, probability), "log_loss": log_loss(actual, probability, labels=[0, 1])}


def threshold_screen(y, p, points, boundary):
    """Reuse probability-only metrics while testing end-to-end losses at every routing cutoff."""
    invariant = class_metrics(y > boundary, p, .5)
    actual = y > boundary
    long_n = int(actual.sum())
    short_n = len(y) - long_n
    short_loss, long_loss = np.abs(y[:, None] - points).T
    always_short_mae = float(short_loss.mean())
    for cut in CUTS:
        route = p >= cut
        tp = int(np.count_nonzero(route & actual))
        fp = int(np.count_nonzero(route & ~actual))
        fn, tn = long_n - tp, short_n - fp
        precision = tp / max(tp + fp, 1)
        recall = tp / max(long_n, 1)
        yield {"decision_cutoff": cut, **invariant, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
               "precision": precision, "recall": recall, "f1": 2 * tp / max(2 * tp + fp + fn, 1),
               "balanced_accuracy": (recall + tn / short_n) / 2 if min(long_n, short_n) else np.nan,
               "duration_mae": float(np.where(route, long_loss, short_loss).mean()),
               "always_short_mae": always_short_mae}


def description_forecasts(window, x, shared):
    predictions = shared.copy()
    for state in ("Verified present", "Verified blank"):
        state_mask = window.states == state
        mask = state_mask[:window.n]
        if mask.sum() >= MIN_EXPERT:
            prediction, _ = forecast(x, window.y, "Ridge", "log1p", mask)
            predictions[state_mask] = prediction[state_mask]
    return predictions


def experts(window, x, boundary, shared):
    y = window.y
    long = y > boundary
    bounds = ((0, boundary), (np.nextafter(float(boundary), np.inf), np.inf))
    general = np.empty((len(shared), 2))
    four = np.empty_like(general)
    spreads = []
    for k, mask in enumerate((~long, long)):
        point = shared if not mask.any() else np.full(len(shared), np.median(y[mask]))
        if mask.sum() >= MIN_EXPERT:
            point, _ = forecast(x, y, "Ridge", "log1p", mask)
        general[:, k] = np.clip(point, *bounds[k])
        four[:, k] = general[:, k]
        for state in ("Verified present", "Verified blank"):
            state_mask = window.states == state
            group = mask & state_mask[:window.n]
            if group.sum() >= MIN_EXPERT:
                prediction, _ = forecast(x, y, "Ridge", "log1p", group)
                four[state_mask, k] = np.clip(prediction[state_mask], *bounds[k])
        four[window.states == "Unknown", k] = shared[window.states == "Unknown"]
        log_group = np.log1p(y[mask])
        spread = np.quantile(log_group, (np.arange(99) + .5) / 99) - np.median(log_group) if len(log_group) else np.zeros(99)
        spreads.append(spread)
    return general, four, np.asarray(spreads), np.asarray(bounds)


def route_points(probability, cutoff, bundle):
    general, four, spans, bounds = bundle
    route = probability >= cutoff
    row = np.arange(len(probability))
    k = route.astype(int)
    # Classes have disjoint support. Locate the .50 overall quantile inside the selected class.
    side = probability > .5
    rank = np.where(side, (probability - .5) / np.maximum(probability, 1e-12),
                    .5 / np.maximum(1 - probability, 1e-12))
    index = np.clip(np.ceil(rank * spans.shape[1] - 1e-12).astype(int) - 1, 0, spans.shape[1] - 1)
    median = np.clip(np.expm1(np.log1p(general[row, side.astype(int)]) + spans[side.astype(int), index]),
                     bounds[side.astype(int), 0], bounds[side.astype(int), 1])
    return {"M3": general[row, k], "M4": four[row, k],
            "M5": (1 - probability) * general[:, 0] + probability * general[:, 1], "M6": median}


@dataclass(frozen=True)
class Gate:
    boundary: int
    family: str
    cost: str
    calibration: str
    cutoff: float


def classification_screen(windows, specs, feature):
    archive, probabilities, bundles, records = {}, {}, {}, []
    for i, (window, (_, score, cutoff)) in enumerate(zip(windows, specs, strict=True), 1):
        x, gate_x = window.matrix(feature), gate_matrix(window, feature)
        shared, _ = forecast(x, window.y, "Ridge", "log1p")
        y = score[TARGET].to_numpy()
        for boundary in BOUNDARIES:
            bundle = experts(window, x, boundary, shared)
            bundles[i, boundary] = bundle
            for family in FAMILIES:
                for cost in ("native", "balanced"):
                    key = (boundary, family, cost)
                    earlier = archive.setdefault(key, [])
                    p = gate_probability(gate_x, window.y > boundary, family, cost)
                    calibrated, n_cal = calibrate(p, earlier, cutoff)
                    for mode, values, support in (("none", p, 0), ("sigmoid", calibrated, n_cal)):
                        probabilities[i, *key, mode] = values
                        for result in threshold_screen(y, values[window.n:], bundle[0][window.n:], boundary):
                            records.append({"cohort": "CV", "fold": i, "boundary_days": boundary, "family": family,
                                            "cost": cost, "calibration": mode, "calibration_n": support, **result})
                    earlier.append(pd.DataFrame({"p": p[window.n:], "long": y > boundary, "issue_key": score["issue_key"],
                                                 "resolved_at": score["resolved_at"]}))
    table = pd.DataFrame(records)
    keys = ["boundary_days", "family", "cost", "calibration", "decision_cutoff"]
    ranking = table.groupby(keys, as_index=False).agg(mean_cv_duration_mae=("duration_mae", "mean"),
                                                       mean_cv_brier=("brier", "mean"))
    ranking = ranking.sort_values(["mean_cv_duration_mae", "mean_cv_brier", *keys], kind="stable").reset_index(drop=True)

    def make_gate(row):
        return Gate(int(row.boundary_days), row.family, row.cost, row.calibration, float(row.decision_cutoff))

    return table, ranking, make_gate(ranking.iloc[0]), make_gate(ranking.loc[ranking.boundary_days.eq(3)].iloc[0]), archive, probabilities, bundles


def gate_with_calibration(window, feature, gate, archive, cutoff):
    p = gate_probability(gate_matrix(window, feature), window.y > gate.boundary, gate.family, gate.cost)
    if gate.calibration == "sigmoid":
        return calibrate(p, archive[(gate.boundary, gate.family, gate.cost)], cutoff)
    return p, 0


def quantile_forecasts(x, y, scale):
    raw = np.column_stack([forecast(x, y, "Quantile", scale, quantile=q)[0] for q in QUANTILES])
    crossing = np.any(np.diff(raw, axis=1) < 0, axis=1)
    return np.sort(raw, axis=1), crossing


def architecture_screen(windows, feature, gate, probabilities, bundles):
    grid, cv = [], []
    for i, w in enumerate(windows, 1):
        x, y = w.matrix(feature), w.rows[TARGET].to_numpy()[w.n:]
        median = np.full(x.shape[0], np.median(w.y))
        for family in REGRESSORS:
            for scale in TARGET_SCALES:
                point, _ = forecast(x, w.y, family, scale)
                grid.append((i, "M1", family, scale, mae(y, point[w.n:])))
        for scale in TARGET_SCALES:
            q, _ = quantile_forecasts(x, w.y, scale)
            grid.append((i, "M7", "Quantile", scale, mae(y, q[w.n:, 1])))
        shared, _ = forecast(x, w.y, "Ridge", "log1p")
        p = probabilities[i, gate.boundary, gate.family, gate.cost, gate.calibration]
        points = {"M0": median, "M2": description_forecasts(w, x, shared)}
        points.update(route_points(p, gate.cutoff, bundles[i, gate.boundary]))
        cv.extend((i, model, mae(y, point[w.n:])) for model, point in points.items())
    grid = pd.DataFrame(grid, columns=["fold", "model", "family", "scale", "cv_mae"])
    config = grid.groupby(["model", "family", "scale"], as_index=False)["cv_mae"].mean().sort_values("cv_mae")
    best = config.drop_duplicates("model").set_index("model")
    for model, row in best.iterrows():
        chosen = grid.loc[grid["model"].eq(model) & grid["family"].eq(row["family"]) & grid["scale"].eq(row["scale"])]
        cv.extend(chosen[["fold", "model", "cv_mae"]].itertuples(index=False, name=None))
    cv = pd.DataFrame(cv, columns=["fold", "model", "cv_mae"]).pivot(index="fold", columns="model", values="cv_mae")
    # The incumbent remains a benchmark. Freeze the best learned challenger before outer evaluation.
    primary = cv.drop(columns="M0").mean().idxmin()
    return grid, cv, best, primary


def evaluate_models(window, feature, best, gate, archive, cutoff, only=None):
    """Fit the frozen configurations once and forecast both training and scoring rows."""
    x = window.matrix(feature)
    points, timing = {}, {}
    intervals = crossing = fitted = probability = None
    support = 0
    names = tuple(ARCHITECTURES) if only is None else only
    if "M0" in names:
        start = perf_counter()
        points["M0"] = np.full(x.shape[0], np.median(window.y))
        timing["M0"] = perf_counter() - start
    if "M1" in names:
        start = perf_counter()
        spec = best.loc["M1"]
        points["M1"], fitted = forecast(x, window.y, spec["family"], spec["scale"])
        timing["M1"] = perf_counter() - start
    if any(name in names for name in ("M2", "M3", "M4", "M5", "M6")):
        start = perf_counter()
        shared, _ = forecast(x, window.y, "Ridge", "log1p")
        shared_time = perf_counter() - start
        if "M2" in names:
            start = perf_counter()
            points["M2"] = description_forecasts(window, x, shared)
            timing["M2"] = shared_time + perf_counter() - start
        if any(name in names for name in ("M3", "M4", "M5", "M6")):
            start = perf_counter()
            probability, support = gate_with_calibration(window, feature, gate, archive, cutoff)
            bundle = experts(window, x, gate.boundary, shared)
            routed = route_points(probability, gate.cutoff, bundle)
            router_time = shared_time + perf_counter() - start
            for model, point in routed.items():
                if model in names:
                    points[model] = point
                    timing[model] = router_time
    if "M7" in names:
        start = perf_counter()
        intervals, crossing = quantile_forecasts(x, window.y, best.loc["M7", "scale"])
        points["M7"] = intervals[:, 1]
        timing["M7"] = perf_counter() - start
    return points, timing, intervals, crossing, fitted, probability, support
