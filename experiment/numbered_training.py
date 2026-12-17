"""Training and replay for experiments 1 and 2.

F4 and the 2/10-day probability mixture follow experiment_long_tail_duration_modeling,
cells 5 and 13 (zero-based). All rows in a window share the same fitted transforms.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler, normalize
from threadpoolctl import threadpool_limits

root = Path(__file__).resolve().parents[1]
for directory in ("machine-learning", "experiment/duration_improvement", "experiment/hybrid_duration",
                  "experiment/duration_prediction_improvement"):
    path = str(root / directory)
    if path not in sys.path:
        sys.path.insert(0, path)

from cohorts import VALIDATION_START
from duration_features import completion_mask
from features import CATEGORIES, Window, load_inputs, rich_history
from hybrid_features import fit_lexical, lexical_text
from models import forecast, gate_estimator
from preprocessing import TARGET
from reference import replay

SEED = 42
CORE = {"Assignee mean": ["assignee_mean"], "Type and project history": ["type_median", "project_median"]}
EXTRA = {"Historical counts": ["assignee_count", "global_count"],
         "Historical spread": ["assignee_median", "assignee_p25", "assignee_p75", "assignee_p90", "assignee_sd"]}
LEXICAL = ("Title TF-IDF", "Description TF-IDF")
SEMANTIC = ("Title MiniLM", "Description MiniLM")
F1 = ("Categories", *CORE)
F2 = (*LEXICAL, *SEMANTIC)
F3 = F1 + F2
F4 = F3 + ("Description state", "Text lengths", *EXTRA, "Semantic neighbors")


def neighbors(data, requests, fit, cutoff):
    eligible = completion_mask(requests, fit, cutoff)
    vectors = data.vectors[f"combined:{data.rep.mini_mode}"]
    similarity = vectors.loc[requests.index].to_numpy() @ vectors.loc[fit.index].to_numpy().T
    labels = fit[TARGET].to_numpy()
    records = []
    for sims, allowed in zip(similarity, eligible, strict=True):
        candidates = np.flatnonzero(allowed & (sims > 0))
        top = candidates[np.argsort(-sims[candidates], kind="stable")[:10]]
        values = labels[top]
        records.append((len(top), sims[top[0]], np.median(values), np.quantile(values, .9), np.std(values))
                       if len(top) else (0, 0, 0, 0, 0))
    return pd.DataFrame(records, index=requests.index, columns=[
        "neighbor count", "best cosine", "neighbor median", "neighbor p90", "neighbor SD"])

class Features:
    def __init__(self, data, fit, score, cutoff):
        self.rows = pd.concat([fit, score], verify_integrity=True)
        self.n = len(fit)
        self.blocks = {}
        self.history = rich_history(data, self.rows, fit, cutoff)
        self.neighbor_history = neighbors(data, self.rows, fit, cutoff)
        idx = self.rows.index

        def categorical(key, fields):
            values = data.categories.loc[idx, fields]
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(values.iloc[:self.n])
            self.blocks[key] = encoder.transform(values)

        def numeric(key, frame):
            values = frame.to_numpy()
            scaler = StandardScaler().fit(values[:self.n])
            self.blocks[key] = np.clip(scaler.transform(values), -8, 8)

        categorical("Categories", CATEGORIES[:3])
        categorical("Description state", CATEGORIES[3:])
        numeric("Text lengths", data.words.loc[idx])
        for key, cols in (CORE | EXTRA).items():
            numeric(key, np.log1p(self.history[cols]))
        numeric("Semantic neighbors", np.log1p(self.neighbor_history))

        text = data.text.loc[idx]
        fitted = fit_lexical(text.iloc[:self.n], data.rep)
        for field in ("title", "description"):
            weight = data.rep.description_weight if field == "description" else 1.
            transforms = [vec.transform(lexical_text(text, data.rep.cleaner, field))
                          for key, vec in fitted if key == field]
            if transforms:
                matrix = normalize(sparse.hstack(transforms, format="csr"))
                if matrix.shape[1] > 1:
                    reducer = TruncatedSVD(min(16, matrix.shape[1] - 1, self.n - 1), random_state=SEED)
                    matrix = reducer.fit(matrix[:self.n]).transform(matrix)
                else:
                    matrix = matrix.toarray()
            else:
                matrix = np.empty((len(self.rows), 0))
            self.blocks[f"{field.title()} TF-IDF"] = matrix * weight * data.rep.lexical_weight
            emb = data.vectors[f"{field}:{data.rep.mini_mode}"].loc[idx].to_numpy()
            pca = PCA(n_components=min(16, self.n - 1, emb.shape[1]), svd_solver="randomized", random_state=SEED)
            self.blocks[f"{field.title()} MiniLM"] = (
                pca.fit(emb[:self.n]).transform(emb) * weight * data.rep.semantic_weight)

    def matrix(self, blocks):
        return np.column_stack([self.blocks[key] for key in blocks])

def mixtures(x, y):
    """Fit one logistic gate and combine 49 equally spaced quantiles per class."""
    n = len(y)
    labels = np.searchsorted([2, 10], y)
    gate = gate_estimator("Logistic Regression").fit(x[:n], labels)
    p = np.zeros((len(x) - n, 3))
    p[:, gate.classes_] = gate.predict_proba(x[n:])
    p /= p.sum(axis=1, keepdims=True)
    quantiles = (np.arange(49) + .5) / 49
    mass = np.repeat(p / 49, 49, axis=1)
    column = (mass.cumsum(axis=1) >= .5).argmax(axis=1)
    out = {"long": p.argmax(axis=1) == 2}
    bounds = [(0., 2.), (np.nextafter(2., np.inf), 10.), (np.nextafter(10., np.inf), np.inf)]
    for model in ["M3", "M4"]:
        points = []
        for k, (low, high) in enumerate(bounds):
            mask = labels == k
            group = y[mask]
            if model == "M4" and len(group) >= 20:
                expert = GradientBoostingRegressor(n_estimators=55, max_depth=2,
                    min_samples_leaf=12, learning_rate=.05, random_state=SEED)
                pred = expert.fit(x[:n][mask], group).predict(x)
            else:
                pred = np.full(len(x), np.median(group if len(group) else np.clip(y, low, high)))
            pred = np.clip(pred, low, high)
            residual = np.log1p(group) - np.log1p(pred[:n][mask])
            adjustment = np.quantile(residual, quantiles) if len(group) else np.zeros(49)
            values = np.expm1(np.log1p(pred[n:, None]) + adjustment)
            points.append(np.clip(values, low, high))
        out[model] = np.column_stack(points)[np.arange(len(p)), column]
    return out


def predict(data, fit, score, cutoff, key, mature_ids, variants):
    assert fit.resolved_at.lt(cutoff).all() and score.prediction_at.ge(cutoff).all()
    ft = Features(data, fit, score, cutoff)
    x = ft.matrix(F4)
    y = fit[TARGET].to_numpy()
    n = len(y)
    benchmark = mixtures(x, y)
    refs, _, _ = replay(data, fit, score, cutoff)
    prior = Window(data, fit, score, cutoff)
    m1, _ = forecast(prior.matrix("F2"), y, "XGBoost absolute", "log1p")
    ridge = Ridge(alpha=4., solver="lsqr").fit(x[:n], np.log1p(y))
    out = score[["issue_key", "prediction_at", TARGET]].rename(columns={TARGET: "actual_days"})
    out[["task_type", "priority", "project", "description_state"]] = data.categories.loc[score.index, CATEGORIES]
    out["window"] = key
    out["mature"] = score.issue_key.isin(mature_ids) if key == "validation" else True
    out["has_history"] = ft.history.loc[score.index, "assignee_count"].gt(0)
    out["E0"] = refs["E0"][n:]
    out["E6-median"] = refs["E6-median"][n:]
    out["M1"] = m1[n:]
    out["Ridge"] = np.maximum(0., np.expm1(ridge.predict(x)[n:]))
    out["M3"], out["M4"], out["M3_long"] = benchmark["M3"], benchmark["M4"], benchmark["long"]
    np.testing.assert_allclose(out["E0"], np.median(y))
    assert np.isfinite(out[["E0","M1","E6-median","Ridge","M3","M4"]]).all().all()
    out["actual_start_date"] = score.actual_start_date
    if variants:
        from numbered_features import feature_blocks
        extra = feature_blocks(data, ft.rows, fit, cutoff, ft.history)
        for variant, blocks in variants.items():
            if not blocks:
                result = benchmark
            else:
                inputs = [b for b in F4 if b != "Semantic neighbors" or "no_neighbors" not in blocks]
                arrays = [extra[b] for b in blocks if b != "no_neighbors"]
                result = mixtures(np.column_stack([ft.matrix(inputs), *arrays]), y)
            for suffix, values in result.items():
                out[f"{variant}_{suffix}"] = values
    return out


def run(variants=None, *, cv_only=False, validation_only=False):
    """Return one row per scored issue. Use cv_only to select features before validation."""
    if cv_only and validation_only:
        raise ValueError("Select CV or validation, or leave both flags off for both.")
    from max30_data import load_max30, inputs_max30
    rows, train, mature, observed, folds, _, config = load_max30(root)
    windows = [] if validation_only else [(str(i), *fold) for i, fold in enumerate(folds, 1)]
    if not cv_only:
        windows.append(("validation", train, observed, VALIDATION_START))
    data = inputs_max30(root, rows, config)
    with threadpool_limits(limits=1):
        frames = [predict(data, fit, score, cutoff, key, mature.issue_key, variants)
                  for key, fit, score, cutoff in windows]
    return pd.concat(frames, ignore_index=True)
