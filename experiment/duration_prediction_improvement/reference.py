"""Replay E0/E4/E5/E6-median from data_quality_and_predictability_analysis.ipynb, cells 37 and 39."""

from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler, normalize
from threadpoolctl import threadpool_limits

from preprocessing import TARGET
from development_experiment import RIDGE_PARAMS
from duration_features import completion_mask, historical_blocks
from hybrid_features import fit_lexical, lexical_text

SEED = 42
minimum_expert = 20
state_key = "Description availability"
lexical_keys = ["Title TF-IDF", "Description TF-IDF"]
semantic_keys = ["Title MiniLM", "Description MiniLM"]
REFERENCES = ("E0", "E4", "E5", "E6-median")


class ReferenceWindow:
    """Transform fit and score rows with fitted state restricted to the current training window."""

    def __init__(self, data, fit, score, cutoff):
        assert fit["prediction_at"].lt(cutoff).all() and fit["resolved_at"].lt(cutoff).all()
        assert score["prediction_at"].ge(cutoff).all()
        self.rows = pd.concat([fit, score], verify_integrity=True)
        self.n_fit = len(fit)
        self.target_fit = fit[TARGET].to_numpy()
        # Description-specific experts require one of the two verified title cohorts.
        routable_state = data.state.where(data.title.ne(""), "Unknown")
        self.states = routable_state.loc[self.rows.index].to_numpy()
        self.blocks = {}

        def categorical(name, field):
            values = data.categories.loc[self.rows.index, [field]]
            encoder = OneHotEncoder(handle_unknown="ignore").fit(values.iloc[:self.n_fit])
            self.blocks[name] = encoder.transform(values) * .25

        def numeric(name, values):
            values = values.loc[self.rows.index].to_numpy(dtype=float)
            scaler = StandardScaler().fit(values[:self.n_fit])
            self.blocks[name] = sparse.csr_matrix(np.clip(scaler.transform(values), -8, 8) * .15)

        for name, field in [("Task type", "task_type_standard"), ("Priority", "priority_standard"),
                            ("Project", "project_id"), (state_key, "description state")]:
            categorical(name, field)
        numeric("Title word count", data.words[["title words"]])
        numeric("Description word count", data.words[["description words"]])
        numeric("Work-start calendar", data.clock.drop(columns="creation to start"))
        numeric("Creation-to-start age", data.clock[["creation to start"]])
        scope = data.categories.loc[self.rows.index]
        identities = data.ids.loc[self.rows.index]
        category_history, personal_history, _ = historical_blocks(
            scope, scope.iloc[:self.n_fit], identities, identities.iloc[:self.n_fit],
            completion_mask(self.rows[["issue_key", "prediction_at"]], fit, cutoff), self.target_fit)
        numeric("Assignee mean and median", np.log1p(personal_history[["assignee_prior_mean", "assignee_prior_median"]]))
        numeric("Prior personal completion count", np.log1p(personal_history[["assignee_prior_count"]]))
        numeric("Prior global completion count", np.log1p(category_history[["prior_global_count"]]))

        fitted = fit_lexical(data.text.loc[fit.index], data.rep)
        request_text = data.text.loc[self.rows.index]
        for i, field in enumerate(("title", "description")):
            weight = data.rep.description_weight if field == "description" else 1.
            values = [vec.transform(lexical_text(request_text, data.rep.cleaner, field))
                      for key, vec in fitted if key == field]
            lexical = sparse.hstack(values, format="csr") if values else sparse.csr_matrix((len(self.rows), 0))
            self.blocks[lexical_keys[i]] = normalize(lexical) * weight * data.rep.lexical_weight if values else lexical
            semantic = data.vectors[f"{field}:{data.rep.mini_mode}"].loc[self.rows.index].to_numpy()
            self.blocks[semantic_keys[i]] = sparse.csr_matrix(semantic * weight * data.rep.semantic_weight)
        self.full = self.matrix()

    def matrix(self, omit=()):
        return sparse.hstack([block for key, block in self.blocks.items() if key not in omit], format="csr")

    def gate_matrix(self):
        text_matrix = sparse.hstack([self.blocks[key] for key in lexical_keys + semantic_keys], format="csr")
        with threadpool_limits(limits=2):
            reducer = TruncatedSVD(n_components=24, random_state=SEED).fit(text_matrix[:self.n_fit])
        structure = sparse.hstack([block for key, block in self.blocks.items()
                                   if key not in lexical_keys + semantic_keys]).toarray()
        return np.column_stack([structure, reducer.transform(text_matrix)])

def ridge_forecast(matrix, labels, train_mask=None):
    fit = matrix[:len(labels)]
    if train_mask is not None:
        fit, labels = fit[train_mask], labels[train_mask]
    model = Ridge(**RIDGE_PARAMS).fit(fit, np.log1p(labels))
    forecasts = np.maximum(0., np.expm1(model.predict(matrix)))
    assert np.isfinite(forecasts).all()
    return forecasts

def duration_experts(window, threshold, shared):
    labels = window.target_fit
    long = labels > threshold
    class_masks = [~long, long]
    bounds = [(0., threshold), (np.nextafter(float(threshold), np.inf), np.inf)]
    points, residuals, coverage_rows = [], [], []

    def point_prediction(mask, fallback, kind, state, limits=None):
        count = int(mask.sum())
        coverage_rows.append((kind, state, count, "Ridge" if count >= minimum_expert else fallback[0]))
        values = ridge_forecast(window.full, labels, mask) if count >= minimum_expert else fallback[1]
        return np.clip(values, *limits) if limits is not None else values

    for state in ("Verified present", "Verified blank"):
        mask = window.states[:window.n_fit] == state
        coverage_rows.append(("E3", state, int(mask.sum()), "Ridge" if mask.sum() >= minimum_expert else "E2"))
    for mask, limits, label in zip(class_masks, bounds, ("Short", "Long"), strict=True):
        group = labels[mask]
        fallback = ("Class fit median", np.full(len(window.rows), np.median(group))) if len(group) else ("E2", shared)
        points.append(point_prediction(mask, fallback, "E4 / E6", label, limits))
        log_group = np.log1p(group)
        quantiles = (np.arange(99) + .5) / 99
        residuals.append(np.quantile(log_group, quantiles) - np.median(log_group) if len(group) else np.zeros(99))

    general = np.column_stack(points)
    specialized = general.copy()
    for k, (mask, label) in enumerate(zip(class_masks, ("Short", "Long"), strict=True)):
        for state in ("Verified present", "Verified blank"):
            state_mask = window.states == state
            fit = mask & state_mask[:window.n_fit]
            predictions = point_prediction(fit, ("E4 expert", general[:, k]), "E5", f"{state} / {label}", bounds[k])
            specialized[state_mask, k] = predictions[state_mask]
    return general, specialized, np.array(residuals), np.array(bounds), coverage_rows

def gate_probability(estimator, gate_features, observed_fit):
    gate = clone(estimator).fit(gate_features[:len(observed_fit)], observed_fit)
    if len(gate.classes_) == 1:
        return np.full(len(gate_features), float(gate.classes_[0]))
    return gate.predict_proba(gate_features)[:, 1]

def routed_predictions(probability, expert_bundle):
    general, specialized, residuals, bounds, _ = expert_bundle
    indices = np.arange(len(probability))
    route = (probability >= .5).astype(int)
    weights = np.column_stack([1 - probability, probability])
    points = np.expm1(np.log1p(general[:, :, None]) + residuals[None, :, :])
    points = np.clip(points, bounds[None, :, :1], bounds[None, :, 1:]).reshape(len(indices), -1)
    mass = np.repeat(weights / residuals.shape[1], residuals.shape[1], axis=1)
    order = np.argsort(points, axis=1)
    cdf = np.cumsum(np.take_along_axis(mass, order, axis=1), axis=1)
    median = points[indices, order[indices, (cdf >= .5).argmax(axis=1)]]
    return {"E4": general[indices, route], "E5": specialized[indices, route],
            "E6": (weights * general).sum(axis=1), "E6-median": median}


def replay(data, fit, score, cutoff):
    """Use the prior CV-selected 3-day Random Forest gate with native cutoff 0.50."""
    tick = perf_counter()
    window = ReferenceWindow(data, fit, score, cutoff)
    labels = window.target_fit
    shared = ridge_forecast(window.full, labels)
    experts = duration_experts(window, 3, shared)
    estimator = RandomForestClassifier(n_estimators=80, max_depth=5, min_samples_leaf=8,
                                       random_state=SEED, n_jobs=1)
    probability = gate_probability(estimator, window.gate_matrix(), labels > 3)
    predictions = routed_predictions(probability, experts)
    predictions["E0"] = np.full(len(window.rows), np.median(labels))
    return {name: predictions[name] for name in REFERENCES}, probability, perf_counter() - tick
