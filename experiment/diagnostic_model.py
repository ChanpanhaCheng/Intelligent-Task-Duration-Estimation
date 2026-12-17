"""Experiment 3 diagnostics for the M4 mixture in numbered_training.mixtures."""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression


def fit_m4(x, y, depth=2, C=.25, trees=55):
    """Return in-sample and later predictions, in the same row order as x.

    Only the first len(y) rows are used to fit the classifier, expert trees
    and residual distributions. long_only is a conditional forecast for the
    over-10-day group. long_available indicates a fitted tree expert rather
    than the small-group constant fallback.
    """
    x, y = np.asarray(x), np.asarray(y, dtype=float)
    n = len(y)
    if y.ndim != 1 or x.ndim != 2 or not 0 < n <= len(x):
        raise ValueError("Expected a training target vector and train-first feature matrix.")
    labels = np.searchsorted([2, 10], y)
    gate = LogisticRegression(C=C, max_iter=1200, random_state=42).fit(x[:n], labels)
    p = np.zeros((len(x), 3))
    p[:, gate.classes_] = gate.predict_proba(x)
    p /= p.sum(axis=1, keepdims=True)

    # Each class spreads its probability over 49 ordered residual quantiles.
    quantiles = (np.arange(49) + .5) / 49
    column = (np.repeat(p / 49, 49, axis=1).cumsum(axis=1) >= .5).argmax(axis=1)
    bounds = [(0., 2.), (np.nextafter(2., np.inf), 10.), (np.nextafter(10., np.inf), np.inf)]
    points = []
    for k, (low, high) in enumerate(bounds):
        mask = labels == k
        group = y[mask]
        if len(group) >= 20:
            expert = GradientBoostingRegressor(n_estimators=trees, max_depth=depth,
                min_samples_leaf=12, learning_rate=.05, random_state=42)
            pred = expert.fit(x[:n][mask], group).predict(x)
        else:
            pred = np.full(len(x), np.median(group if len(group) else np.clip(y, low, high)))
        pred = np.clip(pred, low, high)
        residual = np.log1p(group) - np.log1p(pred[:n][mask])
        adjustment = np.quantile(residual, quantiles) if len(group) else np.zeros(49)
        values = np.expm1(np.log1p(pred[:, None]) + adjustment)
        points.append(np.clip(values, low, high))

    return pd.DataFrame({
        "prediction": np.column_stack(points)[np.arange(len(x)), column],
        "p_short": p[:, 0], "p_medium": p[:, 1], "p_long": p[:, 2],
        "long_only": points[2][:, 24],
        "long_available": np.count_nonzero(labels == 2) >= 20,
    })
