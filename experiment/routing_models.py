"""Experiment 4. Compare duration classifiers using the same fitted M4 experts."""
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

try:
    from catboost import CatBoostClassifier
except ModuleNotFoundError as exc:
    if exc.name != "catboost":
        raise
    CatBoostClassifier = None


SEED = 42
LONG_THRESHOLD = .30


def _experts(x, y, labels, bounds):
    """Replicate diagnostic_model.fit_m4 for any pair of day boundaries."""
    n = len(y)
    low, high = bounds
    bins = [(0., low), (np.nextafter(low, np.inf), high), (np.nextafter(high, np.inf), np.inf)]
    quantiles = (np.arange(49) + .5) / 49
    blocks = []
    for k, (a, b) in enumerate(bins):
        mask = labels == k
        group = y[mask]
        if len(group) >= 20:
            model = GradientBoostingRegressor(n_estimators=55, max_depth=2,
                min_samples_leaf=12, learning_rate=.05, random_state=SEED)
            pred = model.fit(x[:n][mask], group).predict(x)
        else:
            pred = np.full(len(x), np.median(group if len(group) else np.clip(y, a, b)))
        pred = np.clip(pred, a, b)
        residual = np.log1p(group) - np.log1p(pred[:n][mask])
        adjustment = np.quantile(residual, quantiles) if len(group) else np.zeros(49)
        values = np.expm1(np.log1p(pred[n:, None]) + adjustment)
        blocks.append(np.clip(values, a, b))
    return np.column_stack(blocks)


def _balanced_rf(train, labels, score):
    """Bootstrap each observed class to the smallest class count in every tree."""
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(labels == k) for k in np.unique(labels)]
    size = min(map(len, groups))
    total = np.zeros((len(score), len(groups)))
    for i in range(80):
        idx = np.concatenate([rng.choice(g, size, replace=True) for g in groups])
        tree = DecisionTreeClassifier(max_depth=5, min_samples_leaf=8, max_features="sqrt",
                                      random_state=SEED + i)
        total += tree.fit(train[idx], labels[idx]).predict_proba(score)
    return total / 80


def _probabilities(train, labels, score, include):
    classes, encoded = np.unique(labels, return_inverse=True)
    prior = np.bincount(labels, minlength=3) / len(labels)
    if include is None or "Prior" in include:
        yield "Prior", np.tile(prior, (len(score), 1))
    models = {
        "LR": LogisticRegression(C=.25, max_iter=1200, random_state=SEED),
        "BalancedLR": LogisticRegression(C=.25, max_iter=1200, random_state=SEED,
                                         class_weight="balanced"),
        "RF": RandomForestClassifier(n_estimators=80, max_depth=5, min_samples_leaf=8,
                                     random_state=SEED, n_jobs=1),
        "BalancedRF": None,
        "GB": GradientBoostingClassifier(n_estimators=60, max_depth=2, min_samples_leaf=8,
                                         learning_rate=.05, random_state=SEED),
        "XGB": XGBClassifier(n_estimators=60, max_depth=2, min_child_weight=4, learning_rate=.05,
                             eval_metric="mlogloss" if len(classes)>2 else "logloss",
                             random_state=SEED, n_jobs=1, verbosity=0),
    }
    if CatBoostClassifier is not None:
        models["CatBoost"] = CatBoostClassifier(iterations=60, depth=3, learning_rate=.05,
                                                random_seed=SEED, thread_count=1, verbose=False,
                                                allow_writing_files=False)
    if include is not None:
        missing = set(include) - {"Prior"} - set(models)
        if missing:
            raise ValueError(f"Unavailable classifiers: {missing}")
    for name, model in models.items():
        if include is not None and name not in include:
            continue
        p = np.zeros((len(score), 3))
        if len(classes) == 1:
            p[:] = prior
        elif name == "BalancedRF":
            p[:, classes] = _balanced_rf(train, encoded, score)
        else:
            model.fit(train, encoded)
            p[:, classes] = model.predict_proba(score)
        p /= p.sum(axis=1, keepdims=True)
        yield name, p


def fit_routes(x, y, bounds, *, include=None):
    """Fit with the first len(y) rows only. Return probabilities and later forecasts.

    Hard, threshold and weighted routes use the same within-class medians.
    The mixture median uses all 49 ordered points for each class.
    """
    x, y = np.asarray(x), np.asarray(y, dtype=float)
    n = len(y)
    if x.ndim != 2 or y.ndim != 1 or not 0 < n < len(x) or not 0 < bounds[0] < bounds[1]:
        raise ValueError("Expected ordered positive boundaries and training rows followed by scoring rows.")
    labels = np.searchsorted(bounds, y)
    with threadpool_limits(limits=1):
        points = _experts(x, y, labels, bounds)
        medians = points[:, 24::49]
        rows = np.arange(len(points))
        results = {}
        for name, p in _probabilities(x[:n], labels, x[n:], include):
            column = (np.repeat(p / 49, 49, axis=1).cumsum(axis=1) >= .5).argmax(axis=1)
            threshold = np.where(p[:, 2] >= LONG_THRESHOLD, 2, p[:, :2].argmax(axis=1))
            results[name] = p, {
                "median": points[rows, column],
                "hard": medians[rows, p.argmax(axis=1)],
                "weighted": (p * medians).sum(axis=1),
                "threshold": medians[rows, threshold],
            }
    return results
