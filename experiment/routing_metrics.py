"""Experiment 4 metrics on paired development forecasts. No model fitting."""
import numpy as np
import pandas as pd


def _array(values):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
        raise ValueError("Expected a non-empty vector of finite values")
    return a


def _ratio(a, b):
    return a / b if b else 0.0


def classify(y, p, bounds):
    """Actual class boundaries are inclusive on the right. Empty-class scores use zero."""
    y, p = _array(y), np.asarray(p, dtype=float)
    if (len(bounds) != 2 or not bounds[0] < bounds[1] or p.shape != (len(y), 3)
            or np.any(p < 0) or not np.allclose(p.sum(axis=1), 1)):
        raise ValueError("Expected two increasing boundaries and three probabilities per task")
    labels = np.searchsorted(bounds, y)
    cm = np.bincount(labels * 3 + p.argmax(axis=1), minlength=9).reshape(3, 3)
    names = ("short", "medium", "long")
    result = dict(n=len(y), brier=np.mean(np.sum((p - np.eye(3)[labels])**2, axis=1)))
    for i, name in enumerate(names):
        tp, n, selected = cm[i, i], cm[i].sum(), cm[:, i].sum()
        result[name + "_precision"] = _ratio(tp, selected)
        result[name + "_recall"] = _ratio(tp, n)
        result[name + "_f1"] = _ratio(2 * tp, n + selected)
        for j, pred in enumerate(names):
            result[f"actual_{name}_pred_{pred}"] = cm[i, j]
    result["macro_f1"] = np.mean([result[k + "_f1"] for k in names])
    result["balanced_accuracy"] = np.mean([result[k + "_recall"] for k in names])
    return result


def regression(y, pred):
    """Compare duration errors on fixed groups, independent of classifier boundaries."""
    y, pred = _array(y), _array(pred)
    if pred.shape != y.shape:
        raise ValueError("Predictions must match tasks")
    err = pred - y
    result = dict(n=len(y), mae=np.abs(err).mean(), rmse=np.sqrt(np.mean(err**2)),
                  median_abs_error=np.median(abs(err)), bias=err.mean(), under_pct=100 * np.mean(err < 0))
    for name, mask in (("short", y <= 2), ("medium", (y > 2) & (y <= 10)),
                       ("long", y > 10), ("tail", y > 20)):
        result[name + "_n"] = int(mask.sum())
        result[name + "_mae"] = np.abs(err[mask]).mean() if mask.any() else np.nan
    result["tail_bias"] = err[y > 20].mean() if (y > 20).any() else np.nan
    return result


def warning(y, flag):
    """Warning target is fixed at over 10 days."""
    y, flag = _array(y), np.asarray(flag)
    if flag.shape != y.shape or not np.isin(flag, [False, True]).all():
        raise ValueError("Expected one binary warning per task")
    long, warn = y > 10, flag.astype(bool)
    hits = int((long & warn).sum())
    missed = int((long & ~warn).sum())
    false = int((~long & warn).sum())
    return dict(n=len(y), hits=hits, missed=missed, false_alarms=false,
                precision=_ratio(hits, hits + false), recall=_ratio(hits, hits + missed),
                f1=_ratio(2 * hits, 2 * hits + missed + false))


def intervals(df):
    """MAE saved by Alternative, with paired resampling of occupied UTC start weeks."""
    data = df.reset_index(drop=True)
    if (not pd.api.types.is_bool_dtype(data.mature) or data.mature.isna().any()
            or not np.isfinite(data[["actual", "Alternative", "E0", "M4"]].to_numpy()).all()
            or data.prediction_at.isna().any()
            or ("issue_key" in data and data.issue_key.duplicated().any())):
        raise ValueError("Expected one complete paired forecast per task")
    utc = pd.to_datetime(data.prediction_at, utc=True, format="mixed").dt.normalize()
    monday = utc - pd.to_timedelta(utc.dt.dayofweek, unit="D")
    rows = []
    for cohort, eligible in [("mature", data.mature), ("observed", np.ones(len(data), dtype=bool))]:
        for group, mask in [("all", eligible), ("short", eligible & (data.actual <= 2))]:
            subset = data.loc[mask]
            if subset.empty:
                raise ValueError("No tasks in comparison group")
            loss = subset[["E0", "M4", "Alternative"]].sub(subset.actual, axis=0).abs()
            for weeks in (1, 2):
                blocks = loss.groupby((monday[mask] - monday[mask].min()).dt.days // (7 * weeks))
                totals, sizes = blocks.sum(), blocks.size().to_numpy()
                draw = np.random.default_rng(42).integers(len(sizes), size=(5000, len(sizes)))
                n = sizes[draw].sum(axis=1)
                for ref in ("E0", "M4"):
                    delta = (totals[ref] - totals.Alternative).to_numpy()
                    low, high = (np.quantile(delta[draw].sum(axis=1) / n, [.025, .975])
                                 if len(sizes) >= 8 else (np.nan, np.nan))
                    rows.append(dict(cohort=cohort, slice=group, reference=ref, n=len(subset),
                                     block_weeks=weeks, blocks=len(sizes), gain=delta.sum()/len(subset),
                                     low=low, high=high))
    return pd.DataFrame(rows)
