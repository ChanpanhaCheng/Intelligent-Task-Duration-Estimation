"""Quantile, conformal calibration, and long-task risk models for Experiment 5.

Uses work-start tabular, TF-IDF text, and strictly-prior historical features from
cleaned_data_max30days.csv (fit strictly inside each chronological training window)
plus frozen M4 point estimates and class probabilities from Experiments 1 & 4.
"""
from math import ceil

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, QuantileRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
QUANTILES = (0.10, 0.50, 0.80, 0.90)
BOUNDS = [(0.0, 2.0), (np.nextafter(2.0, np.inf), 10.0), (np.nextafter(10.0, np.inf), np.inf)]


def _monotonic(preds):
    """Ensure non-negative, non-crossing quantile predictions."""
    cols = [np.maximum(0.0, np.asarray(preds[q], dtype=float)) for q in QUANTILES]
    arr = np.maximum.accumulate(np.column_stack(cols), axis=1)
    return {q: arr[:, i] for i, q in enumerate(QUANTILES)}


def _prior_history_features(rows_df, fit_df, cutoff):
    """Strictly prior completion statistics (resolved_at < task.prediction_at and < cutoff)."""
    fit_res = fit_df["resolved_at"].dt.as_unit("ns").array.asi8
    fit_y = fit_df["actual_completion_duration_days"].to_numpy(dtype=float)
    fit_ass = fit_df["assignee_id"].fillna("__MISSING__").astype(str).to_numpy()
    fit_proj = fit_df["project_id"].fillna("__MISSING__").astype(str).to_numpy()
    fit_type = fit_df["task_type_standard"].fillna("Other").astype(str).to_numpy()

    req_start = rows_df["prediction_at"].dt.as_unit("ns").array.asi8
    req_ass = rows_df["assignee_id"].fillna("__MISSING__").astype(str).to_numpy()
    req_proj = rows_df["project_id"].fillna("__MISSING__").astype(str).to_numpy()
    req_type = rows_df["task_type_standard"].fillna("Other").astype(str).to_numpy()

    global_med = float(np.median(fit_y))
    global_mean = float(np.mean(fit_y))
    global_p75 = float(np.quantile(fit_y, 0.75))
    global_p90 = float(np.quantile(fit_y, 0.90))
    global_sd = float(np.std(fit_y))
    global_long_rate = float(np.mean(fit_y > 10.0))

    # Eligible mask: completed before the requesting task started AND before fold cutoff
    cutoff_ns = pd.Timestamp(cutoff).as_unit("ns").value
    elig_matrix = (fit_res[None, :] < req_start[:, None]) & (fit_res[None, :] < cutoff_ns)

    records = []
    for i in range(len(rows_df)):
        elig = elig_matrix[i]
        g_y = fit_y[elig]
        g_cnt = len(g_y)
        g_med = float(np.median(g_y)) if g_cnt else global_med
        g_mean = float(np.mean(g_y)) if g_cnt else global_mean
        g_p75 = float(np.quantile(g_y, 0.75)) if g_cnt else global_p75
        g_p90 = float(np.quantile(g_y, 0.90)) if g_cnt else global_p90
        g_sd = float(np.std(g_y)) if g_cnt > 1 else global_sd
        g_lr = float(np.mean(g_y > 10.0)) if g_cnt else global_long_rate

        a_y = fit_y[elig & (fit_ass == req_ass[i])]
        a_cnt = len(a_y)
        # Shrinkage toward global prior for small assignee counts
        w_a = a_cnt / (a_cnt + 5.0)
        a_mean = w_a * float(np.mean(a_y)) + (1.0 - w_a) * g_mean if a_cnt else g_mean
        a_med = w_a * float(np.median(a_y)) + (1.0 - w_a) * g_med if a_cnt else g_med
        a_p75 = w_a * float(np.quantile(a_y, 0.75)) + (1.0 - w_a) * g_p75 if a_cnt else g_p75
        a_p90 = w_a * float(np.quantile(a_y, 0.90)) + (1.0 - w_a) * g_p90 if a_cnt else g_p90
        a_sd = w_a * float(np.std(a_y)) + (1.0 - w_a) * g_sd if a_cnt > 1 else g_sd
        a_lr = (float(np.sum(a_y > 10.0)) + 5.0 * g_lr) / (a_cnt + 5.0) if a_cnt else g_lr

        p_y = fit_y[elig & (fit_proj == req_proj[i])]
        p_med = float(np.median(p_y)) if len(p_y) >= 3 else g_med
        t_y = fit_y[elig & (fit_type == req_type[i])]
        t_med = float(np.median(t_y)) if len(t_y) >= 3 else g_med

        records.append((a_cnt, g_cnt, a_mean, a_med, a_p75, a_p90, a_sd, a_lr, p_med, t_med))

    cols = [
        "assignee_count",
        "global_count",
        "assignee_mean",
        "assignee_median",
        "assignee_p75",
        "assignee_p90",
        "assignee_sd",
        "assignee_long_rate",
        "project_median",
        "type_median",
    ]
    return pd.DataFrame(records, index=rows_df.index, columns=cols)


def build_local_features(full_df, fit_idx, score_idx, cutoff):
    """Build leakage-free work-start feature matrix directly from cleaned_data_max30days.csv."""
    fit_df = full_df.loc[fit_idx]
    score_df = full_df.loc[score_idx]
    rows_df = pd.concat([fit_df, score_df], verify_integrity=True)
    n = len(fit_df)

    # 1. Categorical work-start features
    cat_cols = ["task_type_standard", "priority_standard", "project_id"]
    cat_vals = rows_df[cat_cols].fillna("Unknown").astype(str)
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(cat_vals.iloc[:n])
    x_cat = ohe.transform(cat_vals)

    # 2. Numeric & text-length features
    title = rows_df["title_clean"].fillna("").astype(str)
    desc = rows_df["description_clean"].fillna("").astype(str)
    has_desc = rows_df["has_description"].fillna(0).astype(float).to_numpy()
    days_wait = np.log1p(np.maximum(0.0, rows_df["days_created_to_prediction"].fillna(0.0).to_numpy(dtype=float)))
    title_words = np.log1p(title.str.split().str.len().to_numpy(dtype=float))
    desc_words = np.log1p(desc.str.split().str.len().to_numpy(dtype=float))
    prio_val = rows_df["priority_value"].fillna(3.0).to_numpy(dtype=float)

    hist = _prior_history_features(rows_df, fit_df, cutoff)
    num_df = pd.DataFrame(
        {
            "has_desc": has_desc,
            "days_wait": days_wait,
            "title_words": title_words,
            "desc_words": desc_words,
            "prio_val": prio_val,
            "assignee_count": np.log1p(hist["assignee_count"].to_numpy()),
            "global_count": np.log1p(hist["global_count"].to_numpy()),
            "assignee_mean": np.log1p(hist["assignee_mean"].to_numpy()),
            "assignee_median": np.log1p(hist["assignee_median"].to_numpy()),
            "assignee_p75": np.log1p(hist["assignee_p75"].to_numpy()),
            "assignee_p90": np.log1p(hist["assignee_p90"].to_numpy()),
            "assignee_sd": np.log1p(hist["assignee_sd"].to_numpy()),
            "assignee_long_rate": hist["assignee_long_rate"].to_numpy(),
            "project_median": np.log1p(hist["project_median"].to_numpy()),
            "type_median": np.log1p(hist["type_median"].to_numpy()),
        }
    )
    scaler = StandardScaler().fit(num_df.iloc[:n].to_numpy())
    x_num = np.clip(scaler.transform(num_df.to_numpy()), -8.0, 8.0)

    # 3. Lexical TF-IDF + SVD on title and description (fit strictly on fit_df)
    text_blocks = []
    for series in (title, desc):
        vec = TfidfVectorizer(max_features=2000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        try:
            mat = vec.fit(series.iloc[:n]).transform(series)
        except ValueError:
            continue
        if mat.shape[1] > 1:
            n_comp = min(16, mat.shape[1] - 1, n - 1)
            svd = TruncatedSVD(n_components=n_comp, random_state=SEED).fit(mat[:n])
            text_blocks.append(svd.transform(mat))
        elif mat.shape[1] == 1:
            text_blocks.append(mat.toarray())

    x_all = np.column_stack([x_cat, x_num, *text_blocks])
    return x_all[:n], x_all[n:]


def fit_predict_hist_quantile(y_fit, n_score):
    """Simple baseline: constant training percentiles for every task."""
    return _monotonic({q: np.full(n_score, float(np.quantile(y_fit, q))) for q in QUANTILES})


def predict_m4_mixture_from_probs(y_fit, p_probs, m4_q50):
    """Extract q10, q50, q80, q90 from M4's 3-class mixture distribution.

    Uses M4's exact saved (p_short, p_medium, p_long) probabilities combined with
    49 empirical quantiles per duration class from the training fold, keeping q50
    anchored to M4's frozen point prediction.
    """
    p = np.asarray(p_probs, dtype=float)
    p = np.clip(p, 0.0, 1.0)
    p /= np.maximum(p.sum(axis=1, keepdims=True), 1e-12)

    qgrid = (np.arange(49) + 0.5) / 49.0
    mass = np.repeat(p / 49.0, 49, axis=1)
    cdf = mass.cumsum(axis=1)

    labels = np.searchsorted([2.0, 10.0], y_fit)
    points = []
    for k, (low, high) in enumerate(BOUNDS):
        group = y_fit[labels == k]
        vals = np.quantile(group, qgrid) if len(group) else np.full(49, np.median(np.clip(y_fit, low, high)))
        points.append(np.tile(np.clip(vals, low, high), (len(p), 1)))
    grid_vals = np.column_stack(points)
    row_idx = np.arange(len(p))

    out = {q: grid_vals[row_idx, (cdf >= q).argmax(axis=1)] for q in QUANTILES}
    out[0.50] = np.asarray(m4_q50, dtype=float)
    return _monotonic(out)


def fit_predict_gbr_quantile(x_fit, y_fit, x_score):
    """Gradient Boosting with pinball (quantile) loss on log1p(days)."""
    z_fit = np.log1p(y_fit)
    out = {}
    for q in QUANTILES:
        reg = GradientBoostingRegressor(
            loss="quantile",
            alpha=q,
            n_estimators=65,
            max_depth=2,
            min_samples_leaf=15,
            learning_rate=0.05,
            subsample=0.85,
            random_state=SEED,
        )
        reg.fit(x_fit, z_fit)
        out[q] = np.expm1(np.maximum(0.0, reg.predict(x_score)))
    return _monotonic(out)


def fit_predict_linear_quantile(x_fit, y_fit, x_score):
    """L1-regularized linear quantile regression on log1p(days)."""
    z_fit = np.log1p(y_fit)
    out = {}
    for q in QUANTILES:
        reg = QuantileRegressor(quantile=q, alpha=0.05, solver="highs")
        reg.fit(x_fit, z_fit)
        out[q] = np.expm1(np.maximum(0.0, reg.predict(x_score)))
    return _monotonic(out)


def _chronological_cal_split(fit_df, cal_fraction=0.25):
    """Split a chronologically ordered fit DataFrame into strictly earlier proper_train and cal."""
    n = len(fit_df)
    split_pos = max(30, int(round(n * (1.0 - cal_fraction))))
    cutoff = fit_df["prediction_at"].iloc[split_pos]
    proper_mask = (fit_df["resolved_at"] < cutoff).to_numpy()
    cal_mask = (fit_df["prediction_at"] >= cutoff).to_numpy()
    if proper_mask.sum() < 25 or cal_mask.sum() < 15:
        proper_mask = np.zeros(n, dtype=bool)
        proper_mask[:split_pos] = True
        cal_mask = ~proper_mask
    return proper_mask, cal_mask


def _conformal_quantile(scores, level):
    """Finite-sample conformal quantile ceil((n + 1) * level) / n."""
    n = len(scores)
    k = min(n, max(1, ceil((n + 1) * level)))
    return float(np.sort(scores)[k - 1])


def conformal_calibrate_from_cal(y_cal, cal_preds, raw_score_preds, m4_q50):
    """Apply CQR log1p shifts computed from a strictly earlier calibration set."""
    z_cal = np.log1p(np.asarray(y_cal, dtype=float))
    shift_80 = _conformal_quantile(z_cal - np.log1p(np.maximum(0.0, cal_preds[0.80])), 0.80)
    shift_90 = _conformal_quantile(z_cal - np.log1p(np.maximum(0.0, cal_preds[0.90])), 0.90)
    shift_10 = _conformal_quantile(np.log1p(np.maximum(0.0, cal_preds[0.10])) - z_cal, 0.90)
    out = {
        0.10: np.expm1(np.maximum(0.0, np.log1p(np.maximum(0.0, raw_score_preds[0.10])) - shift_10)),
        0.50: np.asarray(m4_q50, dtype=float),
        0.80: np.expm1(np.maximum(0.0, np.log1p(np.maximum(0.0, raw_score_preds[0.80])) + shift_80)),
        0.90: np.expm1(np.maximum(0.0, np.log1p(np.maximum(0.0, raw_score_preds[0.90])) + shift_90)),
    }
    return _monotonic(out)


def conformal_calibrate_internal(fit_df, x_fit, y_fit, base_fn, raw_score_preds, m4_q50):
    """Chronological split CQR inside fit_df for locally trained quantile models."""
    proper_mask, cal_mask = _chronological_cal_split(fit_df)
    cal_preds = base_fn(x_fit[proper_mask], y_fit[proper_mask], x_fit[cal_mask])
    return conformal_calibrate_from_cal(y_fit[cal_mask], cal_preds, raw_score_preds, m4_q50)


def platt_calibrate(cal_scores, cal_y, test_scores):
    """Fit 1D logistic (Platt) calibration on chronological calibration probabilities."""
    eps = 1e-6
    cal_p = np.clip(np.asarray(cal_scores, dtype=float), eps, 1.0 - eps)
    test_p = np.clip(np.asarray(test_scores, dtype=float), eps, 1.0 - eps)
    cal_y = np.asarray(cal_y, dtype=int)
    if len(cal_y) < 20 or len(np.unique(cal_y)) < 2:
        return np.full(len(test_p), float(np.mean(cal_y)) if len(cal_y) else float(np.mean(test_p)))
    cal_logit = np.log(cal_p / (1.0 - cal_p)).reshape(-1, 1)
    test_logit = np.log(test_p / (1.0 - test_p)).reshape(-1, 1)
    calibrator = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    calibrator.fit(cal_logit, cal_y)
    return calibrator.predict_proba(test_logit)[:, 1]


def fit_predict_local_risk_models(fit_df, x_fit, y_fit, x_score):
    """Fit BinaryLR and GB risk classifiers on local features + chronological Platt calibration."""
    y_bin = (y_fit > 10.0).astype(int)
    n_score = len(x_score)
    base_rate = float(y_bin.mean())
    if y_bin.sum() < 2:
        return {
            "BinaryLR-Platt": np.full(n_score, base_rate),
            "GB-Platt": np.full(n_score, base_rate),
        }

    bin_lr = LogisticRegression(C=0.25, max_iter=2000, random_state=SEED).fit(x_fit, y_bin)
    gb_clf = GradientBoostingClassifier(
        n_estimators=55, max_depth=2, min_samples_leaf=12, learning_rate=0.05, random_state=SEED
    ).fit(x_fit, y_bin)
    raw_bin = bin_lr.predict_proba(x_score)[:, 1]
    raw_gb = gb_clf.predict_proba(x_score)[:, 1]

    proper_mask, cal_mask = _chronological_cal_split(fit_df)
    y_prop, y_cal = y_bin[proper_mask], y_bin[cal_mask]
    if y_prop.sum() >= 2 and len(np.unique(y_cal)) == 2:
        c_bin = LogisticRegression(C=0.25, max_iter=2000, random_state=SEED).fit(x_fit[proper_mask], y_prop)
        c_gb = GradientBoostingClassifier(
            n_estimators=55, max_depth=2, min_samples_leaf=12, learning_rate=0.05, random_state=SEED
        ).fit(x_fit[proper_mask], y_prop)
        return {
            "BinaryLR-Platt": platt_calibrate(c_bin.predict_proba(x_fit[cal_mask])[:, 1], y_cal, raw_bin),
            "GB-Platt": platt_calibrate(c_gb.predict_proba(x_fit[cal_mask])[:, 1], y_cal, raw_gb),
        }
    return {"BinaryLR-Platt": raw_bin, "GB-Platt": raw_gb}
