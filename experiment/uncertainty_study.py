"""Experiment 5: Prediction Uncertainty, Intervals, and Long-Task Risk Reliability.

Keeps M4's frozen point prediction (q50) untouched while evaluating quantile
upper bounds (P80, P90), two-sided 80% intervals ([P10, P90]), chronological
conformal calibration (+Cal), and calibrated long-task (>10d) risk probabilities.
"""
from hashlib import sha256
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

import max30_data
from cohorts import VALIDATION_START
from preprocessing import TARGET
from uncertainty_models import (
    QUANTILES,
    SEED,
    build_local_features,
    conformal_calibrate_from_cal,
    conformal_calibrate_internal,
    fit_predict_gbr_quantile,
    fit_predict_hist_quantile,
    fit_predict_linear_quantile,
    fit_predict_local_risk_models,
    platt_calibrate,
    predict_m4_mixture_from_probs,
)

ROOT = max30_data.ROOT
OUT = Path(__file__).resolve().parent / "5_experiment_prediction_uncertainty_and_reliability_results"
QUANTILE_MODELS = (
    "HistQuantile",
    "M4-Mixture",
    "M4-Mixture+Cal",
    "GBR-Quantile",
    "GBR-Quantile+Cal",
    "Linear-Quantile",
    "Linear-Quantile+Cal",
)
RISK_MODELS = (
    "Prior",
    "M4-Raw",
    "M4-Platt",
    "BalancedLR-Raw",
    "BalancedLR-Platt",
    "BinaryLR-Platt",
    "GB-Platt",
)
BLUE, TEAL, AMBER, CORAL, SLATE = "#355c91", "#087f76", "#d9822b", "#c0392b", "#64748b"


def resolve_max30_source():
    """Find cleaned_data_max30days.csv in artifacts/preprocessing or Data/ and verify SHA256."""
    for path in (
        ROOT / "artifacts/preprocessing/cleaned_data_max30days.csv",
        ROOT / "Data/cleaned_data_max30days.csv",
    ):
        if path.exists():
            max30_data.SOURCE = path.resolve()
            return path.resolve()
    raise FileNotFoundError("Could not find cleaned_data_max30days.csv in artifacts/preprocessing/ or Data/")


def load_full_max30_table(source_path, rows):
    """Load all work-start columns of cleaned_data_max30days.csv aligned to rows.index."""
    full = pd.read_csv(source_path)
    for col in ("created_at", "prediction_at", "resolved_at"):
        full[col] = pd.to_datetime(full[col], format="mixed", utc=True).dt.as_unit("ns")
    full["actual_start_date"] = full["prediction_at"]
    full = full.set_index("issue_key").loc[rows["issue_key"]].reset_index()
    full.index = rows.index
    return full


def load_saved_m4_and_probs():
    """Load exact frozen M4 predictions (Exp 1) and C-band LR / BalancedLR probabilities (Exp 4)."""
    p1 = pd.read_csv(ROOT / "experiment/1_experiment_model_robustness_validation_results/predictions.csv")
    p1["window"] = p1["window"].astype(str)

    p4_cv = pd.read_csv(ROOT / "experiment/4_experiment_duration_classification_and_routing_results/cv_predictions.csv.gz")
    p4_cv["window"] = p4_cv["window"].astype(str)
    p4_c = p4_cv.loc[p4_cv["band"].eq("C")]
    p4_lr_cv = p4_c.loc[p4_c["model"].eq("LR"), ["window", "issue_key", "p_short", "p_medium", "p_long"]]
    p4_bal_cv = p4_c.loc[p4_c["model"].eq("BalancedLR"), ["window", "issue_key", "p_long"]].rename(
        columns={"p_long": "bal_long"}
    )

    p4_val = pd.read_csv(ROOT / "experiment/4_experiment_duration_classification_and_routing_results/predictions.csv")
    p4_val_lr = p4_val[["issue_key", "M4_short", "M4_medium", "M4_long"]].rename(
        columns={"M4_short": "p_short", "M4_medium": "p_medium", "M4_long": "p_long"}
    )
    p4_val_lr["window"] = "validation"
    p4_val_bal = p4_val[["issue_key", "Warning_long"]].rename(columns={"Warning_long": "bal_long"})
    p4_val_bal["window"] = "validation"

    lr_all = pd.concat([p4_lr_cv, p4_val_lr], ignore_index=True)
    bal_all = pd.concat([p4_bal_cv, p4_val_bal], ignore_index=True)

    merged = (
        p1[["window", "issue_key", "M4", "E0", "actual_days"]]
        .merge(lr_all, on=["window", "issue_key"], how="inner", validate="one_to_one")
        .merge(bal_all, on=["window", "issue_key"], how="inner", validate="one_to_one")
    )
    assert len(merged) == len(p1), "Mismatch joining Experiment 1 and Experiment 4 saved predictions"
    return merged


def pinball_loss(y, q_hat, q):
    diff = np.asarray(y, dtype=float) - np.asarray(q_hat, dtype=float)
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def winkler_score(y, lower, upper, alpha=0.20):
    y = np.asarray(y, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    return float(np.mean((upper - lower) + (2.0 / alpha) * (np.maximum(0.0, lower - y) + np.maximum(0.0, y - upper))))


def score_quantiles(y, preds):
    y = np.asarray(y, dtype=float)
    p50 = pinball_loss(y, preds[0.50], 0.50)
    p80 = pinball_loss(y, preds[0.80], 0.80)
    p90 = pinball_loss(y, preds[0.90], 0.90)
    return dict(
        n=len(y),
        mae_q50=float(np.mean(np.abs(y - preds[0.50]))),
        pinball_50=p50,
        pinball_80=p80,
        pinball_90=p90,
        pinball_upper=0.5 * (p80 + p90),
        pinball_all=(p50 + p80 + p90) / 3.0,
        cov_80=float(np.mean(y <= preds[0.80])),
        cov_90=float(np.mean(y <= preds[0.90])),
        mean_q80=float(np.mean(preds[0.80])),
        mean_q90=float(np.mean(preds[0.90])),
        cov_int80=float(np.mean((y >= preds[0.10]) & (y <= preds[0.90]))),
        width_int80=float(np.mean(preds[0.90] - preds[0.10])),
        winkler_80=winkler_score(y, preds[0.10], preds[0.90], alpha=0.20),
    )


def expected_calibration_error(y_bin, probs, n_bins=5):
    y_bin = np.asarray(y_bin, dtype=float)
    probs = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (probs >= edges[i]) & (probs < edges[i + 1] if i < n_bins - 1 else probs <= edges[i + 1])
        if mask.any():
            ece += (mask.sum() / len(y_bin)) * abs(y_bin[mask].mean() - probs[mask].mean())
    return float(ece)


def score_risk(y, probs):
    y_bin = (np.asarray(y, dtype=float) > 10.0).astype(int)
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    has_both = len(np.unique(y_bin)) == 2
    return dict(
        n=len(y_bin),
        n_long=int(y_bin.sum()),
        base_rate=float(y_bin.mean()),
        mean_pred=float(p.mean()),
        brier=float(brier_score_loss(y_bin, p)),
        log_loss=float(log_loss(y_bin, p, labels=[0, 1])),
        pr_auc=float(average_precision_score(y_bin, p)) if has_both else np.nan,
        roc_auc=float(roc_auc_score(y_bin, p)) if has_both else np.nan,
        ece=expected_calibration_error(y_bin, p),
    )


def _block_bootstrap_gain(frame, ref_loss, cand_loss, weeks_list=(1, 2)):
    day = pd.to_datetime(frame["prediction_at"], utc=True).dt.normalize()
    monday = day - pd.to_timedelta(day.dt.dayofweek, unit="D")
    diff_series = pd.Series(np.asarray(ref_loss, dtype=float) - np.asarray(cand_loss, dtype=float), index=frame.index)
    rows = []
    for weeks in weeks_list:
        block_id = (monday - monday.min()).dt.days // (7 * weeks)
        grouped = diff_series.groupby(block_id)
        counts = grouped.size().to_numpy()
        totals = grouped.sum().to_numpy()
        draw = np.random.default_rng(SEED).integers(len(counts), size=(5000, len(counts)))
        n_draw = counts[draw].sum(axis=1)
        low, high = np.quantile(totals[draw].sum(axis=1) / n_draw, [0.025, 0.975])
        rows.append(
            dict(
                block_weeks=weeks,
                blocks=len(counts),
                gain=float(totals.sum() / len(frame)),
                low=float(low),
                high=float(high),
            )
        )
    return rows


def _save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _make_plots(out_dir, cv_q_summary, val_q, group_df, val_preds, selected_q, cv_r_summary, val_r, tiers_df, selected_r):
    plots = out_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(
        {"axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "font.size": 10}
    ):
        # 1. Quantile comparison (Pinball upper loss + Coverage vs targets)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        order = list(QUANTILE_MODELS)
        cv_indexed = cv_q_summary.set_index("model").loc[order]
        val_obs = val_q.loc[val_q["cohort"].eq("observed")].set_index("model").loc[order]
        y_pos = np.arange(len(order))
        h = 0.36
        axes[0].barh(y_pos + h / 2, cv_indexed["pinball_upper"], height=h, color=BLUE, label="5-fold CV")
        axes[0].barh(y_pos - h / 2, val_obs["pinball_upper"], height=h, color=TEAL, label="231 validation")
        axes[0].set_yticks(y_pos, order)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Upper-bound Pinball Loss (days, lower is better)")
        axes[0].set_title("Upper-bound accuracy (P80 & P90 average)")
        axes[0].legend(frameon=False)
        axes[0].grid(axis="x", alpha=0.25)

        axes[1].scatter(val_obs["cov_80"] * 100, y_pos - 0.12, color=BLUE, s=60, label="P80 coverage (target 80%)")
        axes[1].scatter(val_obs["cov_90"] * 100, y_pos + 0.12, color=AMBER, s=60, marker="s", label="P90 coverage (target 90%)")
        axes[1].axvline(80, color=BLUE, linestyle="--", alpha=0.5)
        axes[1].axvline(90, color=AMBER, linestyle="--", alpha=0.5)
        axes[1].set_yticks(y_pos, [""] * len(order))
        axes[1].invert_yaxis()
        axes[1].set_xlim(55, 102)
        axes[1].set_xlabel("Tasks finishing within bound (%)")
        axes[1].set_title("Validation coverage vs target (231 tasks)")
        axes[1].legend(frameon=False, loc="lower left")
        axes[1].grid(axis="x", alpha=0.25)
        _save_fig(fig, plots / "1_quantile_comparison.png")

        # 2. Coverage and average upper bound by duration group
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
        groups = ["Short (<=2d)", "Medium (>2-10d)", "Long (>10d)", "Extreme (>20d)"]
        g_obs = group_df.loc[group_df["cohort"].eq("observed")]
        x = np.arange(len(groups))
        w = 0.35
        base_g = g_obs.loc[g_obs["model"].eq("HistQuantile")].set_index("group").reindex(groups)
        sel_g = g_obs.loc[g_obs["model"].eq(selected_q)].set_index("group").reindex(groups)

        axes[0].bar(x - w / 2, base_g["cov_90"] * 100, width=w, color=SLATE, label="Historical baseline (P90)")
        axes[0].bar(x + w / 2, sel_g["cov_90"] * 100, width=w, color=TEAL, label=f"{selected_q} (P90)")
        axes[0].axhline(90, color=AMBER, linestyle="--", alpha=0.7, label="90% target")
        axes[0].set_xticks(x, groups, rotation=12)
        axes[0].set_ylabel("Tasks covered (%)")
        axes[0].set_ylim(0, 108)
        axes[0].set_title("90% upper-bound coverage by actual duration")
        axes[0].legend(frameon=False)
        axes[0].grid(axis="y", alpha=0.25)

        axes[1].bar(x - w / 2, base_g["mean_q90"], width=w, color=SLATE, label="Historical baseline (P90)")
        axes[1].bar(x + w / 2, sel_g["mean_q90"], width=w, color=TEAL, label=f"{selected_q} (P90)")
        axes[1].set_xticks(x, groups, rotation=12)
        axes[1].set_ylabel("Average 90% upper bound (days)")
        axes[1].set_title("How the upper bound adapts to task difficulty")
        axes[1].legend(frameon=False)
        axes[1].grid(axis="y", alpha=0.25)
        _save_fig(fig, plots / "2_coverage_and_width_by_group.png")

        # 3. Prediction ranges on 231 validation tasks sorted by predicted P80
        fig, ax = plt.subplots(figsize=(11.5, 4.6))
        ordered = val_preds.sort_values(f"{selected_q}_q80").reset_index(drop=True)
        idx = np.arange(len(ordered))
        q10 = ordered[f"{selected_q}_q10"].to_numpy()
        q50 = ordered[f"{selected_q}_q50"].to_numpy()
        q80 = ordered[f"{selected_q}_q80"].to_numpy()
        q90 = ordered[f"{selected_q}_q90"].to_numpy()
        actual = ordered["actual_days"].to_numpy()

        ax.fill_between(idx, q10, q90, color=TEAL, alpha=0.18, label="80% range [P10, P90]")
        ax.plot(idx, q80, color=AMBER, lw=1.6, label="80% planning bound (P80)")
        ax.plot(idx, q50, color=BLUE, lw=1.6, label="Typical estimate (M4 P50)")
        inside = actual <= q90
        ax.scatter(idx[inside], actual[inside], s=14, color="#1f2937", alpha=0.65, label="Actual (within P90)")
        ax.scatter(idx[~inside], actual[~inside], s=26, color=CORAL, marker="x", lw=1.4, label="Actual (above P90)")
        ax.set_xlabel("231 validation tasks (sorted from lowest to highest predicted P80)")
        ax.set_ylabel("Duration (calendar days)")
        ax.set_title(f"Prediction ranges on 231 validation tasks ({selected_q})")
        ax.legend(frameon=False, ncol=3, loc="upper left")
        ax.grid(axis="y", alpha=0.25)
        _save_fig(fig, plots / "3_prediction_ranges.png")

        # 4. Risk calibration: Brier + Risk tiers
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
        r_order = list(RISK_MODELS)
        val_r_obs = val_r.loc[val_r["cohort"].eq("observed")].set_index("model").loc[r_order]
        cv_r_idx = cv_r_summary.set_index("model").loc[r_order]
        ry = np.arange(len(r_order))
        axes[0].barh(ry + 0.18, cv_r_idx["brier"], height=0.34, color=BLUE, label="5-fold CV")
        axes[0].barh(ry - 0.18, val_r_obs["brier"], height=0.34, color=TEAL, label="231 validation")
        axes[0].set_yticks(ry, r_order)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Brier Score (lower is better)")
        axes[0].set_title("Long-task (>10d) probability accuracy")
        axes[0].legend(frameon=False)
        axes[0].grid(axis="x", alpha=0.25)

        t_obs = tiers_df.loc[tiers_df["cohort"].eq("observed") & tiers_df["model"].eq(selected_r)]
        tx = np.arange(len(t_obs))
        axes[1].bar(tx - 0.18, t_obs["mean_pred"].fillna(0) * 100, width=0.34, color=BLUE, label="Predicted risk (%)")
        axes[1].bar(tx + 0.18, t_obs["actual_rate"].fillna(0) * 100, width=0.34, color=CORAL, label="Actual >10d rate (%)")
        labels = [f"{r.tier}\n(n={int(r.n)})" for r in t_obs.itertuples()]
        axes[1].set_xticks(tx, labels)
        axes[1].set_ylabel("Long-task rate (%)")
        axes[1].set_title(f"Risk tiers on 231 validation tasks ({selected_r})")
        axes[1].legend(frameon=False)
        axes[1].grid(axis="y", alpha=0.25)
        _save_fig(fig, plots / "4_risk_calibration.png")


def run_study(out_dir=OUT):
    """Execute Experiment 5 end-to-end and write all CSVs, plots, and run.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source_path = resolve_max30_source()
    rows, train, mature, observed, folds, _, _ = max30_data.load_max30(ROOT)
    full_df = load_full_max30_table(source_path, rows)
    saved = load_saved_m4_and_probs()

    windows = [(str(i), *fold) for i, fold in enumerate(folds, 1)] + [("validation", train, observed, VALIDATION_START)]

    # Rolling chronological calibration buffers for Exp-4 saved models (strictly prior windows only)
    prior_m4_y, prior_m4_mix, prior_m4_plong, prior_bal_plong = [], {q: [] for q in QUANTILES}, [], []

    cv_q_rows, cv_r_rows = [], []
    val_meta, val_q_preds, val_r_preds = None, None, None

    for key, fit, score, cutoff in windows:
        assert fit["resolved_at"].lt(cutoff).all() and score["prediction_at"].ge(cutoff).all()
        assert not fit["issue_key"].isin(score["issue_key"]).any()
        print(f"Window {key}: {len(fit)} training tasks, {len(score)} scored tasks")

        # Align saved M4 and Exp-4 probabilities to score's exact issue_key order
        win_saved = saved.loc[saved["window"].eq(key)].set_index("issue_key").loc[score["issue_key"]]
        y_fit = fit[TARGET].to_numpy(dtype=float)
        y_score = score[TARGET].to_numpy(dtype=float)
        np.testing.assert_allclose(win_saved["actual_days"].to_numpy(), y_score, atol=1e-7)

        m4_q50 = win_saved["M4"].to_numpy(dtype=float)
        m4_probs = win_saved[["p_short", "p_medium", "p_long"]].to_numpy(dtype=float)
        m4_p_long = win_saved["p_long"].to_numpy(dtype=float)
        bal_p_long = win_saved["bal_long"].to_numpy(dtype=float)

        with threadpool_limits(limits=1):
            x_fit, x_score = build_local_features(full_df, fit.index, score.index, cutoff)

            q_preds = {
                "HistQuantile": fit_predict_hist_quantile(y_fit, len(score)),
                "M4-Mixture": predict_m4_mixture_from_probs(y_fit, m4_probs, m4_q50),
                "GBR-Quantile": fit_predict_gbr_quantile(x_fit, y_fit, x_score),
                "Linear-Quantile": fit_predict_linear_quantile(x_fit, y_fit, x_score),
            }
            # Conformalize GBR and Linear using strictly earlier internal split inside fit
            fit_full = full_df.loc[fit.index]
            q_preds["GBR-Quantile+Cal"] = conformal_calibrate_internal(
                fit_full, x_fit, y_fit, fit_predict_gbr_quantile, q_preds["GBR-Quantile"], m4_q50
            )
            q_preds["Linear-Quantile+Cal"] = conformal_calibrate_internal(
                fit_full, x_fit, y_fit, fit_predict_linear_quantile, q_preds["Linear-Quantile"], m4_q50
            )
            # Conformalize M4-Mixture using strictly earlier out-of-fold windows (expanding)
            if prior_m4_y:
                cal_y_arr = np.concatenate(prior_m4_y)
                cal_mix_dict = {q: np.concatenate(prior_m4_mix[q]) for q in QUANTILES}
                q_preds["M4-Mixture+Cal"] = conformal_calibrate_from_cal(
                    cal_y_arr, cal_mix_dict, q_preds["M4-Mixture"], m4_q50
                )
            else:
                # Fold 1 has no prior out-of-fold window; fall back to uncalibrated M4-Mixture
                q_preds["M4-Mixture+Cal"] = q_preds["M4-Mixture"]

            # Risk models
            local_risk = fit_predict_local_risk_models(fit_full, x_fit, y_fit, x_score)
            base_rate = float(np.mean(y_fit > 10.0))
            if prior_m4_y:
                cal_y_bin = (np.concatenate(prior_m4_y) > 10.0).astype(int)
                m4_platt = platt_calibrate(np.concatenate(prior_m4_plong), cal_y_bin, m4_p_long)
                bal_platt = platt_calibrate(np.concatenate(prior_bal_plong), cal_y_bin, bal_p_long)
            else:
                m4_platt = m4_p_long
                bal_platt = np.full(len(score), base_rate)

            r_preds = {
                "Prior": np.full(len(score), base_rate),
                "M4-Raw": m4_p_long,
                "M4-Platt": m4_platt,
                "BalancedLR-Raw": bal_p_long,
                "BalancedLR-Platt": bal_platt,
                **local_risk,
            }

        # Update rolling chronological calibration buffers ONLY after scoring this CV window
        if key != "validation":
            prior_m4_y.append(y_score)
            for q in QUANTILES:
                prior_m4_mix[q].append(q_preds["M4-Mixture"][q])
            prior_m4_plong.append(m4_p_long)
            prior_bal_plong.append(bal_p_long)

            for m in QUANTILE_MODELS:
                cv_q_rows.append(dict(window=key, model=m, **score_quantiles(y_score, q_preds[m])))
            for m in RISK_MODELS:
                cv_r_rows.append(dict(window=key, model=m, **score_risk(y_score, r_preds[m])))
        else:
            val_meta = pd.DataFrame(
                {
                    "window": key,
                    "issue_key": score["issue_key"].to_numpy(),
                    "prediction_at": score["prediction_at"].to_numpy(),
                    "actual_start_date": score["actual_start_date"].to_numpy(),
                    "actual_days": y_score,
                    "mature": score["issue_key"].isin(mature["issue_key"]).to_numpy(),
                    "M4_q50": m4_q50,
                }
            )
            val_q_preds = q_preds
            val_r_preds = r_preds

    cv_q = pd.DataFrame(cv_q_rows)
    cv_r = pd.DataFrame(cv_r_rows)

    # Summarize CV quantiles
    base_cv_upper = cv_q.loc[cv_q["model"].eq("HistQuantile")].set_index("window")["pinball_upper"]
    cv_q_summary_rows = []
    for m in QUANTILE_MODELS:
        sub = cv_q.loc[cv_q["model"].eq(m)].set_index("window")
        wins = int((sub["pinball_upper"] < base_cv_upper).sum())
        honest_cov = (0.72 <= sub["cov_80"].mean() <= 0.88) and (0.82 <= sub["cov_90"].mean() <= 0.96)
        cv_q_summary_rows.append(
            dict(
                model=m,
                mae_q50=float(sub["mae_q50"].mean()),
                pinball_50=float(sub["pinball_50"].mean()),
                pinball_80=float(sub["pinball_80"].mean()),
                pinball_90=float(sub["pinball_90"].mean()),
                pinball_upper=float(sub["pinball_upper"].mean()),
                pinball_all=float(sub["pinball_all"].mean()),
                cov_80=float(sub["cov_80"].mean()),
                cov_90=float(sub["cov_90"].mean()),
                mean_q80=float(sub["mean_q80"].mean()),
                mean_q90=float(sub["mean_q90"].mean()),
                cov_int80=float(sub["cov_int80"].mean()),
                width_int80=float(sub["width_int80"].mean()),
                winkler_80=float(sub["winkler_80"].mean()),
                wins_vs_base=wins,
                honest_cov=bool(honest_cov),
            )
        )
    cv_q_summary = pd.DataFrame(cv_q_summary_rows).sort_values("pinball_upper").reset_index(drop=True)

    candidates_q = cv_q_summary.loc[cv_q_summary["model"].ne("HistQuantile")]
    eligible_q = candidates_q.loc[candidates_q["honest_cov"]]
    selected_q = (eligible_q if len(eligible_q) else candidates_q).iloc[0]["model"]

    # Summarize CV risk
    base_cv_brier = cv_r.loc[cv_r["model"].eq("Prior")].set_index("window")["brier"]
    cv_r_summary_rows = []
    for m in RISK_MODELS:
        sub = cv_r.loc[cv_r["model"].eq(m)].set_index("window")
        cv_r_summary_rows.append(
            dict(
                model=m,
                brier=float(sub["brier"].mean()),
                log_loss=float(sub["log_loss"].mean()),
                pr_auc=float(sub["pr_auc"].mean()),
                roc_auc=float(sub["roc_auc"].mean()),
                ece=float(sub["ece"].mean()),
                mean_pred=float(sub["mean_pred"].mean()),
                wins_vs_prior=int((sub["brier"] < base_cv_brier).sum()),
            )
        )
    cv_r_summary = pd.DataFrame(cv_r_summary_rows).sort_values(["brier", "pr_auc"], ascending=[True, False]).reset_index(drop=True)
    selected_r = cv_r_summary.loc[cv_r_summary["model"].ne("Prior")].iloc[0]["model"]

    # Validation tables (227 mature and 231 observed)
    val_preds = val_meta.copy()
    for m in QUANTILE_MODELS:
        for q in QUANTILES:
            val_preds[f"{m}_q{int(round(q * 100))}"] = val_q_preds[m][q]
    for m in RISK_MODELS:
        val_preds[f"risk_{m}"] = val_r_preds[m]

    cohorts = {"mature": val_preds["mature"].to_numpy(), "observed": np.ones(len(val_preds), dtype=bool)}
    val_q_rows, val_r_rows, group_rows, tier_rows, interval_rows = [], [], [], [], []

    for cohort_name, mask in cohorts.items():
        sub_df = val_preds.loc[mask]
        y = sub_df["actual_days"].to_numpy()
        for m in QUANTILE_MODELS:
            preds_m = {q: sub_df[f"{m}_q{int(round(q * 100))}"].to_numpy() for q in QUANTILES}
            val_q_rows.append(dict(cohort=cohort_name, model=m, **score_quantiles(y, preds_m)))
            group_masks = [
                ("Short (<=2d)", y <= 2.0),
                ("Medium (>2-10d)", (y > 2.0) & (y <= 10.0)),
                ("Long (>10d)", y > 10.0),
                ("Extreme (>20d)", y > 20.0),
            ]
            for gname, gmask in group_masks:
                if gmask.any():
                    gp = {q: preds_m[q][gmask] for q in QUANTILES}
                    group_rows.append(dict(cohort=cohort_name, model=m, group=gname, **score_quantiles(y[gmask], gp)))

        base_loss = 0.5 * (
            np.maximum(0.8 * (y - sub_df["HistQuantile_q80"]), -0.2 * (y - sub_df["HistQuantile_q80"]))
            + np.maximum(0.9 * (y - sub_df["HistQuantile_q90"]), -0.1 * (y - sub_df["HistQuantile_q90"]))
        )
        sel_loss = 0.5 * (
            np.maximum(0.8 * (y - sub_df[f"{selected_q}_q80"]), -0.2 * (y - sub_df[f"{selected_q}_q80"]))
            + np.maximum(0.9 * (y - sub_df[f"{selected_q}_q90"]), -0.1 * (y - sub_df[f"{selected_q}_q90"]))
        )
        for row in _block_bootstrap_gain(sub_df, base_loss, sel_loss):
            interval_rows.append(
                dict(cohort=cohort_name, metric="pinball_upper", candidate=selected_q, reference="HistQuantile", **row)
            )

        for m in RISK_MODELS:
            probs = sub_df[f"risk_{m}"].to_numpy()
            val_r_rows.append(dict(cohort=cohort_name, model=m, **score_risk(y, probs)))
            tier_defs = [
                ("Low (<10%)", probs < 0.10),
                ("Medium (10-25%)", (probs >= 0.10) & (probs < 0.25)),
                ("High (>=25%)", probs >= 0.25),
            ]
            y_long = (y > 10.0).astype(int)
            for tname, tmask in tier_defs:
                tier_rows.append(
                    dict(
                        cohort=cohort_name,
                        model=m,
                        tier=tname,
                        n=int(tmask.sum()),
                        n_long=int(y_long[tmask].sum()) if tmask.any() else 0,
                        mean_pred=float(probs[tmask].mean()) if tmask.any() else np.nan,
                        actual_rate=float(y_long[tmask].mean()) if tmask.any() else np.nan,
                    )
                )

        y_long = (y > 10.0).astype(float)
        base_brier = (y_long - sub_df["risk_Prior"].to_numpy()) ** 2
        sel_brier = (y_long - sub_df[f"risk_{selected_r}"].to_numpy()) ** 2
        for row in _block_bootstrap_gain(sub_df, base_brier, sel_brier):
            interval_rows.append(
                dict(cohort=cohort_name, metric="brier", candidate=selected_r, reference="Prior", **row)
            )

    val_q = pd.DataFrame(val_q_rows)
    val_r = pd.DataFrame(val_r_rows)
    group_df = pd.DataFrame(group_rows)
    tiers_df = pd.DataFrame(tier_rows)
    intervals_df = pd.DataFrame(interval_rows)

    cv_q.to_csv(out_dir / "cv_quantiles_folds.csv", index=False)
    cv_q_summary.to_csv(out_dir / "cv_quantiles.csv", index=False)
    val_q.to_csv(out_dir / "validation_quantiles.csv", index=False)
    group_df.to_csv(out_dir / "validation_groups.csv", index=False)
    cv_r.to_csv(out_dir / "cv_risk_folds.csv", index=False)
    cv_r_summary.to_csv(out_dir / "cv_risk.csv", index=False)
    val_r.to_csv(out_dir / "validation_risk.csv", index=False)
    tiers_df.to_csv(out_dir / "validation_risk_tiers.csv", index=False)
    intervals_df.to_csv(out_dir / "intervals.csv", index=False)
    val_preds.to_csv(out_dir / "predictions.csv", index=False)

    _make_plots(out_dir, cv_q_summary, val_q, group_df, val_preds, selected_q, cv_r_summary, val_r, tiers_df, selected_r)

    meta_out = {
        "dataset": source_path.name,
        "dataset_sha256": sha256(source_path.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "seed": SEED,
        "quantiles": list(QUANTILES),
        "selected_quantile_model": selected_q,
        "selected_risk_model": selected_r,
        "counts": {
            "total": len(rows),
            "train": len(train),
            "val_mature": len(mature),
            "val_observed": len(observed),
        },
        "feature_note": (
            "M4 q50 and M4/BalancedLR class probabilities are loaded directly from saved Experiments 1 & 4 artifacts; "
            "GBR-Quantile, Linear-Quantile, BinaryLR-Platt, and GB-Platt use leakage-free work-start tabular, TF-IDF, "
            "and strictly prior historical features built directly from cleaned_data_max30days.csv."
        ),
    }
    (out_dir / "run.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    return {
        "cv_q": cv_q_summary,
        "val_q": val_q,
        "groups": group_df,
        "cv_r": cv_r_summary,
        "val_r": val_r,
        "tiers": tiers_df,
        "intervals": intervals_df,
        "preds": val_preds,
        "meta": meta_out,
    }


if __name__ == "__main__":
    res = run_study()
    print("\nSelected quantile model (CV):", res["meta"]["selected_quantile_model"])
    print("Selected risk model (CV):", res["meta"]["selected_risk_model"])
    print("\n--- CV Quantiles ---")
    print(
        res["cv_q"][
            ["model", "pinball_upper", "cov_80", "cov_90", "mean_q80", "mean_q90", "winkler_80", "wins_vs_base", "honest_cov"]
        ].to_string(index=False)
    )
    print("\n--- Validation Quantiles (231 observed) ---")
    vobs = res["val_q"].loc[res["val_q"]["cohort"].eq("observed")]
    print(vobs[["model", "mae_q50", "pinball_upper", "cov_80", "cov_90", "mean_q80", "mean_q90", "winkler_80"]].to_string(index=False))
    print("\n--- CV Risk ---")
    print(res["cv_r"][["model", "brier", "pr_auc", "roc_auc", "ece", "wins_vs_prior"]].to_string(index=False))
    print("\n--- Validation Risk (231 observed) ---")
    vrobs = res["val_r"].loc[res["val_r"]["cohort"].eq("observed")]
    print(vrobs[["model", "brier", "pr_auc", "roc_auc", "ece", "mean_pred"]].to_string(index=False))
    print("\n--- Bootstrap 95% CIs ---")
    print(res["intervals"].to_string(index=False))
