"""Experiment 6: Final Model Comparison and Error Analysis.

Reuses saved chronological CV and validation predictions from Experiments 1, 4,
and 5 on cleaned_data_max30days.csv without retraining, modifying previous
models, or touching the reserved prospective test set.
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
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

import max30_data

ROOT = max30_data.ROOT
EXP = Path(__file__).resolve().parent
OUT = EXP / "6_experiment_final_model_comparison_and_error_analysis_results"

BLUE, TEAL, AMBER, CORAL, SLATE, PURPLE = "#355c91", "#087f76", "#d9822b", "#c0392b", "#64748b", "#6b4c9a"


def _resolve_max30():
    for path in (
        ROOT / "artifacts/preprocessing/cleaned_data_max30days.csv",
        ROOT / "Data/cleaned_data_max30days.csv",
    ):
        if path.exists():
            max30_data.SOURCE = path.resolve()
            return path.resolve()
    raise FileNotFoundError("Could not find cleaned_data_max30days.csv")


def _prior_assignee_stats(train_full, val_full):
    """Compute strictly prior assignee completion count and median from training tasks only."""
    t_res = train_full["resolved_at"].dt.as_unit("ns").array.asi8
    t_y = train_full["actual_completion_duration_days"].to_numpy(dtype=float)
    t_ass = train_full["assignee_id"].fillna("__MISSING__").astype(str).to_numpy()

    v_start = val_full["prediction_at"].dt.as_unit("ns").array.asi8
    v_ass = val_full["assignee_id"].fillna("__MISSING__").astype(str).to_numpy()

    counts, meds = [], []
    for s, a in zip(v_start, v_ass, strict=True):
        if a == "__MISSING__":
            counts.append(0)
            meds.append(np.nan)
            continue
        elig = (t_ass == a) & (t_res < s)
        vals = t_y[elig]
        counts.append(int(len(vals)))
        meds.append(float(np.median(vals)) if len(vals) else np.nan)
    return pd.DataFrame(
        {"issue_key": val_full["issue_key"].to_numpy(), "prior_assignee_count": counts, "prior_assignee_median_days": meds}
    )


def _point_metrics(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = pred - y
    return dict(
        n=len(y),
        mae=float(np.mean(np.abs(err))),
        rmse=float(np.sqrt(np.mean(err ** 2))),
        r2=float(r2_score(y, pred)),
        median_abs_err=float(np.median(np.abs(err))),
        bias=float(np.mean(err)),
        under_pct=float(100.0 * np.mean(err < 0)),
        over_pct=float(100.0 * np.mean(err > 0)),
    )


def _risk_classification_row(cohort, label, y_long, flag, probs=None):
    y_long = np.asarray(y_long, dtype=int)
    flag = np.asarray(flag, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y_long, flag, labels=[0, 1]).ravel()
    low_total = tn + fn
    safety = float(tn / low_total) if low_total > 0 else np.nan
    row = dict(
        cohort=cohort,
        model=label,
        tp=int(tp),
        fp=int(fp),
        fn=int(fn),
        tn=int(tn),
        flagged=int(tp + fp),
        precision=float(precision_score(y_long, flag, zero_division=0)),
        recall=float(recall_score(y_long, flag, zero_division=0)),
        f1=float(f1_score(y_long, flag, zero_division=0)),
        low_risk_safety_rate=safety,
    )
    if probs is not None:
        p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
        row["brier"] = float(brier_score_loss(y_long, p))
        row["pr_auc"] = float(average_precision_score(y_long, p)) if len(np.unique(y_long)) == 2 else np.nan
        row["roc_auc"] = float(roc_auc_score(y_long, p)) if len(np.unique(y_long)) == 2 else np.nan
    else:
        row["brier"] = np.nan
        row["pr_auc"] = np.nan
        row["roc_auc"] = np.nan
    return row


def _save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _make_charts(out_dir, point_df, interval_df, risk_df, val_df, groups5_df, tiers5_df):
    plots = out_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(
        {"axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "font.size": 10}
    ):
        # 1. Model performance comparison (3 panels by objective so metrics aren't conflated)
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
        p_obs = point_df.loc[point_df["cohort"].eq("observed")].set_index("model").loc[["E0", "Ridge", "M4"]]
        x = np.arange(len(p_obs))
        w = 0.35
        axes[0].bar(x - w / 2, p_obs["mae"], width=w, color=BLUE, label="MAE")
        axes[0].bar(x + w / 2, p_obs["rmse"], width=w, color=TEAL, label="RMSE")
        for i, (m_v, r_v) in enumerate(zip(p_obs["mae"], p_obs["rmse"])):
            axes[0].text(i - w / 2, m_v + 0.08, f"{m_v:.2f}", ha="center", fontsize=8.5)
            axes[0].text(i + w / 2, r_v + 0.08, f"{r_v:.2f}", ha="center", fontsize=8.5)
        axes[0].set_xticks(x, ["E0\n(Baseline)", "Ridge", "M4\n(Typical P50)"])
        axes[0].set_ylim(0, 5.25)
        axes[0].set_ylabel("Error (days, lower is better)")
        axes[0].set_title("A. Point Prediction (231 tasks)")
        axes[0].legend(frameon=False, loc="upper right", ncol=2)
        axes[0].grid(axis="y", alpha=0.25)

        i_obs = (
            interval_df.loc[interval_df["cohort"].eq("observed")]
            .set_index("model")
            .loc[["HistQuantile", "M4-Mixture", "M4-Mixture+Cal"]]
        )
        xi = np.arange(len(i_obs))
        axes[1].bar(xi, i_obs["pinball_upper"], width=0.5, color=[SLATE, BLUE, TEAL])
        for i, v in enumerate(i_obs["pinball_upper"]):
            axes[1].text(i, v + 0.025, f"{v:.3f}", ha="center", fontsize=9)
        axes[1].set_xticks(xi, ["HistQuantile\n(Baseline)", "M4-Mixture", "M4-Mixture\n+Cal"])
        axes[1].set_ylabel("Upper Pinball Loss (days, lower is better)")
        axes[1].set_title("B. Uncertainty Ranges (P80 & P90)")
        axes[1].grid(axis="y", alpha=0.25)

        r_obs = risk_df.loc[
            risk_df["cohort"].eq("observed")
            & risk_df["model"].isin(["Prior (Baseline)", "M4-Raw (>=10%)", "M4-Platt (>=10% Med+High)"])
        ].copy()
        r_labels = ["Prior\n(Baseline)", "M4-Raw", "M4-Platt\n(Calibrated)"]
        xr = np.arange(len(r_obs))
        axes[2].bar(xr, r_obs["pr_auc"], width=0.5, color=[SLATE, BLUE, CORAL])
        for i, v in enumerate(r_obs["pr_auc"]):
            axes[2].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
        axes[2].set_xticks(xr, r_labels)
        axes[2].set_ylabel("PR-AUC (higher is better)")
        axes[2].set_ylim(0, 0.42)
        axes[2].set_title("C. Long-Task (>10d) Risk Detection")
        axes[2].grid(axis="y", alpha=0.25)
        _save_fig(fig, plots / "1_model_performance_comparison.png")

        # 2. Actual vs Predicted duration (Ridge vs M4 + E0 line)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
        y = val_df["actual_days"].to_numpy()
        for ax, col, title in [
            (axes[0], "Ridge", "Ridge: Actual vs. Predicted Duration"),
            (axes[1], "M4", "M4 (Typical P50): Actual vs. Predicted Duration"),
        ]:
            pred = val_df[col].to_numpy()
            short = y <= 10.0
            long_10_20 = (y > 10.0) & (y <= 20.0)
            ext_20 = y > 20.0
            ax.scatter(y[short], pred[short], s=22, alpha=0.6, color=BLUE, label="≤10 days (n=215)")
            ax.scatter(y[long_10_20], pred[long_10_20], s=48, color=AMBER, marker="s", label=">10–20 days (n=12)")
            ax.scatter(y[ext_20], pred[ext_20], s=68, color=CORAL, marker="^", label=">20 days (n=4)")
            lim = max(y.max(), pred.max()) + 1.5
            ax.plot([0, lim], [0, lim], "--", color="#333333", alpha=0.6, label="Perfect prediction")
            ax.axhline(val_df["E0"].iloc[0], color=SLATE, linestyle=":", alpha=0.8, label=f"E0 baseline ({val_df['E0'].iloc[0]:.2f}d)")
            ax.set_xlim(-0.5, lim)
            ax.set_ylim(-0.5, max(15.0, pred.max() + 1.5))
            ax.set_xlabel("Actual duration (calendar days)")
            ax.set_title(title)
            ax.grid(alpha=0.25)
        axes[0].set_ylabel("Predicted duration (calendar days)")
        axes[1].legend(frameon=False, loc="upper right", fontsize=8.5)
        _save_fig(fig, plots / "2_actual_vs_predicted.png")

        # 3. Prediction error distribution (histogram + boxplot by duration group)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
        err = val_df["err_M4"].to_numpy()
        axes[0].hist(err, bins=30, color=BLUE, edgecolor="white", alpha=0.85)
        axes[0].axvline(0, color="#111111", linestyle="--", lw=1.2, label="Zero error")
        axes[0].axvline(np.mean(err), color=CORAL, linestyle="-", lw=1.5, label=f"Mean bias ({np.mean(err):.2f}d)")
        axes[0].set_xlabel("Prediction error: Predicted P50 − Actual (days)")
        axes[0].set_ylabel("Number of tasks")
        axes[0].set_title("M4 Error Distribution (Negative = Underestimated)")
        axes[0].legend(frameon=False)
        axes[0].grid(axis="y", alpha=0.25)

        groups = ["Short (<=2d)", "Medium (>2-10d)", "Long (>10-20d)", "Extreme (>20d)"]
        data_boxes = [val_df.loc[val_df["duration_group"].eq(g), "err_M4"].to_numpy() for g in groups]
        bp = axes[1].boxplot(data_boxes, labels=["Short\n(≤2d)", "Medium\n(>2–10d)", "Long\n(>10–20d)", "Extreme\n(>20d)"], patch_artist=True)
        for patch, color in zip(bp["boxes"], [TEAL, BLUE, AMBER, CORAL]):
            patch.set_facecolor(color)
            patch.set_alpha(0.65)
        axes[1].axhline(0, color="#111111", linestyle="--", lw=1.1)
        axes[1].set_ylabel("Predicted P50 − Actual (days)")
        axes[1].set_title("M4 Error by Actual Duration Group")
        axes[1].grid(axis="y", alpha=0.25)
        _save_fig(fig, plots / "3_error_distribution.png")

        # 4. Top 10 Largest Underestimations
        under = val_df.sort_values("err_M4", ascending=True).head(10).iloc[::-1]
        fig, ax = plt.subplots(figsize=(10.5, 5.0))
        yy = np.arange(len(under))
        ax.barh(yy - 0.2, under["actual_days"], height=0.35, color=CORAL, label="Actual duration")
        ax.barh(yy + 0.2, under["M4"], height=0.35, color=BLUE, label="Predicted P50 (M4)")
        ax.scatter(under["M4-Mixture+Cal_q90"], yy, color=TEAL, marker="D", s=45, zorder=5, label="Calibrated P90 upper bound")
        labels = [f"{r.issue_key} ({r.risk_tier.split()[0]})" for r in under.itertuples()]
        ax.set_yticks(yy, labels)
        ax.set_xlabel("Duration (calendar days)")
        ax.set_title("Top 10 Largest Underestimations (M4 Predicted < Actual)")
        ax.legend(frameon=False, loc="lower right")
        ax.grid(axis="x", alpha=0.25)
        _save_fig(fig, plots / "4_largest_underestimations.png")

        # 5. Top 10 Largest Overestimations
        over = val_df.sort_values("err_M4", ascending=False).head(10).iloc[::-1]
        fig, ax = plt.subplots(figsize=(10.5, 5.0))
        yy = np.arange(len(over))
        ax.barh(yy - 0.2, over["actual_days"], height=0.35, color=TEAL, label="Actual duration")
        ax.barh(yy + 0.2, over["M4"], height=0.35, color=AMBER, label="Predicted P50 (M4)")
        labels = [f"{r.issue_key} ({r.task_type})" for r in over.itertuples()]
        ax.set_yticks(yy, labels)
        ax.set_xlabel("Duration (calendar days)")
        ax.set_title("Top 10 Largest Overestimations (M4 Predicted > Actual)")
        ax.legend(frameon=False, loc="lower right")
        ax.grid(axis="x", alpha=0.25)
        _save_fig(fig, plots / "5_largest_overestimations.png")

        # 6. Prediction interval coverage (overall + by duration group)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
        i_obs = (
            interval_df.loc[interval_df["cohort"].eq("observed")]
            .set_index("model")
            .loc[["HistQuantile", "M4-Mixture", "M4-Mixture+Cal"]]
        )
        xi = np.arange(len(i_obs))
        axes[0].bar(xi - 0.18, i_obs["cov_80"] * 100, width=0.34, color=BLUE, label="P80 coverage (target 80%)")
        axes[0].bar(xi + 0.18, i_obs["cov_90"] * 100, width=0.34, color=TEAL, label="P90 coverage (target 90%)")
        axes[0].axhline(80, color=BLUE, linestyle="--", alpha=0.55)
        axes[0].axhline(90, color=TEAL, linestyle="--", alpha=0.55)
        axes[0].set_xticks(xi, ["HistQuantile\n(Baseline)", "M4-Mixture", "M4-Mixture\n+Cal"])
        axes[0].set_ylim(0, 108)
        axes[0].set_ylabel("Tasks covered (%)")
        axes[0].set_title("Overall Interval Coverage (231 tasks)")
        axes[0].legend(frameon=False, loc="lower right")
        axes[0].grid(axis="y", alpha=0.25)

        g_names = ["Short (<=2d)", "Medium (>2-10d)", "Long (>10d)", "Extreme (>20d)"]
        g_obs = groups5_df.loc[groups5_df["cohort"].eq("observed")]
        b_g = g_obs.loc[g_obs["model"].eq("HistQuantile")].set_index("group").reindex(g_names)
        c_g = g_obs.loc[g_obs["model"].eq("M4-Mixture+Cal")].set_index("group").reindex(g_names)
        xg = np.arange(len(g_names))
        axes[1].bar(xg - 0.18, b_g["cov_90"] * 100, width=0.34, color=SLATE, label="HistQuantile P90")
        axes[1].bar(xg + 0.18, c_g["cov_90"] * 100, width=0.34, color=TEAL, label="M4-Mixture+Cal P90")
        axes[1].axhline(90, color=AMBER, linestyle="--", alpha=0.7, label="90% target")
        axes[1].set_xticks(xg, ["Short\n(≤2d)", "Medium\n(>2–10d)", "Long\n(>10d)", "Extreme\n(>20d)"])
        axes[1].set_ylim(0, 108)
        axes[1].set_ylabel("Tasks covered by P90 (%)")
        axes[1].set_title("P90 Coverage by Actual Duration Group")
        axes[1].legend(frameon=False)
        axes[1].grid(axis="y", alpha=0.25)
        _save_fig(fig, plots / "6_prediction_interval_coverage.png")

        # 7. Risk classification confusion matrix (M4-Platt >=10% Med+High vs >=25% High)
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
        y_long = (val_df["actual_days"] > 10.0).astype(int).to_numpy()
        for ax, thresh, title in [
            (axes[0], 0.10, "M4-Platt Alert: Medium + High (≥10%)\nLow-risk safety = 98.2% (168/171)"),
            (axes[1], 0.25, "M4-Platt Alert: High Risk Only (≥25%)\nPrecision = 37.5% (3/8)"),
        ]:
            flag = (val_df["risk_M4-Platt"] >= thresh).astype(int).to_numpy()
            cm = confusion_matrix(y_long, flag, labels=[0, 1])
            im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.max(), 1))
            ax.set_xticks([0, 1], ["Predicted ≤10d\n(No alert)", "Predicted >10d\n(Risk alert)"])
            ax.set_yticks([0, 1], ["Actual ≤10d", "Actual >10d"])
            cell_names = [["TN", "FP"], ["FN", "TP"]]
            for r in range(2):
                for c in range(2):
                    val = cm[r, c]
                    txt_color = "white" if val > cm.max() * 0.55 else "#111111"
                    ax.text(c, r, f"{cell_names[r][c]}\n{val}", ha="center", va="center", color=txt_color, fontsize=12, fontweight="bold")
            ax.set_title(title)
        _save_fig(fig, plots / "7_risk_confusion_matrix.png")

        # 8. Long-task failure case analysis (all 16 tasks >10 days)
        long_df = val_df.loc[val_df["actual_days"] > 10.0].sort_values("actual_days", ascending=True).reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(11.8, 6.2))
        yl = np.arange(len(long_df))
        tier_colors = {"Low (<10%)": CORAL, "Medium (10-25%)": AMBER, "High (>=25%)": TEAL}
        bar_colors = [tier_colors[t] for t in long_df["risk_tier"]]
        ax.barh(yl, long_df["actual_days"], height=0.58, color=bar_colors, alpha=0.82)
        ax.scatter(long_df["M4"], yl, color=BLUE, s=55, zorder=5, label="Predicted P50 (M4)")
        ax.scatter(long_df["M4-Mixture+Cal_q80"], yl, color=PURPLE, marker="|", s=120, lw=2.2, zorder=5, label="Calibrated P80")
        ax.scatter(long_df["M4-Mixture+Cal_q90"], yl, color="#111111", marker="D", s=45, zorder=5, label="Calibrated P90")
        ax.axvline(20.0, color=CORAL, linestyle=":", alpha=0.7, label="20-day extreme mark")

        ylabels = []
        for r in long_df.itertuples():
            tag = " [LOW-RISK MISS]" if r.risk_tier == "Low (<10%)" else (" [>20d]" if r.actual_days > 20 else "")
            ylabels.append(f"{r.issue_key} ({r._asdict()['risk_M4_Platt_pct']:.1f}%){tag}")
        ax.set_yticks(yl, ylabels, fontsize=9)
        ax.set_xlabel("Duration (calendar days)")
        ax.set_title("All 16 Long Tasks (>10d): Actual Duration vs. P50/P80/P90 & Risk Tier\n(Red = Missed in Low Risk · Amber = Medium Risk · Teal = High Risk)")
        ax.legend(frameon=False, loc="lower right")
        ax.grid(axis="x", alpha=0.25)
        _save_fig(fig, plots / "8_long_task_failure_analysis.png")


def run_final_analysis(out_dir=OUT):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source_path = _resolve_max30()
    rows, train, mature, observed, folds, _, _ = max30_data.load_max30(ROOT)

    raw = pd.read_csv(source_path)
    for col in ("created_at", "prediction_at", "resolved_at"):
        raw[col] = pd.to_datetime(raw[col], format="mixed", utc=True).dt.as_unit("ns")
    train_full = raw.loc[raw["issue_key"].isin(train["issue_key"])].copy()
    val_full = raw.loc[raw["issue_key"].isin(observed["issue_key"])].copy()
    prior_ass = _prior_assignee_stats(train_full, val_full)

    # Load saved Exp 1, Exp 4, and Exp 5 artifacts
    p1 = pd.read_csv(EXP / "1_experiment_model_robustness_validation_results/predictions.csv")
    p1["window"] = p1["window"].astype(str)
    cv1 = pd.read_csv(EXP / "1_experiment_model_robustness_validation_results/cv.csv").set_index("model")

    p4_val = pd.read_csv(EXP / "4_experiment_duration_classification_and_routing_results/predictions.csv")
    p5_val = pd.read_csv(EXP / "5_experiment_prediction_uncertainty_and_reliability_results/predictions.csv")
    cv5_q = pd.read_csv(EXP / "5_experiment_prediction_uncertainty_and_reliability_results/cv_quantiles.csv").set_index("model")
    val5_q = pd.read_csv(EXP / "5_experiment_prediction_uncertainty_and_reliability_results/validation_quantiles.csv")
    groups5 = pd.read_csv(EXP / "5_experiment_prediction_uncertainty_and_reliability_results/validation_groups.csv")
    cv5_r = pd.read_csv(EXP / "5_experiment_prediction_uncertainty_and_reliability_results/cv_risk.csv").set_index("model")
    tiers5 = pd.read_csv(EXP / "5_experiment_prediction_uncertainty_and_reliability_results/validation_risk_tiers.csv")

    p1_val = p1.loc[p1["window"].eq("validation")]
    val_df = (
        p5_val.merge(
            p1_val[["issue_key", "E0", "Ridge", "M4", "task_type", "priority", "project", "description_state", "has_history"]],
            on="issue_key",
            validate="one_to_one",
        )
        .merge(
            p4_val[["issue_key", "Warning_long", "flag"]].rename(columns={"flag": "exp4_warning_flag"}),
            on="issue_key",
            validate="one_to_one",
        )
        .merge(
            val_full[["issue_key", "assignee_id", "title", "Description", "days_created_to_prediction", "has_description", "suspected_reopened_flag"]],
            on="issue_key",
            validate="one_to_one",
        )
        .merge(prior_ass, on="issue_key", validate="one_to_one")
    )
    assert len(val_df) == 231, f"Expected 231 validation rows, got {len(val_df)}"
    np.testing.assert_allclose(val_df["M4"], val_df["M4_q50"], atol=1e-8)

    val_df["err_M4"] = val_df["M4"] - val_df["actual_days"]
    val_df["abs_err_M4"] = val_df["err_M4"].abs()
    val_df["err_Ridge"] = val_df["Ridge"] - val_df["actual_days"]
    val_df["err_E0"] = val_df["E0"] - val_df["actual_days"]
    val_df["risk_tier"] = pd.cut(
        val_df["risk_M4-Platt"], [-1.0, 0.10, 0.25, 2.0], labels=["Low (<10%)", "Medium (10-25%)", "High (>=25%)"], right=False
    ).astype(str)
    val_df["risk_M4_Platt_pct"] = val_df["risk_M4-Platt"] * 100.0
    val_df["duration_group"] = pd.cut(
        val_df["actual_days"],
        [-1.0, 2.0, 10.0, 20.0, np.inf],
        labels=["Short (<=2d)", "Medium (>2-10d)", "Long (>10-20d)", "Extreme (>20d)"],
    ).astype(str)
    val_df["title_words"] = val_df["title"].fillna("").astype(str).str.split().str.len()
    val_df["desc_words"] = val_df["Description"].fillna("").astype(str).str.split().str.len()

    cohorts = {"mature": val_df["mature"].to_numpy(), "observed": np.ones(len(val_df), dtype=bool)}

    # Table 1: Point predictions (E0, Ridge, M4)
    point_rows = []
    for cname, mask in cohorts.items():
        sub = val_df.loc[mask]
        for m in ("E0", "Ridge", "M4"):
            point_rows.append(
                dict(
                    cohort=cname,
                    model=m,
                    cv_mae=float(cv1.loc[m, "cv_mae"]),
                    cv_wins_vs_E0=int(cv1.loc[m, "wins_vs_E0"]),
                    **_point_metrics(sub["actual_days"], sub[m]),
                )
            )
    point_df = pd.DataFrame(point_rows)

    # Table 2: Prediction intervals (HistQuantile, M4-Mixture, M4-Mixture+Cal)
    interval_df = val5_q.loc[val5_q["model"].isin(["HistQuantile", "M4-Mixture", "M4-Mixture+Cal"])].copy()
    interval_df["cv_pinball_upper"] = interval_df["model"].map(cv5_q["pinball_upper"])
    interval_df["cv_wins_vs_base"] = interval_df["model"].map(cv5_q["wins_vs_base"]).astype(int)

    # Table 3: Long-task (>10d) risk classification
    risk_rows = []
    for cname, mask in cohorts.items():
        sub = val_df.loc[mask]
        y_long = (sub["actual_days"] > 10.0).astype(int).to_numpy()
        risk_rows.append(_risk_classification_row(cname, "Prior (Baseline)", y_long, np.zeros(len(sub), dtype=int), sub["risk_Prior"]))
        risk_rows.append(_risk_classification_row(cname, "M4-Raw (>=10%)", y_long, (sub["risk_M4-Raw"] >= 0.10).astype(int), sub["risk_M4-Raw"]))
        risk_rows.append(_risk_classification_row(cname, "M4-Platt (>=10% Med+High)", y_long, (sub["risk_M4-Platt"] >= 0.10).astype(int), sub["risk_M4-Platt"]))
        risk_rows.append(_risk_classification_row(cname, "M4-Platt (>=25% High)", y_long, (sub["risk_M4-Platt"] >= 0.25).astype(int), sub["risk_M4-Platt"]))
        risk_rows.append(_risk_classification_row(cname, "Exp4 BalancedLR (>=0.30)", y_long, sub["exp4_warning_flag"].astype(int), sub["Warning_long"]))
    risk_df = pd.DataFrame(risk_rows)

    # Error analysis tables
    detail_cols = [
        "issue_key",
        "actual_days",
        "M4",
        "err_M4",
        "abs_err_M4",
        "M4-Mixture+Cal_q80",
        "M4-Mixture+Cal_q90",
        "risk_M4-Platt",
        "risk_tier",
        "task_type",
        "priority",
        "project",
        "description_state",
        "has_history",
        "prior_assignee_count",
        "prior_assignee_median_days",
        "days_created_to_prediction",
        "title_words",
        "desc_words",
        "title",
    ]
    top10_err = val_df.sort_values("abs_err_M4", ascending=False).head(10)[detail_cols]
    top10_under = val_df.sort_values("err_M4", ascending=True).head(10)[detail_cols]
    top10_over = val_df.sort_values("err_M4", ascending=False).head(10)[detail_cols]
    all_long = val_df.loc[val_df["actual_days"] > 10.0].sort_values("actual_days", ascending=False)[detail_cols]
    ext_20 = val_df.loc[val_df["actual_days"] > 20.0].sort_values("actual_days", ascending=False)[detail_cols]
    missed_low = val_df.loc[(val_df["actual_days"] > 10.0) & val_df["risk_tier"].eq("Low (<10%)")].sort_values("actual_days", ascending=False)[detail_cols]

    # Save tables
    point_df.to_csv(out_dir / "table_point_models.csv", index=False)
    interval_df.to_csv(out_dir / "table_interval_models.csv", index=False)
    risk_df.to_csv(out_dir / "table_risk_models.csv", index=False)
    top10_err.to_csv(out_dir / "top10_largest_errors.csv", index=False)
    top10_under.to_csv(out_dir / "top10_underestimations.csv", index=False)
    top10_over.to_csv(out_dir / "top10_overestimations.csv", index=False)
    all_long.to_csv(out_dir / "all_long_tasks_gt10d.csv", index=False)
    ext_20.to_csv(out_dir / "extreme_tasks_gt20d.csv", index=False)
    missed_low.to_csv(out_dir / "missed_low_risk_long_tasks.csv", index=False)
    val_df[detail_cols + ["E0", "Ridge", "mature", "duration_group"]].to_csv(out_dir / "validation_full_analysis.csv", index=False)

    _make_charts(out_dir, point_df, interval_df, risk_df, val_df, groups5, tiers5)

    meta = {
        "dataset": source_path.name,
        "dataset_sha256": sha256(source_path.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "counts": {"total": len(rows), "train": len(train), "val_mature": len(mature), "val_observed": len(observed)},
        "n_long_gt10": int(len(all_long)),
        "n_extreme_gt20": int(len(ext_20)),
        "n_missed_low_risk_long": int(len(missed_low)),
    }
    (out_dir / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "point": point_df,
        "interval": interval_df,
        "risk": risk_df,
        "top10_err": top10_err,
        "top10_under": top10_under,
        "top10_over": top10_over,
        "all_long": all_long,
        "ext_20": ext_20,
        "missed_low": missed_low,
        "val_df": val_df,
        "meta": meta,
    }


if __name__ == "__main__":
    res = run_final_analysis()
    print("=== Point Models (231 observed) ===")
    print(res["point"].loc[res["point"]["cohort"].eq("observed")][["model", "cv_mae", "mae", "rmse", "r2", "bias", "under_pct"]].to_string(index=False))
    print("\n=== Interval Models (231 observed) ===")
    print(res["interval"].loc[res["interval"]["cohort"].eq("observed")][["model", "pinball_upper", "cov_80", "cov_90", "mean_q80", "mean_q90", "width_int80", "winkler_80"]].to_string(index=False))
    print("\n=== Risk Models (231 observed) ===")
    print(res["risk"].loc[res["risk"]["cohort"].eq("observed")][["model", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "low_risk_safety_rate", "brier", "pr_auc"]].to_string(index=False))
    print("\n=== 3 Missed Low-Risk Long Tasks ===")
    print(res["missed_low"][["issue_key", "actual_days", "M4", "M4-Mixture+Cal_q80", "M4-Mixture+Cal_q90", "risk_M4-Platt", "prior_assignee_count", "prior_assignee_median_days", "description_state"]].to_string(index=False))
    print("\n=== 4 Extreme Tasks (>20d) ===")
    print(res["ext_20"][["issue_key", "actual_days", "M4", "M4-Mixture+Cal_q80", "M4-Mixture+Cal_q90", "risk_M4-Platt", "risk_tier", "prior_assignee_count", "prior_assignee_median_days", "description_state"]].to_string(index=False))
