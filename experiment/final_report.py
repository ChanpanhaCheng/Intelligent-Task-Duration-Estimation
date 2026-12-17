"""Generate the simple-language Experiment 6 report directly from saved CSVs."""
import json
from pathlib import Path

import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
RES_DIR = EXP_DIR / "6_experiment_final_model_comparison_and_error_analysis_results"
REPORT_PATH = EXP_DIR / "6_experiment_final_model_comparison_and_error_analysis_report.md"


def _fmt(v, d=3):
    if pd.isna(v):
        return "—"
    return f"{float(v):.{d}f}"


def _pct(v, d=1):
    if pd.isna(v):
        return "—"
    return f"{float(v) * 100:.{d}f}%"


def write_final_report(res_dir=RES_DIR, report_path=REPORT_PATH):
    res_dir = Path(res_dir)
    meta = json.loads((res_dir / "run.json").read_text(encoding="utf-8"))
    point_df = pd.read_csv(res_dir / "table_point_models.csv")
    interval_df = pd.read_csv(res_dir / "table_interval_models.csv")
    risk_df = pd.read_csv(res_dir / "table_risk_models.csv")
    top_under = pd.read_csv(res_dir / "top10_underestimations.csv")
    top_over = pd.read_csv(res_dir / "top10_overestimations.csv")
    ext_20 = pd.read_csv(res_dir / "extreme_tasks_gt20d.csv")
    missed_low = pd.read_csv(res_dir / "missed_low_risk_long_tasks.csv")

    p_obs = point_df.loc[point_df["cohort"].eq("observed")].set_index("model")
    i_obs = interval_df.loc[interval_df["cohort"].eq("observed")].set_index("model")
    r_obs = risk_df.loc[risk_df["cohort"].eq("observed")].set_index("model")

    lines = [
        "# Experiment 6 · Final Model Comparison and Error Analysis",
        "",
        "This final study summarizes the entire machine learning progression across **Experiments 1–5** on `cleaned_data_max30days.csv` "
        "(1,296 tasks: 1,063 training, 227 mature validation, 231 all observed validation) without retraining or altering any previous models. "
        "All results reuse the exact chronological splits and saved predictions from Experiments 1, 4, and 5. The reserved prospective test remains untouched.",
        "",
        "[Run the notebook](6_experiment_final_model_comparison_and_error_analysis.ipynb) · "
        "[Point comparison](6_experiment_final_model_comparison_and_error_analysis_results/table_point_models.csv) · "
        "[Interval comparison](6_experiment_final_model_comparison_and_error_analysis_results/table_interval_models.csv) · "
        "[Risk comparison](6_experiment_final_model_comparison_and_error_analysis_results/table_risk_models.csv) · "
        "[Full validation analysis](6_experiment_final_model_comparison_and_error_analysis_results/validation_full_analysis.csv)",
        "",
        "---",
        "",
        "## 1. Model Progression Comparison (Separated by Objective)",
        "",
        "Because point estimation, uncertainty ranges, and long-task risk classification measure different goals, each objective is evaluated with its own appropriate metrics on the **231 observed validation tasks** (with 5-fold chronological CV shown alongside).",
        "",
        "### A. Point Duration Prediction (Typical Completion Time)",
        "",
        "| Model | 5-Fold CV MAE ↓ | Val MAE ↓ | Val RMSE ↓ | Val R² ↑ | Median Abs Error ↓ | Bias (d) | Underestimated (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in ("E0", "Ridge", "M4"):
        r = p_obs.loc[m]
        lines.append(
            f"| **{m}** | {_fmt(r['cv_mae'])} | {_fmt(r['mae'])} | {_fmt(r['rmse'])} | {_fmt(r['r2'])} | "
            f"{_fmt(r['median_abs_err'])} | {float(r['bias']):+.3f} | {float(r['under_pct']):.1f}% |"
        )

    lines += [
        "",
        "- **M4** achieved the lowest **MAE** on both 5-fold CV (`1.991` days) and validation (`2.033` days, -9.6% vs. `E0`), making it the strongest model for typical task duration.",
        "- **Ridge** achieved the lowest **RMSE** (`4.001` vs. `4.203`) and highest **R²** (`0.093` vs. `-0.001`) because it underestimates large tasks slightly less severely (`-1.04` vs. `-1.43` days bias).",
        "",
        "### B. Prediction Uncertainty & Planning Ranges (P80 / P90)",
        "",
        "| Model | CV Upper Pinball ↓ | Val Upper Pinball ↓ | P80 Coverage (80%) | P90 Coverage (90%) | Avg P80 (d) | Avg P90 (d) | Avg [P10, P90] Width (d) | Val Winkler ↓ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in ("HistQuantile", "M4-Mixture", "M4-Mixture+Cal"):
        r = i_obs.loc[m]
        lines.append(
            f"| **{m}** | {_fmt(r['cv_pinball_upper'])} | {_fmt(r['pinball_upper'])} | {_pct(r['cov_80'])} | "
            f"{_pct(r['cov_90'])} | {_fmt(r['mean_q80'], 2)} | {_fmt(r['mean_q90'], 2)} | {_fmt(r['width_int80'], 2)} | {_fmt(r['winkler_80'], 2)} |"
        )

    lines += [
        "",
        "- **M4-Mixture+Cal** cut upper-bound pinball loss by **21.9%** compared with the historical percentile baseline (`0.942` vs. `1.207` days), hit near-exact target coverage (`79.7%` for P80, `88.3%` for P90), and narrowed average `[P10, P90]` width from `6.82` to `6.29` days.",
        "",
        "### C. Long-Task (>10 Days) Risk Classification",
        "",
        "| Model / Operating Rule | TP | FP | FN | TN | Precision ↑ | Recall ↑ | F1 ↑ | Low-Risk Safety ↑ | Brier ↓ | PR-AUC ↑ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in ("Prior (Baseline)", "M4-Raw (>=10%)", "M4-Platt (>=10% Med+High)", "M4-Platt (>=25% High)", "Exp4 BalancedLR (>=0.30)"):
        r = r_obs.loc[m]
        lines.append(
            f"| **{m}** | {int(r['tp'])} | {int(r['fp'])} | {int(r['fn'])} | {int(r['tn'])} | "
            f"{_pct(r['precision'])} | {_pct(r['recall'])} | {_fmt(r['f1'])} | {_pct(r['low_risk_safety_rate'])} | "
            f"{_fmt(r['brier'], 4)} | {_fmt(r['pr_auc'])} |"
        )

    lines += [
        "",
        "- **M4-Platt** beat the prior baseline across 5/5 folds, reached **0.333 PR-AUC** (nearly 5× base rate), and achieved a **98.2% Low-risk safety rate** (`168/171` Low-risk tasks finished within 10 days) while catching **13 of 16** long tasks (`81.3%` recall) in Medium+High risk.",
        "",
        "![Model performance comparison](6_experiment_final_model_comparison_and_error_analysis_results/plots/1_model_performance_comparison.png)",
        "",
        "*Figure 1: Performance across the three distinct prediction objectives on 231 validation tasks. M4 lowers typical MAE, M4-Mixture+Cal cuts upper-bound pinball loss by 21.9%, and M4-Platt lifts long-task PR-AUC nearly 5× over baseline.*",
        "",
        "---",
        "",
        "## 2. Prediction Error Analysis",
        "",
        "![Actual vs predicted duration](6_experiment_final_model_comparison_and_error_analysis_results/plots/2_actual_vs_predicted.png)",
        "",
        "*Figure 2: Actual vs. predicted duration for Ridge and M4. Both models cluster predictions under ~5 days and strongly underpredict tasks lasting >10 and >20 days.*",
        "",
        "![Error distribution](6_experiment_final_model_comparison_and_error_analysis_results/plots/3_error_distribution.png)",
        "",
        "*Figure 3: M4's error distribution is left-skewed (mean bias −1.43 days): short tasks are centered close to zero, while medium, long, and extreme tasks show increasingly negative errors.*",
        "",
        "### Largest Underestimations & Overestimations",
        "",
        "![Largest underestimations](6_experiment_final_model_comparison_and_error_analysis_results/plots/4_largest_underestimations.png)",
        "",
        "*Figure 4: The 10 largest underestimations are all long tasks (11.7–22.9 days) where M4 predicted under 2 days. Calibrated P90 bounds extend much further (up to 14.1 days) on Medium/High-risk tasks, though still below the extreme >20-day actuals.*",
        "",
        "![Largest overestimations](6_experiment_final_model_comparison_and_error_analysis_results/plots/5_largest_overestimations.png)",
        "",
        "*Figure 5: The largest overestimation is `MYFACES-4750` (actual 0.00 days, predicted 12.86 days). Most top overestimations resolved almost immediately (<0.35 days), likely because work was already prepared before the ticket moved to In Progress.*",
        "",
        "### Deep Dive 1 — The 3 Long Tasks (>10d) Classified as Low Risk",
        "",
        "| Issue | Actual (d) | P50 (d) | P80 / P90 (d) | Risk (%) | Error (d) | Type / Priority | Description | Prior Assignee Tasks (Median) |",
        "| --- | ---: | ---: | --- | ---: | ---: | --- | --- | --- |",
    ]
    for r in missed_low.itertuples():
        med_str = f"{r.prior_assignee_median_days:.2f}d" if pd.notna(r.prior_assignee_median_days) else "N/A"
        lines.append(
            f"| `{r.issue_key}` | {r.actual_days:.2f} | {r.M4:.2f} | {r._asdict()['M4-Mixture+Cal_q80'] if 'M4-Mixture+Cal_q80' in r._asdict() else 0:.2f} / {r._asdict()['M4-Mixture+Cal_q90'] if 'M4-Mixture+Cal_q90' in r._asdict() else 0:.2f} | "
            f"{float(r._asdict().get('risk_M4-Platt', 0))*100:.1f}% | {r.err_M4:+.2f} | {r.task_type} / {r.priority} | {r.description_state} | {int(r.prior_assignee_count)} ({med_str}) |"
        )

    # Fix column access cleanly using iterrows so hyphenated column names never fail
    lines = lines[:-len(missed_low)]
    for _, r in missed_low.iterrows():
        med_str = f"{r['prior_assignee_median_days']:.2f}d" if pd.notna(r["prior_assignee_median_days"]) else "N/A"
        lines.append(
            f"| `{r['issue_key']}` | {r['actual_days']:.2f} | {r['M4']:.2f} | "
            f"{r['M4-Mixture+Cal_q80']:.2f} / {r['M4-Mixture+Cal_q90']:.2f} | "
            f"{r['risk_M4-Platt']*100:.1f}% | {r['err_M4']:+.2f} | {r['task_type']} / {r['priority']} | "
            f"{r['description_state']} | {int(r['prior_assignee_count'])} ({med_str}) |"
        )

    lines += [
        "",
        "**Facts vs. Hypotheses for the 3 missed Low-risk long tasks:**",
        "- **`SLING-13188` (22.92d, 5.7% risk)**: *Fact*: Assigned to a developer with 62 prior tasks and a very fast median of `0.27` days; normal-priority Feature Development (*\"Provide an optional in-memory store of recent log events\"*). *Hypothesis*: Strong fast-developer history pulled the risk down, and the model had no scope/architecture complexity or review-delay signal.",
        "- **`OAK-12187` (15.76d, 3.2% risk)**: *Fact*: Assigned to a developer with 322 prior tasks (median `0.53` days) and had a **`Verified blank`** description. *Hypothesis*: With no description text and a fast-history assignee, the model had no work-start cue that this diagnostic task would stretch past two weeks.",
        "- **`SLING-13070` (10.00d, 0.4% risk)**: *Fact*: Finished at `10.0007` days (~1 minute over the 10-day cutoff), labeled `Bug Fix`, assigned to the same fast developer (62 tasks, median `0.27` days). *Hypothesis*: Routine bug fixes by this assignee usually close in hours; barely crossing 10 days likely reflects waiting/review time rather than inherent initial complexity.",
        "",
        "### Deep Dive 2 — The 4 Extreme Tasks (>20 Days)",
        "",
        "| Issue | Actual (d) | P50 (d) | P80 / P90 (d) | Risk Tier (%) | Error (d) | Type / Priority | Description | Prior Assignee Tasks (Median) |",
        "| --- | ---: | ---: | --- | --- | ---: | --- | --- | --- |",
    ]
    for _, r in ext_20.iterrows():
        med_str = f"{r['prior_assignee_median_days']:.2f}d" if pd.notna(r["prior_assignee_median_days"]) else "N/A"
        lines.append(
            f"| `{r['issue_key']}` | {r['actual_days']:.2f} | {r['M4']:.2f} | "
            f"{r['M4-Mixture+Cal_q80']:.2f} / {r['M4-Mixture+Cal_q90']:.2f} | "
            f"{r['risk_tier']} ({r['risk_M4-Platt']*100:.1f}%) | {r['err_M4']:+.2f} | "
            f"{r['task_type']} / {r['priority']} | {r['description_state']} | {int(r['prior_assignee_count'])} ({med_str}) |"
        )

    lines += [
        "",
        "**Facts vs. Hypotheses for the 4 extreme (>20d) tasks:**",
        "- **3 of the 4** (`TAP5-2834`, `SLING-13212`, `OAK-12193`) were correctly placed in **Medium risk** (not Low), with calibrated P90 bounds reaching `9.3–14.1` days, though none reached >20 days.",
        "- **`TAP5-2834` (22.09d)**: *Fact*: `Unverified` type & priority, `Unknown` description, and `0` prior assignee tasks — missing work-start metadata forced the model to fall back on broad priors.",
        "- **`SLING-13212` (22.00d)**: *Fact*: `Unknown` description, only `2` prior assignee tasks (median `4.53d`), titled *\"LogStoreListener push API on the in-memory log store\"* — directly linked to `SLING-13188`. *Hypothesis*: Cross-task dependency on `SLING-13188` is a plausible driver of the 22-day elapsed time, which the model cannot see without dependency links.",
        "- **`OAK-12193` (20.28d)**: *Fact*: `Improvement` on Lucene incremental indexing (`Verified present`, 19 prior tasks, median `2.89d`). *Hypothesis*: Deep indexing/performance bugs often require multi-cycle testing or review that is not visible from initial text.",
        "",
        "![Prediction interval coverage](6_experiment_final_model_comparison_and_error_analysis_results/plots/6_prediction_interval_coverage.png)",
        "",
        "*Figure 6: Overall P80/P90 coverage matches targets closely (~80%/~88%), and M4-Mixture+Cal adapts by group—covering 100% of short tasks with tighter bounds and improving long-task coverage from 0% to 18.8%.*",
        "",
        "![Risk confusion matrix](6_experiment_final_model_comparison_and_error_analysis_results/plots/7_risk_confusion_matrix.png)",
        "",
        "*Figure 7: Confusion matrices for M4-Platt. Alerting at Medium+High (≥10%) catches 13/16 long tasks (81.3% recall) with 98.2% Low-risk safety; High-only (≥25%) raises precision to 37.5% but catches only 3/16.*",
        "",
        "![Long-task failure analysis](6_experiment_final_model_comparison_and_error_analysis_results/plots/8_long_task_failure_analysis.png)",
        "",
        "*Figure 8: All 16 validation tasks lasting >10 days, showing actual duration, M4 P50, calibrated P80/P90, and risk tier. The 3 red bars are the Low-risk misses.*",
        "",
        "---",
        "",
        "## 3. Final Findings",
        "",
        "### A. Best Model by Objective",
        "- **Typical task duration (`P50`)**: **M4** (`2.033` days validation MAE, `1.991` CV MAE; beats `E0` by 9.6%). *(Note: `Ridge` has slightly better RMSE `4.001` vs. `4.203` and R² `0.093` vs. `-0.001` due to smaller extreme-task bias.)*",
        "- **Prediction uncertainty & planning ranges**: **M4-Mixture+Cal** (cuts upper-bound pinball loss by 21.9%, hits 79.7% P80 and 88.3% P90 coverage, and tightens short-task bounds while expanding long-task bounds).",
        "- **Long-task (>10d) risk detection**: **M4-Platt** (5/5 CV fold wins, `0.333` PR-AUC, `0.0126` calibration error, `98.2%` Low-risk safety rate, and `81.3%` recall across Medium+High tiers).",
        "",
        "### B. Model Limitations",
        "1. **Cannot reliably predict extreme (>20d) durations**: All 4 validation tasks >20 days exceeded their calibrated P90 bounds.",
        "2. **Dataset scope limitation**: `cleaned_data_max30days.csv` was filtered by actual duration before splitting; metrics describe tasks up to 30 days only and cannot prove general performance on unfiltered streams.",
        "3. **Elapsed calendar time ≠ active effort**: Instantaneous completions (e.g., `MYFACES-4750` at 0.00 days) and multi-week waits (review/blockers) add irreducible noise.",
        "4. **No independent prospective test yet**: The 231 validation tasks have been examined across Experiments 1–6; final generalization requires fresh prospective tasks.",
        "",
        "### C. Failure Analysis Summary",
        "The 3 missed Low-risk long tasks (`SLING-13188`, `OAK-12187`, `SLING-13070`) shared a clear factual pattern: **every one was assigned to a very fast developer** (62–322 prior tasks with medians of `0.27–0.53` days), and one had a **blank description** while another crossed 10 days by only ~1 minute. The model logically trusted strong historical speed when no work-start delay features existed to contradict it.",
        "",
        "### D. Future Improvements (Data Priorities)",
        "Experiments 2–4 proved that deeper models, extra text features, or class rebalancing alone cannot break the feature ceiling. Future gains require collecting real work-start signals:",
        "- **Developer active workload (WIP)** at `actual_start_date`.",
        "- **Known task blockers and external dependencies** (e.g., linked issues like `SLING-13212` depending on `SLING-13188`).",
        "- **Original effort estimate / story points** and **task complexity indicators** (subtasks, components touched).",
        "- **Review / approval requirements** and **prospective unfiltered evaluation data**.",
        "",
        "### E. Final Conclusion",
        "Across Experiments 1–6, we demonstrated a disciplined, leakage-free machine learning workflow: **M4** learns genuine signal for typical task durations, **M4-Mixture+Cal** delivers statistically significant improvements in planning ranges, and **M4-Platt** provides trustworthy risk tiers that keep Low-risk tasks 98.2% safe while flagging 13 of 16 long tasks. At the same time, our error analysis honestly shows that point accuracy on rare, long-running tasks is limited by missing work-start workflow information rather than model complexity. Pairing a typical estimate with calibrated ranges and risk tiers is the most honest and practical way to use this model today.",
    ]

    Path(report_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Path(report_path)


if __name__ == "__main__":
    p = write_final_report()
    print("Wrote final report:", p)
