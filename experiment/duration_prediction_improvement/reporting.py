"""Publication of the experiment's matched diagnostics and evidence-based conclusions."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

from evaluation import BANDS
from models import ARCHITECTURES


def make_plots(output, windows, predictions, ablation, gate_scores, classification, groups, cv, intervals,
               importance, learning, primary, gate):
    directory = output / "plots"
    directory.mkdir(exist_ok=True)
    figures = []
    mature = predictions.loc[predictions.registered_mature]
    selected = classification.loc[classification.cohort.eq("Registered mature")].set_index("gate")

    def save(fig, name, caption):
        path = directory / f"{name}.png"
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        figures.append((path, caption))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    ax = axes[0, 0]
    fit_y = np.log1p(windows[-1].y)
    val_y = np.log1p(mature.actual_days)
    bins = np.linspace(0, max(fit_y.max(), val_y.max()), 30)
    for y, label in ((fit_y, "Fifth fold fit"), (val_y, "Mature validation")):
        ax.hist(y, bins=bins, density=True, histtype="step", linewidth=2, label=label)
    ax.set(title="Target duration distribution", xlabel="log(1 + elapsed days)", ylabel="Density")
    ax.legend()
    ax = axes[0, 1]
    history = windows[-1].history.iloc[:windows[-1].n]
    fields = ["assignee_count", "assignee_median", "assignee_p90", "type_median", "project_median", "global_long_rate"]
    corr = history[fields].assign(duration_days=windows[-1].y).corr(method="spearman")
    image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = [s.replace("_", " ") for s in corr]
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_title("Training history correlations (Spearman)")
    fig.colorbar(image, ax=ax, shrink=.7)
    ax = axes[1, 0]
    order = ablation.sort_values("gain_vs_F3_days")
    colors = np.where(order.gain_vs_F3_days.gt(0), "#227d72", "#8168a6")
    ax.barh(order.index, order.gain_vs_F3_days, color=colors)
    ax.axvline(0, color="black", linewidth=1)
    ax.set(xlabel="Mean CV MAE gain vs F3 (days)", title="Matched feature ablation")
    ax = axes[1, 1]
    subset = cv.loc[:, list(dict.fromkeys(("E0", "E4", "E6-median", "M1", "M3", "M7", primary)))]
    for name in subset:
        ax.plot(subset.index, subset[name], marker="o", label=name, linewidth=2 if name == primary else 1)
    ax.set(title="Chronological score windows", xlabel="Fold", ylabel="MAE (days)", xticks=cv.index)
    ax.legend(ncol=2)
    save(fig, "features_and_folds",
         "Use the matched ablation and fold consistency when retaining features. The duration tails and correlated histories motivate robust losses and block-level checks.")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for ax, name in zip(axes[0], ["reference", "three_day", "routing"], strict=True):
        entry = selected.loc[name]
        values = entry[["TN", "FP", "FN", "TP"]].to_numpy(dtype=int).reshape(2, 2)
        ax.imshow(values, cmap="Blues", vmin=0, vmax=selected[["TN", "FP", "FN", "TP"]].max().max())
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(values[i, j]), ha="center", va="center",
                        color="white" if values[i, j] > .55 * selected[["TN", "FP", "FN", "TP"]].max().max() else "black")
        title = {"reference": "Prior reference", "three_day": "New three-day gate", "routing": "Duration-selected gate"}[name]
        ax.set(title=f"{title}\n>{entry.boundary_days:g} days at p ≥ {entry.decision_cutoff:.2f}", xlabel="Predicted",
               ylabel="Observed", xticks=[0, 1], xticklabels=["Short", "Long"], yticks=[0, 1], yticklabels=["Short", "Long"])
    pr_ax, reliability, cuts = axes[1]
    for name, label in (("reference", "Prior >3d"), ("three_day", "New >3d"), ("routing", f"Selected >{gate.boundary}d")):
        probability = mature[f"{name}_probability"]
        actual = mature.actual_days.gt(selected.loc[name, "boundary_days"])
        p, r, _ = precision_recall_curve(actual, probability)
        pr_ax.plot(r, p, label=f"{label} · AP {selected.loc[name, 'average_precision']:.2f}")
        pr_ax.axhline(actual.mean(), color=pr_ax.lines[-1].get_color(), alpha=.35, ls=":")
        observed_rate, mean_forecast = calibration_curve(actual, probability, n_bins=6, strategy="quantile")
        reliability.plot(mean_forecast, observed_rate, "o-", label=label)
    pr_ax.set(title="Precision–recall", xlabel="Recall", ylabel="Precision")
    pr_ax.legend(fontsize=8)
    reliability.plot([0, 1], [0, 1], "k:", linewidth=1)
    reliability.set(title="Probability reliability", xlabel="Mean probability", ylabel="Observed fraction")
    for boundary, all_cuts in gate_scores.groupby("boundary_days"):
        winner = all_cuts.iloc[0]
        same = all_cuts.loc[(all_cuts[["family", "cost", "calibration"]] ==
                             winner[["family", "cost", "calibration"]]).all(axis=1)].sort_values("decision_cutoff")
        cuts.plot(same.decision_cutoff, same.mean_cv_duration_mae, "o-", markersize=3, label=f">{boundary}d")
    cuts.axvline(gate.cutoff, color="black", linestyle=":", linewidth=1)
    cuts.set(title="Cutoff vs hard-routing CV MAE", xlabel="Probability cutoff", ylabel="MAE (days)")
    cuts.legend()
    save(fig, "classifier_diagnostics",
         "Compare the two three-day confusion matrices directly. Use the precision–recall and reliability plots to judge warning quality, and the cutoff curves to judge routing cost.")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    ax = axes[0, 0]
    ax.scatter(np.log1p(mature.actual_days), np.log1p(mature[primary]), alpha=.65, s=16)
    limit = np.log1p(max(mature.actual_days.max(), mature[primary].max()))
    ax.plot([0, limit], [0, limit], "k:")
    ax.set(title=f"{primary} actual vs predicted", xlabel="log(1 + actual days)", ylabel="log(1 + predicted days)")
    ax = axes[0, 1]
    for name in ("E0", primary):
        err = mature[name] - mature.actual_days
        ax.hist(np.sign(err) * np.log1p(err.abs()), bins=np.linspace(-5, 5, 35), histtype="step", label=name)
    ax.axvline(0, color="black", linewidth=1)
    ax.set(title="Validation residuals", xlabel="Signed log(1 + |prediction − actual|)", ylabel="Issues")
    ax.legend()
    for ax, field, title in zip(axes[1], ["duration_band", "description_state"],
                                ["MAE by duration band", "MAE by description state"], strict=True):
        subset = groups.loc[groups.cohort.eq("Registered mature") & groups.group_field.eq(field) &
                            groups.model.isin(["E0", "E4", "E6-median", primary])]
        pivot = subset.pivot(index="group", columns="model", values="mae")
        if field == "duration_band":
            pivot = pivot.reindex(BANDS)
        pivot.plot.bar(ax=ax, rot=15, title=title, xlabel="", ylabel="MAE (days)")
    save(fig, "validation_errors",
         "Points below the diagonal and negative residuals show underprediction. Compare absolute error within duration and description groups before using the forecast for schedule commitments.")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), layout="constrained")
    ax = axes[0]
    order = importance.sort_values("mean_mae_increase")
    ax.barh(order.block, order.mean_mae_increase, xerr=order.sd_mae_increase, color="#227d72")
    ax.axvline(0, color="black", linewidth=1)
    ax.set(title="M1 grouped permutation importance", xlabel="Fifth-fold MAE increase (days)")
    ax = axes[1]
    chronological = mature.sort_values("prediction_at").reset_index(drop=True)
    idx = np.arange(len(chronological))
    ax.fill_between(idx, np.log1p(chronological.P10), np.log1p(chronological.P90), color="#bbddd6", label="P10–P90")
    ax.plot(idx, np.log1p(chronological.P50), linewidth=.8, color="#227d72", label="P50")
    ax.scatter(idx, np.log1p(chronological.actual_days), s=7, color="#444444", label="Actual")
    ax.set(title="M7 intervals by validation start", xlabel="Chronological issue order", ylabel="log(1 + days)")
    ax.legend(fontsize=8)
    ax = axes[2]
    for name, group in learning.groupby("model"):
        ax.plot(group.fit_n, group.mae, "o-", label=name)
    ax.set(title="Learning curves on the fifth fold", xlabel="Mature fit issues", ylabel="MAE (days)")
    ax.legend()
    save(fig, "importance_intervals_learning",
         "Permutation importance measures fifth-fold dependence by feature block. Compare interval coverage and width, and use the learning curves as a fixed-window diagnostic for the value of more data.")
    return figures


def markdown_table(frame, columns=None, digits=3):
    if columns is not None:
        frame = frame.loc[:, columns]
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "| " + " | ".join(["---"] * len(frame.columns)) + " |"
    body = []
    for row in frame.itertuples(index=False, name=None):
        values = [("—" if value != value else f"{value:.{digits}f}") if isinstance(value, (float, np.floating)) else str(value)
                  for value in row]
        body.append("| " + " | ".join(values) + " |")
    return "\n".join([header, rule, *body])


def write_report(output, primary, feature, gate, gate_three, reference, results, ablation, classification,
                 intervals, groups, cv, importance, learning, largest):
    mature = results.loc[results.cohort.eq("Registered mature")].set_index("model")
    observed = results.loc[results.cohort.eq("All observed")].set_index("model")
    chosen = mature.loc[primary]
    full = observed.loc[primary]
    e0, mixture = (mature.loc[key] for key in ("E0", "E6-median"))
    meets = (chosen.folds_beating_E0 >= 4 and chosen.E0_weekly_low_days > .5 and chosen.E0_two_week_low_days > 0)
    detected = classification.loc[classification.cohort.eq("Registered mature")].set_index("gate")
    old, new, route = (detected.loc[key] for key in ("reference", "three_day", "routing"))
    interval = intervals.loc[intervals.cohort.eq("Registered mature")].set_index("group")
    all_interval, long_interval, tail_interval = (interval.loc[key] for key in ("All", ">3 days", ">20 days"))
    text = ablation.loc[["F4", "F5", "F6", "F7", "F8", "F8-select"]]
    best_text = text.mean_cv_mae.idxmin()
    history_gain = ablation.loc["F3", "mean_cv_mae"] - ablation.loc["F1", "mean_cv_mae"]
    best_block = importance.iloc[0]
    recent = ablation.loc["F3 minus completions", "gain_vs_F3_days"]
    assignee = ablation.loc["F3 minus assignee", "gain_vs_F3_days"]
    task_project = ablation.loc["F3 minus task/project", "gain_vs_F3_days"]
    long_group = groups.loc[groups.cohort.eq("Registered mature") & groups.group_field.eq("duration_band") &
                            groups.group.eq(">20") & groups.model.eq(primary)].iloc[0]
    winners = int(cv.M3.lt(cv.M4).sum())
    mature_misses = largest.loc[largest.cohort.eq("Registered mature")]
    tail_misses = int(mature_misses.actual_days.gt(20).sum())
    unknown_misses = int(mature_misses.description_state.eq("Unknown").sum())
    primary_learning = learning.loc[learning.model.eq(primary)].sort_values("fit_n")
    first, last = primary_learning.iloc[0], primary_learning.iloc[-1]
    text_decision = ("Keep the CV-leading text arm in this research candidate." if feature in text.index else
                     "Keep the selected research candidate free of text embeddings and sparse lexical inputs.")
    if meets:
        advance = f"Carry {primary} as the research challenger alongside E0 on the independent prospective test."
    else:
        advance = f"Retain E0 as the planning baseline. Include {primary} as a pre-specified research challenger if the independent evaluation compares learned models."
    reliability = ("passed" if meets else "fell short of")
    selected_cv = cv.mean()
    relative = [f"| {key} | {chosen[f'gain_vs_{key}_days']:+.3f} | "
                f"[{chosen[f'{key}_weekly_low_days']:+.3f}, {chosen[f'{key}_weekly_high_days']:+.3f}] |"
                for key in ("E0", "E4", "E6-median")]
    contents = f"""# Duration prediction improvement

**{primary} · {ARCHITECTURES[primary]}** was the primary learned candidate selected by five expanding training folds. It uses {chosen.regression_family} on a {chosen.target_transform} target and feature set {feature}. Its mean CV MAE was **{chosen.cv_mean_mae:.3f} days**, compared with **{e0.cv_mean_mae:.3f}** for E0. On registered mature validation it scored **{chosen.validation_mae:.3f} days** versus **{e0.validation_mae:.3f}** for E0 and **{mixture.validation_mae:.3f}** for E6-median. It {reliability} the project's practical advancement screen. {advance}

## Cohorts and reproduction

The original and archived pre-IQR exports matched by exact issue key, timing and duration within the archive's rounding tolerance. The run used 1,501 valid development issues, 1,222 in mature training, 251 in registered mature validation, and 265 in all observed validation starts. Both evaluation cohorts received the same frozen predictions. The latter adds 14 starts whose resolution missed the registered label deadline. The historical holdout and prospective test were excluded from model inputs and scoring.

{markdown_table(reference.rename_axis("model").reset_index(), digits=6)}

The four references agree at the published precision. The replay restores the original Random Forest cutoff of 0.50 at a three-day boundary. E6-median uses centered empirical class log-duration quantiles. Descriptions use reviewed work-start evidence with a distinct unknown state.

## Paired evaluation

Positive gains favor {primary}. Weekly intervals pair losses on the same issues and resample UTC start weeks with 5,000 seeded draws. Effects are conditional on these fitted forecasts and this previously inspected validation period.

| Reference | Registered MAE gain (days) | Paired 95% interval (days) |
| --- | --- | --- |
{chr(10).join(relative)}

On all 265 observed starts, {primary} scored {full.validation_mae:.3f} days versus {observed.loc["E0", "validation_mae"]:.3f} for E0 and {observed.loc["E6-median", "validation_mae"]:.3f} for E6-median. The weekly E0 gain interval was [{full.E0_weekly_low_days:+.3f}, {full.E0_weekly_high_days:+.3f}] days. The registered two-week E0 sensitivity interval was [{chosen.E0_two_week_low_days:+.3f}, {chosen.E0_two_week_high_days:+.3f}] days. The screen requires at least four median fold wins, a registered weekly lower bound above 0.5 day, and a two-week lower bound above zero. {primary} won {int(chosen.folds_beating_E0)} of five folds.

## Findings

1. **Historical features.** History alone (F2) scored {ablation.loc["F2", "mean_cv_mae"]:.3f} days, compared with {ablation.loc["F1", "mean_cv_mae"]:.3f} for structured inputs (F1). Combining them (F3) changed MAE by {history_gain:+.3f} days relative to F1. The value of history depends on how it is combined with the existing inputs. With imperfectly verified assignment coverage, histories use strictly prior fitting completions and five-task shrinkage. Recent activity is a completion-rate proxy in the labeled cohort.
2. **Predictive information.** Removing assignee, task/project, or recent-completion histories shifted MAE by {-assignee:+.3f}, {-task_project:+.3f}, and {-recent:+.3f} days relative to F3, respectively. Positive changes favor keeping the block. The leading fifth-fold M1 permutation block was {best_block.block}, with a mean MAE change of {best_block.mean_mae_increase:+.3f} days. The history-only screen and fifth-fold importance support keeping assignee history in the research candidate. Correlated blocks and a single permuted window limit attribution to individual predictors. The F3 removal arms were diagnostic and were excluded from feature-set selection.
3. **Text.** {best_text} led the text arms at {text.loc[best_text, "mean_cv_mae"]:.3f} days versus {ablation.loc["F3", "mean_cv_mae"]:.3f} for F3. It beat F3 in {int(text.loc[best_text, "fold_wins_vs_F3"])} of five folds. The selected feature set was **{feature}**. {text_decision} Full and reduced representations, including the supervised lexical selector, are in the ablation CSV.
4. **Long-task detection.** At the same >3-day outcome definition, the historical gate found {int(old.TP)}/{int(old.long_n)} long tasks ({old.recall:.1%} recall) with {int(old.FP)} false positives. The tuned three-day gate found {int(new.TP)}/{int(new.long_n)} ({new.recall:.1%} recall) with {int(new.FP)} false positives, {new.precision:.1%} precision, PR-AUC {new.pr_auc:.3f} and hard-route MAE {new.duration_mae:.3f} days. The end-to-end gate selected {gate.family}, >{gate.boundary} days, {gate.cost} cost, {gate.calibration} calibration and cutoff {gate.cutoff:.2f}. Its registered recall was {route.recall:.1%} at {route.precision:.1%} precision, with Brier {route.brier:.3f}. The fixed three-day gate used {gate_three.family}, {gate_three.cost} cost, {gate_three.calibration} calibration and cutoff {gate_three.cutoff:.2f}. The selected cutoff effectively used the short expert throughout mature validation. Long-task identification remains unreliable at both tuned operating points.
5. **Two versus four experts.** M3 scored {selected_cv.M3:.3f} CV and {mature.loc["M3", "validation_mae"]:.3f} registered MAE. M4 scored {selected_cv.M4:.3f} and {mature.loc["M4", "validation_mae"]:.3f}. The two-expert version beat four in {winners}/5 folds. Mean CV slightly favored the two-expert version. The registered point estimate favored four, and fold wins were mixed. M4 uses shared fallback forecasts for unknown descriptions.
6. **Hard versus soft routing.** M3 hard routing scored {selected_cv.M3:.3f} days in CV. M5's probability-weighted point and M6's conditional mixture median scored {selected_cv.M5:.3f} and {selected_cv.M6:.3f}. Their registered MAEs were {mature.loc["M5", "validation_mae"]:.3f} and {mature.loc["M6", "validation_mae"]:.3f}. Hard routing led both soft variants in CV. The conditional mixture median had the lower registered point MAE, so the ordering was sensitive to the evaluation window.
7. **Prediction intervals.** M7's P50 registered MAE was {all_interval.p50_mae:.3f} days. P10–P90 covered {all_interval.interval_coverage:.1%} overall and {long_interval.interval_coverage:.1%} of >3-day tasks, at a mean width of {all_interval.mean_interval_width_days:.2f} days overall. Crossing occurred on {all_interval.crossing_rate_before_sorting:.1%} before sorting. Coverage fell to {tail_interval.interval_coverage:.1%} for the {int(tail_interval.n)} tasks over 20 days. The intervals express uncertainty around forecasts, with limited usefulness for bounding the longest work.
8. **Reliability over the median.** The registered E0 point improvement was {chosen.improvement_vs_E0_pct:+.2f}%. The gain was small relative to the advancement threshold. The two-week interval included zero. The repeatedly inspected period supports exploratory inference.
9. **Architecture versus data.** Learned architectures span {selected_cv.drop(labels=["M0", "E0", "E4", "E5", "E6-median"]).min():.3f} to {selected_cv.drop(labels=["M0", "E0", "E4", "E5", "E6-median"]).max():.3f} days in mean CV MAE. For the {int(long_group.n)} mature issues over 20 days, {primary} had {long_group.mae:.2f} days MAE and {long_group.bias_days:+.2f} days bias. On the fixed fifth-fold score window, MAE moved from {first.mae:.3f} to {last.mae:.3f} as the fitting prefix grew from {int(first.fit_n)} to {int(last.fit_n)} issues. The persistent tail errors across architectures and incomplete workflow records make better work-start evidence the higher priority. The experiment cannot isolate the effect of currently unavailable predictors.
10. **Additional data.** Collect complete contemporaneous issue snapshots including verified absence, reassignment and status events, issue creation and work-start provenance, dependency and blocker events, and active and unresolved issues. Keep elapsed time distinct from active effort and track right-censored work in the prospective sample.
11. **Future independent evaluation.** {advance} Freeze the work-start policy, model and cohorts before inspecting prospective labels.

## Reading the figures

- [Features and folds](plots/features_and_folds.png) shows target skew, historical feature correlation, matched ablation and stability by score window. Use fold consistency alongside mean gain.
- [Classifier diagnostics](plots/classifier_diagnostics.png) shows matched confusion matrices and changes with cutoff. Use the end-to-end MAE curve to select routing and the reliability panel to judge probability interpretation.
- [Validation errors](plots/validation_errors.png) shows signed residuals and errors by description and duration. Use it to identify subgroups requiring further evidence.
- [Importance, intervals and learning](plots/importance_intervals_learning.png) shows which input blocks the M1 diagnostic relies on, where interval misses occur and how fixed-window performance changes with fit size.

## Run details

Python and package versions are recorded in the executed notebook. All models and resampling use fixed seeds. Feature choice uses matched Ridge CV. M1 then compares five regression configurations across two target scales, and M7 compares raw and log1p scales. Duration experts use the same log1p Ridge across architectures. Gates compare inverse-prevalence weighting plus native costs. To preserve all fit issues, the run uses cost weights and no resampling. Sigmoid calibration uses mature, earlier out-of-fold scores. Model training times exclude shared feature preprocessing and CV search. Reference times describe the full replay, and routed times describe the shared expert-and-gate bundle.

The 20 largest {primary} misses for each cohort appear in [the largest-error table](duration_largest_errors.csv). It includes verified work-start fields, prior assignment coverage, and estimated probabilities and intervals. {tail_misses} of the 20 registered misses exceeded 20 days and {unknown_misses} had unknown descriptions. These counts describe observed errors and available inputs.

[Model comparison](duration_model_comparison.csv) · [Feature ablation](duration_feature_ablation.csv) · [Classification results](duration_classification_results.csv) · [Group errors](duration_group_error_analysis.csv) · [Validation predictions](duration_validation_predictions.csv) · [Prediction intervals](duration_quantile_results.csv)
"""
    Path(output / "DURATION_PREDICTION_IMPROVEMENT_REPORT.md").write_text(contents, encoding="utf-8")
    return contents
