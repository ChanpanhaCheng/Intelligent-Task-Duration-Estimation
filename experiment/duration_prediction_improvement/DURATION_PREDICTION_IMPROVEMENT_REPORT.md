# Duration prediction improvement

**M1 · Single regression** was the primary learned candidate selected by five expanding training folds. It uses XGBoost absolute on a log1p target and feature set F2. Its mean CV MAE was **7.540 days**, compared with **7.572** for E0. On registered mature validation it scored **4.691 days** versus **4.769** for E0 and **4.631** for E6-median. It fell short of the project's practical advancement screen. Retain E0 as the planning baseline. Include M1 as a pre-specified research challenger if the independent evaluation compares learned models.

## Cohorts and reproduction

The original and archived pre-IQR exports matched by exact issue key, timing and duration within the archive's rounding tolerance. The run used 1,501 valid development issues, 1,222 in mature training, 251 in registered mature validation, and 265 in all observed validation starts. Both evaluation cohorts received the same frozen predictions. The latter adds 14 starts whose resolution missed the registered label deadline. The historical holdout and prospective test were excluded from model inputs and scoring.

| model | published_mae | replayed_mae | difference_from_rounded |
| --- | --- | --- | --- |
| E0 | 4.769000 | 4.769495 | 0.000495 |
| E4 | 4.711000 | 4.711395 | 0.000395 |
| E5 | 4.725000 | 4.725370 | 0.000370 |
| E6-median | 4.631000 | 4.631003 | 0.000003 |

The four references agree at the published precision. The replay restores the original Random Forest cutoff of 0.50 at a three-day boundary. E6-median uses centered empirical class log-duration quantiles. Descriptions use reviewed work-start evidence with a distinct unknown state.

## Paired evaluation

Positive gains favor M1. Weekly intervals pair losses on the same issues and resample UTC start weeks with 5,000 seeded draws. Effects are conditional on these fitted forecasts and this previously inspected validation period.

| Reference | Registered MAE gain (days) | Paired 95% interval (days) |
| --- | --- | --- |
| E0 | +0.078 | [+0.006, +0.163] |
| E4 | +0.020 | [-0.090, +0.140] |
| E6-median | -0.060 | [-0.161, +0.034] |

On all 265 observed starts, M1 scored 8.343 days versus 8.439 for E0 and 8.199 for E6-median. The weekly E0 gain interval was [+0.030, +0.176] days. The registered two-week E0 sensitivity interval was [-0.001, +0.169] days. The screen requires at least four median fold wins, a registered weekly lower bound above 0.5 day, and a two-week lower bound above zero. M1 won 4 of five folds.

## Findings

1. **Historical features.** History alone (F2) scored 7.652 days, compared with 7.684 for structured inputs (F1). Combining them (F3) changed MAE by +0.122 days relative to F1. The value of history depends on how it is combined with the existing inputs. With imperfectly verified assignment coverage, histories use strictly prior fitting completions and five-task shrinkage. Recent activity is a completion-rate proxy in the labeled cohort.
2. **Predictive information.** Removing assignee, task/project, or recent-completion histories shifted MAE by -0.096, -0.042, and -0.155 days relative to F3, respectively. Positive changes favor keeping the block. The leading fifth-fold M1 permutation block was assignee, with a mean MAE change of +0.088 days. The history-only screen and fifth-fold importance support keeping assignee history in the research candidate. Correlated blocks and a single permuted window limit attribution to individual predictors. The F3 removal arms were diagnostic and were excluded from feature-set selection.
3. **Text.** F5 led the text arms at 7.687 days versus 7.805 for F3. It beat F3 in 4 of five folds. The selected feature set was **F2**. Keep the selected research candidate free of text embeddings and sparse lexical inputs. Full and reduced representations, including the supervised lexical selector, are in the ablation CSV.
4. **Long-task detection.** At the same >3-day outcome definition, the historical gate found 4/74 long tasks (5.4% recall) with 0 false positives. The tuned three-day gate found 0/74 (0.0% recall) with 0 false positives, 0.0% precision, PR-AUC 0.362 and hard-route MAE 4.769 days. The end-to-end gate selected XGBoost, >2 days, balanced cost, sigmoid calibration and cutoff 0.60. Its registered recall was 0.0% at 0.0% precision, with Brier 0.226. The fixed three-day gate used Gradient Boosting, native cost, sigmoid calibration and cutoff 0.65. The selected cutoff effectively used the short expert throughout mature validation. Long-task identification remains unreliable at both tuned operating points.
5. **Two versus four experts.** M3 scored 7.578 CV and 4.803 registered MAE. M4 scored 7.595 and 4.786. The two-expert version beat four in 2/5 folds. Mean CV slightly favored the two-expert version. The registered point estimate favored four, and fold wins were mixed. M4 uses shared fallback forecasts for unknown descriptions.
6. **Hard versus soft routing.** M3 hard routing scored 7.578 days in CV. M5's probability-weighted point and M6's conditional mixture median scored 7.845 and 7.669. Their registered MAEs were 5.291 and 4.738. Hard routing led both soft variants in CV. The conditional mixture median had the lower registered point MAE, so the ordering was sensitive to the evaluation window.
7. **Prediction intervals.** M7's P50 registered MAE was 4.694 days. P10–P90 covered 78.1% overall and 74.3% of >3-day tasks, at a mean width of 20.03 days overall. Crossing occurred on 0.4% before sorting. Coverage fell to 21.1% for the 19 tasks over 20 days. The intervals express uncertainty around forecasts, with limited usefulness for bounding the longest work.
8. **Reliability over the median.** The registered E0 point improvement was +1.64%. The gain was small relative to the advancement threshold. The two-week interval included zero. The repeatedly inspected period supports exploratory inference.
9. **Architecture versus data.** Learned architectures span 7.540 to 7.845 days in mean CV MAE. For the 19 mature issues over 20 days, M1 had 35.64 days MAE and -35.64 days bias. On the fixed fifth-fold score window, MAE moved from 4.379 to 4.431 as the fitting prefix grew from 235 to 1004 issues. The persistent tail errors across architectures and incomplete workflow records make better work-start evidence the higher priority. The experiment cannot isolate the effect of currently unavailable predictors.
10. **Additional data.** Collect complete contemporaneous issue snapshots including verified absence, reassignment and status events, issue creation and work-start provenance, dependency and blocker events, and active and unresolved issues. Keep elapsed time distinct from active effort and track right-censored work in the prospective sample.
11. **Future independent evaluation.** Retain E0 as the planning baseline. Include M1 as a pre-specified research challenger if the independent evaluation compares learned models. Freeze the work-start policy, model and cohorts before inspecting prospective labels.

## Reading the figures

- [Features and folds](plots/features_and_folds.png) shows target skew, historical feature correlation, matched ablation and stability by score window. Use fold consistency alongside mean gain.
- [Classifier diagnostics](plots/classifier_diagnostics.png) shows matched confusion matrices and changes with cutoff. Use the end-to-end MAE curve to select routing and the reliability panel to judge probability interpretation.
- [Validation errors](plots/validation_errors.png) shows signed residuals and errors by description and duration. Use it to identify subgroups requiring further evidence.
- [Importance, intervals and learning](plots/importance_intervals_learning.png) shows which input blocks the M1 diagnostic relies on, where interval misses occur and how fixed-window performance changes with fit size.

## Run details

Python and package versions are recorded in the executed notebook. All models and resampling use fixed seeds. Feature choice uses matched Ridge CV. M1 then compares five regression configurations across two target scales, and M7 compares raw and log1p scales. Duration experts use the same log1p Ridge across architectures. Gates compare inverse-prevalence weighting plus native costs. To preserve all fit issues, the run uses cost weights and no resampling. Sigmoid calibration uses mature, earlier out-of-fold scores. Model training times exclude shared feature preprocessing and CV search. Reference times describe the full replay, and routed times describe the shared expert-and-gate bundle.

The 20 largest M1 misses for each cohort appear in [the largest-error table](duration_largest_errors.csv). It includes verified work-start fields, prior assignment coverage, and estimated probabilities and intervals. 19 of the 20 registered misses exceeded 20 days and 5 had unknown descriptions. These counts describe observed errors and available inputs.

[Model comparison](duration_model_comparison.csv) · [Feature ablation](duration_feature_ablation.csv) · [Classification results](duration_classification_results.csv) · [Group errors](duration_group_error_analysis.csv) · [Validation predictions](duration_validation_predictions.csv) · [Prediction intervals](duration_quantile_results.csv)
