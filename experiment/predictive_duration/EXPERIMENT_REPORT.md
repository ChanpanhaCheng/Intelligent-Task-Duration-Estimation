# Predictive duration, two-stage regression and uncertainty

**No candidate cleared the inherited advancement criteria. Keep the historical median as the reference and A3 as the incumbent learned model.**

The CV-selected point model **PD-E3** scored **4.684 days** on 205 previously inspected validation tasks. The strongest exploratory configuration by mean training CV was **PD-E4-drop-age**, with 6.216 CV MAE and 4.608 validation MAE. Its fold consistency and validation gains are recorded separately from the mean ranking. Independent test evaluation was left unopened.

## 1. Predictive information

Creation-to-start age is calculated from the source creation and audited work-start timestamps. Its matched E6 addition gained -0.013 CV and +0.002 validation days. The developer and project-history additions gained +0.009 CV and -0.014 validation days and -0.008 CV and +0.017 validation days, respectively. The full feature package gained -0.004 CV and +0.015 validation days. Retaining an addition required lower mean CV MAE and at least four fold wins over E6. Retained additions were none.

Histories use only fit-side issues resolved strictly before the query, with self exclusion and verified project-scoped identities. Small pools shrink toward broader eligible pools. Complexity counts from verified prose are proxies. A verified blank remains in the cohort and is distinct from unknown description state. [Field audit](feature_availability_audit.csv) · [Matched ablations](feature_ablation.csv)

## 2. TF-IDF and MiniLM

Adding MiniLM to matched TF-IDF gained -0.017 CV and +0.019 validation days. Adding TF-IDF to matched MiniLM gained +0.032 CV and +0.053 validation days. The E6 description weight gained +0.016 CV and +0.018 validation days. The frozen checkpoint, technical cleaning and length-weighted chunks replay the prior experiment. Weighting a block also changes its effective Ridge regularization. [Prior hybrid experiment](../hybrid_duration/FINAL_REPORT.md) · [Sentence-BERT, p. 1](../../research/papers/sentence-BERT.pdf)

## 3. Duration classification

The operational 1-, 7- and 20-day thresholds were prespecified. The 1- and 7-day boundaries for multiclass routing had training support across all five folds. Families were selected by mean training-fold macro F1. Precision and recall are for the positive or longest class. AP is average precision and the dummy ranking reference is class prevalence.

| Task | CV-selected family | Support | Precision | Recall | Macro F1 / dummy | AP / prevalence | Brier / dummy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Over 1 | xgboost | 98 | 50.0% | 44.9% | 0.518 / 0.343 | 0.596 / 0.478 | 0.246 / 0.251 |
| Over 7 | xgboost | 38 | 0.0% | 0.0% | 0.449 / 0.449 | 0.304 / 0.185 | 0.144 / 0.151 |
| Over 20 | catboost | 13 | 0.0% | 0.0% | 0.484 / 0.484 | 0.105 / 0.063 | 0.060 / 0.060 |
| Three classes | logistic | 38 | 53.3% | 21.1% | 0.406 / 0.229 | — | 0.577 / 0.611 |

The >20-day result has just 13 positives. A higher AP can coexist with zero positive recall at the default decision rule. The classification CSV includes all model families, confusion matrices, reliability-bin counts, calibration error and log loss. Probability output uses the evaluated native models. [Classification results](classification_results.csv)

## 4. Single-stage and two-stage regressors

| Experiment | CV MAE ± SD | Validation MAE | Validation RMSE | >20 MAE | >20 underprediction | Median fold wins |
| --- | --- | --- | --- | --- | --- | --- |
| PD-E0 | 6.347 ± 1.396 | 4.818 | 14.370 | 41.15 | 100.0% | 0/5 |
| PD-E1 | 6.265 ± 1.399 | 4.635 | 14.226 | 40.68 | 100.0% | 4/5 |
| PD-E2 | 6.226 ± 1.388 | 4.623 | 14.204 | 40.66 | 100.0% | 5/5 |
| PD-E3 | 6.218 ± 1.387 | 4.684 | 14.378 | 41.22 | 100.0% | 5/5 |
| PD-E4-drop-age | 6.216 ± 1.372 | 4.608 | 14.218 | 40.71 | 100.0% | 5/5 |
| PD-single-boosting | 6.244 ± 1.431 | 4.719 | 14.252 | 40.81 | 100.0% | 4/5 |
| PD-E7-catboost | 6.581 ± 1.761 | 4.913 | 14.486 | 39.77 | 100.0% | 1/5 |
| PD-E8-mean-catboost | 7.044 ± 1.375 | 6.043 | 13.620 | 36.63 | 100.0% | 0/5 |
| PD-E8-median-boosting | 6.250 ± 1.481 | 4.604 | 14.010 | 39.93 | 100.0% | 4/5 |
| PD-E9-catboost | 6.561 ± 1.638 | 5.172 | 13.775 | 38.53 | 100.0% | 1/5 |

The best routed candidate by CV had 6.250 CV and 4.604 validation MAE. The best matched single-stage control had 6.244 CV and 4.719 validation MAE. Every routed model used the same fixed logistic gate. Experts fit the true training strata with a training-class median fallback below 20 examples. No downstream fitter uses upstream predictions as training inputs. The weighted numerical blend uses class probabilities and conditional points. The distributional variant uses the median of a bounded, recentered empirical training-class mixture. Oracle rows use observed groups for diagnosis and remain excluded from advancement. [All configurations](experiment_results.csv)

## 5. Long-duration underprediction

The 13 tasks over 20 days represented 6.3% of validation and 55.8% of absolute error for PD-E3. Its tail MAE was 41.22 days versus 40.68 for A3. Their respective tail underprediction rates were 100.0% and 100.0%. The observed tail stayed in evaluation after the frozen timestamp and target consistency checks. Its source records cannot establish whether elapsed time arose from implementation, blocking, review, reopening or inactivity. [Duration-bin errors](duration_segment_metrics.csv) · [All-bin task distributions](long_duration_analysis.csv) · [Long tasks](long_duration_tasks.csv)

## 6. Prediction intervals

| Method | Coverage | Mean width (days) | >20 coverage | Mean pinball | Raw crossing |
| --- | --- | --- | --- | --- | --- |
| historical | 82.4% | 15.80 | 0.0% | 1.889 | 0.0% |
| linear | 79.5% | 20.89 | 15.4% | 2.044 | 2.0% |
| boosting | 78.0% | 14.85 | 7.7% | 1.873 | 0.0% |
| catboost | 79.0% | 15.17 | 0.0% | 1.874 | 0.0% |
| boosting_calibration_control | 74.6% | 12.02 | 0.0% | 1.849 | 0.0% |
| cqr | 75.6% | 12.03 | 0.0% | 1.849 | 0.0% |

The CV pinball-selected family **boosting** achieved 78.0% coverage at 14.85 days mean width. CQR covered 75.6% at 12.03 days versus 74.6% at 12.02 days for its matched calibration-split control. CQR used 722 proper-fit and 245 held-out mature calibration tasks. Predictions are nonnegative and ordered, with crossing also reported before sorting. CQR's finite-sample marginal guarantee requires exchangeability. Temporal drift and maturity-based selection limit transferable coverage claims. [Interval metrics](prediction_interval_metrics.csv) · [Romano et al., §4, pp. 4–6](https://arxiv.org/pdf/1905.03222#page=4)

Evaluated output for **SLING-13027** gives P50 **0.62 days**, P10–P90 **0.01–12.67 days**, and **14.5%** estimated probability of exceeding seven days. Quantile and probability outputs come from separately fitted models and can disagree. [Per-task outputs](validation_predictions.csv)

## 7. Gains over the median and A3

The selected model beat the median in 5/5 folds and A3 in 3/5. Its paired validation gain over the median was +0.135 days, weekly 95% CI [+0.027, +0.235], with two-week lower bound +0.020. Its gain over A3 was -0.049 days, weekly 95% CI [-0.113, +0.015]. Advancement requires at least four fold wins against the median, a weekly lower bound above 0.5 days and a positive two-week lower bound. Passes were zero. [Fold metrics](fold_metrics.csv) · [Full comparison](experiment_results.csv)

## 8. Missing information

The raw and cleaned project exports, modeling export, separate creation-to-resolution export and reviewed archives provide no sufficiently complete work-start component, label, sprint, estimate, workload, typed dependency or parent-link histories. Exported historical aggregates lack reliable lineage. Prior task-duration research found source-dependent text usefulness and linked sprint counts with later reopening and extension. [Feature evidence](../../FEATURE_AVAILABILITY.md) · [Task-duration study, pp. 5–6, 9, 12](../../research/papers/Applying_Machine_Learning_to_Estimate_the_Effort_and_Duration_of_Individual_Tasks_in_Software_Projects.pdf)

## 9. Independent testing and production

Point selection, classifier families, expert comparisons and the interval choice were frozen before validation scoring. The advancement screen gives no basis to open the independent test for a learned challenger or to deploy one. The findings apply to a verified subset of six Jira project families. Saved pipelines are reproducible research artifacts. [Frozen configuration](experiment_config.json) · [Leakage audit](leakage_audit.md) · [Saved-model verification](saved_model_verification.json)

## 10. Next research phase

Capture original effort, issue hierarchy, typed links, component, verified assignment and active workload at prediction time. Expand verified work-start snapshots to other source projects. Preserve subsequent workflow events for separate diagnosis of elapsed wall-clock time. Calibrate ranges with more support for long tasks.

## Reproduction

Run the experiment notebook from the repository checkout with the pinned local MiniLM checkpoint, verified archives and repository dependencies plus CatBoost 1.2.10. The configuration records versions, fold sizes, input hashes and frozen IDs. The notebook regenerates the trusted local Joblib bundle.
