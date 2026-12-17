# Data Quality and Predictability Report

## Version 1 · Six experiments on the 30-day file

The six numbered notebooks now use [cleaned_data_max30days.csv](../artifacts/preprocessing/cleaned_data_max30days.csv). The file has 1,296 tasks. We used 1,063 for training and set aside two whose outcomes were unavailable by the training cutoff. The 231 validation tasks include 227 that finished by the original deadline and four that finished later. The five earlier periods use the same start dates as before.

Work start is called `prediction_at` in this file. We checked all timestamps against the original `actual_start_date`. We use the verified work-start records for changing fields such as title and assignee. The target is elapsed calendar days from work start to resolution.

**The lower error on this file partly reflects which tasks remain.** Filtering used actual durations before splitting. The file excludes 34 of the earlier 265 validation tasks, including 16 that took 30 days or less. The model cannot know at work start which tasks will meet this condition. We kept the historical test IDs and future test separate.

| Study | What we observed | Files |
| --- | --- | --- |
| 1 · Model robustness | M4 missed by 2.033 days on average, compared with 2.250 for the training median. Only four tasks ran over 20 days. | [Notebook](1_experiment_model_robustness_validation.ipynb) · [Report](1_experiment_model_robustness_validation_report.md) |
| 2 · Feature engineering | FE8 combined two changes. It reduced average error by 0.009 days across earlier periods, but increased error by 0.003 days on the 231 later tasks. | [Notebook](2_experiment_advanced_feature_engineering.ipynb) · [Report](2_experiment_advanced_feature_engineering_report.md) |
| 3 · Underfitting and overfitting | Shallower trees reduced average error by 0.008 days in the earlier periods. More complex settings did not reliably help. | [Notebook](3_experiment_underfitting_and_overfitting.ipynb) · [Report](3_experiment_underfitting_and_overfitting_report.md) |
| 4 · Duration groups and warnings | The gradient boosting classifier led the 140 setups in the earlier periods. It reduced short-task error from 0.631 to 0.500 days, but overall error rose to 2.127 days. A separate warning caught 12 of 16 long tasks and raised 48 false alarms. | [Notebook](4_experiment_duration_classification_and_routing.ipynb) · [Report](4_experiment_duration_classification_and_routing_report.md) |
| 5 · Prediction uncertainty and risk | Keeping M4's typical estimate (`P50`) frozen, `M4-Mixture` cut upper-bound pinball loss by 21.6% vs. historical percentiles (5/5 folds; weekly 95% CI +0.102 to +0.432 days). Conformalized `M4-Mixture+Cal` hit 79.7% (P80) and 88.3% (P90) coverage while tightening short-task bounds (6.83 → 5.57 days) and expanding long-task bounds (6.83 → 11.93 days). Calibrated `M4-Platt` >10d risk reached 0.333 PR-AUC and 0.0126 ECE, placing 13/16 long tasks in Medium/High risk while Low risk was 98.2% safe. | [Notebook](5_experiment_prediction_uncertainty_and_reliability.ipynb) · [Report](5_experiment_prediction_uncertainty_and_reliability_report.md) |
| 6 · Final comparison and error analysis | Summarized E0 → Ridge → M4 → M4-Mixture+Cal → M4-Platt across separate objectives and analyzed all failure cases. All 3 missed Low-risk long tasks (`SLING-13188`, `OAK-12187`, `SLING-13070`) belonged to very fast developers (62–322 prior tasks, median 0.27–0.53d); 3 of 4 extreme (>20d) tasks were flagged as Medium risk but exceeded P90. | [Notebook](6_experiment_final_model_comparison_and_error_analysis.ipynb) · [Report](6_experiment_final_model_comparison_and_error_analysis_report.md) |

### Compare the same validation tasks

Average absolute error in days. Lower means a closer prediction. Both M4 models use the same settings.

| Group | Tasks | Previous M4 | M4 trained on the new CSV |
| --- | ---: | ---: | ---: |
| Retained by the CSV | 231 | 2.132 | 2.033 |
| All original tasks up to 30 days | 247 | 3.089 | 3.044 |
| All original tasks over 30 days | 18 | 71.749 | 78.174 |
| All original validation tasks | 265 | 7.753 | 8.147 |

The new model's small gain on tasks up to 30 days is uncertain. On all 265 tasks average error increased by 0.395 days (weekly 95% range +0.022 to +0.756 days, calculated before rounding). Treat these as retrospective results. Keep the earlier model for comparison before deciding what to use on future tasks.

[Matched results](1_experiment_model_robustness_validation_results/matched_errors.csv) · [Uncertainty ranges for days saved](1_experiment_model_robustness_validation_results/matched_intervals.csv) · [Previous four experiments and reports](previous_experiments_1_to_4_before_max30.zip)

The following sections describe the earlier datasets and experiments. Their scores use different task populations.

## Historical audit of the IQR-filtered export

The historical audit uses [final-clean.csv](../artifacts/preprocessing/final-clean.csv) as its primary dataset. The file contains 1,542 rows and 25 columns. It was produced by applying outcome-based IQR fences before partitioning. The results characterize retained tasks. The effect of this filtering is especially important when interpreting the long-duration results. [Archived filtering audit](duration_improvement/leakage_audit.md) · [Project context](../PROJECT_CONTEXT.md)

### Cohorts and provenance

- There are 1,305 retained, validated development tasks. Label maturity leaves 1,072 training and 227 validation tasks.
- Replayed work-start evidence and the original C-Subset manifest yield 882 of 980 verified training issues and 186 of 205 verified validation issues. Embedding and neighbor analyses use these retained records, with original fold cutoffs and strictly earlier fit-side outcomes.
- The archive replay reads only identity and date anchors from the original dataset. All analytic targets are from the selected file. The 237 historical evaluation rows in this file were excluded by issue ID before outcome analysis. The prospective test remains uncollected. [Cohort registry](../machine-learning/cohort_plan.json) · [Work-start availability](../FEATURE_AVAILABILITY.md)

### Retained target and prediction errors

The median elapsed duration is 0.68 days, the mean is 2.88, and P95 is 11.69. The 23 retained tasks above 20 days account for 1.8% of development rows and 29.8% of recorded elapsed duration. Only 2 of these tasks have comparable saved validation forecasts. A3 underpredicts 2/2; this count is too small for a reliable estimate of tail accuracy. The notebook lists all 23 retained long tasks.

On 186 matched retained validation issues, the archived historical median has 2.139 days MAE and A3 has 1.983. A3's gain is +0.156 days (weekly block 95% interval +0.041 to +0.271). E6's gain over A3 is +0.028 days (-0.048 to +0.117). These estimates are conditional on outcome-based retention.

| Model | n | MAE | RMSE | gain vs median | weekly 95% low | weekly 95% high |
| --- | --- | --- | --- | --- | --- | --- |
| Median | 186 | 2.139 | 4.235 | 0.000 | 0.000 | 0.000 |
| A3 | 186 | 1.983 | 4.056 | 0.156 | 0.041 | 0.271 |
| L1 | 186 | 1.992 | 4.081 | 0.147 | 0.030 | 0.257 |
| Q1 hybrid | 186 | 1.974 | 4.140 | 0.166 | 0.055 | 0.285 |
| E6 hybrid Ridge | 186 | 1.955 | 4.004 | 0.184 | 0.084 | 0.302 |
| Q1 lexical | 186 | 2.036 | 4.117 | 0.103 | -0.012 | 0.226 |
| PD-E4-drop-age | 186 | 1.943 | 3.997 | 0.197 | 0.072 | 0.335 |

The historical baseline is the archived median fitted on 980 points. The retained verified training median is 0.605 days and is listed for context. All saved forecasts retain their original training. Exact issue IDs, prediction times and actual durations were checked before the models were rescored. [Hybrid predictions](hybrid_duration/validation_predictions.csv) · [Ridge predictions](ridge_validation/validation_predictions.csv) · [Predictive experiment](predictive_duration/EXPERIMENT_REPORT.md)

### Similar titles and descriptions with different durations

Of 711 retained development tasks with both texts, the notebook checked 252,405 unique pairs. **0 pairs** across **0 distinct tasks** have both title and description cosine similarity of at least 0.70 and elapsed durations at least 20 days apart. A relaxed rule requiring both cosines ≥0.60 and at least a 10-day gap yields **1 pair(s)**. The notebook lists those pairs and the closest text matches among pairs at least 20 days apart. The scan uses the stored snapshots, so it also marks the 0 qualifying pairs whose texts on both tasks agree with verified work-start evidence.

### Feature and target diagnostics

- There are 97 unknown historical descriptions and 565 verified blanks. Description word count has Spearman ρ=-0.005. 112 verified descriptions exceed the MiniLM single-window limit on the E6 cleaning pipeline. E6 uses length-weighted chunks.
- TF-IDF, MiniLM and weighted hybrid similarity–gap correlations span -0.016 to 0.010. The weighted hybrid causal neighbor median has MAE 1.967 vs 2.143 for the eligible training median on 186 retained validation queries. This diagnostic uses the filtered reference pool.
- Personal history reached three prior outcomes for 149 retained validation cases. Its personal-mean rank correlation is 0.211. The original developer-history ablation gained +0.009 days in CV and -0.014 on its original validation cohort. The notebook distinguishes these original scores from the retained-cohort analyses. [Hybrid ablations](hybrid_duration/feature_ablation.csv) · [Predictive ablations](predictive_duration/feature_ablation.csv)
- E6 settings yield 2,769 diagnostic features over 882 retained training rows with 94.3% TF-IDF sparsity. The archived training and validation gaps are separately labeled. [Course notes, pp. 15 and 20](../research/papers/Training%20and%20Evaluation.pdf)
- The target measures elapsed UTC days from recorded work start to resolution. It agrees with the timestamp calculation to within 5e-09 days. Available workflow records cannot establish time spent waiting, reviewing, blocked or inactive. [Development preprocessing](../machine-learning/preprocessing.py) · [Evidence audit](../FEATURE_RECOVERY_COVERAGE.md)

### Ranked diagnosis

| Problem | Evidence | Metric | Severity | Confidence | Recommended Action |
| --- | --- | --- | --- | --- | --- |
| Target-based selection | Confirmed. The archive filtered actual durations before splitting. | 186/205 verified validation rows remain, with 2 over 20 days. | High | High | Report retained-cohort results and use an unfiltered validation period to assess generalization. |
| Long durations concentrated in errors | Confirmed descriptively for the retained cases. Tail performance is uncertain. | 23/1305 retained development durations exceed 20 days. A3 underpredicts 2/2 validation tail cases. | High | High for observed cases | Track tail coverage and score predefined long-duration metrics on a larger evaluation cohort. |
| Elapsed target includes workflow time | Confirmed for clock definition. Contributions of waiting, review and other statuses remain unknown. | Maximum elapsed arithmetic discrepancy 5e-09 days. | High | High for definition | Recover timestamped lifecycle transitions and validate active time as a separate target if relevant. |
| Limited text-duration association | Strongly supported for pairwise association in this retained cohort. | Similarity–gap Spearman ρ -0.016 to 0.010. Description-length ρ -0.005. | Medium | Moderate | Validate incremental text benefit on later matched rows and prioritize workflow inputs. |
| Incomplete prediction-time fields | Confirmed. Verified blanks and unknown historical fields are distinct. | 97 unknown and 565 verified blank descriptions. | Medium | High | Carry field provenance and measure coverage by project, date and duration band. |
| Chronological composition shift | Possibly contributing. Maturity, evidence coverage and archived filtering influence the split. | Target KS 0.081. Retained verified train/validation tail rates 1.7%/1.1%. | Medium | Moderate | Report chronological composition and selection effects separately. |
| Limited observed assignee-history signal | Possibly contributing. Current associations and historical ablations are evidence from different cohorts. | Personal prior mean ρ=0.211 on 149 retained validation tasks with ≥3 prior outcomes. | Medium | Moderate | Audit cold starts and assess causal, project-scoped histories on matched later records. |
| Sparse high-dimensional text | Possibly contributing. Model-independent feature checks cannot isolate an overfit penalty. | 2,769 diagnostic features / 882 retained training rows, TF-IDF sparsity 94.3%. | Medium | Moderate | Compare prespecified dimensions and sample sizes on future matched windows. |
| Systematic numeric corruption | Not supported by the validated retained rows. Endpoint correctness remains unverified at scale. | 0 recovered, 0 reconciled. | Low for observed issue | High for arithmetic | Retain timestamp validation and audit high-impact tracker endpoints. |
| Specific causes of long tasks | Cannot determine with available workflow data. | 22 retained long-task projections, with incomplete status histories. | Unknown | Low for attribution | Collect dependencies, workload and status intervals before attributing delays. |

### Prioritized next steps

1. **Existing data.** Interpret the historical scores as a retained-cohort analysis. Report score counts, error intervals and the filtering rule with each comparison so readers can interpret the conditional performance.
2. **Preprocessing.** Keep actual-duration filtering, when studied, inside fitting windows and score every eligible validation outcome. Compare retention and fit-window maturity across project, quarter and duration band.
3. **Additional data.** Capture as-of tracker fields, dependencies, status transitions and workload in a prospective development period. Check coverage before evaluating held-out gains and collect enough long tasks to measure tail errors.
4. **Target definition.** Use elapsed time for delivery forecasting. Establish and audit a separate active-time label if the intended decision concerns effort.
5. **Future experiments.** Predeclare one all-label robust point challenger and one tail or interval candidate against a median reference. Evaluate both with matched later records, a practical improvement threshold, and long-duration bias or interval coverage.

## Unfiltered description and duration experiments

**Keep E0 as the forecasting reference. Retain E6-median as an exploratory candidate for prospective evaluation.** The lowest mean chronological CV MAE was **E4, 7.462 days**.
Its registered validation MAE was **4.711 days** versus **4.769** for the training median.
The paired weekly gain was +0.058 days (95% interval -0.011 to +0.125).
The lowest registered validation MAE was E6-median at 4.631 days.
The preselected E4 scored 8.331 days across all 265 observed validation outcomes.

### Dataset and split

| population | n | restored | >20 days | unknown description |
| --- | --- | --- | --- | --- |
| All development | 1501 | 196 | 161 | 150 |
| Mature train | 1222 | 150 | 119 | 101 |
| Registered validation | 251 | 24 | 19 | 21 |
| All observed validation starts | 265 | 34 | 30 | 35 |

`final-clean.csv` supplies the retained rows. Its immediate parent `cleaned.csv` restores the 196 omitted development issues.
All archived fields reconcile on overlap and the restored identities, timestamps and elapsed outcomes match the pinned original development export.
The existing cutoff and five expanding training folds are preserved. The main report uses 251 registered mature validation labels.
The notebook also scores 265 valid outcomes for the same validation start window with frozen fits and routing.
This sensitivity includes the 14 tasks that resolved after the registered maturity date.
Both sets keep all valid durations within their stated populations. All 266 registered historical IDs and the prospective test are outside this comparison.
Verified work-start archives supply mutable inputs. Unknown descriptions use a distinct state. Description-specific experts require a verified title.
[Dataset validator](../machine-learning/preprocessing.py) · [Holdout registry](../machine-learning/cohort_plan.json) · [Earlier leakage audit](duration_improvement/leakage_audit.md)

### Final comparison

E0 is the training median. E1 and E2 are shared Ridge, where E2 adds explicit description state.
E3 uses two description-specific experts, E4 uses two duration experts, and E5 crosses predicted duration class with verified description state.
E6 uses probability-weighted point estimates. E6-median uses the conditional empirical mixture median.
MAEs, RMSE, gains and bias are in days unless marked as percentages. Bias is forecast minus actual.
The gain intervals resample matching UTC weeks. An interval is omitted for a slice with fewer than eight observed weeks. E0–E6 are the new experiment IDs.
The archived A3 model was separately rescored on 205 matched validation issues using its original training median for reference.

| Experiment | train MAE | CV MAE | CV SD | fold wins | n | MAE | RMSE | R² | Spearman | bias | gain (days) | gain % | gain CI low | gain CI high | gain % CI low | gain % CI high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E0 | 9.289 | 7.572 | 1.892 | 0 | 251 | 4.769 | 13.607 | -0.101 | — | -4.123 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| E1 | 6.196 | 7.865 | 1.628 | 1 | 251 | 5.644 | 12.431 | 0.081 | 0.131 | -1.064 | -0.875 | -18.345 | -1.618 | -0.074 | -42.429 | -1.211 |
| E2 | 6.172 | 7.830 | 1.625 | 2 | 251 | 5.656 | 12.476 | 0.074 | 0.148 | -0.996 | -0.886 | -18.579 | -1.657 | -0.087 | -43.131 | -1.362 |
| E3 | 5.892 | 7.673 | 1.695 | 3 | 251 | 5.231 | 12.293 | 0.101 | 0.189 | -1.752 | -0.461 | -9.670 | -0.929 | 0.094 | -26.111 | 1.628 |
| E4 | 8.309 | 7.462 | 1.994 | 4 | 251 | 4.711 | 13.653 | -0.109 | 0.229 | -4.328 | 0.058 | 1.218 | -0.011 | 0.125 | -0.217 | 3.172 |
| E5 | 8.287 | 7.470 | 1.983 | 5 | 251 | 4.725 | 13.661 | -0.110 | 0.199 | -4.331 | 0.044 | 0.925 | -0.022 | 0.108 | -0.429 | 2.704 |
| E6 | 9.045 | 8.366 | 1.438 | 0 | 251 | 6.925 | 13.694 | -0.115 | -0.052 | 0.663 | -2.156 | -45.199 | -2.987 | -1.334 | -78.976 | -21.934 |
| E6-median | 8.621 | 7.488 | 1.961 | 3 | 251 | 4.631 | 13.327 | -0.056 | 0.256 | -3.522 | 0.138 | 2.904 | 0.031 | 0.269 | 0.672 | 5.463 |

#### All observed validation starts

| Experiment | n | MAE | RMSE | bias | gain % | gain CI low | gain CI high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E0 | 265 | 8.439 | 27.065 | -7.826 | 0.000 | 0.000 | 0.000 |
| E1 | 265 | 9.026 | 25.796 | -4.658 | -6.960 | -1.334 | 0.200 |
| E2 | 265 | 8.987 | 25.635 | -4.522 | -6.492 | -1.301 | 0.254 |
| E3 | 265 | 8.584 | 25.551 | -5.239 | -1.723 | -0.644 | 0.443 |
| E4 | 265 | 8.331 | 26.674 | -7.968 | 1.278 | -0.015 | 0.277 |
| E5 | 265 | 8.344 | 26.678 | -7.971 | 1.121 | -0.027 | 0.261 |
| E6 | 265 | 10.182 | 26.178 | -2.932 | -20.650 | -2.558 | -0.950 |
| E6-median | 265 | 8.199 | 26.569 | -7.138 | 2.845 | 0.125 | 0.364 |

### Description, routing and feature findings

1. **Splitting on description availability.** E3 versus E2 gained +0.158 CV days (5/5 folds) and +0.425 validation days (weekly 95% interval +0.010 to +0.881). Both comparisons favor the candidate. The E0 comparison shows whether the split also improves over the median benchmark. E2 versus E1 gained +0.035 CV days (5/5 folds) and -0.011 validation days (weekly 95% interval -0.080 to +0.066).
2. **Difficulty without descriptions.** E4 MAE was 3.541 days for 73 verified blanks and 4.886 for 157 verified present descriptions. The 21 unknowns had 7.476 days MAE. The hardest of G1–G4 at 3 days was G2, with 17.317 days MAE on 40 rows. The notebook includes comparisons within duration bands because aggregate description differences mix tasks with different lengths.
3. **Classification reliability.** At the native 0.5 decision cutoff, the selected gate detected 4 of 74 long tasks (5.4% recall), with 0 false positives and 70 false negatives. Balanced accuracy was 0.527, ROC-AUC 0.661, and PR-AUC 0.484. The gate missed most observed long tasks. At the selected threshold, always using the short expert gave 7.545 CV and 4.770 validation MAE, versus 7.462 and 4.711 with the learned gate.
4. **Threshold.** 3 days with Random Forest minimized E4 mean end-to-end MAE in the five training folds. The threshold is experiment-specific. The table below shows the best E4 gate at each candidate boundary.
5. **Two-stage prediction.** E4 versus E2 gained +0.369 CV days (5/5 folds) and +0.944 validation days (weekly 95% interval +0.126 to +1.715). Both comparisons favor the candidate. E6-median versus E6 gained +0.878 CV days (5/5 folds) and +2.294 validation days (weekly 95% interval +1.546 to +3.066).
6. **Four experts.** E5 versus E2 gained +0.360 CV days (5/5 folds) and +0.930 validation days (weekly 95% interval +0.116 to +1.703). Both comparisons favor the candidate. E5 versus E4 gained -0.009 CV days (1/5 folds) and -0.014 validation days (weekly 95% interval -0.034 to +0.005).
7. **Small groups and overfitting.** E5 used an E4 fallback in 1 fit cells across the selected five folds and the outer fit. The mean score-minus-fit MAE gaps were 1.843 days for E5 and 3.802 for E2. These gaps combine in-sample optimism and chronological shift. Interpret them alongside matched CV and outer gains.
8. **Hybrid text.** Adding MiniLM to TF-IDF gave CV and validation MAE gains of -0.093 and -0.149 days. Adding TF-IDF to MiniLM gave -0.137 and -0.307 days. The weekly intervals and group ablations below and in the notebook show the uncertainty and coverage.
9. **Chronological generalization.** E4 led mean CV with a fold standard deviation of 1.994 days and beat the median in 4/5 folds. The validation window has been inspected in previous project studies. The prospective test remains the independent check.
10. **Data priorities.** The 19 registered validation tasks over 20 days had 36.412 days MAE and -36.412 days bias for E4. Collect work-start descriptions and assignments with clear timestamps, plus workload, dependencies, and status histories for long and unresolved tasks. These inputs are needed to investigate the source of the tail and distinguish elapsed duration from active effort.

| threshold | family | E4 MAE | long recall | balanced accuracy | PR-AUC |
| --- | --- | --- | --- | --- | --- |
| 3 | Random Forest | 7.462 | 0.043 | 0.521 | 0.474 |
| 7 | Random Forest | 7.495 | 0.000 | 0.500 | 0.326 |
| 2 | Random Forest | 7.671 | 0.085 | 0.529 | 0.533 |
| 1 | Gradient Boosting | 7.889 | 0.246 | 0.544 | 0.569 |

### Feature ablations

A positive gain favors retaining the feature block. The notebook includes the same paired comparisons by G1–G4 at 1, 2, 3 and 7 days, alongside sample counts, outlier summaries, error plots and the complete classifier comparison.

| feature restored | CV gain | validation gain | gain CI low | gain CI high |
| --- | --- | --- | --- | --- |
| Title TF-IDF | -0.072 | -0.265 | -0.576 | -0.007 |
| Description TF-IDF | -0.078 | -0.115 | -0.612 | 0.370 |
| Title MiniLM | -0.077 | -0.293 | -0.555 | -0.050 |
| Description MiniLM | -0.005 | 0.143 | -0.205 | 0.508 |
| Task type | -0.039 | 0.011 | -0.062 | 0.080 |
| Priority | -0.002 | 0.129 | 0.029 | 0.258 |
| Assignee mean and median | 0.001 | 0.014 | -0.018 | 0.042 |
| Prior personal completion count | 0.043 | 0.111 | 0.023 | 0.216 |
| Prior global completion count | 0.021 | 0.028 | 0.011 | 0.045 |
| Description availability | 0.035 | -0.011 | -0.080 | 0.066 |
| Title word count | -0.000 | 0.007 | -0.001 | 0.015 |
| Description word count | -0.000 | 0.001 | -0.018 | 0.015 |
| Project | 0.035 | 0.002 | -0.027 | 0.031 |
| Work-start calendar | 0.045 | -0.220 | -0.433 | -0.025 |
| Creation-to-start age | -0.013 | -0.047 | -0.201 | 0.094 |
| Hybrid vs TF-IDF | -0.093 | -0.149 | -0.678 | 0.418 |
| Hybrid vs MiniLM | -0.137 | -0.307 | -0.820 | 0.258 |

[Executed notebook](data_quality_and_predictability_analysis.ipynb)
