# Ridge model improvement and validation

**Training CV selected L1** (T12 Ridge with log1p target). It averaged **6.254 days** across five folds and scored **4.629 days** on the reused validation cohort. The median scored **4.818 days** and the incumbent A3 scored **4.635 days**. The paired gain versus A3 was **+0.006 days** (weekly 95% interval [-0.045, +0.059]).

Keep the unfiltered median as the reference estimator and maintain A3 as the incumbent learned challenger. The CV-selected result does not clear the inherited 0.5-day practical screen.

## 1–3. Why Ridge improved and what the target treatments contributed

A3 reproduced every earlier validation prediction. It beat the median in 4/5 folds and improved validation MAE by 3.81%. The matched contrasts separate the two ways of reducing influence from long durations within this fixed Ridge design. Positive paired gain means lower MAE. A2V and A3V fit on filtered rows with vocabulary and IDF fitted on all fit-window text, which isolates refitting the lexical preprocessing at the selected baseline settings.

| Setting | Fitted targets | Affected n (%) | CV MAE | Validation MAE |
| --- | --- | ---: | ---: | ---: |
| A0 | all / raw | 0 (0.0%) | 8.874 | 10.125 |
| A1 | all / log1p | 0 (0.0%) | 6.544 | 5.164 |
| A2 | iqr / raw | 146 (14.9%) | 6.350 | 4.647 |
| A3 | iqr / log1p | 146 (14.9%) | 6.265 | 4.635 |
| A4 | winsor / raw | 146 (14.9%) | 6.648 | 5.211 |
| A5 | winsor / log1p | 146 (14.9%) | 6.359 | 4.779 |
| A2V | A2 with all-fit vocabulary and IDF | 146 (14.9%) | 6.359 | 4.652 |
| A3V | A3 with all-fit vocabulary and IDF | 146 (14.9%) | 6.274 | 4.642 |

IQR and winsorization use the same fit-only 1.5×IQR fences per window. Winsorization changes labels while retaining text rows. The contrast between raw and log1p depends on whether the upper tail is kept. The table measures that interaction directly. Fewer extreme labels or a compressed target can keep squared-loss regression from forecasting too much duration for the many short tasks.

On log1p, IQR removal gained 0.530 validation days, with 0.522 days of gain when vocabulary and IDF were held fixed. This points to removing fit rows as the main driver in that comparison. Log1p gained 4.960 days with all fit rows and 0.012 days after IQR removal. The latter paired interval includes zero.

| Matched change | CV gain | Validation gain and weekly 95% interval |
| --- | ---: | --- |
| Log1p with all rows | +2.330 | +4.960 days [+3.830, +6.180] |
| Log1p with IQR rows | +0.085 | +0.012 days [-0.078, +0.101] |
| Log1p with winsorized targets | +0.289 | +0.433 days [+0.205, +0.635] |
| IQR filtering on raw terms | +2.523 | +5.478 days [+4.135, +6.901] |
| IQR filtering on log terms | +0.279 | +0.530 days [+0.184, +0.858] |
| Winsorization on raw terms | +2.226 | +4.913 days [+3.780, +6.190] |
| Winsorization on log terms | +0.185 | +0.386 days [+0.173, +0.604] |
| Drop rows with frozen all-fit vocabulary, raw | +2.515 | +5.473 days [+4.129, +6.891] |
| Drop rows with frozen all-fit vocabulary, log1p | +0.270 | +0.522 days [+0.177, +0.845] |
| Refit vocabulary after filtering, raw | +0.008 | +0.005 days [-0.013, +0.025] |
| Refit vocabulary after filtering, log1p | +0.009 | +0.007 days [-0.007, +0.022] |

## 4–5. Predictive features and noise

All F1–F15 fits use the regime and target scale selected from A0–A5 by training CV (**A3**). F15 also removes description information from retrieval. Frozen MiniLM retrieval uses K=20 from the prior phase. Numeric scaling and weighting comparisons are controlled sensitivity checks. Relative term-block weights also change effective Ridge regularization.

The strongest matched feature gains on both CV and validation were **Add title TF-IDF to description TF-IDF** (+0.146 validation days), **Add all description inputs** (+0.042 validation days), **Add description TF-IDF to title TF-IDF** (+0.019 validation days).
Additions that raised MAE on both evaluations included historical aggregates with TF-IDF, similarity with TF-IDF, assignee history with remaining groups, similarity with remaining groups.

| Feature addition | CV gain | Validation gain |
| --- | ---: | ---: |
| Add description TF-IDF to title TF-IDF | +0.030 | +0.019 |
| Add title TF-IDF to description TF-IDF | +0.048 | +0.146 |
| Add counts to TF-IDF | -0.004 | +0.010 |
| Add type, priority and calendar to TF-IDF | -0.011 | +0.005 |
| Add historical aggregates to TF-IDF | -0.032 | -0.006 |
| Add similarity to TF-IDF | -0.004 | -0.005 |
| Add assignee history to remaining groups | -0.006 | -0.008 |
| Add similarity to remaining groups | -0.012 | -0.006 |
| Add all description inputs | +0.045 | +0.042 |

## 6. Error concentration and task groups

For L1, tasks above 20 days account for **55.6%** of absolute error across 13 issues. The 107 tasks at one day or less account for **7.1%**. The longest group's mean prediction was 1.32 days against 41.92 actual days. This group was underpredicted in 100.0% of cases.

| Actual days | n (%) | MAE | RMSE | Median MAE | Gain | Under / over | Error share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–1 | 107 (52.2%) | 0.626 | 0.814 | 0.575 | -0.051 | 18.7% / 81.3% | 7.1% |
| >1–3 | 37 (18.0%) | 0.923 | 1.109 | 0.933 | +0.009 | 86.5% / 13.5% | 3.6% |
| >3–7 | 23 (11.2%) | 2.773 | 3.061 | 3.401 | +0.628 | 95.7% / 4.3% | 6.7% |
| >7–20 | 25 (12.2%) | 10.245 | 11.098 | 11.145 | +0.900 | 100.0% / 0.0% | 27.0% |
| >20 | 13 (6.3%) | 40.605 | 54.103 | 41.146 | +0.541 | 100.0% / 0.0% | 55.6% |

Highest MAE among type, priority and type–priority groups with 20 or more issues was observed for Improvement / Normal (9.89 days, n=40), Improvement (8.78 days, n=53), Normal (5.10 days, n=151).

4 observed marginal category levels have fewer than 10 IQR fit examples. Their errors are descriptive. Type and priority counts are imbalanced, and the small strata cannot identify label quality as a causal explanation for error. Verified snapshot labels are standardized through the existing mappings. The detailed CSV separates seen versus unseen verified identities, insufficient prior completions, unavailable identities and verified blank versus present descriptions.
The label crosswalk found 0 standardized levels with multiple spelling or label forms in the replayed snapshots. Recovery may already normalize some tracker-native labels.

The selected model's worst individual miss was 157.66 days.

## 7. Two-stage results

The best two-stage design by CV was **P7H**, with CV MAE 6.268 and validation MAE 5.187. It won 4/5 folds against the median and 3/5 against A3. Its validation gain against the matched direct Ridge P0 was +0.254 days [-0.264, +0.656]. It falls short of the predeclared two-stage consistency checks.

The fitted logistic classifier routes to short or long Ridge experts at probability 0.5 for hard gating. The weighted variant averages expert point forecasts using the predicted probability. That average is a heuristic for MAE. The gate never receives the score row’s actual duration. Sparse long-class examples and missed long cases limit the hard gate; weighted predictions can raise forecasts for many short issues.

| Threshold | Val long n | Predicted long n | ROC AUC | AP | Long recall | Brier | Hard MAE | Weighted MAE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 98 | 74 | 0.617 | 0.607 | 0.429 | 0.243 | 6.112 | 6.074 |
| 3 | 61 | 20 | 0.597 | 0.437 | 0.180 | 0.206 | 5.352 | 6.213 |
| 7 | 38 | 4 | 0.574 | 0.237 | 0.000 | 0.156 | 5.187 | 6.374 |

## 8–9. Reliability, overfitting and leakage

| Setting | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Validation gain vs. median | Weekly 95% interval | Two-week 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Median | 6.447 | 7.638 | 5.815 | 7.570 | 4.265 | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] |
| A3 | 6.408 | 7.659 | 5.783 | 7.331 | 4.144 | +0.184 | [+0.071, +0.289] | [+0.064, +0.290] |
| L1 | 6.408 | 7.610 | 5.760 | 7.330 | 4.163 | +0.190 | [+0.060, +0.310] | [+0.049, +0.323] |
| P7H | 6.406 | 7.598 | 5.594 | 7.473 | 4.266 | -0.369 | [-0.960, +0.082] | [-0.872, +0.065] |
| P0 | 6.591 | 8.151 | 5.962 | 7.665 | 4.914 | -0.622 | [-1.135, -0.116] | [-1.133, -0.126] |
| C1 | 6.414 | 7.592 | 5.757 | 7.387 | 4.159 | +0.186 | [+0.055, +0.308] | [+0.044, +0.321] |

Intervals use 5,000 paired draws from 29 occupied UTC start weeks, with 15 two-week blocks for sensitivity. Draws pool issue loss rather than giving every period equal weight. The intervals describe fixed predictions on a previously inspected cohort and do not adjust for multiple comparisons. A positive interval on these rows is evidence of paired development improvement, with prospective reliability still unverified.

The selected model's common-population training MAE was 6.488 days. Its validation R² was -0.073 and its Spearman correlation was +0.239. Compare training versus validation with care because the two chronological periods have different outcome distributions. Shared CV folds guide the staged search, so the winning CV score can be optimistic. Calibration itself uses three nested chronological splits inside each fit period. 2 configurations had a convergence warning in training CV and were ineligible for selection. The available leakage checks passed.

OOF residual calibration changed CV MAE by -0.008 days of gain and validation MAE by -0.003. All tuning uses controlled one-factor screens on training folds. The tuned setting uses alpha 1, title weight 1 and description weight 2. The full ranking includes the matched Huber and median-quantile alternatives and the numerical scaling controls.

[Course notes on split roles and regularization, pp. 9 and 17](../../research/papers/Training%20and%20Evaluation.pdf) · [HuberRegressor documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.HuberRegressor.html)

## 10. Next investigation

Freeze the incumbent and one prespecified challenger before the prospective comparison. Verify work-start feature coverage and label maturity for every enrolled issue. Include the predeclared small-gain threshold, the paired comparison against both baselines, and tail error reporting. The existing completed-only Jira subset leaves the long-task mechanism unresolved. Better contemporaneous coverage is needed to investigate it.

## Artifacts

[Ranked metrics](experiment_results.csv) · [Validation predictions and residuals](validation_predictions.csv) · [Feature ablation](feature_ablation.csv) · [Matched effects](matched_effects.csv) · [Folds](fold_metrics.csv) · [Segments](segment_metrics.csv) · [Largest errors](largest_validation_errors.csv) · [Classifier metrics](classification_metrics.csv) · [Category counts](category_audit.csv) · [Verified label crosswalk](verified_label_crosswalk.csv) · [Leakage audit](leakage_audit.md) · [Protocol](protocol.json)
