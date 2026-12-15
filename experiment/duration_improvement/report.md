# Work-start duration improvement experiments

Retain the unfiltered training median as the reference estimator.
The 205-issue median baseline scored **4.818 days MAE** and **6.347 days mean CV MAE**. The prespecified CV challenger **B2 Ridge both / iqr / log1p** scored **4.635 days** on validation (+3.81% vs. the median) and beat it in **4/5** folds. Its paired validation gain was +0.184 days (95% weekly interval [+0.071, +0.289]).


Training CV selected **B2 Ridge both / iqr / log1p**. The lowest observed validation MAE came from **B2 Ridge both / iqr / log1p** at 4.635 days. 33/106 configurations beat the unfiltered median on validation and 14/106 beat it in at least four training folds. The lowest observed validation score is an exploratory comparison across all tried settings.

## Questions from the experiment brief

- **Absolute-error objectives.** Across matched absolute-vs-squared tree fits, 12/12 improved mean CV MAE and 12/12 improved validation MAE. Median validation gain was +1.726 days. Each pair holds depth, feature group, seed, estimator count and fitting rows fixed. Quantile regression and Ridge comparisons also change regularization and estimator.
- **Feature groups.** The absolute-loss structured CV leader was **E8 xgboost absolute depth=2 / all / raw**. The selected text extension was **E10 Text counts + TF-IDF / all / raw**. The all-feature design scored 6.306 mean CV MAE and 4.694 validation MAE. Text representations provided the largest matched validation gains among tested additions. Historical and similarity gains were smaller and sensitive to the inputs already present. The controlled addition table gives the paired differences.
- **Historical similarity.** The CV-selected retrieval design **E4 minilm K=20 / all / raw** scored 6.380 mean CV MAE and 4.799 validation MAE (+0.40% vs. the global median). The matched additions below show the incremental effect of similarity conditional on the other inputs.
- **Training-only IQR.** 28/53 improved mean CV MAE and 16/53 improved validation MAE. Median validation gain was -0.020 days. The outer upper fence was 9.880 days with 834/980 rows retained for fitting. All 205 validation and all 980 training rows are scored under both regimes. Historical reference pools retain legitimate prior outcomes in both regimes.
- **Target scale.** Across raw/log1p pairs, 11/16 improved mean CV MAE and 6/16 improved validation MAE. Median validation gain was -0.002 days. Forecasts are inverse transformed and floored at zero before scoring in days.

## Training-CV leaders by experiment

| Experiment | CV-selected setting | Mean CV MAE ± SD | Train MAE | Val MAE | Val RMSE | Val R² | Spearman | Gain | Fold wins | Fit s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B2 | Ridge both, iqr, log1p | 6.265 ± 1.399 | 6.580 | 4.635 | 14.226 | -0.073 | +0.275 | +3.81% | 4/5 | 0.001 |
| E10 | Text counts + TF-IDF, all, log1p | 6.296 ± 1.459 | 6.951 | 4.710 | 14.303 | -0.085 | +0.192 | +2.26% | 3/5 | 0.012 |
| E12H | Text + similarity, all, raw | 6.299 ± 1.463 | 6.936 | 4.700 | 14.286 | -0.082 | +0.178 | +2.45% | 3/5 | 0.014 |
| E12 | History + text + similarity, all, log1p | 6.303 ± 1.458 | 6.948 | 4.699 | 14.278 | -0.081 | +0.255 | +2.48% | 4/5 | 0.016 |
| E12S | History + text, all, raw | 6.311 ± 1.480 | 6.936 | 4.701 | 14.276 | -0.081 | +0.204 | +2.43% | 4/5 | 0.015 |
| E10C | Text counts and missingness, all, raw | 6.327 ± 1.390 | 7.028 | 4.851 | 14.311 | -0.086 | +0.019 | -0.68% | 4/5 | 0.005 |
| E5 | Quantile both alpha=0.001, iqr, raw | 6.332 ± 1.456 | 6.909 | 4.727 | 14.337 | -0.090 | +0.138 | +1.89% | 3/5 | 0.042 |
| E11S | Similarity, iqr, raw | 6.336 ± 1.414 | 7.064 | 4.819 | 14.429 | -0.104 | +0.059 | -0.00% | 3/5 | 0.006 |
| E9 | Category + assignee history, all, raw | 6.336 ± 1.400 | 7.014 | 4.809 | 14.335 | -0.090 | -0.013 | +0.20% | 3/5 | 0.008 |
| E7 | boosting absolute depth=4, iqr, raw | 6.341 ± 1.375 | 7.037 | 4.832 | 14.424 | -0.104 | +0.082 | -0.28% | 2/5 | 0.045 |
| E11 | History + similarity, iqr, raw | 6.342 ± 1.416 | 7.064 | 4.807 | 14.406 | -0.101 | +0.185 | +0.24% | 4/5 | 0.009 |
| E0 | Global median, all, raw | 6.347 ± 1.396 | 7.118 | 4.818 | 14.370 | -0.095 | — | +0.00% | 0/5 | 0.000 |
| E8 | xgboost absolute depth=2, iqr, raw | 6.348 ± 1.393 | 7.092 | 4.846 | 14.481 | -0.112 | -0.006 | -0.56% | 1/5 | 0.005 |
| E6 | forest absolute depth=2, iqr, log1p | 6.350 ± 1.398 | 7.102 | 4.840 | 14.459 | -0.109 | +0.084 | -0.46% | 1/5 | 0.080 |
| E1 | Type median, all, raw | 6.360 ± 1.393 | 7.105 | 4.830 | 14.352 | -0.093 | +0.036 | -0.24% | 0/5 | 0.000 |
| E9C | Category history, iqr, raw | 6.363 ± 1.389 | 7.084 | 4.855 | 14.447 | -0.107 | -0.126 | -0.75% | 2/5 | 0.006 |
| E4 | minilm K=20, all, raw | 6.380 ± 1.348 | 7.105 | 4.799 | 14.212 | -0.071 | +0.227 | +0.40% | 2/5 | 0.000 |
| E3 | tfidf K=20, all, raw | 6.386 ± 1.237 | 7.224 | 4.834 | 14.052 | -0.047 | +0.264 | -0.33% | 2/5 | 0.000 |
| E4H | hybrid K=20, all, raw | 6.396 ± 1.240 | 7.233 | 4.853 | 14.091 | -0.053 | +0.212 | -0.71% | 2/5 | 0.000 |
| B1 | Global mean, iqr, raw | 6.411 ± 1.397 | 7.211 | 4.861 | 14.198 | -0.069 | — | -0.88% | 1/5 | 0.000 |
| E2 | Type + priority median, iqr, raw | 6.433 ± 1.475 | 7.096 | 4.827 | 14.422 | -0.103 | +0.146 | -0.18% | 1/5 | 0.000 |

MAE and RMSE are in elapsed days. Spearman is undefined for constant forecasts. Fit seconds measure estimator fitting and matrix assembly. The shared feature preparation and MiniLM encoding times are recorded separately. Fold SD describes variation across overlapping windows.

## Controlled feature additions

| Added inputs | CV MAE gain (days) | Validation MAE gain (days) |
| --- | ---: | ---: |
| Category history | -0.009 | -0.026 |
| Assignee history | +0.046 | +0.036 |
| Text counts and missingness | +0.046 | -0.032 |
| TF-IDF beyond text counts | +0.022 | +0.145 |
| MiniLM beyond text counts | +0.009 | +0.121 |
| Hybrid beyond text counts | -0.026 | +0.145 |
| Similarity beyond structured inputs | +0.027 | +0.081 |
| Similarity beyond history | -0.019 | +0.031 |
| Text beyond history and similarity | +0.049 | +0.083 |
| History beyond text and similarity | -0.008 | +0.006 |
| Similarity beyond history and text | +0.005 | +0.007 |
| History and similarity beyond text | -0.001 | +0.012 |

## Target and IQR interaction for the CV challenger

| Fit regime | Raw validation MAE | Log1p validation MAE |
| --- | ---: | ---: |
| all | 10.125 | 5.164 |
| iqr | 4.647 | 4.635 |

## Weekly paired uncertainty

Five thousand paired cluster draws resample 29 occupied UTC start weeks. The sensitivity analysis uses 15 nonoverlapping two-week blocks. Estimates pool issue losses within each draw and condition on fixed fitted models and cohort. Dependence across blocks and selection uncertainty remain. The Phase 4 practical screen requires at least four fold wins and the weekly lower gain bound above 0.5 days. This report also requires a positive two-week lower bound for a recommendation to advance.

| CV challenger | Paired gain | Weekly 95% interval | Two-week 95% interval |
| --- | ---: | ---: | ---: |
| B2 Ridge both / iqr / log1p | +0.184 | [+0.071, +0.289] | [+0.064, +0.290] |
| B2 Ridge title / iqr / log1p | +0.165 | [+0.049, +0.277] | [+0.051, +0.275] |
| E10 Text counts + TF-IDF / all / log1p | +0.109 | [+0.036, +0.191] | [+0.038, +0.193] |

## Validation error by duration

| Actual days | Tasks | Median MAE | CV challenger MAE | Challenger RMSE | Mean actual | Mean prediction | Overprediction | Underprediction | Gain vs median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–1 | 107 | 0.575 | 0.613 | 0.769 | 0.240 | 0.779 | 86.9% | 13.1% | -0.038 |
| >1–3 | 37 | 0.933 | 0.915 | 1.096 | 1.708 | 0.847 | 10.8% | 89.2% | +0.018 |
| >3–7 | 23 | 3.401 | 2.774 | 3.044 | 4.176 | 1.438 | 4.3% | 95.7% | +0.627 |
| >7–14 | 17 | 9.395 | 8.166 | 8.694 | 10.170 | 2.003 | 0.0% | 100.0% | +1.228 |
| >14–20 | 8 | 14.865 | 14.910 | 14.980 | 15.640 | 0.730 | 0.0% | 100.0% | -0.045 |
| >20 | 13 | 41.146 | 40.678 | 54.126 | 41.921 | 1.243 | 0.0% | 100.0% | +0.468 |

The CV challenger changed MAE by -0.038 days of gain for the 107 tasks lasting up to one day and +0.468 days for the 13 tasks above 20 days. Positive values mean lower MAE. Small groups are descriptive. The segment CSV covers all configurations, type, priority, assignee history and description status.

## Cohort and limitations

The fitting and validation membership comes from the frozen Phase 4 C-Subset. It includes verified mature Jira cases, including title-only tasks. Coverage depends on available revision evidence and is associated with duration. Completed-only data and the fixed maturity policy can underrepresent long-running work. The project and category mix also limit transfer. Absolute-error objectives favor conditional medians, and improving MAE alone can leave large misses in the long-duration tail.

Text and historical results apply to verified work-start inputs. Assignee histories use a single reviewed project-scoped identity namespace. The available archives lack complete assignment, status and open-task populations for active workload. The historical store is frozen to fitting rows in each window, which excludes validation labels even when a preceding validation task has already resolved. Model-family and feature searches share the same training folds, so CV ranks may be optimistic. MiniLM pretraining overlap with issue text is unknown. Both protected test cohorts were excluded.

## Reproduction and audit

[Leakage audit](leakage_audit.md) · [All metrics](experiment_results.csv) · [Folds](fold_metrics.csv) · [Matched comparisons](matched_comparisons.csv) · [Segments](segment_metrics.csv) · [Paired intervals](paired_intervals.csv) · [Run protocol](protocol.json) · [Validation MAE plot](plots/validation_mae.png) · [Ablations plot](plots/feature_ablation.png)
