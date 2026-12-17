# Experiment 5 · Can we give honest time ranges and long-task risk scores?

**M4-Mixture** beat the simple historical percentile baseline in **5 of 5 earlier periods** (0.930 vs 1.066 days upper pinball loss). On 231 later tasks it cut upper-bound pinball loss by **21.6%** (0.947 vs 1.207 days; weekly 95% CI **+0.102 to +0.432** days saved) while keeping M4's typical point estimate untouched (MAE 2.033 days). Adding chronological conformal calibration (**M4-Mixture+Cal**) improved coverage right onto the targets (79.7% for P80, 88.3% for P90) and lowered validation upper pinball loss slightly further to **0.942** days.

For long-task (>10 days) risk probabilities, **M4-Platt** beat the base-rate baseline in **5 of 5 earlier periods** and reached **0.333 PR-AUC** (nearly 5× the 0.069 base rate) with **0.0126** calibration error on 231 later tasks.

## Scope of this run

`cleaned_data_max30days.csv` contains 1,296 tasks (1,063 training, 227 mature validation, 231 all observed validation). M4's typical estimate (`q50`) and class probabilities come directly from Experiments 1 and 4; the additional quantile and risk classifiers (`GBR-Quantile`, `Linear-Quantile`, `BinaryLR-Platt`, `GB-Platt`) use leakage-free work-start tabular, TF-IDF, and strictly prior historical features built from the same CSV. Because this file was filtered to tasks up to 30 days before splitting, these scores describe retained tasks only and do not measure general performance beyond 30 days. The reserved prospective test remains untouched.

[Run the notebook](5_experiment_prediction_uncertainty_and_reliability.ipynb) · [CV quantiles](5_experiment_prediction_uncertainty_and_reliability_results/cv_quantiles.csv) · [Validation quantiles](5_experiment_prediction_uncertainty_and_reliability_results/validation_quantiles.csv) · [Saved predictions](5_experiment_prediction_uncertainty_and_reliability_results/predictions.csv)

## 1. Which range model worked best across 5 earlier periods?

Each model predicts four numbers per task: a lower bound (`P10`), a typical estimate (`P50`, kept at M4), an 80% planning bound (`P80`), and a 90% high-risk upper bound (`P90`). **Upper Pinball Loss** and **Winkler Score** combine accuracy and sharpness — lower is better. **Coverage** is the share of real tasks that finished within the bound (target: ~80% for P80, ~90% for P90).

| Model | CV Upper Pinball ↓ | CV P80 Cov | CV P90 Cov | Avg P80 (d) | Avg P90 (d) | CV Winkler ↓ | Periods beating baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M4-Mixture | 0.930 | 78.7% | 88.8% | 3.53 | 5.80 | 10.02 | 5/5 |
| M4-Mixture+Cal | 0.934 | 79.8% | 90.1% | 3.83 | 6.01 | 10.02 | 5/5 |
| GBR-Quantile | 0.957 | 77.3% | 87.1% | 3.15 | 5.17 | 10.53 | 5/5 |
| GBR-Quantile+Cal | 0.973 | 81.9% | 90.6% | 3.94 | 6.76 | 10.53 | 5/5 |
| Linear-Quantile | 1.050 | 78.5% | 90.3% | 3.48 | 6.64 | 11.38 | 4/5 |
| HistQuantile | 1.066 | 81.2% | 90.9% | 3.56 | 6.97 | 11.52 | 0/5 |
| Linear-Quantile+Cal | 1.072 | 80.9% | 88.9% | 4.05 | 6.05 | 11.41 | 2/5 |

## 2. Do the ranges hold up on the 231 later tasks?

| Model | P50 MAE ↓ | Upper Pinball ↓ | P80 Cov (80%) | P90 Cov (90%) | Avg P80 (d) | Avg P90 (d) | Winkler ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M4-Mixture | 2.033 | 0.947 | 76.6% | 87.0% | 3.49 | 6.10 | 10.57 |
| M4-Mixture+Cal | 2.033 | 0.942 | 79.7% | 88.3% | 3.79 | 6.31 | 10.51 |
| GBR-Quantile | 2.117 | 1.088 | 78.4% | 87.9% | 3.42 | 5.68 | 11.87 |
| GBR-Quantile+Cal | 2.033 | 1.069 | 82.7% | 92.6% | 4.14 | 8.10 | 11.70 |
| Linear-Quantile | 2.210 | 1.187 | 81.0% | 89.6% | 3.53 | 6.82 | 13.26 |
| HistQuantile | 2.250 | 1.207 | 81.0% | 89.6% | 3.62 | 6.83 | 13.36 |
| Linear-Quantile+Cal | 2.033 | 1.195 | 85.7% | 91.8% | 4.74 | 8.42 | 13.21 |

Weekly block bootstrap (5,000 draws) for **M4-Mixture** vs **HistQuantile** on Upper Pinball Loss saved: **+0.229 days** (95% CI +0.066 to +0.413) on 227 mature tasks, and **+0.260 days** (95% CI +0.102 to +0.432) on all 231 observed tasks. Because both 95% ranges stay strictly above zero, the improvement over the historical percentile baseline is statistically reliable on this dataset.

![Quantile accuracy and coverage](5_experiment_prediction_uncertainty_and_reliability_results/plots/1_quantile_comparison.png)

## 3. How do the ranges behave on Short, Medium, and Long tasks?

A good uncertainty model gives **tight** bounds to easy short tasks and **wider** bounds to harder medium/long tasks, rather than giving every task the same 6.83-day historical bound.

| Actual group | Tasks | Baseline P90 (d) | M4-Mixture+Cal P90 (d) | Baseline P90 Cov | M4-Mixture+Cal P90 Cov | Baseline Winkler ↓ | M4-Mixture+Cal Winkler ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short (<=2d) | 162 | 6.83 | 5.57 | 100.0% | 100.0% | 6.83 | 5.58 |
| Medium (>2-10d) | 53 | 6.83 | 6.89 | 84.9% | 73.6% | 9.16 | 11.19 |
| Long (>10d) | 16 | 6.83 | 11.93 | 0.0% | 18.8% | 93.44 | 58.13 |
| Extreme (>20d) | 4 | 6.83 | 10.53 | 0.0% | 0.0% | 156.78 | 123.47 |

- On **Short tasks (≤2d)**, `M4-Mixture+Cal` tightened the 90% upper bound from **6.83 → 5.57 days** while still covering **100%** of them.
- On **Long tasks (>10d)**, it expanded the 90% upper bound from **6.83 → 11.93 days**, cutting the Winkler penalty by **37.8%** (93.44 → 58.13) and covering 3 of 16 long tasks instead of 0.
- On **Extreme tasks (>20d)** (4 tasks), no model covered them within P90 because all 4 exceeded 20 days while the features could not distinguish them from shorter work.

![Coverage and width by group](5_experiment_prediction_uncertainty_and_reliability_results/plots/2_coverage_and_width_by_group.png)

![Prediction ranges across 231 validation tasks](5_experiment_prediction_uncertainty_and_reliability_results/plots/3_prediction_ranges.png)

## 4. Is the calibrated Long-Task (>10d) Risk Score trustworthy?

Instead of a noisy yes/no alarm, we calibrated the probability `P(duration > 10 days)` using chronological Platt scaling. Lower **Brier Score** and **ECE** (calibration error) are better; higher **PR-AUC** and **ROC-AUC** are better.

| Risk model | CV Brier ↓ | Val Brier ↓ | Val PR-AUC ↑ | Val ROC-AUC ↑ | Val ECE ↓ | CV wins vs Prior |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M4-Platt | 0.0448 | 0.0559 | 0.333 | 0.817 | 0.0126 | 5/5 |
| M4-Raw | 0.0452 | 0.0563 | 0.333 | 0.817 | 0.0191 | 5/5 |
| BalancedLR-Platt | 0.0458 | 0.0603 | 0.236 | 0.779 | 0.0193 | 4/5 |
| BinaryLR-Platt | 0.0462 | 0.0581 | 0.293 | 0.806 | 0.0301 | 5/5 |
| GB-Platt | 0.0468 | 0.0633 | 0.155 | 0.708 | 0.0103 | 4/5 |
| Prior | 0.0485 | 0.0647 | 0.069 | 0.500 | 0.0147 | 0/5 |
| BalancedLR-Raw | 0.0561 | 0.0962 | 0.236 | 0.779 | 0.1333 | 0/5 |

Grouping **M4-Platt** into three plain-language risk tiers on the 231 validation tasks:

| Risk tier | Tasks | Actual >10d tasks | Predicted risk | Actual >10d rate |
| --- | ---: | ---: | ---: | ---: |
| Low (<10%) | 171 | 3 | 3.6% | 1.8% |
| Medium (10-25%) | 52 | 10 | 15.8% | 19.2% |
| High (>=25%) | 8 | 3 | 35.9% | 37.5% |

Predicted risk matches real outcomes closely: **Low-risk** tasks finished within 10 days **98.2%** of the time (only 3 of 171 exceeded 10 days), while **13 of the 16** actual long tasks landed in the **Medium** or **High** risk tiers (which make up only 26% of all tasks). However, the weekly 95% bootstrap CI for Brier reduction vs Prior on 231 tasks is -0.0006 to +0.0207 (slightly crossing zero due to only 16 long tasks), so this risk score should be validated further on fresh prospective data.

![Risk calibration and risk tiers](5_experiment_prediction_uncertainty_and_reliability_results/plots/4_risk_calibration.png)

## 5. Recommendation

Adopt the **M4 + Uncertainty & Risk** output for planning instead of showing a single number alone:
- **Typical estimate (`P50`)**: Frozen M4 point prediction (protects short-task accuracy).
- **Planning buffer (`P80`) & High-risk upper bound (`P90`)**: `M4-Mixture+Cal` (honest ~80%/~90% coverage, 21.9% lower upper pinball loss than historical percentiles, tight on short tasks and wider on risky tasks).
- **Long-task risk tier (`>10 days`)**: `M4-Platt` (`Low <10%`, `Medium 10–25%`, `High ≥25%`).

Next step: Keep the reserved prospective test separate until fresh, unfiltered tasks are collected, and prioritize adding work-start delay features (active workload, blockers, dependencies, original estimate) to improve extreme-duration coverage.
