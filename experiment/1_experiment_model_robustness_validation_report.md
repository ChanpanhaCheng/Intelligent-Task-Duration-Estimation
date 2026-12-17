# Experiment 1 · Do the predictions hold up when late tasks finish?

**Keep the training median (E0) as the reference. The candidate did not meet the 0.5-day improvement rule.**

We used [cleaned_data_max30days.csv](../artifacts/preprocessing/cleaned_data_max30days.csv). Of 1,296 tasks, 1,063 were eligible for training. Two had no known finish by the training cutoff. This file was filtered using actual duration before splitting. Scores describe retained tasks and may look better than future performance. The file calls work start prediction_at. We validated it against actual_start_date and kept the time of day.

M4 missed by 1.900 days on average on the 227 tasks that finished before the cutoff. When we included the 4 tasks that finished later, the average error was 2.033 days. Only four of the 231 tasks took over 20 days. Both groups come from the same start period and overlap.

[Run the notebook](1_experiment_model_robustness_validation.ipynb) · [Detailed results](1_experiment_model_robustness_validation_results/summary.csv) · [Run settings](1_experiment_model_robustness_validation_results/run.json)

## Training and scoring counts

| period | training | scored |
| --- | --- | --- |
| 1 | 173 | 177 |
| 2 | 346 | 180 |
| 3 | 528 | 174 |
| 4 | 704 | 174 |
| 5 | 879 | 183 |
| validation | 1063 | 231 |

## The six forecasts

E0 always predicts the training median. Ridge is a linear model. M1 is the earlier XGBoost model. E6-median combines two duration groups. M3 and M4 estimate the chance of each of three groups (up to 2 days, over 2 through 10, over 10). M3 uses group medians and M4 uses boosted trees. Both combine the group estimates into one forecast. M4 was chosen in the earlier training comparison.

## Errors in days

| Model | Five-fold MAE | 227 MAE | 231 MAE | 231 RMSE | 231 bias | Over 20 days MAE (4 tasks) |
| --- | --- | --- | --- | --- | --- | --- |
| E0 | 2.029 | 2.101 | 2.250 | 4.550 | -1.747 | 21.175 |
| Ridge | 2.012 | 1.913 | 2.043 | 4.001 | -1.041 | 20.018 |
| M1 | 2.029 | 2.014 | 2.161 | 4.409 | -1.624 | 20.727 |
| E6-median | 1.985 | 1.953 | 2.090 | 4.206 | -1.246 | 20.506 |
| M3 | 1.991 | 1.895 | 2.030 | 4.182 | -1.475 | 20.897 |
| M4 | 1.991 | 1.900 | 2.033 | 4.203 | -1.434 | 20.963 |

On all 231 tasks, the difference in average error between M3 and M4 was 0.003 days. On tasks over 20 days, M4's bias was -20.96 days. These four tasks accounted for 17.9% of M4's total absolute error.

## Same 265 tasks, different training data

This separate check keeps all 265 earlier validation tasks, including those excluded from the new CSV. E0 and M4 are the previous forecasts. The filtered columns use the new training file. All columns show average absolute error in days.

| group | n | E0 | M4 | filtered_median | filtered_M4 |
| --- | --- | --- | --- | --- | --- |
| All | 265 | 8.439 | 7.753 | 8.469 | 8.147 |
| Retained | 231 | 2.245 | 2.132 | 2.250 | 2.033 |
| Excluded | 34 | 50.522 | 45.941 | 50.727 | 49.688 |
| Up to 30 days | 247 | 3.242 | 3.089 | 3.259 | 3.044 |
| Over 30 days | 18 | 79.759 | 71.749 | 79.964 | 78.174 |

On the same 265 tasks, the new M4 changed average error by +0.395 days per task relative to the earlier M4 (weekly 95% range +0.022 to +0.756). Positive means more error. The CSV removed 34 validation tasks, including 16 that lasted 30 days or less. The scores cannot isolate the effect of the 30-day cutoff. This is a retrospective check. We made no model choices from these 265 scores.

[Matched forecasts](1_experiment_model_robustness_validation_results/matched_forecasts.csv) · [Paired ranges](1_experiment_model_robustness_validation_results/matched_intervals.csv)

## How much confidence should we have?

Against E0, M4 won 3 of 5 earlier periods. Positive gains mean less error. Resampling whole start weeks gave a gain of +0.201 days (95% range +0.027 to +0.409) on 227 tasks and +0.217 days (95% range +0.050 to +0.417) on 231. Using two-week blocks on 227 tasks gave +0.201 days (95% range +0.028 to +0.396).

We borrowed the earlier Phase 4 rule for this filtered group of tasks. It requires wins in at least four periods and a lower weekly bound above 0.5 days on the 227 tasks. A range crossing zero leaves open the possibility that E0 performs better. The ranges apply to these fitted models and dates. We have examined these tasks before, so we still need a fresh test.

MAE is the average size of a miss in days. RMSE gives more weight to large misses. Negative bias means predictions were too short on average. We measured elapsed time from recorded work start to resolution, including any waiting. We cannot judge reliability above 30 days from the filtered file.

## Charts

![1 errors](1_experiment_model_robustness_validation_results/plots/1_errors.png)

![2 scatter](1_experiment_model_robustness_validation_results/plots/2_scatter.png)

![3 residuals](1_experiment_model_robustness_validation_results/plots/3_residuals.png)

![4 bands](1_experiment_model_robustness_validation_results/plots/4_bands.png)

![5 contribution](1_experiment_model_robustness_validation_results/plots/5_contribution.png)

![6 folds](1_experiment_model_robustness_validation_results/plots/6_folds.png)

![7 population](1_experiment_model_robustness_validation_results/plots/7_population.png)

![8 intervals](1_experiment_model_robustness_validation_results/plots/8_intervals.png)

## Reproduce the comparison

Run the linked notebook from this repository with the project environment and the original local data, work-start evidence, embedding cache and the archived previous results. The five training periods move forward in time. Only earlier training completions supply historical durations. The historical holdout and prospective test stay separate.

[Errors by group](1_experiment_model_robustness_validation_results/groups.csv) · [Paired comparisons](1_experiment_model_robustness_validation_results/gains.csv) · [Training periods](1_experiment_model_robustness_validation_results/folds.csv) · [Evaluation rules](../TRAINING_EVALUATION_STRATEGY.md#L214)
