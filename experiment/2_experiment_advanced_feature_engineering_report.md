# Experiment 2 · Which extra inputs help predict task duration?

**Keep the training median (E0) as the reference. The candidate did not meet the 0.5-day improvement rule.**

**Earlier periods.** FE8 (Combine FE1, FE3) ranked first. It saved 0.009 days against FE0 and beat it in 3 of 5 periods. On 231 later tasks the error changed by +0.003 days. Positive means worse. FE8 tested the qualifying changes together.

We used [cleaned_data_max30days.csv](../artifacts/preprocessing/cleaned_data_max30days.csv). Of 1,296 tasks, 1,063 were eligible for training. Two had no known finish by the training cutoff. This file was filtered using actual duration before splitting. Scores describe retained tasks and may look better than future performance. The file calls work start prediction_at. We validated it against actual_start_date and kept the time of day.

FE8_M3 missed by 1.899 days on average on the 227 tasks that finished before the cutoff. When we included the 4 tasks that finished later, the average error was 2.033 days. Only four of the 231 tasks took over 20 days. Both groups come from the same start period and overlap.

[Run the notebook](2_experiment_advanced_feature_engineering.ipynb) · [Detailed results](2_experiment_advanced_feature_engineering_results/summary.csv) · [Run settings](2_experiment_advanced_feature_engineering_results/run.json)

## Training and scoring counts

| period | training | scored |
| --- | --- | --- |
| 1 | 173 | 177 |
| 2 | 346 | 180 |
| 3 | 528 | 174 |
| 4 | 704 | 174 |
| 5 | 879 | 183 |
| validation | 1063 | 231 |

## What we changed

Each row tests one change to the original inputs (FE0) unless it is a combined run. M3 uses group medians. M4 uses boosted trees as a separate check. Both estimate chances for the same three duration groups with boundaries at 2 and 10 days.

| Run | Change |
| --- | --- |
| FE0 | Original F4 inputs |
| FE1 | Remove similar-task history |
| FE2 | Recent assignee medians (5, 10, 20 tasks) and daily completion rates (7, 30, 60, 90 days) |
| FE3 | Past share over 2, 10 and 20 days for the assignee and over 10 and 20 days for project and type |
| FE4 | Typical duration for five pairs of assignee, type, project and priority |
| FE5 | Assignee and project trends from the last 10 completed tasks |
| FE6 | Project and overall completion rates over 7, 30, 60 and 90 days |
| FE7 | Six counts of patterns in verified titles and descriptions |
| FE8 | Combine FE1, FE3 |

## Choose using earlier tasks only

We ranked M3 by its average error across five time periods, giving each period equal weight. A change could join FE8 if it reduced average error and won at least three periods. We only run FE8 when at least two changes qualify. This rule screens ideas and does not establish a reliable gain.

| Run | Average error | Days saved vs FE0 | Periods won |
| --- | --- | --- | --- |
| FE8 | 1.982 | 0.009 | 3 |
| FE3 | 1.983 | 0.009 | 3 |
| FE1 | 1.988 | 0.004 | 3 |
| FE0 | 1.991 | 0.000 | 0 |
| FE5 | 1.993 | -0.002 | 3 |
| FE2 | 1.994 | -0.003 | 2 |
| FE4 | 2.010 | -0.019 | 1 |
| FE7 | 2.011 | -0.019 | 1 |
| FE6 | 2.155 | -0.163 | 1 |

We fixed **FE8_M3** before scoring the later tasks. Its gain over FE0_M3 on all 231 tasks was -0.003 days (95% range -0.093 to +0.092).

## Errors in days

| Model | Five-fold MAE | 227 MAE | 231 MAE | 231 RMSE | 231 bias | Over 20 days MAE (4 tasks) |
| --- | --- | --- | --- | --- | --- | --- |
| E0 | 2.029 | 2.101 | 2.250 | 4.550 | -1.747 | 21.175 |
| FE0_M3 | 1.991 | 1.895 | 2.030 | 4.182 | -1.475 | 20.897 |
| FE1_M3 | 1.988 | 1.912 | 2.048 | 4.219 | -1.555 | 21.003 |
| FE2_M3 | 1.994 | 1.873 | 2.010 | 4.175 | -1.501 | 20.880 |
| FE3_M3 | 1.983 | 1.885 | 2.016 | 4.138 | -1.512 | 20.606 |
| FE4_M3 | 2.010 | 1.916 | 2.051 | 4.182 | -1.437 | 20.867 |
| FE5_M3 | 1.993 | 1.909 | 2.046 | 4.211 | -1.556 | 21.144 |
| FE6_M3 | 2.155 | 1.939 | 2.080 | 4.261 | -1.545 | 20.898 |
| FE7_M3 | 2.011 | 1.908 | 2.042 | 4.166 | -1.467 | 20.978 |
| FE8_M3 | 1.982 | 1.899 | 2.033 | 4.196 | -1.570 | 20.758 |

### Check with boosted trees

| Model | Five-fold MAE | 227 MAE | 231 MAE | 231 RMSE | 231 bias | Over 20 days MAE (4 tasks) |
| --- | --- | --- | --- | --- | --- | --- |
| FE0_M4 | 1.991 | 1.900 | 2.033 | 4.203 | -1.434 | 20.963 |
| FE1_M4 | 1.981 | 1.899 | 2.036 | 4.209 | -1.544 | 21.038 |
| FE2_M4 | 1.996 | 1.873 | 2.010 | 4.187 | -1.479 | 20.921 |
| FE3_M4 | 1.997 | 1.876 | 2.004 | 4.126 | -1.475 | 20.592 |
| FE4_M4 | 2.019 | 1.904 | 2.038 | 4.198 | -1.399 | 20.923 |
| FE5_M4 | 2.001 | 1.889 | 2.024 | 4.197 | -1.514 | 21.200 |
| FE6_M4 | 2.180 | 1.952 | 2.095 | 4.296 | -1.519 | 21.014 |
| FE7_M4 | 2.021 | 1.911 | 2.043 | 4.169 | -1.443 | 21.016 |
| FE8_M4 | 1.978 | 1.891 | 2.026 | 4.191 | -1.548 | 20.828 |

Recent rates use only completions in the frozen training window. More than 90 days after the cutoff all these rates are zero, even if the team is busy. We cannot tell how many tasks were open or blocked. Text patterns are rough clues about scope. They do not measure actual effort.

## How much confidence should we have?

Against E0, FE8_M3 won 2 of 5 earlier periods. Positive gains mean less error. Resampling whole start weeks gave a gain of +0.202 days (95% range +0.093 to +0.346) on 227 tasks and +0.217 days (95% range +0.117 to +0.356) on 231. Using two-week blocks on 227 tasks gave +0.202 days (95% range +0.093 to +0.319).

We borrowed the earlier Phase 4 rule for this filtered group of tasks. It requires wins in at least four periods and a lower weekly bound above 0.5 days on the 227 tasks. A range crossing zero leaves open the possibility that E0 performs better. The ranges apply to these fitted models and dates. We have examined these tasks before, so we still need a fresh test.

MAE is the average size of a miss in days. RMSE gives more weight to large misses. Negative bias means predictions were too short on average. We measured elapsed time from recorded work start to resolution, including any waiting. We cannot judge reliability above 30 days from the filtered file.

## Charts

![1 cv gain vs FE0](2_experiment_advanced_feature_engineering_results/plots/1_cv_gain_vs_FE0.png)

![2 mae](2_experiment_advanced_feature_engineering_results/plots/2_mae.png)

![3 bias gt20](2_experiment_advanced_feature_engineering_results/plots/3_bias_gt20.png)

## Reproduce the comparison

Run the linked notebook from this repository with the project environment and the original local data, work-start evidence, embedding cache and the archived previous results. The five training periods move forward in time. Only earlier training completions supply historical durations. The historical holdout and prospective test stay separate.

[Errors by group](2_experiment_advanced_feature_engineering_results/groups.csv) · [Paired comparisons](2_experiment_advanced_feature_engineering_results/gains.csv) · [Training periods](2_experiment_advanced_feature_engineering_results/folds.csv) · [Evaluation rules](../TRAINING_EVALUATION_STRATEGY.md#L214)
