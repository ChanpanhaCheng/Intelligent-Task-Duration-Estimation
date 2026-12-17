# Experiment 4 · Can we predict long tasks without losing accuracy on short ones?

**C/GB/median** had the lowest average error across five earlier periods (1.938 days). On 231 later tasks M4 missed by 2.033 days on average. The selected alternative **C/GB/median** missed by 2.127 days.

The separate warning caught 12 of 16 tasks over 10 days and raised 48 false alarms. Check this trade-off on fresh tasks before using the warning for planning.

## Scope of this run

[cleaned_data_max30days.csv](../artifacts/preprocessing/cleaned_data_max30days.csv) contains 1,296 tasks. We trained on 1,063. Two more training tasks finished too late. The 227 validation tasks completed by the deadline are included in the 231 observed tasks. Only 4 of those ran over 20 days. We measure elapsed calendar days from work start to resolution.

The file was filtered by actual duration before splitting. Scores describe the retained tasks only. They cannot establish improvement over earlier results on a broader population or performance beyond 30 days.

[Run the notebook](4_experiment_duration_classification_and_routing.ipynb) · [All 140 setups](4_experiment_duration_classification_and_routing_results/ranking.csv) · [Full results](4_experiment_duration_classification_and_routing_results/validation.csv)

## 1. Which classifier recognized the tasks?

For this comparison, short means up to 2 days, medium means over 2 through 10 days, and long means over 10 days. Recall is the share of each group found correctly. Macro F1 gives each group equal weight and accounts for false alarms. Higher is better. Brier measures how far the three scores were from the actual group using a sum of squared errors. Lower is better.

| Classifier | Short recall | Medium recall | Long recall | Macro F1 | Balanced accuracy | Brier |
| --- | --- | --- | --- | --- | --- | --- |
| BalancedLR | 0.529 | 0.574 | 0.285 | 0.419 | 0.463 | 0.528 |
| BalancedRF | 0.636 | 0.344 | 0.443 | 0.412 | 0.474 | 0.568 |
| LR | 0.908 | 0.193 | 0.020 | 0.365 | 0.373 | 0.418 |
| GB | 0.974 | 0.130 | 0.020 | 0.359 | 0.374 | 0.413 |
| XGB | 0.978 | 0.081 | 0.000 | 0.322 | 0.353 | 0.416 |
| RF | 1.000 | 0.053 | 0.000 | 0.312 | 0.351 | 0.410 |
| CatBoost | 1.000 | 0.017 | 0.000 | 0.288 | 0.339 | 0.420 |
| Prior | 1.000 | 0.000 | 0.000 | 0.277 | 0.333 | 0.437 |

LR means logistic regression, RF means random forest, GB means gradient boosting and XGB means XGBoost. Prior always uses the training group frequencies. BalancedLR weights the three groups equally. BalancedRF draws equal numbers from each group for each tree. CatBoost used the same numeric inputs as the others.

Balancing logistic regression changed medium recall from 19.3% to 57.4%. Short recall changed from 90.8% to 52.9%. With the original way of combining predictions, average error changed from 1.991 to 2.660 days.

![Recall by group](4_experiment_duration_classification_and_routing_results/plots/1_recall.png)

## 2. Which boundaries and methods helped?

These two tables change one thing at a time. The numbers are average absolute errors in calendar days. The scoring groups always stay at 2 and 10 days, even when the model learns different groups. We use day errors to compare boundary choices because their class labels differ.

| Setting | All | Short | Medium | Long | Periods beating M4 |
| --- | --- | --- | --- | --- | --- |
| 1 and 3 | 2.007 | 0.724 | 3.459 | 12.902 | 2 |
| 1 and 7 | 2.020 | 0.752 | 3.356 | 13.304 | 2 |
| 2 and 10 | 1.991 | 0.693 | 3.464 | 13.010 | 0 |
| 3 and 14 | 1.988 | 0.655 | 3.535 | 13.234 | 3 |
| 3 and 20 | 2.016 | 0.696 | 3.556 | 13.074 | 2 |

The next table keeps the original boundaries and classifier. The median uses the middle of the combined distribution. Hard uses the most likely group's estimate. Threshold uses the long estimate when the long score reaches 0.30 and otherwise uses the more likely shorter group. Weighted averages the three estimates using their scores.

| Setting | All | Short | Medium | Long | Periods beating M4 |
| --- | --- | --- | --- | --- | --- |
| median | 1.991 | 0.693 | 3.464 | 13.010 | 0 |
| hard | 2.137 | 0.727 | 3.880 | 13.467 | 0 |
| threshold | 2.170 | 0.777 | 3.880 | 13.466 | 0 |
| weighted | 2.162 | 1.306 | 2.635 | 11.665 | 0 |

With the original classifier and boundaries, **median** had the lowest overall error. The next chart shows all combinations. Lower and farther left means less error.

![Trade-off across all setups](4_experiment_duration_classification_and_routing_results/plots/2_tradeoff.png)

## 3. Do the earlier results hold up?

M4 uses boundaries at 2 and 10 days, logistic regression and the mixture median. E0 predicts the training median for everyone. The selected alternative uses boundaries at 2 and 10 days, GB and the median method. It passed the earlier error check. It beat M4 overall in 3 of the five earlier periods.

| Tasks | Model | All | Up to 2 | Over 2 to 10 | Over 10 | Over 20 |
| --- | --- | --- | --- | --- | --- | --- |
| 227 | E0 | 2.101 | 0.555 | 3.596 | 14.321 | 21.086 |
| 227 | M4 | 1.900 | 0.628 | 3.101 | 12.062 | 20.989 |
| 227 | Alternative | 1.978 | 0.498 | 3.433 | 13.588 | 20.895 |
| 231 | E0 | 2.250 | 0.558 | 3.620 | 14.841 | 21.175 |
| 231 | M4 | 2.033 | 0.631 | 3.097 | 12.707 | 20.963 |
| 231 | Alternative | 2.127 | 0.500 | 3.458 | 14.188 | 21.010 |

On the 231 later tasks the change in short-task error was -0.131 days versus M4. A positive change means larger errors. The small group over 20 days overlaps the group over 10 days.

![Average errors by duration](4_experiment_duration_classification_and_routing_results/plots/3_duration.png)

We drew whole start weeks together 5,000 times. Here, positive days saved favor the alternative. When a 95% range includes zero, we cannot tell which model will have smaller errors. Mature means finished by the deadline. Observed includes the tasks that finished later.

| Group | Tasks included | Count | Days saved vs M4 | Low | High |
| --- | --- | --- | --- | --- | --- |
| mature | all | 227 | -0.078 | -0.254 | 0.072 |
| mature | short | 161 | 0.130 | 0.014 | 0.292 |
| observed | all | 231 | -0.094 | -0.268 | 0.052 |
| observed | short | 162 | 0.131 | 0.016 | 0.292 |

## 4. Is a separate warning useful?

The warning does not change the predicted days. We chose BalancedLR with a score cutoff of 0.30. This score is not a verified probability. The warning targets tasks over 10 days. Always warns for every task. M4 group warns if long is the most likely class. M4 days warns if the forecast exceeds 10 days.

| Tasks | Rule | Caught | Missed | False alarms | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 227 | Always | 14 | 0 | 213 | 0.062 | 1.000 | 0.116 |
| 227 | M4 group | 1 | 13 | 1 | 0.500 | 0.071 | 0.125 |
| 227 | M4 days | 1 | 13 | 1 | 0.500 | 0.071 | 0.125 |
| 227 | Selected | 10 | 4 | 46 | 0.179 | 0.714 | 0.286 |
| 231 | Always | 16 | 0 | 215 | 0.069 | 1.000 | 0.130 |
| 231 | M4 group | 1 | 15 | 1 | 0.500 | 0.062 | 0.111 |
| 231 | M4 days | 1 | 15 | 1 | 0.500 | 0.062 | 0.111 |
| 231 | Selected | 12 | 4 | 48 | 0.200 | 0.750 | 0.316 |

On 231 observed tasks, changing from M4 group to the selected rule changed the number caught by +11 and false alarms by +47. Before testing another warning, set an acceptable number of false alarms and check the rule on new tasks.

![Correct warnings and false alarms](4_experiment_duration_classification_and_routing_results/plots/4_warnings.png)

## How we checked the results

We used the original work-start inputs and five chronological periods with the same later tasks for every setup within a period. Each period counts equally. We tested seven classifiers, five boundary pairs and four ways to combine predictions. Below 20 training examples in a group we used its median. We checked the original M4 forecasts against Experiment 1.

We ranked alternatives by mean absolute error, preferring those that did not increase short-task error. If none qualified, the best remaining comparison was for diagnosis only. We broke ties by short-task error and then name. For the separate warning we ranked 119 settings by mean F1, then precision, higher cutoff and name. We fixed both choices before scoring the later tasks. The weekly ranges do not account for trying many settings. These tasks have been examined before. The final test remains separate.

[Per-period errors](4_experiment_duration_classification_and_routing_results/cv_duration.csv) · [Confusion counts](4_experiment_duration_classification_and_routing_results/cv_classification.csv) · [Warning settings](4_experiment_duration_classification_and_routing_results/warning_ranking.csv) · [Weekly and two-week ranges](4_experiment_duration_classification_and_routing_results/intervals.csv) · [Run settings](4_experiment_duration_classification_and_routing_results/run.json)
