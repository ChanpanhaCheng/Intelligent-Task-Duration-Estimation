# Experiment 3 · Is the model too simple on tasks up to 30 days?

**Depth 1** had the smallest average error in the capacity check (1.983 days). Of three changes that allow more flexibility, 0 reduced both training and later error on average. Small differences across these five periods cannot establish how the model will behave on new work.

[Notebook](3_experiment_underfitting_and_overfitting.ipynb) · [Comparison](3_experiment_underfitting_and_overfitting_results/comparison.csv) · [Individual periods](3_experiment_underfitting_and_overfitting_results/periods.csv)

## Which tasks did we use?

[cleaned_data_max30days.csv](../artifacts/preprocessing/cleaned_data_max30days.csv) contains 1,296 tasks. We used 1,063 training tasks. Two more training tasks finished too late to use. We checked 227 later tasks that finished by the deadline and all 231 observed tasks from the same period. The start timestamp means when work began. We predict calendar days from then to resolution.

This file was filtered by actual duration before splitting. We cannot know the final duration when work starts. The scores describe only the retained tasks. They cannot show improvement over earlier results on a broader population or performance beyond 30 days.

## 1. Do more flexible models help?

The original M4 configuration uses 55 trees of depth 2 and a logistic classifier with C set to 0.25. Larger C lets the classifier fit more closely. Each row changes one setting. Lower average absolute error in days is better. Positive days saved means the change helped on later tasks. Each time period counts equally.

| Setting | Training error | Later error | Days saved vs original | Periods won |
| --- | --- | --- | --- | --- |
| Original | 1.615 | 1.991 | 0.000 | — |
| Depth 1 | 1.663 | 1.983 | 0.008 | 3 |
| Depth 4 | 1.554 | 1.996 | -0.005 | 1 |
| 20 trees | 1.661 | 1.987 | 0.004 | 3 |
| 150 trees | 1.549 | 2.013 | -0.022 | 1 |
| C 0.025 | 1.915 | 1.990 | 0.001 | 3 |
| C 2.5 | 1.223 | 2.053 | -0.062 | 1 |

With C set to 2.5, training error changed by -0.392 days and later error changed by +0.062 days. A drop in training error with a rise in later error is a warning sign of overfitting.

On actual tasks over 10 days, the long-group model alone had 3.358 days of error in the later periods, compared with 3.375 at depth 4. This comparison uses only periods with long tasks.

![Training and later errors](3_experiment_underfitting_and_overfitting_results/plots/1_capacity.png)

## 2. Does keeping more training history help?

We kept the latest tasks, then added back older ones. Each row uses a different training set, so compare the later scores. The later tasks are identical within each period.

| Setting | Training error | Later error | Days saved vs original | Periods won |
| --- | --- | --- | --- | --- |
| Recent 50% | 1.350 | 2.185 | -0.194 | 0 |
| Recent 75% | 1.423 | 2.068 | -0.077 | 2 |
| Original | 1.615 | 1.991 | 0.000 | — |

Full history beat the most recent half in 5 of 5 periods. In 7 of 10 reduced-history fits the long group had fewer than 20 examples, so it used a median. This comparison changes both age and amount of history.

![Training history and input comparisons](3_experiment_underfitting_and_overfitting_results/plots/2_history_inputs.png)

## 3. Which inputs matter?

| Setting | Training error | Later error | Days saved vs original | Periods won |
| --- | --- | --- | --- | --- |
| Original | 1.615 | 1.991 | 0.000 | — |
| No text | 1.900 | 2.046 | -0.055 | 3 |
| No history | 1.770 | 1.964 | 0.027 | 2 |
| No categories | 1.783 | 1.978 | 0.013 | 3 |

Text includes words, sentence features, text lengths, description status and similar tasks. History includes past durations, counts and similar tasks. Categories cover task type, priority and project. Text and history overlap, so their effects cannot be added.

## 4. How do the long forecasts behave?

The longest retained validation task took 22.92 days. The largest forecast was 12.86 days. The classifier ranked long first for 1 of 16 tasks over 10 days.

Only **4 observed tasks exceeded 20 days**. Each one can move the results substantially.

| Check | Tasks over 20 days |
| --- | --- |
| Long group ranked first | 0 |
| Long group had over 50% of the score | 0 |
| Forecast over 10 days | 0 |
| Forecast over 20 days | 0 |
| Long model alone predicted over 20 days | 0 |

The final forecast takes the middle value across all three groups. The long group must receive over half the total score for the forecast to exceed 10 days. Even then the forecast may fall near the low end of the long group.

On these few tasks, the final forecast missed by 20.96 days on average. The long model alone missed by 6.89 days. We cannot know in advance which tasks belong in this comparison.

![Actual and predicted durations](3_experiment_underfitting_and_overfitting_results/plots/3_long_tasks.png)

## 5. Checks and next step

The five earlier periods scored 177, 180, 174, 174, 183 tasks respectively. M4 averaged 1.991 days of error, versus 2.029 for the training median. Only the original settings were evaluated on the later validation period. Error was 1.745 days in training, 1.900 on the initial 227 tasks and 2.033 on all 231. These groups differ. The gap alone cannot diagnose underfitting.

Before changing the planning model, test it on fresh, unfiltered tasks. Include tasks still open at the original deadline in follow-up. The final test stayed separate.

[Replay checks](3_experiment_underfitting_and_overfitting_results/replay.csv) · [Forecasts](3_experiment_underfitting_and_overfitting_results/forecasts.csv) · [Run settings](3_experiment_underfitting_and_overfitting_results/run.json) · [Experiment 1](1_experiment_model_robustness_validation_report.md)
