# Tree regression for task completion duration

This study is archived. For current data preparation and the status of future experiments, see the [Phase 1 report](../../../PHASE_1_REPORT.md).

The subsequent [model improvement experiment](../../model-improvement/README.md) preserves this run for comparison and adds chronological feature screening, matched loss tests, and a retrospective evaluation on the same test issues.

The 12 experiments cross three regressors, two text representations, and the presence of structured features. See the [metrics table and plots](results/report.md), [full-precision metrics](results/metrics.csv), and [all candidate configurations and scores](results/configurations.json).

## Findings

| Model | Split | MAE (days) | RMSE (days) | R² |
| --- | --- | ---: | ---: | ---: |
| 6 · Gradient Boosting, hybrid text only | Validation | **4.681** | 13.410 | −0.0694 |
| 3 · Random Forest, MiniLM and structured features | Validation | 4.961 | **13.070** | **−0.0159** |
| Training median | Validation | 4.769 | 13.607 | −0.1011 |
| MiniLM Ridge | Validation | 8.517 | 13.688 | −0.1143 |
| Hybrid Ridge | Validation | 8.502 | 13.695 | −0.1154 |
| 6 · Gradient Boosting, hybrid text only | Test | 5.807 | **13.315** | **−0.1423** |
| Training median | Test | **5.684** | 13.441 | −0.1640 |

- **Best by validation MAE.** Experiment 6 selected absolute-error Gradient Boosting with 80 trees, maximum depth 2 and learning rate 0.05. It improved on the median baseline by 0.088 days on validation, then had 0.123 days higher MAE on the holdout. Experiment 3 led on validation RMSE and R².
- **Structured features and text.** Adding structured features lowered validation MAE in four of six matched pairs. Every change was below 0.020 days in either direction. Adding TF-IDF lowered validation MAE in five of six pairs, with the largest improvement at 0.050 days for text-only Gradient Boosting.
- **Ridge and median.** All 12 tree runs beat both saved Ridge runs on all three validation metrics. Eight beat the training median on validation MAE. All 12 improved on its validation RMSE and R². The median had the best holdout MAE among the evaluated approaches.
- **Fit behavior.** The selected tree had negative R² on training (−0.054), validation (−0.069), and test (−0.142). Its test predictions ranged from 0.11 to 4.17 days while actual durations reached 98.27 days. It underestimated the longest tenth of test tasks by 35.17 days on average, consistent with underfitting the long-duration tail under absolute-error training. The target standard deviation was 33.49 days on training and 12.99 on validation, so the difference in raw train and validation MAE alone gives little evidence about overfitting.
- **Feature importance.** Permuting the title MiniLM block increased validation MAE by 0.093 days on average, the largest increase among the four text blocks in the selected tree.

## Data and selection

- The dataset, target, and chronological partitions match the Ridge study. The target measures elapsed calendar days from actual start to resolution. The 1,222 training, 251 validation, and 266 test rows follow the shared work-start and label-maturity rules. The runner checks the Ridge dataset fingerprint and the saved training and validation task keys, timestamps, and target values.
- The text representations use separate frozen MiniLM title and description embeddings and reuse the Ridge embedding cache. Blank fields contribute zeros. The hybrid representation adds the shared per-field TF-IDF vectors. Its vocabulary and IDF weights are fitted on training text. All four feature sets use dense float32 so numeric zeros retain their meaning in XGBoost. [XGBoost FAQ](https://xgboost.readthedocs.io/en/release_3.2.0/faq.html#why-do-i-see-different-results-with-sparse-and-dense-data)
- Structured inputs are one-hot task type and priority, assignee mean completion days, and UTC start weekday and month. The existing validator uses fallback categories for missing type or priority and excludes missing or invalid timestamps under the shared split protocol. The category encoder and history scaling are fitted on training rows. The assignee mean uses only strictly earlier resolutions by that assignee within the project. When there is no assignee history, it falls back to the median of earlier completions and then to zero when no earlier completion exists. The outcome history is frozen at the test boundary for all test predictions.
- Random Forest, scikit-learn Gradient Boosting, and XGBoost each search five predefined configurations per feature set. The searches include squared-error and robust alternatives because MAE is the selection metric. The runner uses seed 42, one CPU thread, and floors negative predictions at zero. The lowest validation MAE wins each grid. The script then scores the tree with the lowest validation MAE on the test set alongside the prespecified training median benchmark. The tree and its preprocessing stay fitted on training rows.
- Both Ridge references include task type, priority, assignee mean, history source and history count. The combined tree models use the requested date fields in place of the latter two history features. The tree-versus-Ridge comparison reflects both estimator and feature differences. The six matched feature comparisons within each ablation hold the learner family and search grid fixed.
- The source contains resolved issues and provides one snapshot per issue. Availability of the exported text, task categories, priorities, and assignee at the recorded work start cannot be verified from this export. The shared train and validation label-maturity rules also exclude long-running issues that were unresolved at their next cutoff. These constraints matter when comparing errors across splits.

The effect of using task text was dataset-dependent in a prior study using fivefold evaluation. Its results motivate testing feature combinations on this project's chronological split. [Sousa et al., local PDF pp. 7, 10 and 12](../../../research/papers/Applying_Machine_Learning_to_Estimate_the_Effort_and_Duration_of_Individual_Tasks_in_Software_Projects.pdf)

## Reproduce

Use Python 3.13. On macOS, XGBoost also requires the OpenMP runtime (`brew install libomp`). Run from the repository root with the environment activated.

```bash
python -m pip install -r requirements.txt
python machine-learning/text-feature-comparison/tree-regression/run.py
```

The [Jupyter notebook](tree_regression.ipynb) opens with the saved results and all seven plots. Set `RUN_EXPERIMENTS = True` and run all cells to retrain all 12 experiments using the same runner as the command above.

Use `--offline` when the pinned MiniLM checkpoint is cached. Use `--results` to choose a report directory and `--bundle` to change the default model path at `artifacts/tree-regression/selected_model.joblib`. The saved bundle contains the selected estimator, fitted feature extractor, and pre-test history. To load it from Python, start the interpreter in the `tree-regression` directory and import `run` before loading the bundle with joblib.

The [test predictions](results/test_predictions.csv) retain per-issue actual and predicted durations and residuals. [Feature importance](results/feature_importance.csv) reports the mean and standard deviation of the validation MAE increase over 30 seeded permutations of each feature group. Each permutation moves the group's columns together.
