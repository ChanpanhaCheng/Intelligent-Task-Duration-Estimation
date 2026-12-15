# Task duration model improvement

This study is archived. For current data preparation and the status of future experiments, see the [Phase 1 report](../../PHASE_1_REPORT.md).

**The tuned XGBoost model won validation at 4.656 days MAE. The refitted median remained better on the previously scored test period, at 5.679 days versus 5.771 for XGBoost.** The model improved test RMSE and R² against the median, while test R² remained negative.

| Experiment | Validation MAE | Test MAE | Test RMSE | Test R² | Test MAE change vs. matched median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous Gradient Boosting | 4.681 | 5.807 | 13.315 | −0.142 | 2.16% worse |
| Previous training median | 4.769 | 5.684 | 13.441 | −0.164 | — |
| Tuned XGBoost | 4.656 | 5.771 | 13.260 | −0.133 | 1.61% worse |
| Current training median | 4.769 | 5.679 | 13.420 | −0.160 | — |

Both experiments score the same original validation and test issues. The current experiment refits on 1,486 eligible pre-test labels, while the earlier tree run kept the model and median fitted on 1,222 training labels. The 0.036-day historical test improvement over the old learned model combines the effects of new modeling and a different refit protocol. [Prior tree results](../text-feature-comparison/tree-regression/results/report.md) · [Current results](results/experiment_results.csv)

## Data and review

Training reads [`artifacts/preprocessing/cleaned.csv`](../../artifacts/preprocessing/cleaned.csv), the saved export from [`data_preprocessing.ipynb`](../data_preprocessing.ipynb). It contains 1,767 validated issues from seven tracker projects with creation, start, and resolution timestamps. The target is elapsed calendar days between recorded work start and resolution. The repository-root dataset uses creation-to-resolution lead time for a separate export. There are 742 blank descriptions across the cleaned export, or 42.0%, and valid durations of up to 591.9 days. The original training median was 0.854 days and the mean was 9.508 days. The upper training IQR fence flags 179 training issues. The experiment retains their original durations because long tasks are part of the target. [Split summaries](results/split_distributions.csv) · [Missing development fields](results/missing_values_development.csv) · [Longest development issues](results/longest_development_tasks.csv)

The earlier Ridge study used two feature combinations. The earlier tree study tested four feature combinations with a single validation window. This study adds the remaining ablations, fold-specific preprocessing, target transforms, matched loss comparisons and search over more model parameters. Exported assignee averages and counts stay audit-only. The upstream history may have used an older or broader corpus and a different assignment snapshot. [Earlier Ridge and feature study](../text-feature-comparison/README.md)

The export contains a single issue snapshot and only resolved tasks. Availability of the recorded title, description, type, priority and assignee at the start of work remains unverified. The experiment can enforce outcome timing, while field revision history would be needed to audit availability of those inputs. Project composition also shifts. Struts makes up 42 of 1,222 training issues and 83 of 266 test issues. Sling moves from 300 to 36. The median duration rises from 0.854 to 1.139 days. [Project mix](results/project_mix.csv) · [Split distributions](results/plots/split_distributions.png)

## Experiment design

- **Chronology.** Original work-start boundaries give 1,222 fitting rows, 251 validation rows and 266 historical test rows. Five expanding `TimeSeriesSplit` folds within the earlier period keep identical start timestamps together. Windows have similar counts of unique starts and can vary in calendar span. Fit labels must be known before each score window begins. CV score labels must be available before the original validation starts. For fixed validation, labels must be available before test starts. The latter condition excludes 14 of 265 candidate validation issues and lowers their cohort mean from 8.680 to 4.976 days. [Fold audit](results/folds.csv) · [TimeSeriesSplit documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)
- **Structured features.** One-hot encode task type, priority and history source. Scale the assignee's prior completion mean, log prior count, start weekday, start month and weekend flag. Prior outcomes resolve strictly before each prediction. Assignee grouping is project-specific. Fall back to the available pooled median or to zero with an unavailable category. Freeze the history store before each scored window. [Value distributions by priority](results/duration_by_priority.csv) · [Task type](results/duration_by_task_type.csv) · [Assignee](results/duration_by_assignee.csv) · [Rank correlations](results/structured_correlations.csv)
- **Text.** Fit per-field TF-IDF on each fitting subset with unigrams and bigrams, minimum document frequency 2, sublinear term frequency, L2 normalization, and vocabulary caps of 2,000 title terms and 4,000 description terms. Each field carries weight (1/√2). The frozen pinned `all-MiniLM-L6-v2` produces a 384-dimensional vector per field with a 256-token limit and a zero vector for blank text. Cache embeddings by exact text batch, checkpoint and runtime settings. Dense float32 retains numeric zeros for XGBoost. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- **Screen and tuning.** Fit Ridge, Random Forest, Gradient Boosting and XGBoost across seven feature sets and two target scales at fixed squared-error settings, giving 56 screening configurations plus the median. Run 10 controlled alternate loss configurations. Tune the screened feature set and best pre-tuning target in each family using six Ridge alpha values, eight seeded Random Forest draws and nine draws per booster. Rotate over supported objectives or criteria in the random draws. Seed 42 and one CPU thread control variation. [Configuration and search ranges](results/configuration.json)
- **Losses and target.** Ridge uses squared loss with L2. Random Forest compares squared and absolute criteria, Gradient Boosting adds Huber, and XGBoost adds Pseudo-Huber with its default slope. Compare loss at fixed features, scale and screening parameters. Apply `expm1` to log-trained predictions and floor all predictions at zero. Compute all metrics in days and record clipping. Define the tail using the fitting set's 90th percentile. [Matched loss results](results/matched_losses.csv) · [Target comparison](results/target_comparison.csv)
- **Selection.** Rank candidates by mean CV MAE, using fully scored five-fold results. Evaluate the CV finalist from each family plus the median on validation. Freeze the validation winner before the final refit and score the learned winner and matched refit median on the preserved test. No comparable later unseen cohort exists in this export. The paired calendar-week bootstrap summarizes uncertainty on that historical period. [CV results](results/cross_validation_summary.csv) · [Per-issue predictions](results/test_predictions.csv)

Ridge fits a linear model with an L2 penalty. Random Forest averages randomized regression trees. The two boosting models build additive tree ensembles. Scikit-learn Gradient Boosting fits trees to loss gradients, while XGBoost uses histogram-based splits with regularization on the tree weights. [Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) · [Random Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html) · [Gradient Boosting](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingRegressor.html) · [XGBoost objectives](https://xgboost.readthedocs.io/en/release_3.2.0/parameter.html#learning-task-parameters)

The feature comparisons follow the project research motivation: descriptions helped in the SCRAIM duration study and had limited value in the Jira study. The study used different data and split rules, so its reported errors do not benchmark this experiment. [Sousa et al., PDF pp. 7 and 10](../../research/papers/Applying_Machine_Learning_to_Estimate_the_Effort_and_Duration_of_Individual_Tasks_in_Software_Projects.pdf)

## What changed performance

Log training reduced CV MAE in all 28 matched squared-error comparisons, by 1.79 to 2.78 days. It compresses the training scale of the long tail and pushed back-transformed predictions toward typical durations. The best screened feature set varied by learner. Ridge favored all three blocks, Random Forest favored MiniLM and structured features, Gradient Boosting favored structured features, and XGBoost favored TF-IDF and structured features. These are relative rankings on the available windows. They do not establish that either text representation adds reliable out-of-time value. [Target comparison](results/target_comparison.csv)

Absolute error reduced typical error in the strongest XGBoost configuration. The selected model averaged **7.454 ± 1.879 days CV MAE**, compared with **7.544 ± 1.839** for the median. At its fixed log-target screen settings, XGBoost absolute error reduced mean CV MAE by 0.130 days relative to squared error and increased tail MAE by 0.982 days. Pseudo-Huber improved mean MAE by 0.108 days and increased tail MAE by 0.336 days. Both performed better on overall MAE while increasing error on the longest issues as defined by the fold-specific training threshold. The gradient boosting finalist used its matched absolute-error settings and outscored its random-search candidates. [CV summary](results/cross_validation_summary.csv) · [Matched loss results](results/matched_losses.csv) · [Tuning comparison](results/tuning_comparison.csv)

On test, the absolute-error XGBoost model had a paired MAE increase of about 0.092 days. The 95% paired interval across 21 weekly blocks was [−0.177, +0.318] days. Validation and CV gains were small relative to variation across periods and did not carry over to test MAE. Test predictions reached only 6.47 days, and the 21 test issues above the refit training p90 (20.01 days) were underestimated by 40.33 days on average. This compression explains the weak fit on long issues. Validation MAE fell from 4.899 to 4.656 days as the learning-curve prefix grew from 245 to 1,222 issues. Changes in the prefixes also change project and period mix, so raw train–validation gaps are insufficient to establish overfitting. Shuffling title TF-IDF raised validation MAE by 0.108 days on average, and shuffling description TF-IDF raised it by 0.054 days. This reflects reliance by the fitted model within validation. A prospective cohort with archived work-start snapshots and a defined observation period would let the study distinguish model error from changes in issue mix and incomplete duration observation. [Diagnostics](results/diagnostics.json) · [Learning curves](results/plots/learning_curves.png) · [Residuals](results/plots/residual_distribution.png) · [Validation feature importance](results/feature_importance.csv)

The selected XGBoost configuration uses 100 trees, depth 2, learning rate 0.05, minimum child weight 2, subsample 1.0, column subsample 0.5, L1 weight 0.1, L2 weight 8, and the `reg:absoluteerror` objective on `log1p(days)`. The implementation uses CPU histogram trees with 64 bins. [Best hyperparameters](results/best_hyperparameters.json) · [All plots](results/plots/)

## Reproduce and load the model

Use Python 3.13 and install the pinned repository requirements. XGBoost needs a usable OpenMP runtime on macOS, available through `brew install libomp`. If `artifacts/preprocessing/cleaned.csv` is missing, run [the preprocessing notebook](../data_preprocessing.ipynb) to generate it. Then open [the experiment notebook](../model_improvement_experiments.ipynb) and run all cells, or execute it from the repository root.

```bash
python -m pip install -r requirements.txt
python -m jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=900 \
    --output-dir artifacts/model-improvement \
    machine-learning/model_improvement_experiments.ipynb
```

The pinned MiniLM model downloads on first use if needed. With a local checkpoint, set `HF_HUB_OFFLINE=1` to run offline. The notebook saves results under `artifacts/model-improvement/results/`; the [saved reference run](results/) remains available for comparison. `ITDE_ARTIFACT_DIR` and `ITDE_RESULTS_DIR` can override the output paths.

Load the trusted [local model bundle](../../artifacts/model-improvement/best_model.joblib) with the pinned dependencies and the feature source on the import path. The winning bundle contains the fitted XGBoost model, TF-IDF vocabularies and IDF weights, category encoder, scaler and pre-test history. It requires no MiniLM checkpoint to predict. Supply the tracker issue key, work-start timestamp, and any title, description, task type, priority, and project-scoped assignee available at that time. The model accepts timestamps on or after its frozen fit cutoff.

```python
import sys
import joblib
import pandas as pd

sys.path.insert(0, "machine-learning/model-improvement")
pipeline = joblib.load("artifacts/model-improvement/best_model.joblib")

requests = pd.DataFrame([{
    "issue_key": "OAK-12000",
    "actual_start_date": "2026-12-10T08:00:00Z",
    "title": "Update query planner diagnostics",
    "Description": "",
    "task_type": "Improvement",
    "Priority": "Normal",
}])
days = pipeline.predict(requests)
```
