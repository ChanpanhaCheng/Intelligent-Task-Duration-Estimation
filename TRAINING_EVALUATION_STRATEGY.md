# Training & Evaluation Strategy

## Intelligent-Task-Duration-Estimation

**Purpose:** This document is the project's mandatory methodology for
every data-preparation, training, tuning, evaluation, and
model-selection task. All AI coding agents and human contributors must
follow it.

**Primary prediction target:** `actual_completion_duration_days`

**Problem type:** Supervised regression.

------------------------------------------------------------------------

## 1. Non-negotiable principles

1.  Prevent data leakage. A feature may only contain information that
    would genuinely be available at the moment a prediction is made.
2.  Keep the final test set unseen until model development and selection
    are complete.
3.  Compare models on the same data splits and equivalent feature
    availability.
4.  Always compare against a simple baseline. A complex model is not an
    improvement merely because it has learned patterns.
5.  Do not silently delete records, impute target values, cap outliers,
    or change the evaluation population.
6.  Fit preprocessing steps on training data only. Apply the fitted
    transformations to validation, test, and future data.
7.  Keep experiments reproducible: record seeds, data versions, split
    boundaries, feature sets, parameters, and metrics.
8.  Report weak or negative results honestly. Do not cherry-pick a
    favorable split, metric, subgroup, or experiment.
9.  Never use the final test set to select features, tune parameters,
    choose a model, or make repeated development decisions.
10. If a rule cannot be followed because the data or code does not
    support it, explain the limitation and ask before silently changing
    the methodology.

## 2. Problem definition and prediction-time boundary

Predict the number of days required to complete a task using information
available when the prediction is requested.

-   Target: `actual_completion_duration_days`.
-   Confirm the exact definition of duration in the source data
    (calendar days or working days, start event, end event, and
    treatment of zero-day tasks).
-   Do not use the target itself, completion date, resolution date,
    final status, time-to-completion fields, or any field created after
    completion as an input.
-   Do not use post-completion comments, final assignee changes, final
    priority changes, or other information that would not have been
    known at prediction time.
-   Create and document a feature-availability table. Every feature must
    have a clear explanation of when it becomes available.
-   Exclude identifiers such as issue ID unless a specific, defensible
    reason and leakage analysis justify them. IDs often encourage
    memorization rather than generalization.

If the real product will predict at task creation, define the
prediction-time boundary as task creation. If it will predict later,
define exactly which fields are available at that later moment. Do not
mix these use cases.

## 3. Data audit before every experiment

Before training, produce a data-quality report containing:

-   Total row count and unique task count.
-   Duplicate records and the rule used to identify them.
-   Missing-value counts and percentages for every candidate feature.
-   Target minimum, median, mean, standard deviation, percentiles,
    maximum, and histogram.
-   Counts of zero, negative, invalid, and unusually long target
    durations.
-   Category counts for task type, priority, and other categorical
    features.
-   Earliest and latest task dates.
-   Missingness and target distributions by time period.
-   Any filtering performed, with row counts before and after and a
    reason.

Do not assume an unusual duration is an error. Investigate it. Keep
valid long tasks in the primary evaluation population. If a record is
excluded, document a reproducible, domain-based reason and report how
many records were removed.

### 3.1 Missing text: title-only tasks are valid inputs

Real users may provide a title and no description. The model must
support this situation.

-   Do not drop a task only because its description is missing.
-   Do not invent or generate a description from the title.
-   Preserve the title as the main text input.
-   Represent a missing description as an empty string during text
    preprocessing.
-   Add a `description_missing` indicator (1 when missing or blank, 0
    otherwise).
-   Consider a `description_length` feature, calculated consistently.
-   Normalize nulls and whitespace carefully; distinguish truly
    missing/blank text from meaningful text.
-   Do not replace missing descriptions with the word `"missing"` in the
    natural-language text unless an experiment explicitly tests that
    representation.
-   Keep rows with a valid target and sufficient required
    prediction-time information.
-   Report performance separately for title-only tasks and tasks with
    descriptions.

Build text consistently, for example:

`Title: {title} Description: {description}`

When description is missing, use the title and an empty description
section. Ensure title-only records are included in training and
evaluation in proportions that reflect the intended real-world use.

Run a controlled comparison where useful: 1. Title only. 2. Title +
description. 3. Title + description + missingness/length indicators.

Use identical splits to make the comparison fair.

## 4. Data splitting and leakage prevention

Task duration data is often time-dependent: work practices, teams, task
mix, and workloads can change. Therefore, use chronological splitting as
the default.

### 4.1 Recommended holdout design

Sort records by the prediction-time date (normally task creation date),
then establish fixed chronological boundaries:

-   Training set: earliest 60%.
-   Validation set: next 20%.
-   Final test set: latest 20%.

Use dates and deterministic boundaries rather than relying only on row
order. If many records share a timestamp or date, keep the relevant time
group together so records from the same time boundary are not split
arbitrarily.

The 60/20/20 proportions are a starting design, not an unchangeable law.
If the dataset is too small, use a justified alternative and document
it. Never choose a split because it produces a better score.

### 4.2 What each split is allowed to do

  Dataset      Allowed use
  ------------ -------------------------------------------------------
  Training     Fit model parameters and preprocessing
  Validation   Compare feature sets, models, and hyperparameters
  Final test   One final, unbiased estimate after choices are frozen

Do not train on validation or test labels during ordinary model
development. Do not inspect final-test results repeatedly and then
change the model.

### 4.3 Cross-validation

-   Use cross-validation only inside the training period for
    model/hyperparameter selection.
-   Prefer expanding-window or rolling-origin `TimeSeriesSplit` for
    chronological data.
-   Each fold must train on earlier records and validate on later
    records.
-   Never allow future records into a fold's training data when
    validating on earlier records.
-   Report the mean and standard deviation of the fold metrics.
-   Use the same fold boundaries when comparing candidate models.
-   If ordinary shuffled K-Fold is run as an additional academic
    comparison, label it clearly as a secondary experiment, not the
    primary estimate of future performance.

The lecture explains that K-Fold repeats evaluation across partitions to
reduce dependence on one split (pages 11--13). For this project,
chronological folds are the safer adaptation because the intended use is
prediction on future tasks.

### 4.4 Approved Phase 4 methodology extension for C-Subset

C-Subset is a retrospective development configuration limited to the
mature Jira issues with verified title, description, type and priority
at the recorded work start. A verified blank description is eligible.
Unknown historical values are ineligible. The separate Configuration C
still requires full evidence across all mature development rows.
Configuration B remains an audit configuration. C-Subset results apply
to the recovered Jira cohort and do not support population-wide claims
about Jira and GitLab.

Pin the reviewed archive digests, source digest, issue membership,
existing chronological dates and label-maturity rules. Construct the
five original expanding folds on the full mature training partition,
then intersect fit and score membership with the verified cohort. Use
the 980 training and 205 validation issues if replay and chronological
availability confirm the manifest. Before fitting, require at least
100 eligible fit and 100 score issues per fold and 150 validation
issues across at least 20 occupied UTC start weeks as feasibility
checks. Retain every eligible valid duration. Exclude both protected
test cohorts from the work.

Phase 4 uses matched window-specific training median and mean, and
fixed Ridge with original-day labels. Train all predeclared feature
sets on identical rows within each window. Fit learned transformations
only on the eligible fit side. Frozen MiniLM may encode eligible text
independently by row. Exclude assignee features and identity inputs.

Rank Ridge designs by unweighted mean training-CV MAE, breaking exact
ties by numeric experiment ID. Freeze that order before scoring
validation. Report every design's paired comparison on validation and
treat the CV leader versus median as the prespecified confirmation.
Use a provisional practical gain threshold of 0.5 days, around 10% of
the earlier Configuration A validation median-baseline MAE. A
supported practical gain requires positive MAE differences in at least
four of five folds, and the lower bound of the leader's conditional
paired 95% validation interval above 0.5 days. Resample occupied
Monday–Sunday UTC start weeks in common across models and calculate
pooled issue-weighted differences. Report a two-week sensitivity and
the number of occupied blocks. The intervals condition on fixed fits
and the recovered cohort, and do not account for arbitrary temporal
dependence or model-selection uncertainty. Secondary validation
contrasts and segment results are exploratory.

## 5. Preprocessing and feature engineering

All transformations must be implemented in a reproducible pipeline where
possible.

### 5.1 Text features

Candidate text representations:

-   Word/character TF-IDF.
-   Sentence embeddings using MiniLM.
-   Hybrid TF-IDF + MiniLM.

Rules:

-   Fit TF-IDF vocabulary and IDF weights on the training fold only.
-   Use the same fitted vectorizer for validation/test/inference.
-   Apply the same text cleaning to every split.
-   Do not use target values to construct text features.
-   Do not add descriptions that were written after prediction time.
-   Compare representations on identical splits.
-   Record embedding model name/version and whether embeddings are
    cached.
-   Do not assume chunking is necessary for short task
    titles/descriptions. Inspect text lengths first. If long
    descriptions exist, justify and document any chunking method.

### 5.2 Structured features

Candidate features, only when available at prediction time:

-   `task_type` (categorical encoding).
-   `priority` (categorical encoding).
-   `description_missing`.
-   `description_length`.
-   Assignee historical completion statistics.
-   Other task-creation metadata with a defensible prediction-time
    meaning.

Do not assume every candidate feature is safe. Verify its timestamp and
semantics.

### 5.3 Historical assignee features: strict leakage rule

Features such as `assignee_average_completion_days` can be useful but
are high-risk for leakage.

-   Calculate the average using only tasks completed before the current
    task's prediction timestamp.
-   Never calculate a user's average from their full history if that
    history includes the current task or future tasks.
-   During cross-validation, recompute historical features using only
    information available before each validation observation.
-   For training rows, use a past-only/ordered calculation too; do not
    let a row's own target contribute to its feature.
-   Add a count such as `prior_completed_tasks_used`.
-   Consider a fallback hierarchy: historical assignee average when
    enough prior tasks exist, then a training-period global or
    task-group statistic.
-   Any fallback statistic must be calculated from permitted
    historical/training data only.
-   Record the number of prior tasks used and how fallback values were
    produced.

If a leakage-safe historical feature cannot be generated, exclude it
rather than using a full-dataset average.

### 5.4 Encoders and scalers

-   Fit numeric imputers, scalers, categorical encoders, and feature
    selectors on the training fold only.
-   Handle unknown categories at validation/test/inference without
    crashing.
-   Keep preprocessing and model in one saved pipeline where practical.
-   Never fit a transformer on the complete dataset before splitting.

## 6. Target handling and long-duration tasks

The target is a continuous number of days and may have a long right
tail.

Before modeling:

-   Inspect target distribution and extreme values.
-   Confirm invalid values and correct them only with documented source
    evidence.
-   Do not automatically remove long tasks because they hurt metrics.
-   Do not cap or winsorize the target in the primary experiment without
    a justified, predeclared reason.
-   If testing `log1p(y)`, fit on the transformed training target and
    convert predictions back with `expm1` before calculating MAE/RMSE in
    days.
-   Ensure inverse-transformed predictions are valid for the intended
    product; document any clipping at zero.
-   Compare original-target and log-target experiments using the same
    splits and original-day metrics.

Always report errors for long-duration tasks. A model that predicts the
middle well but fails on the longest tasks may not be useful.

## 7. Baselines

Every experiment must include at least:

1.  **Training median baseline:** predict the median target duration
    from the training data for every validation/test row.
2.  Optionally, a training mean baseline.
3.  If justified and leakage-safe, a historical group baseline such as a
    past-only assignee or task-type median.

The baseline must be calculated from the training period/fold only.
Never calculate the baseline median from validation or test targets.

A complex model is not considered useful unless it demonstrates a
repeatable and practically meaningful improvement over the baseline.

## 8. Model experiments

Candidate algorithms may include:

-   Ridge Regression.
-   Random Forest Regressor.
-   Gradient Boosting Regressor.
-   XGBoost Regressor.

Compare models in controlled experiments:

-   Same training/validation folds.
-   Same target definition and evaluation population.
-   Same permitted prediction-time information.
-   Clearly documented feature set and text representation.
-   Comparable tuning effort and compute budget.

Do not change the split, features, target transformation, and model
simultaneously if the goal is to understand what caused an improvement.
Use experiment IDs and a results table.

For every run, save: - Experiment ID and timestamp. - Data version/hash
and row counts. - Split dates and fold definitions. - Target and target
transformation. - Feature-set name and feature list. - Text
encoder/vectorizer details. - Model and hyperparameters. - Random
seed. - Training and validation metrics. - Runtime and relevant
warnings. - Artifact paths and code/config version.

## 9. Hyperparameter tuning

-   Tune using training-period cross-validation only.
-   Use validation results for model/feature selection under the fixed
    holdout protocol.
-   Define a reasonable search space before running the experiment.
-   Record all tested parameter combinations, not only the winner.
-   Select parameters using the declared primary metric (MAE in days).
-   Avoid excessive tuning against one validation set.
-   Do not tune against the final test set.
-   Keep a simple baseline and default-parameter model as references.

The lecture describes hyperparameters as settings selected before/during
model development and shows K-Fold as a tuning method (pages 8 and 13).
Apply that process without exposing the final test set to tuning.

## 10. Evaluation metrics

This is a regression project. Classification metrics such as accuracy,
precision, recall, F1-score, and confusion matrices are not primary
metrics for predicting duration.

### 10.1 Required metrics

  -----------------------------------------------------------------------
  Metric                  Role                    Interpretation
  ----------------------- ----------------------- -----------------------
  MAE (days)              Primary                 Average absolute
                                                  prediction error in
                                                  days; lower is better

  RMSE (days)             Secondary               Penalizes large errors
                                                  more strongly; lower is
                                                  better

  R²                      Supporting              Relative to predicting
                                                  the evaluation-set
                                                  mean; can be negative
  -----------------------------------------------------------------------

Calculate all metrics on predictions converted back to the original day
scale.

Report: - Training metrics (diagnostic only). - Validation metrics. -
Cross-validation mean and standard deviation. - Final test metrics once
the model is frozen.

Do not compare metrics from different target scales or different
evaluation populations as if they were directly equivalent.

### 10.2 Baseline comparison

For every evaluation split, show model metrics beside the
training-median baseline.

Calculate MAE improvement over baseline:

`improvement_pct = (baseline_MAE - model_MAE) / baseline_MAE * 100`

Positive means the model improves on the baseline; negative means it is
worse.

Also report the absolute MAE difference in days. A small percentage
improvement may not be practically meaningful.

### 10.3 Segment evaluation

Always examine performance by: - Title-only vs title + description. -
Short, medium, and long actual durations using documented, fixed
thresholds. - Task type. - Priority. - Availability of historical
assignee information. - Time period, where sample size permits.

For each segment, report sample count, MAE, and preferably median
absolute error and RMSE. Warn when a segment has too few observations
for a reliable conclusion.

Do not use segment results to hide poor overall performance.

### 10.4 Long-tail diagnostics

Include: - Actual vs predicted scatter plot. - Residual/error
distribution. - Actual duration vs prediction plot. - Absolute error by
actual-duration bucket. - Largest-error examples, with sensitive or
identifying task text removed from reports. - Percentage of total
absolute error contributed by the longest-duration tasks.

Check whether the model systematically underpredicts long tasks or
produces overly conservative predictions.

## 11. Underfitting, overfitting, bias, variance, and learning curves

Use the lecture's guidance (pages 15--21):

-   **Underfitting:** training and validation errors are both high.
    Investigate whether features are insufficient, the model is too
    simple, or the data has weak predictive signal.
-   **Overfitting:** training error is much lower than validation error.
    Investigate model complexity, leakage, regularization, and feature
    count.
-   **Bias/variance trade-off:** seek reliable future performance rather
    than the best training score.
-   **Learning curves:** plot training and validation error against the
    number of training examples. Use them to assess whether more data
    may help and whether the model is still improving.

For tree-based models, test sensible constraints such as tree depth,
minimum samples per leaf, and regularization. Do not assume a more
complex model is better.

## 12. Model selection and final test protocol

Choose the model using validation/CV evidence, not final-test
performance.

Before final testing, freeze: - Data and split boundaries. - Feature
definitions and preprocessing. - Model family and hyperparameters. -
Target transformation. - Evaluation code and metrics.

Then evaluate the selected model once on the untouched final test
period. Report the baseline on the same test period.

If the model fails to beat the baseline, report that honestly. Do not
repeatedly adjust the model based on test results and continue calling
the same set an unbiased test. If test-informed development becomes
necessary, obtain a new later holdout period for the next final
evaluation.

## 13. Inference consistency

The lecture states that new data must be preprocessed with the same
methods used in learning (page 5). Therefore:

-   Save the complete fitted preprocessing + model pipeline.
-   Reuse the same text normalization, TF-IDF vocabulary, embedding
    model, encoders, scalers, and feature order.
-   Apply the same missing-description behavior at inference.
-   Generate historical features using only history available at the
    prediction timestamp.
-   Validate required inputs and handle unseen categories.
-   Never refit preprocessing on an individual prediction or on incoming
    production data.
-   Add tests proving that training and inference feature schemas match.

## 14. Required experiment report

Every agent that runs training or evaluation must produce a report with:

1.  **Objective:** what question the experiment answers.
2.  **Hypothesis:** what is expected to improve and why.
3.  **Data:** row counts, target definition, dates, missingness,
    exclusions.
4.  **Split:** exact chronological boundaries and fold strategy.
5.  **Leakage audit:** features checked and safeguards used.
6.  **Configuration:** features, text method, target transformation,
    model, parameters, seed.
7.  **Results:** train, validation/CV, and baseline metrics.
8.  **Segment analysis:** especially title-only and long-duration tasks.
9.  **Diagnostics:** learning curves and residual/error analysis when
    appropriate.
10. **Conclusion:** whether the hypothesis was supported and whether
    improvement is meaningful.
11. **Limitations:** data size, uncertainty, weak segments, and known
    risks.
12. **Next experiment:** one clearly motivated next step.

Do not claim statistical significance unless an appropriate uncertainty
analysis has actually been performed.

## 15. Rules for AI coding agents

Before changing code: - Inspect the existing repository, data pipeline,
split logic, metrics, and experiment records. - Read this strategy
document. - Identify which rule the requested change affects. - Preserve
existing working behavior unless the task requires a change. - Explain
the planned changes and files before large refactors.

When implementing: - Prefer reusable functions and pipelines over
duplicated preprocessing logic. - Add tests for leakage-sensitive
features, split chronology, missing descriptions, and inference
consistency. - Keep random seeds configurable and recorded. - Do not
silently overwrite previous experiment results or model artifacts. - Do
not fabricate metrics or report a run that was not executed.

After implementing: - Run relevant tests. - Run the experiment and
capture actual outputs. - Compare against the baseline and previous
comparable experiments. - Summarize changed files, commands, results,
limitations, and next steps. - If data or compute is unavailable, state
exactly what could not be run.

## 16. Definition of done

A training/evaluation task is complete only when:

-   [ ] Target and prediction-time boundary are documented.
-   [ ] Data-quality and missing-value report is produced.
-   [ ] Title-only tasks are handled and evaluated.
-   [ ] Chronological train/validation/test boundaries are recorded.
-   [ ] Leakage checks pass, including historical assignee features.
-   [ ] All preprocessing is fitted on training data only.
-   [ ] Training-median baseline is reported.
-   [ ] Model and baseline use identical evaluation rows.
-   [ ] MAE, RMSE, and R² are reported in original days.
-   [ ] Long-duration and title-only segments are examined.
-   [ ] Hyperparameter tuning does not use final-test data.
-   [ ] Experiment configuration and results are reproducible.
-   [ ] Final-test protocol is respected.
-   [ ] Limitations and honest conclusions are documented.

------------------------------------------------------------------------

## 17. Copy/paste instruction for coding agents

Before performing any data preprocessing, feature engineering, model
training, hyperparameter tuning, or evaluation in this repository, read
and follow `TRAINING_EVALUATION_STRATEGY.md` as the project's mandatory
methodology.

Do not skip the data audit, chronological split, leakage prevention,
training-only preprocessing, baseline comparison, or segment evaluation.
Treat title-only tasks as valid real-world inputs. Historical assignee
features must be computed using past information only. Use training data
for fitting, validation/CV for development, and keep the final test set
untouched until the model and configuration are frozen.

Before coding, inspect the existing implementation and explain the
proposed changes. After coding, run tests and report actual results,
including MAE, RMSE, R², the training-median baseline, title-only
performance, long-duration performance, split boundaries, and any
limitations. Never invent results or silently change these rules. If a
rule conflicts with the existing data or implementation, explain the
conflict and propose a resolution instead of silently ignoring it.

------------------------------------------------------------------------

## Reference to the course material

This project strategy adapts the CADT *Training and Evaluation* lecture:

-   Pages 3--5: learning and prediction phases; consistent preprocessing
    at inference.
-   Pages 7--8: batches, iterations, epochs, parameters, and
    hyperparameters.
-   Pages 9--13: train/validation/test split, selection bias, K-Fold,
    and hyperparameter tuning.
-   Pages 15--21: underfitting, overfitting, bias/variance trade-off,
    and learning curves.
-   Pages 22--30: regression evaluation measures, including MSE, MAE,
    and R².

The project is a regression task, so the regression evaluation measures
are applicable; the classification metrics later in the lecture are not
the primary measures for this task.
