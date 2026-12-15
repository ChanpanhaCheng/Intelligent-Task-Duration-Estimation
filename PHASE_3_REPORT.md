# Phase 3 · Initial training and historical feature recovery

**Keep E0 as the Configuration A reference.** Fixed calendar Ridge increased validation MAE from **4.769 to 10.063 days**, an increase of **5.294 days (111.0%)**. E1 also had higher MAE in every chronological fold. This run provides no evidence that the three calendar features deliver a meaningful MAE gain in the approved setup.

## Configuration A training

The frozen mature partitions contain 1,222 training issues and 251 validation issues. Both models used identical fitting and evaluation rows per window. The validation boundary was 2025-12-09T15:21:45.567Z and the development end was 2026-06-30T12:08:33.001Z. The five existing expanding folds used the Phase 1 work-start groups and label-maturity cutoffs. The target remained elapsed calendar days from recorded work start to resolution. All eligible long-duration rows were retained. Only Configuration A was fit. The 266 historical evaluation issues and prospective test labels stayed outside training, scoring and recovery.

- **E0** uses the median of the fitting labels in each window. The full training median was 0.853667 days.
- **E1** uses UTC weekday, month and weekend, with a new StandardScaler and Ridge fit in each window. The target stayed in days and predictions were floored at zero. The calendar encoding and model settings were fixed, with no hyperparameter tuning.
- **Ridge settings** `alpha=1.0`, `copy_X=True`, `fit_intercept=True`, `max_iter=None`, `positive=False`, `random_state=42`, `solver='lsqr'`, `tol=0.0001`.
- **Run record** [configuration](artifacts/development-experiments/20261212T093810836786Z-022f6252d02944239132cbe8aea06456/configuration.json) · [metrics](artifacts/development-experiments/20261212T093810836786Z-022f6252d02944239132cbe8aea06456/metrics.json) · [diagnostics](artifacts/development-experiments/20261212T093810836786Z-022f6252d02944239132cbe8aea06456/diagnostics.json) · [data quality](artifacts/development-experiments/20261212T093810836786Z-022f6252d02944239132cbe8aea06456/data_quality.json) · [saved model and baseline](artifacts/development-experiments/20261212T093810836786Z-022f6252d02944239132cbe8aea06456/development_model.joblib).

## Training and validation metrics

| Split | n | E0 MAE | E1 MAE | E0 RMSE | E1 RMSE | E0 R² | E1 R² | MAE gain (days) | MAE gain (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 1222 | 9.289 | 13.179 | 34.578 | 33.417 | -0.067 | 0.004 | -3.890 | -41.87% |
| Validation | 251 | 4.769 | 10.063 | 13.607 | 14.501 | -0.101 | -0.251 | -5.294 | -110.99% |

MAE and RMSE are in days. MAE gain is E0 MAE minus E1 MAE. Percentage gain divides that difference by E0 MAE. Negative values indicate degradation. Training scores are in-sample diagnostics.

## Five chronological folds

| Fold | Fit cutoff (UTC date) | Fit n | Score n | E0 MAE | E1 MAE | MAE gain (days) | MAE gain (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2024-05-23 | 189 | 203 | 8.069 | 8.258 | -0.189 | -2.35% |
| 2 | 2024-10-15 | 391 | 203 | 8.642 | 10.162 | -1.520 | -17.59% |
| 3 | 2025-01-09 | 594 | 203 | 9.245 | 14.443 | -5.198 | -56.22% |
| 4 | 2025-03-13 | 790 | 203 | 7.517 | 9.471 | -1.955 | -26.00% |
| 5 | 2025-07-14 | 1004 | 203 | 4.389 | 7.655 | -3.266 | -74.41% |

| Metric | E0 mean ± SD | E1 mean ± SD |
| --- | ---: | ---: |
| MAE (days) | 7.572 ± 1.892 | 9.998 ± 2.673 |
| RMSE (days) | 23.298 ± 8.182 | 22.839 ± 8.432 |
| R² | -0.109 ± 0.037 | -0.055 ± 0.050 |

Paired MAE gain across folds was **-2.426 ± 1.900 days**. The mean fold-level percentage gain was **-35.315 ± 29.383%**. These are unweighted fold means and sample standard deviations. The expanding folds share fitting history.

## Performance by duration and time period

Each cell shows E0 / E1 in days. UTC start quarters are shown separately by partition. Training segments are in-sample. Treat groups below 20 rows as descriptive. Verified historical text, type, priority and assignee data were outside the approved model comparison.

### Actual duration bucket

| Partition | Actual duration bucket | n | MAE | Median absolute error | RMSE |
| --- | --- | ---: | ---: | ---: | ---: |
| Train | ≤1 | 654 | 0.60 / 9.10 | 0.73 / 9.23 | 0.66 / 9.32 |
| Train | >1–7 | 317 | 2.39 / 6.46 | 2.11 / 6.50 | 2.96 / 6.95 |
| Train | >7–20 | 132 | 11.48 / 3.78 | 11.05 / 3.42 | 12.03 / 4.67 |
| Train | >20–90 | 93 | 43.89 / 34.77 | 37.57 / 30.64 | 48.54 / 40.39 |
| Train | >90–365 | 24 | 145.40 / 136.68 | 121.27 / 110.79 | 157.30 / 149.27 |
| Train | >365 | 2 | 558.50 / 548.19 | 558.50 / 548.19 | 559.45 / 549.10 |
| Validation | ≤1 | 128 | 0.64 / 10.21 | 0.76 / 10.04 | 0.70 / 10.33 |
| Validation | >1–7 | 77 | 1.77 / 8.06 | 1.29 / 8.04 | 2.22 / 8.20 |
| Validation | >7–20 | 27 | 10.78 / 2.82 | 9.83 / 2.49 | 11.25 / 3.55 |
| Validation | >20–90 | 18 | 29.41 / 20.53 | 25.83 / 18.72 | 31.41 / 23.71 |
| Validation | >90–365 | 1 | 157.64 / 153.28 | 157.64 / 153.28 | 157.64 / 153.28 |
| Validation | >365 | 0 | — / — | — / — | — / — |

### UTC start quarter

| Partition | UTC start quarter | n | MAE | Median absolute error | RMSE |
| --- | --- | ---: | ---: | ---: | ---: |
| Train | 2024Q1 | 125 | 20.21 / 24.09 | 0.85 / 10.30 | 76.60 / 74.65 |
| Train | 2024Q2 | 129 | 10.14 / 14.92 | 0.85 / 9.21 | 31.32 / 29.79 |
| Train | 2024Q3 | 129 | 11.05 / 13.94 | 0.85 / 7.77 | 31.52 / 29.94 |
| Train | 2024Q4 | 199 | 8.66 / 11.73 | 0.85 / 6.63 | 32.30 / 31.38 |
| Train | 2025Q1 | 269 | 7.68 / 13.25 | 0.83 / 10.42 | 25.04 / 24.18 |
| Train | 2025Q2 | 153 | 8.64 / 11.82 | 1.00 / 8.88 | 21.00 / 19.41 |
| Train | 2025Q3 | 137 | 5.80 / 8.45 | 0.85 / 7.00 | 13.65 / 12.63 |
| Train | 2025Q4 | 81 | 2.29 / 6.27 | 0.79 / 6.17 | 6.65 / 8.00 |
| Validation | 2025Q4 | 17 | 23.93 / 23.98 | 2.33 / 8.09 | 45.26 / 42.70 |
| Validation | 2026Q1 | 119 | 4.43 / 9.59 | 0.85 / 9.96 | 8.73 / 10.38 |
| Validation | 2026Q2 | 115 | 2.29 / 8.49 | 0.83 / 8.98 | 4.74 / 8.83 |

## Long-duration underprediction

Signed error is prediction minus actual. The longest decile uses the largest rounded-up 10% by actual duration within each partition. Error share is the segment's fraction of the model's total absolute error on that partition.

| Partition | Tail | n | Underpredicted E0 / E1 | Mean signed error E0 / E1 (days) | Absolute-error share E0 / E1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Train | >20 days | 119 | 119 / 119 | -73.01 / -63.95 | 76.5% / 47.3% |
| Train | Longest 10% | 123 | 123 / 123 | -71.25 / -62.19 | 77.2% / 47.5% |
| Validation | >20 days | 19 | 19 / 19 | -36.16 / -27.52 | 57.4% / 20.7% |
| Validation | Longest 10% | 26 | 26 / 26 | -30.47 / -21.53 | 66.2% / 22.2% |

Both models underpredicted every validation issue longer than 20 days. E1 reduced the average shortfall in that group to 27.52 days. It also raised MAE from 0.64 to 10.21 days for the 128 validation issues that finished within a day. The tail error share fell partly because E1 incurred more absolute error on shorter issues.

The five largest validation Ridge errors are listed by outcome and prediction, without issue text or identifiers.

| Actual days | E0 days | E1 days | E1 signed error |
| ---: | ---: | ---: | ---: |
| 158.49 | 0.85 | 5.22 | -153.28 |
| 65.44 | 0.85 | 9.00 | -56.44 |
| 42.23 | 0.85 | 6.50 | -35.73 |
| 41.55 | 0.85 | 5.86 | -35.69 |
| 38.50 | 0.85 | 11.33 | -27.17 |

## Learning curve and plots

The curve uses the earliest 306, 611, 917 and 1,222 mature fitting rows, selected by work-start time under the same outer fitting cutoff. Each prefix has its own preprocessing and training median. The validation curve uses all 251 validation issues at each point. Prefixes change both sample size and period mix. Ridge validation MAE fell from 14.209 to 10.063 days as the fit range expanded. The baseline held near 4.77 days throughout. The design follows the course's learning-curve diagnostic and applies the project's chronological validation rules. [Training and Evaluation.pdf, pp. 15–21](research/papers/Training%20and%20Evaluation.pdf) · [Training and evaluation strategy](TRAINING_EVALUATION_STRATEGY.md#11-underfitting-overfitting-bias-variance-and-learning-curves)

- [Learning curve](artifacts/phase3-evaluation/plots/learning_curve.png)
- [Actual vs predicted](artifacts/phase3-evaluation/plots/actual_vs_predicted.png)
- [Residual distribution](artifacts/phase3-evaluation/plots/residual_distribution.png)
- [Baseline vs Ridge](artifacts/phase3-evaluation/plots/baseline_vs_ridge.png)
- [Error by actual-duration bucket](artifacts/phase3-evaluation/plots/error_by_duration_bucket.png)

## Calendar feature evidence

Ridge had a slightly better mean CV RMSE and R², while it was worse on both metrics on validation. Its in-sample R² of 0.004 shows little variance explained relative to a training-mean constant. The median minimizes absolute error among constants, while Ridge fits squared loss. With a heavily right-skewed target, a shift toward the mean helps explain the higher short-task predictions and the smaller long-task shortfall. An intercept-only squared-loss comparison would be needed to isolate the effect of the calendar inputs under the same loss. Other calendar encodings remain untested. The result supports the median for this MAE-based comparison.

## Historical feature recovery

The reviewed evidence verifies all five requested fields on **1,144 of 1,473 mature rows (77.7%)**. Title, description, type and priority, the four fields required by Configuration C, were jointly verified on **1,185 rows (80.4%)**. Among the 1,351 verified descriptions, **618 were verified blank** and 733 had content. Another 122 mature rows had unknown historical descriptions. The additional 28 validated candidates are outside the maturity-eligible partitions and outside this retrieval pass.

| Evidence at work start | Train (n=1,222) | Validation (n=251) |
| --- | ---: | ---: |
| Title | 1,096 | 226 |
| Description | 1,121 | 230 |
| Task type | 1,176 | 249 |
| Priority | 1,204 | 245 |
| Assignee | 1,165 | 245 |
| All C fields | 980 | 205 |
| All five fields | 945 | 199 |
| Verified blank description | 545 | 73 |
| Unknown description | 101 | 21 |

### Source review and scripts

- **Apache Jira.** The new collector sampled two issues per project, partition and UTC quarter where available, excluding the four Phase 2 pilot issues. It matched 99 of 111 on the first pass and all 12 transient HTTP 500s on retry. Batched search then matched all 1,355 remaining mature Jira issues. Together with Phase 2, the 1,470 mature Jira rows have exact work-start evidence. The collector checked normalized issue identity, tracker creation time to the export's recorded precision, complete returned public changelog groups with unique IDs and the first transition into In Progress. Within that public history it certified a mutable field from the tracker snapshot when the field had no logged revision at or after start. It left 148 titles, 119 descriptions, 45 types, 21 priorities and 60 assignments unverified under that rule. Source projections and the matching start values were cross-checked against the pinned archives and replayed without rejected chains. Use the original collector or a reviewed previous-value chain to recover fields with later or same-instant revisions. [Jira collector](machine-learning/jira_recovery.py) · [Replay script](machine-learning/feature_recovery.py) · [Jira issue API](https://docs.atlassian.com/software/jira/docs/api/REST/9.12.2/#api/2/issue-getIssue)
- **GitLab.** Anonymous REST calls on one development issue returned HTTP 401 for notes, label events and state events. Public GraphQL provided system activity for all three development issues. Each first visible workflow label event matched its export start to the second, while the export records a different millisecond value. The public text and edit activity support three candidate titles and three candidate descriptions. Initial labels, normalization, assignment lineage and exact clock alignment remain unresolved. The Phase 1 work-start gate yields zero verified GitLab records. [GitLab audit script](machine-learning/gitlab_recovery.py) · [GitLab evidence projection](machine-learning/recovery_evidence/gitlab-phase3-projection.json) · [GraphQL API](https://docs.gitlab.com/api/graphql/) · [GitLab notes and resource events](https://docs.gitlab.com/api/notes/#resource-events)
- **Other sources.** The public research Jira archive was refreshed in January 2022. Its newer Zenodo release is an anonymized publication of that collection, so the documented capture predates the 2024–2026 work-start cohort. [Public Jira Dataset](https://zenodo.org/records/15719919) · [Collector's methodology, PDF p. 73](https://ediss.sub.uni-hamburg.de/bitstream/ediss/11664/1/2025-05-14%20Lloyd%20PhD%20Thesis%20-%20PDF%20Version.pdf#page=73)

The [coverage report](FEATURE_RECOVERY_COVERAGE.md) breaks down verification by feature, project, UTC start quarter, partition and original fold intersection. The [coverage script](machine-learning/recovery_coverage.py) requires the reviewed SHA-256 for each input archive. The [strata CSV](artifacts/phase3-recovery/verified-coverage-strata.csv) gives project-by-quarter counts within each partition.

### Verified subset and selection bias

The 980 verified training issues and 205 validation issues for C span all six Jira projects and every mature UTC quarter. The original fold score intersections retain 156 to 173 issues each, and the first fold has 146 verified fitting rows. This makes a retrospective matched comparison feasible to consider. Representativeness remains limited:

- Completed issues and maturity cutoff rules already select the development population. The extra requirement of recoverable tracker history lowers C-field coverage to 74.4% in Sling versus 92.6% in Struts. GitLab is absent. Oak still supplies 62.5% of the C subset.
- The C subset retains 76 of 119 training issues over 20 days and 13 of 19 validation issues over 20 days. The excluded groups have more long tasks proportionally than the included groups in both partitions. The longest mature training issue remains in Configuration A and lacks complete C evidence.
- Eligibility can depend on a post-start edit, so equivalent subset membership may be unknowable at prediction time. A retrospective comparison would estimate performance on this verified cohort. Inference to the full population requires broader recovery or prospective work-start feature capture.

Configuration C's existing complete-coverage gate remains in force. An alternative subset requires a separate approval and a frozen manifest of verified issue IDs. Generate the original folds first, then intersect their fit and score IDs with that manifest. Refit E0 and E1 on identical eligible rows alongside the historical representations. Keep every valid long task with verified features. Before fitting, predeclare the practically meaningful paired MAE gain, minimum fold sizes and needed precision, and document the included and excluded duration distributions. Use training CV to rank candidate models and reserve outer validation for the predeclared confirmation.

## Future experiments prepared for review

Keep the matched training median and Configuration A on the eligible rows as controls in every approved stage. Start with a no-calendar intercept control under squared loss if the goal includes isolating the calendar effect. On an approved historical feature population, use the same fold dates, maturity rules, target and prediction boundary for each representation and estimator. Refit all learned preprocessing within each fitting window and report the scored issue counts, MAE gain, secondary metrics, fold variability and long-tail errors.

### Representations

| Order | Representation | Preparation |
| --- | --- | --- |
| 1 | Structured | UTC calendar inputs, verified type and priority, and verified description presence and length. Encode categories using fit rows. Accept verified blank descriptions. |
| 2 | TF-IDF | Verify title and description independently. Use title-only where the description was verified blank. Fit the vocabulary and IDF within each window. Start with the existing 1–2 grams, `min_df=1`, `max_features=1200` and sublinear TF. |
| 3 | MiniLM | Use verified text and a frozen `all-MiniLM-L6-v2` checkpoint, pinned to a reviewed revision. Record truncation, text normalization and the checkpoint in each record. |
| 4 | TF-IDF + MiniLM | Concatenate the two blocks with fixed treatment of block scale within each fold. Compare against both text blocks individually on identical rows. |
| 5 | Text + structured | Add verified structured inputs to each text representation. Compare each addition against its paired text-only and structured-only runs. |
| 6 | Verified historical assignee features | Add prior completed count and mean with a minimum of three eligible prior completions as the first proposed history rule. Use a fold-bounded training fallback and record history availability. Verify request and contributor assignments, use project-scoped stable identities and require resolution strictly before the request time and fitting cutoff. |

### Estimators

| Estimator | Proposed first fixed comparison |
| --- | --- |
| Ridge Regression | Start with the E1 settings. Standardize dense numeric inputs using fitting data. |
| Random Forest | Initial candidate `n_estimators=300`, `max_depth=8`, `min_samples_leaf=5`, `random_state=42`. |
| Gradient Boosting | Initial candidate `n_estimators=150`, `learning_rate=0.05`, `max_depth=3`, `min_samples_leaf=5`, `random_state=42` with squared loss. |
| XGBoost | Initial candidate `objective='reg:squarederror'`, `tree_method='hist'`, `n_estimators=150`, `learning_rate=0.05`, `max_depth=3`, `min_child_weight=5`, `reg_lambda=1`, `random_state=42`. |

First compare representations with fixed Ridge, then compare the four estimators on the same predeclared structured, text and combined feature sets. Carry the assignee ablation into the algorithm comparison only after historical attribution and contributor coverage are reviewed. Freeze preprocessing layout, estimator settings, runtime budgets and any practical MAE gain criterion before opening results for the new experiments. Use sparse representations where supported and check memory before any dense conversion. Record feature count, representation provenance, code and data digests and fitting runtime through the experiment-record API. This is a design proposal. These experiments remain unexecuted.

## Remaining blockers and approval

| Blocker | Decision or evidence needed |
| --- | --- |
| Configuration C full coverage | Recover fields with post-start changes from validated revision histories, or explicitly approve a separate retrospective matched-subset design. |
| Exact GitLab start and field lineage | Obtain an authorized source exposing millisecond event timestamps and review the original start, label and assignment mappings. |
| Verified assignee history | Reconcile the Phase 2 pilot's identity namespace with the new project-scoped Jira pseudonyms, then audit past-only contributor counts and fallback coverage by fold. Start-assignment coverage alone does not qualify the history features. |
| Generalization beyond the verified subset | Assess edit-related selection bias and establish feature availability at prediction time. The separate prospective test window and custody requirements still apply. |

The development run is recorded through the experiment-record API. The five plot files were visually checked. The original artifacts are preserved and the report links to a plot export with adjusted comparison-chart spacing generated from the recorded scores and saved model. All 26 safeguard tests passed.

Phase 4 requires separate approval. The next decision is whether to continue recovering complete revision chains or to approve design and eligibility review for a retrospective matched-subset experiment.

