# Intelligent Task Duration Estimation

**Handoff snapshot · 2026-12-13 · `main` at `387f626` plus working-tree changes**

The project estimates how many elapsed calendar days a software issue will take to resolve once work begins. The **training median is the current reference**. **A3**, a TF-IDF Ridge model trained on log durations with training-only IQR filtering, is the incumbent learned challenger. Later models made small gains on repeatedly inspected development validation data, and none passed the practical advancement screen. The prospective test is planned and uncollected. The React dashboard uses a deterministic demo estimator.

This handoff covers the current checkout, including uncommitted phase reports and study code and local ignored artifacts. A clone of `387f626` alone lacks much of this work. The saved reports and metrics establish the historical findings. This review ran the 31 safeguard tests, the two development plan commands, the development data audit and Python/JavaScript estimator smoke checks. It used saved experiment results and did not refit research models, score protected sets or alter source data.

## 1. Project overview

- **Problem and objective.** Help software teams plan schedules and communicate uncertainty using issue information known at the first recorded work start. Compare learned estimators against simple baselines under realistic chronological and label-availability constraints.
- **Use cases.** Estimate completion dates for bugs, features and maintenance work. Record estimates and eventual outcomes for team review. Research extensions include duration bands, probabilities of exceeding planning thresholds and prediction intervals.
- **Inputs and outputs.** The default research pipeline can use the recorded UTC start. Verified Jira studies add the title, optional description, type and priority available at work start. Selected research arms use verified identity, creation timestamp or earlier completion records. Output is a nonnegative estimate in calendar days. Interval and classification outputs are experimental. The UI accepts a title and task type, with optional description, priority, assignee and start date. It computes a demo completion date when a start date is present.
- **Functional requirements.** Retain valid title-only tasks, apply the training preprocessing during inference, enforce field provenance and label maturity, compare forecasts with outcomes, and report results against a baseline on identical issues.
- **Non-functional requirements.** Reproduce cohorts and model fits, preserve the decision-time boundary, protect held-out labels and identity data, disclose coverage and tail error, and record configurations with code and data provenance. The repository specifies no production latency, throughput or availability target.
- **Expected deliverables.** A reproducible study with frozen cohort definitions, preprocessing and model artifacts, an evaluation report, and a usable research inference entry point. A prospectively validated model, a model-backed dashboard and an operational rollout depend on future evidence and integration work. [Project README](README.md) · [Evaluation strategy](TRAINING_EVALUATION_STRATEGY.md)

## 2. Architecture and repository structure

The ML workspace uses Python, NumPy, pandas, SciPy, scikit-learn, Matplotlib, XGBoost, Joblib, threadpoolctl, PyTorch and Sentence Transformers with Transformers and Hugging Face tooling. Notebook execution uses IPython kernel and nbconvert. CatBoost and LightGBM are separately pinned for later studies. The browser workspace uses React 19 and Vite 8 with a lockfile, CSS and browser `localStorage`. It has no model API or database. See [Python requirements](requirements.txt), [optional study requirements](experiment/hybrid_duration/requirements-optional.txt) and [frontend manifest](package.json).

```mermaid
flowchart LR
    Raw["Seven Jira/GitLab project exports"] --> Clean["Per-project cleanup"]
    Clean -. "Related snapshots; original assembly unavailable" .-> CSV["Machine-learning CSV"]
    CSV --> Gate["Cohort gate, timestamp and target audit"]
    Gate --> A["A: calendar-only development"]
    Gate --> Recover["Reviewed work-start reconstruction"]
    Jira["Pinned Jira archive evidence"] --> Recover
    Recover --> Sub["C-Subset: verified Jira rows"]
    A --> Fit["Chronological fit and validation"]
    Sub --> Fit
    Fit --> Art["Metrics, audits and fitted bundles"]
    Art --> Replay["Python research inference"]
    UI["React form, overview and task history"] --> Rules["JavaScript demo estimator"]
    UI --> Storage["Browser localStorage"]
```

The inventory below is complete at the directory/module-group level. It groups repeated per-project CSVs, generated plots, cache entries and individual archived evidence payloads.

```text
.
├── README.md, PROJECT_CONTEXT.md, AGENTS.md (local in this checkout)
├── PHASE_1_REPORT.md through PHASE_4_REPORT.md
├── TRAINING_EVALUATION_STRATEGY.md, FEATURE_AVAILABILITY.md
├── DATA_QUALITY_COMPARISON.md, FEATURE_RECOVERY_COVERAGE.md, VERIFIED_SUBSET_DATA_QUALITY.md
├── dataset.csv, clean_web_development_completion.py
├── web_development_completion_2024_plus/          seven source project exports
├── web_development_completion_2024_plus_cleaned/  seven normalized exports
├── requirements.txt
├── index.html, package.json, package-lock.json
├── src/                                         main.jsx, App.jsx, estimator.js, demoData.js, styles.css
├── machine-learning/
│   ├── dataset.csv, cohort_plan.json, cohorts.py
│   ├── preprocessing.py, preprocessing_features.py
│   ├── feature_configs/                         A, B, C and C-Subset manifests
│   ├── feature_configuration.py, data_quality.py, recovery_coverage.py
│   ├── feature_recovery.py, jira_recovery.py, gitlab_recovery.py
│   ├── recovery_evidence/                      reviewed Jira/GitLab projections and replay inputs
│   ├── experiment_records.py, development_experiment.py, phase3_diagnostics.py
│   ├── subset_data.py, subset_experiment.py, subset_evaluation.py
│   ├── data-preprocessing.ipynb, data_preprocessing.ipynb, eda.ipynb
│   ├── text-feature-comparison/
│   │   ├── shared/                             preprocessing, split, features, fitting and plots
│   │   ├── minilm-ridge/, hybrid-ridge/           train, evaluate and saved results
│   │   ├── comparison/                         aggregate metrics, runtime, paraphrase study
│   │   └── tree-regression/                     runner, features, report, plots, notebook, results
│   ├── missing-text-experiments/                notebook, text features, evaluators and results
│   ├── model-improvement/                       runner, features, diagnostics and results
│   ├── model_improvement_experiments.ipynb
│   └── tests/                                   test_phase1.py, test_phase2.py, test_phase4.py
├── experiment/
│   ├── experiment_task_types_and_priorities.ipynb
│   ├── experiment_final_clean_phases_1_to_4.ipynb
│   ├── experiment_duration_improvement.ipynb + duration_improvement/
│   ├── experiment_ridge_validation.ipynb + ridge_validation/
│   ├── experiment_hybrid_nlp.ipynb + hybrid_duration/
│   └── experiment_predictive_duration.ipynb + predictive_duration/
├── research/papers/                            course notes and four research references
├── artifacts/                                 local caches, records, replay evidence and fitted models
└── .venv/, .codex/, .github/modernize/, sub-agent/  local runtime and agent tooling
```

`preprocessing.py` gates rows before validation, validates timestamp and identity semantics, and builds data partitions. Recovery modules audit the public tracker evidence and replay supported as-of fields. `development_experiment.py` and `subset_experiment.py` fit approved phase configurations and use `experiment_records.py` to capture run metadata and metrics. The newer research studies reuse the verified subset and layer on features, losses, routing and uncertainty. `src/main.jsx` mounts the application, `src/App.jsx` implements form/history/completion flows, and `src/estimator.js` implements the demo estimator and date arithmetic. No research bundle feeds the frontend.

## 3. Dataset and prediction-time contract

### Source and size

| Export | Records | Columns | Meaning |
| --- | ---: | ---: | --- |
| `dataset.csv` at root | 1,193 | 11 | Separate creation-to-resolution lead-time export. Two blank `Labels`. Fields include `Status`, `Priority`, `priority_value`, `Created`, `Resolved`, `Labels`, `Description`, `title`, `task_type`, `assignee_id`, `lead_time_days`. |
| `machine-learning/dataset.csv` | 1,767 | 15 | Authoritative recorded work-start-to-resolution modeling export. SHA-256 matches the frozen plan and C-Subset manifest. |
| Raw and cleaned project directories | 1,767 each | 15 each | Oak 1,048, Sling 410, Struts 139, OFBiz 115, MyFaces 33, Tapestry 19, GitLab Frontend 3. Each project keeps its row count through the checked-in cleanup. |

The six Apache projects are Jira sources. The original export collector, authoritative assembly procedure, source lifecycle mapping and original assignee pseudonymization lineage remain unverified. The repository includes later evidence collectors. The root CSV has a different prediction target and lacks a verified join to the modeling export. [Feature availability](FEATURE_AVAILABILITY.md) · [Phase 2 report](PHASE_2_REPORT.md)

| Modeling CSV fields | Parsed type | Role at prediction time |
| --- | --- | --- |
| `issue_key` | String ID | Normalize and use for deduplication, joins, quarantine, project derivation and audit. Raw key stays outside model matrices. |
| `actual_start_date` | UTC timestamp | Prediction timestamp `prediction_at`. Calendar predictors are derived here. |
| `Created` | UTC timestamp | Chronology check. Creation-to-start age was tested as an additional predictor. |
| `Resolved`, `Resolution` | UTC timestamp, categorical string | Outcome timing and audit metadata. Resolution timestamp determines when the label became observable. |
| `actual_completion_duration_days` | Nonnegative float | Target, elapsed UTC seconds from work start to resolution divided by 86,400. Fractional days are valid. |
| `title`, `Description` | Free text | Snapshot content requires as-of proof. A verified blank description is a valid state. |
| `task_type`, `Priority`, `priority_value` | Categorical strings, numeric code | Type and priority require as-of proof. Derive the code or encoding from the verified values. |
| `assignee_id` | String identity | Use only with verified as-of assignment and matching project-scoped identity lineage. |
| `assignee_average_completion_days`, `prior_completed_tasks_used`, `average_source` | Float, integer, category | Exported aggregates excluded from current training; recompute causal histories from eligible outcomes when enabled. |

Current validation removes exact duplicates, ambiguous or unsupported issue identities, missing/invalid timestamps and inconsistent creation/start/resolution order. It recovers invalid targets from timestamps and reconciles numeric disagreement with the audited elapsed time. Zero duration is eligible when the timestamps support it. The canonical 1,501 development candidates have no zero targets. They have median **0.930**, mean **11.237**, P95 **49.296**, max **591.923** days and **161** outcomes over 20 days. After maturity filtering, 1,473 remain and 138 exceed 20 days. Oak and Sling dominate. In the export snapshots for development, Normal priority accounts for 1,041/1,501, while the most frequent issue type is Task at 419/1,501. [Data quality comparison](DATA_QUALITY_COMPARISON.md)

The modeling export has 742 blank descriptions (42.0%) and no other blank source columns by a whitespace-trimmed CSV check. The development snapshot audit counted 669 title-only cases among 1,501 (44.6%). In C-Subset, verified blanks account for 476/980 train and 65/205 validation rows. The subset retains 76/119 training and 13/19 validation outcomes over 20 days. GitLab contributes zero verified subset rows and Oak contributes 62.5%. Completed-only exports, maturity filters and evidence availability all select which tasks enter the analysis. Blocking, review delays, reopened work, inactivity and working hours cannot be separated from elapsed time with the available labels. [Verified subset audit](VERIFIED_SUBSET_DATA_QUALITY.md)

### Feature configurations and evidence

| Config | Fields | Actual status |
| --- | --- | --- |
| A | UTC weekday, month, weekend flag | Full development control. Implemented and scored. |
| B | A plus snapshot text, counts, type and priority | Exploratory data-quality audit. Unknown snapshot timing makes this configuration ineligible for current model selection. |
| C | A plus fully reconstructed title, description, type and priority | Requires coverage of every mature row. Pilot archive verified four development issues and zero mature validation issues. Training gate remains in force. |
| C-Subset | Same four reconstructed fields plus calendar as permitted by each arm | Frozen complete-case retrospective Jira cohort. Validated archive and cohort hashes. Assignee history is off in Phase 4 and tested separately in later reviewed studies. |

Jira replay uses reviewed initial or direct as-of values and reliable timestamped revision evidence. Later or same-instant field changes may leave values unknown. The later collector matched start evidence on all 1,470 mature Jira rows. Four-field intersection coverage is lower. GitLab remained unresolved for comparable model inputs. A verified blank description carries evidence even when no bytes of description text remain. Keep that state distinct from unknown historical content. [Phase 3 report](PHASE_3_REPORT.md) · [Recovery coverage](FEATURE_RECOVERY_COVERAGE.md) · [Subset configuration](machine-learning/feature_configs/C-Subset.json)

## 4. Preprocessing and feature engineering

| Technique | Implementation, rationale and evidence |
| --- | --- |
| Text cleanup and missingness | Root cleaner normalizes export timestamps, text and priority and removes certain greeting/sign-off lines. Modeling cleanup normalizes Unicode, HTML layout markup and whitespace while preserving task content. Verified blank text stays empty. Title-plus-description falls back to the title. Experiments test description markers, availability, word lengths, title-only, concatenated text and separate blocks. Missing-text E4 often improved fixed settings, while tuned E2 combined hybrid had lower validation MAE. |
| TF-IDF | Learns sparse lexical features on fit-side text only. Phase 4 uses word uni/bigrams, `min_df=1`, at most 1,200 features and sublinear term frequency. Older and later studies use different vocabulary caps, analyzers and field splits. Follow-up studies compare technical cleaning, word/character representations and block weights. A3's lexical setup was competitive on the matched subset. Raw-day Ridge did poorly with the same broad representation family. |
| MiniLM | Frozen `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, mean pooling, L2 normalization, 384 dimensions and a 256-token limit including special tokens. Phase 4 truncates right. Later work tests separate fields and length-weighted description chunks. Semantic features can capture paraphrases and Phase 4's description-aware MiniLM improved over title-only MiniLM by 1.072 validation days, while both trailed the median. |
| Hybrid text | Concatenates sparse lexical and dense semantic blocks with fixed or CV-selected weights. Later designs normalize blocks, compare separate versus combined text and test SVD/PCA reduction. Weighting also changes effective Ridge regularization. Weighted E6 improved by 0.012 validation days versus A3 with a paired interval spanning zero. |
| Type, priority and numeric inputs | Normalize aliases to stable categories and an explicit fallback. Phase 4 one-hot encodes type and priority with unknowns ignored, and standardizes numeric calendar, missingness and description-length inputs within fit windows. Older `FeaturePreprocessor` variants use ordinal priority and structured history. Later experiments test calendar controls, age, text complexity counts, keyword/prompt signals, scaling, clipping and history/similarity summaries. A calendar-only squared-loss Ridge failed to beat the median. The latest age and history additions failed their matched CV retention screen. |
| Assignee, category and similar-task history | Core optional history requires prior completion strictly before both request and fit cutoff, excludes the current ID, and scopes identity by project. It uses at least three assignee outcomes, then project and global means, with count and source. Later studies test median, quantile, shrinkage and lexical/semantic neighbor statistics over causal outcome pools. These studies freeze history to fitting rows. Incremental gains were small and sensitive to the comparison. |
| Target and extremes | Canonical development retains validated extremes. Compare raw days, `log1p` with `expm1`, robust/absolute/pinball objectives, and train-only IQR filtering or winsorization. Learned day forecasts are floored at zero. A3's outer fitting fence removed 146/980 rows and retained all 980 training observations for common-population reporting and all 205 validation observations for scoring. Filtering and log transform have interacting effects. An inverse-log forecast does not automatically recover the arithmetic mean in days. |
| Feature selection | Use an explicit input allowlist, fold-local vocabulary and dimensionality fits, matched feature ablations, and predeclared CV retention criteria. Some studies record model-based or permutation importance. There is no universal supervised feature selector. Keep unknown timestamps, post-start metadata, IDs and future outcomes out of the model. |

Technical motivations come from the checked-in course notes on split roles, regularization and learning curves (pp. 9, 15–21), Hastie's Ridge overview (p. 1), Reimers and Gurevych on sentence embeddings (p. 1), and task-estimation research on effort, duration and story points (p. 1 of each). Local experiments establish applicability to this project's target. [Course notes](research/papers/Training%20and%20Evaluation.pdf) · [Ridge](research/papers/Ridge.pdf) · [Sentence-BERT](research/papers/sentence-BERT.pdf) · [Task duration study](research/papers/Applying_Machine_Learning_to_Estimate_the_Effort_and_Duration_of_Individual_Tasks_in_Software_Projects.pdf) · [Story points study](research/papers/Neo_et_al___2025___A_Predictive_Model_for_Story_Points_leveraging_features_like_readability_and_sentiment_from_User_Stor.pdf)

## 5. Training, validation and reproducibility

| Partition | UTC work-start boundary | Label maturity and size |
| --- | --- | --- |
| Development train | Before 2025-12-09 15:21:45.567 | Resolution strictly before validation starts. 1,236 candidates, 1,222 mature. |
| Development validation | From that instant to 2026-06-30 12:08:33.001 exclusive | Resolution strictly before development ends. 265 candidates, 251 mature. |
| C-Subset | Same boundaries on verified Jira intersection | 980 mature train, 205 validation, 29 occupied validation UTC weeks. |
| Historical evaluation | 266 frozen IDs from the previously scored holdout | Quarantine by ID takes precedence over dates and corrected starts. Current development runners never score these IDs. |
| Prospective evaluation | 2027-01-01 inclusive through 2027-04-01 exclusive | Planned and uncollected. First maturity review 2028-04-01 UTC. Registry, custody and independent scorer remain open. |

The five expanding chronological folds group tied starts, then remove fitting labels as of each scoring cutoff. C-Subset intersects the original fold cutoffs with verified IDs. Its fit/score sizes are **146/157, 302/167, 470/156, 624/173, 798/171**. Each model and baseline uses identical score rows and its own fit-window-only vocabulary, scaler, category mapping, filtering fences and outcome references. Fit eligibility requires at least 100 rows on each side of each subset fold. Validation requires at least 150 rows across at least 20 occupied weeks. [Cohort registry](machine-learning/cohort_plan.json) · [Phase 4 report](PHASE_4_REPORT.md)

- **Estimators.** Global median and mean, type or type/priority medians, causal neighbor medians, Ridge, Huber and median quantile linear regression, Random Forest, Gradient Boosting, XGBoost and CatBoost. Hybrid code also has an optional LightGBM branch. Predictive-duration adds dummy, logistic, forest, XGBoost and CatBoost classification, hard and probabilistic expert routing, historical empirical intervals, linear/boosting/CatBoost quantiles and chronological conformalized quantile regression.
- **Configurations.** A and Phase 4 fix Ridge at `alpha=1`, `solver=lsqr`, `tol=1e-4`, seed 42. Archived text Ridge selects `alpha=100` from 0.01–1,000 via validation. Archived tree winner is absolute-error Gradient Boosting, 80 trees, depth 2, learning rate 0.05. Archived tuned XGBoost winners use 100 trees, depth 2, learning rate 0.05, histogram trees, `max_bin=64`, `min_child_weight=2`, column sample 0.5, `reg_alpha=0.1`, `reg_lambda=8` and absolute loss on log targets. Later duration tree grids start with 48 estimators and depths 2/4, and hybrid tree comparisons generally use 48 estimators, depth 3. A3 uses separate title and description TF-IDF, the default Ridge alpha 1 and fold-local IQR/log treatment. L1 uses alpha 1 and title/description weights 1/2. The exact candidate grids, feature weights, losses, installed optional learners and split hashes are recorded in the result index below.
- **Selection.** Older archived studies used validation MAE for model choice, in some cases after CV, then assessed the repeatedly used historical holdout. Newer studies screen on mean chronological CV MAE and inspect matched validation, with an advancement threshold of at least four median fold wins and a paired weekly lower gain bound above **0.5 days**. Follow-up studies also require the two-week lower bound above zero. Paired resampling uses 5,000 draws, with uncertainty conditional on the fitted models, cohort and block design.
- **Evaluation.** Primary MAE in elapsed days. Secondary RMSE, R², median absolute error and signed error, plus Spearman where defined. Inspect title presence, project, task type, priority and duration strata with counts. Report tail underprediction and error share. Classification uses macro F1, average precision, Brier and calibration. Quantile experiments report pinball loss, coverage, width and crossing. Current validation is reused, so ranks and intervals remain development evidence.
- **Reproduce.** Retain source, cohort, archive and checkpoint SHA-256 values, boundary dates and fold definitions, issue membership, code state including working-source hashes, package versions, seeds, threads, transforms, parameters and runtime. `experiment_records.py` reserves a unique run directory and writes the configuration and metrics once. The later research scripts write named study outputs, so use a new output directory for repeat runs. [Strategy](TRAINING_EVALUATION_STRATEGY.md)

## 6. Experiment history and results

The tables consolidate the main baselines, all Phase 4 variants, reported finalists and consequential controls. The result index links the full per-candidate tables, including unsuccessful settings. IDs are local to a study. MAE and RMSE are in calendar days. RMSE and R² refer to validation here. Gain is the percentage reduction in validation MAE versus the within-study median. Positive gain favors the candidate. A dash indicates an unavailable metric or one that does not apply to that selection design. Values are rounded.

| Study / experiment | Model and feature set | Fit configuration | Train MAE | CV MAE | Val MAE | Val RMSE | Val R² | Gain | Finding |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Archived snapshot / median | Constant | Full fit, days | 9.289 | — | 4.769 | 13.607 | −0.101 | 0.0% | Reference for archived validation |
| Archived text / MiniLM | Ridge, MiniLM + structure | Separate text blocks, days, α 100 | 12.446 | — | 8.517 | 13.688 | −0.114 | −78.6% | Higher error than median |
| Archived text / Hybrid | Ridge, TF-IDF + MiniLM + structure | Separate text blocks, days, α 100 | 12.337 | — | 8.502 | 13.695 | −0.115 | −78.3% | 0.015-day MAE gain over MiniLM, with worse RMSE |
| Archived trees / 6 | Gradient Boosting, hybrid text | Absolute loss, days | 8.930 | — | 4.681 | 13.410 | −0.069 | +1.8% | Tree validation winner |
| Archived model improvement / tune-091 | XGBoost, TF-IDF + structure | Absolute loss, log1p | 9.011 | 7.454 | 4.656 | 13.453 | −0.076 | +2.4% | Small validation gain |
| Archived missing text / median | Constant | Full fit, days | — | 7.544 | 4.769 | 13.607 | −0.101 | 0.0% | Fold baseline |
| Archived missing text / E2 | XGBoost, combined hybrid | Absolute loss, log1p | — | 7.492 | 4.639 | 13.479 | −0.081 | +2.7% | Validation winner |
| Archived missing text / E2 | Gradient Boosting, combined hybrid | Days | — | 7.523 | 4.646 | 13.480 | −0.081 | +2.6% | Gradient Boosting finalist |
| Archived missing text / E1 | Random Forest, title MiniLM | log1p | — | 7.598 | 4.881 | 13.102 | −0.021 | −2.3% | Forest finalist |
| Archived missing text / E3 | Ridge, combined hybrid + counts | log1p | — | 7.548 | 5.253 | 13.381 | −0.065 | −10.1% | Ridge finalist |
| Phase 3 A / E0 | Median | Full mature fit, days | 9.289 | 7.572 | 4.769 | 13.607 | −0.101 | 0.0% | Retained A reference |
| Phase 3 A / E1 | Ridge, calendar | Fixed squared-loss Ridge, days | 13.179 | 9.998 | 10.063 | 14.501 | −0.251 | −111.0% | Lost all five folds |
| Phase 4 / E0 | Median | Full subset fit, days | 7.118 | 6.347 | 4.818 | 14.370 | −0.095 | 0.0% | Retained subset reference |
| Phase 4 / E1 | Mean | Full subset fit, days | 10.081 | 8.628 | 7.805 | 13.919 | −0.028 | −62.0% | Squared-loss constant |
| Phase 4 / E2 | Ridge, structure | Fixed Ridge, days | 9.426 | 8.928 | 8.703 | 15.187 | −0.223 | −80.6% | Lowest validation MAE among the nine Ridge arms |
| Phase 4 / E3 | Ridge, title TF-IDF | Fixed Ridge, days | 6.502 | 8.682 | 9.142 | 17.036 | −0.539 | −89.7% | CV leader among Ridge arms |
| Phase 4 / E4 | Ridge, title MiniLM | Fixed Ridge, days | 9.019 | 9.048 | 10.678 | 16.708 | −0.481 | −121.6% | Weak transfer |
| Phase 4 / E5 | Ridge, full-text TF-IDF | Fixed Ridge, days | 7.553 | 9.047 | 10.085 | 16.759 | −0.490 | −109.3% | Worse than title TF-IDF |
| Phase 4 / E6 | Ridge, full-text MiniLM | Fixed Ridge, days | 9.089 | 8.900 | 9.606 | 15.210 | −0.227 | −99.4% | Improved over E4 |
| Phase 4 / E7 | Ridge, full-text hybrid | Fixed Ridge, days | 7.021 | 9.160 | 10.753 | 17.483 | −0.621 | −123.2% | Fusion increased validation MAE versus either block |
| Phase 4 / E8 | Ridge, TF-IDF + structure | Fixed Ridge, days | 7.261 | 9.062 | 10.599 | 17.554 | −0.634 | −120.0% | Increased MAE versus E5 |
| Phase 4 / E9 | Ridge, MiniLM + structure | Fixed Ridge, days | 8.711 | 9.116 | 9.914 | 15.635 | −0.297 | −105.8% | Increased MAE versus E6 |
| Phase 4 / E10 | Ridge, hybrid + structure | Fixed Ridge, days | 6.797 | 9.130 | 11.285 | 17.944 | −0.708 | −134.2% | Highest validation MAE of Phase 4 |
| Duration improvement / B2 → A3 | Ridge, separate title/description TF-IDF | Training IQR, log1p | 6.580 | 6.265 | 4.635 | 14.226 | −0.073 | +3.8% | CV leader, incumbent learned challenger |
| Duration improvement / E10 | XGBoost, structured + counts + TF-IDF | Full fit, absolute loss, log1p | 6.951 | 6.296 | 4.710 | 14.303 | −0.085 | +2.3% | Modest gain without IQR filtering |
| Duration improvement / E4 | MiniLM causal neighbor median | K=20, days | 7.105 | 6.380 | 4.799 | 14.212 | −0.071 | +0.4% | Retrieval alone offered little gain |
| Ridge validation / L1 | Ridge, weighted title/description TF-IDF | Training IQR, log1p | 6.488 | 6.254 | 4.629 | 14.222 | −0.073 | +3.9% | CV leader; +0.006 days vs A3, interval crosses zero |
| Ridge validation / Tα2 | Ridge, separate title/description TF-IDF | Training IQR, log1p, α 0.1 | 6.240 | 6.284 | 4.622 | 14.211 | −0.071 | +4.1% | Lowest validation MAE in this search; exploratory |
| Ridge validation / P7H | Hard-routed Ridge, title/description TF-IDF | Full fit, log1p, 7-day gate | 4.334 | 6.268 | 5.187 | 14.848 | −0.169 | −7.6% | Best routed design by CV; failed consistency screen |
| Hybrid NLP / E6 | Ridge, weighted TF-IDF + MiniLM | Training IQR, log1p | 6.594 | 6.226 | 4.623 | 14.204 | −0.070 | +4.1% | Small incremental gain versus A3 |
| Hybrid NLP / E11 | Ridge, hybrid + verified structure/project | Training IQR, log1p | 6.572 | 6.233 | 4.610 | 14.183 | −0.067 | +4.3% | Lowest observed validation MAE in the hybrid search |
| Hybrid Q1 / Predictive PD-E3 | Median quantile on weighted E6 | Training IQR, log1p | 6.918 | 6.218 | 4.684 | 14.378 | −0.096 | +2.8% | Frozen primary CV candidate, behind A3 on validation |
| Predictive / PD-E4-drop-age | Weighted hybrid, age ablation | Matched feature regression | 6.538 | 6.216 | 4.608 | 14.218 | −0.072 | +4.4% | Best exploratory mean CV, failed advancement |
| Predictive / PD-single-boosting | Direct Gradient Boosting, reduced design | Single-stage control | 6.843 | 6.244 | 4.719 | 14.252 | −0.077 | +2.1% | Matched single-stage CV leader |
| Predictive / PD-E8-median-boosting | Logistic gate + boosting experts | Median of mixture | 6.774 | 6.250 | 4.604 | 14.010 | −0.041 | +4.5% | Routed CV leader; higher CV MAE than direct control |
| Predictive / PD-E8-median-median_quantile | Logistic gate + median quantile experts | Median of mixture | 6.759 | 6.297 | 4.560 | 13.931 | −0.029 | +5.4% | Lowest observed non-oracle validation MAE in this grid |
| IQR notebook / A E0 | Median, filtered cohort | Dataset filtered before splitting | 2.830 | — | 2.101 | 4.224 | −0.163 | 0.0% | Exploratory, 227 validation rows |
| IQR notebook / A E1 | Calendar Ridge, filtered cohort | Dataset filtered before splitting | 3.643 | — | 2.929 | 4.036 | −0.061 | −39.4% | Loses to median on filtered population |
| IQR notebook / subset E0 | Median, filtered verified Jira | Dataset filtered before splitting | 2.709 | 2.425 | 2.143 | 4.298 | −0.178 | 0.0% | Exploratory, 186 validation rows |
| IQR notebook / subset E3 | Title TF-IDF Ridge, filtered verified Jira | Dataset filtered before splitting | 2.399 | 3.523 | 3.019 | 4.484 | −0.282 | −40.9% | Better in-sample fit, worse CV and validation |

Archived historical holdout results use the same 266 issue IDs, with different fit/refit protocols. Tree experiment 6 scored **5.807 MAE / 13.315 RMSE / −0.142 R²** versus its training median's **5.684 MAE**. Model-improvement XGBoost scored **5.771 / 13.260 / −0.133** versus its refit median's **5.679**. Missing-text XGBoost scored **5.710 / 13.254 / −0.132** against **5.679**, with a paired improvement interval of **−0.225 to +0.193 days**. These scores establish no MAE advantage over the matched medians. The tree study used its original training model, while the later studies refit eligible pre-test data.

### Findings that survive the comparison

- **Retain the median for planning comparisons.** A3 improved on the matched subset median by about **0.184 days** with weekly 95% interval **[+0.071, +0.289]**, beating it in four of five folds. This falls below the practical advancement screen. A3 maintains the research incumbent role. PD-E3 led its frozen point comparison, and the lower observed PD-E8 score came from a broader validation grid. Oracle routing uses actual durations to pick groups and is diagnostic only.
- **Weak transfer and long-tail misses are repeatedly observed.** All Phase 4 Ridge arms lost to both baseline constants on validation and to the median in every fold. Low training errors and much worse validation errors suggest poor transfer. Likely contributors include limited sample support, a right-skewed target, differences between chronological periods and squared-loss emphasis on the tail. Their individual contributions remain uncertain. PD-E3 underestimated all 13 tasks over 20 days, which made up 55.8% of its absolute error.
- **Loss choice matters in controlled designs.** The duration-improvement study found improvement in all 12 matched absolute-vs-squared tree comparisons within its design. Benefits varied in later hybrid comparisons. Early log-target experiments often improved MAE. On the verified subset, log and IQR effects interacted. Keep validation and evaluation outcomes fixed when comparing treatments.
- **Complexity and routing did not clear the bar.** Description handling, lexical/semantic fusion, field weighting, reduction, verified history, retrieval, age, Huber, quantile losses, gated experts and OOF calibration were already explored. Additional feature blocks often improved one matched contrast with weak or mixed evidence across folds. Classification had useful ranking signal in some tasks. Selected >7 and >20 day classifiers had zero positive recall at their evaluated decision rule. The selected boosting interval covered 78.0% at a nominal 80%, with 14.85 days mean width and 7.7% coverage for >20-day tasks. CQR covered 75.6% overall and 0% in that tail. Repeating the same grids on the same validation rows adds limited evidence.
- **Global outlier filtering changes the question.** `experiment_task_types_and_priorities.ipynb` produced an exploratory 1,542-row `final-clean.csv` after removing 225 outcome-dependent outliers from the archived 1,767-row export. The phase-replay notebook then retained 1,305 development candidates, 1,072 mature train and 227 mature validation. Its approximate 2–3 day MAEs cannot be compared with the canonical 4–5 day reference or used as a performance claim. This artifact also contains historical IDs. Follow the canonical loader for new research.

### Complete study result index

| Study | Results, configurations and audit |
| --- | --- |
| EDA, preprocessing and final-clean variants | [EDA](machine-learning/eda.ipynb), [older preprocessing](machine-learning/data-preprocessing.ipynb), [work-start preprocessing](machine-learning/data_preprocessing.ipynb), [type/priority with IQR export](experiment/experiment_task_types_and_priorities.ipynb), [IQR phase replay](experiment/experiment_final_clean_phases_1_to_4.ipynb) |
| Early text Ridge | [Comparison README](machine-learning/text-feature-comparison/README.md), [comparison JSON](machine-learning/text-feature-comparison/comparison/results/comparison.json), [MiniLM search](machine-learning/text-feature-comparison/minilm-ridge/results/training.json), [hybrid search](machine-learning/text-feature-comparison/hybrid-ridge/results/training.json) |
| Archived trees | [32 split/experiment metric rows](machine-learning/text-feature-comparison/tree-regression/results/metrics.csv), [all grid settings](machine-learning/text-feature-comparison/tree-regression/results/configurations.json), [report](machine-learning/text-feature-comparison/tree-regression/results/report.md) |
| Archived model improvement | [Fit/CV/validation/test results](machine-learning/model-improvement/results/experiment_results.csv), [CV summary](machine-learning/model-improvement/results/cross_validation_summary.csv), [winner parameters](machine-learning/model-improvement/results/best_hyperparameters.json), [report](machine-learning/model-improvement/README.md) |
| Archived missing text | [All 96 combinations](machine-learning/missing-text-experiments/results/model_comparison.csv), [CV trials](machine-learning/missing-text-experiments/results/cv_trials.csv), [winner parameters](machine-learning/missing-text-experiments/results/selection.json), [report](machine-learning/missing-text-experiments/README.md) |
| A and C-Subset | [Phase 3 A report and run links](PHASE_3_REPORT.md), [Phase 4 E0–E10 report and run links](PHASE_4_REPORT.md) |
| Duration improvement | [All 106 configurations](experiment/duration_improvement/experiment_results.csv), [protocol](experiment/duration_improvement/protocol.json), [report](experiment/duration_improvement/report.md), [audit](experiment/duration_improvement/leakage_audit.md) |
| Ridge validation | [All 57 configurations](experiment/ridge_validation/experiment_results.csv), [protocol](experiment/ridge_validation/protocol.json), [report](experiment/ridge_validation/report.md), [audit](experiment/ridge_validation/leakage_audit.md) |
| Hybrid NLP | [All 88 scenarios](experiment/hybrid_duration/experiment_results.csv), [configuration](experiment/hybrid_duration/experiment_config.json), [report](experiment/hybrid_duration/FINAL_REPORT.md), [audit](experiment/hybrid_duration/leakage_audit.md) |
| Predictive duration | [64 point rows](experiment/predictive_duration/experiment_results.csv), [classification](experiment/predictive_duration/classification_results.csv), [intervals](experiment/predictive_duration/prediction_interval_metrics.csv), [configuration](experiment/predictive_duration/experiment_config.json), [report](experiment/predictive_duration/EXPERIMENT_REPORT.md), [audit](experiment/predictive_duration/leakage_audit.md) |

## 7. Technical decisions

| Decision | Reason and trade-off | State |
| --- | --- | --- |
| Estimate elapsed days at work start | The modeling export contains start/resolution timestamps and later work-start evidence. Lead time, working time, effort and story points need different labels. Tracker resolution semantics still need prospective confirmation. | Fixed for these studies |
| Quarantine the previously scored test and enroll a new future cohort | Reused 266 IDs can document retrospective comparisons. Chronology and locked identities prevent reuse as a fresh holdout. The prospective design needs a custodian and time for outcomes to mature. | Historical isolation implemented, fresh evaluation planned |
| A first, verified C-Subset for feature research | A has usable provenance everywhere. B snapshot fields can contain future edits. Complete C coverage is unavailable. The subset enables matched development experiments at the cost of source and duration selection. | A retained as control, C-Subset restricted to retrospective research |
| Keep verified blank descriptions | Allows title-only requests and avoids filtering a large fraction of usable cases. Coverage checks and paired ablations handle the distinction between blank and unknown. | Implemented |
| Median reference with one incumbent challenger | The median aligns with the primary loss. A3 is the learned incumbent because its gains are reproducible on the matched validation set and later work did not establish a practical upgrade. The median and A3 both substantially underestimate the long tail. | Provisional pending independent evidence |
| Keep full eligible outcomes in scoring | Timestamp-invalid rows are audited and removed; plausible long elapsed durations matter to planning. Training-only target treatments allow sensitivity analysis without changing evaluation membership. | Canonical; final-clean notebook remains exploratory |
| Keep inference research-local | Python bundles and replay checks exist, while the dashboard can demonstrate workflows independently. A live model API requires a production data contract, model decision, calibration and monitoring. | Demo and research code implemented, integration pending |

## 8. Status, known issues and documentation conflicts

| State | Details |
| --- | --- |
| Completed | Source audit, chronological cohort isolation, calendar baseline and Ridge, Jira evidence reconstruction, pinned subset experiments and follow-up duration/Ridge/hybrid/predictive studies. React prototype and saved research bundle APIs. The local safeguard suite passed 31 tests. |
| Active working-tree research | Phase 1–4 changes, experiment code and reports exist partly as uncommitted or untracked work. Preserve source/results and package approved dependencies and evidence before transferring to a clean clone. |
| Blocked or retired paths | Archived text, tree, model-improvement, missing-text and old EDA workflows contain intentional archival guards. Full Config C training remains fail-closed on coverage. Phase 4's report describes its next log/learner comparison as unexecuted at that phase; later work studies these factors under its own protocols. |
| Reproduction bug | `experiment_predictive_duration.ipynb` has a saved `ModuleNotFoundError: No module named 'catboost'` in its setup and execution cell. The later report, CSVs and saved verification JSON record a separate successful artifact replay. The active local environment also lacks CatBoost. This handoff verified the reports/configs and calendar inference, with no fresh predictive rerun. |
| Data and interface limitations | C-Subset depends on three pinned archive files in ignored `artifacts/phase3-recovery/` and a local MiniLM cache. Git ignores saved Joblib bundles. Fresh clone portability requires explicitly transferring or regenerating the exact inputs. Browser date arithmetic uses day-level demo dates; research uses elapsed fractional UTC days. Demo type/priority labels also differ from canonical aliases. |
| Open research questions | Which work-start planning signals improve decisions enough to justify rollout? How much are the tail and project effects explained by blockers, inactive time, review and reopening? Can coverage and calibration hold in new periods, for unseen projects and for title-only tasks? |
| Documentation precedence | Use the code, cohort plan, archived guards and exact run records when README commands conflict. The root README's model summary foregrounds the older snapshot XGBoost result and some archived READMEs still show runnable commands. The dashboard's demo counts are illustrative; the current root CSV has 11 headers. The two local course PDF names have identical contents by SHA-256. |

Git history shows project initialization, an early preprocessing notebook, data-cleaning changes, EDA (`ea3add5`), text experiments (`c585f4f`) and weak initial model work at `387f626`. It cannot establish the issue trackers' field revision history. The later checkout state is best reconstructed from the working-tree reports, pinned manifests and saved result files.

## 9. Prioritized roadmap

| Priority | Task and purpose | Dependencies | Expected outcome |
| --- | --- | --- | --- |
| P0 | Prepare prospective enrollment and independent label custody before its start date. Freeze scope, tracker start/completion/reopening rules, issue IDs, missing-input policy and acceptance metrics. | Tracker owner, snapshot collector, custodian, cohort plan and scoring protocol | Immutable enrollment register, ongoing follow-up and an auditable independent evaluation when labels mature |
| P0 | Make the working-tree study portable. Capture code and review recordings in version control, provide a manifest for ignored archive/checkpoint files, and document a verified environment including the predictive CatBoost dependency. | Maintainer review, suitable evidence storage and package/runtime access | A second developer can reproduce the pinned cohort and replay artifacts from a fresh checkout |
| P1 | Expand work-start evidence and project coverage. Capture original effort or estimate, typed dependencies, parent/child hierarchy, component, assignment and active workload. Gather later status events for diagnosis. | Timestamped tracker events, identity governance and sufficient data from underrepresented projects | Broader eligible cohorts and justified new predictors; auditable reasons for long elapsed times |
| P1 | Improve reliability for long tasks. Predeclare threshold/action costs, required tail sample sizes, calibration metrics and acceptable coverage/width. Compare a median, A3 and one prespecified challenger. | More tail labels, as-of features, and an untouched later development period or independent protocol | A threshold or interval with quantified decision value and tail reliability |
| P2 | Run a small matched experiment when new evidence arrives. Consider stronger as-of structured signals, direct conditional quantiles, or a squared-loss intercept control for calendar attribution. | Frozen reference fits, matched chronology and prespecified selection metric | A credible incremental effect with uncertainty, fold stability and subgroup diagnostics |
| P2 | Integrate the accepted estimator. Define timestamp and taxonomy mapping, optional fields, stable versioned IO, fallback behavior, interval UX, integration tests and model/data monitoring. | Approved prospective performance and a supported live feature store as required | A dashboard backed by a versioned, auditable prediction service |

## 10. Setup, execution and inference

### Environment and data

From the repository root, use the checked-in dependencies. `requirements.txt` names Python 3.13. Several saved studies and the current passing test environment use Python 3.14.1. Match the intended run's recorded Python/package versions when reproducing it. macOS XGBoost may need `libomp` as described in the older experiment README. Use Node 20.19+ within the 20.x line or 22.12+ per the locked Vite engine range. The Node smoke check used 22.17.1.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m nbconvert --version
npm ci
npm run dev
# In a separate check, build the browser bundle.
npm run build
```

An existing compatible environment can be activated directly. Use `machine-learning/dataset.csv` at its original path or the supported `--dataset` option on the A runner. Config A needs no recovery archive. For verified text studies, stage all four evidence files at the paths and SHA-256 values recorded in [C-Subset.json](machine-learning/feature_configs/C-Subset.json). Three are local artifacts. A fresh API scrape can differ from the pinned bytes. Keep the local recovery identity key outside any handoff payload. Stage the matching MiniLM snapshot under `artifacts/preprocessing/model_cache`, in the Hugging Face cache layout `models--sentence-transformers--all-MiniLM-L6-v2/snapshots/<revision>`. C-Subset opens the local weights and tokenizer with `local_files_only=True`. Verify the dataset, archive and checkpoint digests against the matching configuration before fitting.

The original per-project cleanup CLI is `python clean_web_development_completion.py` from the repository root. It writes `web_development_completion_2024_plus_cleaned/` from the raw directory. The checked-in cleaned exports already exist. It does not supply the original modeled CSV assembly or current work-start evidence.

### Validate, train and read results

```sh
PYTHONPATH=machine-learning python -m unittest discover -s machine-learning/tests -v
python machine-learning/data_quality.py
python machine-learning/development_experiment.py
python machine-learning/subset_experiment.py
```

The last two commands are plan-only and should report **1,222/251** and **980/205** respectively, each with five chronological folds. The audited data-quality command reports snapshot counts and target distribution. To execute the recorded development procedures when approved for training, use the existing CLI switches:

```sh
python machine-learning/development_experiment.py --config A --approved-training --phase3-diagnostics
python machine-learning/subset_experiment.py --approved-training
```

Inspect the printed run directory under `artifacts/development-experiments/` or `artifacts/subset-experiments/` for `configuration.json`, `metrics.json`, diagnostics and the trusted local bundle. `--output` sets the destination root. A run with missing `metrics.json` is incomplete. Config C requires `--archive` and `--reviewed-sha256` and stops if any mature row lacks its selected evidence. Recovery usage is documented in [Phase 2](PHASE_2_REPORT.md) and [Phase 3](PHASE_3_REPORT.md).

### Reproduce research notebooks without replacing stored results

Start the notebook from this checkout using the project kernel. Its setup locates the repository root by `machine-learning/cohort_plan.json`. The duration, Ridge and hybrid notebooks accept output overrides:

```sh
scratch=$(mktemp -d)
DURATION_IMPROVEMENT_OUTPUT="$scratch/duration" python -m nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=-1 --output-dir="$scratch" experiment/experiment_duration_improvement.ipynb
RIDGE_VALIDATION_OUTPUT="$scratch/ridge" python -m nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=-1 --output-dir="$scratch" experiment/experiment_ridge_validation.ipynb
HYBRID_DURATION_OUTPUT="$scratch/hybrid" python -m nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=-1 --output-dir="$scratch" experiment/experiment_hybrid_nlp.ipynb
```

The standard hybrid report records LightGBM and CatBoost as unavailable for that fit. Enabling either changes the candidate set. Predictive-duration reads prior hybrid configuration and validation outputs from its normal repository study directory. It requires matching local inputs and CatBoost 1.2.10 in the kernel. The notebook and default script write to `experiment/predictive_duration/`. For a scratch replay use the runner's explicit destination:

```sh
python -m pip install 'catboost==1.2.10'
PYTHONPATH=experiment/predictive_duration python -c \
  'from pathlib import Path; import sys; from predictive_pipeline import run; run(Path(sys.argv[1]))' \
  "$scratch/predictive"
```

These study reruns may populate local caches. Compare the generated configuration, cohort and fold identities, baseline predictions, scored row counts and metrics against the result index. Inspect archived notebooks as saved records. Do not remove archival guards to rerun them, or use the IQR export notebook to prepare canonical evaluation data.

### Local research inference

This Config A example was verified against the existing saved bundle. Substitute the exact recorded run directory for reproducibility if there are several. The synthetic key uses a supported Jira prefix. A valid issue key and work-start timestamp at or after the fitting cutoff are required.

```sh
PYTHONPATH=machine-learning python - <<'PY'
from pathlib import Path
import joblib
import pandas as pd
from development_experiment import predict_work_start

bundle_path = sorted(Path("artifacts/development-experiments").glob("*/development_model.joblib"))[-1]
bundle = joblib.load(bundle_path)
rows = pd.DataFrame({
    "issue_key": ["OAK-999999"],
    "prediction_at": ["2026-06-15T09:00:00Z"],
})
print("Median reference days:", bundle["training_median_days"])
print("Calendar Ridge days:", predict_work_start(bundle, rows)[0])
PY
```

Use only trusted Joblib files. For Phase 4 use `subset_experiment.predict_verified` with the saved bundle, valid Jira development rows, `prediction_at`, `snapshot_at`, the four selected fields and their evidence columns. A verified blank description is allowed. Use `run_duration.fit_text_predictor(protocol)` for the incumbent-style title/optional-description research helper and A3's frozen protocol from the duration improvement study. For hybrid and predictive artifacts, use `run_hybrid.predict_verified` and `predictive_pipeline.score_saved` with the saved sub-bundle matching the intended point, classifier or interval output. These APIs require their recorded provenance, project schema and checkpoint where applicable. The predictive-duration [saved replay record](experiment/predictive_duration/saved_model_verification.json) shows which bundles and request variants were verified by that study.

The dependency installation, browser build and full training/reproduction commands are mapped to repository entry points. This documentation pass executed the plan commands, data audit, tests, nbconvert version check, a Python bundle smoke test and a JavaScript estimator smoke test. Full environment installation and full experiment execution were outside the documentation verification.

## 11. Instructions for future AI agents

1. Read this handoff, the applicable `AGENTS.md`, the evaluation strategy and the current run's code and source artifacts before changing anything. Inspect working-tree changes and preserve existing behavior and user work.
2. State the target, prediction timestamp, cohort and field provenance before training. Verify issue identity, maturity, as-of values and feature allowlists. Refit learned transformations within each fit window and exclude scoring labels from all history.
3. Preserve the historical quarantine and prospective registry. Never remove, filter, relabel or reopen protected test observations to improve the reported score. Test labels enter only the approved independent scoring path after freezing model and protocol.
4. Compare candidates against the same fitting median and, where appropriate, A3 on identical rows. Report sample counts, point metrics, paired gains and uncertainty, and long-task errors. Keep oracle routing and exploratory validation rankings out of advancement decisions.
5. Avoid repeating failed grids without a defined change in data, hypothesis or methodology. Record data/code and evidence hashes, versions, features, folds, hyperparameters and runtime before interpreting results.
6. Preserve experiment artifacts, never fabricate missing metrics or claim gains without evidence, and document significant changes. Update `PROJECT_CONTEXT.md` as the system or evidence changes.

## 12. Important file references

| Path | Purpose and when to read |
| --- | --- |
| [README.md](README.md) | Original objectives, planned user workflow and dashboard quick start. |
| [TRAINING_EVALUATION_STRATEGY.md](TRAINING_EVALUATION_STRATEGY.md) | Governing fit, evaluation and advancement methodology. Read before a new experiment. |
| [FEATURE_AVAILABILITY.md](FEATURE_AVAILABILITY.md), [FEATURE_RECOVERY_COVERAGE.md](FEATURE_RECOVERY_COVERAGE.md) | Field provenance, tracker gaps and subset recovery coverage. Read before adding inputs. |
| [machine-learning/cohort_plan.json](machine-learning/cohort_plan.json), [cohorts.py](machine-learning/cohorts.py) | Frozen dates, historical quarantine and membership rules. |
| [machine-learning/preprocessing.py](machine-learning/preprocessing.py), [preprocessing_features.py](machine-learning/preprocessing_features.py) | Target validation, split, history and shared text transforms. Read before touching data or inference. |
| [machine-learning/jira_recovery.py](machine-learning/jira_recovery.py), [gitlab_recovery.py](machine-learning/gitlab_recovery.py), [feature_recovery.py](machine-learning/feature_recovery.py) | Collectors, projections and provenance replay. |
| [machine-learning/development_experiment.py](machine-learning/development_experiment.py), [experiment_records.py](machine-learning/experiment_records.py) | A/C runner, inference entry point and write-once records. |
| [machine-learning/subset_data.py](machine-learning/subset_data.py), [subset_experiment.py](machine-learning/subset_experiment.py), [subset_evaluation.py](machine-learning/subset_evaluation.py) | Pinned verified subset, Phase 4 model runner and matched metrics. |
| [PHASE_1_REPORT.md](PHASE_1_REPORT.md), [PHASE_2_REPORT.md](PHASE_2_REPORT.md), [PHASE_3_REPORT.md](PHASE_3_REPORT.md), [PHASE_4_REPORT.md](PHASE_4_REPORT.md) | Data guardrails through verified-text experiments. Read in order for design history. |
| [experiment/duration_improvement/run_duration.py](experiment/duration_improvement/run_duration.py), [ridge_validation.py](experiment/ridge_validation/ridge_validation.py) | A3 origin, target/loss ablations and incumbent validation. |
| [experiment/hybrid_duration/run_hybrid.py](experiment/hybrid_duration/run_hybrid.py), [predictive_pipeline.py](experiment/predictive_duration/predictive_pipeline.py) | Later studies and replay entry points for fusion, features, routing and uncertainty. |
| [machine-learning/tests/](machine-learning/tests/) | Tests for protected memberships, label maturity, verification, history, transformations and records. |
| [src/App.jsx](src/App.jsx), [src/estimator.js](src/estimator.js) | UI state and estimate/completion behavior. Read before frontend integration. |

### Verification limits

The original dataset collector and tracker mappings, external source completeness, future registry/label custody, model transfer to new projects and independent test performance could not be established from this checkout. Local artifact paths may be absent after cloning. Treat cached notebook results, successful artifact replay records and the dependency failure as separate evidence about what ran and what remains reproducible in the current environment.
