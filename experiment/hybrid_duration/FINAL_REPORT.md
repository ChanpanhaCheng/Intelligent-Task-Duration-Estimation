# Hybrid NLP and predictive feature experiment

**Keep the unfiltered median as the production reference and A3 as the incumbent learned model.**

The CV-frozen challenger **Q1 · Median quantile on E6** scored **4.684 days** on 205 reused validation tasks. The training median scored **4.818**, A3 scored **4.635**, and L1 scored **4.629**. The gain against the median was **+0.135 days** with a paired weekly 95% interval **[+0.027, +0.235]**. It beat the median in **5/5** training folds and A3 in **3/5**. The gain against A3 was -0.049 days [-0.113, +0.015].

The strongest new candidate selected by CV was **Q1 · Median quantile on E6**, with 6.218 mean CV MAE and 4.684 validation MAE. The strongest new representation under the matched Ridge regimen was **E6 · CV-selected weighted fusion**. Weighted hybrid Ridge E6 scored 4.623 validation MAE. Its gain versus A3 was +0.012 days [-0.064, +0.099]. 88 scenarios were scored, including staged anchors that intentionally replay identical settings.

## 1–2. Lexical and semantic representations

Direct MiniLM added to TF-IDF changed mean CV MAE by -0.007 days of gain and validation MAE by +0.033 days [-0.013, +0.082]. Adding TF-IDF to the matched direct MiniLM anchor changed mean CV MAE by +0.046 days and validation MAE by +0.068 days [+0.011, +0.124]. The matched additions did not show consistent lexical–semantic complementarity. Changing a block’s weight in Ridge also changes its effective regularization.

The lexical search retained T10, the semantic search retained M05s, and the weighted-search winner was WD2. After technical cleaning, 87/504 nonblank training descriptions and 37/140 nonblank validation descriptions exceeded 256 tokens. We compared truncation, normalized mean chunk pooling and token-length-weighted chunk pooling. MiniLM was kept frozen. The fold table records effective PCA widths, including capped requests in smaller windows.

| Representation | CV MAE | Validation MAE | Dimensions |
| --- | ---: | ---: | ---: |
| E3 · CV-selected TF-IDF | 6.235 | 4.674 | 2001 |
| E4 · CV-selected MiniLM | 6.288 | 4.709 | 769 |
| E5 · Unit-block TF-IDF + MiniLM | 6.242 | 4.641 | 2769 |
| E6 · CV-selected weighted fusion | 6.226 | 4.623 | 2769 |
| E7 · Unit hybrid with reduced MiniLM | 6.247 | 4.652 | 2257 |

## 3–6. Predictive value, complexity, history and noise

Feature additions with lower MAE in both CV and validation were TF-IDF to direct MiniLM (+0.068 validation days), Tune fusion weights (+0.018 validation days).
Matched additions that raised MAE on both evaluations included Reduce MiniLM dimensions, task keyword indicators, semantic prompt similarities, robust causal history, robust causal similarity.

The selected retrieval design was **N-lexical-20**. Direct MiniLM embeddings and causal neighbor outcome summaries were tested separately. Semantic retrieval shares the checkpoint with direct embeddings. Lexical retrieval uses TF-IDF. Retrieval depends on known earlier outcomes. Counts and ratios extracted from verified prose are scope proxies and do not establish implementation complexity.

| Matched addition | CV gain (days) | Validation gain (days) |
| --- | ---: | ---: |
| Add direct MiniLM to TF-IDF | -0.007 | +0.033 |
| Add TF-IDF to direct MiniLM | +0.046 | +0.068 |
| Tune fusion weights | +0.016 | +0.018 |
| Reduce MiniLM dimensions | -0.005 | -0.011 |
| Add complexity counts to TF-IDF | -0.061 | +0.011 |
| Add complexity counts to MiniLM | -0.049 | +0.016 |
| Add complexity counts to hybrid | -0.054 | +0.000 |
| Add task keyword indicators | -0.048 | -0.021 |
| Add semantic prompt similarities | -0.004 | -0.010 |
| Add structured features | +0.009 | +0.031 |
| Add robust causal history | -0.217 | -0.007 |
| Add robust causal similarity | -0.015 | -0.032 |
| Add CV-supported feature groups | +0.000 | +0.000 |

## 7. Long-duration tasks

The 13 tasks longer than 20 days contributed **55.8%** of the challenger’s absolute error. Their MAE was 41.222 days, versus 40.678 for A3 and 41.222 for the strongest new CV candidate. The challenger underpredicted 100.0% of these tasks. Duration bins and later outcomes are diagnostic only.

| Actual duration (days) | n | MAE | Median MAE | Underprediction | Error share |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–1 | 107 | 0.364 | 0.575 | 25.2% | 4.1% |
| >1–3 | 37 | 1.216 | 0.933 | 100.0% | 4.7% |
| >3–7 | 23 | 3.078 | 3.401 | 91.3% | 7.4% |
| >7–20 | 25 | 10.783 | 11.145 | 100.0% | 28.1% |
| >20 | 13 | 41.222 | 41.146 | 100.0% | 55.8% |

The long-duration tables report type, priority, project, observed complexity proxies, missing description, causal similarity and assignee history. Components and complete status/assignment/link timelines were unavailable. They cannot establish whether elapsed time arose from implementation, blocking, inactivity, review, reopening or a data problem. Neither validation nor test rows were discarded for being long.

Tasks above 20 days averaged 69.0 verified description words versus 64.1 for tasks lasting at most one day. Their maximum eligible neighbor similarities averaged 0.455 and 0.507. These comparisons are descriptive because the tail has few examples and differs in project and type mix.

## 8–9. Consistency, regression model comparisons and practical value

The advancement screen requires at least four fold wins and a weekly lower confidence bound above 0.5 days, with a positive two-week sensitivity lower bound. That screen did not pass. The bootstrap uses 5,000 paired resamples from 29 occupied start weeks, with 15 two-week blocks as sensitivity. Cells compare fixed predictions on previously inspected development data. Shared-fold stage selection makes the best CV estimate optimistic, and intervals do not adjust for multiple comparisons.

| Candidate | CV mean ± SD | Validation MAE | Validation RMSE | R² | Spearman | Fold wins vs median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 | 6.347 ± 1.396 | 4.818 | 14.370 | -0.095 | — | 0/5 |
| E1 | 6.265 ± 1.399 | 4.635 | 14.226 | -0.073 | +0.275 | 4/5 |
| E2 | 6.254 ± 1.382 | 4.629 | 14.222 | -0.073 | +0.239 | 5/5 |
| Q1 | 6.218 ± 1.387 | 4.684 | 14.378 | -0.096 | +0.297 | 5/5 |
| R-all-raw | 9.319 ± 2.102 | 10.507 | 16.697 | -0.479 | +0.064 | 0/5 |
| R-all-log1p | 6.494 ± 1.401 | 5.082 | 13.473 | +0.037 | +0.227 | 1/5 |
| R-winsor-log1p | 6.300 ± 1.374 | 4.728 | 13.797 | -0.010 | +0.264 | 3/5 |
| H1 | 6.332 ± 1.251 | 5.013 | 14.149 | -0.062 | +0.137 | 3/5 |
| G-boosting-squared | 6.265 ± 1.420 | 4.696 | 14.289 | -0.083 | +0.271 | 4/5 |
| G-forest-squared | 6.269 ± 1.435 | 4.677 | 14.287 | -0.083 | +0.243 | 5/5 |
| G-xgboost-squared | 6.272 ± 1.411 | 4.720 | 14.272 | -0.080 | +0.241 | 5/5 |
| G-forest-absolute | 6.275 ± 1.420 | 4.701 | 14.386 | -0.098 | +0.269 | 5/5 |
| G-boosting-absolute | 6.302 ± 1.428 | 4.730 | 14.404 | -0.100 | +0.225 | 4/5 |
| G-xgboost-absolute | 6.310 ± 1.424 | 4.735 | 14.398 | -0.099 | +0.221 | 3/5 |

Convergence warnings in training CV excluded H1 from selection.

Optional families skipped due to missing runtime support: lightgbm, catboost.

Tree regressors use fold-fit lexical SVD (up to 40 components) and semantic PCA (up to 32 per field). The matched reduced-space Ridge control isolates the representation change. Squared and absolute losses are paired on the same feature pipeline. Ridge also compares raw and log1p under all-row, winsorized and IQR treatments. Absolute loss improved validation MAE in 0/3 paired tree comparisons under this target and feature policy.

## 10–11. Data collection and model registration

Capture work-start snapshots with stable project/component IDs, assignment, labels, typed dependency and parent links, original effort estimates and active workload. Preserve effective and ingestion timestamps on later workflow events and record missing-field evidence explicitly. Use later blocked, review and reopening events to diagnose elapsed time. Verify cohort completeness and label maturity before independent evaluation.

The CV-selected challenger **Q1** is frozen in the run configuration and saved pipeline. The file also contains the median, A3, L1 and the strongest new CV candidate. Replay verified both title-only and title-plus-description requests without labels. Historical configurations require a verified as-of outcome store before production adoption.

## Phase decisions

| Phase | Carried forward | Mean CV MAE (days) |
| --- | --- | ---: |
| Text cleaning and lexical search | T10 | 6.235 |
| Frozen MiniLM | M05s | 6.288 |
| Feature fusion and weights | E6 | 6.226 |
| Complexity, structure and history | E11 | See matched additions |
| As-of similarity and selected groups | N-lexical-20 | 6.339 |
| Target treatment and regression families | Q1 | 6.218 |

## Sources and artifacts

The software-task study includes linked issues and sprint variables and reports variation between datasets. The story-point study concerns effort rather than elapsed duration. Sentence-BERT motivates semantic similarity as a representation, without establishing duration prediction accuracy. [Task duration study, pp. 1, 5–6](../../research/papers/Applying_Machine_Learning_to_Estimate_the_Effort_and_Duration_of_Individual_Tasks_in_Software_Projects.pdf) · [Story point study, pp. 1, 4–6](../../research/papers/Neo_et_al___2025___A_Predictive_Model_for_Story_Points_leveraging_features_like_readability_and_sentiment_from_User_Stor.pdf) · [Sentence-BERT, pp. 1–2](../../research/papers/sentence-BERT.pdf) · [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2#intended-uses)

[Ranked results](experiment_results.csv) · [Feature audit](feature_audit.csv) · [Ablations](feature_ablation.csv) · [Folds](fold_metrics.csv) · [Predictions](validation_predictions.csv) · [Segment metrics](segment_metrics.csv) · [Long-duration analysis](long_duration_analysis.csv) · [Token audit](minilm_token_audit.csv) · [Leakage audit](leakage_audit.md) · [Frozen configuration](experiment_config.json) · [Saved models](selected_models.joblib) · [Saved model verification](saved_model_verification.json)
