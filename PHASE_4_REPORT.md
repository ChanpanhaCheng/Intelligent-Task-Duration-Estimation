# Phase 4 · Verified-subset feature experiments

**Retain E0, the matched training median.** Its validation MAE was **4.818 days**, versus **7.805** for E1, the training mean, and **9.142** for E3, the title TF-IDF Ridge selected by training CV. All nine Ridge designs had higher MAE than E0 in every fold and higher validation MAE than both baselines. The tested text representations did not provide a practical MAE gain on this retrospective Jira cohort.

## Cohort and selection bias

The frozen C-Subset contains **980 train and 205 validation Jira issues**. Replay of four pinned archives verified title, description, issue type and priority at work start. Verified blank descriptions remain eligible. There were 476 title-only training rows and 65 title-only validation rows. The full mature development population had 1,222 training and 251 validation issues. The target is elapsed calendar days from work start to resolution. The original UTC validation cutoff (2025-12-09T15:21:45.567Z), development end (2026-06-30T12:08:33.001Z), and label-maturity rules governed all fits.

Oak accounts for 62.5% of the subset and 61.3% of the full mature population. GitLab has no verified rows. The subset includes 76/119 training and 13/19 validation outcomes over 20 days. Tasks over 20 days account for 17.8% of excluded train rows and 7.8% of included train rows. The equivalent validation shares are 13.0% and 6.3%. Valid eligible durations up to 348.335 days were retained. Recovery success can depend on a later edit. Coverage and model results apply to verified Jira complete cases, so they do not establish performance for all Jira and GitLab tasks. [Pre-fit audit and full distribution comparisons](VERIFIED_SUBSET_DATA_QUALITY.md) · [Evidence coverage](FEATURE_RECOVERY_COVERAGE.md) · [Approved strategy extension](TRAINING_EVALUATION_STRATEGY.md#44-approved-phase-4-methodology-extension-for-c-subset)

## Frozen folds and fitting

The original fold cutoffs were computed on full mature training and intersected with the verified issue IDs. Fit-side labels had to resolve strictly before each cutoff. The feasibility screen required at least 100 fit and 100 score rows per fold, plus 150 validation rows over at least 20 occupied UTC weeks. These checks establish sample feasibility.

| Fold | Fit cutoff UTC | Eligible fit | Eligible score | E0 MAE | E1 MAE | E3 MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2024-05-23T09:31:14.920000+00:00 | 146 | 157 | 6.447 | 7.608 | 7.302 |
| 2 | 2024-10-15T06:10:09.293000+00:00 | 302 | 167 | 7.638 | 10.840 | 10.728 |
| 3 | 2025-01-09T14:12:49.199000+00:00 | 470 | 156 | 5.815 | 8.661 | 8.411 |
| 4 | 2025-03-13T13:23:55.176000+00:00 | 624 | 173 | 7.570 | 8.956 | 9.402 |
| 5 | 2025-07-14T05:56:50.285000+00:00 | 798 | 171 | 4.265 | 7.073 | 7.565 |

- **Baselines.** On every window E0 is its fitting median and E1 its fitting mean. The outer fit constants were 0.775031 and 7.297535 days. All methods score identical rows.
- **Ridge.** `alpha=1.0`, `copy_X=True`, `fit_intercept=True`, `max_iter=None`, `positive=False`, `random_state=42`, `solver='lsqr'`, `tol=0.0001`. Original-day squared-loss fits used a fixed zero-day prediction floor. No hyperparameters were tuned.
- **Structured.** UTC start weekday, month, weekend, verified description missingness and word count use a fit-window StandardScaler. Verified issue type and priority use one-hot encoding with unseen categories ignored. Project and other identities, assignee history and future outcomes are excluded from inputs.
- **TF-IDF.** Word unigrams and bigrams, `min_df=1`, `max_features=1200`, sublinear term frequencies and row-wise L2 normalization. Vocabulary and IDF are fitted in each window. Title-plus-description concatenates normalized title and description with a space. That leaves the title alone on verified blank rows.
- **MiniLM.** Frozen `all-MiniLM-L6-v2` revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, mean pooling, 384 float32 dimensions, L2 normalization, and right truncation at 256 model tokens including special tokens. Embeddings were computed per distinct verified text within each partition and reused in memory. Neither target labels nor corpus statistics fit this encoder. No title inputs truncated. The combined input truncated in 100/980 training (10.2%) and 43/205 validation cases (21.0%). [Pinned encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) · [Sentence-BERT, p. 1](research/papers/sentence-BERT.pdf)
- **Combinations.** E7–E10 use each selected text block's title-plus-description variant. Blocks were concatenated at fixed unit weights. No project ID, issue key or assignee data were included.

## Training and validation

MAE and RMSE are in days. Gain is median-baseline MAE minus candidate MAE. Percent gain uses the same median-baseline denominator. Negative gain means higher error. Intervals are paired by UTC start week.

| ID | Features | Train MAE | Train RMSE | Train R² | Val MAE | Val RMSE | Val R² | Val gain vs E0 (days) | Val gain vs E0 (%) | Val gain vs E1 (days) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 | Training median | 7.118 | 23.807 | -0.081 | 4.818 | 14.370 | -0.095 | +0.000 | +0.0% | +2.987 |
| E1 | Training mean | 10.081 | 22.896 | 0.000 | 7.805 | 13.919 | -0.028 | -2.987 | -62.0% | +0.000 |
| E2 | Structured | 9.426 | 21.560 | 0.113 | 8.703 | 15.187 | -0.223 | -3.885 | -80.6% | -0.898 |
| E3 | Title TF-IDF | 6.502 | 15.247 | 0.557 | 9.142 | 17.036 | -0.539 | -4.324 | -89.7% | -1.337 |
| E4 | Title MiniLM | 9.019 | 19.516 | 0.273 | 10.678 | 16.708 | -0.481 | -5.860 | -121.6% | -2.873 |
| E5 | Title + description TF-IDF | 7.553 | 16.613 | 0.474 | 10.085 | 16.759 | -0.490 | -5.266 | -109.3% | -2.279 |
| E6 | Title + description MiniLM | 9.089 | 19.774 | 0.254 | 9.606 | 15.210 | -0.227 | -4.787 | -99.4% | -1.801 |
| E7 | TF-IDF + MiniLM | 7.021 | 14.904 | 0.576 | 10.753 | 17.483 | -0.621 | -5.935 | -123.2% | -2.948 |
| E8 | TF-IDF + structured | 7.261 | 15.934 | 0.516 | 10.599 | 17.554 | -0.634 | -5.780 | -120.0% | -2.793 |
| E9 | MiniLM + structured | 8.711 | 18.950 | 0.315 | 9.914 | 15.635 | -0.297 | -5.096 | -105.8% | -2.109 |
| E10 | TF-IDF + MiniLM + structured | 6.797 | 14.406 | 0.604 | 11.285 | 17.944 | -0.708 | -6.466 | -134.2% | -3.480 |

## Cross-validation and paired uncertainty

Ridge models were ranked by the unweighted mean of their five training-CV MAEs before validation. The order was E3, E6, E2, E5, E4, E8, E9, E10, E7. Fold SDs are descriptive because fit windows overlap. The provisional 0.5-day practical gain screen also required positive gain in at least four folds and a validation lower interval bound above 0.5 days for the prespecified CV leader.

| ID | CV MAE mean ± SD | CV RMSE mean ± SD | CV R² mean ± SD | CV MAE gain vs E0 (days) | Val gain vs E0 95% interval (days) |
| --- | ---: | ---: | ---: | ---: | ---: |
| E0 | 6.347 ± 1.396 | 20.575 ± 7.516 | -0.099 ± 0.039 | 0.000 ± 0.000 | [0.000, 0.000] |
| E1 | 8.628 ± 1.454 | 19.787 ± 7.440 | -0.013 ± 0.016 | -2.281 ± 0.936 | [-3.812, -1.968] |
| E2 | 8.928 ± 2.006 | 20.697 ± 7.609 | -0.118 ± 0.091 | -2.582 ± 1.691 | [-4.953, -2.675] |
| E3 | 8.682 ± 1.408 | 20.242 ± 7.514 | -0.071 ± 0.096 | -2.335 ± 1.002 | [-5.646, -2.965] |
| E4 | 9.048 ± 1.845 | 20.190 ± 7.669 | -0.058 ± 0.075 | -2.701 ± 1.203 | [-7.105, -4.499] |
| E5 | 9.047 ± 1.532 | 20.377 ± 7.454 | -0.108 ± 0.233 | -2.700 ± 1.386 | [-6.915, -3.630] |
| E6 | 8.900 ± 1.699 | 20.256 ± 7.626 | -0.068 ± 0.084 | -2.554 ± 1.187 | [-6.454, -2.914] |
| E7 | 9.160 ± 1.471 | 20.664 ± 7.361 | -0.147 ± 0.258 | -2.813 ± 1.215 | [-7.918, -3.918] |
| E8 | 9.062 ± 1.588 | 21.118 ± 7.411 | -0.198 ± 0.262 | -2.715 ± 1.354 | [-7.517, -4.049] |
| E9 | 9.116 ± 1.935 | 21.104 ± 7.592 | -0.169 ± 0.111 | -2.769 ± 1.573 | [-6.804, -3.197] |
| E10 | 9.130 ± 1.591 | 21.264 ± 7.300 | -0.219 ± 0.267 | -2.783 ± 1.273 | [-8.542, -4.319] |

For the validation intervals, 5,000 draws with seed 42 resampled 29 occupied Monday–Sunday UTC weeks as paired clusters. Each draw pooled losses across its issues, preserving issue-weighted MAE. The two-week sensitivity resampled 15 occupied nonoverlapping blocks. E3's gain was -4.324 days, with one-week bounds [-5.646, -2.965] and two-week bounds [-5.776, -2.994]. It improved on E0 in zero folds. Intervals describe uncertainty conditional on the fixed fits, verified cohort, and resampling scheme. Temporal dependence across blocks, small strata, pretraining overlap and post-selection uncertainty are outside what these intervals can resolve. Other validation comparisons and segments are exploratory. [Paired loss differentials, Diebold and Mariano, pp. 253–254](https://users.ssc.wisc.edu/~behansen/718/DieboldMariano1995.pdf#page=2)

## Validation segments

MAE is in days. The complete segment CSV contains all eleven methods for training and validation, with counts, median absolute error, RMSE, signed error and gain against each baseline. Treat groups smaller than 20 as descriptive. [Full segment metrics](artifacts/subset-experiments/20261212T100927102974Z-6c060388c8934b5c84589fd27421d52e/segment_metrics.csv)

| Input availability | n | E0 | E1 | E2 | E3 | E4 | E5 | E6 | E7 | E8 | E9 | E10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Title only | 65 | 3.58 | 6.57 | 6.35 | 7.03 | 8.11 | 8.28 | 7.95 | 9.35 | 8.94 | 7.99 | 9.55 |
| With description | 140 | 5.39 | 8.38 | 9.80 | 10.12 | 11.87 | 10.92 | 10.38 | 11.40 | 11.37 | 10.81 | 12.09 |

E0 had the lowest MAE for both description groups. For the 107 validation issues lasting up to one day, E3 MAE was 7.17 days versus 0.57 for E0. Lower mean error in some longer buckets did not offset this gap.

| Segment | n | E0 MAE | E1 MAE | E2 MAE | E3 MAE | E6 MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Duration · ≤1 | 107 | 0.58 | 7.06 | 8.49 | 7.17 | 8.69 |
| Duration · >1–7 | 60 | 1.88 | 4.64 | 4.94 | 8.26 | 8.03 |
| Duration · >7–20 | 25 | 11.15 | 4.65 | 5.60 | 6.20 | 5.88 |
| Duration · >20–90 | 12 | 31.43 | 24.91 | 24.23 | 24.84 | 23.27 |
| Duration · >90–365 | 1 | 157.72 | 151.20 | 148.74 | 158.49 | 131.11 |
| Project · apache_jackrabbit_oak | 106 | 3.44 | 6.67 | 6.38 | 7.79 | 8.35 |
| Project · apache_myfaces | 8 | 25.37 | 28.64 | 29.93 | 34.07 | 22.84 |
| Project · apache_ofbiz | 24 | 3.58 | 7.74 | 8.43 | 7.36 | 11.52 |
| Project · apache_sling | 54 | 4.03 | 7.15 | 10.29 | 9.04 | 9.20 |
| Project · apache_struts | 11 | 10.45 | 7.05 | 8.75 | 8.11 | 8.34 |
| Project · apache_tapestry | 2 | 0.76 | 7.29 | 7.18 | 10.73 | 18.58 |
| Task type · Bug Fix | 52 | 4.85 | 7.49 | 7.19 | 9.67 | 8.76 |
| Task type · Documentation | 1 | 0.05 | 6.57 | 47.01 | 7.56 | 19.19 |
| Task type · Feature Development | 5 | 7.43 | 8.65 | 28.72 | 6.77 | 9.33 |
| Task type · Improvement | 53 | 8.84 | 11.16 | 12.95 | 14.70 | 12.75 |
| Task type · Sub-task | 19 | 1.82 | 5.98 | 5.05 | 4.47 | 7.04 |
| Task type · Task | 50 | 2.27 | 5.76 | 5.25 | 6.16 | 9.60 |
| Task type · Technical task | 21 | 3.41 | 6.90 | 5.07 | 6.66 | 6.07 |
| Task type · Test | 3 | 0.58 | 6.93 | 18.13 | 5.18 | 9.76 |
| Task type · Wish | 1 | 8.29 | 1.77 | 14.10 | 2.26 | 1.53 |
| Priority · High | 5 | 2.23 | 4.98 | 2.54 | 4.47 | 12.64 |
| Priority · Low | 41 | 3.79 | 7.39 | 6.97 | 8.11 | 10.52 |
| Priority · Lowest | 8 | 3.57 | 5.70 | 10.98 | 8.04 | 6.23 |
| Priority · Normal | 151 | 5.25 | 8.12 | 9.26 | 9.64 | 9.44 |

## Long-duration underprediction

All models underpredicted 12 or 13 of the 13 validation outcomes above 20 days. Shortfall and absolute-error share use prediction minus actual and total absolute error over all 205 validation issues, respectively. A smaller share can reflect increased errors on short tasks.

| ID | >20d MAE | >20d mean signed error | >20d underpredicted | >20d share | Longest 10% share (21 issues) |
| --- | ---: | ---: | ---: | ---: | ---: |
| E0 | 41.15 | -41.15 | 13/13 | 54.2% | 66.2% |
| E1 | 34.62 | -34.62 | 13/13 | 28.1% | 32.3% |
| E2 | 33.81 | -31.66 | 12/13 | 24.6% | 28.3% |
| E3 | 35.12 | -33.70 | 12/13 | 24.4% | 28.4% |
| E4 | 32.19 | -32.19 | 13/13 | 19.1% | 22.1% |
| E5 | 32.36 | -32.36 | 13/13 | 20.3% | 24.8% |
| E6 | 31.57 | -31.57 | 13/13 | 20.8% | 22.8% |
| E7 | 30.98 | -30.98 | 13/13 | 18.3% | 21.3% |
| E8 | 32.84 | -31.17 | 12/13 | 19.6% | 24.2% |
| E9 | 31.45 | -30.57 | 12/13 | 20.1% | 22.4% |
| E10 | 30.85 | -30.06 | 12/13 | 17.3% | 20.5% |

E3's largest miss was a 158.49-day outcome with a zero-day forecast after flooring. Another 65.44-day outcome received a 1.78-day forecast. E3 also predicted 48.83 days for a 2.00-day issue. [Training and validation tail metrics](artifacts/subset-experiments/20261212T100927102974Z-6c060388c8934b5c84589fd27421d52e/long_duration.csv)

## Feature ablations and learning curves

Adding descriptions to MiniLM reduced validation MAE by 1.072 days relative to title MiniLM, while adding descriptions to TF-IDF increased it by 0.942 days. The MiniLM change was smaller in training CV (0.147 days). It is an exploratory comparison between two Ridge designs that both fell short of the median and mean. Adding either full-text representation or their combination to structured features increased validation MAE. The learned text blocks improved training fit in some cases, with E3 train MAE of 6.502 days and validation MAE of 9.142 days. Together with the fold results this shows poor transfer of the tested fixed squared-loss pipelines. Other targets and learners would test a different hypothesis.

The learning curves use 245, 490, 735 and 980 chronologically earliest mature fitting issues with a fresh fit at each prefix, preserving tied starts. Every point scores the same outer validation rows. E3 validation MAE varied between 9.14 and 10.10 days, while the matched E0 stayed near 4.82. The prefixes change both sample count and period mix. [Course learning-curve guidance, pp. 15–21](research/papers/Training%20and%20Evaluation.pdf)

| Change | CV MAE gain | Val MAE gain | Paired week 95% interval (days) |
| --- | ---: | ---: | ---: |
| E3 → E5 · Description in TF-IDF | -0.366 | -0.942 | [-2.128, +0.241] |
| E4 → E6 · Description in MiniLM | +0.147 | +1.072 | [+0.075, +2.070] |
| E5 → E7 · MiniLM added to TF-IDF | -0.113 | -0.668 | [-1.289, -0.029] |
| E6 → E7 · TF-IDF added to MiniLM | -0.259 | -1.147 | [-2.305, -0.109] |
| E5 → E8 · Structured added to TF-IDF | -0.014 | -0.514 | [-1.273, +0.137] |
| E6 → E9 · Structured added to MiniLM | -0.216 | -0.308 | [-0.959, +0.311] |
| E7 → E10 · Structured added to hybrid | +0.030 | -0.532 | [-1.096, +0.012] |
| E2 → E8 · TF-IDF added to structured | -0.133 | -1.895 | [-3.163, -0.789] |
| E2 → E9 · MiniLM added to structured | -0.188 | -1.211 | [-2.194, -0.119] |
| E2 → E10 · Hybrid text added to structured | -0.202 | -2.582 | [-4.115, -1.202] |

## Run artifacts and verification

The [C-Subset runner](machine-learning/subset_experiment.py) uses the [approved configuration](machine-learning/feature_configs/C-Subset.json) and the existing append-only experiment-record API.

- [Configuration and pinned runtime](artifacts/subset-experiments/20261212T100927102974Z-6c060388c8934b5c84589fd27421d52e/configuration.json)
- [Cohort and fold issue IDs](artifacts/subset-experiments/20261212T100927102974Z-6c060388c8934b5c84589fd27421d52e/cohort_manifest.json)
- [All training, validation and fold metrics](artifacts/subset-experiments/20261212T100927102974Z-6c060388c8934b5c84589fd27421d52e/metrics.json)
- [Baseline comparison CSV](artifacts/subset-experiments/20261212T100927102974Z-6c060388c8934b5c84589fd27421d52e/baseline_comparison.csv)
- [Fold ranking written before validation](artifacts/subset-experiments/20261212T100927102974Z-6c060388c8934b5c84589fd27421d52e/cv_ranking.json)
- [Paired intervals and learning-curve data](artifacts/subset-experiments/20261212T100927102974Z-6c060388c8934b5c84589fd27421d52e/diagnostics.json)
- [MiniLM truncation and feature dimensions](artifacts/subset-experiments/20261212T100927102974Z-6c060388c8934b5c84589fd27421d52e/encoding.json)
- [Full feature ablation CSV](artifacts/subset-experiments/20261212T100927102974Z-6c060388c8934b5c84589fd27421d52e/ablations.csv)
- [Fitted pipelines and baseline constants](artifacts/subset-experiments/20261212T100927102974Z-6c060388c8934b5c84589fd27421d52e/fitted_models.joblib)
- [Model comparison chart](artifacts/subset-experiments/20261212T100927102974Z-6c060388c8934b5c84589fd27421d52e/model_comparison.png)
- [Learning curves](artifacts/subset-experiments/20261212T100927102974Z-6c060388c8934b5c84589fd27421d52e/learning_curves.png)
- [Actual vs predicted plots](artifacts/subset-experiments/20261212T100927102974Z-6c060388c8934b5c84589fd27421d52e/actual_vs_predicted.png)
- [Residual distributions](artifacts/subset-experiments/20261212T100927102974Z-6c060388c8934b5c84589fd27421d52e/residual_distributions.png)
- [Error by duration bucket](artifacts/subset-experiments/20261212T100927102974Z-6c060388c8934b5c84589fd27421d52e/error_by_duration_bucket.png)
- [Feature ablation chart](artifacts/subset-experiments/20261212T100927102974Z-6c060388c8934b5c84589fd27421d52e/feature_ablation.png)

The recorded pipeline run took 8.71 seconds from encoding setup through artifact generation. Frozen train and validation embedding preparation took 3.68 and 0.64 seconds, respectively. All six figures were visually inspected. All 31 safeguard tests passed, and the saved pipelines reproduced the recorded validation metrics using verified work-start inputs. Configuration C's full-coverage gate stays in force. The protected 266 historical issues and prospective test labels were excluded from scoring.

## Prepared Phase 5 comparisons

The next controlled experiment would hold the C-Subset manifest, five intersections, fit preprocessing, fixed Ridge settings and zero-day floor constant. Refit E3 on `log1p(y)` and compare it with the recorded original-day E3 plus the unchanged fitting median and mean. Use E2 and E6 as secondary matched checks. Apply `expm1` to Ridge predictions before flooring at zero and score in calendar days. Keep all eligible durations. Report paired MAE change, RMSE, tail underprediction and the same uncertainty diagnostics. Log-space squared loss changes the emphasis placed on long tasks, so compare the tail explicitly. The direct inverse transformation does not target an unbiased arithmetic mean in days. This experiment has been specified and remains unexecuted.

| Algorithm | Feature sets to carry forward for testing |
| --- | --- |
| Ridge | E3 title TF-IDF as the training-CV leader among Ridge models. Include E2 structured and E6 title-plus-description MiniLM as separate controls for the target-transform experiment. |
| Random Forest | E2 as a compact structured control and E6 as a dense text-only comparison. Start with fixed depth and leaf-size constraints. |
| Gradient Boosting | The same E2 and E6 for a matched comparison. Predeclare shallow trees and square-error settings for the first learner comparison. |
| XGBoost | E2 and E6 as the initial matched feature sets. E3 is a secondary sparse lexical comparison if the feature budget and treatment of zero-valued lexical entries are verified. |

Run the target-transform comparison separately from the learner comparison so changes can be attributed. Keep E0 and E1 on every evaluation window. Keep model selection in training CV and cap the first comparison to the predeclared feature sets. The poor held-out results for E7–E10 provide little reason to prioritize hybrids. None of the alternative learners or the log-target fits ran in Phase 4.

Phase 5 requires separate approval.
