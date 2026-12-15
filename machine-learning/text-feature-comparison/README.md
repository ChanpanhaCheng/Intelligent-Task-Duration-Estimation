# MiniLM and hybrid text features for task duration

This study is archived. For current data preparation and the status of future experiments, see the [Phase 1 report](../../PHASE_1_REPORT.md).

The subsequent [model improvement experiment](../model-improvement/README.md) preserves this run for comparison and adds chronological feature screening, matched loss tests, and a retrospective evaluation on the same test issues.

Does adding TF-IDF to frozen MiniLM embeddings reduce validation mean absolute error for predicting software task duration? Both experiments use Ridge regression, the same structured inputs, the same rows, and the same validation procedure.

## Dataset and prediction time

The study uses [machine-learning/dataset.csv](../dataset.csv), with 1,767 resolved issues from six Apache Jira projects. The target is elapsed calendar days from the recorded work start to resolution. The export provides `actual_start_date` and `Resolved`. The existing validator accepted every row and reconciled the target with those timestamps without corrections. Descriptions are blank for 742 issues.

The dataset has no assignment-event timestamp. This run uses the recorded work start as the prediction-time proxy. The [previous preprocessing notebook](../data_preprocessing.ipynb) describes Jira changelog reconstruction, but the underlying collector and field revision histories are unavailable in the repository. The work-start availability of title, description, category, priority and assignee therefore cannot be independently verified from the CSV. The resolved-only export also omits unresolved tasks. Interpret the scores as retrospective comparisons on the available issues.

The existing 70/15/15 chronological protocol groups work-start ties at the boundary and requires each training or validation label to resolve strictly before the next window.

| Partition | Starts from (UTC) | Candidate issues | Used for this comparison |
| --- | --- | ---: | ---: |
| Training | Earliest recorded work start | 1,236 | 1,222 |
| Validation | 2025-12-09 15:21:45.567 | 265 | 251 |
| Reserved test | 2026-06-30 12:08:33.001 | 266 | 0 |

The label-availability rule excludes 14 rows in each of the first two partitions. Excluded median durations were 132.02 days in training and 45.60 days in validation. Retained medians were 0.85 and 0.99 days, respectively. The scored sample thus underrepresents long-running tasks whose outcomes were pending at a cutoff.

## Preprocessing and leakage checks

For each prediction, use the mean duration and count of prior tasks for the same pseudonymous assignee within the project. Only tasks resolved strictly before that prediction enter the calculation. If there is no matching history, set the count to zero and use the median across all earlier completed issues in the export. If no earlier outcome exists, use a fixed zero and mark the source as `unavailable`. The source also distinguishes `assignee` and `global_median`.

Both models one-hot encode task type, priority and history source, ignoring unknown categories at transform time. The historical mean is standardized, and the history count is transformed with `log1p` and standardized. The encoders, scalers and TF-IDF vocabularies are fitted on the eligible training rows. The rolling lookup simulates newly available outcomes, including earlier validation completions after they resolve. The exported history fields are audit inputs and the model uses the rebuilt fields. The audit verifies resolution cutoffs and reports disagreement with the exported values. Different coverage and construction can explain disagreement, so it does not establish how the upstream extractor selected outcomes.

## Feature engineering and regression

- **MiniLM.** Encode the title and description independently with the frozen [all-MiniLM-L6-v2 checkpoint](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Each field contributes 384 L2-normalized features in a 768-feature text block. Blank fields receive zero vectors. The checkpoint truncates each field to 256 word pieces. The shared cache keys embeddings by ordered input text, model revision, encoding settings and runtime versions.
- **Hybrid.** Add separate TF-IDF vectors for the same fields. Each vocabulary uses unigrams and bigrams that occur in at least two training documents, with caps of 2,000 title and 4,000 description features. TF-IDF uses sublinear term frequency and per-field L2 normalization. Each lexical field is multiplied by `1 / sqrt(2)`, giving the two lexical fields together a maximum squared row norm of 1 and the two semantic fields a maximum of 2. The combined matrix uses CSR storage.
- **Ridge.** Both models use LSQR and search alpha values of `0.01, 0.1, 1, 10, 100, 1000`. Choose the smallest validation MAE, with ties resolved in favor of the first alpha in the listed order. Ridge predictions are floored at zero for selection and reporting. The baseline predicts the training median for every issue.
- **Metrics.** MAE measures the average absolute error in days, RMSE puts greater weight on large errors, and R² compares squared error against predicting the scored partition’s mean. Training and validation scores are reported. The held-out test is reserved for the later algorithm comparison.
- **Trade-offs.** MiniLM keeps a fixed feature width and captures similarities across wording, with an encoder cost and sequence limit. TF-IDF adds corpus-specific terms and longer-description coverage. Its vocabulary adds dimensions and fit time, and rare or unseen terms can contribute little lexical signal.

## Research grounding

- Reimers and Gurevych (2019), §3 and §5, describe pooled fixed-size semantic embeddings and their use as downstream text features. This experiment defines the TF-IDF and MiniLM concatenation. [Local PDF, pp. 3 and 6–7](../../research/papers/sentence-BERT.pdf) · [ACL Anthology](https://aclanthology.org/D19-1410/)
- Sousa et al. (2023), §IV.B.1 and Table 13, reported that tokenized descriptions improved their SCRAIM duration results and yielded worse results for Jira. §V proposes investigating pretrained text encoders. Their dataset-specific findings motivate measuring the contribution on this export. [Local PDF, pp. 7, 10, and 12](../../research/papers/Applying_Machine_Learning_to_Estimate_the_Effort_and_Duration_of_Individual_Tasks_in_Software_Projects.pdf) · [Publication](https://doi.org/10.1109/ACCESS.2023.3307310)
- Neo et al. (ITS 2025), §§3–4, compare representations derived from user-story text using MAE and discuss computational cost. Their target is Story Points. Here the same comparison principles are applied to elapsed days. [Local PDF, pp. 4–8](../../research/papers/Neo_et_al___2025___A_Predictive_Model_for_Story_Points_leveraging_features_like_readability_and_sentiment_from_User_Stor.pdf) · [Publication](https://doi.org/10.1007/978-3-031-98284-2_21)
- Hastie explains Ridge’s L2 penalty and the bias–variance trade-off in §1, especially Equation 3. This motivates tuning the penalty while holding the estimator fixed. [Local PDF, pp. 1–2](../../research/papers/Ridge.pdf) · [Publication](https://doi.org/10.1080/00401706.2020.1791959)

## Run the experiments

Open the [Jupyter notebook](text_feature_comparison.ipynb) for the complete workflow with embedded results. The [root requirements file](../../requirements.txt) includes the experiment and notebook dependencies.

Use Python 3.13. Run these commands from the repository root.

```bash
python3.13 -m venv venv/text-features
source venv/text-features/bin/activate
python -m pip install -r requirements.txt
cd machine-learning/text-feature-comparison

# Populate the embedding cache, then time both runs with that cache populated.
python minilm-ridge/train.py
python minilm-ridge/train.py
python hybrid-ridge/train.py
python minilm-ridge/evaluate.py
python hybrid-ridge/evaluate.py
python comparison/compare_models.py
```

The first run uses the pinned checkpoint in the repository’s preprocessing model cache when available, or downloads it. Use `--offline` with a populated checkpoint cache. Each script accepts `--help` for result locations and model cache options. Train before evaluating. Each experiment writes its trained model and preprocessing bundle, training metadata, metrics, paired predictions and plots under its `results/` directory. The comparison writes plots, a JSON report and paraphrase predictions and spreads to [comparison/results](comparison/results/). The MiniLM model weights stay in the Hugging Face cache.

Feature extraction time includes fitting transformations and making train and validation feature matrices. Ridge time is the selected model’s fit time. Prediction time is the median of 20 passes over the validation matrix, after feature extraction. The JSON also records the total fit time for the alpha search, cache state and CPU settings.

## Experimental results

| Model | Split | MAE (days) | RMSE (days) | R² |
| --- | --- | ---: | ---: | ---: |
| Training median | Training | 9.289 | 34.578 | −0.0668 |
| MiniLM Ridge | Training | 12.446 | 32.564 | 0.0539 |
| Hybrid Ridge | Training | 12.337 | 32.323 | 0.0678 |
| Training median | Validation | **4.769** | **13.607** | **−0.1011** |
| MiniLM Ridge | Validation | 8.517 | 13.688 | −0.1143 |
| Hybrid Ridge | Validation | 8.502 | 13.695 | −0.1154 |

Both models selected alpha **100**. Adding TF-IDF lowered validation MAE by **0.0146 days (0.172%)**, raised RMSE by **0.0066 days (0.048%)**, and lowered R² by **0.00108**. A relative R² change is omitted because the MiniLM reference R² was negative. Both Ridge models explained a small fraction of training variance and returned negative validation R². The training median, 0.854 days, performed best across the three validation metrics.

| Measure | MiniLM Ridge | Hybrid Ridge |
| --- | ---: | ---: |
| Total feature dimensions | 789 | 6,427 |
| TF-IDF title and description dimensions | — | 1,638 + 4,000 |
| Feature extraction with cached embeddings | 0.094 s | 0.248 s |
| Selected Ridge fit | 0.0030 s | 0.0231 s |
| Validation batch prediction (251 rows) | 0.098 ms | 0.302 ms |

The 789 shared features comprise 768 semantic features and 21 structured features. The first uncached run spent 14.10 seconds in the shared MiniLM stage, including checkpoint loading and writing embeddings. MiniLM truncated 117 training descriptions and 48 validation descriptions. All scored titles fit the token limit. Across scored rows, all three rebuilt history fields agreed with the export on 11 of 1,473 records, and the exported count exceeded the rebuilt assignee count on 1,462 records. See the [comparison report](comparison/results/comparison.json), [MiniLM results](minilm-ridge/results/), and [hybrid results](hybrid-ridge/results/).

### Paraphrase consistency

Five software task scenarios each have three equivalent title and description variants. Both models receive the same structured values for each variant. Mean within-scenario range was **0.665 days for MiniLM** and **0.655 days for Hybrid**. Mean within-scenario standard deviation was **0.278 days for MiniLM** and **0.280 days for Hybrid**. The two spread measures give slightly different rankings. These 15 synthetic inputs measure sensitivity to wording and have no observed durations for scoring accuracy. [Predictions](comparison/results/paraphrase_predictions.csv) · [Per-scenario spreads](comparison/results/paraphrase_spread.csv)

### Recommendation

Use the hybrid representation as the candidate for the next algorithm comparison because it won on the predefined validation metric. Treat the 0.172% difference as small in this single validation window, especially with the added dimensions, higher execution time, and similar paraphrase consistency. Include the training median as the benchmark to beat. All 266 reserved test records remain available for the later final evaluation.
