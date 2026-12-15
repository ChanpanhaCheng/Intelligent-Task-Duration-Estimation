# Data leakage audit

## Earlier phases and data sources

| Area | Evidence and disposition |
| --- | --- |
| Phase 1–2 | The development loader classifies IDs and timestamps before passing rows to target validation. The root lead-time export uses a different target. The cleaned work-duration dataset and raw project descriptions are used through the existing pinned cohort and revision-evidence replay. Archived retrospective loaders remain outside this experiment. |
| Phase 3 | The approved full development comparison used UTC calendar inputs. Export title, description, category, assignee and historical fields may reflect post-start changes. Phase 3 recovered field-level evidence for some work-start values. |
| Phase 4 | The frozen C-Subset contains 980 fit and 205 validation Jira issues. Replay requires verified work-start title, description or blank, type and priority. Source SHA-256, reviewed archives, cohort and fold memberships are verified by the existing loader. |
| Earlier IQR notebooks | `experiment_task_types_and_priorities.ipynb` computed duration fences by task type and priority and exported the retained rows. `experiment_final_clean_phases_1_to_4.ipynb` used this prefiltered export across phases. Earlier MAEs therefore concern a different evaluation sample. This phase reads the pinned unfiltered modeling export and uses one global fit-side IQR fence per window. |
| Earlier model-improvement runner | The archived runner has historical test evaluation and uses legacy data paths. This phase has a development-only entry point. It does not score artifacts from the archived runner. |

[Phase 1](../../PHASE_1_REPORT.md) · [Phase 2](../../PHASE_2_REPORT.md) · [Phase 3](../../PHASE_3_REPORT.md) · [Phase 4](../../PHASE_4_REPORT.md)

## Controls in this experiment

| Risk | Control |
| --- | --- |
| Temporal leakage | Preserve original UTC boundaries and chronological order. Fit-side outcomes resolve strictly before each scoring cutoff. Keep equal start timestamps together. Fold and outer identities are recorded in the run protocol. |
| Outcome-based score filtering | Score every issue in the original mature validation membership, including its long-duration outcomes. All IQR thresholds are fitted on fit-window targets. Existing development maturity is a time-at-label-availability rule and precedes the IQR comparison. |
| Holdout use or target-selection bias | Reuse the quarantined development loader. Complete training CV and write candidate order before encoding validation text and scoring. Validation estimates beyond the CV leader are exploratory. The historical 266 IDs and the prospective holdout stay outside model selection and scoring. |
| Post-start attributes | Use normalized calendar values and replay-verified title, description, type and priority only. Exported assignee aggregates, actual completion timestamps and task IDs are excluded from model inputs. Snapshot and resolution timestamps are used for auditing and eligibility. |
| Fold contamination | Fit rare-category grouping, one-hot levels, TF-IDF vocabulary/IDF, text SVD and embedding PCA exclusively on current active fit rows. Frozen offline MiniLM encodes rows independently. Train and validation embeddings are prepared in separate stages. |
| Missing descriptions | Verified blank descriptions remain blank. They supply a missingness indicator and zero word count. TF-IDF and MiniLM description blocks are zero before dimensionality reduction. Similarity averages only available field comparisons. Unknown historical text is outside the verified cohort. |
| Historical outcome leakage | Reference only original fit-side issues resolved strictly before the query start and fit cutoff. Explicitly exclude the same issue and all equal-time resolutions. History is built for fitting queries under the same rule. Fall back through strictly prior pooled durations and use a zero sentinel with zero count for cold starts. |
| IQR and historical reference pools | IQR acts on supervised fitting rows, category baselines and learned preprocessing. Both regimes retain the same refitted fold's unfiltered eligible outcome store. Filtering contributor labels using a fence fitted after a training query would make its historical membership depend on outcomes unavailable at that query. |
| Assignee identity and workload | Replay assignments from the pinned expanded Jira archive. Its collector uses one secret per invocation and hashes project plus account. Other archives have an unverified common namespace and their IDs are omitted. Missing or unmatched history uses past-only fallback. Active workload needs complete unresolved-task, assignment and workflow timelines, so it is skipped. |
| Similarity leakage | Rank only eligible past completed tasks after explicit self-exclusion, using positive cosine threshold 0.05 and K of 3, 5, 10 or 20. Use a stable ordering for ties. Compute moments and weighted median from those same outcomes and record neighbor counts. No inverted index is required at this scale. |
| Text comparison | Lexical and semantic similarities average comparable title and description fields. The fixed equal-weight lexical/semantic blend tests complementary matching. Retrieval settings are chosen in training CV and frozen for the feature additions. |
| Relative metrics | Every candidate's improvement denominator and fold win comparison use its matched unfiltered global median. The IQR-fitted median is separately evaluated. Train MAE uses the full fitting-side evaluation population, even for filtered formulations. |

Group median uses at least 10 examples, falling back from type plus priority to type and then global. Structured models group rarer values within each fit window. Historical estimates shrink towards past global or parent values with a five-completion prior weight. Similarity fallback uses the as-of global median. No cross-project assignee matching is performed.

The outcome is elapsed calendar days from recorded work start to resolution. This design supports retrospective development estimates conditional on evidence and maturity coverage. Tracker reopenings and unresolved work outside the export remain limits. [Feature availability](../../FEATURE_AVAILABILITY.md) · [Training and evaluation strategy](../../TRAINING_EVALUATION_STRATEGY.md#44-approved-phase-4-methodology-extension-for-c-subset)
