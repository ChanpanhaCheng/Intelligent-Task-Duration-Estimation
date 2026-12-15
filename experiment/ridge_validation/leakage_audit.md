# Leakage audit

The frozen retrospective C-Subset and all five original folds are unchanged. Model ranking and staged choices are frozen in protocol.json before validation scoring. The earlier phase reported this validation cohort, so its repeated use is a source of adaptive evaluation bias. The new run exposes no protected test labels.

| Check | Result | Evidence |
| --- | --- | --- |
| Protected IDs excluded | Pass | Frozen development loader and issue-key audit. |
| Identical CV populations | Pass | Every candidate uses the same five immutable lists, with shared window instances. |
| Preserved validation rows | Pass | Issue-key order, prediction index and row counts agree. |
| Fit-side target scope | Pass | Fit target array is stored separately in StudyWindow. Score labels enter evaluate after predict returns. |
| Training IQR and winsorization | Pass | One fence per fit window. Removal and target capping affect the same fit-side durations only. |
| Vocabulary and IDF scope | Pass | Actual vocabulary fit positions are confined to the fit side. Scalers and category grouping use active positions. |
| Completion and self-exclusion | Pass | History and MiniLM retrieval share the verified eligibility mask, before ranking and aggregation. |
| Nested calibration | Pass | Unique chronological OOF rows come from each enclosing fit window, with inner-label maturity assertions. |
| Prediction-only gating and CV selection | Pass | Logistic probabilities route both gates. CV ranking is written before validation feature encoding or scoring. |
| Incumbent and baseline exact replay | Pass | Before publishing, the runner matches both prediction vectors against the previous study to 1e-10 days. |

Numerical transformations are fitted separately on the active fit rows. Standard scaling is the default for numeric blocks. The robust and no-scaling alternatives use the same feature set and chronological windows. Rare type and priority levels with fewer than 10 active fit examples map to a shared level. Pseudonymous assignee keys only join available history. They never enter regression or classification matrices.

The only target-derived model inputs summarize eligible past completions. Both genuine verified blank descriptions and their title-only tasks remain eligible. Unknown work-start descriptions are outside the frozen C-Subset, so they are not counted as blank. F15 removes description TF-IDF, description count, description missingness and description contributions to similarity.

History references retain real mature outcomes, including outliers, under all training-target treatments. Class labels and duration bins derive from elapsed days. Only the fitting labels train long-task classifiers and their specialists. Validation bins and long labels enter post-prediction diagnostics only.

[Earlier leakage audit](../duration_improvement/leakage_audit.md) · [Approved split and feature policy](../../TRAINING_EVALUATION_STRATEGY.md#44-approved-phase-4-methodology-extension-for-c-subset)
