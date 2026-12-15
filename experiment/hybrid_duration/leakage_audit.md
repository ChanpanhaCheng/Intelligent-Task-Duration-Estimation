# Hybrid NLP leakage audit

| Runtime check | Result |
| --- | --- |
| Frozen IDs and prediction order | Pass |
| No protected test IDs | Pass |
| Fit label maturity | Pass |
| Uniform finite score surface | Pass |
| Strictly past-only retrieval/history and self exclusion | Pass |
| Incumbent, L1 and median exact replay | Pass to 1e-10 days across matched validation tasks |
| Saved pipeline replay | Pass on validation requests with and without description after dropping their labels |

## Fit and preprocessing scope

- Frozen membership and hashes use the existing C-Subset loader. Five fit windows use only labels mature before their respective score cutoffs. Equal-time outcomes are ineligible for causal features.
- TF-IDF vocabularies and IDF, PCA, SVD, scalers and categorical encoders fit only on active fit-side rows. MiniLM is frozen and local. Embedding cache identity includes the input text, encoding implementation and model checkpoint.
- IQR fences and winsorization learn from fit labels. Each regime evaluates identical validation issues and reports train MAE on the common pre-treatment fitting population.
- Description PCA fits only present active fitting embeddings and restores zero vectors for blank descriptions. The 128-component request is capped where fit support is insufficient. Unknown work-start descriptions remain outside C-Subset.
- The as-of reference store uses mature fit-side completions and excludes the current issue by key. Reference outcomes stay unfiltered under all fit treatments. Current labels and validation history do not enter transformations.
- Category statistics and nearest-neighbor outcome rates use smoothing or prior-only fallback and explicit counts. No future workflow, component, dependency, workload or closure-derived predictors are supplied.
- Candidate ranking and frozen challenger are written before validation embeddings and evaluation. The validation cohort did inform earlier phases, so bootstrap intervals describe fixed paired predictions in reused development data.

[Earlier leakage audit](../ridge_validation/leakage_audit.md) · [Feature-availability evidence](../../FEATURE_AVAILABILITY.md)
