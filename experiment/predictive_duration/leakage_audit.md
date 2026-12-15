# Leakage audit

| Check | Result |
| --- | --- |
| Frozen development membership | Five training folds and 205 validation rows per point model |
| Protected cohorts | Zero protected rows entered fitting, calibration or scoring |
| Fit label maturity | Fit starts and resolutions strictly predate each score cutoff |
| History eligibility | Resolution strictly before request, fit-side reference only, self excluded |
| Text and tabular preprocessing | TF-IDF, SVD, PCA, encoders and scaler learned inside the applicable fit set |
| MiniLM | Frozen, pinned and filtered by feature input checksum for cached encodings |
| Calibration chronology | 722 proper-fit rows before 2025-05-11T08:15:05.545000+00:00 and 245 later mature calibration rows |
| Pre-calibration maturity gap | 13 earlier-start unmatured rows excluded from proper fit |
| Reference replay | Source row order and all four prior predictions verified to 1e-9 relative/absolute tolerance |
| Score integrity | Point estimates finite and nonnegative, class probabilities normalized, quantiles ordered and nonnegative |
| Two-stage score routing | Predicted gate probabilities for every deployable prediction. Actual groups only for oracle diagnostics. |
| Downstream fitting | Experts fit labeled training strata. Empirical class shapes use training outcomes alone. |
| Candidate freeze | Training CV write completed before validation feature encoding and scoring |
| Target treatment | Reference A3/E6/Q1 use fitting-only IQR. Reduced architectures and intervals use all mature fit labels. |
| Missingness | Verified blank descriptions retained. Unknown snapshots outside frozen C-Subset. |
| Saved pipelines | Replay evaluated title-only and title-plus-description requests without labels. |

The existing loader fingerprints the source export. It assigns cohort membership by issue identity and recorded start, and only development outcomes enter the modeling frame. Paired bootstrap conditions on fitted models and reuses inspected validation rows. Five thousand resamples use occupied start weeks, with a two-week sensitivity check. Repeated selection on shared training folds can create optimistic CV rankings. Chronological calibration does not establish exchangeability.

[Prior leakage audit](../hybrid_duration/leakage_audit.md) · [Runtime checks](run_checks.json) · [Replay verification](saved_model_verification.json)
