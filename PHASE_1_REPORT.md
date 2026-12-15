# Phase 1 data integrity and leakage prevention

Read the [training and evaluation strategy](TRAINING_EVALUATION_STRATEGY.md) and the latest **Training and evaluation audit** in the Codex thread “Audit ML pipeline strategy compliance” (`01a2697e-94fc-7641-8534-9e27c9499351`). This phase performed source and metadata checks, development-only preprocessing, and automated tests. It did not run training, tuning, or historical test evaluation.

## Prediction-time inputs

The [feature availability record](FEATURE_AVAILABILITY.md) explains why the existing export cannot establish the work-start title, description, task type, priority, or assignee. The default development loader removes those columns and exported history statistics from its returned rows. Feature generation uses only UTC calendar fields derived from recorded work start by default. The elapsed-calendar-day target and recorded work-start prediction boundary are preserved.

The snapshot-based path uses one shared transformation for dataset preparation and inference. Title-only tasks are retained. Absent, null, empty, whitespace-only and blank markup descriptions are normalized to an empty string. A verified blank yields a missingness flag of 1 and a length of 0. Meaningful text is preserved after Unicode, layout-markup and whitespace normalization.

On the 1,501 pre-quarantine development candidates, 669 snapshot descriptions were empty after normalization (44.6%). The nonempty descriptions had a median of 40 words, a 90th percentile of 144.7 words and a maximum of 988 words. The raw, cleaned and modeling exports gave the same summary. This is a description of export text. It leaves the work-start distribution and the predictive value of length unresolved. `description_length` is defined as a word count before any tokenization or truncation and gated on the same verification as the description.

## Historical statistics and chronological folds

- Exported mean, count, and fallback source are excluded. The shared retrospective helper used completion timing but had no issue key in its reference schema to explicitly exclude the current issue; it also accepted assignees without start-time evidence. The other prior helper did exclude the current issue, but attribution was still unverified. The legacy paths are archived.
- `prepare_window_features` uses the actual fitting rows as the history reference for both fitting and scoring features. The helper rejects overlapping issue IDs, immature fitting labels, and scoring starts before the declared boundary. Use it with the rows and cutoff from `chronological_folds`, or with the outer train and validation partitions and their fixed boundary.
- For optional verified history, a contributing outcome must resolve strictly before both the request and the fitting cutoff. The same issue is excluded by normalized key even if its start was later corrected. Same-instant completions are excluded. Assignee histories are scoped to one project. The implemented fallback follows the original preprocessing rule of at least three prior completions for assignee-level use, then a prior project mean, then a prior global fitting mean. A count reflects the selected pool and an explicit source identifies the fallback. No eligible outcomes yields count zero and a missing mean. The former shared experiment used a different fallback. Any future experiment must declare this feature choice and its handling of unavailable history.

## Cohort isolation and proposed final test

Membership in [the cohort plan](machine-learning/cohort_plan.json) is based on recorded work start and a frozen list of the 266 historical issue IDs. Membership was matched across the three study prediction files using only issue IDs. The quarantine takes precedence over dates, including when an issue is re-exported with a corrected start. The development loader classifies rows before target conversion or validation. Retrospective loaders, notebook reruns and model experiment entry points now stop with an archival message. Historical CSVs, cached notebook outputs and experiment artifacts remain in place as archival records. This is workflow isolation rather than filesystem access control.

| Cohort | Recorded work-start interval, UTC | Phase 1 disposition |
| --- | --- | --- |
| Existing training | Before 2025-12-09 15:21:45.567 | 1,236 candidates, 1,222 with labels mature strictly before validation start |
| Existing validation | 2025-12-09 15:21:45.567 inclusive to 2026-06-30 12:08:33.001 exclusive | 265 candidates, 251 with labels mature strictly before development ends |
| Historical evaluation | 266 frozen IDs, originally beginning 2026-06-30 12:08:33.001 | Quarantined from development and future final test. Last work start 2026-11-19 08:35:03.929 |
| Proposed prospective final test | 2027-01-01 00:00 inclusive to 2027-04-01 00:00 exclusive | Uncollected. First label maturity review on 2028-04-01 UTC |

The proposed three-month test is entirely prospective as of this report. The fixed retrospective development dates preserve the last audited training and validation boundaries, including their maturity rules. New starts between development end and the proposed test start sit outside the plan unless they match historical IDs. The dates were chosen before collecting new outcomes. The raw and cleaned exports contain zero prospective candidates, and the root lead-time export cannot supply this cohort.

Enroll every eligible issue at its first recorded work start using the existing project scope and target semantics. Check the registry against all previously observed issue IDs, including development issues with corrected start timestamps. Record snapshot coverage and pending outcomes for every enrollee, including issues that remain open. Keep membership and snapshots fixed at enrollment. If a snapshot is missing, retain the issue in the registry and record the gap. Use verified inputs consistently in the chosen model, or defer evaluation if its required inputs cannot be verified on the registered cohort. At the maturity review, retain unresolved issues and postpone scoring if eligible outcomes are still pending. Any censoring analysis or change to eligibility requires a separate methodology decision. Confirm tracker-specific resolution, reopening, and terminal ineligibility rules before enrollment. Store test labels outside the development workspace with a designated custodian. Release them through a separate scoring path only after freezing the eligible IDs, data and code hashes, training-fitted model and preprocessing, and evaluation metrics. This phase supplies membership and a deny-by-default development path. There is no final scoring entry point or custody setup yet.

## Experiment records

New development runners can use [the experiment record API](machine-learning/experiment_records.py). It reserves a unique directory and writes configuration before fitting, including the dataset SHA-256, Git commit, working-source hashes, split dates and fold definitions, target transformation, features, hyperparameters, and seed. Metrics are written once with exclusive creation. Results for historical or fresh test cohorts cannot be recorded through the development metrics method. A missing metrics file identifies an unfinished run. Legacy reruns are blocked. Wiring the record API into a new trainer is Phase 2 work.

## Verification and blockers

The preprocessing smoke check found 1,501 development rows, 266 quarantined IDs, and five viable chronological folds. All 15 automated tests passed. The suite covers protected labels, timeline ties, label maturity, history provenance, future and self-exclusion, missing text variants, shared feature schema, and write-once records.

```sh
PYTHONPATH=machine-learning .venv/bin/python -m unittest discover -s machine-learning/tests -v
```

A reliable new text or structured-feature experiment needs source snapshots or complete revision histories for enough development issues, plus verified start and resolution semantics. A reliable final evaluation also needs the prospective cohort, label custody, and adequate follow-up. The completed-only export and the maturity filters can underrepresent long-running issues. The development split is preserved for this phase, and its suitability for the next experiment should be reviewed before any training. Phase 2 requires approval.
