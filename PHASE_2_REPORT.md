# Phase 2 data recovery and feature verification

The five mutable fields remain unverified across nearly all of the development export. A Jira pilot established that audited recovery is technically possible. Configuration A can proceed to an approved calendar-only development experiment. Configuration B is an isolated snapshot audit. Configuration C requires substantially more reviewed evidence before it can use the existing fitting and validation population.

The target is elapsed calendar days from recorded work start to resolution. Phase 1 holdout IDs, development boundaries and label-maturity rules still govern all preprocessing. This phase did not fit or tune any model, rescore historical issues, or open prospective test labels.

## Source investigation and recovery

- The raw per-project files, their cleaned counterparts and the modeling export contain issue snapshots and timestamps. The cleaner is available and its text and priority transformations can be inspected. The collector, authenticated API integration, revision payloads, assignment pseudonymization and tracker-to-export mappings were not found in the repository or its Git history. Git file revisions do not record issue revisions. The root export represents a different target and has no useful join to work-start records. [Feature availability](FEATURE_AVAILABILITY.md) · [Export cleaner](clean_web_development_completion.py)
- The direct Jira REST request for development issue OAK-10593 returned all 13 reported history groups. Its first Open → In Progress event (21769933) matches the recorded start at `2024-01-05T09:42:12.290Z`. The returned history contains no changes to the five requested fields. This supports reconstructing their work-start state from the tracker snapshot for that issue, including its verified empty description. Jira creation has millisecond precision while the corresponding CSV creation timestamp is second-floored. The recovery contract records this discrepancy explicitly. [OAK-10593 Jira history request](https://issues.apache.org/jira/rest/api/2/issue/OAK-10593?expand=changelog&fields=summary,description,issuetype,priority,assignee,created)
- Three further development issues had complete Jira histories and exact start matches. SLING-12221 returned 8/8 groups, WW-5388 returned 140/140 and OFBIZ-12881 returned 3/3. Sling and Struts had pre-start assignment changes that the recovery replayed. The pilot recovered all five fields on four issues, including one verified blank description. The remaining descriptions matched the tracker text byte for byte in the raw project exports and had zero post-start description changes. The archive stores the digests rather than repeating the text. All four issues are in mature training, and none are in mature validation. [Reviewed archive and source references](machine-learning/recovery_evidence/jira-development-work-start.json)
- The GitLab development example #440704 exposed pre-start type and priority label activity, an assignment before work start, and a pre-start description edit with visible diff activity. The workflow label event matches work start to the second. Anonymous notes and label-event API calls returned HTTP 401 during the check. The UI does not establish complete field revisions, exact clock alignment or the collector’s mapping. GitLab contributes no verified rows. [GitLab work item](https://gitlab.com/gitlab-org/gitlab/-/work_items/440704) · [GitLab notes API](https://docs.gitlab.com/api/notes/) · [GitLab label events API](https://docs.gitlab.com/api/resource_label_events/)
- ASF’s October 2026 update describes an ongoing Jira Cloud migration. Jackrabbit’s June report identifies Jira as the issue tracker and GitHub as a source of pull requests. GitHub mirrors and notification archives can corroborate events. Treat completeness on a per-issue basis. The public research Jira archive is a candidate offline source whose capture dates and key coverage would need verification. [ASF infrastructure update](https://infra.apache.org/blog/newsletter_10_26.html) · [Jackrabbit board report](https://jackrabbit.apache.org/jcr/status/board-report-2026-06.html) · [Public Jira Dataset](https://zenodo.org/records/15719919)

The [offline recovery code](machine-learning/feature_recovery.py) replays reviewed normalized revision chains against validated development metadata. It verifies the exact start event and reviewed archive SHA-256, replays only revisions before work start and rejects a field when a same-instant event makes order ambiguous. It also checks retained source projections against their recorded hashes and accepts an exported description only when it matches a reviewed work-start text digest. It records per-field failures and represents verified blank descriptions distinctly from missing evidence. The same reviewed archive is replayed deterministically during C preparation. Its input is a collector export whose pagination, edit visibility, source field mappings and evidence references must first be verified by a reviewer. The script does not infer completeness from a latest snapshot.

## Feature configurations and data quality

| Configuration | Inputs | Readiness |
| --- | --- | --- |
| [A · Verified features only](machine-learning/feature_configs/A.json) | Weekday, month and weekend derived from recorded UTC work start | 1,501 candidates; 1,222 mature fitting rows and 251 mature validation rows |
| [B · Retrospective snapshot features](machine-learning/feature_configs/B.json) | Calendar fields plus exported title, description, text counts, type and priority | Audit only. Snapshot timing is unknown and post-start text or workflow edits can inflate apparent signal. Excluded from production model selection and final evaluation. |
| [C · Reconstructed historical features](machine-learning/feature_configs/C.json) | Calendar fields plus verified work-start text, description counts, type and priority | Requires reviewed coverage for every selected field on all 1,473 mature development rows. Verified blank text meets the coverage requirement. |

Raw assignee IDs are used only for coverage checks. Exported assignee aggregates are excluded from all configurations. Assignee-based predictors remain disabled until a sufficiently complete history of verified start assignments is available.

[Development data quality](DATA_QUALITY_COMPARISON.md) reports row counts, missingness, text presence, target quantiles and bins, task type and priority, and coverage by year. B has 669 title-only snapshots. Neither title-only prevalence at work start nor any model performance can be inferred from this count. The 28 maturity exclusions account for 23 of the 161 development candidate targets longer than 20 days. The recovered Jira sample is concentrated in January 2024 and does not support a validation comparison. The longest valid target, 591.923 days, remains in the mature training population. No new target filtering was applied.

## Proposed training experiment matrix

Use the fixed Phase 1 train/validation cutoffs and five expanding folds within training. Use Ridge with predeclared `alpha=1.0`, original-day targets and the same evaluation rows for each eligible comparison. Evaluate MAE in days against the median of each fitting window, with RMSE and R² as secondary metrics. Report fold means and standard deviations, absolute and percentage MAE differences, and per-segment counts and errors. For applicable configurations include title-only, task type, priority, history availability and time period. Use the existing duration segments of at most 1 day, above 1 through 7, above 7 through 20 and above 20 days. The eventual performance report should include tail error contribution and residual diagnostics from the strategy.

| Order | Configuration | Comparison | Gate |
| --- | --- | --- | --- |
| 1 | A | Training median versus fixed calendar Ridge | Explicit approval to train. Establishes whether calendar inputs add value on the existing development split. |
| 2 | C ablations | A versus the same Ridge after adding verified title, then verified description and counts, then verified type and priority | Sufficient reviewed coverage, frozen ablation specs and identical rows. The runner supports the full C configuration when its evidence gate passes. Individual ablations are proposed. |
| 3 | B | Separate retrospective sensitivity comparison with snapshot title, description, type and priority | Exploratory audit only today. Any later fit would require a separate explicit methodology decision and must remain outside eligible model selection and final evaluation. |
| 4 | C history | Best preceding verified configuration versus the same configuration plus verified, past-only assignee history | Verified attribution, fold-bounded history coverage and predeclared handling of unavailable history. |

The [development runner](machine-learning/development_experiment.py) defaults to planning. After approval, it creates a unique experiment directory via the Phase 1 record API, records source and code digests, settings and exact fold dates, and fits a fresh preprocessing pipeline within each fit window. The fitted outer training pipeline can be saved and reused unchanged for work-start inference. It uses the original day scale and floors predictions at zero. It contains no final-test loader, tuning loop, or option to run B. Only the outer training rows fit the saved pipeline. The dedicated final scoring and custody workflow remains future work.

## Remaining blockers

| Blocker | Resolution |
| --- | --- |
| Audited revisions cover very few issues | Obtain the original collector and minimally scoped authorized Jira/GitLab evidence. Verify per-page totals, initial values, revision completeness, field mapping and exact start events. Extend coverage with a project- and time-stratified pilot, then report coverage against the existing mature partitions. |
| GitLab revision and mapping coverage | Recover authorized notes, label events and description version history. Verify scope permissions, initial labels, event time/order and collector normalization before using any values. |
| Assignee history | Establish stable project-scoped pseudonyms and verified start attribution on request issues and prior contributors. Preserve the Phase 1 strictly-before completion and fold restrictions. |
| Matched eligible comparison | Keep A as the first approved comparison. If full C coverage is infeasible, explicitly agree on a verified subset and quantify selection bias before re-running A and C on identical rows. |
| Untouched final evaluation | Keep the prospective Jan 1 through Mar 31, 2027 UTC window and separate label custody. Enroll at work start, resolve source outcome semantics and await maturation under the Phase 1 rules. |

## Verification

Run these commands for a fit-free check.

```sh
PYTHONPATH=machine-learning .venv/bin/python -m unittest discover -s machine-learning/tests -v
.venv/bin/python machine-learning/development_experiment.py
```

All 25 automated tests passed without fitting a real estimator. The plan smoke check found five chronological folds and the existing 1,222/251 mature split. Tests exercise revision time ordering, archive hashing, verified versus unknown blanks, sandboxed configuration roles, training-only median logic using a stub, and saved-pipeline inference contracts. Actual fitting, evaluation and persistence with a fitted estimator await training approval.

To replay the reviewed pilot and reproduce the data quality report, use the pinned digest below.

```sh
archive=machine-learning/recovery_evidence/jira-development-work-start.json
digest=22b294c73f4ba0ab171def0e07d960b29cc8f4097b2913b27a6d1da518fd1d61
.venv/bin/python machine-learning/feature_recovery.py "$archive" --reviewed-sha256 "$digest"
.venv/bin/python machine-learning/data_quality.py --archive "$archive" --reviewed-sha256 "$digest"
```

The evidence archive is development-only and holds no target values. Evidence references for the three nonempty descriptions point to local tracker projections with the reviewed text digests. The recovery script checks the unmodified raw project files before using those descriptions.
