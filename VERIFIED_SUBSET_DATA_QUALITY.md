# Phase 4 · Verified-subset data quality and selection bias

C-Subset uses only verified mature Jira development issues. Full denotes the original mature split across trackers, including issues without verified historical features. Excluded denotes mature rows missing at least one required verified field or outside Jira. The 28 maturity exclusions remain among validated candidates only. The historical and prospective test cohorts are outside this audit.

Dataset SHA-256 `4a2229afe70675746c5872460473ba3416a332a68d162520f4fc21293f1d9898`. Canonical membership manifest SHA-256 `c1c8cfcd218bd31d4722192a3b92d9a2ca16cb24510a4c818a2508b70704af1b`.

Development validation retained 1501 of 1501 records. Exclusions by reason {'exact_duplicate': 0, 'invalid_identity': 0, 'ambiguous_duplicate_identity': 0, 'missing_or_invalid_timestamp': 0, 'start_before_creation': 0, 'resolution_before_start': 0}. Exact duplicate rows can be removed and ambiguous duplicate normalized issue keys are excluded by the existing loader. The original start and resolution timestamps determine label maturity and elapsed days.
Exported labels had 0 nonnumeric, 0 infinite, 0 negative values and 0 blanks in the validation audit. The loader recovered 0 targets and reconciled 0 to the timestamp-derived outcome. Eligible labels are finite and nonnegative.

## Target distribution

| Cohort | n | Unique | Min | P25 | Median | P75 | P90 | P95 | P99 | Max | Mean | SD | Zero | >20d |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validated candidates | 1501 | 1501 | 0.000 | 0.101 | 0.930 | 5.577 | 21.055 | 49.296 | 173.041 | 591.923 | 11.237 | 41.429 | 0 | 161 |
| Mature combined | 1473 | 1473 | 0.000 | 0.098 | 0.881 | 4.876 | 17.274 | 40.857 | 121.616 | 591.923 | 8.736 | 31.016 | 0 | 138 |
| Train · full | 1222 | 1222 | 0.000 | 0.101 | 0.854 | 5.172 | 19.145 | 47.065 | 127.689 | 591.923 | 9.508 | 33.492 | 0 | 119 |
| Train · C-Subset | 980 | 980 | 0.000 | 0.086 | 0.775 | 4.004 | 15.807 | 35.071 | 113.705 | 348.335 | 7.298 | 22.908 | 0 | 76 |
| Train · excluded | 242 | 242 | 0.000 | 0.266 | 2.446 | 12.119 | 46.876 | 74.495 | 245.416 | 591.923 | 18.460 | 58.744 | 0 | 43 |
| Validation · full | 251 | 251 | 0.000 | 0.086 | 0.990 | 3.821 | 14.142 | 23.048 | 41.888 | 158.493 | 4.976 | 12.993 | 0 | 19 |
| Validation · C-Subset | 205 | 205 | 0.000 | 0.071 | 0.972 | 3.869 | 14.023 | 22.536 | 42.202 | 158.493 | 5.014 | 13.764 | 0 | 13 |
| Validation · excluded | 46 | 46 | 0.000 | 0.106 | 1.460 | 3.108 | 21.177 | 25.644 | 33.716 | 35.167 | 4.809 | 8.887 | 0 | 6 |

## Work-start date range (UTC)

| Cohort | Earliest | Latest |
| --- | --- | --- |
| Validated candidates | 2024-01-05T09:42:12.290000+00:00 | 2026-06-30T07:43:13.454000+00:00 |
| Mature combined | 2024-01-05T09:42:12.290000+00:00 | 2026-06-30T07:43:13.454000+00:00 |
| Train · full | 2024-01-05T09:42:12.290000+00:00 | 2025-12-09T08:00:16.487000+00:00 |
| Train · C-Subset | 2024-01-05T09:42:12.290000+00:00 | 2025-12-09T08:00:16.487000+00:00 |
| Train · excluded | 2024-01-10T12:32:09.266000+00:00 | 2025-12-05T09:24:58.261000+00:00 |
| Validation · full | 2025-12-09T15:21:45.567000+00:00 | 2026-06-30T07:43:13.454000+00:00 |
| Validation · C-Subset | 2025-12-09T15:21:45.567000+00:00 | 2026-06-30T07:43:13.454000+00:00 |
| Validation · excluded | 2025-12-14T15:50:26.954000+00:00 | 2026-06-24T09:06:35.776000+00:00 |

Historical categories are counted only where field evidence exists, even for full and excluded groups. Unknown historical values have a distinct category. The three calendar features are complete for all cohorts.

## Actual-duration buckets (days)

| Group | Train · full | Train · C-Subset | Train · excluded | Validation · full | Validation · C-Subset | Validation · excluded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ≤1 | 654 (53.5%) | 553 (56.4%) | 101 (41.7%) | 128 (51.0%) | 107 (52.2%) | 21 (45.7%) |
| >1–7 | 317 (25.9%) | 251 (25.6%) | 66 (27.3%) | 77 (30.7%) | 60 (29.3%) | 17 (37.0%) |
| >7–20 | 132 (10.8%) | 100 (10.2%) | 32 (13.2%) | 27 (10.8%) | 25 (12.2%) | 2 (4.3%) |
| >20–90 | 93 (7.6%) | 58 (5.9%) | 35 (14.5%) | 18 (7.2%) | 12 (5.9%) | 6 (13.0%) |
| >90–365 | 24 (2.0%) | 18 (1.8%) | 6 (2.5%) | 1 (0.4%) | 1 (0.5%) | 0 (0.0%) |
| >365 | 2 (0.2%) | 0 (0.0%) | 2 (0.8%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |

## Project distribution

| Group | Train · full | Train · C-Subset | Train · excluded | Validation · full | Validation · C-Subset | Validation · excluded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| apache_jackrabbit_oak | 774 (63.3%) | 635 (64.8%) | 139 (57.4%) | 129 (51.4%) | 106 (51.7%) | 23 (50.0%) |
| apache_sling | 300 (24.5%) | 222 (22.7%) | 78 (32.2%) | 71 (28.3%) | 54 (26.3%) | 17 (37.0%) |
| apache_ofbiz | 73 (6.0%) | 56 (5.7%) | 17 (7.0%) | 26 (10.4%) | 24 (11.7%) | 2 (4.3%) |
| apache_struts | 42 (3.4%) | 39 (4.0%) | 3 (1.2%) | 12 (4.8%) | 11 (5.4%) | 1 (2.2%) |
| apache_myfaces | 20 (1.6%) | 19 (1.9%) | 1 (0.4%) | 11 (4.4%) | 8 (3.9%) | 3 (6.5%) |
| apache_tapestry | 10 (0.8%) | 9 (0.9%) | 1 (0.4%) | 2 (0.8%) | 2 (1.0%) | 0 (0.0%) |
| gitlab_frontend | 3 (0.2%) | 0 (0.0%) | 3 (1.2%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |

## Task type from reviewed evidence

| Group | Train · full | Train · C-Subset | Train · excluded | Validation · full | Validation · C-Subset | Validation · excluded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bug Fix | 232 (19.0%) | 197 (20.1%) | 35 (14.5%) | 64 (25.5%) | 52 (25.4%) | 12 (26.1%) |
| Dependency | 6 (0.5%) | 6 (0.6%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| Documentation | 5 (0.4%) | 4 (0.4%) | 1 (0.4%) | 1 (0.4%) | 1 (0.5%) | 0 (0.0%) |
| Epic | 4 (0.3%) | 3 (0.3%) | 1 (0.4%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| Feature Development | 19 (1.6%) | 15 (1.5%) | 4 (1.7%) | 8 (3.2%) | 5 (2.4%) | 3 (6.5%) |
| Historical value unverified | 46 (3.8%) | 0 (0.0%) | 46 (19.0%) | 2 (0.8%) | 0 (0.0%) | 2 (4.3%) |
| Improvement | 241 (19.7%) | 201 (20.5%) | 40 (16.5%) | 61 (24.3%) | 53 (25.9%) | 8 (17.4%) |
| Story | 6 (0.5%) | 5 (0.5%) | 1 (0.4%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| Sub-task | 50 (4.1%) | 37 (3.8%) | 13 (5.4%) | 19 (7.6%) | 19 (9.3%) | 0 (0.0%) |
| Task | 328 (26.8%) | 271 (27.7%) | 57 (23.6%) | 69 (27.5%) | 50 (24.4%) | 19 (41.3%) |
| Technical task | 279 (22.8%) | 238 (24.3%) | 41 (16.9%) | 23 (9.2%) | 21 (10.2%) | 2 (4.3%) |
| Test | 6 (0.5%) | 3 (0.3%) | 3 (1.2%) | 3 (1.2%) | 3 (1.5%) | 0 (0.0%) |
| Wish | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 1 (0.4%) | 1 (0.5%) | 0 (0.0%) |

## Priority from reviewed evidence

| Group | Train · full | Train · C-Subset | Train · excluded | Validation · full | Validation · C-Subset | Validation · excluded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| High | 17 (1.4%) | 14 (1.4%) | 3 (1.2%) | 5 (2.0%) | 5 (2.4%) | 0 (0.0%) |
| Highest | 6 (0.5%) | 5 (0.5%) | 1 (0.4%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| Historical value unverified | 18 (1.5%) | 0 (0.0%) | 18 (7.4%) | 6 (2.4%) | 0 (0.0%) | 6 (13.0%) |
| Low | 317 (25.9%) | 258 (26.3%) | 59 (24.4%) | 47 (18.7%) | 41 (20.0%) | 6 (13.0%) |
| Lowest | 47 (3.8%) | 39 (4.0%) | 8 (3.3%) | 8 (3.2%) | 8 (3.9%) | 0 (0.0%) |
| Normal | 817 (66.9%) | 664 (67.8%) | 153 (63.2%) | 185 (73.7%) | 151 (73.7%) | 34 (73.9%) |

## Description availability after text normalization

| Group | Train · full | Train · C-Subset | Train · excluded | Validation · full | Validation · C-Subset | Validation · excluded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Verified blank | 545 (44.6%) | 476 (48.6%) | 69 (28.5%) | 73 (29.1%) | 65 (31.7%) | 8 (17.4%) |
| Verified content | 576 (47.1%) | 504 (51.4%) | 72 (29.8%) | 157 (62.5%) | 140 (68.3%) | 17 (37.0%) |
| Historical value unverified | 101 (8.3%) | 0 (0.0%) | 101 (41.7%) | 21 (8.4%) | 0 (0.0%) | 21 (45.7%) |

## Unknown historical values by field

| Group | Train · full | Train · C-Subset | Train · excluded | Validation · full | Validation · C-Subset | Validation · excluded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| title | 126 (10.3%) | 0 (0.0%) | 126 (52.1%) | 25 (10.0%) | 0 (0.0%) | 25 (54.3%) |
| Description | 101 (8.3%) | 0 (0.0%) | 101 (41.7%) | 21 (8.4%) | 0 (0.0%) | 21 (45.7%) |
| task_type | 46 (3.8%) | 0 (0.0%) | 46 (19.0%) | 2 (0.8%) | 0 (0.0%) | 2 (4.3%) |
| Priority | 18 (1.5%) | 0 (0.0%) | 18 (7.4%) | 6 (2.4%) | 0 (0.0%) | 6 (13.0%) |

## Missing or blank among verified fields

| Group | Train · full | Train · C-Subset | Train · excluded | Validation · full | Validation · C-Subset | Validation · excluded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| title | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| Description | 545 (44.6%) | 476 (48.6%) | 69 (28.5%) | 73 (29.1%) | 65 (31.7%) | 8 (17.4%) |
| task_type | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| Priority | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |

## UTC start-quarter distribution

| Cohort | Quarter | Rows | Share | Median days | >20d | Unknown description |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Train · full | 2024Q1 | 125 | 10.2% | 0.840 | 19 | 12 |
| Train · full | 2024Q2 | 129 | 10.6% | 1.015 | 14 | 14 |
| Train · full | 2024Q3 | 129 | 10.6% | 1.048 | 14 | 10 |
| Train · full | 2024Q4 | 199 | 16.3% | 0.626 | 18 | 19 |
| Train · full | 2025Q1 | 269 | 22.0% | 0.773 | 23 | 28 |
| Train · full | 2025Q2 | 153 | 12.5% | 1.857 | 20 | 8 |
| Train · full | 2025Q3 | 137 | 11.2% | 1.047 | 10 | 7 |
| Train · full | 2025Q4 | 81 | 6.6% | 0.628 | 1 | 3 |
| Train · C-Subset | 2024Q1 | 92 | 9.4% | 0.513 | 10 | 0 |
| Train · C-Subset | 2024Q2 | 105 | 10.7% | 0.882 | 11 | 0 |
| Train · C-Subset | 2024Q3 | 100 | 10.2% | 0.791 | 9 | 0 |
| Train · C-Subset | 2024Q4 | 158 | 16.1% | 0.458 | 11 | 0 |
| Train · C-Subset | 2025Q1 | 214 | 21.8% | 0.693 | 11 | 0 |
| Train · C-Subset | 2025Q2 | 131 | 13.4% | 1.778 | 16 | 0 |
| Train · C-Subset | 2025Q3 | 110 | 11.2% | 1.093 | 7 | 0 |
| Train · C-Subset | 2025Q4 | 70 | 7.1% | 0.653 | 1 | 0 |
| Train · excluded | 2024Q1 | 33 | 13.6% | 4.814 | 9 | 12 |
| Train · excluded | 2024Q2 | 24 | 9.9% | 3.344 | 3 | 14 |
| Train · excluded | 2024Q3 | 29 | 12.0% | 2.025 | 5 | 10 |
| Train · excluded | 2024Q4 | 41 | 16.9% | 1.065 | 7 | 19 |
| Train · excluded | 2025Q1 | 55 | 22.7% | 3.214 | 12 | 28 |
| Train · excluded | 2025Q2 | 22 | 9.1% | 3.454 | 4 | 8 |
| Train · excluded | 2025Q3 | 27 | 11.2% | 0.937 | 3 | 7 |
| Train · excluded | 2025Q4 | 11 | 4.5% | 0.098 | 0 | 3 |
| Validation · full | 2025Q4 | 17 | 6.8% | 3.183 | 7 | 1 |
| Validation · full | 2026Q1 | 119 | 47.4% | 1.292 | 9 | 7 |
| Validation · full | 2026Q2 | 115 | 45.8% | 0.616 | 3 | 13 |
| Validation · C-Subset | 2025Q4 | 15 | 7.3% | 1.050 | 5 | 0 |
| Validation · C-Subset | 2026Q1 | 98 | 47.8% | 1.269 | 6 | 0 |
| Validation · C-Subset | 2026Q2 | 92 | 44.9% | 0.565 | 2 | 0 |
| Validation · excluded | 2025Q4 | 2 | 4.3% | 29.402 | 2 | 1 |
| Validation · excluded | 2026Q1 | 21 | 45.7% | 1.326 | 3 | 7 |
| Validation · excluded | 2026Q2 | 23 | 50.0% | 1.063 | 1 | 13 |

## Selection bias assessment

- The C-Subset includes 80.2% of the mature training partition and 81.7% of mature validation. The cohort remains Jira-only and includes every UTC start quarter. Oak supplies 741/1,185 issues (62.5%) versus 903/1,473 (61.3%) in the full mature development population. Sling supplies 276/1,185 (23.3%) versus 371/1,473 (25.2%). Small projects have sparse validation cells.
- The verified subset retains 76/119 training issues and 13/19 validation issues over 20 days. Long cases are more frequent among excluded issues in each partition, at 43/242 (17.8%) in training and 6/46 (13.0%) in validation. The largest eligible target is 348.335 days. All of these eligible long cases are retained.
- Task type and priority distributions for the full partitions include a category for unknown historical values. Differences can reflect field-specific recovery as well as actual mix, and should not be interpreted using release-time snapshots.
- Verified blank descriptions occur on 48.6% of subset training rows and 31.7% of subset validation rows. Full-split proportions include unresolved descriptions. Those proportions alone cannot establish the actual missing-description prevalence in the exported population.
- A recovery rule that depends on later edits can produce a subset with different characteristics and cannot independently determine eligibility at prediction time. These findings apply to the retrospective, verified Jira cohort.
