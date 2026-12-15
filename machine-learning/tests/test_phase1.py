import csv
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from cohorts import (
    DEVELOPMENT_END, FRESH_END, FRESH_START, HISTORICAL_KEYS, PLAN, VALIDATION_START,
    cohort_membership,
)
from experiment_records import finish_run, start_run
from preprocessing import (
    TARGET, chronological_folds, development_partitions, load_development, prepare_features,
    prepare_window_features, read_dataset, split_tasks,
)


def outcomes(records):
    return pd.DataFrame([
        {
            "issue_key": key,
            "prediction_at": pd.Timestamp(start, tz="UTC"),
            "resolved_at": pd.Timestamp(end, tz="UTC"),
            "snapshot_at": pd.Timestamp(start, tz="UTC"),
            TARGET: days,
            "assignee_id": assignee,
            "assignee_id_evidence": "fixture/start-revision",
        }
        for key, start, end, days, assignee in records
    ])


class TextTests(unittest.TestCase):
    def test_missing_variants_preserve_title_and_match_inference(self):
        request = {
            "issue_key": "OAK-1", "title": "Fix query plan",
            "actual_start_date": "2025-01-01T10:00:00Z", "snapshot_at": "2025-01-01T10:00:00Z",
            "title_evidence": "fixture/title", "Description_evidence": "fixture/verified-absence",
        }
        fields = {"title", "Description"}
        omitted = prepare_features(pd.DataFrame([request]), verified_fields=fields)
        for description in (None, pd.NA, float("nan"), "", " \t\n\u00a0", "<p>&nbsp;</p>"):
            with self.subTest(description=description):
                provided = prepare_features(
                    pd.DataFrame([{**request, "Description": description}]), verified_fields=fields,
                )
                pd.testing.assert_frame_equal(provided, omitted)
        self.assertEqual(omitted.loc[0, "combined_text"], "Fix query plan")
        self.assertEqual(omitted.loc[0, "description_missing"], 1)
        self.assertEqual(omitted.loc[0, "description_length"], 0)

        present = prepare_features(
            pd.DataFrame([{**request, "Description": "  <p>Two&nbsp; words</p> \n"}]),
            verified_fields=fields,
        )
        self.assertEqual(present.loc[0, "description_clean"], "Two words")
        self.assertEqual(present.loc[0, "description_missing"], 0)
        self.assertEqual(present.loc[0, "description_length"], 2)

    def test_export_fields_and_derivatives_are_excluded_by_default(self):
        raw = pd.DataFrame([{
            "issue_key": "OAK-1", "actual_start_date": "2025-01-01T00:00:00Z",
            "title": "late", "Description": "late", "task_type": "Bug", "Priority": "High",
            "assignee_id": "late", "assignee_average_completion_days": 999, TARGET: 999,
        }])
        self.assertEqual(
            list(prepare_features(raw)), ["start_day_of_week", "start_month", "is_weekend"],
        )
        with self.assertRaisesRegex(ValueError, "snapshot"):
            prepare_features(raw, verified_fields={"title"})
        raw["snapshot_at"] = raw["actual_start_date"]
        with self.assertRaisesRegex(ValueError, "provenance"):
            prepare_features(raw, verified_fields={"Description"})
        raw["snapshot_at"] = "2025-01-02T00:00:00Z"
        raw["title_evidence"] = "fixture/late"
        with self.assertRaisesRegex(ValueError, "snapshot"):
            prepare_features(raw, verified_fields={"title"})


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.reference = outcomes([
            ("OAK-1", "2025-01-01", "2025-01-03", 2., "ada"),
            ("OAK-2", "2025-01-01", "2025-01-05", 4., "ada"),
            ("OAK-3", "2025-01-01", "2025-01-07", 6., "ada"),
            ("OAK-4", "2025-01-01", "2025-01-08", 7., "ada"),
            ("OAK-5", "2025-01-01", "2025-01-09", 8., "ada"),
            ("OAK-6", "2025-01-01", "2025-01-12", 11., "ada"),
            ("WW-7", "2025-01-01", "2025-01-02", 1., "ada"),
        ])

    def test_strict_completion_project_scope_and_self_exclusion(self):
        request = outcomes([
            ("OAK-4", "2025-01-09", "2025-01-20", 11., "ada"),
        ]).assign(assignee_average_completion_days=10000)
        features = prepare_features(
            request, self.reference, verified_fields={"assignee_id"}, history_cutoff="2025-01-11",
        )
        self.assertEqual(features.loc[0, "average_source"], "assignee")
        self.assertEqual(features.loc[0, "prior_completed_tasks_used"], 3)
        self.assertEqual(features.loc[0, "assignee_average_completion_days"], 4.)
        self.assertNotIn(TARGET, features)
        self.assertNotIn("assignee_id", features)

    def test_fold_freeze_excludes_completions_during_scoring(self):
        request = outcomes([("OAK-10", "2025-01-13", "2025-01-20", 7., "ada")])
        features = prepare_features(
            request, self.reference, verified_fields={"assignee_id"}, history_cutoff="2025-01-08",
        )
        self.assertEqual(features.loc[0, "prior_completed_tasks_used"], 3)
        self.assertEqual(features.loc[0, "assignee_average_completion_days"], 4.)

    def test_window_binds_both_matrices_to_the_actual_fit_boundary(self):
        fit = self.reference.iloc[[0, 1, 2]]
        score = outcomes([
            ("OAK-70", "2025-01-08", "2025-01-09", 1., "ada"),
            ("OAK-71", "2025-01-13", "2025-01-14", 1., "ada"),
        ])
        train_features, score_features = prepare_window_features(
            fit, score, "2025-01-08", verified_fields={"assignee_id"}, include_history=True,
        )
        self.assertTrue(train_features["prior_completed_tasks_used"].eq(0).all())
        self.assertEqual(score_features["assignee_average_completion_days"].tolist(), [4., 4.])
        with self.assertRaisesRegex(ValueError, "window boundary"):
            prepare_window_features(
                pd.concat([fit, score.iloc[:1]]), score, "2025-01-10",
                verified_fields={"assignee_id"}, include_history=True,
            )

    def test_early_training_rows_and_unavailable_history(self):
        features = prepare_features(
            self.reference, self.reference, verified_fields={"assignee_id"}, history_cutoff="2025-01-08",
        )
        self.assertTrue(features["average_source"].eq("unavailable").all())
        self.assertTrue(features["prior_completed_tasks_used"].eq(0).all())
        self.assertTrue(features["assignee_average_completion_days"].isna().all())

    def test_fallback_uses_only_strictly_prior_completions(self):
        requests = outcomes([
            ("OAK-50", "2025-01-04", "2025-01-05", 1., "new"),
            ("TAP5-50", "2025-01-04", "2025-01-05", 1., "new"),
        ])
        features = prepare_features(
            requests, self.reference, verified_fields={"assignee_id"}, history_cutoff="2025-01-10",
        )
        self.assertEqual(features["average_source"].tolist(), ["project", "global_training"])
        self.assertEqual(features["prior_completed_tasks_used"].tolist(), [1, 2])
        self.assertEqual(features["assignee_average_completion_days"].tolist(), [2., 1.5])

    def test_history_rejects_unverified_attribution_and_protected_ids(self):
        request = self.reference.iloc[:1]
        with self.assertRaisesRegex(ValueError, "verified assignee"):
            prepare_features(request, self.reference, history_cutoff="2025-01-08")
        with self.assertRaisesRegex(ValueError, "provenance"):
            prepare_features(
                request, self.reference.drop(columns="assignee_id_evidence"),
                verified_fields={"assignee_id"}, history_cutoff="2025-01-08",
            )
        with self.assertRaisesRegex(ValueError, "Protected"):
            prepare_features(
                request, self.reference.iloc[:1].assign(issue_key=min(HISTORICAL_KEYS)),
                verified_fields={"assignee_id"}, history_cutoff="2025-01-08",
            )
        with self.assertRaisesRegex(ValueError, "cutoff"):
            prepare_features(
                request, self.reference, verified_fields={"assignee_id"},
                history_cutoff=DEVELOPMENT_END,
            )


class CohortTests(unittest.TestCase):
    def test_boundaries_are_inclusive_at_start_and_ids_stay_quarantined(self):
        starts = pd.Series([FRESH_START, FRESH_END, DEVELOPMENT_END, VALIDATION_START, VALIDATION_START])
        keys = pd.Series(["OAK-1", "OAK-2", "OAK-3", "OAK-4", f" {min(HISTORICAL_KEYS).lower()} "])
        self.assertEqual(len(HISTORICAL_KEYS), 266)
        self.assertGreater(FRESH_START, pd.Timestamp(PLAN["historical_evaluation"]["last_historical_start_utc"]))
        self.assertEqual(cohort_membership(keys, starts).tolist(), [
            "fresh_test", "outside_plan", "outside_plan", "development", "historical_evaluation",
        ])

    def test_known_historical_key_is_quarantined_even_with_missing_start(self):
        result = cohort_membership(pd.Series([min(HISTORICAL_KEYS)]), pd.Series([None]))
        self.assertEqual(result.tolist(), ["historical_evaluation"])

    def test_loader_never_validates_protected_labels_and_excludes_exported_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            dataset = Path(temp) / "input.csv"
            with dataset.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["issue_key", "actual_start_date", "Created", "Resolved", TARGET, "title"])
                writer.writerows([
                    ["OAK-1", "2025-01-01", "2025-01-01", "2025-01-02", 1, "unverified"],
                    [min(HISTORICAL_KEYS), "2025-01-01", "poison", "poison", "poison", "history"],
                    ["OAK-2", FRESH_START, "poison", "poison", "poison", "fresh"],
                ])
            rows, audit = load_development(dataset)
        self.assertEqual(rows["issue_key"].tolist(), ["OAK-1"])
        self.assertEqual(audit["original_records"], 1)
        self.assertEqual(audit["targets_recovered_from_timestamps"], 0)
        self.assertEqual(audit["cohort_counts"], {"development": 1, "fresh_test": 1, "historical_evaluation": 1})
        self.assertNotIn("title", rows)

    def test_development_partition_boundaries_and_label_maturity(self):
        rows = outcomes([
            ("OAK-1", "2025-01-01", "2025-02-01", 31., "ada"),
            ("OAK-2", "2025-01-01", "2025-12-10", 343., "ada"),
            ("OAK-3", "2025-12-09T15:21:45.567", "2025-12-10", 0.4, "ada"),
            ("OAK-4", "2025-12-10", "2026-06-30T12:08:33.001", 202.5, "ada"),
        ])
        split, audit = development_partitions(rows)
        self.assertEqual(split["train"]["issue_key"].tolist(), ["OAK-1"])
        self.assertEqual(split["val"]["issue_key"].tolist(), ["OAK-3"])
        self.assertEqual(audit["label_maturity_exclusions"], {"train": 1, "val": 1})

    def test_chronological_folds_group_ties_and_require_mature_fit_labels(self):
        rows = outcomes([
            ("OAK-1", "2025-01-01", "2025-01-02", 1., "ada"),
            ("OAK-2", "2025-01-02", "2025-01-03", 1., "ada"),
            ("OAK-3", "2025-01-03", "2025-01-04", 1., "ada"),
            ("OAK-4", "2025-01-03", "2025-01-04", 1., "ada"),
            ("OAK-5", "2025-01-04", "2025-01-05", 1., "ada"),
        ])
        first, second = chronological_folds(rows, n_splits=2)
        self.assertEqual(first[0]["issue_key"].tolist(), ["OAK-1"])
        self.assertEqual(first[1]["issue_key"].tolist(), ["OAK-3", "OAK-4"])
        for train, score, cutoff in (first, second):
            self.assertTrue(train["resolved_at"].lt(cutoff).all())
            self.assertTrue(score["prediction_at"].ge(cutoff).all())

    def test_archived_full_export_never_loads(self):
        with self.assertRaisesRegex(RuntimeError, "archived"):
            read_dataset(Path("/nonexistent"))
        with self.assertRaisesRegex(RuntimeError, "archived"):
            split_tasks(None)


class RecordTests(unittest.TestCase):
    def test_versioned_unique_runs_and_exclusive_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            options = dict(
                dataset_sha256="0" * 64,
                split_boundaries={
                    "validation_start_utc": VALIDATION_START.isoformat(),
                    "development_end_utc": DEVELOPMENT_END.isoformat(),
                },
                folds=[{"fit_before": "2025-01-03T00:00:00Z"}],
                features=["start_month"], model="fixture", hyperparameters={"alpha": 1},
                seed=42, target_transform="days",
            )
            run = start_run(temp, **options)
            other = start_run(temp, **options)
            self.assertNotEqual(run, other)
            configuration = json.loads((run / "configuration.json").read_text())
            for key, value in options.items():
                self.assertEqual(configuration[key], value)
            self.assertTrue(configuration["code_version"]["git_commit"])
            self.assertIn("machine-learning/preprocessing.py", configuration["code_version"]["source_hashes"])
            with self.assertRaises(ValueError):
                finish_run(run, metrics={"historical_evaluation": {"mae": 2.0}})
            finish_run(run, metrics={"validation": {"mae": 2.0}})
            with self.assertRaises(FileExistsError):
                finish_run(run, metrics={"validation": {"mae": 10.0}})
            self.assertEqual(json.loads((run / "metrics.json").read_text())["metrics"], {
                "validation": {"mae": 2.0},
            })


if __name__ == "__main__":
    unittest.main()
