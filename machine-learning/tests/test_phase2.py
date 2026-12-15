import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from cohorts import HISTORICAL_KEYS, VALIDATION_START
from data_quality import audit_development
from development_experiment import (
    _evaluate_window, _fit_inputs, _model_pipeline, predict_work_start, prepare_experiment, run_experiment,
)
from feature_configuration import load_config
from feature_recovery import ARCHIVE_SCHEMA, _recover_field, reconstruct_development
from preprocessing import ROOT, TARGET, load_development, prepare_features


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tasks = pd.DataFrame({
            "issue_key": ["OAK-1"], "created_at": [pd.Timestamp("2025-01-01T00:00:00Z")],
            "prediction_at": [pd.Timestamp("2025-01-03T00:00:00Z")],
        })
        self.history = {
            "created_at": "2025-01-01T00:00:00Z",
            "covered_through": "2025-01-04T00:00:00Z",
            "coverage_evidence": "fixture:all-pages",
            "initial": {"value": "initial title", "evidence": "fixture:create"},
            "changes": [
                {"at": "2025-01-04T00:00:00Z", "value": "future", "evidence": "fixture:after"},
                {"at": "2025-01-02T00:00:00Z", "value": "at-start title", "evidence": "fixture:before"},
            ],
        }

    def _replay(self, fields, *, key="OAK-1", digest=None):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evidence.json"
            content = json.dumps({"schema": ARCHIVE_SCHEMA, "issues": [{
                "issue_key": key, "fields": fields, "work_start_at": "2025-01-03T00:00:00Z",
                "work_start_evidence": "fixture:status-transition",
            }]})
            path.write_text(content)
            return reconstruct_development(
                self.tasks, path, reviewed_sha256=digest or hashlib.sha256(content.encode()).hexdigest(),
            )

    def test_replay_uses_prior_changes_and_preserves_verified_blank(self):
        description = {**self.history, "initial": {"value": None, "evidence": "fixture:blank"}, "changes": []}
        rows, audit = self._replay({"title": self.history, "Description": description})
        self.assertEqual(rows.loc[0, "title"], "at-start title")
        self.assertNotIn("fixture:after", rows.loc[0, "title_evidence"])
        self.assertEqual(audit["verified_fields"]["Description"], 1)
        features = prepare_features(rows, verified_fields={"title", "Description"})
        self.assertEqual(features.loc[0, "description_missing"], 1)
        self.assertEqual(features.loc[0, "combined_text"], "at-start title")

    def test_incomplete_coverage_and_ties_remain_unverified(self):
        for chain in (
            {**self.history, "covered_through": "2025-01-02T00:00:00Z"},
            {**self.history, "changes": [{"at": "2025-01-03T00:00:00Z", "value": "tie", "evidence": "fixture"}]},
        ):
            with self.subTest(chain=chain):
                rows, audit = self._replay({"title": chain})
                self.assertTrue(pd.isna(rows.loc[0, "title_evidence"]))
                self.assertEqual(audit["rejected_evidence_chains"]["title"], 1)

    def test_description_export_requires_an_exact_verified_digest(self):
        text = "Content present when work starts."
        chain = {
            **self.history, "as_of_description_digest": {
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
                "last_change_at": "2025-01-02T00:00:00Z", "evidence": "fixture:tracker-snapshot",
            },
        }
        created = self.tasks.loc[0, "created_at"]
        start = self.tasks.loc[0, "prediction_at"]
        value, _ = _recover_field(chain, created, start, export_description=text)
        self.assertEqual(value, text)
        with self.assertRaisesRegex(ValueError, "does not match"):
            _recover_field(chain, created, start, export_description="Later update")

    def test_direct_work_start_value_replays_verified_blank(self):
        point = {key: self.history[key] for key in ("created_at", "covered_through", "coverage_evidence")}
        point["work_start_value"] = {"value": None, "evidence": "fixture:verified-blank"}
        rows, audit = self._replay({"Description": point, "title": {**self.history, **point}})
        self.assertTrue(pd.isna(rows.loc[0, "Description"]))
        self.assertEqual(audit["verified_fields"]["Description"], 1)
        self.assertEqual(audit["rejected_evidence_chains"]["title"], 1)

    def test_reviewed_pilot_replays_all_twenty_fields(self):
        path = ROOT / "machine-learning/recovery_evidence/jira-development-work-start.json"
        digest = "22b294c73f4ba0ab171def0e07d960b29cc8f4097b2913b27a6d1da518fd1d61"
        tasks, _ = load_development()
        snapshots, stats = reconstruct_development(tasks, path, reviewed_sha256=digest)
        self.assertEqual(list(stats["verified_fields"].values()), [4] * 5)
        self.assertEqual(sum(stats["rejected_evidence_chains"].values()), 0)
        self.assertNotIn(TARGET, snapshots)
        with self.assertRaisesRegex(ValueError, "coverage for train: 4/1222"):
            prepare_experiment("C", archive_path=path, reviewed_sha256=digest)

    def test_pinned_archive_refuses_mismatch_and_quarantined_issues(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self._replay({"title": self.history}, digest="0" * 64)
        with self.assertRaisesRegex(ValueError, "out-of-scope"):
            self._replay({"title": self.history}, key=min(HISTORICAL_KEYS))


class ExperimentTests(unittest.TestCase):
    def test_plan_is_unfitted_and_rejects_b_and_unverified_c(self):
        config, partitions, _, folds, _, _, _ = prepare_experiment("A")
        self.assertEqual(len(partitions["train"]), 1222)
        self.assertEqual(len(partitions["val"]), 251)
        self.assertEqual(len(folds), 5)
        pipeline = _model_pipeline(config, 42)
        self.assertFalse(hasattr(pipeline.named_steps["model"], "coef_"))
        first_train = _fit_inputs(folds[0][0])
        extracted = pipeline.named_steps["work_start_features"].transform(first_train)
        self.assertEqual(list(extracted.columns), config["numeric"])
        self.assertTrue(first_train.columns.isin(["issue_key", "prediction_at"]).all())
        with self.assertRaisesRegex(ValueError, "exploratory audit"):
            prepare_experiment("B", dataset=Path("/invalid"))
        with self.assertRaisesRegex(ValueError, "reviewed revision"):
            prepare_experiment("C", dataset=Path("/invalid"))
        with self.assertRaisesRegex(ValueError, "not been approved"):
            run_experiment()

    def test_no_fit_stub_evaluation_uses_only_fit_labels_for_baseline(self):
        config, _, _, folds, _, _, _ = prepare_experiment("A")
        train, score, _ = folds[0]
        model = Mock()
        model.predict.return_value = np.zeros(len(score))
        with patch("development_experiment._model_pipeline", return_value=model):
            _, median, results, _ = _evaluate_window(config, train, score, 42)
        fit_inputs, fit_targets = model.fit.call_args.args
        np.testing.assert_array_equal(fit_targets, train[TARGET].to_numpy())
        self.assertFalse(set(fit_inputs.issue_key) & set(score.issue_key))
        self.assertEqual(median, np.median(train[TARGET]))
        self.assertAlmostEqual(results["baseline_mae_days"], np.abs(score[TARGET] - median).mean())

    def test_authorized_entry_routes_records_without_real_estimator_fit(self):
        metric = {
            "mae_days": 1., "rmse_days": 2., "r2": 0.,
            "baseline_mae_days": 1., "baseline_rmse_days": 2., "baseline_r2": 0.,
            "mae_difference_days": 0., "mae_improvement_pct": 0.,
        }
        with tempfile.TemporaryDirectory() as tmp:
            with patch("development_experiment._evaluate_window", return_value=(None, 1., metric, metric)) as stub:
                first = run_experiment(approved=True, output=tmp)
                second = run_experiment(approved=True, output=tmp)
            self.assertEqual(stub.call_count, 12)
            self.assertNotEqual(first, second)
            config = json.loads((first / "configuration.json").read_text())
            self.assertEqual(config["feature_configuration"]["id"], "A")
            self.assertEqual(len(config["folds"]), 5)
            self.assertEqual(config["seed"], 42)
            self.assertTrue((first / "data_quality.json").is_file())
            metrics = json.loads((first / "metrics.json").read_text())
            self.assertEqual(set(metrics["metrics"]), {"train", "cv", "validation"})
            self.assertEqual(metrics["metrics"]["cv"]["summary"]["mae_days"]["mean"], 1.)

    def test_inference_uses_saved_pipeline_and_rejects_early_requests(self):
        pipeline = Mock()
        pipeline.predict.return_value = np.array([-3.0])
        bundle = {
            "pipeline": pipeline, "trained_before_utc": VALIDATION_START.isoformat(),
            "prediction_floor_days": 0,
        }
        requests = pd.DataFrame({"issue_key": ["OAK-1"], "actual_start_date": [VALIDATION_START]})
        np.testing.assert_array_equal(predict_work_start(bundle, requests), [0])
        self.assertIs(pipeline.predict.call_args.args[0], requests)
        with self.assertRaisesRegex(ValueError, "fitting cutoff"):
            predict_work_start(bundle, requests.assign(actual_start_date="2025-01-01T00:00:00Z"))

    def test_quality_audit_separates_snapshot_counts_and_verified_coverage(self):
        audit = audit_development()
        self.assertEqual(audit["A"]["Candidates"]["title_only"], None)
        self.assertEqual(audit["B"]["Candidates"]["title_only"], 669)
        self.assertEqual(audit["C"]["Candidates"]["rows"], 0)
        self.assertEqual(load_config("B")["final_test_eligible"], False)
        self.assertEqual(audit["A"]["Candidates"]["target"], audit["B"]["Candidates"]["target"])
        self.assertGreater(audit["A"]["Mature train"]["target"]["max"], 590)


if __name__ == "__main__":
    unittest.main()
