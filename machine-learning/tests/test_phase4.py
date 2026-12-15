import unittest

import pandas as pd

from feature_configuration import load_config
from development_experiment import prepare_experiment
from preprocessing import TARGET, chronological_folds, development_partitions, load_development
from subset_data import manifest_sha256, prepare_subset
from subset_evaluation import window_scores
from subset_experiment import feature_inputs, model_pipeline, run_comparison


class VerifiedSubsetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.partitions, cls.folds, _, cls.manifest, _, _ = prepare_subset()

    def test_pinned_subset_is_intersection_of_original_mature_folds(self):
        self.assertEqual(manifest_sha256(self.manifest), self.config["manifest_sha256"])
        tasks, _ = load_development()
        full, _ = development_partitions(tasks)
        self.assertEqual([len(self.partitions[key]) for key in ("train", "val")], [980, 205])
        eligible_train = self.partitions["train"].index
        for original, subset in zip(chronological_folds(full["train"], 5), self.folds, strict=True):
            fit, score, cutoff = subset
            self.assertEqual(cutoff, original[2])
            self.assertTrue(fit.index.equals(original[0].index.intersection(eligible_train)))
            self.assertTrue(score.index.equals(original[1].index.intersection(eligible_train)))
            self.assertTrue(fit["resolved_at"].lt(cutoff).all())
            self.assertTrue(score["prediction_at"].ge(cutoff).all())
        self.assertTrue(self.partitions["val"]["project_id"].str.startswith("apache_").all())

    def test_blank_is_accepted_only_with_description_evidence(self):
        rows = self.partitions["train"]
        blank = rows.loc[rows["Description"].isna()].head(1).copy()
        features = feature_inputs(blank, self.config)
        self.assertEqual(features["description_missing"].iat[0], 1)
        self.assertEqual(features["title_clean"].iat[0], features["combined_text"].iat[0])
        self.assertFalse({"issue_key", TARGET, "assignee_id"} & set(features.columns))
        blank["Description_evidence"] = pd.NA
        with self.assertRaisesRegex(ValueError, "Missing work-start provenance"):
            feature_inputs(blank, self.config)

    def test_existing_configuration_gate_and_runner_authorization(self):
        self.assertEqual(load_config("C")["role"], "eligible_if_verified")
        with self.assertRaisesRegex(ValueError, "separate, pinned Phase 4 runner"):
            prepare_experiment("C-Subset")
        with self.assertRaisesRegex(ValueError, "requires explicit approval"):
            run_comparison()

    def test_learned_text_and_category_transforms_exclude_scoring_values(self):
        config = {"numeric": ["length"], "categorical": ["category"]}
        pipeline = model_pipeline({"structured": True, "tfidf": "title_clean"}, config, dimension=384)
        fitting = pd.DataFrame({"length": [1, 3], "category": ["old", "old"], "title_clean": ["bug", "fix"]})
        scoring = pd.DataFrame({"length": [500], "category": ["new"], "title_clean": ["futuretoken"]})
        pipeline.fit(fitting, [1., 3.])
        transform = pipeline.named_steps["features"]
        self.assertNotIn("futuretoken", transform.named_transformers_["tfidf"].vocabulary_)
        self.assertEqual(transform.named_transformers_["categories"].categories_[0].tolist(), ["old"])
        self.assertEqual(transform.named_transformers_["numeric"].mean_[0], 2)
        self.assertEqual(len(pipeline.predict(scoring)), 1)

    def test_metrics_compare_only_identically_ordered_rows(self):
        actual = pd.Series([1., 3.], index=[12, 43])
        predictions = pd.DataFrame({"E0": [1., 1.], "E1": [2., 2.], "E2": [1., 3.]}, index=actual.index)
        self.assertEqual(window_scores(actual, predictions)["E2"]["gain_vs_e0_days"], 1.)
        with self.assertRaisesRegex(ValueError, "identical ordered"):
            window_scores(actual, predictions.iloc[::-1])


if __name__ == "__main__":
    unittest.main()
