"""Scientific invariants that catch leakage and misleading geometry."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd


MODULE = Path(__file__).resolve().parents[1] / "scripts/build_atlas.py"
SPEC = importlib.util.spec_from_file_location("build_atlas", MODULE)
modeling = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(modeling)


class EventTargetTests(unittest.TestCase):
    def test_change_and_reversal_counts_but_incomplete_positive_is_excluded(self):
        panel = pd.DataFrame({"country": ["A"] * 4 + ["B"] * 3 + ["C"] * 4,
                              "year": [2000, 2001, 2002, 2003, 2000, 2001, 2003, 2000, 2001, 2002, 2003],
                              "regime": [2, 1, 2, 2, 2, 1, 1, 2, 2, 2, 2]})
        targets = modeling.event_targets(panel)
        self.assertEqual(targets["country"].tolist(), ["A", "C"])
        self.assertEqual(targets["event"].tolist(), [1, 0])
        self.assertEqual(targets["outcome_end"].tolist(), [2003, 2003])

    def test_missing_regime_is_not_assumed_stability(self):
        panel = pd.DataFrame({"country": ["A"] * 5, "year": range(2000, 2005), "regime": [2, 2, None, 2, 2]})
        self.assertTrue(modeling.event_targets(panel).empty)

    def test_duplicate_years_fail_instead_of_overwriting(self):
        panel = pd.DataFrame({"country": ["A", "A"], "year": [2000, 2000], "regime": [1, 2]})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            modeling.event_targets(panel)

    def test_calendar_split_matures_labels_for_every_country(self):
        targets = pd.DataFrame({"country": ["A", "B", "A", "B", "A", "B"],
                                "year": [1997, 1997, 1998, 1998, 2001, 2001],
                                "outcome_end": [2000, 2000, 2001, 2001, 2004, 2004]})
        train, test = modeling.calendar_masks(targets, 2000, 2001, 2005)
        np.testing.assert_array_equal(train, [True, True, False, False, False, False])
        np.testing.assert_array_equal(test, [False, False, False, False, True, True])
        self.assertTrue((targets.loc[train, "outcome_end"] <= 2000).all())
        with self.assertRaises(ValueError):
            modeling.calendar_masks(targets, 2000, 2000, 2005)

    def test_past_features_use_only_unbroken_history_and_ignore_future_outcomes(self):
        panel = pd.DataFrame({"country": ["A"] * 5 + ["B"] * 3,
                              "year": [2000, 2001, 2002, 2003, 2004, 2000, 2001, 2003],
                              "regime": [1, 1, 1, 1, 2, 1, 1, 2],
                              "feature": [2., 3., 5., 8., 500., 2., 3., 8.]})
        changes, complete = modeling.past_changes(panel, ["feature"])
        self.assertEqual(changes[3, 0], 6.0)
        self.assertTrue(complete[3])
        self.assertFalse(complete[-1])
        self.assertTrue(np.isnan(changes[-1, 0]))
        altered = panel.copy()
        altered.loc[4, ["regime", "feature"]] = [0, -999.]
        altered_changes, _ = modeling.past_changes(altered, ["feature"])
        self.assertEqual(altered_changes[3, 0], changes[3, 0])

    def test_past_change_missing_endpoint_stays_missing(self):
        panel = pd.DataFrame({"country": ["A"] * 4, "year": range(2000, 2004), "feature": [np.nan, 2., 3., 4.]})
        changes, complete = modeling.past_changes(panel, ["feature"])
        self.assertTrue(complete[-1])
        self.assertTrue(np.isnan(changes[-1, 0]))


class RepresentationTests(unittest.TestCase):
    def test_domain_size_does_not_increase_aggregate_variance_weight(self):
        # Four duplicated measures in one domain must have the same total
        # squared influence as one identical measure in a different domain.
        values = np.tile(np.arange(5, dtype=float)[:, None], (1, 5))
        transformer = modeling.BalancedStateTransformer(["A", "B", "B", "B", "B"]).fit(values)
        transformed = transformer.transform(values)
        np.testing.assert_allclose(transformed[:, 0] ** 2, (transformed[:, 1:] ** 2).sum(axis=1))

    def test_future_outliers_and_newly_available_features_do_not_change_training_fit(self):
        training = np.array([[1., np.nan, 7.], [2., np.nan, 7.], [3., 5., 7.], [4., np.nan, 7.]])
        transformer = modeling.BalancedStateTransformer(["A", "B", "C"]).fit(training)
        np.testing.assert_array_equal(transformer.keep_, [True, False, False])
        initial_means = transformer.means_.copy()
        initial_scales = transformer.scales_.copy()
        observed = transformer.transform(np.array([[1e9, 20., 500.]]))
        np.testing.assert_array_equal(transformer.means_, initial_means)
        np.testing.assert_array_equal(transformer.scales_, initial_scales)
        self.assertEqual(observed.shape, (1, 1))
        self.assertGreater(observed[0, 0], 1e6)

    def test_imputation_does_not_mutate_source_and_coverage_stays_honest(self):
        training = np.array([[1., 3., 5.], [2., 4., 6.], [3., 5., 7.], [4., 6., np.nan]])
        saved = training.copy()
        transformer = modeling.BalancedStateTransformer(["A", "A", "B"]).fit(training)
        self.assertTrue(np.isfinite(transformer.transform(training)).all())
        self.assertTrue(np.isnan(transformer.standardize(training, preserve_missing=True)[-1, -1]))
        self.assertAlmostEqual(transformer.coverage(training)[-1], 2 / 3)
        np.testing.assert_allclose(training, saved, equal_nan=True)

    def test_neighbor_search_uses_all_dimensions_and_only_same_year(self):
        # A and B would coincide in an x/y/z rendering; D is A's actual nearest
        # state when the fourth measured coordinate is included. C is another year.
        panel = pd.DataFrame({"country": ["A", "B", "C", "D"], "year": [2000, 2000, 2001, 2000]})
        values = np.array([[0., 0., 0., 0.], [0., 0., 0., 100.], [0., 0., 0., 0.], [1., 0., 0., 0.]])
        neighbors = modeling.same_year_neighbors(panel, values, count=1)
        self.assertEqual(neighbors[0], [{"country": "D", "distance": 1.0}])
        self.assertEqual(neighbors[2], [])

    def test_excluded_source_record_is_distinguishable_from_missing_year(self):
        panel = pd.DataFrame({"country": ["A", "A"], "name": ["Example", "Example"], "year": [2000, 2001]})
        values = np.array([[1., 2., 3.], [1., np.nan, np.nan]])
        records = modeling.exclusion_records(panel, values, np.array([1., 1 / 3]), ["A", "B", "B"])
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["year"], 2001)
        self.assertEqual(records[0]["observed_features"], 1)
        self.assertEqual(records[0]["group_coverage"], {"A": 1., "B": 0.})
        self.assertEqual(records[0]["minimum_coverage"], 0.7)

    def test_projection_diagnostics_detect_destroyed_geometry(self):
        rng = np.random.default_rng(12)
        values = rng.normal(size=(150, 3))
        exact = modeling.projection_diagnostics(values, values, neighbors=5)
        scrambled = modeling.projection_diagnostics(values, rng.permutation(values), neighbors=5)
        self.assertAlmostEqual(exact["trustworthiness"], 1.0)
        self.assertAlmostEqual(exact["neighbor_overlap"], 1.0)
        self.assertLess(scrambled["neighbor_overlap"], 0.15)
        self.assertLess(scrambled["trustworthiness"], 0.7)


class ForecastMetricTests(unittest.TestCase):
    def test_no_change_baseline_exposes_event_prevalence_loss(self):
        metrics = modeling.probability_metrics([0, 0, 0, 1], [0, 0, 0, 0])
        self.assertEqual(metrics["brier"], 0.25)
        self.assertEqual(metrics["average_precision"], 0.25)
        self.assertEqual(metrics["roc_auc"], 0.5)

    def test_regime_baseline_uses_training_evidence_and_handles_unseen_category(self):
        probabilities, rates = modeling.regime_probabilities([0, 0, 1, 1], [0, 0, 1, 1], [0, 1, 3])
        self.assertLess(probabilities[0], probabilities[1])
        self.assertAlmostEqual(probabilities[2], 0.5)
        self.assertEqual(set(rates), {0, 1, 2, 3})

    def test_single_class_ranking_metrics_are_explicitly_unavailable(self):
        metrics = modeling.probability_metrics([0, 0], [0.1, 0.2])
        self.assertIsNone(metrics["average_precision"])
        self.assertIsNone(metrics["roc_auc"])


if __name__ == "__main__":
    unittest.main()
