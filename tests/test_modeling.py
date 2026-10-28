"""Scientific invariants that catch leakage and misleading geometry."""

import importlib.util
from contextlib import redirect_stdout
import io
from pathlib import Path
import unittest
from unittest.mock import patch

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
    @staticmethod
    def atlas_fixture():
        panel = pd.DataFrame({"country": ["China", "Other", "Third"] * 2,
                              "name": ["China", "Other", "Third"] * 2,
                              "region": ["Example"] * 6,
                              "year": [2000] * 3 + [2001] * 3, "regime": [0, 1, 2, 0, 1, 2],
                              "a": [1., 2., 3., 4., 5., 6.],
                              "b": [np.nan, np.nan, 5., 6., 7., 8.],
                              "c": [np.nan, np.nan, np.nan, 9., 10., 11.]})
        features = [{"id": name, "label": name, "group": "Example", "analysis_role": "expert_interval"}
                    for name in ("a", "b", "c")]
        return panel, features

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

    def test_active_year_coverage_is_descriptive_and_keeps_full_missingness(self):
        panel, _ = self.atlas_fixture()
        values = panel[["a", "b", "c"]].to_numpy()
        saved = values.copy()
        records = modeling.coverage_records(panel, values)
        first = records[0]
        self.assertEqual(first["observed_features"], 1)
        self.assertEqual(first["feature_count"], 3)
        self.assertEqual(first["imputed_features"], 2)
        self.assertAlmostEqual(first["coverage"], 1 / 3, places=6)
        self.assertEqual(first["source_active_features"], 2)
        self.assertEqual(first["observed_active_features"], 1)
        self.assertEqual(first["active_coverage"], .5)
        self.assertEqual(records[3]["source_active_features"], 3)
        # The all-empty source year is explicitly undefined, never 100% coverage.
        empty = modeling.coverage_records(panel.iloc[:3], np.full((3, 3), np.nan))
        self.assertIsNone(empty[0]["active_coverage"])
        self.assertEqual(empty[0]["source_active_features"], 0)
        np.testing.assert_allclose(values, saved, equal_nan=True)

    def test_atlas_eligibility_is_uniform_and_uses_full_feature_denominator(self):
        panel, features = self.atlas_fixture()
        with patch.object(modeling, "forecast_experiment", return_value={}) as forecast, redirect_stdout(io.StringIO()):
            atlas = modeling.build_atlas(panel, features, [], include_umap=False)
        self.assertEqual(atlas["meta"]["minimum_feature_coverage"], .3)
        self.assertEqual(atlas["meta"]["minimum_state_coverage"], .5)
        self.assertEqual(atlas["meta"]["feature_count"], 3)
        self.assertEqual(atlas["meta"]["observation_count"], 4)
        excluded = {(r["country"], r["year"]): r for r in atlas["excluded_observations"]}
        self.assertEqual(set(excluded), {("China", 2000), ("Other", 2000)})
        # Both have active_coverage=.5, but full coverage=1/3: no country-specific
        # exemptions and no substitution of the more flattering denominator.
        for record in excluded.values():
            self.assertEqual(record["minimum_coverage"], .5)
            self.assertEqual(record["active_coverage"], .5)
            self.assertEqual(record["imputed_features"], 2)
            self.assertIn("Partial coverage", record["reason"])
        third = next(r for r in atlas["observations"] if r["country"] == "Third" and r["year"] == 2000)
        self.assertEqual(third["values"], [3., 5., None])
        self.assertEqual((third["observed_features"], third["feature_count"], third["imputed_features"]), (2, 3, 1))
        self.assertEqual(third["active_coverage"], 1.)
        forecast.assert_called_once()
        self.assertEqual(modeling.BalancedStateTransformer(["Example"]).min_feature_coverage, .7)
        self.assertEqual(modeling.BalancedStateTransformer(["Example"]).min_state_coverage, .7)

    def test_atlas_threshold_overrides_are_exported_and_do_not_change_forecast_defaults(self):
        panel, features = self.atlas_fixture()
        with patch.object(modeling, "forecast_experiment", return_value={}), redirect_stdout(io.StringIO()):
            strict = modeling.build_atlas(panel, features, [], include_umap=False,
                                          min_feature_coverage=.3, min_state_coverage=.8)
            core = modeling.build_atlas(panel, features, [], include_umap=False,
                                        min_feature_coverage=.7, min_state_coverage=.5)
        self.assertEqual(strict["meta"]["observation_count"], 3)
        self.assertEqual(strict["meta"]["minimum_state_coverage"], .8)
        self.assertTrue(all(r["minimum_coverage"] == .8 for r in strict["excluded_observations"]))
        self.assertEqual(core["meta"]["feature_count"], 1)
        self.assertEqual(core["meta"]["observation_count"], 6)
        self.assertEqual(core["meta"]["minimum_feature_coverage"], .7)
        self.assertEqual((modeling.MIN_FEATURE_COVERAGE, modeling.MIN_STATE_COVERAGE), (.7, .7))
        for bad in (0, -.1, 1.1, np.nan, np.inf):
            with self.subTest(threshold=bad):
                with self.assertRaises(ValueError):
                    modeling.build_atlas(panel, features, [], include_umap=False, min_state_coverage=bad)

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
    def test_forecast_ignores_reviewed_extensions_and_preserves_original_policy(self):
        original = {"id": "observed", "group": "Original", "analysis_role": "expert_interval"}
        legacy = {"id": "legacy", "group": "Original"}
        extension = {"id": "extension_not_in_panel", "group": "Extended", "analysis_role": "extended_measurement"}
        unknown = {"id": "unreviewed", "group": "Other", "analysis_role": "unknown"}
        self.assertEqual(modeling.forecast_feature_candidates([extension, original, legacy, unknown]), [original, legacy])
        panel = pd.DataFrame({"country": ["A"] * 4, "year": range(2000, 2004),
                              "regime": [0, 0, 1, 1], "observed": [1., 2., 3., 4.]})
        # The absent extension column would raise if it reached feature selection
        # or past-change construction, even though this fixture cannot fit a fold.
        result = modeling.forecast_experiment(panel, [original, extension])
        self.assertEqual(result["model"]["candidate_feature_count"], 1)
        self.assertEqual(result["model"]["minimum_feature_coverage"], .7)
        self.assertEqual(result["model"]["minimum_state_coverage"], .7)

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
