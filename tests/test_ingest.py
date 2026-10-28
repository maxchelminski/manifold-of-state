"""Offline semantic checks for the audited source expansion; no downloads or APIs."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import pyreadr

from scripts import ingest


class RegistryTests(unittest.TestCase):
    def test_registry_has_separate_frozen_forecast_and_extended_sets(self):
        registry = ingest.load_reviewed_features()
        original = registry["original_expert_interval_ids"]
        additions = registry["extensions"]
        self.assertEqual(len(original), 225)
        self.assertEqual(hashlib.sha256("\n".join(original).encode()).hexdigest(), "5ae320e32622f4df49af6c7d88b5fcfd4183e0d753ec2278204f298ab3611042")
        self.assertEqual(len(additions), 33)
        self.assertFalse(set(original) & {item["id"] for item in additions})
        self.assertEqual({item["analysis_role"] for item in additions}, {"extended_measurement"})
        forbidden = {"v2x_regime", "v2regidnr", "v2regendtype", "v2exdeathos", "v2exdeathog", "v2ddyrall", "v2exfxtmhs", "v2expathhs"}
        self.assertFalse(forbidden & {item["id"] for item in additions})

    def test_duplicate_or_role_changed_registry_is_rejected(self):
        registry = ingest.load_reviewed_features()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "registry.json"
            bad = deepcopy(registry)
            bad["extensions"].append(deepcopy(bad["extensions"][0]))
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                ingest.load_reviewed_features(path)
            bad = deepcopy(registry)
            bad["extensions"][0]["analysis_role"] = "expert_interval"
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "frozen forecast"):
                ingest.load_reviewed_features(path)


@unittest.skipUnless((ingest.ROOT / ".cache/vdem.RData").exists() and (ingest.ROOT / ".cache/codebook.RData").exists(), "Pinned sources are not cached; tests never download them")
class CachedSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = ingest.load_reviewed_features()
        cls.codebook = pyreadr.read_r(str(ingest.ROOT / ".cache/codebook.RData"))["codebook"]
        raw = pyreadr.read_r(str(ingest.ROOT / ".cache/vdem.RData"))["vdem"]
        cls.frame = raw.loc[raw.year.between(1945, 2025)].copy()

    def registry_for(self, tag):
        return {"extensions": [deepcopy(next(item for item in self.registry["extensions"] if item["id"] == tag))]}

    def test_original_forecast_candidates_are_unchanged(self):
        selected, _ = ingest.select_features(self.codebook, self.frame)
        self.assertEqual(sorted(item["id"] for item in selected), self.registry["original_expert_interval_ids"])
        self.assertEqual({item["analysis_role"] for item in selected}, {"expert_interval"})

    def test_documented_special_codes_become_null_without_filling_gaps(self):
        frame = pd.DataFrame({"v2caprotac": [0., 1., 95., 97., 99., np.nan]})
        features, values = ingest.extended_features(self.codebook, frame, self.registry_for("v2caprotac"))
        self.assertEqual(values.v2caprotac.iloc[:2].tolist(), [0., 1.])
        self.assertTrue(values.v2caprotac.iloc[2:].isna().all())
        self.assertEqual(features[0]["source_codes_masked_to_null"], 3)
        self.assertEqual(frame.v2caprotac.iloc[2], 95.)

    def test_unknown_category_is_not_silently_treated_as_missing(self):
        frame = pd.DataFrame({"v2caprotac": [98.]})
        with self.assertRaisesRegex(ValueError, "Unexpected source category"):
            ingest.extended_features(self.codebook, frame, self.registry_for("v2caprotac"))

    def test_negative_model_estimates_remain_valid(self):
        frame = pd.DataFrame({"v2strenadm": [-2.4, 0., 1.5, np.nan]})
        _, values = ingest.extended_features(self.codebook, frame, self.registry_for("v2strenadm"))
        pd.testing.assert_series_equal(values.v2strenadm, frame.v2strenadm)

    def test_out_of_range_percentage_and_fractional_count_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "range"):
            ingest.extended_features(self.codebook, pd.DataFrame({"v2mefemjrn": [101.]}), self.registry_for("v2mefemjrn"))
        with self.assertRaisesRegex(ValueError, "Noninteger"):
            ingest.extended_features(self.codebook, pd.DataFrame({"v2ddyrci": [1.5]}), self.registry_for("v2ddyrci"))

    def test_real_additions_preserve_all_values_except_documented_codes(self):
        features, values = ingest.extended_features(self.codebook, self.frame, self.registry)
        self.assertEqual(values.shape, (13408, 33))
        for item in features:
            tag = item["id"]
            expected = self.frame[tag].copy()
            if tag == "v2caprotac":
                expected = expected.mask(expected.isin([95, 97, 99]))
                self.assertEqual(item["source_codes_masked_to_null"], 285)
            pd.testing.assert_series_equal(values[tag], expected)
        china = (self.frame.country_name == "China") & (self.frame.year == 2025)
        self.assertEqual(int(values.loc[china].notna().sum(axis=1).iloc[0]), 33)
        external = [item for item in features if item["measurement_kind"] == "external_estimate"]
        self.assertEqual(len(external), 3)
        self.assertTrue(all("projection" in item["observation_status"] for item in external))


if __name__ == "__main__":
    unittest.main()
