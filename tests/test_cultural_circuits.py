"""Unit tests for manifold.cultural_circuits (no GPU or network required)."""

from __future__ import annotations

import unittest

import numpy as np

from manifold.cultural_circuits import (
    SpeechCircuitBundle,
    _rank_top_neurons,
    _strict_fold_circuit_matrices,
    parse_owid_grapher_country_means,
    parse_owid_legacy_country_means,
)


class TestCulturalCircuits(unittest.TestCase):
    def test_parse_owid_grapher_country_means_and_log1p(self) -> None:
        sample = (
            "entity,code,year,rate\n"
            "Alpha,AAA,2000,0.0\n"
            "Alpha,AAA,2001,2.0\n"
            "World,OWID_WRL,2000,9.0\n"
            "Beta,BBB,2000,3.0\n"
        )
        df = parse_owid_grapher_country_means(sample, "rate", "log_rate", log1p_transform=True)
        self.assertEqual(list(df["iso3"]), ["AAA", "BBB"])
        expected_aaa = 0.5 * (np.log1p(0.0) + np.log1p(2.0))
        self.assertAlmostEqual(float(df.loc[df["iso3"] == "AAA", "log_rate"].iloc[0]), expected_aaa)

    def test_parse_owid_legacy_country_means_maps_aliases(self) -> None:
        sample = (
            "Entity,Year,Share of people who agree vaccines are safe\n"
            "Russia,2018,50\n"
            "Russia,2019,70\n"
            "UnknownLand,2018,90\n"
        )
        df = parse_owid_legacy_country_means(
            sample,
            "Share of people who agree vaccines are safe",
            "wellcome_vaccines_safe",
            {"russia": "RUS"},
        )
        self.assertEqual(list(df["iso3"]), ["RUS"])
        self.assertAlmostEqual(float(df["wellcome_vaccines_safe"].iloc[0]), 60.0)

    def test_rank_top_neurons_recovers_correlated_set(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.normal(size=(80, 10))
        y = 2.0 * x[:, 3] - 1.8 * x[:, 7] + 0.1 * rng.normal(size=80)
        order = _rank_top_neurons(x, y)
        self.assertEqual(set(order[:2].tolist()), {3, 7})

    def test_strict_fold_transform_ignores_test_countries(self) -> None:
        rng = np.random.default_rng(11)
        isos = np.array(["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH", "ZZZ"] * 4)
        years = np.tile(np.array([2000, 2001, 2002, 2003], dtype=np.int64), 9)
        x_raw = rng.normal(size=(len(isos), 6))
        x_q = rng.normal(size=(len(isos), 2))
        b1 = SpeechCircuitBundle(x_raw=x_raw.copy(), x_q=x_q.copy(), years=years, iso3=isos)
        x_raw_mod = x_raw.copy()
        x_q_mod = x_q.copy()
        te_mask = isos == "ZZZ"
        x_raw_mod[te_mask] += 500.0
        x_q_mod[te_mask] -= 250.0
        b2 = SpeechCircuitBundle(x_raw=x_raw_mod, x_q=x_q_mod, years=years, iso3=isos)
        tr_isos = np.array(["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH"])
        te_isos = np.array(["ZZZ"])
        tr1, _, el1 = _strict_fold_circuit_matrices(b1, tr_isos, te_isos)
        tr2, _, el2 = _strict_fold_circuit_matrices(b2, tr_isos, te_isos)
        self.assertEqual(el1, el2)
        np.testing.assert_allclose(tr1, tr2, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
