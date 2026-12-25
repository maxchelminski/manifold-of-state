"""Unit tests for manifold.cultural_manifold (no GPU or network required)."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from manifold.cultural_manifold import (
    bootstrap_delta_r2,
    build_crisis_onset_labels,
    demean_by_year,
    discover_orthogonal_neurons,
    orthogonalize_matrix_against_quant,
    parse_hofstede_csv,
)


class TestCulturalManifold(unittest.TestCase):
    def test_parse_hofstede_csv_maps_sovereigns_and_skips_aggregates(self) -> None:
        sample = (
            "ctr;country;pdi;idv;mas;uai;ltowvs;ivr\n"
            "AFE;Africa East;64;27;41;52;32;40\n"
            "AUL;Australia;38;90;61;51;21;71\n"
            "GER;Germany;35;67;66;65;83;40\n"
            "ALB;Albania;#NULL!;#NULL!;#NULL!;#NULL!;61;15\n"
        )
        df = parse_hofstede_csv(sample)
        self.assertEqual(list(df["iso3"]), ["ALB", "AUS", "DEU"])
        self.assertTrue(pd.isna(df.loc[df["iso3"] == "ALB", "pdi"].iloc[0]))
        self.assertEqual(float(df.loc[df["iso3"] == "AUS", "idv"].iloc[0]), 90.0)
        self.assertEqual(float(df.loc[df["iso3"] == "DEU", "ltowvs"].iloc[0]), 83.0)

    def test_orthogonalize_removes_linear_quant_dependence(self) -> None:
        rng = np.random.default_rng(7)
        q = rng.normal(size=(200, 3))
        noise = rng.normal(size=(200, 2))
        x = np.column_stack([2.5 * q[:, 0] - 1.5 * q[:, 1] + 0.1 * noise[:, 0], noise[:, 1]])
        z = orthogonalize_matrix_against_quant(x, q)
        corr = abs(float(np.corrcoef(z[:, 0], q[:, 0])[0, 1]))
        self.assertLess(corr, 0.08)

    def test_discover_orthogonal_neurons_filters_entity_and_quant_neurons(self) -> None:
        rng = np.random.default_rng(42)
        n_ctry = 20
        n_yr = 20
        rows: list[dict[str, object]] = []
        for c in range(n_ctry):
            iso = f"C{c:02d}"
            for y in range(2000, 2000 + n_yr):
                state = float(np.sin((y + c * 1.7) / 2.2) + rng.normal(scale=0.15))
                vdem = float(rng.normal())
                gdp = float(rng.normal())
                rows.append(
                    {
                        "iso3": iso,
                        "year": y,
                        "vdem_pc1": vdem,
                        "vdem_pc2": 0.0,
                        "vdem_pc3": 0.0,
                        "vdem_pc4": 0.0,
                        "vdem_pc5": 0.0,
                        "vdem_pc6": 0.0,
                        "vdem_pc7": 0.0,
                        "vdem_pc8": 0.0,
                        "vdem_pc9": 0.0,
                        "vdem_pc10": 0.0,
                        "regime": 1.0,
                        "log_gdp_pcap": gdp,
                        "life_expectancy": 70.0,
                        "gini": 35.0,
                        "cpi": 3.0,
                        "ica_0000": 5.0 * vdem,  # should be residualized out / noisy
                        "ica_0001": 50.0 if c == 0 else 0.0,  # single-country entity artifact
                        "ica_0002": state,  # orthogonal persistent social formation
                        "text": "sample speech",
                    }
                )
        df = pd.DataFrame(rows)
        hof = pd.DataFrame(
            {
                "iso3": [f"C{c:02d}" for c in range(n_ctry)],
                "pdi": rng.uniform(20, 90, n_ctry),
                "idv": rng.uniform(20, 90, n_ctry),
                "mas": rng.uniform(20, 90, n_ctry),
                "uai": rng.uniform(20, 90, n_ctry),
                "ltowvs": rng.uniform(20, 90, n_ctry),
                "ivr": rng.uniform(20, 90, n_ctry),
            }
        )
        cands, _ = discover_orthogonal_neurons(
            df, ["ica_0000", "ica_0001", "ica_0002"], hof, max_top1_share=0.15, top_k=3
        )
        chosen = [c.neuron for c in cands]
        self.assertNotIn(1, chosen)
        self.assertIn(2, chosen)

    def test_bootstrap_delta_r2_positive_when_augmented_improves(self) -> None:
        rng = np.random.default_rng(1)
        y = rng.normal(size=100)
        base = np.zeros(100)
        aug = 0.8 * y + 0.2 * rng.normal(size=100)
        clusters = np.repeat(np.arange(10), 10)
        pt, lo, hi = bootstrap_delta_r2(y, base, aug, clusters, n_boot=200)
        self.assertGreater(pt, 0.5)
        self.assertGreater(lo, 0.4)
        self.assertGreater(hi, lo)

    def test_demean_by_year_removes_epoch_shift(self) -> None:
        years = np.array([1990, 1990, 2010, 2010], dtype=np.int64)
        vals = np.array([[10.0], [12.0], [100.0], [102.0]], dtype=np.float64)
        yd = demean_by_year(vals, years)
        np.testing.assert_allclose(yd[:, 0], [-1.0, 1.0, -1.0, 1.0], atol=1e-12)

    def test_build_crisis_onset_labels_excludes_ongoing_and_gaps(self) -> None:
        iso = np.array(["AAA"] * 6, dtype=np.str_)
        yrs = np.array([2000, 2001, 2002, 2003, 2004, 2006], dtype=np.int64)
        act = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0], dtype=np.float64)
        lbl = build_crisis_onset_labels(iso, yrs, act, horizon=2)
        self.assertEqual(lbl[0], 1.0)  # 2001=0, 2002=1
        self.assertEqual(lbl[1], 1.0)  # 2002=1, 2003=1
        self.assertTrue(np.isnan(lbl[2]))  # ongoing at 2002
        self.assertTrue(np.isnan(lbl[4]))  # gap before 2006


if __name__ == "__main__":
    unittest.main()
