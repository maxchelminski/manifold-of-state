"""Unit tests for classical baselines, independent outcomes, and bootstrap helpers."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from manifold.benchmarks import (
    UNGD_ISO3_TO_NAME,
    cluster_bootstrap_auc,
    cluster_bootstrap_delta_auc,
    cluster_bootstrap_delta_brier,
    cluster_bootstrap_delta_r2,
    compute_conflict_onset_targets,
    compute_domain_speeds,
    compute_macro_crisis_targets,
    compute_scalar_speed,
    demean_two_way,
    join_ungd_ica_corpus,
)
from manifold.panel import fit_balanced_scaler
from manifold.types import Ok


class BootstrapTests(unittest.TestCase):
    """Verify country-clustered bootstrap sign conventions and determinism."""

    def test_delta_brier_and_auc_signs(self) -> None:
        events = np.array([0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
        countries = ("A", "A", "A", "A", "B", "B", "B", "B", "C", "C", "C", "C")
        p_weak = np.array([0.45, 0.50, 0.48, 0.52, 0.50, 0.49, 0.51, 0.50, 0.46, 0.52, 0.49, 0.51])
        p_good = np.array([0.10, 0.15, 0.85, 0.90, 0.20, 0.80, 0.10, 0.90, 0.15, 0.85, 0.20, 0.80])

        db_zero = cluster_bootstrap_delta_brier(events, p_good, p_good, countries, n_boot=100)
        self.assertAlmostEqual(db_zero.estimate, 0.0, places=12)

        db_gain = cluster_bootstrap_delta_brier(events, p_weak, p_good, countries, n_boot=200)
        self.assertGreater(db_gain.estimate, 0.10)
        self.assertGreater(db_gain.ci_low, 0.0)

        da_gain = cluster_bootstrap_delta_auc(events, p_weak, p_good, countries, n_boot=200)
        self.assertGreater(da_gain.estimate, 0.0)

        auc_good = cluster_bootstrap_auc(events, p_good, countries, n_boot=200)
        self.assertAlmostEqual(auc_good.estimate, 1.0, places=12)

    def test_delta_r2_sign(self) -> None:
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
        ref = np.full_like(y, np.mean(y))
        cand = y + np.array([0.1, -0.1, 0.1, -0.1, 0.1, -0.1], dtype=np.float64)
        countries = ("A", "A", "B", "B", "C", "C")
        ci = cluster_bootstrap_delta_r2(y, ref, cand, countries, n_boot=100)
        self.assertGreater(ci.estimate, 0.95)
        self.assertGreater(ci.ci_low, 0.90)


class TransformTests(unittest.TestCase):
    """Verify two-way demeaning and rotationally invariant speed calculations."""

    def test_demean_two_way_removes_additive_effects(self) -> None:
        countries = ["A", "A", "A", "B", "B", "B", "C", "C", "C"]
        years = np.array([2000, 2001, 2002, 2000, 2001, 2002, 2000, 2001, 2002], dtype=np.int64)
        c_eff = np.array([1.0, 1.0, 1.0, 4.0, 4.0, 4.0, -2.0, -2.0, -2.0], dtype=np.float64)
        y_eff = np.array([10.0, 20.0, 30.0, 10.0, 20.0, 30.0, 10.0, 20.0, 30.0], dtype=np.float64)
        resid = demean_two_way(c_eff + y_eff, countries, years)
        self.assertLess(float(np.max(np.abs(resid))), 1e-10)

    def test_scalar_and_domain_speeds_are_sign_invariant(self) -> None:
        rng = np.random.default_rng(7)
        vals = rng.normal(size=(20, 4))
        groups = ("D1", "D1", "D2", "D2")
        scaler = fit_balanced_scaler(vals, groups, min_feature_cov=0.5, min_state_cov=0.5)
        pos_chg = np.array([[1.0, -0.5, 0.2, 0.8], [0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        neg_chg = -pos_chg
        sp_pos = compute_scalar_speed(pos_chg, scaler)
        sp_neg = compute_scalar_speed(neg_chg, scaler)
        np.testing.assert_allclose(sp_pos, sp_neg, atol=1e-12)
        self.assertAlmostEqual(float(sp_pos[1]), 0.0, places=12)
        dom_p, names, counts = compute_domain_speeds(pos_chg, groups, scaler)
        dom_n, _, _ = compute_domain_speeds(neg_chg, groups, scaler)
        self.assertEqual(names, ("D1", "D2"))
        self.assertEqual(counts, (2, 2))
        np.testing.assert_allclose(dom_p, dom_n, atol=1e-12)


class TargetTests(unittest.TestCase):
    """Verify strict non-circular macro crisis and conflict onset definitions."""

    def test_macro_crisis_no_gap_bridging_and_onset_only(self) -> None:
        rows = [
            {"iso3": "AAA", "year": 2000, "gdp_pcap_ppp": 100.0, "cpi_inflation": 5.0},
            {"iso3": "AAA", "year": 2001, "gdp_pcap_ppp": 102.0, "cpi_inflation": 10.0},
            {"iso3": "AAA", "year": 2002, "gdp_pcap_ppp": 95.0, "cpi_inflation": 25.0},
            {"iso3": "AAA", "year": 2003, "gdp_pcap_ppp": 96.0, "cpi_inflation": 30.0},
            # Gap in 2001 for BBB should invalidate 2000 window
            {"iso3": "BBB", "year": 2000, "gdp_pcap_ppp": 100.0, "cpi_inflation": 22.0},
            {"iso3": "BBB", "year": 2002, "gdp_pcap_ppp": 80.0, "cpi_inflation": 40.0},
            {"iso3": "BBB", "year": 2003, "gdp_pcap_ppp": 80.0, "cpi_inflation": 40.0},
        ]
        out = compute_macro_crisis_targets(pd.DataFrame(rows), horizon=3)
        a2000 = out.loc[(out["iso3"] == "AAA") & (out["year"] == 2000)].iloc[0]
        self.assertEqual(int(a2000["gdp_crash_3y"]), 1)
        self.assertEqual(int(a2000["infl_onset_3y"]), 1)
        a2002 = out.loc[(out["iso3"] == "AAA") & (out["year"] == 2002)].iloc[0]
        self.assertTrue(pd.isna(a2002["infl_onset_3y"]))
        b2000 = out.loc[(out["iso3"] == "BBB") & (out["year"] == 2000)].iloc[0]
        self.assertTrue(pd.isna(b2000["gdp_crash_3y"]))
        self.assertTrue(pd.isna(b2000["infl_onset_3y"]))

    def test_conflict_onset_excludes_ongoing_and_incomplete(self) -> None:
        df = pd.DataFrame(
            [
                {"iso3": "XXX", "year": 1990, "conflict": 0},
                {"iso3": "XXX", "year": 1991, "conflict": 0},
                {"iso3": "XXX", "year": 1992, "conflict": 1},
                {"iso3": "XXX", "year": 1993, "conflict": 1},
                {"iso3": "XXX", "year": 1994, "conflict": 0},
                {"iso3": "XXX", "year": 1995, "conflict": 0},
            ]
        )
        out = compute_conflict_onset_targets(df, horizon=3, col="conflict")
        self.assertEqual(sorted(out["year"].tolist()), [1990, 1991])
        self.assertEqual(out.loc[out["year"] == 1990, "onset"].iloc[0], 1)
        self.assertEqual(out.loc[out["year"] == 1991, "onset"].iloc[0], 1)

    def test_ungd_mapping_covers_cached_cohort(self) -> None:
        root = Path(__file__).resolve().parent.parent
        ica_p = root / ".cache" / "ica" / "country_year_ica.parquet"
        ungd_p = root / ".cache" / "sources" / "ungd.parquet"
        if not (ica_p.exists() and ungd_p.exists()):
            self.skipTest("Cached ICA/UNGD files not present.")
        res = join_ungd_ica_corpus(ica_p, ungd_p)
        self.assertIsInstance(res, Ok)
        assert isinstance(res, Ok)
        _, stats = res.value
        self.assertGreaterEqual(len(UNGD_ISO3_TO_NAME), 62)
        self.assertEqual(stats.ica_ungd_rows, 900)
        self.assertEqual(stats.matched_rows, 900)
        self.assertAlmostEqual(stats.match_rate, 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
