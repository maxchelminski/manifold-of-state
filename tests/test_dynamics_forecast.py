"""Unit tests for manifold dynamics, trajectory cones, ablations, and US backtest."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from manifold.dynamics import (
    estimate_twonn_dimension,
    forecast_trajectory_cones,
    kuznets_recovery,
    local_density_scores,
)
from manifold.forecast import (
    run_ablation_suite,
    run_leave_country_out,
    run_us_materialist_backtest,
)
from manifold.panel import load_state_panel
from manifold.sources import US_ELECTION_OUTCOMES
from manifold.types import FeatureSpec, Ok, StatePanel

ROOT = Path(__file__).resolve().parents[1]


def _make_panel(n_countries: int = 12, start_year: int = 1995, n_years: int = 24) -> StatePanel:
    rng = np.random.default_rng(7)
    countries: list[str] = []
    source_codes: list[str] = []
    years: list[int] = []
    regimes: list[float] = []
    vals: list[list[float]] = []
    for c_idx in range(n_countries):
        iso = f"C{c_idx:02d}"
        base = rng.normal(0.0, 1.0, size=4)
        for offset in range(n_years):
            y = start_year + offset
            countries.append(str(c_idx))
            source_codes.append(iso)
            years.append(y)
            state = base + 0.05 * offset + rng.normal(0.0, 0.2, size=4)
            reg = int(state[0] > 0.3) + int(state[1] > 0.5)
            regimes.append(float(min(3, max(0, reg))))
            vals.append(state.tolist())
    specs = (
        FeatureSpec("f0", "F0", "Exec", "syn", "u"),
        FeatureSpec("f1", "F1", "Exec", "syn", "u"),
        FeatureSpec("f2", "F2", "Civ", "syn", "u"),
        FeatureSpec("f3", "F3", "Civ", "syn", "u"),
    )
    return StatePanel(
        countries=tuple(countries),
        names=tuple(source_codes),
        regions=("R",) * len(countries),
        years=np.asarray(years, dtype=np.int64),
        regimes=np.asarray(regimes, dtype=np.float64),
        values=np.asarray(vals, dtype=np.float64),
        features=specs,
        historical_names=(None,) * len(countries),
        source_codes=tuple(source_codes),
    )


def _make_wb_and_ica(panel: StatePanel) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(11)
    wb_rows = [
        {
            "iso3": code,
            "year": int(yr),
            "gdp_pcap_ppp": float(np.exp(8.0 + 0.5 * val[0] + rng.normal(0.0, 0.1))),
            "gini": float(35.0 + 5.0 * val[1] + rng.normal(0.0, 1.0)),
        }
        for code, yr, val in zip(panel.source_codes, panel.years, panel.values, strict=True)
        if code is not None
    ]
    ica_rows = [
        {
            "iso3": code,
            "year": int(yr),
            "ica_0": float(val[2] + rng.normal(0.0, 0.1)),
            "ica_1": float(val[3] + rng.normal(0.0, 0.1)),
        }
        for code, yr, val in zip(panel.source_codes, panel.years, panel.values, strict=True)
        if code is not None
    ]
    return pd.DataFrame(wb_rows), pd.DataFrame(ica_rows)


class TestDynamicsForecast(unittest.TestCase):
    def test_twonn_dimension_2d_vs_5d_and_duplicates(self) -> None:
        rng = np.random.default_rng(42)
        plane_2d = rng.uniform(-1.0, 1.0, size=(300, 2))
        embed_2d = np.column_stack([plane_2d, np.zeros((300, 3))])
        with_dups = np.vstack([embed_2d, embed_2d[:20]])
        gauss_5d = rng.normal(0.0, 1.0, size=(400, 5))
        d2 = estimate_twonn_dimension(with_dups)
        d5 = estimate_twonn_dimension(gauss_5d)
        self.assertGreater(d2, 1.5)
        self.assertLess(d2, 2.6)
        self.assertGreater(d5, 3.8)
        self.assertLess(d5, 6.0)
        self.assertGreater(d5, d2 + 1.5)

    def test_local_density_scores_cluster_vs_outlier(self) -> None:
        rng = np.random.default_rng(3)
        cluster = rng.normal(0.0, 0.1, size=(25, 3))
        outlier = np.array([[10.0, 10.0, 10.0]], dtype=np.float64)
        pts = np.vstack([cluster, outlier])
        scores = local_density_scores(pts, k=5)
        self.assertEqual(scores.shape, (26,))
        self.assertTrue(np.isfinite(scores).all())
        self.assertGreater(float(scores[:25].mean()), float(scores[25]) * 5.0)

    def test_kuznets_recovery_cv_r2(self) -> None:
        rng = np.random.default_rng(19)
        n = 120
        feats = rng.normal(0.0, 1.0, size=(n, 4))
        log_gdp = 9.0 + 0.8 * feats[:, 0] - 0.5 * feats[:, 1] + rng.normal(0.0, 0.1, size=n)
        gini = (
            40.0
            + 2.0 * (log_gdp - 9.0)
            - 1.5 * (log_gdp - 9.0) ** 2
            + 3.0 * feats[:, 2]
            + rng.normal(0.0, 0.3, size=n)
        )
        df = pd.DataFrame(
            {
                "v2x_polyarchy": 0.5 + 0.2 * feats[:, 0] + rng.normal(0.0, 0.02, size=n),
                "gdp_pcap_ppp": np.exp(log_gdp),
                "gini": gini,
            }
        )
        report = kuznets_recovery(df, feats, label="synthetic")
        by_target = {s.target: s for s in report.scores}
        self.assertIn("v2x_polyarchy", by_target)
        self.assertIn("log_gdp_pcap", by_target)
        self.assertIn("gini_kuznets_residual", by_target)
        self.assertGreater(by_target["v2x_polyarchy"].r2_cv, 0.8)
        self.assertGreater(by_target["log_gdp_pcap"].r2_cv, 0.8)
        self.assertGreater(by_target["gini_kuznets_residual"].r2_cv, 0.7)

    def test_trajectory_cones_all_models_and_shapes(self) -> None:
        panel = _make_panel(n_countries=10, start_year=1995, n_years=22)
        coords = panel.values[:, :3]
        for model in ("random_walk", "var1", "ridge_vector_field"):
            ev = forecast_trajectory_cones(
                coords,
                panel.countries,
                panel.years,
                panel.regimes,
                model=model,
                horizons=(1, 2, 3),
                n_samples=50,
            )
            self.assertGreater(ev.n_origins, 0)
            self.assertEqual(len(ev.step_metrics), 3)
            self.assertGreater(ev.coverage_90, 0.65)
            self.assertGreater(len(ev.fans), 0)
            fan = ev.fans[0]
            self.assertEqual(fan.median_path.shape, (3, 3))
            self.assertEqual(fan.lower_50.shape, (3, 3))
            self.assertEqual(fan.upper_90.shape, (3, 3))
            self.assertEqual(fan.sample_paths.shape, (50, 3, 3))
            self.assertTrue(np.all(fan.upper_90 >= fan.lower_90))
            self.assertTrue(np.all(fan.upper_50 >= fan.lower_50))
            self.assertGreaterEqual(fan.divergence_width, 0.0)
            self.assertGreater(fan.local_density, 0.0)

    def test_ablation_suite_and_leave_country_out(self) -> None:
        panel = _make_panel(n_countries=14, start_year=1990, n_years=25)
        wb_df, ica_df = _make_wb_and_ica(panel)
        reports = run_ablation_suite(panel, wb_df, ica_df, horizon=3)
        self.assertEqual(len(reports), 4)
        for rep in reports:
            self.assertGreater(rep.n_origins, 0)
            self.assertGreater(len(rep.metrics), 0)
        lco = run_leave_country_out(panel, horizon=3, n_splits=4)
        self.assertGreater(lco.n_origins, 0)
        self.assertEqual(len(lco.metrics), 4)

    def test_us_materialist_backtest_synthetic(self) -> None:
        rng = np.random.default_rng(23)
        elections_df = pd.DataFrame(
            [
                {
                    "year": o.year,
                    "kind": o.kind,
                    "incumbent_party": o.incumbent_party,
                    "incumbent_lost": o.incumbent_lost,
                    "incumbent_vote_margin": o.incumbent_vote_margin,
                }
                for o in US_ELECTION_OUTCOMES
            ]
        )
        years = list(range(1972, 2027))
        margin_map = {o.year: o.incumbent_vote_margin for o in US_ELECTION_OUTCOMES}
        fred_rows = []
        for yr in years:
            sig = margin_map.get(yr, -2.0) / 10.0
            fred_rows.append(
                {
                    "year": yr,
                    "umcsent": 80.0 + 8.0 * sig + rng.normal(0.0, 3.0),
                    "duration_vs_headline_gap": -0.5 * sig + rng.normal(0.0, 0.3),
                    "prod_vs_wage_gap": -0.2 * sig + rng.normal(0.0, 0.1),
                    "cpi_yoy": 3.0 - 1.0 * sig + rng.normal(0.0, 0.5),
                    "gas_yoy": 2.0 - 2.0 * sig + rng.normal(0.0, 2.0),
                }
            )
        us_ica = pd.DataFrame(
            {
                "year": years,
                "us_ica_0": [float(rng.normal(0.0, 1.0)) for _ in years],
            }
        )
        report = run_us_materialist_backtest(pd.DataFrame(fred_rows), elections_df, us_ica)
        pred_years = {p.year for p in report.predictions}
        for key_year in (2008, 2016, 2020, 2024):
            self.assertIn(key_year, pred_years)
        self.assertTrue(report.used_ica)
        self.assertIsNotNone(report.upcoming_risk)
        assert report.upcoming_risk is not None
        self.assertEqual(report.upcoming_risk.year, 2026)

    def test_cached_vdem_panel_if_present(self) -> None:
        panel_path = ROOT / ".cache" / "panel.parquet"
        features_path = ROOT / ".cache" / "features.json"
        if not panel_path.exists() or not features_path.exists():
            self.skipTest("Cached V-Dem panel not present.")
        res = load_state_panel(panel_path, features_path)
        self.assertIsInstance(res, Ok)
        assert isinstance(res, Ok)
        panel = res.value
        wb_path = ROOT / ".cache" / "sources" / "worldbank.parquet"
        wb_df = pd.read_parquet(wb_path) if wb_path.exists() else None
        reports = run_ablation_suite(panel, wb_df, None, horizon=3)
        self.assertGreaterEqual(len(reports), 2)
        for rep in reports:
            self.assertGreater(rep.n_origins, 0)
        lco = run_leave_country_out(panel, horizon=3, n_splits=5)
        self.assertGreater(lco.n_origins, 0)


if __name__ == "__main__":
    unittest.main()
