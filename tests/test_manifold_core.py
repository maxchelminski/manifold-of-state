"""Strict unit tests for the refactored manifold core package."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from manifold.atlas import (
    compute_event_targets,
    compute_past_changes,
    compute_projection_diagnostics,
    project_states,
    run_frozen_forecast,
)
from manifold.panel import (
    fit_balanced_scaler,
    load_state_panel,
    scaler_coverage,
    transform_balanced,
)
from manifold.types import Err, FeatureSpec, Ok, StatePanel

ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_panel() -> StatePanel:
    countries: list[str] = []
    years: list[int] = []
    regimes: list[float] = []
    vals: list[list[float]] = []
    for c_idx in range(3):
        for y in range(2000, 2008):
            countries.append(f"C{c_idx}")
            years.append(y)
            regimes.append(float(1 if (c_idx == 0 and y >= 2005) else 0))
            vals.append([float(y - 2000 + c_idx), float(c_idx * 2), float(y % 3)])
    features = (
        FeatureSpec("f1", "F1", "A", "syn", "u"),
        FeatureSpec("f2", "F2", "A", "syn", "u"),
        FeatureSpec("f3", "F3", "B", "syn", "u"),
    )
    return StatePanel(
        countries=tuple(countries),
        names=tuple(countries),
        regions=("R",) * len(countries),
        years=np.asarray(years, dtype=np.int64),
        regimes=np.asarray(regimes, dtype=np.float64),
        values=np.asarray(vals, dtype=np.float64),
        features=features,
        historical_names=(None,) * len(countries),
        source_codes=(None,) * len(countries),
    )


class TestManifoldCore(unittest.TestCase):
    def test_balanced_scaler_domain_weights(self) -> None:
        panel = _make_synthetic_panel()
        scaler = fit_balanced_scaler(
            panel.values, panel.feature_groups, min_feature_cov=0.5, min_state_cov=0.5
        )
        self.assertEqual(scaler.group_counts, {"A": 2, "B": 1})
        self.assertAlmostEqual(float(scaler.weights[0]), 1.0 / np.sqrt(2.0), places=6)
        self.assertAlmostEqual(float(scaler.weights[2]), 1.0, places=6)
        transformed = transform_balanced(scaler, panel.values)
        self.assertEqual(transformed.shape, panel.values.shape)
        self.assertTrue(np.isfinite(transformed).all())
        cov = scaler_coverage(scaler, panel.values)
        self.assertTrue(np.allclose(cov, 1.0))

    def test_event_targets_require_complete_future_window(self) -> None:
        panel = _make_synthetic_panel()
        targets = compute_event_targets(panel, horizon=3)
        self.assertEqual(int(targets.years.max()), 2004)
        c0_mask = np.asarray([c == "C0" for c in targets.countries])
        c0_events = targets.events[c0_mask]
        self.assertEqual(c0_events.tolist(), [0, 0, 1, 1, 1])

    def test_past_changes_do_not_bridge_gaps(self) -> None:
        panel = _make_synthetic_panel()
        diffs, complete = compute_past_changes(panel, np.asarray([0, 1], dtype=np.int64), lag=3)
        self.assertFalse(bool(complete[0]))
        self.assertTrue(bool(complete[3]))
        self.assertAlmostEqual(float(diffs[3, 0]), 3.0, places=6)

    def test_pca_projection_and_diagnostics(self) -> None:
        panel = _make_synthetic_panel()
        coords, var = project_states(panel.values, "pca")
        self.assertEqual(coords.shape, (panel.n_rows, 3))
        self.assertIsNotNone(var)
        diag = compute_projection_diagnostics(panel.values, coords, max_sample=24, neighbors=5)
        self.assertIsNotNone(diag.trustworthiness)

    def test_load_missing_returns_err(self) -> None:
        res = load_state_panel(Path("nonexistent.parquet"), Path("nonexistent.json"))
        self.assertIsInstance(res, Err)

    def test_reproduces_frozen_vdem_baseline(self) -> None:
        panel_path = ROOT / ".cache" / "panel.parquet"
        features_path = ROOT / ".cache" / "features.json"
        if not panel_path.exists() or not features_path.exists():
            self.skipTest("Cached V-Dem panel not present.")
        res = load_state_panel(panel_path, features_path)
        self.assertIsInstance(res, Ok)
        assert isinstance(res, Ok)
        report = run_frozen_forecast(res.value, horizon=3)
        self.assertEqual(report.n_origins, 5761)
        self.assertEqual(report.n_events, 805)
        by_model = {m.model: m for m in report.metrics}
        self.assertAlmostEqual(by_model["regime_rate"].brier, 0.12034, places=4)
        self.assertAlmostEqual(by_model["state_logistic"].brier, 0.12536, places=4)
        self.assertAlmostEqual(by_model["trajectory_logistic"].brier, 0.12875, places=4)


if __name__ == "__main__":
    unittest.main()
