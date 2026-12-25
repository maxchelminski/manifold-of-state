"""Unit tests for multi-channel public data loaders and gap computations."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from manifold.sources import (
    US_ELECTION_OUTCOMES,
    _compute_fred_derived_gaps,
)


class TestSources(unittest.TestCase):
    def test_fred_derived_gaps_no_future_leakage(self) -> None:
        years = list(range(2000, 2010))
        df = pd.DataFrame(
            {
                "year": years,
                "cpi": [100.0 + i * 2.0 for i in range(10)],
                "gas_price": [1.5 + i * 0.2 for i in range(10)],
                "unrate": [5.0 + (i % 3) for i in range(10)],
                "uempmean": [15.0 + i * 2.0 for i in range(10)],
                "labor_productivity": [100.0 + i * 3.0 for i in range(10)],
                "real_weekly_earnings": [100.0 + i * 0.5 for i in range(10)],
            }
        )
        full = _compute_fred_derived_gaps(df)
        trunc = _compute_fred_derived_gaps(df[df["year"] <= 2005])
        # Expanding z-scores and YoY deltas up to 2005 must be identical with/without future rows.
        for col in ("cpi_yoy", "gas_yoy", "duration_vs_headline_gap", "prod_vs_wage_gap"):
            a = full.loc[full["year"] <= 2005, col].to_numpy(dtype=np.float64)
            b = trunc[col].to_numpy(dtype=np.float64)
            np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)

    def test_us_elections_table_integrity(self) -> None:
        years = [o.year for o in US_ELECTION_OUTCOMES]
        self.assertEqual(len(years), len(set(years)))
        self.assertEqual(min(years), 1972)
        self.assertGreaterEqual(max(years), 2024)
        for o in US_ELECTION_OUTCOMES:
            self.assertIn(o.incumbent_party, ("D", "R"))
            self.assertIn(o.incumbent_lost, (0, 1))
            self.assertIn(o.kind, ("presidential", "midterm"))


if __name__ == "__main__":
    unittest.main()
