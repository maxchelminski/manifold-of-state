"""Unit tests for manifold.domestic_dynamics (no GPU or network required)."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from manifold.domestic_dynamics import build_cb_fe_panel


class TestDomesticDynamics(unittest.TestCase):
    def test_build_cb_fe_panel_creates_fe_and_shifts(self) -> None:
        rng = np.random.default_rng(3)
        rows: list[dict[str, object]] = []
        for iso in ("AAA", "BBB", "CCC"):
            for yr in range(2005, 2012):
                rec: dict[str, object] = {"iso3": iso, "year": yr}
                for j in range(5):
                    rec[f"ica_{j:04d}"] = float(rng.normal())
                rows.append(rec)
        cb = pd.DataFrame(rows)
        qrows = [
            {
                "iso3": iso,
                "year": yr,
                "cpi": float(rng.uniform(1, 5)),
                "log_gdp_pcap": float(rng.uniform(8, 11)),
                "vdem_pc1": float(rng.normal()),
            }
            for iso in ("AAA", "BBB", "CCC")
            for yr in range(2005, 2012)
        ]
        fe = build_cb_fe_panel(cb, pd.DataFrame(qrows))
        self.assertIn("cb_pc1_fe_dfut_1", fe.columns)
        self.assertIn("cpi_fe_d1_back", fe.columns)
        self.assertIn("cb_vel_fe", fe.columns)
        self.assertEqual(len(fe), 21)


if __name__ == "__main__":
    unittest.main()
