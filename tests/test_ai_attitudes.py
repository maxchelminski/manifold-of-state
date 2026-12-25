"""Unit tests for manifold.ai_attitudes (no network required)."""

from __future__ import annotations

import unittest

import pandas as pd

from manifold.ai_attitudes import summarize_wrp_item


class TestAiAttitudes(unittest.TestCase):
    def test_summarize_wrp_item_weights_and_excludes_dk(self) -> None:
        df = pd.DataFrame(
            {
                "COUNTRY_ISO3": ["AAA", "AAA", "AAA", "AAA", "BBB"],
                "WGT": [2.0, 1.0, 1.0, 5.0, 1.0],
                "L4C": [1, 2, 3, 98, 2],  # 98 = DK excluded
            }
        )
        out = summarize_wrp_item(df, "L4C", "ai19")
        aaa = out[out["iso3"] == "AAA"].iloc[0]
        # Valid weight = 2+1+1 = 4 -> help=50%, harm=25%, net=+25%, ratio=66.667%
        self.assertAlmostEqual(float(aaa["ai19_help"]), 50.0, places=2)
        self.assertAlmostEqual(float(aaa["ai19_harm"]), 25.0, places=2)
        self.assertAlmostEqual(float(aaa["ai19_net"]), 25.0, places=2)
        self.assertAlmostEqual(float(aaa["ai19_ratio"]), 66.667, places=2)
        bbb = out[out["iso3"] == "BBB"].iloc[0]
        self.assertAlmostEqual(float(bbb["ai19_net"]), -100.0, places=2)


if __name__ == "__main__":
    unittest.main()
