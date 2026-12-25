"""Unit tests for manifold.ai_attitudes_2026 (no network required)."""

from __future__ import annotations

import unittest

from manifold.ai_attitudes_2026 import build_ai_2026_frame


class TestAiAttitudes2026(unittest.TestCase):
    def test_build_ai_2026_frame_integrity(self) -> None:
        df = build_ai_2026_frame()
        self.assertEqual(len(df), 30)
        self.assertEqual(df["iso3"].nunique(), 30)
        chn = df[df["iso3"] == "CHN"].iloc[0]
        usa = df[df["iso3"] == "USA"].iloc[0]
        self.assertEqual(float(chn["ai_net_excited_2025"]), 49.0)
        self.assertEqual(float(usa["ai_net_excited_2025"]), -26.0)
        self.assertGreater(float(chn["ai_net_excited_2025"]), float(usa["ai_net_excited_2025"]))


if __name__ == "__main__":
    unittest.main()
