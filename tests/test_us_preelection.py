"""Unit tests for strictly pre-election US forecasting pipeline."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from manifold.us_preelection import (
    MAX_PRE_ELECTION_MONTH,
    _aggregate_pre_election_annual,
    _parse_bls_period_to_month,
    forecast_2026,
    run_expanding_benchmark,
    score_fed_text_tone,
    strip_post_october_fomc,
)

ROOT = Path(__file__).resolve().parents[1]
MONTHLY_CACHE = ROOT / ".cache" / "sources" / "us_preelection_monthly.parquet"
RESULTS_JSON = ROOT / ".cache" / "results" / "us_preelection_2008_2026.json"


class TestPreElectionLeakageGuards(unittest.TestCase):
    def test_bls_period_parser_blocks_post_october(self) -> None:
        self.assertEqual(_parse_bls_period_to_month("M01"), 1)
        self.assertEqual(_parse_bls_period_to_month("M10"), 10)
        self.assertIsNone(_parse_bls_period_to_month("M11"))
        self.assertIsNone(_parse_bls_period_to_month("M12"))
        self.assertIsNone(_parse_bls_period_to_month("M13"))
        self.assertEqual(_parse_bls_period_to_month("Q01"), 3)
        self.assertEqual(_parse_bls_period_to_month("Q02"), 6)
        self.assertEqual(_parse_bls_period_to_month("Q03"), 9)
        self.assertIsNone(_parse_bls_period_to_month("Q04"))

    def test_aggregate_rejects_month_above_ten(self) -> None:
        bad = pd.DataFrame(
            {
                "year": [2024, 2024],
                "month": [10, 11],
                "umcsent": [70.0, 75.0],
            }
        )
        with self.assertRaises(ValueError):
            _aggregate_pre_election_annual(bad)

    def test_strip_post_october_fomc_removes_nov_dec(self) -> None:
        text = (
            "January 28, 2024\n"
            "Economic activity expanded at a solid pace.\n"
            "October 15, 2024\n"
            "Inflation eased somewhat.\n"
            "November 17, 2024\n"
            "POST ELECTION LEAKAGE TOKEN.\n"
            "December 19, 2024\n"
            "ANOTHER LEAK.\n"
        )
        cleaned, stripped = strip_post_october_fomc(text)
        self.assertEqual(stripped, 2)
        self.assertIn("solid pace", cleaned)
        self.assertIn("Inflation eased", cleaned)
        self.assertNotIn("LEAKAGE", cleaned)
        self.assertNotIn("ANOTHER LEAK", cleaned)

    def test_score_fed_text_tone_orders_positive_above_negative(self) -> None:
        pos = score_fed_text_tone(
            "Strong growth and solid recovery with expanding resilient job gains."
        )
        neg = score_fed_text_tone(
            "Weakening labor market, rising unemployment, recession risk, and high uncertainty."
        )
        self.assertGreater(pos["fed_net_tone"], neg["fed_net_tone"])
        self.assertGreater(neg["fed_slack_rate"], 0.0)
        self.assertGreater(neg["fed_uncertainty_rate"], 0.0)

    def test_cached_monthly_parquet_has_no_nov_dec(self) -> None:
        if not MONTHLY_CACHE.exists():
            self.skipTest("Monthly parquet cache not yet generated.")
        df = pd.read_parquet(MONTHLY_CACHE)
        self.assertLessEqual(int(df["month"].max()), MAX_PRE_ELECTION_MONTH)
        self.assertGreaterEqual(int(df["month"].min()), 1)
        self.assertIn(2026, set(df["year"].astype(int)))


class TestExpandingWindowEvaluation(unittest.TestCase):
    def _synthetic_panel(self) -> pd.DataFrame:
        rng = np.random.default_rng(7)
        years = list(range(1972, 2027, 2))
        rows: list[dict[str, float | int | str | None]] = []
        for yr in years:
            is_mid = 1.0 if (yr % 4 == 2) else 0.0
            umc = 75.0 + float(rng.normal(0.0, 12.0))
            signal = -0.1 * (umc - 75.0) + 1.2 * is_mid
            lost = 1 if signal > 0.0 else 0
            margin = -3.0 * signal
            rows.append(
                {
                    "year": yr,
                    "kind": "midterm" if is_mid else "presidential",
                    "incumbent_party": "D" if (yr % 8 < 4) else "R",
                    "incumbent_lost": None if yr == 2026 else lost,
                    "incumbent_vote_margin": None if yr == 2026 else margin,
                    "is_midterm": is_mid,
                    "umcsent_q3": umc,
                    "umcsent_yoy_q3": float(rng.normal(0.0, 6.0)),
                    "cpi_yoy_q3": 3.0 + float(rng.normal(0.0, 1.5)),
                    "gas_yoy_q3": float(rng.normal(0.0, 15.0)),
                    "duration_vs_headline_gap_q3": float(rng.normal(0.0, 0.8)),
                    "unrate_q3": 5.5 + float(rng.normal(0.0, 1.5)),
                    "fed_net_tone": float(rng.normal(0.0, 3.0)) if yr >= 1996 else np.nan,
                    "news_sent_q3": float(rng.normal(0.0, 0.2)) if yr >= 1980 else np.nan,
                    "news_sent_yoy_q3": float(rng.normal(0.0, 0.1)) if yr >= 1982 else np.nan,
                    "epu_q3": 120.0 + float(rng.normal(0.0, 30.0)) if yr >= 1986 else np.nan,
                }
            )
        return pd.DataFrame(rows)

    def test_expanding_benchmark_chronological_and_bounded_pvalues(self) -> None:
        panel = self._synthetic_panel()
        summaries = run_expanding_benchmark(
            panel, eval_years=(2008, 2010, 2012, 2014), n_perm=50, seed=12
        )
        self.assertGreaterEqual(len(summaries), 5)
        for s in summaries:
            n_trains = [p.n_train for p in s.predictions]
            self.assertEqual(n_trains, sorted(n_trains))
            self.assertGreater(s.permutation.perm_p_accuracy, 0.0)
            self.assertLessEqual(s.permutation.perm_p_accuracy, 1.0)
            self.assertGreater(s.permutation.perm_p_brier, 0.0)
            self.assertLessEqual(s.permutation.perm_p_brier, 1.0)

    def test_forecast_2026_produces_finite_probabilities(self) -> None:
        panel = self._synthetic_panel()
        forecasts = forecast_2026(panel)
        self.assertGreaterEqual(len(forecasts), 5)
        for fc in forecasts:
            self.assertGreaterEqual(fc.prob_incumbent_loss, 0.0)
            self.assertLessEqual(fc.prob_incumbent_loss, 1.0)
            self.assertTrue(np.isfinite(fc.predicted_vote_margin))

    def test_results_json_if_present_has_strict_leakage_metadata(self) -> None:
        if not RESULTS_JSON.exists():
            self.skipTest("Results JSON not yet generated.")
        payload = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        guard = payload["leakage_guard"]
        self.assertEqual(guard["max_month_allowed"], 10)
        self.assertLessEqual(guard["max_month_in_monthly_cache"], 10)
        self.assertEqual(len(payload["benchmark_2008_2024"]), 9)
        self.assertGreaterEqual(len(payload["forecast_2026"]), 8)


if __name__ == "__main__":
    unittest.main()
