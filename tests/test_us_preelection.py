"""Unit tests for Pass 2 strictly pre-election US forecasting pipeline."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from manifold.us_preelection import (
    MAX_PRE_ELECTION_MONTH,
    TWO_TERM_FATIGUE,
    _aggregate_pre_election_annual,
    _parse_bls_period_to_month,
    build_forecast_card,
    build_residual_decomposition,
    fit_ridge_student_t,
    format_forecast_card,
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
        bad = pd.DataFrame({"year": [2024, 2024], "month": [10, 11], "umcsent": [70.0, 75.0]})
        with self.assertRaises(ValueError):
            _aggregate_pre_election_annual(bad)

    def test_strip_post_october_fomc_removes_nov_dec(self) -> None:
        text = (
            "January 28, 2024\nEconomic activity expanded at a solid pace.\n"
            "October 15, 2024\nInflation eased somewhat.\n"
            "November 17, 2024\nPOST ELECTION LEAKAGE TOKEN.\n"
            "December 19, 2024\nANOTHER LEAK.\n"
        )
        cleaned, stripped = strip_post_october_fomc(text)
        self.assertEqual(stripped, 2)
        self.assertIn("solid pace", cleaned)
        self.assertIn("Inflation eased", cleaned)
        self.assertNotIn("LEAKAGE", cleaned)

    def test_score_fed_text_tone_orders_positive_above_negative(self) -> None:
        pos = score_fed_text_tone(
            "Strong growth and solid recovery with expanding resilient job gains."
        )
        neg = score_fed_text_tone(
            "Weakening labor market, rising unemployment, recession risk, and high uncertainty."
        )
        self.assertGreater(pos["fed_net_tone"], neg["fed_net_tone"])

    def test_two_term_fatigue_pre_specified_values(self) -> None:
        self.assertEqual(TWO_TERM_FATIGUE[2008], 1.0)
        self.assertEqual(TWO_TERM_FATIGUE[2014], 1.0)
        self.assertEqual(TWO_TERM_FATIGUE[2016], 1.0)
        self.assertEqual(TWO_TERM_FATIGUE[2020], 0.0)
        self.assertEqual(TWO_TERM_FATIGUE[2024], 0.0)
        self.assertEqual(TWO_TERM_FATIGUE[2026], 0.0)

    def test_cached_monthly_parquet_has_no_nov_dec(self) -> None:
        if not MONTHLY_CACHE.exists():
            self.skipTest("Monthly parquet cache not yet generated.")
        df = pd.read_parquet(MONTHLY_CACHE)
        self.assertLessEqual(int(df["month"].max()), MAX_PRE_ELECTION_MONTH)
        self.assertGreaterEqual(int(df["month"].min()), 1)
        self.assertIn(2026, set(df["year"].astype(int)))


class TestStudentTOrthogonalChannels(unittest.TestCase):
    def _synthetic_panel(self) -> pd.DataFrame:
        rng = np.random.default_rng(7)
        years = list(range(1972, 2027, 2))
        rows: list[dict[str, float | int | str | None]] = []
        for yr in years:
            is_mid = 1.0 if (yr % 4 == 2) else 0.0
            fatigue = TWO_TERM_FATIGUE[yr]
            umc = 75.0 + float(rng.normal(0.0, 12.0))
            margin = 0.25 * (umc - 75.0) - 4.5 * is_mid - 2.0 * fatigue + float(rng.normal(0, 1.5))
            lost = 1 if margin < 0.0 else 0
            rows.append(
                {
                    "year": yr,
                    "kind": "midterm" if is_mid else "presidential",
                    "incumbent_party": "D" if (yr % 8 < 4) else "R",
                    "incumbent_lost": None if yr == 2026 else lost,
                    "incumbent_vote_margin": None if yr == 2026 else margin,
                    "is_midterm": is_mid,
                    "two_term_fatigue": fatigue,
                    "umcsent_q3": umc,
                    "cpi_yoy_q3": 3.0 + float(rng.normal(0.0, 1.5)),
                    "gas_yoy_q3": float(rng.normal(0.0, 15.0)),
                    "duration_vs_headline_gap_q3": float(rng.normal(0.0, 0.8)),
                    "news_sent_q3": float(rng.normal(0.0, 0.2)) if yr >= 1980 else np.nan,
                    "epu_q3": 120.0 + float(rng.normal(0.0, 30.0)) if yr >= 1986 else np.nan,
                }
            )
        return pd.DataFrame(rows)

    def test_ridge_student_t_decomposition_and_ordering(self) -> None:
        rng = np.random.default_rng(11)
        x_tr = rng.normal(size=(20, 2))
        y_tr = 2.0 * x_tr[:, 0] - 1.5 * x_tr[:, 1] + rng.normal(scale=0.5, size=20)
        x_te = np.array([[1.2, -0.5]], dtype=np.float64)
        pred = fit_ridge_student_t(x_tr, y_tr, x_te, ("f1", "f2"))
        rebuilt = pred.intercept_pp + sum(c.contribution_pp for c in pred.contributions)
        self.assertAlmostEqual(pred.pred_margin, rebuilt, places=10)
        self.assertLess(pred.interval_90[0], pred.interval_50[0])
        self.assertLess(pred.interval_50[0], pred.pred_margin)
        self.assertLess(pred.pred_margin, pred.interval_50[1])
        self.assertLess(pred.interval_50[1], pred.interval_90[1])
        self.assertEqual(pred.pred_lost, int(pred.prob_lost >= 0.5))

    def test_forecast_card_equal_weight_ensemble_and_format(self) -> None:
        panel = self._synthetic_panel()
        card = build_forecast_card(panel, 2026)
        self.assertIsNotNone(card)
        assert card is not None
        member_margins = [
            c.pred_margin for c in card.channels if c.model_id in card.ensemble_members
        ]
        self.assertAlmostEqual(card.ensemble_pred_margin, float(np.mean(member_margins)), places=10)
        text = format_forecast_card(card)
        self.assertIn("--as-of 2026", text)
        self.assertIn("umcsent_q3", text)
        self.assertIn("two_term_fatigue", text)

    def test_expanding_benchmark_and_residual_decomposition(self) -> None:
        panel = self._synthetic_panel()
        summaries = run_expanding_benchmark(
            panel, eval_years=(2008, 2010, 2012, 2016), n_perm=50, seed=12
        )
        ids = {s.model_id for s in summaries}
        self.assertIn("unified_ensemble", ids)
        self.assertIn("ch_attitude", ids)
        self.assertIn("ch_material", ids)
        self.assertIn("ch_news", ids)
        for s in summaries:
            n_trains = [p.n_train for p in s.predictions]
            self.assertEqual(n_trains, sorted(n_trains))
            self.assertGreater(s.permutation.perm_p_margin_rmse, 0.0)
            self.assertLessEqual(s.permutation.perm_p_margin_rmse, 1.0)
        decomp = build_residual_decomposition(panel, eval_years=(2012, 2016))
        self.assertEqual(len(decomp), 2)
        self.assertTrue(decomp[1].popular_ec_divergence)
        self.assertFalse(decomp[0].popular_ec_divergence)

    def test_results_json_if_present_has_pass2_schema(self) -> None:
        if not RESULTS_JSON.exists():
            self.skipTest("Results JSON not yet generated.")
        payload = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        self.assertEqual(payload["methodology"], "ridge_margin_student_t_loo_orthogonal_channels")
        self.assertEqual(len(payload["benchmark_2008_2024"]), 5)
        self.assertEqual(len(payload["residual_decomposition_2008_2024"]), 9)
        self.assertIsNotNone(payload["forecast_card_2026"])


if __name__ == "__main__":
    unittest.main()
