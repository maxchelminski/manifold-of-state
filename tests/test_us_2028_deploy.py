"""Unit tests for manifold.us_2028_deploy (no network required)."""

from __future__ import annotations

import unittest

from manifold.us_2028_deploy import (
    EV_2028,
    STATE_TO_REGION,
    SWING_STATES,
    horizon_adjusted_sigma,
    parse_2024_county_to_state,
    parse_medsl_state_margins,
    simulate_electoral_college,
)


class TestUs2028Deploy(unittest.TestCase):
    def test_ev_2028_sums_to_538_and_all_states_mapped(self) -> None:
        self.assertEqual(len(EV_2028), 51)
        self.assertEqual(sum(EV_2028.values()), 538)
        for st in EV_2028:
            self.assertIn(st, STATE_TO_REGION)
        for sw in SWING_STATES:
            self.assertIn(sw, EV_2028)

    def test_parse_medsl_and_2024_county_compute_exact_lean(self) -> None:
        medsl = (
            "year,state,state_po,party_simplified,candidatevotes\n"
            "2020,State A,PA,DEMOCRAT,60\n"
            "2020,State A,PA,REPUBLICAN,40\n"
            "2020,State B,TX,DEMOCRAT,40\n"
            "2020,State B,TX,REPUBLICAN,60\n"
        )
        df = parse_medsl_state_margins(medsl)
        pa = df[df["state_po"] == "PA"].iloc[0]
        self.assertAlmostEqual(float(pa["nat_margin_gop_pp"]), 0.0)
        self.assertAlmostEqual(float(pa["lean_gop_pp"]), -20.0)

        c24 = (
            "state_name,county_fips,county_name,votes_gop,votes_dem\n"
            "Pennsylvania,42001,County1,55,45\n"
            "California,06001,County2,35,65\n"
        )
        d24 = parse_2024_county_to_state(c24)
        self.assertEqual(list(d24["state_po"]), ["CA", "PA"])
        pa_margin = float(d24.loc[d24["state_po"] == "PA", "margin_gop_pp"].iloc[0])
        self.assertAlmostEqual(pa_margin, 10.0)

    def test_simulate_electoral_college_monotonic_and_sums_to_538(self) -> None:
        leans = {st: 0.0 for st in EV_2028}
        lo = simulate_electoral_college(leans, "R", -8.0, 3.0, 10, n_sims=2000, seed=1)
        hi = simulate_electoral_college(leans, "R", +8.0, 3.0, 10, n_sims=2000, seed=1)
        self.assertLess(lo.p_inc_ec_win, 0.05)
        self.assertGreater(hi.p_inc_ec_win, 0.95)
        self.assertEqual(sum(s.ev for s in lo.states), 538)

    def test_horizon_adjusted_sigma_converges_at_zero(self) -> None:
        self.assertAlmostEqual(horizon_adjusted_sigma(4.0, 0), 4.0)
        self.assertGreater(horizon_adjusted_sigma(4.0, 12), 4.0)


if __name__ == "__main__":
    unittest.main()
