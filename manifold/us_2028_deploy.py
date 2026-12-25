"""Deployable 2028 US election forecaster: national Student-t + Electoral College Monte Carlo."""

from __future__ import annotations

import argparse
import io
import json
import urllib.request
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.linear_model import Ridge
from sklearn.metrics import brier_score_loss
from sklearn.preprocessing import StandardScaler

from manifold.types import Err, Ok, Result
from manifold.us_preelection import (
    CHANNEL_SPEC_MAP,
    ENSEMBLE_EFFECTIVE_P,
    ENSEMBLE_MEMBER_IDS,
    RIDGE_ALPHA,
    TWO_TERM_FATIGUE,
    build_preelection_election_panel,
    fit_ridge_student_t,
)

ROOT = Path(__file__).resolve().parents[1]
MEDSL_1976_2020_URL = (
    "https://raw.githubusercontent.com/plotly/Figure-Friday/main/2024/week-33/"
    "1976-2020-president.csv"
)
TONMCG_2024_URL = (
    "https://raw.githubusercontent.com/tonmcg/US_County_Level_Election_Results_08-24/"
    "master/2024_US_County_Level_Presidential_Results.csv"
)

# Official 2024 / 2028 reapportionment Electoral College votes (sum = 538).
EV_2028: dict[str, int] = {
    "AL": 9, "AK": 3, "AZ": 11, "AR": 6, "CA": 54, "CO": 10, "CT": 7, "DE": 3, "DC": 3,
    "FL": 30, "GA": 16, "HI": 4, "ID": 4, "IL": 19, "IN": 11, "IA": 6, "KS": 6, "KY": 8,
    "LA": 8, "ME": 4, "MD": 10, "MA": 11, "MI": 15, "MN": 10, "MS": 6, "MO": 10, "MT": 4,
    "NE": 5, "NV": 6, "NH": 4, "NJ": 14, "NM": 5, "NY": 28, "NC": 16, "ND": 3, "OH": 17,
    "OK": 7, "OR": 8, "PA": 19, "RI": 4, "SC": 9, "SD": 3, "TN": 11, "TX": 40, "UT": 6,
    "VT": 3, "VA": 13, "WA": 12, "WV": 4, "WI": 10, "WY": 3,
}

STATE_NAME_TO_PO: dict[str, str] = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA",
    "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE", "District of Columbia": "DC",
    "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL",
    "Indiana": "IN", "Iowa": "IA", "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA",
    "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN",
    "Mississippi": "MS", "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
    "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
    "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR",
    "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD",
    "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virginia": "VA",
    "Washington": "WA", "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY",
}

STATE_TO_REGION: dict[str, str] = {
    "CT": "NE", "ME": "NE", "MA": "NE", "NH": "NE", "RI": "NE", "VT": "NE",
    "NJ": "NE", "NY": "NE", "PA": "NE",
    "IL": "MW", "IN": "MW", "MI": "MW", "OH": "MW", "WI": "MW",
    "IA": "MW", "KS": "MW", "MN": "MW", "MO": "MW", "NE": "MW", "ND": "MW", "SD": "MW",
    "DE": "SO", "DC": "SO", "FL": "SO", "GA": "SO", "MD": "SO", "NC": "SO", "SC": "SO",
    "VA": "SO", "WV": "SO", "AL": "SO", "KY": "SO", "MS": "SO", "TN": "SO",
    "AR": "SO", "LA": "SO", "OK": "SO", "TX": "SO",
    "AZ": "WE", "CO": "WE", "ID": "WE", "MT": "WE", "NV": "WE", "NM": "WE", "UT": "WE",
    "WY": "WE", "AK": "WE", "CA": "WE", "HI": "WE", "OR": "WE", "WA": "WE",
}

SWING_STATES: tuple[str, ...] = ("PA", "MI", "WI", "GA", "NC", "AZ", "NV")
EC_BACKTEST_YEARS: tuple[int, ...] = (1996, 2000, 2004, 2008, 2012, 2016, 2020, 2024)
# Incumbent party historical EC vote total (for exact backtest verification).
ACTUAL_INC_EC: dict[int, int] = {
    1996: 379, 2000: 266, 2004: 286, 2008: 173, 2012: 332, 2016: 227, 2020: 232, 2024: 226,
}


@dataclass(frozen=True, slots=True)
class StateForecast:
    """One state/DC Electoral College projection row."""

    state_po: str
    ev: int
    region: str
    lean_inc_pp: float
    expected_margin_inc_pp: float
    p_inc_win: float
    is_swing: bool


@dataclass(frozen=True, slots=True)
class EcSimulationResult:
    """Hierarchical Student-t Electoral College Monte Carlo output."""

    n_sims: int
    incumbent_party: str
    nat_margin_mean: float
    nat_sigma_eff: float
    nat_df: int
    p_inc_ec_win: float
    p_inc_pop_win: float
    p_split_pop_ec: float
    p_tie: float
    ev_median: int
    ev_p10: int
    ev_p90: int
    states: tuple[StateForecast, ...]


@dataclass(frozen=True, slots=True)
class EcBacktestRow:
    """Strictly zero-leakage Electoral College backtest row for one presidential cycle."""

    year: int
    incumbent_party: str
    pred_nat_margin: float
    actual_nat_margin: float
    pred_ev_median: int
    actual_ev_inc: int
    ev_error: int
    p_inc_ec_win: float
    p_split_pop_ec: float
    actual_inc_ec_won: int
    correct_winner: bool


def _download_csv_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "manifold-research"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        return resp.read().decode("utf-8", errors="replace")


def parse_medsl_state_margins(csv_text: str) -> pd.DataFrame:
    """Parse MEDSL 1976-2020 CSV into 51-unit two-party GOP-minus-DEM margins and leans."""
    df = pd.read_csv(io.StringIO(csv_text))
    df["party_simplified"] = df["party_simplified"].astype(str).str.upper()
    sub = df[df["party_simplified"].isin(["DEMOCRAT", "REPUBLICAN"])].copy()
    sub["state_po"] = [str(x).strip().upper() for x in sub["state_po"].tolist()]
    grp = cast(
        pd.DataFrame,
        sub.groupby(["year", "state_po", "party_simplified"], as_index=False)["candidatevotes"]
        .sum(),
    )
    piv = grp.pivot_table(
        index=["year", "state_po"],
        columns="party_simplified",
        values="candidatevotes",
        aggfunc="sum",
        fill_value=0.0,
    ).reset_index()
    piv = piv.rename(columns={"DEMOCRAT": "dem_votes", "REPUBLICAN": "gop_votes"})
    piv.columns.name = None
    return _finalize_state_margins(piv)


def parse_2024_county_to_state(csv_text: str) -> pd.DataFrame:
    """Aggregate tonmcg 2024 county CSV into 51-unit state two-party margins and leans."""
    df = pd.read_csv(io.StringIO(csv_text))
    df["state_po"] = [STATE_NAME_TO_PO.get(str(x).strip()) for x in df["state_name"].tolist()]
    df = df.dropna(subset=["state_po"]).copy()
    grp = cast(
        pd.DataFrame,
        df.groupby("state_po", as_index=False)[["votes_dem", "votes_gop"]].sum(),
    )
    grp = grp.rename(columns={"votes_dem": "dem_votes", "votes_gop": "gop_votes"})
    grp["year"] = 2024
    return _finalize_state_margins(
        cast(pd.DataFrame, grp[["year", "state_po", "dem_votes", "gop_votes"]])
    )


def _finalize_state_margins(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    dem = out["dem_votes"].to_numpy(dtype=np.float64)
    gop = out["gop_votes"].to_numpy(dtype=np.float64)
    tot = np.maximum(dem + gop, 1.0)
    out["margin_gop_pp"] = 100.0 * (gop - dem) / tot
    nat = cast(pd.DataFrame, out.groupby("year", as_index=False)[["dem_votes", "gop_votes"]].sum())
    n_dem = nat["dem_votes"].to_numpy(dtype=np.float64)
    n_gop = nat["gop_votes"].to_numpy(dtype=np.float64)
    nat["nat_margin_gop_pp"] = 100.0 * (n_gop - n_dem) / np.maximum(n_dem + n_gop, 1.0)
    out = out.merge(nat[["year", "nat_margin_gop_pp"]], on="year", how="left")
    out["lean_gop_pp"] = out["margin_gop_pp"] - out["nat_margin_gop_pp"]
    return out.sort_values(["year", "state_po"]).reset_index(drop=True)


def fetch_state_presidential_margins(
    cache_dir: Path,
    *,
    force: bool = False,
) -> Result[pd.DataFrame]:
    """Load cached 1976-2024 51-unit state presidential margins parquet or download."""
    path = cache_dir / "sources" / "us_state_presidential.parquet"
    if path.exists() and not force:
        return Ok(pd.read_parquet(path))
    try:
        m_df = parse_medsl_state_margins(_download_csv_text(MEDSL_1976_2020_URL))
        c_df = parse_2024_county_to_state(_download_csv_text(TONMCG_2024_URL))
    except (OSError, ValueError, KeyError) as exc:
        return Err(message=f"State presidential fetch failed: {exc}", stage="fetch_state_pres")
    combined = pd.concat([m_df, c_df], ignore_index=True)
    combined = combined.sort_values(["year", "state_po"]).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(path, index=False)
    return Ok(combined)


def horizon_adjusted_sigma(sigma_loo: float, months_remaining: int) -> float:
    """Inflate national uncertainty smoothly when forecasting before October of election year."""
    m = max(0, months_remaining)
    return float(np.sqrt(sigma_loo**2 + (0.22 * m) ** 2))


def simulate_electoral_college(
    state_leans_gop_pp: dict[str, float],
    incumbent_party: str,
    nat_margin_inc_mean: float,
    nat_sigma_eff: float,
    nat_df: int,
    *,
    n_sims: int = 10000,
    sigma_state: float = 2.8,
    regional_share: float = 0.35,
    seed: int = 2028,
) -> EcSimulationResult:
    """Run correlated hierarchical Student-t Electoral College Monte Carlo simulation."""
    rng = np.random.default_rng(seed)
    sign = 1.0 if incumbent_party.upper() == "R" else -1.0
    state_codes = sorted(EV_2028.keys())
    evs = np.asarray([EV_2028[s] for s in state_codes], dtype=np.int64)
    leans = np.asarray([sign * state_leans_gop_pp.get(s, 0.0) for s in state_codes], np.float64)
    regions = [STATE_TO_REGION[s] for s in state_codes]
    uniq_reg = sorted(set(regions))
    reg_idx = np.asarray([uniq_reg.index(r) for r in regions], dtype=np.int64)

    nat_draws = student_t.rvs(df=max(3, nat_df), loc=nat_margin_inc_mean, scale=nat_sigma_eff,
                              size=n_sims, random_state=rng)
    nat_arr = np.asarray(nat_draws, dtype=np.float64)
    w_reg = float(np.sqrt(regional_share))
    w_ind = float(np.sqrt(1.0 - regional_share))
    reg_shocks = rng.standard_normal((n_sims, len(uniq_reg))) * sigma_state
    ind_shocks = student_t.rvs(df=8, loc=0.0, scale=sigma_state * 0.866,
                               size=(n_sims, len(state_codes)), random_state=rng)
    state_margins = (
        nat_arr[:, None]
        + leans[None, :]
        + w_reg * reg_shocks[:, reg_idx]
        + w_ind * np.asarray(ind_shocks, dtype=np.float64)
    )
    inc_wins = state_margins > 0.0
    ev_totals = inc_wins @ evs
    ec_win = ev_totals >= 270
    pop_win = nat_arr > 0.0
    split = ec_win != pop_win
    p10, p50, p90 = np.percentile(ev_totals, [10, 50, 90])

    state_rows = tuple(
        StateForecast(
            state_po=sc,
            ev=int(evs[i]),
            region=regions[i],
            lean_inc_pp=round(float(leans[i]), 2),
            expected_margin_inc_pp=round(float(nat_margin_inc_mean + leans[i]), 2),
            p_inc_win=round(float(inc_wins[:, i].mean()), 4),
            is_swing=sc in SWING_STATES,
        )
        for i, sc in enumerate(state_codes)
    )
    return EcSimulationResult(
        n_sims=n_sims,
        incumbent_party=incumbent_party.upper(),
        nat_margin_mean=round(nat_margin_inc_mean, 2),
        nat_sigma_eff=round(nat_sigma_eff, 2),
        nat_df=nat_df,
        p_inc_ec_win=round(float(ec_win.mean()), 4),
        p_inc_pop_win=round(float(pop_win.mean()), 4),
        p_split_pop_ec=round(float(split.mean()), 4),
        p_tie=round(float((ev_totals == 269).mean()), 4),
        ev_median=round(float(p50)),
        ev_p10=round(float(p10)),
        ev_p90=round(float(p90)),
        states=state_rows,
    )


def _ensemble_national_forecast(
    train_df: pd.DataFrame,
    query_row: pd.Series,
) -> tuple[float, float, int, list[dict[str, object]]]:
    preds: list[float] = []
    sigmas: list[float] = []
    dfs: list[int] = []
    details: list[dict[str, object]] = []
    for mid in ENSEMBLE_MEMBER_IDS:
        spec = CHANNEL_SPEC_MAP[mid]
        tr = train_df.dropna(subset=[*spec.features, "incumbent_vote_margin"])
        tx = tr[list(spec.features)].to_numpy(dtype=np.float64)
        ty = tr["incumbent_vote_margin"].to_numpy(dtype=np.float64)
        qx = np.asarray(
            [[float(cast(Any, query_row[f])) for f in spec.features]], dtype=np.float64
        )
        pred = fit_ridge_student_t(tx, ty, qx, spec.features)
        preds.append(pred.pred_margin)
        sigmas.append(pred.sigma_loo)
        dfs.append(pred.df)
        details.append(
            {
                "channel": mid,
                "label": spec.label,
                "pred_margin": round(pred.pred_margin, 2),
                "sigma_loo": round(pred.sigma_loo, 2),
                "contributions": [asdict(c) for c in pred.contributions],
            }
        )
    mu = float(np.mean(preds))
    sig = float(np.mean(sigmas))
    df_eff = max(3, round(float(np.mean(dfs))))
    return mu, sig, df_eff, details


def _extract_js_ridge_weights(panel: pd.DataFrame) -> dict[str, object]:
    """Export exact channel Ridge weights so the static web dashboard runs live scenarios."""
    channels: dict[str, object] = {}
    for mid in ENSEMBLE_MEMBER_IDS:
        spec = CHANNEL_SPEC_MAP[mid]
        tr = panel.dropna(subset=[*spec.features, "incumbent_vote_margin"])
        x = tr[list(spec.features)].to_numpy(dtype=np.float64)
        y = tr["incumbent_vote_margin"].to_numpy(dtype=np.float64)
        scaler = StandardScaler().fit(x)
        xs = scaler.transform(x)
        model = Ridge(alpha=RIDGE_ALPHA).fit(xs, y)
        channels[mid] = {
            "features": list(spec.features),
            "means": [round(float(v), 5) for v in scaler.mean_],  # type: ignore[union-attr]
            "scales": [round(float(v), 5) for v in scaler.scale_],  # type: ignore[union-attr]
            "betas": [round(float(v), 5) for v in model.coef_],
            "intercept": round(float(model.intercept_), 5),
        }
    return {"ridge_alpha": RIDGE_ALPHA, "effective_p": ENSEMBLE_EFFECTIVE_P, "channels": channels}


def _prior_leans_dict(state_df: pd.DataFrame, prior_year: int) -> dict[str, float]:
    sub = cast(pd.DataFrame, state_df[state_df["year"] == prior_year])
    return {
        str(r["state_po"]): float(cast(Any, r["lean_gop_pp"]))
        for r in sub.to_dict(orient="records")
    }


def run_ec_backtest(
    panel: pd.DataFrame,
    state_df: pd.DataFrame,
) -> tuple[list[EcBacktestRow], dict[str, float]]:
    """Run strict zero-leakage Electoral College backtest across 1996-2024."""
    rows: list[EcBacktestRow] = []
    for yr in EC_BACKTEST_YEARS:
        tr = cast(pd.DataFrame, panel[panel["year"] < yr].copy())
        q = panel[panel["year"] == yr].iloc[0]
        mu, sig, df_eff, _ = _ensemble_national_forecast(tr, q)
        party = str(q["incumbent_party"])
        leans = _prior_leans_dict(state_df, yr - 4)
        sim = simulate_electoral_college(leans, party, mu, sig, df_eff, n_sims=6000, seed=yr)
        actual_ev = ACTUAL_INC_EC[yr]
        actual_won = int(actual_ev >= 270)
        rows.append(
            EcBacktestRow(
                year=yr,
                incumbent_party=party,
                pred_nat_margin=round(mu, 2),
                actual_nat_margin=round(float(cast(Any, q["incumbent_vote_margin"])), 2),
                pred_ev_median=sim.ev_median,
                actual_ev_inc=actual_ev,
                ev_error=sim.ev_median - actual_ev,
                p_inc_ec_win=sim.p_inc_ec_win,
                p_split_pop_ec=sim.p_split_pop_ec,
                actual_inc_ec_won=actual_won,
                correct_winner=bool((sim.p_inc_ec_win >= 0.5) == bool(actual_won)),
            )
        )
    y_true = np.asarray([r.actual_inc_ec_won for r in rows], dtype=np.int64)
    probs = np.asarray([r.p_inc_ec_win for r in rows], dtype=np.float64)
    errs = np.asarray([abs(r.ev_error) for r in rows], dtype=np.float64)
    summary = {
        "n_cycles": float(len(rows)),
        "ec_accuracy": round(float(np.mean([r.correct_winner for r in rows])), 4),
        "ec_brier": round(float(brier_score_loss(y_true, probs)), 4),
        "ev_mae": round(float(errs.mean()), 1),
    }
    return rows, summary


def _latest_2028_inputs(monthly: pd.DataFrame) -> tuple[dict[str, float], str, int]:
    """Build latest trailing inputs from cached monthly table for horizon-aware 2028 preview."""
    m = monthly.sort_values(["year", "month"]).copy()
    m["cpi_yoy"] = m["cpi"].pct_change(12, fill_method=None) * 100.0
    m["gas_yoy"] = m["gas_price"].pct_change(12, fill_method=None) * 100.0
    um = m["uempmean"].to_numpy(dtype=np.float64)
    ur = m["unrate"].to_numpy(dtype=np.float64)
    m["duration_vs_headline_gap"] = (um - np.nanmean(um)) / max(float(np.nanstd(um)), 1e-6) - (
        ur - np.nanmean(ur)
    ) / max(float(np.nanstd(ur)), 1e-6)
    last_row = m.iloc[-1]
    as_of_yr = int(cast(Any, last_row["year"]))
    as_of_mo = int(cast(Any, last_row["month"]))
    months_rem = max(0, (2028 - as_of_yr) * 12 + (10 - as_of_mo))

    def tail_mean(col: str) -> float:
        s = m[col].dropna().tail(3)
        return float(s.mean()) if len(s) else 0.0

    inputs = {
        "umcsent_q3": round(tail_mean("umcsent"), 2),
        "cpi_yoy_q3": round(tail_mean("cpi_yoy"), 2),
        "gas_yoy_q3": round(tail_mean("gas_yoy"), 2),
        "duration_vs_headline_gap_q3": round(tail_mean("duration_vs_headline_gap"), 3),
        "news_sent_q3": round(tail_mean("news_sentiment"), 3),
        "epu_q3": round(tail_mean("epu_daily_mean"), 2),
        "is_midterm": 0.0,
        "two_term_fatigue": TWO_TERM_FATIGUE.get(2028, 0.0),
    }
    return inputs, f"{as_of_yr}-{as_of_mo:02d}", months_rem


def build_deploy_payload(cache_dir: Path, public_data_dir: Path) -> Result[dict[str, object]]:
    """Build and export static deployable JSON for the 2028 US election dashboard."""
    st_res = fetch_state_presidential_margins(cache_dir)
    if isinstance(st_res, Err):
        return st_res
    state_df = st_res.value
    monthly = pd.read_parquet(cache_dir / "sources" / "us_preelection_monthly.parquet")
    elections = pd.read_parquet(cache_dir / "sources" / "us_elections.parquet")
    panel = build_preelection_election_panel(monthly, elections, cache_dir / "sources")
    # Include historical rows strictly < 2028 for 2028 forecast
    train_2028 = cast(pd.DataFrame, panel[panel["year"] < 2028].copy())
    inputs_2028, as_of_label, months_rem = _latest_2028_inputs(monthly)
    q_2028 = pd.Series(inputs_2028)
    mu_28, sig_loo_28, df_28, ch_details_28 = _ensemble_national_forecast(train_2028, q_2028)
    sig_eff_28 = horizon_adjusted_sigma(sig_loo_28, months_rem)
    leans_2024 = _prior_leans_dict(state_df, 2024)
    sim_2028 = simulate_electoral_college(
        leans_2024, "R", mu_28, sig_eff_28, df_28, n_sims=10000, seed=2028
    )
    ec_bt, ec_summary = run_ec_backtest(panel, state_df)

    pre_res_path = cache_dir / "results" / "us_preelection_2008_2026.json"
    pre_res = json.loads(pre_res_path.read_text(encoding="utf-8")) if pre_res_path.exists() else {}
    payload: dict[str, object] = {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target_cycle": 2028,
        "incumbent_party": "R",
        "data_as_of": as_of_label,
        "months_remaining_to_oct_2028": months_rem,
        "leakage_guard": "Strictly Jan-Oct (Q01-Q03); zero post-October data.",
        "methodology": {
            "national": (
                "Equal-weight orthogonal Ridge ensemble (ch_attitude, ch_material, ch_news)"
            ),
            "uncertainty": "Exact refit LOO Student-t scale + horizon inflation prior to Oct 2028",
            "electoral_college": (
                "10,000-draw hierarchical Student-t MC (rho_reg=0.35, sigma_state=2.8 pp, df=8)"
            ),
            "prior_leans_year": 2024,
        },
        "inputs_2028_latest": inputs_2028,
        "forecast_2028": {
            **asdict(sim_2028),
            "sigma_loo_oct": round(sig_loo_28, 2),
            "channels": ch_details_28,
        },
        "js_model_weights": _extract_js_ridge_weights(train_2028),
        "ec_backtest_summary": ec_summary,
        "ec_backtest_1996_2024": [asdict(r) for r in ec_bt],
        "popular_vote_benchmark_1996_2024": pre_res.get("benchmark_1996_2024", []),
        "popular_vote_benchmark_2008_2024": pre_res.get("benchmark_2008_2024", []),
        "forecast_card_2026": pre_res.get("forecast_card_2026", {}),
    }
    public_data_dir.mkdir(parents=True, exist_ok=True)
    pub_out = public_data_dir / "us-election-2028.json"
    pub_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    res_out = cache_dir / "results" / "us_2028_deploy.json"
    res_out.parent.mkdir(parents=True, exist_ok=True)
    res_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return Ok(payload)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-json", action="store_true")
    parser.parse_args()
    res = build_deploy_payload(ROOT / ".cache", ROOT / "public" / "data")
    if isinstance(res, Err):
        raise SystemExit(f"[{res.stage}] {res.message}")
    d = res.value
    fc = cast(dict[str, object], d["forecast_2028"])
    print(
        f"2028 ({d['incumbent_party']} inc, data_as_of={d['data_as_of']}, "
        f"months_rem={d['months_remaining_to_oct_2028']}): "
        f"nat={fc['nat_margin_mean']:+.2f} pp (sigma={fc['nat_sigma_eff']:.2f}) | "
        f"EC P(win)={fc['p_inc_ec_win']:.3f}, median={fc['ev_median']} EV "
        f"[{fc['ev_p10']}, {fc['ev_p90']}], P(split)={fc['p_split_pop_ec']:.3f}"
    )
    print("EC Backtest 1996-2024:", d["ec_backtest_summary"])
    for r in cast(list[dict[str, object]], d["ec_backtest_1996_2024"]):
        print(
            f"  {r['year']} ({r['incumbent_party']}) nat={r['pred_nat_margin']:+.2f}"
            f"(act {r['actual_nat_margin']:+.2f}) EV={r['pred_ev_median']}"
            f"(act {r['actual_ev_inc']}) P(EC)={r['p_inc_ec_win']:.3f} "
            f"split={r['p_split_pop_ec']:.3f} ok={r['correct_winner']}"
        )


if __name__ == "__main__":
    main()
