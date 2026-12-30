"""Phase 13B: Post-GenAI (2025, Stanford AI Index 2026) vs. Pre-ChatGPT (2019-21) transition."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from manifold.ai_attitudes import fetch_wrp_ai_attitudes
from manifold.cultural_circuits import (
    build_country_circuit_table,
    eval_dimension_circuits,
    fetch_expanded_culture_atlas,
    load_speech_circuit_bundle,
)
from manifold.cultural_manifold import QUANT_COLS, StrArray, bootstrap_delta_r2
from manifold.panel import DEFAULT_SEED
from manifold.types import Err, FloatArray, Ok, Result

# Exact 30-country Ipsos AI Monitor 2025 values published in
# Stanford HAI AI Index Report 2026 (arXiv:2606.15708, Fig. 9.1.5, p. 366).
# Columns: (iso3, country, excited_pct_2025, nervous_pct_2025).
STANFORD_AI_INDEX_2026_IPSOS_ROWS: tuple[tuple[str, str, float, float], ...] = (
    ("CHN", "China", 76.0, 27.0),
    ("KOR", "South Korea", 69.0, 41.0),
    ("THA", "Thailand", 68.0, 43.0),
    ("IDN", "Indonesia", 68.0, 56.0),
    ("MYS", "Malaysia", 67.0, 42.0),
    ("SGP", "Singapore", 65.0, 59.0),
    ("PER", "Peru", 65.0, 44.0),
    ("MEX", "Mexico", 60.0, 51.0),
    ("COL", "Colombia", 56.0, 56.0),
    ("CHL", "Chile", 56.0, 56.0),
    ("IND", "India", 55.0, 56.0),
    ("TUR", "Turkiye", 55.0, 55.0),
    ("BRA", "Brazil", 55.0, 55.0),
    ("ZAF", "South Africa", 53.0, 53.0),
    ("ARG", "Argentina", 50.0, 44.0),
    ("HUN", "Hungary", 46.0, 43.0),
    ("ITA", "Italy", 44.0, 52.0),
    ("ROU", "Romania", 43.0, 61.0),
    ("ESP", "Spain", 38.0, 51.0),
    ("GBR", "Great Britain", 38.0, 64.0),
    ("IRL", "Ireland", 38.0, 68.0),
    ("USA", "United States", 38.0, 64.0),
    ("DEU", "Germany", 36.0, 47.0),
    ("NZL", "New Zealand", 35.0, 70.0),
    ("SWE", "Sweden", 35.0, 51.0),
    ("BEL", "Belgium", 34.0, 46.0),
    ("FRA", "France", 34.0, 53.0),
    ("AUS", "Australia", 32.0, 69.0),
    ("CAN", "Canada", 31.0, 66.0),
    ("NLD", "Netherlands", 31.0, 47.0),
)

_RIDGE_ALPHAS: FloatArray = np.asarray(np.logspace(-1.0, 5.0, 13), dtype=np.float64)
_COMPARE_VARS: tuple[str, ...] = (
    "vdem_pc1",
    "log_gdp_pcap",
    "life_expectancy",
    "ti_cpi",
    "interpersonal_trust",
    "uai",
    "idv",
    "pdi",
    "ltowvs",
    "ivr",
    "mas",
    "wellcome_vaccines_safe",
)


@dataclass(frozen=True, slots=True)
class TransitionCorrRow:
    """Matched-country Spearman comparison between pre-ChatGPT (2019-21) and 2025 attitudes."""

    variable: str
    n_matched: int
    rho_2019_2021: float
    p_2019_2021: float
    rho_2025_net: float
    p_2025_net: float
    rho_2025_nervous: float
    p_2025_nervous: float
    rho_shift_z: float
    p_shift_z: float


def build_ai_2026_frame() -> pd.DataFrame:
    """Construct verified 30-country 2025 table from Stanford AI Index Report 2026."""
    rows = [
        {
            "iso3": iso,
            "country": name,
            "ai_excited_2025": exc,
            "ai_nervous_2025": nerv,
            "ai_net_excited_2025": exc - nerv,
        }
        for iso, name, exc, nerv in STANFORD_AI_INDEX_2026_IPSOS_ROWS
    ]
    return pd.DataFrame(rows).sort_values("iso3").reset_index(drop=True)


def _zscore(arr: FloatArray) -> FloatArray:
    mu = float(np.nanmean(arr))
    sd = float(np.nanstd(arr))
    return (arr - mu) / max(sd, 1e-12)


def _str_arr(values: list[object]) -> StrArray:
    return np.asarray([str(v) for v in values], dtype=np.str_)


def _r2_safe(y_true: FloatArray, y_pred: FloatArray) -> float:
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 0.0 if denom <= 1e-12 else float(1.0 - np.sum((y_true - y_pred) ** 2) / denom)


def _fit_ridge(x_tr: FloatArray, y_tr: FloatArray, x_te: FloatArray) -> FloatArray:
    med = np.nanmedian(x_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    sc = StandardScaler()
    tr_s = np.asarray(sc.fit_transform(np.where(np.isfinite(x_tr), x_tr, med)), np.float64)
    te_s = np.asarray(sc.transform(np.where(np.isfinite(x_te), x_te, med)), np.float64)
    model = RidgeCV(alphas=_RIDGE_ALPHAS).fit(tr_s, y_tr)
    return np.asarray(model.predict(te_s), dtype=np.float64)


def compute_transition_correlations(matched: pd.DataFrame) -> list[TransitionCorrRow]:
    """Compare correlate structure on the exact matched 2019-21 vs. 2025 country set."""
    rows: list[TransitionCorrRow] = []
    a_pre = matched["ai_net_optimism"].to_numpy(dtype=np.float64)
    a_net25 = matched["ai_net_excited_2025"].to_numpy(dtype=np.float64)
    a_nerv25 = matched["ai_nervous_2025"].to_numpy(dtype=np.float64)
    shift = matched["delta_ai_shift_z"].to_numpy(dtype=np.float64)
    for col in _COMPARE_VARS:
        if col not in matched.columns:
            continue
        xv = matched[col].to_numpy(dtype=np.float64)
        mask = np.isfinite(xv) & np.isfinite(a_pre) & np.isfinite(a_net25)
        if int(mask.sum()) < 15:
            continue
        r0, p0 = cast(tuple[float, float], spearmanr(a_pre[mask], xv[mask]))
        r1, p1 = cast(tuple[float, float], spearmanr(a_net25[mask], xv[mask]))
        rn, pn = cast(tuple[float, float], spearmanr(a_nerv25[mask], xv[mask]))
        rs, ps = cast(tuple[float, float], spearmanr(shift[mask], xv[mask]))
        rows.append(
            TransitionCorrRow(
                variable=col,
                n_matched=int(mask.sum()),
                rho_2019_2021=round(float(r0), 4),
                p_2019_2021=round(float(p0), 5),
                rho_2025_net=round(float(r1), 4),
                p_2025_net=round(float(p1), 5),
                rho_2025_nervous=round(float(rn), 4),
                p_2025_nervous=round(float(pn), 5),
                rho_shift_z=round(float(rs), 4),
                p_shift_z=round(float(ps), 5),
            )
        )
    return rows


def _eval_quant_with_2025_ai(ctry: pd.DataFrame) -> list[dict[str, object]]:
    ai_cols = ["ai_excited_2025", "ai_nervous_2025", "ai_net_excited_2025"]
    out: list[dict[str, object]] = []
    for dim in ("uai", "ltowvs", "idv", "ivr", "interpersonal_trust", "wellcome_vaccines_safe"):
        if dim not in ctry.columns:
            continue
        sub = ctry.dropna(subset=[dim, "ai_net_excited_2025", "vdem_pc1", "log_gdp_pcap"])
        sub = sub.reset_index(drop=True)
        if len(sub) < 22:
            continue
        y = sub[dim].to_numpy(dtype=np.float64)
        xq = sub[list(QUANT_COLS)].to_numpy(dtype=np.float64)
        xa = sub[[*QUANT_COLS, *ai_cols]].to_numpy(dtype=np.float64)
        isos = _str_arr(sub["iso3"].tolist())
        pq, pa = np.zeros(len(y), float), np.zeros(len(y), float)
        kf = KFold(n_splits=5, shuffle=True, random_state=DEFAULT_SEED)
        for tr, te in kf.split(y):
            pq[te] = _fit_ridge(xq[tr], y[tr], xq[te])
            pa[te] = _fit_ridge(xa[tr], y[tr], xa[te])
        dr, lo, hi = bootstrap_delta_r2(y, pq, pa, isos)
        out.append(
            {
                "target_culture": dim,
                "n_countries": len(y),
                "r2_quant_15": round(_r2_safe(y, pq), 4),
                "r2_quant_plus_ai2025": round(_r2_safe(y, pa), 4),
                "delta_r2": round(dr, 4),
                "ci_low": round(lo, 4),
                "ci_high": round(hi, 4),
            }
        )
    return out


def run_phase13_transition(cache_dir: Path) -> Result[dict[str, object]]:
    """Run full 2019-21 vs. 2025 post-GenAI phase transition & pre-AI ICA prediction."""
    ai25 = build_ai_2026_frame()
    ai25_path = cache_dir / "sources" / "ai_attitudes_2025_2026.parquet"
    ai25_path.parent.mkdir(parents=True, exist_ok=True)
    ai25.to_parquet(ai25_path, index=False)

    wrp_res = fetch_wrp_ai_attitudes(cache_dir)
    if isinstance(wrp_res, Err):
        return wrp_res
    atlas_res = fetch_expanded_culture_atlas(cache_dir)
    if isinstance(atlas_res, Err):
        return atlas_res
    tbl_res = build_country_circuit_table(cache_dir, atlas_res.value)
    if isinstance(tbl_res, Err):
        return tbl_res
    bundle_res = load_speech_circuit_bundle(cache_dir)
    if isinstance(bundle_res, Err):
        return bundle_res
    ctry_base, elig_idx, elig_cols, _ = tbl_res.value
    speech_bundle = bundle_res.value
    ctry = ctry_base.merge(wrp_res.value, on="iso3", how="left").merge(ai25, on="iso3", how="left")

    matched = (
        ctry.dropna(subset=["ai_net_excited_2025", "ai_net_optimism", "vdem_pc1", "log_gdp_pcap"])
        .copy()
        .reset_index(drop=True)
    )
    matched["delta_ai_shift_z"] = _zscore(
        matched["ai_net_excited_2025"].to_numpy(dtype=np.float64)
    ) - _zscore(matched["ai_net_optimism"].to_numpy(dtype=np.float64))

    trans_corrs = compute_transition_correlations(matched)
    q_aug = _eval_quant_with_2025_ai(ctry)
    ica_rows: list[dict[str, object]] = []
    for col, lbl in (
        ("ai_net_excited_2025", "AI Net Excited - Nervous (2025)"),
        ("ai_excited_2025", "AI Excited % (2025)"),
        ("ai_nervous_2025", "AI Nervous % (2025)"),
        ("delta_ai_shift_z", "Post-GenAI Shift (z_2025 - z_2019-21)"),
    ):
        src = matched if col == "delta_ai_shift_z" else ctry
        sub = src.dropna(subset=[col, "vdem_pc1", "log_gdp_pcap"]).reset_index(drop=True)
        if len(sub) < 25:
            continue
        res = eval_dimension_circuits(
            dim=col,
            label=lbl,
            x_q=sub[list(QUANT_COLS)].to_numpy(dtype=np.float64),
            x_z=sub[elig_cols].to_numpy(dtype=np.float64),
            texts=[str(t) for t in sub["text"].tolist()],
            y=sub[col].to_numpy(dtype=np.float64),
            isos=_str_arr(sub["iso3"].tolist()),
            elig_idx=elig_idx,
            speech_bundle=speech_bundle,
        )
        ica_rows.append(asdict(res))

    sc_cols = [
        "iso3", "vdem_pc1", "log_gdp_pcap", "ai_net_optimism",
        "ai_excited_2025", "ai_nervous_2025", "ai_net_excited_2025", "delta_ai_shift_z",
    ]
    r_pre_post = float(
        cast(
            tuple[float, float],
            pearsonr(
                matched["ai_net_optimism"].to_numpy(dtype=np.float64),
                matched["ai_net_excited_2025"].to_numpy(dtype=np.float64),
            ),
        )[0]
    )
    payload: dict[str, object] = {
        "source_2025": "Stanford HAI AI Index Report 2026 (arXiv:2606.15708), Fig. 9.1.5 (p. 366)",
        "n_2025_countries": len(ai25),
        "n_matched_countries": len(matched),
        "pearson_2019_21_vs_2025_net": round(r_pre_post, 4),
        "transition_correlations": [asdict(r) for r in trans_corrs],
        "quant_augment_2025_ai": q_aug,
        "pre_ai_ica_predicts_2025": ica_rows,
        "matched_countries": cast(pd.DataFrame, matched[sc_cols]).to_dict(orient="records"),
    }
    out_path = cache_dir / "results" / "ai_attitudes_2025_2026.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return Ok(payload)


def main() -> None:
    res = run_phase13_transition(Path(".cache"))
    if isinstance(res, Err):
        raise SystemExit(f"[{res.stage}] {res.message}")
    d = res.value
    print(
        f"DONE Phase 13B: 2025={d['n_2025_countries']}, matched={d['n_matched_countries']}, "
        f"r(2019-21, 2025)={d['pearson_2019_21_vs_2025_net']:+.3f}"
    )
    print("Correlate reversal (exact matched countries):")
    for r in cast(list[dict[str, object]], d["transition_correlations"]):
        print(
            f"  {r['variable']:22s} n={r['n_matched']:2d} "
            f"pre={r['rho_2019_2021']:+.3f} -> 2025={r['rho_2025_net']:+.3f}"
            f"(p={r['p_2025_net']:.4f}) "
            f"nerv={r['rho_2025_nervous']:+.3f} shift={r['rho_shift_z']:+.3f}"
        )
    print("Pre-AI (1970-2017) ICA predicting 2025 post-GenAI attitudes:")
    for r in cast(list[dict[str, object]], d["pre_ai_ica_predicts_2025"]):
        print(
            f"  {r['dimension']:22s} n={r['n_countries']:2d} Q={r['r2_quant']:+.3f} "
            f"ResF={r['r2_ica_on_resid_full']:+.3f} dR2={r['delta_r2_full']:+.3f}"
            f"[{r['ci_low']:+.3f},{r['ci_high']:+.3f}]"
        )


if __name__ == "__main__":
    main()
