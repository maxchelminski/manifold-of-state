"""Phase 13: Global AI attitudes (WRP 2019/2021) — core-periphery & pre-AI ICA prediction."""

from __future__ import annotations

import io
import json
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from manifold.cultural_circuits import (
    CIRCUIT_KS,
    build_country_circuit_table,
    eval_dimension_circuits,
    fetch_expanded_culture_atlas,
    load_speech_circuit_bundle,
)
from manifold.cultural_manifold import (
    QUANT_COLS,
    StrArray,
    bootstrap_delta_r2,
)
from manifold.panel import DEFAULT_SEED
from manifold.types import Err, FloatArray, Ok, Result

WRP_2019_URL = (
    "https://raw.githubusercontent.com/lrfoundation/world_risk_poll_data/main/"
    "WRP_2019/WRP_2019.parquet"
)
WRP_2021_URL = (
    "https://raw.githubusercontent.com/lrfoundation/world_risk_poll_data/main/"
    "WRP_2021/WRP_2021.parquet"
)
_RIDGE_ALPHAS: FloatArray = np.asarray(np.logspace(-1.0, 5.0, 13), dtype=np.float64)

_AI_TARGETS: tuple[tuple[str, str], ...] = (
    ("ai_net_optimism", "AI Net Optimism (Help - Harm)"),
    ("ai_help_ratio", "AI Help Share (Help / (Help+Harm))"),
    ("gmo_net_2019", "GM Food Net Optimism (2019)"),
    ("nuclear_net_2019", "Nuclear Power Net Optimism (2019)"),
)

_QUANT_AUG_DIMS: tuple[str, ...] = (
    "uai",
    "ltowvs",
    "idv",
    "ivr",
    "mas",
    "interpersonal_trust",
    "wellcome_vaccines_safe",
    "wvs_homosex_unjust",
    "wvs_happy",
)


@dataclass(frozen=True, slots=True)
class TechCorrRow:
    """Correlation of AI net optimism with a quantitative or cultural dimension."""

    variable: str
    n_countries: int
    pearson_r: float
    pearson_p: float
    spearman_rho: float
    spearman_p: float


@dataclass(frozen=True, slots=True)
class QuantAugmentRow:
    """Out-of-fold lift when adding WRP tech attitudes as quantitative state variables."""

    target_culture: str
    n_countries: int
    r2_quant_15: float
    r2_quant_plus_ai: float
    delta_r2: float
    ci_low: float
    ci_high: float


def _r2_safe(y_true: FloatArray, y_pred: FloatArray) -> float:
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if denom <= 1e-12:
        return 0.0
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / denom)


def _str_arr(values: list[object]) -> StrArray:
    return np.asarray([str(v) for v in values], dtype=np.str_)


def _download_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "manifold-research"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def summarize_wrp_item(df: pd.DataFrame, item_col: str, prefix: str) -> pd.DataFrame:
    """Compute survey-weighted country-level help/harm shares for a WRP L4/WP22227 item."""
    codes = np.asarray(
        [float(cast(Any, pd.to_numeric(v, errors="coerce"))) for v in df[item_col].tolist()],
        dtype=np.float64,
    )
    wgt = np.asarray(
        [float(cast(Any, pd.to_numeric(v, errors="coerce"))) for v in df["WGT"].tolist()],
        dtype=np.float64,
    )
    wgt = np.where(np.isfinite(wgt) & (wgt > 0.0), wgt, 1.0)
    isos = [str(x).strip().upper() for x in df["COUNTRY_ISO3"].tolist()]
    valid = np.isin(codes, [1.0, 2.0, 3.0, 4.0])
    work = pd.DataFrame(
        {
            "iso3": isos,
            "w_valid": np.where(valid, wgt, 0.0),
            "w_help": np.where(codes == 1.0, wgt, 0.0),
            "w_harm": np.where(codes == 2.0, wgt, 0.0),
        }
    )
    work = cast(pd.DataFrame, work[work["iso3"].astype(str).str.len() == 3])
    grp = cast(
        pd.DataFrame,
        work.groupby("iso3", as_index=False)[["w_valid", "w_help", "w_harm"]].sum(),
    )
    wv = grp["w_valid"].to_numpy(dtype=np.float64)
    wh = grp["w_help"].to_numpy(dtype=np.float64)
    wm = grp["w_harm"].to_numpy(dtype=np.float64)
    keep = wv > 0.0
    grp = cast(pd.DataFrame, grp[keep].copy())
    wv, wh, wm = wv[keep], wh[keep], wm[keep]
    op = np.maximum(wh + wm, 1e-12)
    help_pct = 100.0 * wh / wv
    harm_pct = 100.0 * wm / wv
    return pd.DataFrame(
        {
            "iso3": grp["iso3"].tolist(),
            f"{prefix}_help": np.round(help_pct, 3),
            f"{prefix}_harm": np.round(harm_pct, 3),
            f"{prefix}_net": np.round(help_pct - harm_pct, 3),
            f"{prefix}_ratio": np.round(100.0 * wh / op, 3),
        }
    )


def fetch_wrp_ai_attitudes(cache_dir: Path, *, force: bool = False) -> Result[pd.DataFrame]:
    """Download WRP 2019 & 2021 parquet, aggregate to 1 row/ISO3, cache compactly."""
    out_path = cache_dir / "sources" / "wrp_ai_attitudes.parquet"
    if out_path.exists() and not force:
        return Ok(pd.read_parquet(out_path))
    try:
        d19 = pd.read_parquet(
            io.BytesIO(_download_bytes(WRP_2019_URL)),
            columns=["COUNTRY_ISO3", "WGT", "L4A", "L4B", "L4C"],
        )
        d21 = pd.read_parquet(
            io.BytesIO(_download_bytes(WRP_2021_URL)),
            columns=["COUNTRY_ISO3", "WGT", "WP22227"],
        )
    except (OSError, ValueError, KeyError) as exc:
        return Err(message=f"WRP download failed: {exc}", stage="fetch_wrp_ai")

    ai19 = summarize_wrp_item(d19, "L4C", "ai19")
    gmo19 = summarize_wrp_item(d19, "L4A", "gmo19")[["iso3", "gmo19_net", "gmo19_ratio"]]
    nuc19 = summarize_wrp_item(d19, "L4B", "nuc19")[["iso3", "nuc19_net", "nuc19_ratio"]]
    ai21 = summarize_wrp_item(d21, "WP22227", "ai21")
    out = ai19.merge(ai21, on="iso3", how="outer").merge(gmo19, on="iso3", how="outer").merge(
        nuc19, on="iso3", how="outer"
    )
    out = out.rename(columns={"gmo19_net": "gmo_net_2019", "nuc19_net": "nuclear_net_2019"})
    out["ai_net_optimism"] = out[["ai19_net", "ai21_net"]].mean(axis=1)
    out["ai_help_ratio"] = out[["ai19_ratio", "ai21_ratio"]].mean(axis=1)
    out = out.sort_values("iso3").reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    return Ok(out)


def _fit_pred_ridge(x_tr: FloatArray, y_tr: FloatArray, x_te: FloatArray) -> FloatArray:
    med = np.nanmedian(x_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    sc = StandardScaler()
    tr_s = np.asarray(sc.fit_transform(np.where(np.isfinite(x_tr), x_tr, med)), np.float64)
    te_s = np.asarray(sc.transform(np.where(np.isfinite(x_te), x_te, med)), np.float64)
    model = RidgeCV(alphas=_RIDGE_ALPHAS).fit(tr_s, y_tr)
    return np.asarray(model.predict(te_s), dtype=np.float64)


def compute_ai_correlations(ctry: pd.DataFrame) -> list[TechCorrRow]:
    """Correlate AI net optimism against quant and cultural atlas dimensions."""
    check_cols = [
        "vdem_pc1",
        "log_gdp_pcap",
        "life_expectancy",
        "gini",
        "cpi",
        "gmo_net_2019",
        "nuclear_net_2019",
        "pdi",
        "idv",
        "mas",
        "uai",
        "ltowvs",
        "ivr",
        "interpersonal_trust",
        "cantril_ladder",
        "ti_cpi",
        "wvs_homosex_unjust",
        "wellcome_vaccines_safe",
        "social_support",
        "wvs_happy",
        "gender_inequality",
        "log_homicide_rate",
        "log_suicide_rate",
    ]
    rows: list[TechCorrRow] = []
    ai = ctry["ai_net_optimism"].to_numpy(dtype=np.float64)
    for col in check_cols:
        if col not in ctry.columns:
            continue
        xv = ctry[col].to_numpy(dtype=np.float64)
        mask = np.isfinite(ai) & np.isfinite(xv)
        if int(mask.sum()) < 20:
            continue
        pr, pp = cast(tuple[float, float], pearsonr(ai[mask], xv[mask]))
        sr, sp = cast(tuple[float, float], spearmanr(ai[mask], xv[mask]))
        rows.append(
            TechCorrRow(
                variable=col,
                n_countries=int(mask.sum()),
                pearson_r=round(float(pr), 4),
                pearson_p=round(float(pp), 5),
                spearman_rho=round(float(sr), 4),
                spearman_p=round(float(sp), 5),
            )
        )
    rows.sort(key=lambda r: abs(r.spearman_rho), reverse=True)
    return rows


def eval_ai_as_quant_variable(ctry: pd.DataFrame) -> list[QuantAugmentRow]:
    """Test whether adding WRP tech attitudes as quantitative variables lifts cultural R²."""
    tech_cols = ["ai_net_optimism", "gmo_net_2019", "nuclear_net_2019"]
    out: list[QuantAugmentRow] = []
    for dim in _QUANT_AUG_DIMS:
        if dim not in ctry.columns:
            continue
        sub = ctry.dropna(subset=[dim, "ai_net_optimism", "vdem_pc1", "log_gdp_pcap"]).reset_index(
            drop=True
        )
        if len(sub) < 30:
            continue
        y = sub[dim].to_numpy(dtype=np.float64)
        xq = sub[list(QUANT_COLS)].to_numpy(dtype=np.float64)
        xa = sub[[*QUANT_COLS, *tech_cols]].to_numpy(dtype=np.float64)
        isos = _str_arr(sub["iso3"].tolist())
        p_q = np.zeros(len(y), dtype=np.float64)
        p_a = np.zeros(len(y), dtype=np.float64)
        kf = KFold(n_splits=5, shuffle=True, random_state=DEFAULT_SEED)
        for tr, te in kf.split(y):
            p_q[te] = _fit_pred_ridge(xq[tr], y[tr], xq[te])
            p_a[te] = _fit_pred_ridge(xa[tr], y[tr], xa[te])
        delta, lo, hi = bootstrap_delta_r2(y, p_q, p_a, isos)
        out.append(
            QuantAugmentRow(
                target_culture=dim,
                n_countries=len(y),
                r2_quant_15=round(_r2_safe(y, p_q), 4),
                r2_quant_plus_ai=round(_r2_safe(y, p_a), 4),
                delta_r2=round(delta, 4),
                ci_low=round(lo, 4),
                ci_high=round(hi, 4),
            )
        )
    out.sort(key=lambda r: r.delta_r2, reverse=True)
    return out


def _ai_circuit_overlap(
    ai_res: dict[str, object],
    ctry: pd.DataFrame,
    elig_cols: list[str],
    elig_idx: list[int],
    p11_path: Path,
) -> list[dict[str, object]]:
    if not p11_path.exists():
        return []
    p11 = json.loads(p11_path.read_text(encoding="utf-8"))
    pos_map = {n: i for i, n in enumerate(elig_idx)}
    x_z = ctry[elig_cols].to_numpy(dtype=np.float64)
    ai_ids = [int(cast(Any, i)) for i in cast(list[object], ai_res["circuit_15_neurons"])]
    ai_w = np.asarray(
        [float(cast(Any, w)) for w in cast(list[object], ai_res["circuit_15_weights"])],
        dtype=np.float64,
    )
    ai_pos = [pos_map[j] for j in ai_ids if j in pos_map]
    ai_score = np.asarray(x_z[:, ai_pos] @ ai_w[: len(ai_pos)], dtype=np.float64)
    ai_set = set(cast(list[int], ai_res["circuit_25_neurons"]))
    rows: list[dict[str, object]] = []
    for d in cast(list[dict[str, object]], p11["dimensions"])[:8]:
        c_ids = [int(cast(Any, i)) for i in cast(list[object], d["circuit_15_neurons"])]
        c_w = np.asarray(
            [float(cast(Any, w)) for w in cast(list[object], d["circuit_15_weights"])],
            dtype=np.float64,
        )
        c_pos = [pos_map[j] for j in c_ids if j in pos_map]
        c_score = np.asarray(x_z[:, c_pos] @ c_w[: len(c_pos)], dtype=np.float64)
        c_set = set(cast(list[int], d["circuit_25_neurons"]))
        r_val = float(cast(tuple[float, float], pearsonr(ai_score, c_score))[0])
        jacc = float(len(ai_set & c_set) / max(len(ai_set | c_set), 1))
        rows.append(
            {
                "dimension": d["dimension"],
                "circuit_score_r": round(r_val, 4),
                "jaccard_top25": round(jacc, 4),
            }
        )
    rows.sort(key=lambda r: abs(float(cast(Any, r["circuit_score_r"]))), reverse=True)
    return rows


def run_phase13_ai_attitudes(cache_dir: Path) -> Result[dict[str, object]]:
    """Run Phase 13: WRP AI attitudes core-periphery, quant test, and pre-AI ICA prediction."""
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
    ctry = ctry_base.merge(wrp_res.value, on="iso3", how="left")

    corrs = compute_ai_correlations(ctry)
    q_aug = eval_ai_as_quant_variable(ctry)
    ica_rows: list[dict[str, object]] = []
    for col, lbl in _AI_TARGETS:
        sub = ctry.dropna(subset=[col, "vdem_pc1", "log_gdp_pcap"]).reset_index(drop=True)
        if len(sub) < 30:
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

    ai_main = next((r for r in ica_rows if r["dimension"] == "ai_net_optimism"), ica_rows[0])
    overlap = _ai_circuit_overlap(
        ai_main, ctry, elig_cols, elig_idx, cache_dir / "results" / "cultural_circuits_phase11.json"
    )
    scatter_cols = [
        "iso3", "vdem_pc1", "log_gdp_pcap", "ai_net_optimism", "ai_help_ratio",
        "gmo_net_2019", "nuclear_net_2019", "wellcome_vaccines_safe", "ltowvs", "uai",
    ]
    sc_sub = ctry.dropna(subset=["ai_net_optimism", "vdem_pc1", "log_gdp_pcap"])
    sc_cols = [c for c in scatter_cols if c in sc_sub.columns]
    scatter = cast(pd.DataFrame, sc_sub[sc_cols]).to_dict(orient="records")

    payload: dict[str, object] = {
        "n_wrp_countries": len(wrp_res.value),
        "n_matched_ungd_countries": len(sc_sub),
        "circuit_ks": list(CIRCUIT_KS),
        "ai_correlations": [asdict(r) for r in corrs],
        "quant_augment_culture": [asdict(r) for r in q_aug],
        "pre_ai_ica_prediction": ica_rows,
        "ai_circuit_overlap": overlap,
        "country_scatter": scatter,
    }
    out_path = cache_dir / "results" / "ai_attitudes_phase13.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return Ok(payload)


def main() -> None:
    res = run_phase13_ai_attitudes(Path(".cache"))
    if isinstance(res, Err):
        raise SystemExit(f"[{res.stage}] {res.message}")
    d = res.value
    print(
        f"DONE Phase 13: WRP={d['n_wrp_countries']}, matched_UNGD={d['n_matched_ungd_countries']}"
    )
    print("Top correlations with AI net optimism:")
    for r in cast(list[dict[str, object]], d["ai_correlations"])[:10]:
        print(
            f"  {r['variable']:24s} n={r['n_countries']:3d} "
            f"rho={r['spearman_rho']:+.3f} (p={r['spearman_p']:.4f})"
        )
    print("Pre-AI (1970-2017) ICA predicting 2019-2021 tech attitudes:")
    for r in cast(list[dict[str, object]], d["pre_ai_ica_prediction"]):
        print(
            f"  {r['dimension']:20s} n={r['n_countries']:3d} Q={r['r2_quant']:+.3f} "
            f"ResF={r['r2_ica_on_resid_full']:+.3f} dR2={r['delta_r2_full']:+.3f}"
            f"[{r['ci_low']:+.3f},{r['ci_high']:+.3f}]"
        )
    print("AI attitudes added as strict quantitative variable:")
    for r in cast(list[dict[str, object]], d["quant_augment_culture"]):
        print(
            f"  {r['target_culture']:24s} n={r['n_countries']:3d} "
            f"Q15={r['r2_quant_15']:+.3f}->+{r['delta_r2']:+.3f}"
            f"[{r['ci_low']:+.3f},{r['ci_high']:+.3f}]"
        )


if __name__ == "__main__":
    main()
