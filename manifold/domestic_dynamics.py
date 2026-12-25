"""Phase 12B: Domestic technocratic (Central Bank) and parliamentary lead-lag dynamics."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.decomposition import PCA

from manifold.benchmarks import demean_two_way
from manifold.cultural_manifold import StrArray, build_quant_state_frame
from manifold.panel import DEFAULT_SEED, load_state_panel
from manifold.types import Err, FloatArray, IntArray, Ok, Result

_CB_HORIZONS: tuple[int, ...] = (1, 2, 3)


def _str_array(values: list[object]) -> StrArray:
    return np.asarray([str(v) for v in values], dtype=np.str_)


def _trailing_matrix_diff(
    countries: tuple[str, ...],
    years: IntArray,
    mat: FloatArray,
    lag: int = 1,
) -> FloatArray:
    idx_map = {(countries[i], int(years[i])): i for i in range(len(years))}
    out = np.full_like(mat, np.nan, dtype=np.float64)
    for i in range(len(years)):
        c, y = countries[i], int(years[i])
        if all((c, y - s) in idx_map for s in range(lag + 1)):
            out[i] = mat[i] - mat[idx_map[(c, y - lag)]]
    return out


def _add_lead_lag_shifts(df: pd.DataFrame, col: str) -> pd.DataFrame:
    out = df.copy()
    grp = out.groupby("iso3", sort=False)
    prev_yr = grp["year"].shift(1)
    prev_val = grp[col].shift(1)
    out[f"{col}_d1_back"] = np.where(out["year"] - prev_yr == 1, out[col] - prev_val, np.nan)
    for k in _CB_HORIZONS:
        fut_yr = grp["year"].shift(-k)
        fut_val = grp[col].shift(-k)
        out[f"{col}_dfut_{k}"] = np.where(fut_yr - out["year"] == k, fut_val - out[col], np.nan)
    return out


def _ols_std_beta_and_boot(
    y: FloatArray,
    x_main: FloatArray,
    x_ctrl1: FloatArray,
    x_ctrl2: FloatArray,
    clusters: StrArray,
    *,
    n_boot: int = 1000,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float, float, float]:
    mask = np.isfinite(y) & np.isfinite(x_main) & np.isfinite(x_ctrl1) & np.isfinite(x_ctrl2)
    yv, xm, c1, c2, cl = y[mask], x_main[mask], x_ctrl1[mask], x_ctrl2[mask], clusters[mask]
    if len(yv) < 40 or float(np.std(yv)) < 1e-12 or float(np.std(xm)) < 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    xs = (xm - xm.mean()) / xm.std()
    ys = (yv - yv.mean()) / yv.std()
    c1s = (c1 - c1.mean()) / max(float(c1.std()), 1e-12)
    c2s = (c2 - c2.mean()) / max(float(c2.std()), 1e-12)
    dmat = np.column_stack([np.ones(len(ys)), xs, c1s, c2s])
    beta = float(np.linalg.lstsq(dmat, ys, rcond=None)[0][1])
    uniq = np.unique(cl)
    idx_map = [np.flatnonzero(cl == c) for c in uniq]
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([idx_map[int(i)] for i in chosen])
        boots[b] = float(np.linalg.lstsq(dmat[idx], ys[idx], rcond=None)[0][1])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p_two = float(2.0 * min((boots <= 0.0).mean(), (boots >= 0.0).mean()))
    return beta, float(lo), float(hi), min(1.0, p_two)


@dataclass(frozen=True, slots=True)
class DomesticLeadLagRow:
    """Bidirectional two-way FE lead-lag estimate on Central Bank panel."""

    text_series: str
    macro_target: str
    direction: str
    horizon: int
    n_obs: int
    n_countries: int
    beta_std: float
    ci_low: float
    ci_high: float
    p_boot: float


def _safe_r(x: FloatArray, y: FloatArray) -> tuple[float, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 8 or float(np.std(x[mask])) < 1e-12 or float(np.std(y[mask])) < 1e-12:
        return 0.0, 1.0
    res = cast(tuple[float, float], pearsonr(x[mask], y[mask]))
    return float(res[0]), float(res[1])


def _demean_series_col(df: pd.DataFrame, col: str) -> FloatArray:
    raw = df[col].to_numpy(dtype=np.float64)
    isos = [str(x) for x in df["iso3"].tolist()]
    yrs = df["year"].to_numpy(dtype=np.int64)
    mask = np.isfinite(raw)
    out = np.full(len(raw), np.nan, dtype=np.float64)
    if int(mask.sum()) > 12:
        sub_iso = [isos[int(i)] for i in np.flatnonzero(mask)]
        out[mask] = demean_two_way(raw[mask], sub_iso, yrs[mask])
    return out


def _eval_cb_pair(
    panel: pd.DataFrame,
    text_col: str,
    target_col: str,
    horizon: int,
) -> tuple[DomesticLeadLagRow, DomesticLeadLagRow]:
    iso_arr = _str_array(panel["iso3"].tolist())
    tf = f"{text_col}_fe"
    mf = f"{target_col}_fe"
    # Text -> Macro
    y_tm = panel[f"{mf}_dfut_{horizon}"].to_numpy(dtype=np.float64)
    x_tm = panel[f"{tf}_d1_back"].to_numpy(dtype=np.float64)
    c1_tm = panel[mf].to_numpy(dtype=np.float64)
    c2_tm = panel[f"{mf}_d1_back"].to_numpy(dtype=np.float64)
    m_tm = np.isfinite(y_tm) & np.isfinite(x_tm) & np.isfinite(c1_tm) & np.isfinite(c2_tm)
    b1, lo1, hi1, p1 = _ols_std_beta_and_boot(y_tm, x_tm, c1_tm, c2_tm, iso_arr)
    # Macro -> Text
    y_mt = panel[f"{tf}_dfut_{horizon}"].to_numpy(dtype=np.float64)
    x_mt = panel[f"{mf}_d1_back"].to_numpy(dtype=np.float64)
    c1_mt = panel[tf].to_numpy(dtype=np.float64)
    c2_mt = panel[f"{tf}_d1_back"].to_numpy(dtype=np.float64)
    m_mt = np.isfinite(y_mt) & np.isfinite(x_mt) & np.isfinite(c1_mt) & np.isfinite(c2_mt)
    b2, lo2, hi2, p2 = _ols_std_beta_and_boot(y_mt, x_mt, c1_mt, c2_mt, iso_arr)
    r_tm = DomesticLeadLagRow(
        text_series=text_col, macro_target=target_col, direction="cb_to_target",
        horizon=horizon, n_obs=int(m_tm.sum()), n_countries=len(np.unique(iso_arr[m_tm])),
        beta_std=round(b1, 4), ci_low=round(lo1, 4), ci_high=round(hi1, 4), p_boot=round(p1, 4),
    )
    r_mt = DomesticLeadLagRow(
        text_series=text_col, macro_target=target_col, direction="target_to_cb",
        horizon=horizon, n_obs=int(m_mt.sum()), n_countries=len(np.unique(iso_arr[m_mt])),
        beta_std=round(b2, 4), ci_low=round(lo2, 4), ci_high=round(hi2, 4), p_boot=round(p2, 4),
    )
    return r_tm, r_mt


def build_cb_fe_panel(cb_ica: pd.DataFrame, qdf: pd.DataFrame) -> pd.DataFrame:
    """Build two-way demeaned Central Bank ICA PC1..3 + velocity panel aligned with macro/VDem."""
    ica_cols = [c for c in cb_ica.columns if c.startswith("ica_")]
    merged = (
        cb_ica.merge(qdf, on=["iso3", "year"], how="inner")
        .sort_values(["iso3", "year"])
        .reset_index(drop=True)
    )
    x_cb = merged[ica_cols].to_numpy(dtype=np.float64)
    pcs = np.asarray(PCA(n_components=3, random_state=DEFAULT_SEED).fit_transform(x_cb), np.float64)
    panel = cast(pd.DataFrame, merged[["iso3", "year", "cpi", "log_gdp_pcap", "vdem_pc1"]].copy())
    for j in range(3):
        panel[f"cb_pc{j + 1}"] = pcs[:, j]
    isos = tuple(str(x) for x in panel["iso3"].tolist())
    yrs: IntArray = panel["year"].to_numpy(dtype=np.int64)
    d1 = _trailing_matrix_diff(isos, yrs, pcs, lag=1)
    ok = np.all(np.isfinite(d1), axis=1)
    panel["cb_vel"] = np.where(
        ok, np.log1p(np.linalg.norm(np.nan_to_num(d1, nan=0.0), axis=1)), np.nan
    )
    all_cols = ["cb_pc1", "cb_pc2", "cb_pc3", "cb_vel", "cpi", "log_gdp_pcap", "vdem_pc1"]
    for col in all_cols:
        panel[f"{col}_fe"] = _demean_series_col(panel, col)
    for col in all_cols:
        panel = _add_lead_lag_shifts(panel, f"{col}_fe")
    return panel


def eval_parlasent_zero_shot_circuits(
    parla_ica: pd.DataFrame,
    qdf: pd.DataFrame,
    circuits_json_path: Path,
) -> list[dict[str, object]]:
    """Evaluate UNGD-trained K=15 cultural circuits zero-shot on parliamentary debates."""
    if not circuits_json_path.exists():
        return []
    p11 = json.loads(circuits_json_path.read_text(encoding="utf-8"))
    ica_cols = [c for c in parla_ica.columns if c.startswith("ica_")]
    merged = parla_ica.merge(qdf, on=["iso3", "year"], how="left")
    x_p = merged[ica_cols].to_numpy(dtype=np.float64)
    vdem = merged["vdem_pc1"].to_numpy(dtype=np.float64)
    speed = merged["s_1"].to_numpy(dtype=np.float64)
    rows: list[dict[str, object]] = []
    for dim_info in cast(list[dict[str, object]], p11["dimensions"])[:8]:
        c_ids = [int(cast(Any, i)) for i in cast(list[object], dim_info["circuit_15_neurons"])]
        c_w = np.asarray(
            [float(cast(Any, w)) for w in cast(list[object], dim_info["circuit_15_weights"])],
            dtype=np.float64,
        )
        score = np.asarray(x_p[:, c_ids] @ c_w, dtype=np.float64)
        rv, pv = _safe_r(score, vdem)
        rs, ps = _safe_r(score, speed)
        rows.append(
            {
                "dimension": dim_info["dimension"],
                "n_docs": len(merged),
                "n_countries": int(merged["iso3"].nunique()),
                "r_vdem_pc1": round(rv, 4),
                "p_vdem_pc1": round(pv, 4),
                "r_kinetic_s1": round(rs, 4),
                "p_kinetic_s1": round(ps, 4),
            }
        )
    return rows


def run_domestic_dynamics(cache_dir: Path) -> Result[dict[str, object]]:
    """Run Phase 12B domestic Central Bank lead-lag and parliamentary circuit transfer."""
    panel_res = load_state_panel(cache_dir / "panel.parquet", cache_dir / "features.json")
    if isinstance(panel_res, Err):
        return panel_res
    qdf = build_quant_state_frame(
        panel_res.value,
        cache_dir / "sources" / "worldbank.parquet",
        cache_dir / "sources" / "citizen_attitudes.parquet",
    )
    cb_ica = pd.read_parquet(cache_dir / "ica" / "central_bank_ica.parquet")
    fe = build_cb_fe_panel(cb_ica, qdf)
    cb_rows: list[DomesticLeadLagRow] = []
    for ts in ("cb_pc1", "cb_pc2", "cb_vel"):
        for tg in ("cpi", "log_gdp_pcap", "vdem_pc1"):
            for k in _CB_HORIZONS:
                r1, r2 = _eval_cb_pair(fe, ts, tg, k)
                cb_rows.extend([r1, r2])
    parla_ica = pd.read_parquet(cache_dir / "ica" / "parlasent_ica.parquet")
    parla_rows = eval_parlasent_zero_shot_circuits(
        parla_ica, qdf, cache_dir / "results" / "cultural_circuits_phase11.json"
    )
    payload: dict[str, object] = {
        "n_cb_rows": len(fe),
        "n_cb_countries": int(fe["iso3"].nunique()),
        "cb_lead_lag": [asdict(r) for r in cb_rows],
        "parlasent_zero_shot_circuits": parla_rows,
    }
    out_path = cache_dir / "results" / "domestic_dynamics_phase12.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return Ok(payload)


def main() -> None:
    res = run_domestic_dynamics(Path(".cache"))
    if isinstance(res, Err):
        raise SystemExit(f"[{res.stage}] {res.message}")
    d = res.value
    print(f"DONE Phase 12B: CB n={d['n_cb_rows']} ({d['n_cb_countries']} countries)")
    print("Significant CB lead-lag pairs (95% CI excludes 0):")
    for r in cast(list[dict[str, object]], d["cb_lead_lag"]):
        lo = float(cast(Any, r["ci_low"]))
        hi = float(cast(Any, r["ci_high"]))
        if lo > 0 or hi < 0:
            print(
                f"  {r['text_series']:7s} <-> {r['macro_target']:12s} {r['direction']:13s} "
                f"k={r['horizon']} n={r['n_obs']} beta={r['beta_std']:+.3f} "
                f"[{lo:+.3f},{hi:+.3f}] p={r['p_boot']:.3f}"
            )
    print("ParlaSent zero-shot cultural circuits:")
    for r in cast(list[dict[str, object]], d["parlasent_zero_shot_circuits"]):
        print(
            f"  {r['dimension']:22s} r_vdem={r['r_vdem_pc1']:+.3f}(p={r['p_vdem_pc1']:.3f}) "
            f"r_s1={r['r_kinetic_s1']:+.3f}(p={r['p_kinetic_s1']:.3f})"
        )


if __name__ == "__main__":
    main()
