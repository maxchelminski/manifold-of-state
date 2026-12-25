"""Orthogonal cultural manifold recovery, lead-lag dynamics, and historical case studies."""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from io import StringIO
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler

from manifold.atlas import compute_event_targets, compute_past_changes, regime_base_rates
from manifold.benchmarks import (
    cluster_bootstrap_delta_auc,
    cluster_bootstrap_delta_brier,
    demean_two_way,
)
from manifold.panel import (
    DEFAULT_SEED,
    FORECAST_MIN_FEATURE_COV,
    FORECAST_MIN_STATE_COV,
    finite_matrix,
    fit_balanced_scaler,
    load_state_panel,
    scaler_coverage,
    transform_balanced,
)
from manifold.types import Err, FloatArray, IntArray, Ok, Result, StatePanel

StrArray = npt.NDArray[np.str_]

HOFSTEDE_CSV_URL = (
    "https://raw.githubusercontent.com/plotly/datasets/master/hofstede-cultural-dimensions.csv"
)
HOFSTEDE_DIMS: tuple[str, ...] = ("pdi", "idv", "mas", "uai", "ltowvs", "ivr")
TIME_VARYING_CULTURE_DIMS: tuple[str, ...] = ("interpersonal_trust", "cantril_ladder")
QUANT_COLS: tuple[str, ...] = (
    "vdem_pc1",
    "vdem_pc2",
    "vdem_pc3",
    "vdem_pc4",
    "vdem_pc5",
    "vdem_pc6",
    "vdem_pc7",
    "vdem_pc8",
    "vdem_pc9",
    "vdem_pc10",
    "regime",
    "log_gdp_pcap",
    "life_expectancy",
    "gini",
    "cpi",
)
CASE_STUDY_ISOS: tuple[str, ...] = ("IRN", "VEN", "TUR", "RUS", "ZAF", "POL")
N_BOOTSTRAP = 1000
_RIDGE_ALPHAS: FloatArray = np.asarray(np.logspace(-1.0, 5.0, 13), dtype=np.float64)
_LEAD_LAG_HORIZONS: tuple[int, ...] = (1, 2, 3, 5)
_ERROR_CUTOFFS: tuple[int, ...] = (1995, 2000, 2005, 2010)
_SERIES_NAMES: tuple[str, ...] = (
    "rhet_690",
    "rhet_1327",
    "rhet_comp",
    "orth_pc1",
    "orth_pc2",
    "orth_vel",
)
_ORTH_ERR_COLS: tuple[str, ...] = (
    "orth_pc1",
    "orth_pc2",
    "orth_pc3",
    "orth_pc4",
    "orth_pc5",
    "orth_vel",
)

SKIP_HOFSTEDE_CTRS: frozenset[str] = frozenset(
    {"AFE", "AFW", "ARA", "BEF", "BEN", "CAF", "GEE", "SAW", "SWF", "SWG"}
)
HOFSTEDE_CTR_TO_ISO3: dict[str, str] = {
    "ALB": "ALB",
    "ALG": "DZA",
    "AND": "AND",
    "ARG": "ARG",
    "ARM": "ARM",
    "AUL": "AUS",
    "AUT": "AUT",
    "AZE": "AZE",
    "BAN": "BGD",
    "BEL": "BEL",
    "BLR": "BLR",
    "BOS": "BIH",
    "BRA": "BRA",
    "BUF": "BFA",
    "BUL": "BGR",
    "CAN": "CAN",
    "CHI": "CHN",
    "CHL": "CHL",
    "COL": "COL",
    "COS": "CRI",
    "CRO": "HRV",
    "CYP": "CYP",
    "CZE": "CZE",
    "DEN": "DNK",
    "DOM": "DOM",
    "ECA": "ECU",
    "EGY": "EGY",
    "EST": "EST",
    "ETH": "ETH",
    "FIN": "FIN",
    "FRA": "FRA",
    "GBR": "GBR",
    "GEO": "GEO",
    "GER": "DEU",
    "GHA": "GHA",
    "GRE": "GRC",
    "GUA": "GTM",
    "HOK": "HKG",
    "HUN": "HUN",
    "ICE": "ISL",
    "IDO": "IDN",
    "IND": "IND",
    "IRA": "IRN",
    "IRE": "IRL",
    "IRQ": "IRQ",
    "ISR": "ISR",
    "ITA": "ITA",
    "JAM": "JAM",
    "JOR": "JOR",
    "JPN": "JPN",
    "KOR": "KOR",
    "KYR": "KGZ",
    "LAT": "LVA",
    "LIT": "LTU",
    "LUX": "LUX",
    "MAC": "MKD",
    "MAL": "MYS",
    "MEX": "MEX",
    "MLI": "MLI",
    "MLT": "MLT",
    "MNG": "MNE",
    "MOL": "MDA",
    "MOR": "MAR",
    "NET": "NLD",
    "NIG": "NGA",
    "NOR": "NOR",
    "NZL": "NZL",
    "PAK": "PAK",
    "PAN": "PAN",
    "PER": "PER",
    "PHI": "PHL",
    "POL": "POL",
    "POR": "PRT",
    "PUE": "PRI",
    "ROM": "ROU",
    "RUS": "RUS",
    "RWA": "RWA",
    "SAL": "SLV",
    "SAU": "SAU",
    "SER": "SRB",
    "SIN": "SGP",
    "SLK": "SVK",
    "SLV": "SVN",
    "SPA": "ESP",
    "SUR": "SUR",
    "SWE": "SWE",
    "SWI": "CHE",
    "TAI": "TWN",
    "TAN": "TZA",
    "THA": "THA",
    "TRI": "TTO",
    "TUR": "TUR",
    "UGA": "UGA",
    "UKR": "UKR",
    "URU": "URY",
    "USA": "USA",
    "VEN": "VEN",
    "VIE": "VNM",
    "ZAM": "ZMB",
    "ZIM": "ZWE",
    "SAF": "ZAF",
}


@dataclass(frozen=True, slots=True)
class CulturalRecoveryRow:
    """Out-of-fold recovery metrics separating cultural text signal from GDP/V-Dem."""

    corpus: str
    dimension: str
    level: str
    n_obs: int
    n_countries: int
    r2_quant: float
    r2_ica_raw: float
    r2_tfidf_raw: float
    r2_ica_on_resid: float
    r2_tfidf_on_resid: float
    r2_quant_plus_ica: float
    delta_r2_ica_over_quant: float
    ci_low: float
    ci_high: float
    r2_quant_plus_tfidf: float
    delta_r2_tfidf_over_quant: float


@dataclass(frozen=True, slots=True)
class OrthogonalNeuronCandidate:
    """Candidate ICA neuron orthogonal to GDP/V-Dem and free of single-country artifacts."""

    neuron: int
    r_vdem_pc1: float
    r_log_gdp_pcap: float
    top1_country: str
    top1_country_share: float
    lag1_autocorr: float
    best_culture_dim: str
    best_culture_resid_r: float
    score: float


@dataclass(frozen=True, slots=True)
class LeadLagEstimate:
    """Bidirectional within-country lead-lag coefficient with country-clustered CI."""

    series: str
    direction: str
    horizon: int
    n_obs: int
    n_countries: int
    beta_std: float
    ci_low: float
    ci_high: float
    p_boot: float


def _r2_score_safe(y_true: FloatArray, y_pred: FloatArray) -> float:
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if denom <= 1e-12:
        return 0.0
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / denom)


def _safe_pearson(x: FloatArray, y: FloatArray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 5 or float(np.std(x[mask])) < 1e-12 or float(np.std(y[mask])) < 1e-12:
        return 0.0
    val = float(cast(tuple[float, float], pearsonr(x[mask], y[mask]))[0])
    return val if np.isfinite(val) else 0.0


def _opt_round(val: Any) -> float | None:
    if val is None or bool(pd.isna(val)):
        return None
    return round(float(val), 4)


def _str_array(values: Sequence[object]) -> StrArray:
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


def parse_hofstede_csv(csv_text: str) -> pd.DataFrame:
    """Parse semicolon-delimited Hofstede CSV and map sovereign rows to ISO3."""
    raw = pd.read_csv(StringIO(csv_text), sep=";", na_values=["#NULL!", "", "NA"])
    rows: list[dict[str, object]] = []
    for rec in raw.to_dict(orient="records"):
        ctr = str(rec["ctr"]).strip().upper()
        if ctr in SKIP_HOFSTEDE_CTRS:
            continue
        iso3 = HOFSTEDE_CTR_TO_ISO3.get(ctr)
        if iso3 is None:
            continue
        entry: dict[str, object] = {"iso3": iso3, "country": str(rec["country"]).strip()}
        for dim in HOFSTEDE_DIMS:
            val_raw = rec.get(dim)
            val_num = float(cast(Any, pd.to_numeric(val_raw, errors="coerce")))
            entry[dim] = val_num if np.isfinite(val_num) else np.nan
        rows.append(entry)
    out = pd.DataFrame(rows).drop_duplicates(subset=["iso3"], keep="first")
    return out.sort_values("iso3").reset_index(drop=True)


def fetch_hofstede_culture(cache_path: Path, *, force: bool = False) -> Result[pd.DataFrame]:
    """Load cached Hofstede cultural dimensions parquet or download from source URL."""
    if cache_path.exists() and not force:
        return Ok(pd.read_parquet(cache_path))
    try:
        req = urllib.request.Request(HOFSTEDE_CSV_URL, headers={"User-Agent": "manifold-research"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except OSError as exc:
        return Err(message=f"Failed to download Hofstede CSV: {exc}", stage="fetch_hofstede")
    frame = parse_hofstede_csv(text)
    if len(frame) < 60:
        return Err(message=f"Too few mapped Hofstede countries: {len(frame)}", stage="hofstede")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache_path, index=False)
    return Ok(frame)


def build_quant_state_frame(
    panel: StatePanel,
    wb_path: Path,
    attitudes_path: Path,
) -> pd.DataFrame:
    """Build aligned ISO3-year quantitative table with V-Dem PC1..10, speed, WB, and attitudes."""
    scaler = fit_balanced_scaler(
        panel.values,
        panel.feature_groups,
        min_feature_cov=FORECAST_MIN_FEATURE_COV,
        min_state_cov=FORECAST_MIN_STATE_COV,
    )
    x_bal = transform_balanced(scaler, panel.values)
    cov = scaler_coverage(scaler, panel.values)
    pca = PCA(n_components=10, random_state=DEFAULT_SEED)
    pca.fit(x_bal[cov >= FORECAST_MIN_STATE_COV])
    pcs = np.asarray(pca.transform(x_bal), dtype=np.float64)
    if _safe_pearson(pcs[:, 0], panel.regimes) < 0.0:
        pcs[:, 0] *= -1.0
    kept_idx = np.flatnonzero(scaler.keep).astype(np.int64)
    raw_d1, ok1 = compute_past_changes(panel, kept_idx, lag=1)
    raw_d3, ok3 = compute_past_changes(panel, kept_idx, lag=3)
    b1 = (finite_matrix(raw_d1) / scaler.scales) * scaler.weights
    b3 = (finite_matrix(raw_d3) / scaler.scales) * scaler.weights
    s1 = np.where(ok1, np.log1p(np.linalg.norm(np.nan_to_num(b1, nan=0.0), axis=1)), np.nan)
    s3 = np.where(ok3, np.log1p(np.linalg.norm(np.nan_to_num(b3, nan=0.0), axis=1)), np.nan)
    targets = compute_event_targets(panel, horizon=3)
    next3 = np.full(panel.n_rows, np.nan, dtype=np.float64)
    next3[targets.row_indices] = targets.events.astype(np.float64)
    data: dict[str, object] = {
        "iso3": [sc if sc is not None else "" for sc in panel.source_codes],
        "year": panel.years.astype(int),
        "regime": panel.regimes,
        "s_1": s1,
        "s_3": s3,
        "state_cov": cov,
        "next3_regime_change": next3,
    }
    for j in range(10):
        data[f"vdem_pc{j + 1}"] = pcs[:, j]
    qdf = pd.DataFrame(data)
    qdf = qdf[qdf["iso3"] != ""].copy()
    wb = pd.read_parquet(wb_path).copy()
    wb_gdp = wb["gdp_pcap_ppp"].to_numpy(dtype=np.float64)
    wb["log_gdp_pcap"] = np.log(np.where(wb_gdp > 0.0, wb_gdp, np.nan))
    wb = wb.rename(columns={"cpi_inflation": "cpi"})
    wb_sub = wb[["iso3", "year", "log_gdp_pcap", "life_expectancy", "gini", "cpi"]]
    att = pd.read_parquet(attitudes_path)[["iso3", "year", "interpersonal_trust", "cantril_ladder"]]
    return qdf.merge(wb_sub, on=["iso3", "year"], how="left").merge(
        att, on=["iso3", "year"], how="left"
    )


def _fit_predict_ridge(x_tr: FloatArray, y_tr: FloatArray, x_te: FloatArray) -> FloatArray:
    med = np.nanmedian(x_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    tr_fill = np.where(np.isfinite(x_tr), x_tr, med)
    te_fill = np.where(np.isfinite(x_te), x_te, med)
    scaler = StandardScaler()
    tr_s = np.asarray(scaler.fit_transform(tr_fill), dtype=np.float64)
    te_s = np.asarray(scaler.transform(te_fill), dtype=np.float64)
    model = RidgeCV(alphas=_RIDGE_ALPHAS)
    model.fit(tr_s, y_tr)
    return np.asarray(model.predict(te_s), dtype=np.float64)


def _fit_predict_tfidf(texts_tr: list[str], y_tr: FloatArray, texts_te: list[str]) -> FloatArray:
    vec = TfidfVectorizer(max_features=4000, sublinear_tf=True, min_df=2, ngram_range=(1, 2))
    x_tr = vec.fit_transform(texts_tr)
    x_te = vec.transform(texts_te)
    model = RidgeCV(alphas=_RIDGE_ALPHAS)
    model.fit(x_tr, y_tr)
    return np.asarray(model.predict(x_te), dtype=np.float64)


def bootstrap_delta_r2(
    y_true: FloatArray,
    pred_base: FloatArray,
    pred_aug: FloatArray,
    clusters: StrArray,
    *,
    n_boot: int = N_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float, float]:
    """Country-clustered bootstrap CI for R²(aug) - R²(base)."""
    point = _r2_score_safe(y_true, pred_aug) - _r2_score_safe(y_true, pred_base)
    uniq = np.unique(clusters)
    if len(uniq) < 5:
        return point, point, point
    rng = np.random.default_rng(seed)
    idx_map = [np.flatnonzero(clusters == c) for c in uniq]
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([idx_map[int(i)] for i in chosen])
        deltas[b] = _r2_score_safe(y_true[idx], pred_aug[idx]) - _r2_score_safe(
            y_true[idx], pred_base[idx]
        )
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return point, float(lo), float(hi)


def _cv_splits(groups: StrArray, is_country_level: bool) -> list[tuple[IntArray, IntArray]]:
    n_splits = min(5, len(np.unique(groups)))
    if is_country_level:
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=DEFAULT_SEED)
        return [(np.asarray(tr, np.int64), np.asarray(te, np.int64)) for tr, te in kf.split(groups)]
    gkf = GroupKFold(n_splits=n_splits)
    dummy = np.zeros(len(groups), dtype=np.float64)
    return [
        (np.asarray(tr, np.int64), np.asarray(te, np.int64))
        for tr, te in gkf.split(dummy, dummy, groups)
    ]


def _eval_single_culture_dim(
    corpus: str,
    dim: str,
    level: str,
    x_quant: FloatArray,
    x_ica: FloatArray,
    texts: list[str],
    y: FloatArray,
    groups: StrArray,
) -> CulturalRecoveryRow:
    n = len(y)
    splits = _cv_splits(groups, is_country_level=(level == "country"))
    p_quant = np.zeros(n, dtype=np.float64)
    p_ica_raw = np.zeros(n, dtype=np.float64)
    p_tfidf_raw = np.zeros(n, dtype=np.float64)
    p_ica_res = np.zeros(n, dtype=np.float64)
    p_tfidf_res = np.zeros(n, dtype=np.float64)
    y_res_oof = np.zeros(n, dtype=np.float64)
    for tr, te in splits:
        p_quant[te] = _fit_predict_ridge(x_quant[tr], y[tr], x_quant[te])
        tr_q_hat = _fit_predict_ridge(x_quant[tr], y[tr], x_quant[tr])
        y_tr_res = y[tr] - tr_q_hat
        y_res_oof[te] = y[te] - p_quant[te]
        p_ica_raw[te] = _fit_predict_ridge(x_ica[tr], y[tr], x_ica[te])
        p_ica_res[te] = _fit_predict_ridge(x_ica[tr], y_tr_res, x_ica[te])
        tr_texts = [texts[int(i)] for i in tr]
        te_texts = [texts[int(i)] for i in te]
        p_tfidf_raw[te] = _fit_predict_tfidf(tr_texts, y[tr], te_texts)
        p_tfidf_res[te] = _fit_predict_tfidf(tr_texts, y_tr_res, te_texts)
    p_q_ica = p_quant + p_ica_res
    p_q_tfidf = p_quant + p_tfidf_res
    delta_ica, ci_lo, ci_hi = bootstrap_delta_r2(y, p_quant, p_q_ica, groups)
    r2_q = _r2_score_safe(y, p_quant)
    r2_qt = _r2_score_safe(y, p_q_tfidf)
    return CulturalRecoveryRow(
        corpus=corpus,
        dimension=dim,
        level=level,
        n_obs=n,
        n_countries=len(np.unique(groups)),
        r2_quant=round(r2_q, 4),
        r2_ica_raw=round(_r2_score_safe(y, p_ica_raw), 4),
        r2_tfidf_raw=round(_r2_score_safe(y, p_tfidf_raw), 4),
        r2_ica_on_resid=round(_r2_score_safe(y_res_oof, p_ica_res), 4),
        r2_tfidf_on_resid=round(_r2_score_safe(y_res_oof, p_tfidf_res), 4),
        r2_quant_plus_ica=round(_r2_score_safe(y, p_q_ica), 4),
        delta_r2_ica_over_quant=round(delta_ica, 4),
        ci_low=round(ci_lo, 4),
        ci_high=round(ci_hi, 4),
        r2_quant_plus_tfidf=round(r2_qt, 4),
        delta_r2_tfidf_over_quant=round(r2_qt - r2_q, 4),
    )


def _join_texts(series: pd.Series) -> str:
    return " ".join(str(x)[:1500] for x in series.tolist())


def _aggregate_country_level(
    merged: pd.DataFrame,
    ica_cols: list[str],
    hofstede: pd.DataFrame,
) -> pd.DataFrame:
    agg_cols = list(QUANT_COLS) + ica_cols
    means = cast(pd.DataFrame, merged.groupby("iso3", as_index=False)[agg_cols].mean())
    grouped_txt = merged.groupby("iso3", as_index=False)["text"].agg(_join_texts)
    texts = cast(pd.DataFrame, grouped_txt)
    return means.merge(texts, on="iso3", how="inner").merge(
        hofstede[["iso3", *HOFSTEDE_DIMS]], on="iso3", how="inner"
    )


def run_cultural_recovery_experiment(
    merged: pd.DataFrame,
    ica_cols: list[str],
    hofstede: pd.DataFrame,
    corpus: str,
) -> list[CulturalRecoveryRow]:
    """Run Experiment 1: orthogonal cultural recovery beyond GDP and V-Dem."""
    results: list[CulturalRecoveryRow] = []
    country_df = _aggregate_country_level(merged, ica_cols, hofstede)
    for dim in HOFSTEDE_DIMS:
        sub = country_df.dropna(subset=[dim, "vdem_pc1", "log_gdp_pcap"]).reset_index(drop=True)
        if len(sub) < 20:
            continue
        results.append(
            _eval_single_culture_dim(
                corpus=corpus,
                dim=dim,
                level="country",
                x_quant=sub[list(QUANT_COLS)].to_numpy(dtype=np.float64),
                x_ica=sub[ica_cols].to_numpy(dtype=np.float64),
                texts=[str(t) for t in sub["text"].tolist()],
                y=sub[dim].to_numpy(dtype=np.float64),
                groups=_str_array(sub["iso3"].tolist()),
            )
        )
    for dim in TIME_VARYING_CULTURE_DIMS:
        sub = merged.dropna(subset=[dim, "vdem_pc1", "log_gdp_pcap"]).reset_index(drop=True)
        if int(sub["iso3"].nunique()) < 20 or len(sub) < 40:
            continue
        results.append(
            _eval_single_culture_dim(
                corpus=corpus,
                dim=dim,
                level="country_year",
                x_quant=sub[list(QUANT_COLS)].to_numpy(dtype=np.float64),
                x_ica=sub[ica_cols].to_numpy(dtype=np.float64),
                texts=[str(t)[:2500] for t in sub["text"].tolist()],
                y=sub[dim].to_numpy(dtype=np.float64),
                groups=_str_array(sub["iso3"].tolist()),
            )
        )
    return results


def orthogonalize_matrix_against_quant(x_mat: FloatArray, x_quant: FloatArray) -> FloatArray:
    """Residualize each column of x_mat against standardized quantitative coordinates (OLS)."""
    med = np.nanmedian(x_quant, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    q_fill = np.where(np.isfinite(x_quant), x_quant, med)
    q_s = np.asarray(StandardScaler().fit_transform(q_fill), dtype=np.float64)
    design = np.column_stack([np.ones(len(q_s), dtype=np.float64), q_s])
    coef, *_ = np.linalg.lstsq(design, x_mat, rcond=None)
    return np.asarray(x_mat - design @ coef, dtype=np.float64)


def _lag1_within_country(values: FloatArray, iso3: StrArray, years: IntArray) -> FloatArray:
    prev_mask = np.zeros(len(years), dtype=bool)
    prev_idx = np.zeros(len(years), dtype=np.int64)
    for i in range(1, len(years)):
        if iso3[i] == iso3[i - 1] and int(years[i]) - int(years[i - 1]) == 1:
            prev_mask[i] = True
            prev_idx[i] = i - 1
    if not bool(prev_mask.any()):
        return np.zeros(values.shape[1], dtype=np.float64)
    cur = values[prev_mask]
    prv = values[prev_idx[prev_mask]]
    cur_c = cur - cur.mean(axis=0)
    prv_c = prv - prv.mean(axis=0)
    denom = np.sqrt((cur_c**2).sum(axis=0) * (prv_c**2).sum(axis=0))
    return np.asarray(np.where(denom > 1e-12, (cur_c * prv_c).sum(axis=0) / denom, 0.0), np.float64)


def _compute_hofstede_country_residuals(
    country_df: pd.DataFrame,
) -> dict[str, tuple[StrArray, FloatArray]]:
    out: dict[str, tuple[StrArray, FloatArray]] = {}
    for dim in HOFSTEDE_DIMS:
        sub = country_df.dropna(subset=[dim, "vdem_pc1", "log_gdp_pcap"]).reset_index(drop=True)
        if len(sub) < 30:
            continue
        xq = sub[list(QUANT_COLS)].to_numpy(dtype=np.float64)
        yv = sub[dim].to_numpy(dtype=np.float64)
        yhat = _fit_predict_ridge(xq, yv, xq)
        out[dim] = (_str_array(sub["iso3"].tolist()), np.asarray(yv - yhat, dtype=np.float64))
    return out


def discover_orthogonal_neurons(
    merged: pd.DataFrame,
    ica_cols: list[str],
    hofstede: pd.DataFrame,
    *,
    max_abs_corr: float = 0.08,
    max_top1_share: float = 0.15,
    top_k: int = 6,
) -> tuple[list[OrthogonalNeuronCandidate], FloatArray]:
    """Find non-entity ICA neurons orthogonal to GDP/V-Dem with high persistence/culture signal."""
    ordered = merged.sort_values(["iso3", "year"]).reset_index(drop=True)
    x_raw = ordered[ica_cols].to_numpy(dtype=np.float64)
    x_quant = ordered[list(QUANT_COLS)].to_numpy(dtype=np.float64)
    z_orth = orthogonalize_matrix_against_quant(x_raw, x_quant)
    iso3 = _str_array(ordered["iso3"].tolist())
    years = ordered["year"].to_numpy(dtype=np.int64)
    lag1 = _lag1_within_country(z_orth, iso3, years)
    vdem_pc1 = ordered["vdem_pc1"].to_numpy(dtype=np.float64)
    log_gdp = ordered["log_gdp_pcap"].to_numpy(dtype=np.float64)
    res_map = _compute_hofstede_country_residuals(
        _aggregate_country_level(ordered, ica_cols, hofstede)
    )
    z_df = pd.DataFrame(z_orth, columns=cast(Any, ica_cols))
    z_df["iso3"] = iso3
    z_means = cast(pd.DataFrame, z_df.groupby("iso3", as_index=False)[ica_cols].mean()).set_index(
        "iso3"
    )
    top_n = min(100, len(iso3))
    cands: list[OrthogonalNeuronCandidate] = []
    for j, col_name in enumerate(ica_cols):
        col = z_orth[:, j]
        rv, rg = _safe_pearson(col, vdem_pc1), _safe_pearson(col, log_gdp)
        if abs(rv) >= max_abs_corr or abs(rg) >= max_abs_corr:
            continue
        top_idx = np.argpartition(np.abs(col), -top_n)[-top_n:]
        vals, counts = np.unique(iso3[top_idx], return_counts=True)
        best_c = int(np.argmax(counts))
        share = float(counts[best_c] / float(top_n))
        if share >= max_top1_share:
            continue
        best_dim, best_r = _best_culture_residual_corr(z_means, col_name, res_map)
        score = float(max(0.0, float(lag1[j])) + 0.5 * abs(best_r))
        cands.append(
            OrthogonalNeuronCandidate(
                neuron=j,
                r_vdem_pc1=round(rv, 4),
                r_log_gdp_pcap=round(rg, 4),
                top1_country=str(vals[best_c]),
                top1_country_share=round(share, 3),
                lag1_autocorr=round(float(lag1[j]), 4),
                best_culture_dim=best_dim,
                best_culture_resid_r=round(best_r, 4),
                score=round(score, 4),
            )
        )
    cands.sort(key=lambda c: c.score, reverse=True)
    return cands[:top_k], z_orth


def _best_culture_residual_corr(
    z_means: pd.DataFrame,
    col_name: str,
    res_map: dict[str, tuple[StrArray, FloatArray]],
) -> tuple[str, float]:
    best_dim, best_r = "none", 0.0
    for dim, (c_isos, c_res) in res_map.items():
        zm = z_means.reindex(c_isos.tolist())[col_name].to_numpy(dtype=np.float64)
        rc = _safe_pearson(zm, c_res)
        if abs(rc) > abs(best_r):
            best_dim, best_r = dim, rc
    return best_dim, best_r


def _ols_std_beta_and_boot(
    y: FloatArray,
    x_main: FloatArray,
    x_ctrl1: FloatArray,
    x_ctrl2: FloatArray,
    clusters: StrArray,
    *,
    n_boot: int = N_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float, float, float]:
    mask = np.isfinite(y) & np.isfinite(x_main) & np.isfinite(x_ctrl1) & np.isfinite(x_ctrl2)
    yv, xm, c1, c2, cl = y[mask], x_main[mask], x_ctrl1[mask], x_ctrl2[mask], clusters[mask]
    if len(yv) < 50 or float(np.std(yv)) < 1e-12 or float(np.std(xm)) < 1e-12:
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


def _add_lead_lag_shifts(df: pd.DataFrame, col: str) -> pd.DataFrame:
    out = df.copy()
    grp = out.groupby("iso3", sort=False)
    prev_yr = grp["year"].shift(1)
    prev_val = grp[col].shift(1)
    out[f"{col}_d1_back"] = np.where(out["year"] - prev_yr == 1, out[col] - prev_val, np.nan)
    for k in _LEAD_LAG_HORIZONS:
        fut_yr = grp["year"].shift(-k)
        fut_val = grp[col].shift(-k)
        out[f"{col}_dfut_{k}"] = np.where(fut_yr - out["year"] == k, fut_val - out[col], np.nan)
    return out


def _build_fe_lead_lag_panel(ordered: pd.DataFrame, z_orth: FloatArray) -> pd.DataFrame:
    pca = PCA(n_components=5, random_state=DEFAULT_SEED)
    z_pcs = np.asarray(pca.fit_transform(z_orth), dtype=np.float64)
    panel = cast(pd.DataFrame, ordered[["iso3", "year", "vdem_pc1", "s_1"]].copy())
    panel["rhet_690"] = ordered["ica_0690"].to_numpy(dtype=np.float64)
    panel["rhet_1327"] = ordered["ica_1327"].to_numpy(dtype=np.float64)
    panel["rhet_1631"] = ordered["ica_1631"].to_numpy(dtype=np.float64)
    panel["rhet_comp"] = (panel["rhet_690"] + panel["rhet_1327"] + panel["rhet_1631"]) / 3.0
    for j in range(5):
        panel[f"orth_pc{j + 1}"] = z_pcs[:, j]
    isos = tuple(str(x) for x in ordered["iso3"].tolist())
    years_arr = ordered["year"].to_numpy(dtype=np.int64)
    d_z = _trailing_matrix_diff(isos, years_arr, z_pcs, lag=1)
    ok = np.all(np.isfinite(d_z), axis=1)
    panel["orth_vel"] = np.where(
        ok, np.log1p(np.linalg.norm(np.nan_to_num(d_z, nan=0.0), axis=1)), np.nan
    )
    for col in ["vdem_pc1", *_SERIES_NAMES]:
        raw = panel[col].to_numpy(dtype=np.float64)
        mask = np.isfinite(raw)
        dm = np.full(len(raw), np.nan, dtype=np.float64)
        if int(mask.sum()) > 10:
            sub_isos = [isos[int(i)] for i in np.flatnonzero(mask)]
            dm[mask] = demean_two_way(raw[mask], sub_isos, years_arr[mask])
        panel[f"{col}_fe"] = dm
    panel = _add_lead_lag_shifts(panel, "vdem_pc1_fe")
    for col in _SERIES_NAMES:
        panel = _add_lead_lag_shifts(panel, f"{col}_fe")
    return panel


def _single_lead_lag(
    panel: pd.DataFrame,
    iso3_arr: StrArray,
    series: str,
    direction: str,
    horizon: int,
) -> LeadLagEstimate:
    sc = f"{series}_fe"
    if direction == "culture_to_inst":
        y = panel[f"vdem_pc1_fe_dfut_{horizon}"].to_numpy(dtype=np.float64)
        xm = panel[f"{sc}_d1_back"].to_numpy(dtype=np.float64)
        c1 = panel["vdem_pc1_fe"].to_numpy(dtype=np.float64)
        c2 = panel["vdem_pc1_fe_d1_back"].to_numpy(dtype=np.float64)
    else:
        y = panel[f"{sc}_dfut_{horizon}"].to_numpy(dtype=np.float64)
        xm = panel["vdem_pc1_fe_d1_back"].to_numpy(dtype=np.float64)
        c1 = panel[sc].to_numpy(dtype=np.float64)
        c2 = panel[f"{sc}_d1_back"].to_numpy(dtype=np.float64)
    mask = np.isfinite(y) & np.isfinite(xm) & np.isfinite(c1) & np.isfinite(c2)
    b, lo, hi, pv = _ols_std_beta_and_boot(y, xm, c1, c2, iso3_arr)
    return LeadLagEstimate(
        series=series,
        direction=direction,
        horizon=horizon,
        n_obs=int(mask.sum()),
        n_countries=len(np.unique(iso3_arr[mask])),
        beta_std=round(b, 4),
        ci_low=round(lo, 4),
        ci_high=round(hi, 4),
        p_boot=round(pv, 4),
    )


def run_bidirectional_lead_lag(
    ordered: pd.DataFrame,
    z_orth: FloatArray,
) -> tuple[list[LeadLagEstimate], pd.DataFrame]:
    """Run Experiment 3: bidirectional lead-lag regressions on two-way demeaned series."""
    panel = _build_fe_lead_lag_panel(ordered, z_orth)
    iso3_arr = _str_array(panel["iso3"].tolist())
    estimates: list[LeadLagEstimate] = []
    for s in _SERIES_NAMES:
        for k in _LEAD_LAG_HORIZONS:
            estimates.append(_single_lead_lag(panel, iso3_arr, s, "culture_to_inst", k))
            estimates.append(_single_lead_lag(panel, iso3_arr, s, "inst_to_culture", k))
    return estimates, panel


def _scale_pair(x_tr: FloatArray, x_te: FloatArray) -> tuple[FloatArray, FloatArray]:
    med = np.nanmedian(x_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    scaler = StandardScaler()
    tr_s = np.asarray(scaler.fit_transform(np.where(np.isfinite(x_tr), x_tr, med)), np.float64)
    te_s = np.asarray(scaler.transform(np.where(np.isfinite(x_te), x_te, med)), np.float64)
    return tr_s, te_s


def _run_error_explanation(ordered: pd.DataFrame, panel: pd.DataFrame) -> dict[str, object]:
    """Test whether orthogonal cultural coordinates + velocity explain vdem_kinetic errors."""
    df = cast(
        pd.DataFrame,
        ordered[["iso3", "year", "regime", "s_1", "s_3", "next3_regime_change"]].copy(),
    )
    for c in _ORTH_ERR_COLS:
        df[c] = panel[c].to_numpy(dtype=np.float64)
    df = df.dropna(subset=["regime", "s_1", "s_3", "next3_regime_change"]).reset_index(drop=True)
    years = df["year"].to_numpy(dtype=np.int64)
    y_all = df["next3_regime_change"].to_numpy(dtype=np.int64)
    reg_all = df["regime"].to_numpy(dtype=np.int64)
    iso_all = _str_array(df["iso3"].tolist())
    xq = df[["regime", "s_1", "s_3"]].to_numpy(dtype=np.float64)
    xo = df[list(_ORTH_ERR_COLS)].to_numpy(dtype=np.float64)
    y_l, cl_l, pb_l, pa_l = _chronological_error_preds(years, y_all, reg_all, iso_all, xq, xo)
    y_ev = np.concatenate(y_l)
    cl_tup = tuple(str(x) for x in np.concatenate(cl_l).tolist())
    pb, pa = np.concatenate(pb_l), np.concatenate(pa_l)
    db = cluster_bootstrap_delta_brier(y_ev, pb, pa, cl_tup)
    da = cluster_bootstrap_delta_auc(y_ev, pb, pa, cl_tup)
    return {
        "n_obs": len(y_ev),
        "n_events": int(y_ev.sum()),
        "n_countries": len(set(cl_tup)),
        "brier_vdem_kinetic": round(float(brier_score_loss(y_ev, pb)), 5),
        "auc_vdem_kinetic": round(float(roc_auc_score(y_ev, pb)), 5),
        "brier_plus_orth_culture": round(float(brier_score_loss(y_ev, pa)), 5),
        "auc_plus_orth_culture": round(float(roc_auc_score(y_ev, pa)), 5),
        "delta_brier": {"point": round(db.estimate, 5), "ci_low": round(db.ci_low, 5),
                        "ci_high": round(db.ci_high, 5)},
        "delta_auc": {"point": round(da.estimate, 5), "ci_low": round(da.ci_low, 5),
                      "ci_high": round(da.ci_high, 5)},
    }


def _chronological_error_preds(
    years: IntArray,
    y_all: IntArray,
    reg_all: IntArray,
    iso_all: StrArray,
    xq: FloatArray,
    xo: FloatArray,
) -> tuple[list[IntArray], list[StrArray], list[FloatArray], list[FloatArray]]:
    y_l: list[IntArray] = []
    cl_l: list[StrArray] = []
    pb_l: list[FloatArray] = []
    pa_l: list[FloatArray] = []
    for cutoff in _ERROR_CUTOFFS:
        tr = years + 3 <= cutoff
        te = (years > cutoff) & (years <= cutoff + 5)
        if int(tr.sum()) < 200 or int(te.sum()) < 100:
            continue
        p_reg = regime_base_rates(reg_all[tr], y_all[tr], reg_all[te])
        q_tr, q_te = _scale_pair(xq[tr], xq[te])
        o_tr, o_te = _scale_pair(xo[tr], xo[te])
        mq = LogisticRegression(C=0.2, max_iter=1000).fit(q_tr, y_all[tr])
        ma = LogisticRegression(C=0.05, max_iter=1000).fit(np.hstack([q_tr, o_tr]), y_all[tr])
        pb = 0.5 * p_reg + 0.5 * np.asarray(mq.predict_proba(q_te)[:, 1], np.float64)
        pa = 0.5 * p_reg + 0.5 * np.asarray(
            ma.predict_proba(np.hstack([q_te, o_te]))[:, 1], np.float64
        )
        y_l.append(y_all[te])
        cl_l.append(iso_all[te])
        pb_l.append(pb)
        pa_l.append(pa)
    return y_l, cl_l, pb_l, pa_l


def _extract_case_studies(
    ordered: pd.DataFrame,
    panel: pd.DataFrame,
    raw_ungd_ica: pd.DataFrame,
    qdf: pd.DataFrame,
) -> dict[str, list[dict[str, object]]]:
    base = cast(pd.DataFrame, ordered[["iso3", "year", "vdem_pc1", "s_1"]].copy())
    for c in ("rhet_690", "rhet_1327", "orth_pc1", "orth_pc2"):
        base[c] = panel[c].to_numpy(dtype=np.float64)
    out: dict[str, list[dict[str, object]]] = {}
    for iso in CASE_STUDY_ISOS:
        sub = (
            _stitch_russia_case(base, raw_ungd_ica, qdf)
            if iso == "RUS"
            else cast(pd.DataFrame, base[base["iso3"] == iso].copy())
        )
        sub = sub.sort_values("year").reset_index(drop=True)
        out[iso] = [
            {
                "year": int(cast(Any, r["year"])),
                "vdem_pc1": _opt_round(r["vdem_pc1"]),
                "s_1": _opt_round(r["s_1"]),
                "ica_0690": _opt_round(r["rhet_690"]),
                "ica_1327": _opt_round(r["rhet_1327"]),
                "orth_pc1": _opt_round(r["orth_pc1"]),
                "orth_pc2": _opt_round(r["orth_pc2"]),
            }
            for r in sub.to_dict(orient="records")
        ]
    return out


def _stitch_russia_case(
    base: pd.DataFrame,
    raw_ungd_ica: pd.DataFrame,
    qdf: pd.DataFrame,
) -> pd.DataFrame:
    sun_sub = cast(
        pd.DataFrame,
        raw_ungd_ica[raw_ungd_ica["iso3"] == "SUN"][["year", "ica_0690", "ica_1327"]].copy(),
    )
    sun_sub["iso3"] = "RUS"
    sun_q = cast(pd.DataFrame, qdf[qdf["iso3"] == "RUS"][["year", "vdem_pc1", "s_1"]])
    sun_m = sun_sub.merge(sun_q, on="year", how="left").rename(
        columns={"ica_0690": "rhet_690", "ica_1327": "rhet_1327"}
    )
    sun_m["orth_pc1"] = np.nan
    sun_m["orth_pc2"] = np.nan
    rus_sub = cast(pd.DataFrame, base[base["iso3"] == "RUS"])
    cols = list(base.columns)
    return cast(pd.DataFrame, pd.concat([sun_m[cols], rus_sub[cols]], ignore_index=True))


def _run_central_bank_culture(
    qdf: pd.DataFrame,
    hofstede: pd.DataFrame,
    cache_dir: Path,
) -> list[CulturalRecoveryRow]:
    cb_path = cache_dir / "ica" / "central_bank_ica.parquet"
    txt_path = cache_dir / "sources" / "nongov_political.parquet"
    if not cb_path.exists() or not txt_path.exists():
        return []
    cb_ica = pd.read_parquet(cb_path)
    cb_txt = pd.read_parquet(txt_path)[["doc_id", "text"]]
    ica_cols = [c for c in cb_ica.columns if c.startswith("ica_")]
    merged = cb_ica.merge(cb_txt, on="doc_id", how="inner").merge(
        qdf, on=["iso3", "year"], how="inner"
    )
    return run_cultural_recovery_experiment(merged, ica_cols, hofstede, corpus="central_bank")


def run_all_cultural_experiments(cache_dir: Path) -> Result[dict[str, object]]:
    """Run Experiments 1-4 and write .cache/results/cultural_manifold.json."""
    hof_res = fetch_hofstede_culture(cache_dir / "sources" / "hofstede_culture.parquet")
    if isinstance(hof_res, Err):
        return hof_res
    hofstede = hof_res.value
    panel_res = load_state_panel(cache_dir / "panel.parquet", cache_dir / "features.json")
    if isinstance(panel_res, Err):
        return panel_res
    qdf = build_quant_state_frame(
        panel_res.value,
        cache_dir / "sources" / "worldbank.parquet",
        cache_dir / "sources" / "citizen_attitudes.parquet",
    )
    ungd_ica = pd.read_parquet(cache_dir / "ica" / "full_ungd_ica.parquet")
    ungd_txt = pd.read_parquet(cache_dir / "sources" / "ungd.parquet").rename(
        columns={"iso3": "raw_country"}
    )
    ica_cols = [c for c in ungd_ica.columns if c.startswith("ica_")]
    merged = ungd_ica.merge(ungd_txt, on=["raw_country", "year"], how="inner").merge(
        qdf, on=["iso3", "year"], how="inner"
    )
    ungd_rec = run_cultural_recovery_experiment(merged, ica_cols, hofstede, corpus="ungd")
    cb_rec = _run_central_bank_culture(qdf, hofstede, cache_dir)
    ordered = merged.sort_values(["iso3", "year"]).reset_index(drop=True)
    orth_cands, z_orth = discover_orthogonal_neurons(ordered, ica_cols, hofstede)
    lead_lag, fe_panel = run_bidirectional_lead_lag(ordered, z_orth)
    payload: dict[str, object] = {
        "hofstede_countries_total": len(hofstede),
        "hofstede_ungd_overlap": len(set(hofstede["iso3"]) & set(merged["iso3"])),
        "n_merged_ungd_rows": len(merged),
        "n_merged_ungd_countries": int(merged["iso3"].nunique()),
        "cultural_recovery": [asdict(r) for r in (*ungd_rec, *cb_rec)],
        "orthogonal_neuron_candidates": [asdict(c) for c in orth_cands],
        "lead_lag": [asdict(e) for e in lead_lag],
        "error_explanation": _run_error_explanation(ordered, fe_panel),
        "case_studies": _extract_case_studies(ordered, fe_panel, ungd_ica, qdf),
    }
    out_path = cache_dir / "results" / "cultural_manifold.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return Ok(payload)


@dataclass(frozen=True, slots=True)
class PureCulturalNeuron:
    """Year-demeaned orthogonal neuron mapped to one cultural residual dimension."""

    target_dim: str
    neuron: int
    r_resid: float
    r_leave_top_country_out: float
    n_countries: int
    r_vdem_pc1: float
    r_log_gdp_pcap: float
    top1_country: str
    top1_country_share: float
    lag1_autocorr: float


@dataclass(frozen=True, slots=True)
class CrisisCultureTestResult:
    """Chronological test of year-demeaned orthogonal culture PCs on independent crises."""

    target: str
    n_obs: int
    n_events: int
    n_countries: int
    brier_base: float
    auc_base: float
    brier_plus_culture: float
    auc_plus_culture: float
    delta_brier: float
    delta_brier_ci_low: float
    delta_brier_ci_high: float
    delta_auc: float
    delta_auc_ci_low: float
    delta_auc_ci_high: float


_PURE_CULTURE_DIMS: tuple[str, ...] = (
    "mas",
    "uai",
    "ltowvs",
    "ivr",
    "idv",
    "interpersonal_trust",
)


def demean_by_year(values: FloatArray, years: IntArray) -> FloatArray:
    """Subtract the global calendar-year mean from every column to remove epoch drift."""
    out = values.copy().astype(np.float64)
    for yr in np.unique(years):
        mask = years == yr
        out[mask] = out[mask] - out[mask].mean(axis=0, keepdims=True)
    return out


def _culture_residuals_with_trust(
    country_df: pd.DataFrame,
    trust_df: pd.DataFrame,
) -> dict[str, tuple[StrArray, FloatArray]]:
    out = _compute_hofstede_country_residuals(country_df)
    sub = trust_df.dropna(subset=["interpersonal_trust", "vdem_pc1", "log_gdp_pcap"]).reset_index(
        drop=True
    )
    if len(sub) >= 30:
        xq = sub[list(QUANT_COLS)].to_numpy(dtype=np.float64)
        yv = sub["interpersonal_trust"].to_numpy(dtype=np.float64)
        yhat = _fit_predict_ridge(xq, yv, xq)
        out["interpersonal_trust"] = (
            _str_array(sub["iso3"].tolist()),
            np.asarray(yv - yhat, dtype=np.float64),
        )
    return out


def _eligible_orth_indices(
    z_yd: FloatArray,
    iso3: StrArray,
    vdem_pc1: FloatArray,
    log_gdp: FloatArray,
    max_abs_corr: float,
    max_top1_share: float,
) -> dict[int, tuple[float, float, str, float]]:
    top_n = min(100, len(iso3))
    keep: dict[int, tuple[float, float, str, float]] = {}
    for j in range(z_yd.shape[1]):
        col = z_yd[:, j]
        rv, rg = _safe_pearson(col, vdem_pc1), _safe_pearson(col, log_gdp)
        if abs(rv) >= max_abs_corr or abs(rg) >= max_abs_corr:
            continue
        top_idx = np.argpartition(np.abs(col), -top_n)[-top_n:]
        vals, counts = np.unique(iso3[top_idx], return_counts=True)
        bc = int(np.argmax(counts))
        share = float(counts[bc] / float(top_n))
        if share < max_top1_share:
            keep[j] = (rv, rg, str(vals[bc]), share)
    return keep


def _loto_corr(x: FloatArray, y: FloatArray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask], y[mask]
    if len(xv) < 10:
        return 0.0
    drop_i = int(np.argmax(np.abs(xv - xv.mean())))
    keep = np.ones(len(xv), dtype=bool)
    keep[drop_i] = False
    return _safe_pearson(xv[keep], yv[keep])


def discover_pure_cultural_neurons(
    ordered: pd.DataFrame,
    ica_cols: list[str],
    hofstede: pd.DataFrame,
    *,
    max_abs_corr: float = 0.08,
    max_top1_share: float = 0.15,
) -> tuple[list[PureCulturalNeuron], FloatArray]:
    """Select one distinct year-demeaned orthogonal neuron per cultural residual axis."""
    x_raw = ordered[ica_cols].to_numpy(dtype=np.float64)
    x_quant = ordered[list(QUANT_COLS)].to_numpy(dtype=np.float64)
    years = ordered["year"].to_numpy(dtype=np.int64)
    iso3 = _str_array(ordered["iso3"].tolist())
    z_yd = demean_by_year(orthogonalize_matrix_against_quant(x_raw, x_quant), years)
    lag1 = _lag1_within_country(z_yd, iso3, years)
    elig = _eligible_orth_indices(
        z_yd,
        iso3,
        ordered["vdem_pc1"].to_numpy(dtype=np.float64),
        ordered["log_gdp_pcap"].to_numpy(dtype=np.float64),
        max_abs_corr,
        max_top1_share,
    )
    country_df = _aggregate_country_level(ordered, ica_cols, hofstede)
    trust_df = cast(
        pd.DataFrame,
        ordered.groupby("iso3", as_index=False)[[*QUANT_COLS, "interpersonal_trust"]].mean(),
    )
    res_map = _culture_residuals_with_trust(country_df, trust_df)
    z_df = pd.DataFrame(z_yd, columns=cast(Any, ica_cols))
    z_df["iso3"] = iso3
    z_means = cast(pd.DataFrame, z_df.groupby("iso3", as_index=False)[ica_cols].mean()).set_index(
        "iso3"
    )
    chosen: list[PureCulturalNeuron] = []
    used: set[int] = set()
    for dim in _PURE_CULTURE_DIMS:
        if dim not in res_map:
            continue
        c_isos, c_res = res_map[dim]
        z_sub = z_means.reindex(c_isos.tolist()).to_numpy(dtype=np.float64)
        best = _pick_best_pure_neuron(dim, elig, used, z_sub, c_res, lag1)
        if best is not None:
            used.add(best.neuron)
            chosen.append(best)
    return chosen, z_yd


def _pick_best_pure_neuron(
    dim: str,
    elig: dict[int, tuple[float, float, str, float]],
    used: set[int],
    z_sub: FloatArray,
    c_res: FloatArray,
    lag1: FloatArray,
) -> PureCulturalNeuron | None:
    best_j = -1
    best_r = 0.0
    for j in elig:
        if j in used:
            continue
        rc = _safe_pearson(z_sub[:, j], c_res)
        if abs(rc) > abs(best_r):
            best_j, best_r = j, rc
    if best_j < 0:
        return None
    rv, rg, top1_c, top1_s = elig[best_j]
    r_loto = _loto_corr(z_sub[:, best_j], c_res)
    return PureCulturalNeuron(
        target_dim=dim,
        neuron=best_j,
        r_resid=round(best_r, 4),
        r_leave_top_country_out=round(r_loto, 4),
        n_countries=len(c_res),
        r_vdem_pc1=round(rv, 4),
        r_log_gdp_pcap=round(rg, 4),
        top1_country=top1_c,
        top1_country_share=round(top1_s, 3),
        lag1_autocorr=round(float(lag1[best_j]), 4),
    )


def build_crisis_onset_labels(
    iso3: StrArray,
    years: IntArray,
    active_flag: FloatArray,
    horizon: int = 3,
) -> FloatArray:
    """Label new onset (active==0 at t, any active==1 in [t+1..t+horizon]) without gap bridging."""
    lookup: dict[tuple[str, int], int] = {}
    for i in range(len(years)):
        if np.isfinite(active_flag[i]):
            lookup[(str(iso3[i]), int(years[i]))] = int(active_flag[i] > 0.5)
    out = np.full(len(years), np.nan, dtype=np.float64)
    for i in range(len(years)):
        c, y = str(iso3[i]), int(years[i])
        cur = lookup.get((c, y))
        if cur != 0:
            continue
        fut = [lookup.get((c, y + s)) for s in range(1, horizon + 1)]
        if any(v is None for v in fut):
            continue
        out[i] = float(any(v == 1 for v in fut))
    return out


def _eval_crisis_culture(
    target: str,
    df: pd.DataFrame,
    base_cols: list[str],
    cult_cols: list[str],
) -> CrisisCultureTestResult:
    sub = df.dropna(subset=[target, *base_cols[:3]]).reset_index(drop=True)
    years = sub["year"].to_numpy(dtype=np.int64)
    y_all = sub[target].to_numpy(dtype=np.int64)
    iso_all = _str_array(sub["iso3"].tolist())
    xb = sub[base_cols].to_numpy(dtype=np.float64)
    xc = sub[cult_cols].to_numpy(dtype=np.float64)
    y_l: list[IntArray] = []
    cl_l: list[StrArray] = []
    pb_l: list[FloatArray] = []
    pa_l: list[FloatArray] = []
    for cutoff in _ERROR_CUTOFFS:
        tr = years + 3 <= cutoff
        te = (years > cutoff) & (years <= cutoff + 5)
        if int(tr.sum()) < 150 or int(te.sum()) < 60 or len(np.unique(y_all[tr])) < 2:
            continue
        b_tr, b_te = _scale_pair(xb[tr], xb[te])
        c_tr, c_te = _scale_pair(xc[tr], xc[te])
        mb = LogisticRegression(C=0.2, max_iter=1000).fit(b_tr, y_all[tr])
        ma = LogisticRegression(C=0.05, max_iter=1000).fit(np.hstack([b_tr, c_tr]), y_all[tr])
        y_l.append(y_all[te])
        cl_l.append(iso_all[te])
        pb_l.append(np.asarray(mb.predict_proba(b_te)[:, 1], np.float64))
        pa_l.append(np.asarray(ma.predict_proba(np.hstack([b_te, c_te]))[:, 1], np.float64))
    y_ev = np.concatenate(y_l)
    cl_tup = tuple(str(x) for x in np.concatenate(cl_l).tolist())
    pb, pa = np.concatenate(pb_l), np.concatenate(pa_l)
    db = cluster_bootstrap_delta_brier(y_ev, pb, pa, cl_tup)
    da = cluster_bootstrap_delta_auc(y_ev, pb, pa, cl_tup)
    return CrisisCultureTestResult(
        target=target,
        n_obs=len(y_ev),
        n_events=int(y_ev.sum()),
        n_countries=len(set(cl_tup)),
        brier_base=round(float(brier_score_loss(y_ev, pb)), 5),
        auc_base=round(float(roc_auc_score(y_ev, pb)), 5),
        brier_plus_culture=round(float(brier_score_loss(y_ev, pa)), 5),
        auc_plus_culture=round(float(roc_auc_score(y_ev, pa)), 5),
        delta_brier=round(db.estimate, 5),
        delta_brier_ci_low=round(db.ci_low, 5),
        delta_brier_ci_high=round(db.ci_high, 5),
        delta_auc=round(da.estimate, 5),
        delta_auc_ci_low=round(da.ci_low, 5),
        delta_auc_ci_high=round(da.ci_high, 5),
    )


def run_phase10_experiments(cache_dir: Path) -> Result[dict[str, object]]:
    """Run Phase 10: year-demeaned pure cultural neurons + independent crisis tests."""
    hof_res = fetch_hofstede_culture(cache_dir / "sources" / "hofstede_culture.parquet")
    if isinstance(hof_res, Err):
        return hof_res
    panel_res = load_state_panel(cache_dir / "panel.parquet", cache_dir / "features.json")
    if isinstance(panel_res, Err):
        return panel_res
    qdf = build_quant_state_frame(
        panel_res.value,
        cache_dir / "sources" / "worldbank.parquet",
        cache_dir / "sources" / "citizen_attitudes.parquet",
    )
    ungd_ica = pd.read_parquet(cache_dir / "ica" / "full_ungd_ica.parquet")
    ungd_txt = pd.read_parquet(cache_dir / "sources" / "ungd.parquet").rename(
        columns={"iso3": "raw_country"}
    )
    ica_cols = [c for c in ungd_ica.columns if c.startswith("ica_")]
    ordered = (
        ungd_ica.merge(ungd_txt, on=["raw_country", "year"], how="inner")
        .merge(qdf, on=["iso3", "year"], how="inner")
        .sort_values(["iso3", "year"])
        .reset_index(drop=True)
    )
    pure_neurons, z_yd = discover_pure_cultural_neurons(ordered, ica_cols, hof_res.value)
    crisis_results = _run_crisis_suite(ordered, z_yd, cache_dir)
    payload: dict[str, object] = {
        "pure_cultural_neurons": [asdict(n) for n in pure_neurons],
        "independent_crisis_tests": [asdict(r) for r in crisis_results],
    }
    out_path = cache_dir / "results" / "cultural_manifold_phase10.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return Ok(payload)


def _run_crisis_suite(
    ordered: pd.DataFrame,
    z_yd: FloatArray,
    cache_dir: Path,
) -> list[CrisisCultureTestResult]:
    z_pcs = np.asarray(PCA(n_components=5, random_state=DEFAULT_SEED).fit_transform(z_yd), float)
    isos_tup = tuple(str(x) for x in ordered["iso3"].tolist())
    years_arr = ordered["year"].to_numpy(dtype=np.int64)
    d_z = _trailing_matrix_diff(isos_tup, years_arr, z_pcs, lag=1)
    ok = np.all(np.isfinite(d_z), axis=1)
    z_vel = np.where(ok, np.log1p(np.linalg.norm(np.nan_to_num(d_z, nan=0.0), axis=1)), np.nan)
    cult_cols = [f"zyd_pc{j + 1}" for j in range(5)] + ["zyd_vel"]
    df = cast(
        pd.DataFrame,
        ordered[
            ["iso3", "year", "regime", "s_1", "s_3", "log_gdp_pcap", "cpi",
             "vdem_pc1", "vdem_pc2", "vdem_pc3", "vdem_pc4", "vdem_pc5"]
        ].copy(),
    )
    for j in range(5):
        df[f"zyd_pc{j + 1}"] = z_pcs[:, j]
    df["zyd_vel"] = z_vel
    # Build onset targets on complete full source panels (avoid UNGD speech gaps!)
    wb = pd.read_parquet(cache_dir / "sources" / "worldbank.parquet").sort_values(["iso3", "year"])
    wb_cpi = wb["cpi_inflation"].to_numpy(dtype=np.float64)
    wb_flag = np.where(np.isfinite(wb_cpi), (wb_cpi > 20.0).astype(np.float64), np.nan)
    wb["infl_onset3"] = build_crisis_onset_labels(
        _str_array(wb["iso3"].tolist()), wb["year"].to_numpy(np.int64), wb_flag, 3
    )
    wb_d1 = _trailing_matrix_diff(
        tuple(str(x) for x in wb["iso3"].tolist()),
        wb["year"].to_numpy(np.int64),
        wb_cpi.reshape(-1, 1),
        1,
    )
    wb["d1_cpi"] = wb_d1[:, 0]
    ucdp = pd.read_parquet(cache_dir / "sources" / "ucdp_prio.parquet").sort_values(
        ["iso3", "year"]
    )
    ucdp["conf_onset3"] = build_crisis_onset_labels(
        _str_array(ucdp["iso3"].tolist()),
        ucdp["year"].to_numpy(np.int64),
        ucdp["conflict"].to_numpy(dtype=np.float64),
        3,
    )
    df_wb = df.merge(wb[["iso3", "year", "d1_cpi", "infl_onset3"]], on=["iso3", "year"], how="left")
    df_uc = df.merge(ucdp[["iso3", "year", "conf_onset3"]], on=["iso3", "year"], how="left")
    r_infl = _eval_crisis_culture(
        "infl_onset3",
        df_wb,
        ["log_gdp_pcap", "cpi", "d1_cpi", "s_1", "s_3", "regime"],
        cult_cols,
    )
    r_conf = _eval_crisis_culture(
        "conf_onset3",
        df_uc,
        ["vdem_pc1", "vdem_pc2", "vdem_pc3", "vdem_pc4", "vdem_pc5", "regime"],
        cult_cols,
    )
    return [r_infl, r_conf]


def main() -> None:
    import sys

    if "--phase10" in sys.argv:
        res10 = run_phase10_experiments(Path(".cache"))
        if isinstance(res10, Err):
            raise SystemExit(f"[{res10.stage}] {res10.message}")
        d10 = res10.value
        print("Pure year-demeaned cultural neurons:")
        for n in cast(list[dict[str, object]], d10["pure_cultural_neurons"]):
            print(
                f"  {n['target_dim']:20s} ica_{int(cast(int, n['neuron'])):04d} "
                f"r={n['r_resid']:+.3f} loto={n['r_leave_top_country_out']:+.3f} "
                f"top1={n['top1_country']}({n['top1_country_share']}) "
                f"lag1={n['lag1_autocorr']:+.3f}"
            )
        print("Independent crisis tests:")
        for r in cast(list[dict[str, object]], d10["independent_crisis_tests"]):
            print(
                f"  {r['target']:12s} n={r['n_obs']} ev={r['n_events']} "
                f"B={r['brier_base']:.5f}->{r['brier_plus_culture']:.5f} "
                f"dB={r['delta_brier']:+.5f}[{r['delta_brier_ci_low']:+.5f},"
                f"{r['delta_brier_ci_high']:+.5f}] "
                f"AUC={r['auc_base']:.4f}->{r['auc_plus_culture']:.4f}"
            )
        return
    res = run_all_cultural_experiments(Path(".cache"))
    if isinstance(res, Err):
        raise SystemExit(f"[{res.stage}] {res.message}")
    data = res.value
    print(
        f"DONE: hofstede={data['hofstede_countries_total']}, "
        f"overlap={data['hofstede_ungd_overlap']}, merged_ungd={data['n_merged_ungd_rows']}"
    )
    for r in cast(list[dict[str, object]], data["cultural_recovery"]):
        print(
            f"  [{r['corpus']:12s}] {r['dimension']:20s} n={r['n_obs']:4d} "
            f"Q={r['r2_quant']:+.3f} ICA={r['r2_ica_raw']:+.3f} TF={r['r2_tfidf_raw']:+.3f} "
            f"ResICA={r['r2_ica_on_resid']:+.3f} dR2={r['delta_r2_ica_over_quant']:+.3f} "
            f"[{r['ci_low']:+.3f},{r['ci_high']:+.3f}]"
        )
    print("Top orthogonal neurons:")
    for c in cast(list[dict[str, object]], data["orthogonal_neuron_candidates"]):
        print(
            f"  ica_{int(cast(int, c['neuron'])):04d} r_vdem={c['r_vdem_pc1']:+.3f} "
            f"r_gdp={c['r_log_gdp_pcap']:+.3f} top1={c['top1_country']}({c['top1_country_share']}) "
            f"lag1={c['lag1_autocorr']:+.3f} "
            f"cult={c['best_culture_dim']}({c['best_culture_resid_r']:+.3f})"
        )
    print("Error explanation:", data["error_explanation"])


if __name__ == "__main__":
    main()
