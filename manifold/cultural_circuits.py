"""Expanded 16-dimension cultural atlas and multi-neuron ICA cultural circuit analysis."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from io import StringIO
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from manifold.cultural_manifold import (
    HOFSTEDE_DIMS,
    QUANT_COLS,
    StrArray,
    bootstrap_delta_r2,
    build_quant_state_frame,
    demean_by_year,
    fetch_hofstede_culture,
    orthogonalize_matrix_against_quant,
)
from manifold.panel import DEFAULT_SEED, load_state_panel
from manifold.types import Err, FloatArray, IntArray, Ok, Result

_RIDGE_ALPHAS: FloatArray = np.asarray(np.logspace(-1.0, 5.0, 13), dtype=np.float64)
CIRCUIT_KS: tuple[int, ...] = (1, 5, 15, 30, 50)
CANONICAL_STEER_K = 15
CANONICAL_OVERLAP_K = 25

CULTURE_ATLAS_SPECS: tuple[tuple[str, str], ...] = (
    ("mas", "Competition (MAS)"),
    ("uai", "Uncertainty Avoid. (UAI)"),
    ("ltowvs", "Long-Term Orient. (LTO)"),
    ("ivr", "Indulgence (IVR)"),
    ("idv", "Individualism (IDV)"),
    ("pdi", "Power Distance (PDI)"),
    ("interpersonal_trust", "Social Trust (WVS)"),
    ("cantril_ladder", "Life Eval. (Cantril)"),
    ("ti_cpi", "Integrity / CPI (TI)"),
    ("wvs_homosex_unjust", "Moral Trad. (WVS)"),
    ("wellcome_vaccines_safe", "Science Trust (Wellcome)"),
    ("social_support", "Social Support (Gallup)"),
    ("wvs_happy", "Happiness (WVS)"),
    ("gender_inequality", "Gender Ineq. (UNDP)"),
    ("log_homicide_rate", "Violence (log Homic.)"),
    ("log_suicide_rate", "Anomie (log Suicide)"),
)

_OWID_GRAPHER_SPECS: tuple[tuple[str, str, str, bool], ...] = (
    ("wvs_happy", "share-of-people-who-say-they-are-happy", "happy", False),
    (
        "gender_inequality",
        "gender-inequality-index-from-the-human-development-report",
        "gii",
        False,
    ),
    (
        "log_homicide_rate",
        "intentional-homicides-per-100000-people",
        "value__category_total__sex_total__age_total__unit_of_measurement_rate_per",
        True,
    ),
    (
        "log_suicide_rate",
        "suicide-mortality-rate",
        "death_rate100k__age_group_allages__sex_both_sexes__cause_self_harm",
        True,
    ),
)

_OWID_LEGACY_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "wvs_homosex_unjust",
        "Homosexuality opinions \u2013 WVS (1981-2016)",
        "Percentage reporting homosexuality is never justified",
    ),
    (
        "wellcome_vaccines_safe",
        "Attitudes to Vaccines - Wellcome Trust (2019)",
        "Share of people who agree vaccines are safe",
    ),
    (
        "social_support",
        "Friends and family support \u2013 OECD based on Gallup (2016)",
        "People who report having friends or relatives they can count on",
    ),
)

_ENTITY_ALIASES: dict[str, str] = {
    "united states": "USA",
    "united states of america": "USA",
    "russia": "RUS",
    "russian federation": "RUS",
    "south korea": "KOR",
    "korea, south": "KOR",
    "republic of korea": "KOR",
    "north korea": "PRK",
    "iran": "IRN",
    "venezuela": "VEN",
    "vietnam": "VNM",
    "czechia": "CZE",
    "czech republic": "CZE",
    "turkiye": "TUR",
    "türkiye": "TUR",
    "turkey": "TUR",
    "united kingdom": "GBR",
    "great britain": "GBR",
    "syria": "SYR",
    "bolivia": "BOL",
    "tanzania": "TZA",
    "moldova": "MDA",
    "laos": "LAO",
    "egypt": "EGY",
    "slovakia": "SVK",
    "slovak republic": "SVK",
    "north macedonia": "MKD",
    "macedonia": "MKD",
    "democratic republic of congo": "COD",
    "democratic republic of the congo": "COD",
    "congo": "COG",
    "cote d'ivoire": "CIV",
    "ivory coast": "CIV",
    "bosnia and herzegovina": "BIH",
    "kyrgyzstan": "KGZ",
    "myanmar": "MMR",
    "burma": "MMR",
    "swaziland": "SWZ",
    "eswatini": "SWZ",
    "cape verde": "CPV",
    "cabo verde": "CPV",
    "trinidad and tobago": "TTO",
    "serbia": "SRB",
    "montenegro": "MNE",
    "palestine": "PSE",
    "taiwan": "TWN",
    "hong kong": "HKG",
}


@dataclass(frozen=True, slots=True)
class CircuitDimensionResult:
    """Out-of-fold recovery and sparse multi-neuron circuit profile for one cultural axis."""

    dimension: str
    label: str
    n_countries: int
    r2_quant: float
    r2_quant_plus_ica_full: float
    r2_ica_on_resid_full: float
    delta_r2_full: float
    ci_low: float
    ci_high: float
    r2_quant_plus_tfidf: float
    delta_r2_tfidf: float
    r2_resid_by_k: dict[str, float]
    delta_r2_by_k: dict[str, float]
    best_k: int
    best_k_r2_resid: float
    circuit_15_neurons: list[int]
    circuit_15_weights: list[float]
    circuit_25_neurons: list[int]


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


def _str_array(values: list[object]) -> StrArray:
    return np.asarray([str(v) for v in values], dtype=np.str_)


def _download_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "manifold-research"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        return resp.read().decode("utf-8", errors="replace")


def build_entity_to_iso3(panel_path: Path, hofstede: pd.DataFrame) -> dict[str, str]:
    """Build normalized lowercase country-name -> ISO3 lookup from V-Dem and Hofstede."""
    lookup: dict[str, str] = dict(_ENTITY_ALIASES)
    if panel_path.exists():
        p = pd.read_parquet(panel_path, columns=["name", "source_code"]).drop_duplicates()
        for rec in p.to_dict(orient="records"):
            nm = str(rec["name"]).strip().lower()
            sc = str(rec["source_code"]).strip().upper()
            if len(sc) == 3 and nm:
                lookup.setdefault(nm, sc)
    for rec in hofstede.to_dict(orient="records"):
        nm = str(rec["country"]).strip().lower()
        sc = str(rec["iso3"]).strip().upper()
        if len(sc) == 3 and nm:
            lookup.setdefault(nm, sc)
    return lookup


def parse_owid_grapher_country_means(
    csv_text: str,
    col_name: str,
    out_name: str,
    *,
    log1p_transform: bool = False,
) -> pd.DataFrame:
    """Parse an OWID Grapher CSV (with ISO3 `code`) into 1-row-per-country means."""
    df = pd.read_csv(StringIO(csv_text))
    code_col = "code" if "code" in df.columns else "Code"
    target = col_name if col_name in df.columns else str(df.columns[3])
    codes = [str(x).strip().upper() for x in df[code_col].tolist()]
    vals = np.asarray(
        [float(cast(Any, pd.to_numeric(x, errors="coerce"))) for x in df[target].tolist()],
        dtype=np.float64,
    )
    if log1p_transform:
        vals = np.where(np.isfinite(vals) & (vals >= 0.0), np.log1p(vals), np.nan)
    sub = pd.DataFrame({"iso3": codes, "val": vals}).dropna(subset=["val"])
    sub = cast(pd.DataFrame, sub[sub["iso3"].astype(str).str.len() == 3])
    out = cast(pd.DataFrame, sub.groupby("iso3", as_index=False)["val"].mean())
    return out.rename(columns={"val": out_name})


def parse_owid_legacy_country_means(
    csv_text: str,
    col_prefix: str,
    out_name: str,
    name_to_iso3: dict[str, str],
) -> pd.DataFrame:
    """Parse an OWID legacy GitHub CSV using `Entity` -> ISO3 mapping."""
    df = pd.read_csv(StringIO(csv_text))
    df.columns = [str(c).strip() for c in df.columns]
    matches = [c for c in df.columns if c.startswith(col_prefix)]
    if not matches:
        raise ValueError(f"Column starting with {col_prefix!r} not found in {list(df.columns)}")
    target = matches[0]
    ent_col = "Entity" if "Entity" in df.columns else str(df.columns[0])
    isos = [name_to_iso3.get(str(x).strip().lower(), "") for x in df[ent_col].tolist()]
    sub = pd.DataFrame(
        {"iso3": isos, "val": pd.to_numeric(df[target], errors="coerce")}
    ).dropna(subset=["val"])
    sub = sub[sub["iso3"].str.len() == 3]
    out = cast(pd.DataFrame, sub.groupby("iso3", as_index=False)["val"].mean())
    return out.rename(columns={"val": out_name})


def fetch_expanded_culture_atlas(
    cache_dir: Path,
    *,
    force: bool = False,
) -> Result[pd.DataFrame]:
    """Build and cache 1-row-per-ISO3 16-dimension cultural & social-formation atlas."""
    out_path = cache_dir / "sources" / "expanded_culture_atlas.parquet"
    if out_path.exists() and not force:
        return Ok(pd.read_parquet(out_path))
    hof_res = fetch_hofstede_culture(cache_dir / "sources" / "hofstede_culture.parquet")
    if isinstance(hof_res, Err):
        return hof_res
    hofstede = hof_res.value
    name_map = build_entity_to_iso3(cache_dir / "panel.parquet", hofstede)

    att = pd.read_parquet(cache_dir / "sources" / "citizen_attitudes.parquet")
    att_means = cast(
        pd.DataFrame,
        att.groupby("iso3", as_index=False)[["interpersonal_trust", "cantril_ladder", "ti_cpi"]]
        .mean(),
    )
    atlas = hofstede[["iso3", *HOFSTEDE_DIMS]].merge(att_means, on="iso3", how="outer")

    try:
        for out_name, slug, col, do_log in _OWID_GRAPHER_SPECS:
            url = (
                f"https://ourworldindata.org/grapher/{slug}.csv"
                "?v=1&csvType=full&useColumnShortNames=true"
            )
            part = parse_owid_grapher_country_means(
                _download_text(url), col, out_name, log1p_transform=do_log
            )
            atlas = atlas.merge(part, on="iso3", how="outer")
        for out_name, folder, col_prefix in _OWID_LEGACY_SPECS:
            quoted = urllib.parse.quote(f"{folder}/{folder}.csv")
            url = f"https://raw.githubusercontent.com/owid/owid-datasets/master/datasets/{quoted}"
            part = parse_owid_legacy_country_means(
                _download_text(url), col_prefix, out_name, name_map
            )
            atlas = atlas.merge(part, on="iso3", how="outer")
    except (OSError, ValueError) as exc:
        return Err(message=f"Expanded culture fetch failed: {exc}", stage="fetch_expanded_atlas")

    atlas = atlas.drop_duplicates(subset=["iso3"]).sort_values("iso3").reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atlas.to_parquet(out_path, index=False)
    return Ok(atlas)


def _fit_pred_ridge(x_tr: FloatArray, y_tr: FloatArray, x_te: FloatArray) -> FloatArray:
    med = np.nanmedian(x_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    scaler = StandardScaler()
    tr_s = np.asarray(scaler.fit_transform(np.where(np.isfinite(x_tr), x_tr, med)), np.float64)
    te_s = np.asarray(scaler.transform(np.where(np.isfinite(x_te), x_te, med)), np.float64)
    model = RidgeCV(alphas=_RIDGE_ALPHAS).fit(tr_s, y_tr)
    return np.asarray(model.predict(te_s), dtype=np.float64)


def _fit_pred_tfidf(texts_tr: list[str], y_tr: FloatArray, texts_te: list[str]) -> FloatArray:
    vec = TfidfVectorizer(max_features=4000, sublinear_tf=True, min_df=2, ngram_range=(1, 2))
    model = RidgeCV(alphas=_RIDGE_ALPHAS).fit(vec.fit_transform(texts_tr), y_tr)
    return np.asarray(model.predict(vec.transform(texts_te)), dtype=np.float64)


def _rank_top_neurons(x_tr: FloatArray, y_tr: FloatArray) -> IntArray:
    """Rank columns by absolute Pearson correlation against y_tr."""
    xc = x_tr - x_tr.mean(axis=0, keepdims=True)
    yc = y_tr - float(y_tr.mean())
    denom = np.sqrt((xc**2).sum(axis=0) * float((yc**2).sum()))
    corrs = np.where(denom > 1e-12, np.abs((xc * yc[:, None]).sum(axis=0) / denom), 0.0)
    return np.asarray(np.argsort(-corrs), dtype=np.int64)


def _extract_canonical_circuit(
    x_z: FloatArray,
    x_q: FloatArray,
    y: FloatArray,
    elig_idx: list[int],
) -> tuple[list[int], list[float], list[int]]:
    """Fit full-sample Ridge on top-K residual-correlated neurons to obtain circuit weights."""
    y_res = y - _fit_pred_ridge(x_q, y, x_q)
    order = _rank_top_neurons(x_z, y_res)
    top15_local = order[:CANONICAL_STEER_K]
    top25_local = order[:CANONICAL_OVERLAP_K]
    x15 = StandardScaler().fit_transform(x_z[:, top15_local])
    ridge = RidgeCV(alphas=_RIDGE_ALPHAS).fit(x15, y_res)
    weights = np.asarray(ridge.coef_, dtype=np.float64)
    return (
        [elig_idx[int(i)] for i in top15_local],
        [round(float(w), 5) for w in weights],
        [elig_idx[int(i)] for i in top25_local],
    )


@dataclass(frozen=True, slots=True)
class SpeechCircuitBundle:
    """Raw speech-level arrays for strict inside-fold orthogonalization & year-demeaning."""

    x_raw: FloatArray
    x_q: FloatArray
    years: IntArray
    iso3: StrArray


def _fit_apply_quant_orth(
    x_tr: FloatArray,
    q_tr: FloatArray,
    x_te: FloatArray,
    q_te: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Fit OLS X_ica ~ [1, X_quant] strictly on training rows and residualize both splits."""
    q_med = np.nanmedian(q_tr, axis=0)
    q_med = np.where(np.isfinite(q_med), q_med, 0.0)
    scaler = StandardScaler()
    qt = np.asarray(scaler.fit_transform(np.where(np.isfinite(q_tr), q_tr, q_med)), np.float64)
    qe = np.asarray(scaler.transform(np.where(np.isfinite(q_te), q_te, q_med)), np.float64)
    dt = np.column_stack([np.ones(len(qt), dtype=np.float64), qt])
    de = np.column_stack([np.ones(len(qe), dtype=np.float64), qe])
    coef, _, _, _ = np.linalg.lstsq(dt, x_tr, rcond=None)
    return (
        np.asarray(x_tr - dt @ coef, dtype=np.float64),
        np.asarray(x_te - de @ coef, dtype=np.float64),
    )


def _fit_apply_year_demean(
    z_tr: FloatArray,
    y_tr: IntArray,
    z_te: FloatArray,
    y_te: IntArray,
) -> tuple[FloatArray, FloatArray]:
    """Subtract calendar-year means learned strictly on training rows (fallback: global mean)."""
    g_mean = z_tr.mean(axis=0)
    tr_out = np.empty_like(z_tr)
    te_out = np.empty_like(z_te)
    yr_means: dict[int, FloatArray] = {}
    for yr in np.unique(y_tr):
        mask = y_tr == yr
        mu = z_tr[mask].mean(axis=0)
        yr_means[int(yr)] = mu
        tr_out[mask] = z_tr[mask] - mu
    for yr in np.unique(y_te):
        mask = y_te == yr
        mu_opt = yr_means.get(int(yr))
        mu_te = g_mean if mu_opt is None else mu_opt
        te_out[mask] = z_te[mask] - mu_te
    return tr_out, te_out


def _agg_by_iso_order(z_rows: FloatArray, row_isos: StrArray, order: StrArray) -> FloatArray:
    """Mean-aggregate speech rows to exact ISO3 ordering."""
    out = np.zeros((len(order), z_rows.shape[1]), dtype=np.float64)
    idx_map = {str(iso): i for i, iso in enumerate(order.tolist())}
    counts = np.zeros(len(order), dtype=np.float64)
    for r_i, iso in enumerate(row_isos.tolist()):
        pos = idx_map.get(str(iso))
        if pos is not None:
            out[pos] += z_rows[r_i]
            counts[pos] += 1.0
    denom = np.where(counts > 0.0, counts, 1.0)[:, None]
    return out / denom


def _strict_fold_circuit_matrices(
    bundle: SpeechCircuitBundle,
    tr_isos: StrArray,
    te_isos: StrArray,
) -> tuple[FloatArray, FloatArray, list[int]]:
    """Fit unsupervised OLS, year-demean, & entity filter excluding test countries completely."""
    te_mask = np.isin(bundle.iso3, te_isos)
    fit_mask = ~te_mask
    zf_o, ze_o = _fit_apply_quant_orth(
        bundle.x_raw[fit_mask],
        bundle.x_q[fit_mask],
        bundle.x_raw[te_mask],
        bundle.x_q[te_mask],
    )
    zf_y, ze_y = _fit_apply_year_demean(
        zf_o,
        bundle.years[fit_mask],
        ze_o,
        bundle.years[te_mask],
    )
    elig = _eligible_neuron_indices(zf_y, bundle.iso3[fit_mask])
    fit_isos = bundle.iso3[fit_mask]
    tr_in_fit = np.isin(fit_isos, tr_isos)
    x_tr_c = _agg_by_iso_order(zf_y[tr_in_fit][:, elig], fit_isos[tr_in_fit], tr_isos)
    x_te_c = _agg_by_iso_order(ze_y[:, elig], bundle.iso3[te_mask], te_isos)
    return x_tr_c, x_te_c, elig


def _eval_dimension_circuits(
    dim: str,
    label: str,
    x_q: FloatArray,
    x_z: FloatArray,
    texts: list[str],
    y: FloatArray,
    isos: StrArray,
    elig_idx: list[int],
    *,
    speech_bundle: SpeechCircuitBundle | None = None,
) -> CircuitDimensionResult:
    n = len(y)
    kf = KFold(n_splits=min(5, n), shuffle=True, random_state=DEFAULT_SEED)
    splits = [(np.asarray(tr), np.asarray(te)) for tr, te in kf.split(y)]
    p_q = np.zeros(n, dtype=np.float64)
    p_full = np.zeros(n, dtype=np.float64)
    p_tf = np.zeros(n, dtype=np.float64)
    y_res_oof = np.zeros(n, dtype=np.float64)
    p_k: dict[int, FloatArray] = {k: np.zeros(n, dtype=np.float64) for k in CIRCUIT_KS}

    for tr, te in splits:
        p_q[te] = _fit_pred_ridge(x_q[tr], y[tr], x_q[te])
        y_tr_res = y[tr] - _fit_pred_ridge(x_q[tr], y[tr], x_q[tr])
        y_res_oof[te] = y[te] - p_q[te]
        if speech_bundle is not None:
            x_tr_f, x_te_f, _ = _strict_fold_circuit_matrices(
                speech_bundle, isos[tr], isos[te]
            )
        else:
            x_tr_f, x_te_f = x_z[tr], x_z[te]
        p_full[te] = _fit_pred_ridge(x_tr_f, y_tr_res, x_te_f)
        tr_t = [texts[int(i)] for i in tr]
        te_t = [texts[int(i)] for i in te]
        p_tf[te] = _fit_pred_tfidf(tr_t, y_tr_res, te_t)
        ranked = _rank_top_neurons(x_tr_f, y_tr_res)
        for k in CIRCUIT_KS:
            sel = ranked[:k]
            p_k[k][te] = _fit_pred_ridge(x_tr_f[:, sel], y_tr_res, x_te_f[:, sel])

    r2_q = _r2_score_safe(y, p_q)
    delta_full, ci_lo, ci_hi = bootstrap_delta_r2(y, p_q, p_q + p_full, isos)
    r2_res_k = {str(k): round(_r2_score_safe(y_res_oof, p_k[k]), 4) for k in CIRCUIT_KS}
    dr2_k = {str(k): round(_r2_score_safe(y, p_q + p_k[k]) - r2_q, 4) for k in CIRCUIT_KS}
    best_k = max(CIRCUIT_KS, key=lambda k: r2_res_k[str(k)])
    c15_ids, c15_w, c25_ids = _extract_canonical_circuit(x_z, x_q, y, elig_idx)
    return CircuitDimensionResult(
        dimension=dim,
        label=label,
        n_countries=n,
        r2_quant=round(r2_q, 4),
        r2_quant_plus_ica_full=round(_r2_score_safe(y, p_q + p_full), 4),
        r2_ica_on_resid_full=round(_r2_score_safe(y_res_oof, p_full), 4),
        delta_r2_full=round(delta_full, 4),
        ci_low=round(ci_lo, 4),
        ci_high=round(ci_hi, 4),
        r2_quant_plus_tfidf=round(_r2_score_safe(y, p_q + p_tf), 4),
        delta_r2_tfidf=round(_r2_score_safe(y, p_q + p_tf) - r2_q, 4),
        r2_resid_by_k=r2_res_k,
        delta_r2_by_k=dr2_k,
        best_k=best_k,
        best_k_r2_resid=r2_res_k[str(best_k)],
        circuit_15_neurons=c15_ids,
        circuit_15_weights=c15_w,
        circuit_25_neurons=c25_ids,
    )


def compute_circuit_overlap(
    results: list[CircuitDimensionResult],
    x_z_all: FloatArray,
    elig_idx: list[int],
    *,
    min_resid_r2: float = 0.05,
) -> dict[str, object]:
    """Compute pairwise Jaccard (top-25 IDs) and cosine similarity of circuit predictions."""
    active = [r for r in results if r.r2_ica_on_resid_full > min_resid_r2]
    dims = [r.dimension for r in active]
    pos_map = {n: i for i, n in enumerate(elig_idx)}
    n = len(active)
    jaccard = np.zeros((n, n), dtype=np.float64)
    # Use country-level z_score sum sign/pattern across top-15 circuit vectors
    vecs: list[FloatArray] = []
    for r in active:
        idx = [pos_map[j] for j in r.circuit_15_neurons if j in pos_map]
        w = np.asarray(
            [w for j, w in zip(r.circuit_15_neurons, r.circuit_15_weights, strict=True)
             if j in pos_map],
            dtype=np.float64,
        )
        vecs.append(np.asarray(x_z_all[:, idx] @ w, dtype=np.float64))
    corr_mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        si = set(active[i].circuit_25_neurons)
        for j in range(n):
            sj = set(active[j].circuit_25_neurons)
            union = len(si | sj)
            jaccard[i, j] = float(len(si & sj) / union) if union > 0 else 0.0
            corr_mat[i, j] = _safe_pearson(vecs[i], vecs[j])
    return {
        "dimensions": dims,
        "jaccard_top25": np.round(jaccard, 4).tolist(),
        "circuit_score_corr": np.round(corr_mat, 4).tolist(),
    }


def _eligible_neuron_indices(
    z_yd: FloatArray,
    iso3: StrArray,
    max_top1_share: float = 0.15,
) -> list[int]:
    top_n = min(100, len(iso3))
    elig: list[int] = []
    for j in range(z_yd.shape[1]):
        top_idx = np.argpartition(np.abs(z_yd[:, j]), -top_n)[-top_n:]
        _, counts = np.unique(iso3[top_idx], return_counts=True)
        if float(counts.max() / float(top_n)) < max_top1_share:
            elig.append(j)
    return elig


def _join_texts(series: pd.Series) -> str:
    return " ".join(str(x)[:1500] for x in series.tolist())


def _build_country_circuit_table(
    cache_dir: Path,
    atlas: pd.DataFrame,
) -> Result[tuple[pd.DataFrame, list[int], list[str], int]]:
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
    merged = (
        ungd_ica.merge(ungd_txt, on=["raw_country", "year"], how="inner")
        .merge(qdf, on=["iso3", "year"], how="inner")
        .sort_values(["iso3", "year"])
        .reset_index(drop=True)
    )
    x_raw = merged[ica_cols].to_numpy(dtype=np.float64)
    x_q_all = merged[list(QUANT_COLS)].to_numpy(dtype=np.float64)
    years = merged["year"].to_numpy(dtype=np.int64)
    iso3_arr = _str_array(merged["iso3"].tolist())
    z_yd = demean_by_year(orthogonalize_matrix_against_quant(x_raw, x_q_all), years)
    elig_idx = _eligible_neuron_indices(z_yd, iso3_arr)
    elig_cols = [ica_cols[i] for i in elig_idx]
    z_df = pd.DataFrame(z_yd[:, elig_idx], columns=cast(Any, elig_cols))
    z_df["iso3"] = iso3_arr
    z_ctry = cast(pd.DataFrame, z_df.groupby("iso3", as_index=False)[elig_cols].mean())
    q_ctry = cast(pd.DataFrame, merged.groupby("iso3", as_index=False)[list(QUANT_COLS)].mean())
    t_ctry = cast(pd.DataFrame, merged.groupby("iso3", as_index=False)["text"].agg(_join_texts))
    ctry = q_ctry.merge(z_ctry, on="iso3").merge(t_ctry, on="iso3").merge(atlas, on="iso3")
    return Ok((ctry, elig_idx, elig_cols, len(ica_cols)))


build_country_circuit_table = _build_country_circuit_table
eval_dimension_circuits = _eval_dimension_circuits


def load_speech_circuit_bundle(cache_dir: Path) -> Result[SpeechCircuitBundle]:
    """Load speech-level UNGD ICA + quant arrays for strict inside-fold preprocessing."""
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
    merged = (
        ungd_ica.merge(ungd_txt, on=["raw_country", "year"], how="inner")
        .merge(qdf, on=["iso3", "year"], how="inner")
        .sort_values(["iso3", "year"])
        .reset_index(drop=True)
    )
    return Ok(
        SpeechCircuitBundle(
            x_raw=merged[ica_cols].to_numpy(dtype=np.float64),
            x_q=merged[list(QUANT_COLS)].to_numpy(dtype=np.float64),
            years=merged["year"].to_numpy(dtype=np.int64),
            iso3=_str_array(merged["iso3"].tolist()),
        )
    )


def run_phase11_circuits(cache_dir: Path) -> Result[dict[str, object]]:
    """Run Phase 11: 16-dimension cultural atlas & sparse multi-neuron circuits (strict folds)."""
    atlas_res = fetch_expanded_culture_atlas(cache_dir)
    if isinstance(atlas_res, Err):
        return atlas_res
    atlas = atlas_res.value
    tbl_res = _build_country_circuit_table(cache_dir, atlas)
    if isinstance(tbl_res, Err):
        return tbl_res
    bundle_res = load_speech_circuit_bundle(cache_dir)
    if isinstance(bundle_res, Err):
        return bundle_res
    ctry, elig_idx, elig_cols, n_total = tbl_res.value
    speech_bundle = bundle_res.value
    ica_cols = [f"x_{i}" for i in range(n_total)]

    results: list[CircuitDimensionResult] = []
    for dim, label in CULTURE_ATLAS_SPECS:
        if dim not in ctry.columns:
            continue
        sub = ctry.dropna(subset=[dim, "vdem_pc1", "log_gdp_pcap"]).reset_index(drop=True)
        if len(sub) < 25:
            continue
        results.append(
            _eval_dimension_circuits(
                dim=dim,
                label=label,
                x_q=sub[list(QUANT_COLS)].to_numpy(dtype=np.float64),
                x_z=sub[elig_cols].to_numpy(dtype=np.float64),
                texts=[str(t) for t in sub["text"].tolist()],
                y=sub[dim].to_numpy(dtype=np.float64),
                isos=_str_array(sub["iso3"].tolist()),
                elig_idx=elig_idx,
                speech_bundle=speech_bundle,
            )
        )
    results.sort(key=lambda r: r.delta_r2_full, reverse=True)
    overlap = compute_circuit_overlap(results, ctry[elig_cols].to_numpy(np.float64), elig_idx)
    payload: dict[str, object] = {
        "cv_preprocessing": "strict_in_fold_orth_year_demean_and_entity_filter",
        "n_eligible_neurons": len(elig_idx),
        "n_total_neurons": len(ica_cols),
        "n_dimensions_tested": len(results),
        "n_atlas_countries": len(atlas),
        "circuit_ks": list(CIRCUIT_KS),
        "dimensions": [asdict(r) for r in results],
        "overlap": overlap,
    }
    out_path = cache_dir / "results" / "cultural_circuits_phase11.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return Ok(payload)


def main() -> None:
    res = run_phase11_circuits(Path(".cache"))
    if isinstance(res, Err):
        raise SystemExit(f"[{res.stage}] {res.message}")
    d = res.value
    print(
        f"DONE Phase 11: {d['n_dimensions_tested']} dims, "
        f"eligible_neurons={d['n_eligible_neurons']}/{d['n_total_neurons']}"
    )
    for r in cast(list[dict[str, object]], d["dimensions"]):
        rk = cast(dict[str, float], r["r2_resid_by_k"])
        print(
            f"  {r['dimension']:22s} n={r['n_countries']:3d} Q={r['r2_quant']:+.3f} "
            f"ResF={r['r2_ica_on_resid_full']:+.3f} dR2={r['delta_r2_full']:+.3f}"
            f"[{r['ci_low']:+.3f},{r['ci_high']:+.3f}] "
            f"K1={rk['1']:+.3f} K15={rk['15']:+.3f} K50={rk['50']:+.3f}"
        )


if __name__ == "__main__":
    main()
