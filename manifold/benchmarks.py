"""Classical NLP baselines, independent non-V-Dem outcomes, and nonlinear ceiling checks."""

from __future__ import annotations

import json
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler

from manifold.atlas import compute_event_targets, compute_past_changes, regime_base_rates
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
from manifold.types import (
    BoolArray,
    Err,
    FloatArray,
    IntArray,
    Ok,
    Result,
    ScalerState,
    StatePanel,
)

N_BOOTSTRAP = 1000
_RIDGE_ALPHAS: FloatArray = np.asarray(np.logspace(-1.0, 5.0, 13), dtype=np.float64)
_RECOVERY_TARGETS: tuple[str, ...] = (
    "vdem_pc1",
    "vdem_pc2",
    "regime",
    "log_gdp_pcap",
    "life_expectancy",
    "ti_cpi",
    "gini",
    "cantril_ladder",
)
_TWFE_TARGETS: tuple[str, ...] = ("vdem_pc1", "life_expectancy", "log_gdp_pcap")
_UNGD_CUTOFFS: tuple[int, ...] = (1995, 2000, 2005, 2010)
_FROZEN_CUTOFFS: tuple[int, ...] = (1989, 1994, 1999, 2004, 2009, 2014, 2019)
_MACRO_CUTOFFS: tuple[int, ...] = (1995, 2000, 2005, 2010, 2015, 2019)

UNGD_ISO3_TO_NAME: dict[str, str] = {
    "ARG": "ARGENTINA",
    "AUS": "AUSTRALIA",
    "AUT": "AUSTRIA",
    "BEL": "BELGIUM",
    "BGD": "BANGLADESH",
    "BRA": "BRAZIL",
    "CAN": "CANADA",
    "CHE": "SWITZERLAND",
    "CHL": "CHILE",
    "CHN": "CHINA",
    "COL": "COLOMBIA",
    "CUB": "CUBA",
    "CZE": "CZECH REPUBLIC",
    "DEU": "GERMANY",
    "DNK": "DENMARK",
    "DZA": "ALGERIA",
    "EGY": "EGYPT",
    "ESP": "SPAIN",
    "ETH": "ETHIOPIA",
    "FIN": "FINLAND",
    "FRA": "FRANCE",
    "GBR": "UNITED KINGDOM OF GREAT BRITAIN AND NORTHERN IRELAND",
    "GHA": "GHANA",
    "GRC": "GREECE",
    "HUN": "HUNGARY",
    "IDN": "INDONESIA",
    "IND": "INDIA",
    "IRN": "IRAN (ISLAMIC REPUBLIC OF)",
    "IRQ": "IRAQ",
    "ISR": "ISRAEL",
    "ITA": "ITALY",
    "JPN": "JAPAN",
    "KEN": "KENYA",
    "KOR": "KOREA (REPUBLIC OF)",
    "MAR": "MOROCCO",
    "MEX": "MEXICO",
    "MYS": "MALAYSIA",
    "NGA": "NIGERIA",
    "NLD": "NETHERLANDS",
    "NOR": "NORWAY",
    "NZL": "NEW ZEALAND",
    "PAK": "PAKISTAN",
    "PER": "PERU",
    "PHL": "PHILIPPINES",
    "POL": "POLAND",
    "PRK": "KOREA (DEMOCRATIC PEOPLE'S REPUBLIC OF)",
    "PRT": "PORTUGAL",
    "ROU": "ROMANIA",
    "RUS": "RUSSIAN FEDERATION",
    "RWA": "RWANDA",
    "SAU": "SAUDI ARABIA",
    "SGP": "SINGAPORE",
    "SUN": "SOVIET UNION",
    "SWE": "SWEDEN",
    "SYR": "SYRIAN ARAB REPUBLIC",
    "THA": "THAILAND",
    "TUR": "TURKEY",
    "UKR": "UKRAINE",
    "USA": "UNITED STATES OF AMERICA",
    "VEN": "VENEZUELA (BOLIVARIAN REPUBLIC OF)",
    "VNM": "VIET NAM",
    "ZAF": "SOUTH AFRICA",
}

UCDP_LOCATION_OVERRIDES: dict[str, str] = {
    "bosnia-herzegovina": "BIH",
    "cambodia (kampuchea)": "KHM",
    "congo": "COG",
    "dr congo (zaire)": "COD",
    "gambia": "GMB",
    "madagascar (malagasy)": "MDG",
    "myanmar (burma)": "MMR",
    "russia (soviet union)": "RUS",
    "serbia (yugoslavia)": "SRB",
    "south vietnam": "VDR",
    "turkey": "TUR",
    "vietnam (north vietnam)": "VNM",
    "yemen (north yemen)": "YEM",
    "zimbabwe (rhodesia)": "ZWE",
}

RepresentationKind = Literal["tfidf_ridge", "tfidf_svd256_ridge", "ica_lens_ridge"]


@dataclass(frozen=True, slots=True)
class BootstrapCI:
    """Country-clustered bootstrap point estimate and 95% percentile interval."""

    estimate: float
    ci_low: float
    ci_high: float
    n_boot: int
    n_clusters: int


@dataclass(frozen=True, slots=True)
class BinaryEval:
    """Pooled out-of-sample binary classification metrics with clustered deltas."""

    label: str
    n: int
    events: int
    n_countries: int
    brier: float
    average_precision: float | None
    roc_auc: float | None
    brier_gain_vs_ref: BootstrapCI | None
    auc_gain_vs_ref: BootstrapCI | None


@dataclass(frozen=True, slots=True)
class RecoveryEval:
    """Out-of-sample GroupKFold(5) continuous recovery score."""

    target: str
    representation: RepresentationKind
    n: int
    n_countries: int
    r2_group_country: float
    rmse: float


@dataclass(frozen=True, slots=True)
class RecoveryDelta:
    """Paired country-clustered ΔR² comparison between two representations."""

    target: str
    candidate: RepresentationKind
    baseline: RepresentationKind
    delta_r2: BootstrapCI


@dataclass(frozen=True, slots=True)
class TwfeSignal:
    """Two-way fixed-effects (country + year demeaned, no CHN) signal comparison."""

    target: str
    representation: str
    n: int
    n_countries: int
    best_feature: str
    best_r: float
    best_p: float
    r2_kfold: float
    r2_group_country: float


@dataclass(frozen=True, slots=True)
class DomainSpeedSignal:
    """Raw trailing 1-year domain speed association with future armed conflict onset."""

    domain: str
    n_features: int
    n: int
    events: int
    spearman_rho: float
    spearman_p: float
    auc: float
    auc_ci_low: float
    auc_ci_high: float


@dataclass(frozen=True, slots=True)
class CorpusJoinStats:
    """Integrity metadata for joining extracted UNGD ICA rows to raw speech text."""

    ica_ungd_rows: int
    matched_rows: int
    match_rate: float
    n_iso3: int
    year_min: int
    year_max: int


@dataclass(frozen=True, slots=True)
class UcdpMeta:
    """Summary metadata for the cached UCDP/PRIO country-year conflict table."""

    n_rows: int
    n_countries: int
    year_min: int
    year_max: int
    conflict_rows: int
    war_rows: int
    unmatched_locations: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class BenchmarkSuiteResult:
    """Complete JSON-serializable output of baselines, outcomes, and ceiling checks."""

    ungd_join: CorpusJoinStats
    tfidf_recovery: tuple[RecoveryEval, ...]
    tfidf_recovery_deltas: tuple[RecoveryDelta, ...]
    tfidf_twfe: tuple[TwfeSignal, ...]
    ungd_forecast: tuple[BinaryEval, ...]
    macro_gdp_contraction: tuple[BinaryEval, ...]
    macro_inflation_onset: tuple[BinaryEval, ...]
    macro_ica_gdp_contraction: tuple[BinaryEval, ...]
    macro_ica_inflation_onset: tuple[BinaryEval, ...]
    ucdp_meta: UcdpMeta
    ucdp_conflict_onset: tuple[BinaryEval, ...]
    ucdp_war_onset: tuple[BinaryEval, ...]
    ucdp_domain_speeds: tuple[DomainSpeedSignal, ...]
    nonlinear_ceiling: tuple[BinaryEval, ...]


@dataclass(frozen=True, slots=True)
class _FoldArrays:
    """Aligned model feature matrix and split masks for one chronological benchmark."""

    years: IntArray
    outcome_ends: IntArray
    events: IntArray
    regimes: IntArray
    countries: tuple[str, ...]
    x_map: dict[str, FloatArray]
    ref_label: str


@dataclass(frozen=True, slots=True)
class _ClusterIndex:
    """Precomputed row-index lists per country for fast cluster bootstrapping."""

    groups: tuple[IntArray, ...]
    n_clusters: int


def _build_cluster_index(countries: tuple[str, ...] | list[str]) -> _ClusterIndex:
    buckets: dict[str, list[int]] = {}
    for idx, c in enumerate(countries):
        buckets.setdefault(c, []).append(idx)
    groups = tuple(np.asarray(v, dtype=np.int64) for v in buckets.values())
    return _ClusterIndex(groups=groups, n_clusters=len(groups))


def _bootstrap_ci(
    estimate: float,
    samples: list[float],
    n_boot: int,
    n_clusters: int,
) -> BootstrapCI:
    if not samples:
        return BootstrapCI(estimate, float("nan"), float("nan"), 0, n_clusters)
    arr = np.asarray(samples, dtype=np.float64)
    lo, hi = np.quantile(arr, [0.025, 0.975])
    return BootstrapCI(
        estimate=float(estimate),
        ci_low=float(lo),
        ci_high=float(hi),
        n_boot=len(samples),
        n_clusters=n_clusters,
    )


def _sample_cluster_rows(
    cidx: _ClusterIndex,
    rng: np.random.Generator,
) -> IntArray:
    picks = rng.integers(0, cidx.n_clusters, size=cidx.n_clusters)
    return np.concatenate([cidx.groups[int(k)] for k in picks])


def cluster_bootstrap_delta_brier(
    events: IntArray,
    p_ref: FloatArray,
    p_cand: FloatArray,
    countries: tuple[str, ...],
    *,
    n_boot: int = N_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> BootstrapCI:
    """Bootstrap ΔBrier = Brier(ref) - Brier(cand); positive values favor cand."""
    est = float(brier_score_loss(events, p_ref) - brier_score_loss(events, p_cand))
    cidx = _build_cluster_index(countries)
    diffs = (events - p_ref) ** 2 - (events - p_cand) ** 2
    cluster_sums = np.asarray([diffs[g].sum() for g in cidx.groups], dtype=np.float64)
    cluster_cnts = np.asarray([len(g) for g in cidx.groups], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, cidx.n_clusters, size=(n_boot, cidx.n_clusters))
    boot = cluster_sums[idx].sum(axis=1) / cluster_cnts[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return BootstrapCI(est, float(lo), float(hi), n_boot, cidx.n_clusters)


def _fast_roc_auc(y_true: IntArray, scores: FloatArray) -> float:
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = np.asarray(rankdata(scores), dtype=np.float64)
    pos_sum = float(ranks[y_true == 1].sum())
    return (pos_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def cluster_bootstrap_delta_auc(
    events: IntArray,
    p_ref: FloatArray,
    p_cand: FloatArray,
    countries: tuple[str, ...],
    *,
    n_boot: int = N_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> BootstrapCI:
    """Bootstrap ΔAUC = AUC(cand) - AUC(ref); positive values favor cand."""
    if len(np.unique(events)) < 2:
        return BootstrapCI(float("nan"), float("nan"), float("nan"), 0, len(set(countries)))
    est = _fast_roc_auc(events, p_cand) - _fast_roc_auc(events, p_ref)
    cidx = _build_cluster_index(countries)
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(n_boot):
        rows = _sample_cluster_rows(cidx, rng)
        yr = events[rows]
        if len(np.unique(yr)) == 2:
            samples.append(_fast_roc_auc(yr, p_cand[rows]) - _fast_roc_auc(yr, p_ref[rows]))
    return _bootstrap_ci(est, samples, n_boot, cidx.n_clusters)


def cluster_bootstrap_auc(
    events: IntArray,
    scores: FloatArray,
    countries: tuple[str, ...],
    *,
    n_boot: int = N_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> BootstrapCI:
    """Bootstrap ROC AUC for a single score vector clustered by country."""
    if len(np.unique(events)) < 2:
        return BootstrapCI(float("nan"), float("nan"), float("nan"), 0, len(set(countries)))
    est = _fast_roc_auc(events, scores)
    cidx = _build_cluster_index(countries)
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(n_boot):
        rows = _sample_cluster_rows(cidx, rng)
        yr = events[rows]
        if len(np.unique(yr)) == 2:
            samples.append(_fast_roc_auc(yr, scores[rows]))
    return _bootstrap_ci(est, samples, n_boot, cidx.n_clusters)


def cluster_bootstrap_delta_r2(
    y_true: FloatArray,
    p_ref: FloatArray,
    p_cand: FloatArray,
    countries: tuple[str, ...],
    *,
    n_boot: int = N_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> BootstrapCI:
    """Bootstrap ΔR² = R²(cand) - R²(ref); positive values favor cand."""
    cidx = _build_cluster_index(countries)
    est = _r2_score(y_true, p_cand) - _r2_score(y_true, p_ref)
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(n_boot):
        rows = _sample_cluster_rows(cidx, rng)
        samples.append(_r2_score(y_true[rows], p_cand[rows]) - _r2_score(y_true[rows], p_ref[rows]))
    return _bootstrap_ci(est, samples, n_boot, cidx.n_clusters)


def _r2_score(y_true: FloatArray, y_pred: FloatArray) -> float:
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return 1.0 - float(np.sum((y_true - y_pred) ** 2)) / ss_tot


def demean_two_way(
    values: FloatArray,
    countries: list[str] | tuple[str, ...],
    years: IntArray,
    n_iter: int = 4,
) -> FloatArray:
    """Remove additive country and year fixed effects by alternating projections."""
    arr = np.asarray(values, dtype=np.float64).copy()
    was_1d = arr.ndim == 1
    mat = arr[:, None] if was_1d else arr
    c_codes = np.asarray(pd.Categorical(countries).codes, dtype=np.intp)
    y_codes = np.asarray(pd.Categorical(years).codes, dtype=np.intp)
    for _ in range(n_iter):
        mat = _subtract_group_means(mat, c_codes)
        mat = _subtract_group_means(mat, y_codes)
    return mat[:, 0] if was_1d else mat


def _subtract_group_means(mat: FloatArray, codes: npt.NDArray[np.intp]) -> FloatArray:
    out = mat.copy()
    n_groups = int(codes.max()) + 1 if len(codes) else 0
    for g in range(n_groups):
        mask = codes == g
        if bool(mask.any()):
            out[mask] -= out[mask].mean(axis=0, keepdims=True)
    return out


def compute_scalar_speed(changes: FloatArray, scaler: ScalerState) -> FloatArray:
    """Compute rotationally invariant trailing speed log(1 + ||Δx_scaled||₂)."""
    sel = finite_matrix(changes)[:, scaler.keep]
    filled = np.where(np.isfinite(sel), sel, 0.0)
    scaled = (filled / scaler.scales) * scaler.weights
    return np.asarray(np.log1p(np.linalg.norm(scaled, axis=1)), dtype=np.float64)


def compute_domain_speeds(
    changes: FloatArray,
    groups: tuple[str, ...],
    scaler: ScalerState,
) -> tuple[FloatArray, tuple[str, ...], tuple[int, ...]]:
    """Compute log(1 + ||Δx_g||₂) per institutional domain using fitted scaler."""
    sel_groups = [g for g, keep in zip(groups, scaler.keep, strict=True) if keep]
    sel_chg = finite_matrix(changes)[:, scaler.keep]
    filled = np.where(np.isfinite(sel_chg), sel_chg, 0.0)
    z_chg = filled / scaler.scales
    domains = tuple(sorted(set(sel_groups)))
    cols: list[FloatArray] = []
    counts: list[int] = []
    for dom in domains:
        idx = np.asarray([i for i, g in enumerate(sel_groups) if g == dom], dtype=np.int64)
        norm = np.linalg.norm(z_chg[:, idx], axis=1) / np.sqrt(float(len(idx)))
        cols.append(np.asarray(np.log1p(norm), dtype=np.float64))
        counts.append(len(idx))
    return np.column_stack(cols), domains, tuple(counts)


def _standardize_pair(x_tr: FloatArray, x_te: FloatArray) -> tuple[FloatArray, FloatArray]:
    medians = np.nanmedian(x_tr, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    tr_f = np.where(np.isfinite(x_tr), x_tr, medians)
    te_f = np.where(np.isfinite(x_te), x_te, medians)
    means = tr_f.mean(axis=0)
    scales = tr_f.std(axis=0)
    scales = np.where(scales > 1e-12, scales, 1.0)
    return (tr_f - means) / scales, (te_f - means) / scales


def _panel_iso_frame(panel: StatePanel) -> pd.DataFrame:
    iso = [
        (code if code is not None and len(code) > 0 else country).strip().upper()
        for code, country in zip(panel.source_codes, panel.countries, strict=True)
    ]
    return pd.DataFrame(
        {
            "iso3": iso,
            "year": panel.years.astype(int),
            "regime": panel.regimes,
            "country_id": list(panel.countries),
        }
    )


def build_panel_vdem_pca(panel: StatePanel, n_components: int = 3) -> pd.DataFrame:
    """Compute V-Dem expert-interval PCA axes aligned by (iso3, year, regime)."""
    cand = np.asarray(
        [i for i, f in enumerate(panel.features) if f.analysis_role == "expert_interval"],
        dtype=np.int64,
    )
    groups = tuple(panel.features[int(i)].group for i in cand)
    vals = panel.values[:, cand]
    scaler = fit_balanced_scaler(vals, groups, FORECAST_MIN_FEATURE_COV, FORECAST_MIN_STATE_COV)
    cov = scaler_coverage(scaler, vals)
    x_bal = transform_balanced(scaler, vals)
    pca = PCA(n_components=n_components, svd_solver="full", random_state=DEFAULT_SEED)
    coords = np.asarray(pca.fit_transform(x_bal), dtype=np.float64)
    if coords.shape[0] > 0 and np.isfinite(vals[:, 0]).any():
        coords = _orient_pc1(coords, panel)
    out = _panel_iso_frame(panel)
    for k in range(n_components):
        col = np.where(cov >= FORECAST_MIN_STATE_COV, coords[:, k], np.nan)
        out[f"vdem_pc{k + 1}"] = col
    return out


def _orient_pc1(coords: FloatArray, panel: StatePanel) -> FloatArray:
    out = coords.copy()
    ids = panel.feature_ids
    if "v2x_polyarchy" not in ids:
        return out
    idx = ids.index("v2x_polyarchy")
    poly = panel.values[:, idx]
    valid = np.isfinite(poly) & np.isfinite(out[:, 0])
    if int(valid.sum()) >= 5:
        corr = float(np.corrcoef(poly[valid], out[valid, 0])[0, 1])
        if corr < 0.0:
            out[:, 0] = -out[:, 0]
    return out


def join_ungd_ica_corpus(
    ica_path: Path,
    ungd_path: Path,
) -> Result[tuple[pd.DataFrame, CorpusJoinStats]]:
    """Join extracted UNGD ICA rows with raw speech text via exact ISO3 mapping."""
    if not ica_path.exists() or not ungd_path.exists():
        return Err(
            message=f"Missing ICA or UNGD parquet: {ica_path}, {ungd_path}",
            stage="join_ungd_ica_corpus",
        )
    ica_df = pd.read_parquet(ica_path)
    ica_u = ica_df.loc[ica_df["channel"] == "ungd"].copy()
    ica_u["iso3"] = ica_u["iso3"].astype(str).str.strip().str.upper()
    ica_u["year"] = ica_u["year"].astype(int)
    ungd = pd.read_parquet(ungd_path).copy()
    rev_map = {name: code for code, name in UNGD_ISO3_TO_NAME.items()}
    ungd["iso3_code"] = ungd["iso3"].astype(str).str.strip().str.upper().map(rev_map)
    ungd_sub = (
        ungd.dropna(subset=["iso3_code"])
        .loc[:, ["iso3_code", "year", "text"]]
        .rename(columns={"iso3_code": "iso3"})
    )
    ungd_sub["year"] = ungd_sub["year"].astype(int)
    ungd_sub = ungd_sub.drop_duplicates(subset=["iso3", "year"], keep="last")
    merged = ica_u.merge(ungd_sub, on=["iso3", "year"], how="left")
    matched = int(merged["text"].notna().sum())
    total = len(merged)
    stats = CorpusJoinStats(
        ica_ungd_rows=total,
        matched_rows=matched,
        match_rate=float(matched / total) if total > 0 else 0.0,
        n_iso3=int(merged["iso3"].nunique()),
        year_min=int(merged["year"].min()),
        year_max=int(merged["year"].max()),
    )
    clean = merged.dropna(subset=["text"]).reset_index(drop=True)
    return Ok((clean, stats))


def _map_ucdp_location(loc: str, panel_name_map: dict[str, str]) -> str | None:
    key = loc.strip().lower()
    if key in UCDP_LOCATION_OVERRIDES:
        return UCDP_LOCATION_OVERRIDES[key]
    return panel_name_map.get(key)


def _explode_ucdp_events(
    raw_df: pd.DataFrame,
    panel_name_map: dict[str, str],
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    rows: list[tuple[str, int, int, int]] = []
    unmatched: set[str] = set()
    for _, rec in raw_df.iterrows():
        yr = int(rec["year"])
        intensity = int(rec["intensity_level"])
        ctype = int(rec["type_of_conflict"])
        for loc in str(rec["location"]).split(","):
            iso = _map_ucdp_location(loc, panel_name_map)
            if iso is None:
                unmatched.add(loc.strip())
                continue
            rows.append((iso, yr, intensity, ctype))
    ev = pd.DataFrame(
        rows,
        columns=pd.Index(["iso3", "year", "intensity_level", "type_of_conflict"]),
    )
    ev["intrastate_flag"] = (ev["type_of_conflict"] >= 3).astype(int)
    ev["interstate_flag"] = (ev["type_of_conflict"] == 2).astype(int)
    agg = pd.DataFrame(
        ev.groupby(["iso3", "year"], as_index=False).agg(
            n_conflicts=("intensity_level", "size"),
            max_intensity=("intensity_level", "max"),
            intrastate_conflict=("intrastate_flag", "max"),
            interstate_conflict=("interstate_flag", "max"),
        )
    )
    return agg, tuple(sorted(unmatched))


def load_or_build_ucdp_parquet(
    panel: StatePanel,
    zip_path: Path,
    parquet_path: Path,
) -> Result[tuple[pd.DataFrame, UcdpMeta]]:
    """Build or load country-year UCDP/PRIO ACD conflict indicators for panel years."""
    unmatched: tuple[str, ...] = ()
    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
    else:
        if not zip_path.exists():
            return Err(message=f"UCDP archive missing: {zip_path}", stage="load_ucdp")
        with zipfile.ZipFile(zip_path) as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
            if not csv_names:
                return Err(message="No CSV found inside UCDP zip.", stage="load_ucdp")
            with zf.open(csv_names[0]) as fh:
                raw_df = pd.read_csv(fh, low_memory=False)
        name_map = {
            name.strip().lower(): code.strip().upper()
            for name, code in zip(panel.names, panel.source_codes, strict=True)
            if code is not None and len(code) > 0
        }
        agg, unmatched = _explode_ucdp_events(raw_df, name_map)
        base = _panel_iso_frame(panel)
        base = base.loc[(base["year"] >= 1946) & (base["year"] <= 2024), ["iso3", "year"]].copy()
        base = base.drop_duplicates(subset=["iso3", "year"])
        df = base.merge(agg, on=["iso3", "year"], how="left")
        for col in ("n_conflicts", "max_intensity", "intrastate_conflict", "interstate_conflict"):
            df[col] = df[col].fillna(0).astype(int)
        df["conflict"] = (df["n_conflicts"] > 0).astype(int)
        df["war"] = (df["max_intensity"] >= 2).astype(int)
        df = df.sort_values(["iso3", "year"]).reset_index(drop=True)
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(parquet_path, index=False)
    meta = UcdpMeta(
        n_rows=len(df),
        n_countries=int(df["iso3"].nunique()),
        year_min=int(df["year"].min()),
        year_max=int(df["year"].max()),
        conflict_rows=int(df["conflict"].sum()),
        war_rows=int(df["war"].sum()),
        unmatched_locations=unmatched,
    )
    return Ok((df, meta))


def _attach_recovery_targets(
    corpus: pd.DataFrame,
    vdem_pca: pd.DataFrame,
    wb_df: pd.DataFrame,
    att_df: pd.DataFrame,
) -> pd.DataFrame:
    df = corpus.copy()
    df["panel_iso3"] = df["iso3"].replace({"SUN": "RUS"})
    vp = vdem_pca.drop_duplicates(subset=["iso3", "year"], keep="last").rename(
        columns={"iso3": "panel_iso3"}
    )
    wb = wb_df.copy()
    wb["panel_iso3"] = wb["iso3"].astype(str).str.strip().str.upper()
    wb["year"] = wb["year"].astype(int)
    wb["log_gdp_pcap"] = np.log(np.where(wb["gdp_pcap_ppp"] > 0.0, wb["gdp_pcap_ppp"], np.nan))
    wb = wb.drop_duplicates(subset=["panel_iso3", "year"], keep="last")
    att = att_df.copy()
    att["panel_iso3"] = att["iso3"].astype(str).str.strip().str.upper()
    att["year"] = att["year"].astype(int)
    att = att.drop_duplicates(subset=["panel_iso3", "year"], keep="last")
    merged = df.merge(
        vp[["panel_iso3", "year", "vdem_pc1", "vdem_pc2", "regime"]],
        on=["panel_iso3", "year"],
        how="left",
    )
    merged = merged.merge(
        wb[["panel_iso3", "year", "log_gdp_pcap", "life_expectancy", "gini"]],
        on=["panel_iso3", "year"],
        how="left",
    )
    merged = merged.merge(
        att[["panel_iso3", "year", "ti_cpi", "cantril_ladder"]],
        on=["panel_iso3", "year"],
        how="left",
    )
    return merged


def _tokenize_ngrams(texts: list[str]) -> csr_matrix:
    """Stateless per-document word 1-2 gram counts (no cross-document leakage)."""
    cv = CountVectorizer(ngram_range=(1, 2))
    return cast(csr_matrix, cv.fit_transform(texts))


def _fit_fold_tfidf(
    counts_tr: csr_matrix,
    counts_te: csr_matrix,
    max_features: int = 10000,
) -> tuple[csr_matrix, csr_matrix]:
    """Select top-k n-grams and fit sublinear IDF strictly on training fold."""
    tf_sum = np.asarray(counts_tr.sum(axis=0), dtype=np.float64).ravel()
    nonzero = int((tf_sum > 0.0).sum())
    k = min(max_features, nonzero)
    if k < len(tf_sum):
        top = np.argpartition(-tf_sum, k)[:k]
        top = top[np.argsort(-tf_sum[top])]
    else:
        top = np.argsort(-tf_sum)
    tr_sub = cast(csr_matrix, counts_tr[:, top])
    te_sub = cast(csr_matrix, counts_te[:, top])
    trans = TfidfTransformer(sublinear_tf=True)
    return (
        cast(csr_matrix, trans.fit_transform(tr_sub)),
        cast(csr_matrix, trans.transform(te_sub)),
    )


def _fit_ridge_pred(
    x_tr: FloatArray | csr_matrix,
    y_tr: FloatArray,
    x_te: FloatArray | csr_matrix,
) -> FloatArray:
    model = RidgeCV(alphas=_RIDGE_ALPHAS)
    model.fit(x_tr, y_tr)
    return np.asarray(model.predict(x_te), dtype=np.float64)


def run_tfidf_vs_ica_recovery(
    merged: pd.DataFrame,
    ica_cols: list[str],
) -> tuple[tuple[RecoveryEval, ...], tuple[RecoveryDelta, ...]]:
    """Compare TF-IDF, TF-IDF+SVD(256), and Qwen3.5-9B ICA Lens on GroupKFold(5)."""
    reps: tuple[RepresentationKind, ...] = ("tfidf_ridge", "tfidf_svd256_ridge", "ica_lens_ridge")
    scores: list[RecoveryEval] = []
    deltas: list[RecoveryDelta] = []
    ica_all = merged[ica_cols].to_numpy(dtype=np.float64)
    counts_all = _tokenize_ngrams(merged["text"].astype(str).tolist())
    groups_all = np.asarray(merged["panel_iso3"].astype(str).tolist(), dtype=np.str_)
    fold_cache: dict[tuple[int, ...], list[_RecoveryFold]] = {}
    for target in _RECOVERY_TARGETS:
        y_all = finite_matrix(merged[target].to_numpy(dtype=np.float64))
        valid = np.flatnonzero(np.isfinite(y_all))
        if len(valid) < 25:
            continue
        y_sub = y_all[valid]
        g_sub = groups_all[valid]
        g_tup = tuple(str(g) for g in g_sub)
        mask_key = tuple(int(i) for i in valid)
        if mask_key not in fold_cache:
            fold_cache[mask_key] = _build_recovery_folds(valid, counts_all, ica_all, g_sub)
        oof_map = _eval_recovery_from_folds(reps, fold_cache[mask_key], y_sub)
        for rep in reps:
            preds = oof_map[rep]
            rmse = float(np.sqrt(np.mean((y_sub - preds) ** 2)))
            scores.append(
                RecoveryEval(
                    target, rep, len(y_sub), len(set(g_tup)), _r2_score(y_sub, preds), rmse
                )
            )
        for base in ("tfidf_ridge", "tfidf_svd256_ridge"):
            ci = cluster_bootstrap_delta_r2(
                y_sub, oof_map[base], oof_map["ica_lens_ridge"], g_tup
            )
            deltas.append(RecoveryDelta(target, "ica_lens_ridge", base, ci))
    return tuple(scores), tuple(deltas)


_RecoveryFold = tuple[
    IntArray, csr_matrix, csr_matrix, FloatArray, FloatArray, FloatArray, FloatArray
]


def _build_recovery_folds(
    valid: IntArray,
    counts_all: csr_matrix,
    ica_all: FloatArray,
    g_sub: npt.NDArray[np.str_],
) -> list[_RecoveryFold]:
    c_sub = cast(csr_matrix, counts_all[valid])
    ica_sub = ica_all[valid]
    out: list[_RecoveryFold] = []
    dummy_y = np.zeros(len(valid), dtype=np.float64)
    for tr_idx, te_idx in GroupKFold(n_splits=5).split(ica_sub, dummy_y, groups=g_sub):
        tf_tr, tf_te = _fit_fold_tfidf(
            cast(csr_matrix, c_sub[tr_idx]),
            cast(csr_matrix, c_sub[te_idx]),
            max_features=10000,
        )
        shape_tr = cast(tuple[int, int], tf_tr.shape)
        n_svd = min(256, shape_tr[0] - 1, shape_tr[1] - 1)
        svd = TruncatedSVD(n_components=n_svd, random_state=DEFAULT_SEED)
        sv_tr = np.asarray(svd.fit_transform(tf_tr), dtype=np.float64)
        sv_te = np.asarray(svd.transform(tf_te), dtype=np.float64)
        sc = StandardScaler()
        ic_tr = np.asarray(sc.fit_transform(ica_sub[tr_idx]), dtype=np.float64)
        ic_te = np.asarray(sc.transform(ica_sub[te_idx]), dtype=np.float64)
        out.append((np.asarray(te_idx, dtype=np.int64), tf_tr, tf_te, sv_tr, sv_te, ic_tr, ic_te))
    return out


def _eval_recovery_from_folds(
    reps: tuple[RepresentationKind, ...],
    folds: list[_RecoveryFold],
    y_sub: FloatArray,
) -> dict[RepresentationKind, FloatArray]:
    oof: dict[RepresentationKind, FloatArray] = {r: np.empty(len(y_sub)) for r in reps}
    all_idx = np.arange(len(y_sub), dtype=np.int64)
    for te_idx, tf_tr, tf_te, sv_tr, sv_te, ic_tr, ic_te in folds:
        tr_mask = np.ones(len(y_sub), dtype=np.bool_)
        tr_mask[te_idx] = False
        y_tr = y_sub[all_idx[tr_mask]]
        oof["tfidf_ridge"][te_idx] = _fit_ridge_pred(tf_tr, y_tr, tf_te)
        oof["tfidf_svd256_ridge"][te_idx] = _fit_ridge_pred(sv_tr, y_tr, sv_te)
        oof["ica_lens_ridge"][te_idx] = _fit_ridge_pred(ic_tr, y_tr, ic_te)
    return oof


def _best_twfe_corr(
    x_dm: FloatArray,
    y_dm: FloatArray,
    names: list[str],
) -> tuple[str, float, float]:
    best_idx = 0
    best_r = 0.0
    best_p = 1.0
    for j in range(x_dm.shape[1]):
        col = x_dm[:, j]
        if float(np.std(col)) < 1e-12:
            continue
        res = pearsonr(col, y_dm)
        r_val = float(res.statistic)  # type: ignore[union-attr]
        if abs(r_val) > abs(best_r):
            best_r = r_val
            best_p = float(res.pvalue)  # type: ignore[union-attr]
            best_idx = j
    return names[best_idx], best_r, best_p


def _twfe_cv_r2(
    x_dm: FloatArray,
    y_dm: FloatArray,
    countries: list[str],
    grouped: bool,
) -> float:
    oof = np.empty(len(y_dm), dtype=np.float64)
    splitter = (
        GroupKFold(n_splits=5).split(x_dm, y_dm, groups=np.asarray(countries))
        if grouped
        else KFold(n_splits=5, shuffle=True, random_state=DEFAULT_SEED).split(x_dm)
    )
    for tr_idx, te_idx in splitter:
        scaler = StandardScaler()
        x_tr = np.asarray(scaler.fit_transform(x_dm[tr_idx]), dtype=np.float64)
        x_te = np.asarray(scaler.transform(x_dm[te_idx]), dtype=np.float64)
        reg = RidgeCV(alphas=_RIDGE_ALPHAS)
        reg.fit(x_tr, y_dm[tr_idx])
        oof[te_idx] = np.asarray(reg.predict(x_te), dtype=np.float64)
    return _r2_score(y_dm, oof)


def run_tfidf_vs_ica_twfe(
    merged: pd.DataFrame,
    ica_cols: list[str],
) -> tuple[TwfeSignal, ...]:
    """Compare country+year demeaned (no CHN) single-feature and multivariate signals."""
    no_chn = merged.loc[merged["panel_iso3"] != "CHN"].reset_index(drop=True)
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, sublinear_tf=True, min_df=5)
    tf_sparse = cast(csr_matrix, vec.fit_transform(no_chn["text"].astype(str)))
    tf_mat = np.asarray(tf_sparse.toarray(), dtype=np.float64)
    tf_names = [str(n) for n in vec.get_feature_names_out()]
    ica_mat = no_chn[ica_cols].to_numpy(dtype=np.float64)
    results: list[TwfeSignal] = []
    for target in _TWFE_TARGETS:
        y_raw = finite_matrix(no_chn[target].to_numpy(dtype=np.float64))
        valid = np.flatnonzero(np.isfinite(y_raw))
        if len(valid) < 40:
            continue
        countries = no_chn["panel_iso3"].iloc[valid].astype(str).tolist()
        years = no_chn["year"].iloc[valid].to_numpy(dtype=np.int64)
        y_dm = demean_two_way(y_raw[valid], countries, years)
        for rep_name, mat, fnames in (
            ("tfidf_top3000", tf_mat[valid], tf_names),
            ("ica_lens_4096", ica_mat[valid], ica_cols),
        ):
            x_dm = demean_two_way(mat, countries, years)
            best_f, best_r, best_p = _best_twfe_corr(x_dm, y_dm, fnames)
            results.append(
                TwfeSignal(
                    target=target,
                    representation=rep_name,
                    n=len(valid),
                    n_countries=len(set(countries)),
                    best_feature=best_f,
                    best_r=best_r,
                    best_p=best_p,
                    r2_kfold=_twfe_cv_r2(x_dm, y_dm, countries, grouped=False),
                    r2_group_country=_twfe_cv_r2(x_dm, y_dm, countries, grouped=True),
                )
            )
    return tuple(results)


def _score_binary_map(
    y_true: IntArray,
    countries: tuple[str, ...],
    preds: dict[str, FloatArray],
    ref_label: str,
) -> tuple[BinaryEval, ...]:
    p_ref = preds[ref_label]
    two_cls = len(np.unique(y_true)) == 2
    n_c = len(set(countries))
    out: list[BinaryEval] = []
    for label, p_cand in preds.items():
        ap = float(average_precision_score(y_true, p_cand)) if two_cls else None
        auc = float(roc_auc_score(y_true, p_cand)) if two_cls else None
        db = (
            None
            if label == ref_label
            else cluster_bootstrap_delta_brier(y_true, p_ref, p_cand, countries)
        )
        da = (
            None
            if label == ref_label
            else cluster_bootstrap_delta_auc(y_true, p_ref, p_cand, countries)
        )
        out.append(
            BinaryEval(
                label=label,
                n=len(y_true),
                events=int(y_true.sum()),
                n_countries=n_c,
                brier=float(brier_score_loss(y_true, p_cand)),
                average_precision=ap,
                roc_auc=auc,
                brier_gain_vs_ref=db,
                auc_gain_vs_ref=da,
            )
        )
    return tuple(out)


def _fit_ungd_fold(
    df: pd.DataFrame,
    ica_mat: FloatArray,
    tr_idx: IntArray,
    te_idx: IntArray,
    cutoff: int,
) -> dict[str, FloatArray] | None:
    y_tr = df["event"].iloc[tr_idx].to_numpy(dtype=np.int64)
    if len(np.unique(y_tr)) < 2 or len(tr_idx) < 30 or len(te_idx) < 5:
        return None
    reg_tr = df["regime"].iloc[tr_idx].to_numpy(dtype=np.int64)
    reg_te = df["regime"].iloc[te_idx].to_numpy(dtype=np.int64)
    oh_tr, oh_te = np.eye(4)[reg_tr], np.eye(4)[reg_te]
    vdem_tr = df[["vdem_pc1", "vdem_pc2", "vdem_pc3"]].iloc[tr_idx].to_numpy(dtype=np.float64)
    vdem_te = df[["vdem_pc1", "vdem_pc2", "vdem_pc3"]].iloc[te_idx].to_numpy(dtype=np.float64)
    vd_tr, vd_te = _standardize_pair(vdem_tr, vdem_te)
    sp_tr = df[["speed_1y"]].iloc[tr_idx].to_numpy(dtype=np.float64)
    sp_te = df[["speed_1y"]].iloc[te_idx].to_numpy(dtype=np.float64)
    sps_tr, sps_te = _standardize_pair(sp_tr, sp_te)
    ica_pcs_tr, ica_pcs_te = _fit_pca_pcs(ica_mat[tr_idx], ica_mat[te_idx], 15)
    tf_pcs_tr, tf_pcs_te = _fit_tfidf_svd_pcs(
        df["text"].iloc[tr_idx].astype(str).tolist(),
        df["text"].iloc[te_idx].astype(str).tolist(),
        15,
    )
    _ = cutoff
    return {
        "regime_rate": regime_base_rates(reg_tr, y_tr, reg_te),
        "tfidf_15_regime": _logreg_probs(
            np.column_stack([tf_pcs_tr, oh_tr]),
            y_tr,
            np.column_stack([tf_pcs_te, oh_te]),
            0.1,
        ),
        "ica_15_regime": _logreg_probs(
            np.column_stack([ica_pcs_tr, oh_tr]),
            y_tr,
            np.column_stack([ica_pcs_te, oh_te]),
            0.1,
        ),
        "vdem_kinetic": _logreg_probs(
            np.column_stack([vd_tr, sps_tr, oh_tr]),
            y_tr,
            np.column_stack([vd_te, sps_te, oh_te]),
            0.5,
        ),
        "vdem_kinetic_tfidf15": _logreg_probs(
            np.column_stack([vd_tr, sps_tr, tf_pcs_tr, oh_tr]),
            y_tr,
            np.column_stack([vd_te, sps_te, tf_pcs_te, oh_te]),
            0.1,
        ),
        "vdem_kinetic_ica15": _logreg_probs(
            np.column_stack([vd_tr, sps_tr, ica_pcs_tr, oh_tr]),
            y_tr,
            np.column_stack([vd_te, sps_te, ica_pcs_te, oh_te]),
            0.1,
        ),
    }


def _fit_pca_pcs(x_tr: FloatArray, x_te: FloatArray, n_pcs: int) -> tuple[FloatArray, FloatArray]:
    sc = StandardScaler()
    tr_s = np.asarray(sc.fit_transform(x_tr), dtype=np.float64)
    te_s = np.asarray(sc.transform(x_te), dtype=np.float64)
    k = min(n_pcs, tr_s.shape[0] - 1, tr_s.shape[1])
    pca = PCA(n_components=k, random_state=DEFAULT_SEED)
    p_tr = np.asarray(pca.fit_transform(tr_s), dtype=np.float64)
    p_te = np.asarray(pca.transform(te_s), dtype=np.float64)
    return _standardize_pair(p_tr, p_te)


def _fit_tfidf_svd_pcs(
    texts_tr: list[str],
    texts_te: list[str],
    n_pcs: int,
) -> tuple[FloatArray, FloatArray]:
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True)
    tf_tr = cast(csr_matrix, vec.fit_transform(texts_tr))
    tf_te = cast(csr_matrix, vec.transform(texts_te))
    shape_tr = cast(tuple[int, int], tf_tr.shape)
    k = min(n_pcs, shape_tr[0] - 1, shape_tr[1] - 1)
    svd = TruncatedSVD(n_components=k, random_state=DEFAULT_SEED)
    p_tr = np.asarray(svd.fit_transform(tf_tr), dtype=np.float64)
    p_te = np.asarray(svd.transform(tf_te), dtype=np.float64)
    return _standardize_pair(p_tr, p_te)


def _logreg_probs(
    x_tr: FloatArray,
    y_tr: IntArray,
    x_te: FloatArray,
    c_val: float,
) -> FloatArray:
    clf = LogisticRegression(C=c_val, solver="lbfgs", max_iter=3000, random_state=DEFAULT_SEED)
    clf.fit(x_tr, y_tr)
    return np.asarray(clf.predict_proba(x_te)[:, 1], dtype=np.float64)


def _panel_speed_frame(panel: StatePanel, horizon: int = 3) -> pd.DataFrame:
    cand = np.asarray(
        [i for i, f in enumerate(panel.features) if f.analysis_role == "expert_interval"],
        dtype=np.int64,
    )
    groups = tuple(panel.features[int(i)].group for i in cand)
    vals = panel.values[:, cand]
    chg1, hist1 = compute_past_changes(panel, cand, lag=1)
    scaler = fit_balanced_scaler(vals, groups, FORECAST_MIN_FEATURE_COV, FORECAST_MIN_STATE_COV)
    speed1 = compute_scalar_speed(chg1, scaler)
    speed1 = np.where(hist1, speed1, np.nan)
    targets = compute_event_targets(panel, horizon=horizon)
    ev_map = {int(r): int(e) for r, e in zip(targets.row_indices, targets.events, strict=True)}
    end_map = {
        int(r): int(end) for r, end in zip(targets.row_indices, targets.outcome_ends, strict=True)
    }
    pca_df = build_panel_vdem_pca(panel, n_components=3)
    pca_df["speed_1y"] = speed1
    pca_df["event"] = [ev_map.get(i, np.nan) for i in range(panel.n_rows)]
    pca_df["outcome_end"] = [end_map.get(i, np.nan) for i in range(panel.n_rows)]
    return pca_df


def run_ungd_chronological_forecast(
    merged: pd.DataFrame,
    ica_cols: list[str],
    panel: StatePanel,
) -> tuple[BinaryEval, ...]:
    """Chronological 3-yr regime transition forecast (cutoffs 1995/2000/2005/2010)."""
    sp_df = _panel_speed_frame(panel, horizon=3).rename(columns={"iso3": "panel_iso3"})
    sp_df = sp_df.drop_duplicates(subset=["panel_iso3", "year"], keep="last")
    df = merged.copy()
    df["panel_iso3"] = df["iso3"].replace({"SUN": "RUS"})
    merge_cols = [
        "panel_iso3",
        "year",
        "vdem_pc1",
        "vdem_pc2",
        "vdem_pc3",
        "regime",
        "speed_1y",
        "event",
        "outcome_end",
    ]
    df = df.merge(sp_df[merge_cols], on=["panel_iso3", "year"], how="inner", suffixes=("_drop", ""))
    drop_cols = ["vdem_pc1", "vdem_pc2", "vdem_pc3", "regime", "speed_1y", "event", "outcome_end"]
    df = df.dropna(subset=drop_cols).copy()
    df["regime"] = df["regime"].astype(int)
    df["event"] = df["event"].astype(int)
    df["outcome_end"] = df["outcome_end"].astype(int)
    df = df.reset_index(drop=True)
    ica_mat = df[ica_cols].to_numpy(dtype=np.float64)
    pooled: dict[str, list[FloatArray]] = {}
    pooled_y: list[IntArray] = []
    pooled_c: list[str] = []
    years_arr = df["year"].to_numpy(dtype=np.int64)
    ends_arr = df["outcome_end"].to_numpy(dtype=np.int64)
    for cutoff in _UNGD_CUTOFFS:
        tr_idx = np.flatnonzero(ends_arr <= cutoff)
        te_idx = np.flatnonzero((years_arr >= cutoff + 1) & (years_arr <= cutoff + 5))
        fold = _fit_ungd_fold(df, ica_mat, tr_idx, te_idx, cutoff)
        if fold is None:
            continue
        for k, arr in fold.items():
            pooled.setdefault(k, []).append(arr)
        pooled_y.append(df["event"].iloc[te_idx].to_numpy(dtype=np.int64))
        pooled_c.extend(df["panel_iso3"].iloc[te_idx].astype(str).tolist())
    y_all = np.concatenate(pooled_y)
    p_all = {k: np.concatenate(v) for k, v in pooled.items()}
    return _score_binary_map(y_all, tuple(pooled_c), p_all, "regime_rate")


def compute_macro_crisis_targets(wb_df: pd.DataFrame, horizon: int = 3) -> pd.DataFrame:
    """Compute strict GDP contraction (>5% YoY) and inflation onset (>20%) targets."""
    wb = wb_df.copy()
    wb["iso3"] = wb["iso3"].astype(str).str.strip().str.upper()
    wb["year"] = wb["year"].astype(int)
    wb = wb.sort_values(["iso3", "year"]).drop_duplicates(["iso3", "year"], keep="last")
    gdp_map: dict[tuple[str, int], float] = {}
    inf_map: dict[tuple[str, int], float] = {}
    for _, row in wb.iterrows():
        key = (str(row["iso3"]), int(row["year"]))
        g = float(row["gdp_pcap_ppp"])
        pi = float(row["cpi_inflation"])
        if np.isfinite(g) and g > 0.0:
            gdp_map[key] = g
        if np.isfinite(pi):
            inf_map[key] = pi
    all_keys = sorted(gdp_map.keys() | inf_map.keys())
    out_rows = [_macro_row_features(k, gdp_map, inf_map, horizon) for k in all_keys]
    return pd.DataFrame(out_rows)


def _macro_row_features(
    key: tuple[str, int],
    gdp_map: dict[tuple[str, int], float],
    inf_map: dict[tuple[str, int], float],
    horizon: int,
) -> dict[str, object]:
    iso, yr = key
    g0 = gdp_map.get((iso, yr))
    gp = gdp_map.get((iso, yr - 1))
    pi0 = inf_map.get((iso, yr))
    pip = inf_map.get((iso, yr - 1))
    gdp_ev = _future_gdp_crash(iso, yr, gdp_map, horizon)
    inf_ev = _future_infl_onset(iso, yr, inf_map, horizon)
    return {
        "iso3": iso,
        "year": yr,
        "log_gdp_pcap": np.log(g0) if g0 is not None else np.nan,
        "gdp_growth_1y": (g0 - gp) / gp if (g0 is not None and gp is not None) else np.nan,
        "cpi_inflation": pi0 if pi0 is not None else np.nan,
        "infl_change_1y": (pi0 - pip) if (pi0 is not None and pip is not None) else np.nan,
        "gdp_crash_3y": gdp_ev,
        "infl_onset_3y": inf_ev,
        "outcome_end": yr + horizon,
    }


def _future_gdp_crash(
    iso: str,
    yr: int,
    gdp_map: dict[tuple[str, int], float],
    horizon: int,
) -> float:
    hit = 0
    for s in range(1, horizon + 1):
        cur = gdp_map.get((iso, yr + s))
        prev = gdp_map.get((iso, yr + s - 1))
        if cur is None or prev is None:
            return np.nan
        if (cur - prev) / prev < -0.05:
            hit = 1
    return float(hit)


def _future_infl_onset(
    iso: str,
    yr: int,
    inf_map: dict[tuple[str, int], float],
    horizon: int,
) -> float:
    cur0 = inf_map.get((iso, yr))
    if cur0 is None or cur0 > 20.0:
        return np.nan
    hit = 0
    for s in range(1, horizon + 1):
        fut = inf_map.get((iso, yr + s))
        if fut is None:
            return np.nan
        if fut > 20.0:
            hit = 1
    return float(hit)


def _run_macro_panel_eval(
    df: pd.DataFrame,
    target_col: str,
    macro_cols: list[str],
    cutoffs: tuple[int, ...],
    *,
    ica_mat: FloatArray | None = None,
    c_val: float = 0.2,
) -> tuple[BinaryEval, ...]:
    sub = df.dropna(subset=[target_col, "speed_1y", "vdem_pc1", "vdem_pc2", *macro_cols]).copy()
    sub = sub.reset_index(drop=True)
    y_all = sub[target_col].to_numpy(dtype=np.int64)
    years = sub["year"].to_numpy(dtype=np.int64)
    ends = sub["outcome_end"].to_numpy(dtype=np.int64)
    countries = sub["iso3"].astype(str).tolist()
    x_mac = sub[macro_cols].to_numpy(dtype=np.float64)
    x_spd = sub[["speed_1y"]].to_numpy(dtype=np.float64)
    x_vd = sub[["vdem_pc1", "vdem_pc2", "speed_1y"]].to_numpy(dtype=np.float64)
    pooled: dict[str, list[FloatArray]] = {}
    pooled_y: list[IntArray] = []
    pooled_c: list[str] = []
    for cutoff in cutoffs:
        tr = np.flatnonzero(ends <= cutoff)
        te = np.flatnonzero((years >= cutoff + 1) & (years <= cutoff + 5))
        if len(tr) < 40 or len(te) < 10 or len(np.unique(y_all[tr])) < 2:
            continue
        fold = _fit_macro_fold(y_all, x_mac, x_spd, x_vd, tr, te, ica_mat=ica_mat, c_val=c_val)
        for k, arr in fold.items():
            pooled.setdefault(k, []).append(arr)
        pooled_y.append(y_all[te])
        pooled_c.extend([countries[int(i)] for i in te])
    if not pooled_y:
        return ()
    return _score_binary_map(
        np.concatenate(pooled_y),
        tuple(pooled_c),
        {k: np.concatenate(v) for k, v in pooled.items()},
        "macro_base_rate",
    )


def _fit_macro_fold(
    y_all: IntArray,
    x_mac: FloatArray,
    x_spd: FloatArray,
    x_vd: FloatArray,
    tr: IntArray,
    te: IntArray,
    *,
    ica_mat: FloatArray | None,
    c_val: float,
) -> dict[str, FloatArray]:
    y_tr = y_all[tr]
    base_p = float((y_tr.sum() + 1.0) / (len(y_tr) + 2.0))
    mac_tr, mac_te = _standardize_pair(x_mac[tr], x_mac[te])
    spd_tr, spd_te = _standardize_pair(x_spd[tr], x_spd[te])
    vd_tr, vd_te = _standardize_pair(x_vd[tr], x_vd[te])
    out: dict[str, FloatArray] = {
        "macro_base_rate": np.full(len(te), base_p, dtype=np.float64),
        "macro_controls": _logreg_probs(mac_tr, y_tr, mac_te, c_val),
        "macro_plus_speed": _logreg_probs(
            np.column_stack([mac_tr, spd_tr]), y_tr, np.column_stack([mac_te, spd_te]), c_val
        ),
        "macro_plus_vdem_speed": _logreg_probs(
            np.column_stack([mac_tr, vd_tr]), y_tr, np.column_stack([mac_te, vd_te]), c_val
        ),
    }
    if ica_mat is not None:
        i_tr, i_te = _fit_pca_pcs(ica_mat[tr], ica_mat[te], 15)
        out["macro_plus_ica15"] = _logreg_probs(
            np.column_stack([mac_tr, i_tr]), y_tr, np.column_stack([mac_te, i_te]), 0.1
        )
        out["macro_plus_speed_ica15"] = _logreg_probs(
            np.column_stack([mac_tr, spd_tr, i_tr]),
            y_tr,
            np.column_stack([mac_te, spd_te, i_te]),
            0.1,
        )
    return out


def run_macro_crisis_benchmark(
    panel: StatePanel,
    wb_df: pd.DataFrame,
    merged_ungd: pd.DataFrame,
    ica_cols: list[str],
) -> tuple[
    tuple[BinaryEval, ...],
    tuple[BinaryEval, ...],
    tuple[BinaryEval, ...],
    tuple[BinaryEval, ...],
]:
    """Evaluate macro crisis onset prediction on full panel and UNGD-ICA cohort."""
    macro = compute_macro_crisis_targets(wb_df, horizon=3)
    sp = _panel_speed_frame(panel, horizon=3).drop_duplicates(["iso3", "year"], keep="last")
    full = macro.merge(
        sp[["iso3", "year", "speed_1y", "vdem_pc1", "vdem_pc2"]],
        on=["iso3", "year"],
        how="inner",
    )
    gdp_cols = ["log_gdp_pcap", "gdp_growth_1y"]
    inf_cols = ["log_gdp_pcap", "cpi_inflation", "infl_change_1y"]
    gdp_full = _run_macro_panel_eval(full, "gdp_crash_3y", gdp_cols, _MACRO_CUTOFFS)
    inf_full = _run_macro_panel_eval(full, "infl_onset_3y", inf_cols, _MACRO_CUTOFFS)
    ica_gdp = _run_macro_ica_subset(full, merged_ungd, ica_cols, "gdp_crash_3y", gdp_cols)
    ica_inf = _run_macro_ica_subset(full, merged_ungd, ica_cols, "infl_onset_3y", inf_cols)
    return gdp_full, inf_full, ica_gdp, ica_inf


def _run_macro_ica_subset(
    full: pd.DataFrame,
    merged_ungd: pd.DataFrame,
    ica_cols: list[str],
    target_col: str,
    macro_cols: list[str],
) -> tuple[BinaryEval, ...]:
    u = merged_ungd.copy()
    u["iso3"] = u["iso3"].replace({"SUN": "RUS"})
    u = u.drop_duplicates(["iso3", "year"], keep="last")
    sub = full.merge(u[["iso3", "year", *ica_cols]], on=["iso3", "year"], how="inner")
    sub = sub.dropna(subset=[target_col, "speed_1y", "vdem_pc1", "vdem_pc2", *macro_cols]).copy()
    sub = sub.reset_index(drop=True)
    ica_mat = sub[ica_cols].to_numpy(dtype=np.float64)
    return _run_macro_panel_eval(
        sub, target_col, macro_cols, _UNGD_CUTOFFS, ica_mat=ica_mat, c_val=0.2
    )


def compute_conflict_onset_targets(
    ucdp_df: pd.DataFrame,
    horizon: int = 3,
    col: str = "conflict",
) -> pd.DataFrame:
    """Define strict conflict onset: col(t)==0 and any col(s)==1 in [t+1, t+horizon]."""
    lookup: dict[tuple[str, int], int] = {
        (str(r["iso3"]), int(r["year"])): int(r[col]) for _, r in ucdp_df.iterrows()
    }
    rows: list[dict[str, object]] = []
    for (iso, yr), cur in sorted(lookup.items()):
        if cur != 0:
            continue
        futs = [lookup.get((iso, yr + s)) for s in range(1, horizon + 1)]
        if any(v is None for v in futs):
            continue
        onset = int(any(v == 1 for v in futs if v is not None))
        rows.append({"iso3": iso, "year": yr, "onset": onset, "outcome_end": yr + horizon})
    return pd.DataFrame(rows)


def _conflict_panel_matrix(
    panel: StatePanel,
    ucdp_df: pd.DataFrame,
    col: str,
) -> tuple[pd.DataFrame, FloatArray, FloatArray, tuple[str, ...], tuple[int, ...]]:
    cand = np.asarray(
        [i for i, f in enumerate(panel.features) if f.analysis_role == "expert_interval"],
        dtype=np.int64,
    )
    groups = tuple(panel.features[int(i)].group for i in cand)
    vals = panel.values[:, cand]
    chg1, hist1 = compute_past_changes(panel, cand, lag=1)
    scaler = fit_balanced_scaler(vals, groups, FORECAST_MIN_FEATURE_COV, FORECAST_MIN_STATE_COV)
    _, dom_names, dom_counts = compute_domain_speeds(chg1, groups, scaler)
    onsets = compute_conflict_onset_targets(ucdp_df, horizon=3, col=col)
    meta = _panel_iso_frame(panel)
    meta["row_idx"] = np.arange(panel.n_rows, dtype=np.int64)
    meta["hist1"] = hist1
    joined = meta.merge(onsets, on=["iso3", "year"], how="inner")
    joined = joined.loc[joined["hist1"] & joined["regime"].notna()].reset_index(drop=True)
    r_idx = joined["row_idx"].to_numpy(dtype=np.int64)
    return joined, vals[r_idx], chg1[r_idx], dom_names, dom_counts


def _eval_conflict_onset(
    panel: StatePanel,
    ucdp_df: pd.DataFrame,
    col: str,
) -> tuple[BinaryEval, ...]:
    cand = np.asarray(
        [i for i, f in enumerate(panel.features) if f.analysis_role == "expert_interval"],
        dtype=np.int64,
    )
    groups = tuple(panel.features[int(i)].group for i in cand)
    joined, vals, chg1, _, _ = _conflict_panel_matrix(panel, ucdp_df, col)
    years = joined["year"].to_numpy(dtype=np.int64)
    ends = joined["outcome_end"].to_numpy(dtype=np.int64)
    events = joined["onset"].to_numpy(dtype=np.int64)
    regimes = joined["regime"].to_numpy(dtype=np.int64)
    countries = joined["iso3"].astype(str).tolist()
    pooled: dict[str, list[FloatArray]] = {}
    pooled_y: list[IntArray] = []
    pooled_c: list[str] = []
    for cutoff in _FROZEN_CUTOFFS:
        tr_m = ends <= cutoff
        te_m = (years >= cutoff + 1) & (years <= cutoff + 5)
        fold = _fit_conflict_fold(vals, chg1, groups, events, regimes, tr_m, te_m)
        if fold is None:
            continue
        preds, y_te, te_idx = fold
        for k, arr in preds.items():
            pooled.setdefault(k, []).append(arr)
        pooled_y.append(y_te)
        pooled_c.extend([countries[int(i)] for i in te_idx])
    return _score_binary_map(
        np.concatenate(pooled_y),
        tuple(pooled_c),
        {k: np.concatenate(v) for k, v in pooled.items()},
        "base_rate",
    )


def _fit_conflict_fold(
    vals: FloatArray,
    chg1: FloatArray,
    groups: tuple[str, ...],
    events: IntArray,
    regimes: IntArray,
    tr_m: BoolArray,
    te_m: BoolArray,
) -> tuple[dict[str, FloatArray], IntArray, IntArray] | None:
    if int(tr_m.sum()) < 100 or int(te_m.sum()) < 20:
        return None
    sc = fit_balanced_scaler(vals[tr_m], groups, FORECAST_MIN_FEATURE_COV, FORECAST_MIN_STATE_COV)
    elig = scaler_coverage(sc, vals) >= FORECAST_MIN_STATE_COV
    tr_idx = np.flatnonzero(tr_m & elig)
    te_idx = np.flatnonzero(te_m & elig)
    y_tr = events[tr_idx]
    if len(tr_idx) < 100 or len(te_idx) < 20 or len(np.unique(y_tr)) < 2:
        return None
    base_p = float((y_tr.sum() + 1.0) / (len(y_tr) + 2.0))
    x_st = np.column_stack([transform_balanced(sc, vals), np.eye(4)[regimes]])
    sp1 = compute_scalar_speed(chg1, sc)[:, None]
    dom_sp, _, _ = compute_domain_speeds(chg1, groups, sc)
    sp_tr, sp_te = _standardize_pair(sp1[tr_idx], sp1[te_idx])
    dm_tr, dm_te = _standardize_pair(dom_sp[tr_idx], dom_sp[te_idx])
    preds = {
        "base_rate": np.full(len(te_idx), base_p, dtype=np.float64),
        "speed_only": _logreg_probs(sp_tr, y_tr, sp_te, 0.5),
        "domain_speeds_only": _logreg_probs(dm_tr, y_tr, dm_te, 0.05),
        "vdem_state": _logreg_probs(x_st[tr_idx], y_tr, x_st[te_idx], 0.05),
        "vdem_state_speed": _logreg_probs(
            np.column_stack([x_st[tr_idx], sp_tr]),
            y_tr,
            np.column_stack([x_st[te_idx], sp_te]),
            0.05,
        ),
        "vdem_state_domain_speeds": _logreg_probs(
            np.column_stack([x_st[tr_idx], dm_tr]),
            y_tr,
            np.column_stack([x_st[te_idx], dm_te]),
            0.05,
        ),
    }
    return preds, events[te_idx], te_idx


def _rank_ucdp_domain_speeds(
    panel: StatePanel,
    ucdp_df: pd.DataFrame,
) -> tuple[DomainSpeedSignal, ...]:
    cand = np.asarray(
        [i for i, f in enumerate(panel.features) if f.analysis_role == "expert_interval"],
        dtype=np.int64,
    )
    groups = tuple(panel.features[int(i)].group for i in cand)
    joined, vals, chg1, _, _ = _conflict_panel_matrix(panel, ucdp_df, "conflict")
    sc = fit_balanced_scaler(vals, groups, FORECAST_MIN_FEATURE_COV, FORECAST_MIN_STATE_COV)
    dom_sp, dom_names, dom_counts = compute_domain_speeds(chg1, groups, sc)
    events = joined["onset"].to_numpy(dtype=np.int64)
    countries = tuple(joined["iso3"].astype(str).tolist())
    signals: list[DomainSpeedSignal] = []
    for j, (dom, cnt) in enumerate(zip(dom_names, dom_counts, strict=True)):
        col = dom_sp[:, j]
        sp_res = spearmanr(col, events)
        rho = float(sp_res.statistic)  # type: ignore[union-attr]
        pval = float(sp_res.pvalue)  # type: ignore[union-attr]
        ci = cluster_bootstrap_auc(events, col, countries)
        signals.append(
            DomainSpeedSignal(
                dom,
                cnt,
                len(events),
                int(events.sum()),
                rho,
                pval,
                ci.estimate,
                ci.ci_low,
                ci.ci_high,
            )
        )
    signals.sort(key=lambda s: s.auc, reverse=True)
    return tuple(signals)


def run_ucdp_conflict_benchmark(
    panel: StatePanel,
    ucdp_df: pd.DataFrame,
) -> tuple[tuple[BinaryEval, ...], tuple[BinaryEval, ...], tuple[DomainSpeedSignal, ...]]:
    """Evaluate armed conflict onset, war onset, and zero-fitting domain speeds."""
    return (
        _eval_conflict_onset(panel, ucdp_df, "conflict"),
        _eval_conflict_onset(panel, ucdp_df, "war"),
        _rank_ucdp_domain_speeds(panel, ucdp_df),
    )


def run_nonlinear_ceiling_benchmark(panel: StatePanel) -> tuple[BinaryEval, ...]:
    """Compare logistic, HGB, and sigmoid-calibrated logistic on exact n=5,761 cohort."""
    cand = np.asarray(
        [i for i, f in enumerate(panel.features) if f.analysis_role == "expert_interval"],
        dtype=np.int64,
    )
    groups = tuple(panel.features[int(i)].group for i in cand)
    targets = compute_event_targets(panel, horizon=3)
    chg3, hist3 = compute_past_changes(panel, cand, lag=3)
    chg1, _ = compute_past_changes(panel, cand, lag=1)
    vals = panel.values[targets.row_indices][:, cand]
    c3, c1 = chg3[targets.row_indices], chg1[targets.row_indices]
    h3 = hist3[targets.row_indices]
    max_yr = int(targets.years.max())
    pooled: dict[str, list[FloatArray]] = {}
    pooled_y: list[IntArray] = []
    pooled_c: list[str] = []
    for te_end in range(1989, max_yr, 5):
        tr_m = (targets.outcome_ends <= te_end) & h3
        te_m = (targets.years >= te_end + 1) & (targets.years <= min(te_end + 5, max_yr)) & h3
        fold = _fit_ceiling_fold(vals, c1, c3, groups, targets.events, targets.regimes, tr_m, te_m)
        if fold is None:
            continue
        preds, y_te, te_idx = fold
        for k, arr in preds.items():
            pooled.setdefault(k, []).append(arr)
        pooled_y.append(y_te)
        pooled_c.extend([targets.countries[int(i)] for i in te_idx])
    return _score_binary_map(
        np.concatenate(pooled_y),
        tuple(pooled_c),
        {k: np.concatenate(v) for k, v in pooled.items()},
        "logreg_C005_state_only",
    )


def _fit_ceiling_fold(
    vals: FloatArray,
    c1: FloatArray,
    c3: FloatArray,
    groups: tuple[str, ...],
    events: IntArray,
    regimes: IntArray,
    tr_m: BoolArray,
    te_m: BoolArray,
) -> tuple[dict[str, FloatArray], IntArray, IntArray] | None:
    if int(tr_m.sum()) < 100 or int(te_m.sum()) < 20:
        return None
    ss = fit_balanced_scaler(vals[tr_m], groups, FORECAST_MIN_FEATURE_COV, FORECAST_MIN_STATE_COV)
    sc3 = fit_balanced_scaler(c3[tr_m], groups, FORECAST_MIN_FEATURE_COV, FORECAST_MIN_STATE_COV)
    elig = (scaler_coverage(ss, vals) >= FORECAST_MIN_STATE_COV) & (
        scaler_coverage(sc3, c3) >= FORECAST_MIN_STATE_COV
    )
    tr_idx = np.flatnonzero(tr_m & elig)
    te_idx = np.flatnonzero(te_m & elig)
    y_tr = events[tr_idx]
    if len(tr_idx) < 100 or len(te_idx) < 20 or len(np.unique(y_tr)) < 2:
        return None
    xs = np.column_stack([transform_balanced(ss, vals), np.eye(4)[regimes]])
    sp1 = compute_scalar_speed(c1, ss)
    sp3 = compute_scalar_speed(c3, ss)
    sp_tr, sp_te = _standardize_pair(
        np.column_stack([sp1[tr_idx], sp3[tr_idx]]),
        np.column_stack([sp1[te_idx], sp3[te_idx]]),
    )
    x_tr_s, x_te_s = xs[tr_idx], xs[te_idx]
    x_tr_sp, x_te_sp = np.column_stack([x_tr_s, sp_tr]), np.column_stack([x_te_s, sp_te])
    preds = {
        "regime_rate": regime_base_rates(regimes[tr_idx], y_tr, regimes[te_idx]),
        "logreg_C005_state_only": _logreg_probs(x_tr_s, y_tr, x_te_s, 0.05),
        "logreg_C005_state_speed": _logreg_probs(x_tr_sp, y_tr, x_te_sp, 0.05),
        "hgb_d3_state_only": _hgb_probs(x_tr_s, y_tr, x_te_s),
        "hgb_d3_state_speed": _hgb_probs(x_tr_sp, y_tr, x_te_sp),
        "calibrated_logreg_C1_state_only": _calibrated_logreg_probs(x_tr_s, y_tr, x_te_s),
        "calibrated_logreg_C1_state_speed": _calibrated_logreg_probs(x_tr_sp, y_tr, x_te_sp),
    }
    return preds, events[te_idx], te_idx


def _hgb_probs(x_tr: FloatArray, y_tr: IntArray, x_te: FloatArray) -> FloatArray:
    clf = HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.05,
        max_iter=150,
        random_state=DEFAULT_SEED,
    )
    clf.fit(x_tr, y_tr)
    return np.asarray(clf.predict_proba(x_te)[:, 1], dtype=np.float64)


def _calibrated_logreg_probs(x_tr: FloatArray, y_tr: IntArray, x_te: FloatArray) -> FloatArray:
    base = LogisticRegression(C=1.0, solver="lbfgs", max_iter=3000, random_state=DEFAULT_SEED)
    clf = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=3)
    clf.fit(x_tr, y_tr)
    return np.asarray(clf.predict_proba(x_te)[:, 1], dtype=np.float64)


def run_all_benchmarks(root: Path) -> Result[BenchmarkSuiteResult]:
    """Run Tasks 1-3 end-to-end on CPU and write results JSON."""
    cache = root / ".cache"
    panel_res = load_state_panel(cache / "panel.parquet", cache / "features.json")
    if isinstance(panel_res, Err):
        return panel_res
    panel = panel_res.value
    join_res = join_ungd_ica_corpus(
        cache / "ica" / "country_year_ica.parquet",
        cache / "sources" / "ungd.parquet",
    )
    if isinstance(join_res, Err):
        return join_res
    corpus, join_stats = join_res.value
    ucdp_res = load_or_build_ucdp_parquet(
        panel,
        cache / "sources" / "ucdp-prio-acd-251-csv.zip",
        cache / "sources" / "ucdp_prio.parquet",
    )
    if isinstance(ucdp_res, Err):
        return ucdp_res
    ucdp_df, ucdp_meta = ucdp_res.value
    wb_df = pd.read_parquet(cache / "sources" / "worldbank.parquet")
    att_df = pd.read_parquet(cache / "sources" / "citizen_attitudes.parquet")
    ica_cols = sorted(c for c in corpus.columns if c.startswith("ica_"))
    vdem_pca = build_panel_vdem_pca(panel, n_components=3)
    merged = _attach_recovery_targets(corpus, vdem_pca, wb_df, att_df)
    rec, rec_d = run_tfidf_vs_ica_recovery(merged, ica_cols)
    twfe = run_tfidf_vs_ica_twfe(merged, ica_cols)
    ungd_fc = run_ungd_chronological_forecast(merged, ica_cols, panel)
    gdp_c, inf_c, ica_gdp, ica_inf = run_macro_crisis_benchmark(panel, wb_df, merged, ica_cols)
    ucdp_c, ucdp_w, ucdp_dom = run_ucdp_conflict_benchmark(panel, ucdp_df)
    ceiling = run_nonlinear_ceiling_benchmark(panel)
    result = BenchmarkSuiteResult(
        ungd_join=join_stats,
        tfidf_recovery=rec,
        tfidf_recovery_deltas=rec_d,
        tfidf_twfe=twfe,
        ungd_forecast=ungd_fc,
        macro_gdp_contraction=gdp_c,
        macro_inflation_onset=inf_c,
        macro_ica_gdp_contraction=ica_gdp,
        macro_ica_inflation_onset=ica_inf,
        ucdp_meta=ucdp_meta,
        ucdp_conflict_onset=ucdp_c,
        ucdp_war_onset=ucdp_w,
        ucdp_domain_speeds=ucdp_dom,
        nonlinear_ceiling=ceiling,
    )
    out_path = cache / "results" / "baselines_and_outcomes.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    return Ok(result)


if __name__ == "__main__":
    res = run_all_benchmarks(Path(__file__).resolve().parent.parent)
    if isinstance(res, Err):
        raise SystemExit(f"[{res.stage}] {res.message}")
    payload = res.value
    print(
        f"Saved baselines_and_outcomes.json | UNGD matched "
        f"{payload.ungd_join.matched_rows}/{payload.ungd_join.ica_ungd_rows} "
        f"| UCDP rows {payload.ucdp_meta.n_rows}"
    )
