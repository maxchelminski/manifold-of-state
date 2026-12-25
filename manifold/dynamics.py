"""Intrinsic dimensionality, Kuznets recovery, and conformal trajectory cones."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, assert_never

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from manifold.panel import DEFAULT_SEED, finite_matrix
from manifold.types import REGIMES, FloatArray, IntArray, TrajectoryFan

TrajectoryModelKind = Literal["random_walk", "var1", "ridge_vector_field"]

_RIDGE_ALPHAS = np.logspace(-2.0, 4.0, 13)
_DEFAULT_VDEM_TARGETS: tuple[str, ...] = (
    "v2x_polyarchy",
    "v2x_libdem",
    "v2x_corr",
    "v2x_jucon",
    "v2x_freexp_altinf",
    "v2x_egaldem",
)
_DEFAULT_WB_TARGETS: tuple[str, ...] = ("gdp_pcap_ppp", "gini")


@dataclass(frozen=True, slots=True)
class KuznetsAxisScore:
    """Out-of-sample cross-validated linear recovery score for one target axis."""

    target: str
    n_samples: int
    r2_cv: float
    rmse_cv: float
    alpha: float


@dataclass(frozen=True, slots=True)
class KuznetsReport:
    """Summary of unsupervised-feature recovery of V-Dem axes and Kuznets residuals."""

    label: str
    n_rows: int
    n_features: int
    scores: tuple[KuznetsAxisScore, ...]
    mean_r2: float


@dataclass(frozen=True, slots=True)
class TrajectoryStepMetrics:
    """Per-horizon accuracy, energy score, and conformal coverage metrics."""

    horizon: int
    n: int
    rmse: float
    energy_score: float
    coverage_50: float
    coverage_90: float


@dataclass(frozen=True, slots=True)
class DivergenceCorrelation:
    """Association between predicted cone width and realized future regime changes."""

    spearman_rho: float | None
    spearman_p: float | None
    pearson_r: float | None
    pearson_p: float | None
    n: int


@dataclass(frozen=True, slots=True)
class TrajectoryEvaluation:
    """Chronological multi-step trajectory forecast evaluation with conformal cones."""

    model: TrajectoryModelKind
    label: str
    n_origins: int
    step_metrics: tuple[TrajectoryStepMetrics, ...]
    overall_rmse: float
    overall_energy_score: float
    coverage_90: float
    divergence_vs_transition: DivergenceCorrelation
    fans: tuple[TrajectoryFan, ...]


@dataclass(frozen=True, slots=True)
class _TrajectoryDataset:
    """Gap-free lagged state transitions aligned with future horizons."""

    countries: tuple[str, ...]
    years: IntArray
    x_now: FloatArray
    dx_now: FloatArray
    y_future: FloatArray
    transitioned: IntArray
    horizons: tuple[int, ...]


def estimate_twonn_dimension(points: FloatArray) -> float:
    """Estimate intrinsic dimension using the TwoNN ratio estimator (Facco et al. 2017)."""
    mat = finite_matrix(points)
    if mat.ndim != 2:
        raise ValueError("Input points must be a 2D array.")
    finite_rows = np.isfinite(mat).all(axis=1)
    clean = mat[finite_rows]
    if clean.shape[0] < 4:
        raise ValueError("At least 4 finite points are required for TwoNN.")
    unique_pts = np.unique(np.round(clean, decimals=12), axis=0)
    if unique_pts.shape[0] < 4:
        raise ValueError("At least 4 distinct points are required for TwoNN.")
    nn = NearestNeighbors(n_neighbors=3, metric="euclidean").fit(unique_pts)
    dists, _ = nn.kneighbors(unique_pts)
    r1 = np.asarray(dists[:, 1], dtype=np.float64)
    r2 = np.asarray(dists[:, 2], dtype=np.float64)
    valid = (r1 > 1e-12) & (r2 > r1)
    ratios = np.sort(r2[valid] / r1[valid])
    m = len(ratios)
    if m < 3:
        raise ValueError("Insufficient distinct neighbor ratios for TwoNN.")
    keep = max(3, int(m * 0.9)) if m >= 20 else m
    mu = ratios[:keep]
    emp_cdf = np.arange(1, keep + 1, dtype=np.float64) / float(m + 1)
    x_log = np.log(mu)
    y_neg = -np.log(1.0 - emp_cdf)
    denom = float(np.dot(x_log, x_log))
    if denom <= 1e-12:
        raise ValueError("Degenerate neighbor ratios encountered in TwoNN.")
    return float(np.dot(x_log, y_neg) / denom)


def local_density_scores(points: FloatArray, k: int = 15) -> FloatArray:
    """Compute inverse mean k-NN Euclidean distance as a local basin density proxy."""
    mat = finite_matrix(points)
    if mat.ndim != 2 or mat.shape[0] < 2:
        raise ValueError("Input points must be a 2D array with at least 2 rows.")
    k_eff = min(max(1, k), mat.shape[0] - 1)
    nn = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(mat)
    dists, _ = nn.kneighbors(mat)
    mean_dist = np.asarray(dists[:, 1 : k_eff + 1], dtype=np.float64).mean(axis=1)
    return np.asarray(1.0 / np.maximum(mean_dist, 1e-12), dtype=np.float64)


def _cv_ridge_score(
    features: FloatArray,
    target: FloatArray,
    name: str,
    cv_splits: int,
) -> KuznetsAxisScore | None:
    """Evaluate RidgeCV out-of-fold R² and RMSE for one continuous target."""
    valid = np.isfinite(target) & np.isfinite(features).all(axis=1)
    x_val = features[valid]
    y_val = target[valid]
    n = len(y_val)
    n_splits = min(cv_splits, n)
    if n < 6 or n_splits < 2 or float(np.std(y_val)) < 1e-12:
        return None
    preds = np.empty(n, dtype=np.float64)
    alphas: list[float] = []
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=DEFAULT_SEED)
    for tr_idx, te_idx in splitter.split(x_val):
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", RidgeCV(alphas=_RIDGE_ALPHAS)),
            ]
        )
        pipe.fit(x_val[tr_idx], y_val[tr_idx])
        preds[te_idx] = np.asarray(pipe.predict(x_val[te_idx]), dtype=np.float64)
        alphas.append(float(pipe.named_steps["ridge"].alpha_))
    ss_res = float(np.sum((y_val - preds) ** 2))
    ss_tot = float(np.sum((y_val - np.mean(y_val)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    rmse = float(np.sqrt(np.mean((y_val - preds) ** 2)))
    return KuznetsAxisScore(
        target=name,
        n_samples=n,
        r2_cv=r2,
        rmse_cv=rmse,
        alpha=float(np.median(alphas)),
    )


def _cv_kuznets_residual_score(
    features: FloatArray,
    log_gdp: FloatArray,
    gini: FloatArray,
    cv_splits: int,
) -> KuznetsAxisScore | None:
    """Predict Gini Kuznets residual fit strictly inside each CV training fold."""
    valid = np.isfinite(log_gdp) & np.isfinite(gini) & np.isfinite(features).all(axis=1)
    x_val, g_val, y_gini = features[valid], log_gdp[valid], gini[valid]
    n = len(y_gini)
    n_splits = min(cv_splits, n)
    if n < 10 or n_splits < 2:
        return None
    y_true = np.empty(n, dtype=np.float64)
    y_pred = np.empty(n, dtype=np.float64)
    alphas: list[float] = []
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=DEFAULT_SEED)
    for tr_idx, te_idx in splitter.split(x_val):
        coeffs = np.polyfit(g_val[tr_idx], y_gini[tr_idx], deg=2)
        res_tr = y_gini[tr_idx] - np.polyval(coeffs, g_val[tr_idx])
        res_te = y_gini[te_idx] - np.polyval(coeffs, g_val[te_idx])
        pipe = Pipeline([("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=_RIDGE_ALPHAS))])
        pipe.fit(x_val[tr_idx], res_tr)
        y_true[te_idx] = res_te
        y_pred[te_idx] = np.asarray(pipe.predict(x_val[te_idx]), dtype=np.float64)
        alphas.append(float(pipe.named_steps["ridge"].alpha_))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - float(np.sum((y_true - y_pred) ** 2)) / ss_tot if ss_tot > 1e-12 else 0.0
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return KuznetsAxisScore(
        target="gini_kuznets_residual",
        n_samples=n,
        r2_cv=r2,
        rmse_cv=rmse,
        alpha=float(np.median(alphas)),
    )


def _select_kuznets_targets(
    panel_df: pd.DataFrame,
    targets: tuple[str, ...] | None,
) -> list[tuple[str, FloatArray]]:
    """Extract candidate target vectors present in panel_df."""
    cols = targets if targets is not None else (_DEFAULT_VDEM_TARGETS + _DEFAULT_WB_TARGETS)
    out: list[tuple[str, FloatArray]] = []
    for col in cols:
        if col not in panel_df.columns:
            continue
        arr = finite_matrix(panel_df[col].to_numpy(dtype=np.float64))
        if col == "gdp_pcap_ppp":
            safe = np.where(arr > 0.0, arr, np.nan)
            out.append(("log_gdp_pcap", np.log(safe)))
        else:
            out.append((col, arr))
    return out


def kuznets_recovery(
    panel_df: pd.DataFrame,
    feature_matrix: FloatArray,
    label: str,
    *,
    targets: tuple[str, ...] | None = None,
    cv_splits: int = 5,
) -> KuznetsReport:
    """Measure CV R² recovering V-Dem axes and Kuznets residuals from features."""
    x_mat = finite_matrix(feature_matrix)
    if x_mat.ndim != 2 or x_mat.shape[0] != len(panel_df):
        raise ValueError("feature_matrix rows must align with panel_df length.")
    scores: list[KuznetsAxisScore] = []
    for name, vec in _select_kuznets_targets(panel_df, targets):
        score = _cv_ridge_score(x_mat, vec, name, cv_splits)
        if score is not None:
            scores.append(score)
    if "gdp_pcap_ppp" in panel_df.columns and "gini" in panel_df.columns:
        gdp = finite_matrix(panel_df["gdp_pcap_ppp"].to_numpy(dtype=np.float64))
        log_gdp = np.log(np.where(gdp > 0.0, gdp, np.nan))
        gini = finite_matrix(panel_df["gini"].to_numpy(dtype=np.float64))
        res_score = _cv_kuznets_residual_score(x_mat, log_gdp, gini, cv_splits)
        if res_score is not None:
            scores.append(res_score)
    mean_r2 = float(np.mean([s.r2_cv for s in scores])) if scores else float("nan")
    return KuznetsReport(
        label=label,
        n_rows=len(panel_df),
        n_features=int(x_mat.shape[1]),
        scores=tuple(scores),
        mean_r2=mean_r2,
    )


def _trajectory_label(kind: TrajectoryModelKind) -> str:
    match kind:
        case "random_walk":
            return "Random walk (zero drift)"
        case "var1":
            return "VAR(1) linear dynamics"
        case "ridge_vector_field":
            return "Ridge local vector field"
        case _:
            assert_never(kind)


def _build_trajectory_dataset(
    coords: FloatArray,
    countries: tuple[str, ...],
    years: IntArray,
    regimes: FloatArray,
    horizons: tuple[int, ...],
) -> _TrajectoryDataset:
    """Construct gap-free (x(t), dx(t)) -> x(t+h) samples and regime-change labels."""
    mat = finite_matrix(coords)
    max_h = max(horizons)
    idx_map = {(countries[i], int(years[i])): i for i in range(len(countries))}
    rows_c: list[str] = []
    rows_y: list[int] = []
    x_list: list[FloatArray] = []
    dx_list: list[FloatArray] = []
    fut_list: list[FloatArray] = []
    tr_list: list[int] = []
    for i in range(len(countries)):
        c, y = countries[i], int(years[i])
        if (c, y - 1) not in idx_map or any((c, y + h) not in idx_map for h in range(1, max_h + 1)):
            continue
        prev_i = idx_map[(c, y - 1)]
        fut_idx = [idx_map[(c, y + h)] for h in horizons]
        x_t = mat[i]
        dx_t = x_t - mat[prev_i]
        y_f = mat[fut_idx]
        if not (np.isfinite(x_t).all() and np.isfinite(dx_t).all() and np.isfinite(y_f).all()):
            continue
        cur_reg = regimes[i]
        fut_regs = [regimes[idx_map[(c, y + s)]] for s in range(1, max_h + 1)]
        changed = int(
            np.isfinite(cur_reg)
            and int(cur_reg) in REGIMES
            and any(
                np.isfinite(r) and int(r) in REGIMES and int(r) != int(cur_reg) for r in fut_regs
            )
        )
        rows_c.append(c)
        rows_y.append(y)
        x_list.append(x_t)
        dx_list.append(dx_t)
        fut_list.append(y_f)
        tr_list.append(changed)
    if not rows_y:
        raise ValueError("No complete gap-free trajectory sequences available.")
    return _TrajectoryDataset(
        countries=tuple(rows_c),
        years=np.asarray(rows_y, dtype=np.int64),
        x_now=np.asarray(x_list, dtype=np.float64),
        dx_now=np.asarray(dx_list, dtype=np.float64),
        y_future=np.asarray(fut_list, dtype=np.float64),
        transitioned=np.asarray(tr_list, dtype=np.int64),
        horizons=horizons,
    )


def _fit_one_step_model(
    kind: TrajectoryModelKind,
    x_tr: FloatArray,
    dx_tr: FloatArray,
    y_step1: FloatArray,
) -> Pipeline | None:
    """Fit a one-step velocity model predicting x(t+1) - x(t) from [x(t), dx(t)]."""
    if kind == "random_walk":
        return None
    design = np.column_stack([x_tr, dx_tr])
    velocity = y_step1 - x_tr
    reg: Ridge | RidgeCV = (
        Ridge(alpha=1e-6) if kind == "var1" else RidgeCV(alphas=_RIDGE_ALPHAS)
    )
    pipe = Pipeline([("scaler", StandardScaler()), ("reg", reg)])
    pipe.fit(design, velocity)
    return pipe


def _rollout_predictions(
    pipe: Pipeline | None,
    x_now: FloatArray,
    dx_now: FloatArray,
    horizons: tuple[int, ...],
) -> FloatArray:
    """Roll forward predicted paths iteratively to every requested horizon."""
    max_h = max(horizons)
    n, d = x_now.shape
    preds = np.empty((n, len(horizons), d), dtype=np.float64)
    if pipe is None:
        for h_idx in range(len(horizons)):
            preds[:, h_idx, :] = x_now
        return preds
    cur_x = x_now.copy()
    cur_dx = dx_now.copy()
    horizon_map = {h: idx for idx, h in enumerate(horizons)}
    for step in range(1, max_h + 1):
        delta = np.asarray(pipe.predict(np.column_stack([cur_x, cur_dx])), dtype=np.float64)
        next_x = cur_x + delta
        if step in horizon_map:
            preds[:, horizon_map[step], :] = next_x
        cur_dx = delta
        cur_x = next_x
    return preds


def _conformal_quantile(abs_residuals: FloatArray, level: float) -> FloatArray:
    """Finite-sample split-conformal quantile per horizon and coordinate."""
    n = abs_residuals.shape[0]
    q_level = min(1.0, math.ceil((n + 1) * level) / float(n))
    return np.asarray(np.quantile(abs_residuals, q_level, axis=0), dtype=np.float64)


def _energy_score(samples: FloatArray, truth: FloatArray) -> float:
    """Approximate Gneiting-Raftery Energy Score for one origin and horizon."""
    diff_y = np.linalg.norm(samples - truth[None, :], axis=1)
    term1 = float(np.mean(diff_y))
    m = samples.shape[0]
    if m < 2:
        return term1
    pairwise = np.linalg.norm(samples[:, None, :] - samples[None, :, :], axis=2)
    term2 = float(np.sum(pairwise) / float(m * (m - 1)))
    return term1 - 0.5 * term2


def _divergence_correlation(widths: FloatArray, transitioned: IntArray) -> DivergenceCorrelation:
    """Compute Spearman and Pearson correlations between cone width and transitions."""
    n = len(widths)
    if n < 3 or len(np.unique(transitioned)) < 2 or float(np.std(widths)) < 1e-12:
        return DivergenceCorrelation(None, None, None, None, n)
    sp_arr = np.asarray(spearmanr(widths, transitioned), dtype=np.float64)
    pr_arr = np.asarray(pearsonr(widths, transitioned), dtype=np.float64)
    return DivergenceCorrelation(
        spearman_rho=float(sp_arr[0]),
        spearman_p=float(sp_arr[1]),
        pearson_r=float(pr_arr[0]),
        pearson_p=float(pr_arr[1]),
        n=n,
    )


def _chronological_cutoffs(years: IntArray, max_h: int) -> list[tuple[int, int]]:
    """Build strictly expanding chronological (train_end, test_end) year windows."""
    uniq = np.sort(np.unique(years))
    min_y, max_y = int(uniq[0]), int(uniq[-1])
    span = max_y - min_y + 1
    if span < 8:
        raise ValueError("Need at least 8 distinct origin years for chronological evaluation.")
    step = 5 if span >= 25 else max(1, span // 5)
    start_train = min_y + max(max_h + 2, int(span * 0.45))
    cutoffs: list[tuple[int, int]] = []
    for train_end in range(start_train, max_y, step):
        cutoffs.append((train_end, min(train_end + step, max_y)))
    return cutoffs


def _score_step_metrics(
    horizons: tuple[int, ...],
    y_true: FloatArray,
    y_pred: FloatArray,
    low50: FloatArray,
    up50: FloatArray,
    low90: FloatArray,
    up90: FloatArray,
    samples: FloatArray,
) -> tuple[TrajectoryStepMetrics, ...]:
    """Compute RMSE, Energy Score, and 50%/90% coverage for each horizon."""
    step_metrics: list[TrajectoryStepMetrics] = []
    for h_idx, h in enumerate(horizons):
        yt = y_true[:, h_idx, :]
        yp = y_pred[:, h_idx, :]
        rmse = float(np.sqrt(np.mean(np.sum((yt - yp) ** 2, axis=1))))
        cov50 = float(np.mean((yt >= low50[:, h_idx, :]) & (yt <= up50[:, h_idx, :])))
        cov90 = float(np.mean((yt >= low90[:, h_idx, :]) & (yt <= up90[:, h_idx, :])))
        es_vals = [_energy_score(samples[i, :, h_idx, :], yt[i]) for i in range(len(yt))]
        step_metrics.append(
            TrajectoryStepMetrics(
                horizon=h,
                n=len(yt),
                rmse=rmse,
                energy_score=float(np.mean(es_vals)),
                coverage_50=cov50,
                coverage_90=cov90,
            )
        )
    return tuple(step_metrics)


def _fit_fold_cones(
    ds: _TrajectoryDataset,
    model: TrajectoryModelKind,
    train_end: int,
    test_end: int,
    n_samples: int,
    rng: np.random.Generator,
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    IntArray,
    list[int],
] | None:
    """Fit one chronological fold and produce split-conformal bands and sample paths."""
    max_h = max(ds.horizons)
    matured = ds.years + max_h <= train_end
    te_mask = (ds.years >= train_end + 1) & (ds.years <= test_end)
    if int(matured.sum()) < 20 or int(te_mask.sum()) < 1:
        return None
    mat_years = np.sort(np.unique(ds.years[matured]))
    if len(mat_years) < 4:
        return None
    split_year = int(mat_years[max(1, int(len(mat_years) * 0.70)) - 1])
    fit_mask = matured & (ds.years <= split_year)
    cal_mask = matured & (ds.years > split_year)
    if int(fit_mask.sum()) < 10 or int(cal_mask.sum()) < 10:
        return None
    step1_idx = ds.horizons.index(1) if 1 in ds.horizons else 0
    pipe = _fit_one_step_model(
        model,
        ds.x_now[fit_mask],
        ds.dx_now[fit_mask],
        ds.y_future[fit_mask, step1_idx, :],
    )
    cal_pred = _rollout_predictions(pipe, ds.x_now[cal_mask], ds.dx_now[cal_mask], ds.horizons)
    cal_res = ds.y_future[cal_mask] - cal_pred
    q50 = _conformal_quantile(np.abs(cal_res), 0.50)
    q90 = _conformal_quantile(np.abs(cal_res), 0.90)
    te_pred = _rollout_predictions(pipe, ds.x_now[te_mask], ds.dx_now[te_mask], ds.horizons)
    te_idx = np.flatnonzero(te_mask).tolist()
    n_te = len(te_idx)
    draws = rng.integers(0, len(cal_res), size=(n_te, n_samples))
    samples = te_pred[:, None, :, :] + cal_res[draws]
    nn = NearestNeighbors(n_neighbors=min(15, int(matured.sum()))).fit(ds.x_now[matured])
    dists, _ = nn.kneighbors(ds.x_now[te_mask])
    densities = np.asarray(1.0 / np.maximum(dists.mean(axis=1), 1e-12), dtype=np.float64)
    return (
        ds.y_future[te_mask],
        te_pred,
        te_pred - q50[None, :, :],
        te_pred + q50[None, :, :],
        te_pred - q90[None, :, :],
        te_pred + q90[None, :, :],
        samples,
        densities,
        ds.transitioned[te_mask],
        te_idx,
    )


def _assemble_fans(
    ds: _TrajectoryDataset,
    te_indices: list[int],
    yp: FloatArray,
    l50: FloatArray,
    u50: FloatArray,
    l90: FloatArray,
    u90: FloatArray,
    samples: FloatArray,
    densities: FloatArray,
    widths: FloatArray,
    max_fans: int,
) -> tuple[TrajectoryFan, ...]:
    """Convert pooled test arrays into bounded TrajectoryFan objects."""
    n = len(te_indices)
    chosen = (
        np.linspace(0, n - 1, num=min(n, max_fans), dtype=np.int64)
        if n > 0
        else np.array([], dtype=np.int64)
    )
    fans: list[TrajectoryFan] = []
    for pos in chosen.tolist():
        orig_i = te_indices[pos]
        fans.append(
            TrajectoryFan(
                country=ds.countries[orig_i],
                origin_year=int(ds.years[orig_i]),
                horizons=ds.horizons,
                median_path=yp[pos],
                lower_50=l50[pos],
                upper_50=u50[pos],
                lower_90=l90[pos],
                upper_90=u90[pos],
                sample_paths=samples[pos],
                divergence_width=float(widths[pos]),
                local_density=float(densities[pos]),
            )
        )
    return tuple(fans)


def forecast_trajectory_cones(
    coords: FloatArray,
    countries: tuple[str, ...],
    years: IntArray,
    regimes: FloatArray,
    *,
    model: TrajectoryModelKind = "ridge_vector_field",
    horizons: tuple[int, ...] = (1, 2, 3),
    n_samples: int = 50,
    seed: int = DEFAULT_SEED,
    max_fans: int = 200,
) -> TrajectoryEvaluation:
    """Run strictly chronological multi-step trajectory forecasting with conformal cones."""
    ds = _build_trajectory_dataset(coords, countries, years, regimes, horizons)
    cutoffs = _chronological_cutoffs(ds.years, max(horizons))
    rng = np.random.default_rng(seed)
    chunks: list[tuple[FloatArray, ...]] = []
    trans_chunks: list[IntArray] = []
    te_indices: list[int] = []
    for train_end, test_end in cutoffs:
        fold = _fit_fold_cones(ds, model, train_end, test_end, n_samples, rng)
        if fold is None:
            continue
        chunks.append(fold[:8])
        trans_chunks.append(fold[8])
        te_indices.extend(fold[9])
    if not chunks:
        raise ValueError("No valid chronological folds met sample requirements.")
    yt, yp, l50, u50, l90, u90, samples, densities = (
        np.concatenate([c[idx] for c in chunks], axis=0) for idx in range(8)
    )
    transitioned = np.concatenate(trans_chunks, axis=0)
    widths = np.asarray(np.mean(np.linalg.norm(u90 - l90, axis=2), axis=1), dtype=np.float64)
    step_metrics = _score_step_metrics(horizons, yt, yp, l50, u50, l90, u90, samples)
    fans = _assemble_fans(
        ds, te_indices, yp, l50, u50, l90, u90, samples, densities, widths, max_fans
    )
    return TrajectoryEvaluation(
        model=model,
        label=_trajectory_label(model),
        n_origins=len(te_indices),
        step_metrics=step_metrics,
        overall_rmse=float(np.mean([m.rmse for m in step_metrics])),
        overall_energy_score=float(np.mean([m.energy_score for m in step_metrics])),
        coverage_90=float(np.mean([m.coverage_90 for m in step_metrics])),
        divergence_vs_transition=_divergence_correlation(widths, transitioned),
        fans=fans,
    )
