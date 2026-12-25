"""Core chronological forecasting baseline and PCA/UMAP atlas diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import assert_never

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import trustworthiness
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.neighbors import NearestNeighbors

from manifold.panel import (
    DEFAULT_SEED,
    FORECAST_MIN_FEATURE_COV,
    FORECAST_MIN_STATE_COV,
    finite_matrix,
    fit_balanced_scaler,
    scaler_coverage,
    transform_balanced,
)
from manifold.types import (
    REGIMES,
    BoolArray,
    CalibrationBin,
    EvaluationReport,
    FloatArray,
    ForecastModelKind,
    IntArray,
    ModelMetrics,
    ProjectionDiagnostics,
    ProjectionKind,
    StatePanel,
)


@dataclass(frozen=True, slots=True)
class EventTargets:
    """Strictly matured future regime-change labels paired with panel row indices."""

    row_indices: IntArray
    countries: tuple[str, ...]
    years: IntArray
    regimes: IntArray
    events: IntArray
    outcome_ends: IntArray


def compute_event_targets(panel: StatePanel, horizon: int = 3) -> EventTargets:
    """Label any observed regime-category change over [t+1, t+horizon] with complete window."""
    if horizon < 1:
        raise ValueError("Horizon must be positive.")
    lookup: dict[tuple[str, int], int] = {}
    for i in range(panel.n_rows):
        reg = panel.regimes[i]
        if np.isfinite(reg) and int(reg) in REGIMES:
            lookup[(panel.countries[i], int(panel.years[i]))] = int(reg)
    rows: list[int] = []
    countries: list[str] = []
    years: list[int] = []
    regimes: list[int] = []
    events: list[int] = []
    ends: list[int] = []
    for i in range(panel.n_rows):
        c, y = panel.countries[i], int(panel.years[i])
        cur = lookup.get((c, y))
        if cur is None:
            continue
        future = [lookup.get((c, y + s)) for s in range(1, horizon + 1)]
        if any(v is None for v in future):
            continue
        rows.append(i)
        countries.append(c)
        years.append(y)
        regimes.append(cur)
        events.append(int(any(v != cur for v in future)))
        ends.append(y + horizon)
    return EventTargets(
        row_indices=np.asarray(rows, dtype=np.int64),
        countries=tuple(countries),
        years=np.asarray(years, dtype=np.int64),
        regimes=np.asarray(regimes, dtype=np.int64),
        events=np.asarray(events, dtype=np.int64),
        outcome_ends=np.asarray(ends, dtype=np.int64),
    )


def compute_past_changes(
    panel: StatePanel,
    col_indices: IntArray,
    lag: int = 3,
) -> tuple[FloatArray, BoolArray]:
    """Compute strictly trailing endpoint differences x(t) - x(t-lag) without bridging gaps."""
    idx_map = {(panel.countries[i], int(panel.years[i])): i for i in range(panel.n_rows)}
    mat = finite_matrix(panel.values[:, col_indices])
    diffs = np.full_like(mat, np.nan)
    complete = np.zeros(panel.n_rows, dtype=np.bool_)
    for i in range(panel.n_rows):
        c, y = panel.countries[i], int(panel.years[i])
        if all((c, y - s) in idx_map for s in range(lag + 1)):
            prev_i = idx_map[(c, y - lag)]
            diffs[i] = mat[i] - mat[prev_i]
            complete[i] = True
    return diffs, complete


def regime_base_rates(
    train_regimes: IntArray,
    train_events: IntArray,
    query_regimes: IntArray,
    strength: float = 5.0,
) -> FloatArray:
    """Empirical Bayes smoothed event rates conditional on current regime category."""
    prior = float((train_events.sum() + 1.0) / (len(train_events) + 2.0))
    rates: dict[int, float] = {}
    for code in REGIMES:
        grp = train_events[train_regimes == code]
        rates[code] = float((grp.sum() + strength * prior) / (len(grp) + strength))
    return np.asarray([rates[int(r)] for r in query_regimes], dtype=np.float64)


def score_probabilities(
    model: ForecastModelKind,
    label: str,
    events: IntArray,
    probs: FloatArray,
) -> ModelMetrics:
    """Compute Brier, AP, ROC AUC, and 5-bin calibration table."""
    two_classes = len(np.unique(events)) == 2
    bins = np.minimum((probs * 5.0).astype(np.int64), 4)
    cal: list[CalibrationBin] = []
    for b in range(5):
        mask = bins == b
        if bool(mask.any()):
            cal.append(
                CalibrationBin(
                    lower=b / 5.0,
                    upper=(b + 1) / 5.0,
                    n=int(mask.sum()),
                    mean_prediction=float(probs[mask].mean()),
                    event_rate=float(events[mask].mean()),
                )
            )
    return ModelMetrics(
        model=model,
        label=label,
        n=len(events),
        events=int(events.sum()),
        brier=float(brier_score_loss(events, probs)),
        average_precision=float(average_precision_score(events, probs)) if two_classes else None,
        roc_auc=float(roc_auc_score(events, probs)) if two_classes else None,
        calibration=tuple(cal),
    )


def _model_label(kind: ForecastModelKind) -> str:
    match kind:
        case "no_change":
            return "No-change baseline"
        case "regime_rate":
            return "Regime base rate"
        case "state_logistic":
            return "Logistic state model"
        case "trajectory_logistic":
            return "Logistic trajectory model"
        case _:
            assert_never(kind)


def _fit_cutoff_predictions(
    values: FloatArray,
    changes: FloatArray,
    groups: tuple[str, ...],
    targets: EventTargets,
    history: BoolArray,
    train_end: int,
    test_end: int,
) -> tuple[dict[ForecastModelKind, FloatArray], IntArray] | None:
    """Fit all four models strictly inside one matured chronological cutoff."""
    train_mask: BoolArray = (targets.outcome_ends <= train_end) & history
    test_mask: BoolArray = (targets.years >= train_end + 1) & (targets.years <= test_end) & history
    if int(train_mask.sum()) < 100 or int(test_mask.sum()) < 20:
        return None
    s_state = fit_balanced_scaler(
        values[train_mask], groups, FORECAST_MIN_FEATURE_COV, FORECAST_MIN_STATE_COV
    )
    s_chg = fit_balanced_scaler(
        changes[train_mask], groups, FORECAST_MIN_FEATURE_COV, FORECAST_MIN_STATE_COV
    )
    elig = (scaler_coverage(s_state, values) >= FORECAST_MIN_STATE_COV) & (
        scaler_coverage(s_chg, changes) >= FORECAST_MIN_STATE_COV
    )
    tr, te = train_mask & elig, test_mask & elig
    y_tr, y_te = targets.events[tr], targets.events[te]
    if int(tr.sum()) < 100 or int(te.sum()) < 20 or len(np.unique(y_tr)) != 2:
        return None
    x_state = np.column_stack([transform_balanced(s_state, values), np.eye(4)[targets.regimes]])
    x_traj = np.column_stack([x_state, transform_balanced(s_chg, changes)])
    m_state = LogisticRegression(C=1.0, solver="lbfgs", max_iter=3000, random_state=DEFAULT_SEED)
    m_state.fit(x_state[tr], y_tr)
    m_traj = LogisticRegression(C=1.0, solver="lbfgs", max_iter=3000, random_state=DEFAULT_SEED)
    m_traj.fit(x_traj[tr], y_tr)
    preds: dict[ForecastModelKind, FloatArray] = {
        "no_change": np.zeros(len(y_te), dtype=np.float64),
        "regime_rate": regime_base_rates(targets.regimes[tr], y_tr, targets.regimes[te]),
        "state_logistic": np.asarray(m_state.predict_proba(x_state[te])[:, 1], dtype=np.float64),
        "trajectory_logistic": np.asarray(
            m_traj.predict_proba(x_traj[te])[:, 1], dtype=np.float64
        ),
    }
    return preds, y_te


def run_frozen_forecast(panel: StatePanel, horizon: int = 3) -> EvaluationReport:
    """Reproduce the frozen V-Dem 3-year regime-change expanding-window benchmark."""
    cand_cols = np.asarray(
        [i for i, f in enumerate(panel.features) if f.analysis_role == "expert_interval"],
        dtype=np.int64,
    )
    groups = tuple(panel.features[int(i)].group for i in cand_cols)
    targets = compute_event_targets(panel, horizon=horizon)
    all_changes, all_hist = compute_past_changes(panel, cand_cols, lag=3)
    values = panel.values[targets.row_indices][:, cand_cols]
    changes = all_changes[targets.row_indices]
    history = all_hist[targets.row_indices]
    pooled: dict[ForecastModelKind, list[FloatArray]] = {
        "no_change": [],
        "regime_rate": [],
        "state_logistic": [],
        "trajectory_logistic": [],
    }
    pooled_y: list[IntArray] = []
    cutoffs: list[int] = []
    max_yr = int(targets.years.max())
    for train_end in range(1989, max_yr, 5):
        out = _fit_cutoff_predictions(
            values, changes, groups, targets, history, train_end, min(train_end + 5, max_yr)
        )
        if out is None:
            continue
        preds, y_te = out
        for kind, arr in preds.items():
            pooled[kind].append(arr)
        pooled_y.append(y_te)
        cutoffs.append(train_end)
    events = np.concatenate(pooled_y)
    metrics = tuple(
        score_probabilities(k, _model_label(k), events, np.concatenate(pooled[k]))
        for k in pooled
    )
    return EvaluationReport(
        target=f"Any observed regime-category change within {horizon} years",
        horizon=horizon,
        n_origins=len(events),
        n_events=int(events.sum()),
        metrics=metrics,
        split_cutoffs=tuple(cutoffs),
    )


def project_states(
    values: FloatArray,
    method: ProjectionKind,
    *,
    seed: int = DEFAULT_SEED,
) -> tuple[FloatArray, FloatArray | None]:
    """Project high-dimensional state vectors to 3D via PCA or PCA-initialized UMAP."""
    dims = min(3, values.shape[0], values.shape[1])
    pca = PCA(n_components=dims, svd_solver="full")
    coords = np.asarray(pca.fit_transform(values), dtype=np.float64)
    if dims < 3:
        coords = np.pad(coords, ((0, 0), (0, 3 - dims)))
    match method:
        case "pca":
            return coords, np.asarray(pca.explained_variance_ratio_, dtype=np.float64)
        case "umap":
            import umap

            k = min(30, len(values) - 1)
            reducer = umap.UMAP(
                n_components=3,
                n_neighbors=k,
                min_dist=0.15,
                metric="euclidean",
                random_state=seed,
                transform_seed=seed,
                init=coords.astype(np.float32),  # type: ignore[arg-type]
                n_jobs=1,
                low_memory=True,
            )
            return np.asarray(reducer.fit_transform(values), dtype=np.float64), None
        case _:
            assert_never(method)


def compute_projection_diagnostics(
    high: FloatArray,
    low: FloatArray,
    max_sample: int = 1000,
    neighbors: int = 15,
) -> ProjectionDiagnostics:
    """Measure trustworthiness and k-NN overlap on one deterministic sample."""
    n = min(max_sample, len(high))
    if n < 4:
        return ProjectionDiagnostics(None, None, n, 0)
    idx = np.random.default_rng(DEFAULT_SEED).choice(len(high), n, replace=False)
    hs, ls = high[idx], low[idx]
    k = min(neighbors, (n - 1) // 2)
    h_nn = NearestNeighbors(n_neighbors=k + 1).fit(hs).kneighbors(hs, return_distance=False)
    l_nn = NearestNeighbors(n_neighbors=k + 1).fit(ls).kneighbors(ls, return_distance=False)
    overlaps = [
        len(set(h_nn[r][h_nn[r] != r][:k]) & set(l_nn[r][l_nn[r] != r][:k])) / k
        for r in range(n)
    ]
    return ProjectionDiagnostics(
        trustworthiness=float(trustworthiness(hs, ls, n_neighbors=k)),
        neighbor_overlap=float(np.mean(overlaps)),
        sample_size=n,
        neighbors=k,
    )


def summarize_dataframe(report: EvaluationReport) -> pd.DataFrame:
    """Format an EvaluationReport as a concise summary table."""
    return pd.DataFrame(
        [
            {
                "model": m.label,
                "n": m.n,
                "events": m.events,
                "brier": round(m.brier, 5),
                "avg_precision": round(m.average_precision, 5)
                if m.average_precision is not None
                else None,
                "roc_auc": round(m.roc_auc, 5) if m.roc_auc is not None else None,
            }
            for m in report.metrics
        ]
    )
