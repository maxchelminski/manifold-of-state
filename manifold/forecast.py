"""Ablation suite, leave-country-out evaluation, and US materialist backtest."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, assert_never

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from manifold.atlas import (
    EventTargets,
    compute_event_targets,
    compute_past_changes,
    regime_base_rates,
    score_probabilities,
)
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
    BoolArray,
    EvaluationReport,
    FeatureSpec,
    FloatArray,
    ForecastModelKind,
    IntArray,
    StatePanel,
)

AblationKind = Literal["regime_rate", "vdem_only", "vdem_material", "vdem_material_ica"]

_FRED_FEATURES: tuple[str, ...] = (
    "umcsent",
    "duration_vs_headline_gap",
    "prod_vs_wage_gap",
    "cpi_yoy",
    "gas_yoy",
)
_KEY_SKIP_COLS: frozenset[str] = frozenset({"iso3", "country", "year", "name", "region"})


@dataclass(frozen=True, slots=True)
class UsElectionPrediction:
    """Out-of-sample expanding-window prediction for one US national election."""

    year: int
    kind: str
    incumbent_party: str
    incumbent_lost: int
    incumbent_vote_margin: float
    prob_lost: float
    pred_margin: float
    features_used: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class UsMacroRiskSummary:
    """Forward macro-attitude risk summary from latest post-2024 FRED data."""

    year: int
    prob_lost: float
    pred_margin: float
    summary: str


@dataclass(frozen=True, slots=True)
class UsBacktestReport:
    """Strictly expanding-window US election backtest (1972-2024) summary."""

    n_elections: int
    accuracy: float
    brier: float
    roc_auc: float | None
    margin_rmse: float
    margin_r2: float
    used_ica: bool
    predictions: tuple[UsElectionPrediction, ...]
    upcoming_risk: UsMacroRiskSummary | None


def _ablation_label(kind: AblationKind) -> str:
    match kind:
        case "regime_rate":
            return "Regime base rate only"
        case "vdem_only":
            return "V-Dem institutional only"
        case "vdem_material":
            return "V-Dem + World Bank material"
        case "vdem_material_ica":
            return "V-Dem + material + ICA features"
        case _:
            assert_never(kind)


def _panel_iso_keys(panel: StatePanel) -> pd.DataFrame:
    """Build aligned (iso3, year) join keys from panel.source_codes or countries."""
    keys = [
        (code if code is not None and len(code) > 0 else country).strip().upper()
        for code, country in zip(panel.source_codes, panel.countries, strict=True)
    ]
    return pd.DataFrame({"iso3": keys, "year": panel.years.astype(int)})


def _numeric_extra_cols(df: pd.DataFrame) -> list[str]:
    """Identify finite numeric feature columns excluding merge keys."""
    cols: list[str] = []
    for col in df.columns:
        if col.lower() in _KEY_SKIP_COLS:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(str(col))
    return cols


def _normalize_join_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize join dataframe key column to uppercase iso3 and int year."""
    out = df.copy()
    if "iso3" not in out.columns and "country" in out.columns:
        out["iso3"] = out["country"]
    out["iso3"] = out["iso3"].astype(str).str.strip().str.upper()
    out["year"] = pd.Series(pd.to_numeric(out["year"], errors="coerce"), index=out.index).astype(
        "Int64"
    )
    out = out.dropna(subset=["year"]).copy()
    out["year"] = out["year"].astype(int)
    return out.drop_duplicates(subset=["iso3", "year"], keep="last")


def _augment_panel(
    panel: StatePanel,
    extras: list[tuple[str, pd.DataFrame]],
) -> StatePanel:
    """Append aligned numeric feature blocks from external ISO3-year tables."""
    if not extras:
        return panel
    base_keys = _panel_iso_keys(panel)
    new_arrays: list[FloatArray] = [panel.values]
    new_specs: list[FeatureSpec] = list(panel.features)
    for group_name, raw_df in extras:
        norm = _normalize_join_df(raw_df)
        cols = _numeric_extra_cols(norm)
        if not cols:
            continue
        merged = base_keys.merge(norm[["iso3", "year", *cols]], on=["iso3", "year"], how="left")
        block = finite_matrix(merged[cols].to_numpy(dtype=np.float64))
        new_arrays.append(block)
        for col in cols:
            new_specs.append(
                FeatureSpec(
                    id=f"{group_name}_{col}",
                    label=col,
                    group=group_name,
                    source=group_name,
                    unit="",
                    analysis_role="expert_interval",
                )
            )
    return StatePanel(
        countries=panel.countries,
        names=panel.names,
        regions=panel.regions,
        years=panel.years,
        regimes=panel.regimes,
        values=np.column_stack(new_arrays),
        features=tuple(new_specs),
        historical_names=panel.historical_names,
        source_codes=panel.source_codes,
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


def _fit_ablation_fold(
    values: FloatArray,
    changes: FloatArray,
    groups: tuple[str, ...],
    targets: EventTargets,
    train_mask: BoolArray,
    test_mask: BoolArray,
    *,
    regime_only: bool,
    min_train: int,
    min_test: int,
) -> tuple[dict[ForecastModelKind, FloatArray], IntArray] | None:
    """Fit models strictly inside one train/test split mask."""
    if int(train_mask.sum()) < min_train or int(test_mask.sum()) < min_test:
        return None
    if regime_only:
        y_tr, y_te = targets.events[train_mask], targets.events[test_mask]
        if len(np.unique(y_tr)) != 2:
            return None
        preds: dict[ForecastModelKind, FloatArray] = {
            "no_change": np.zeros(len(y_te), dtype=np.float64),
            "regime_rate": regime_base_rates(
                targets.regimes[train_mask], y_tr, targets.regimes[test_mask]
            ),
        }
        return preds, y_te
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
    if int(tr.sum()) < min_train or int(te.sum()) < min_test or len(np.unique(y_tr)) != 2:
        return None
    x_state = np.column_stack([transform_balanced(s_state, values), np.eye(4)[targets.regimes]])
    x_traj = np.column_stack([x_state, transform_balanced(s_chg, changes)])
    m_state = LogisticRegression(C=1.0, solver="lbfgs", max_iter=3000, random_state=DEFAULT_SEED)
    m_state.fit(x_state[tr], y_tr)
    m_traj = LogisticRegression(C=1.0, solver="lbfgs", max_iter=3000, random_state=DEFAULT_SEED)
    m_traj.fit(x_traj[tr], y_tr)
    full_preds: dict[ForecastModelKind, FloatArray] = {
        "no_change": np.zeros(len(y_te), dtype=np.float64),
        "regime_rate": regime_base_rates(targets.regimes[tr], y_tr, targets.regimes[te]),
        "state_logistic": np.asarray(m_state.predict_proba(x_state[te])[:, 1], dtype=np.float64),
        "trajectory_logistic": np.asarray(
            m_traj.predict_proba(x_traj[te])[:, 1], dtype=np.float64
        ),
    }
    return full_preds, y_te


def _cutoffs_for_panel(targets: EventTargets) -> list[int]:
    """Use the frozen 1989+ 5-year cutoffs when available, else dynamic cutoffs."""
    max_yr = int(targets.years.max())
    min_yr = int(targets.years.min())
    if min_yr <= 1985 and max_yr >= 1995:
        return list(range(1989, max_yr, 5))
    span = max_yr - min_yr + 1
    if span < 6:
        raise ValueError("Insufficient year span for chronological evaluation.")
    start = min_yr + max(2, int(span * 0.5))
    step = max(1, span // 5)
    return list(range(start, max_yr, step))


def _run_panel_ablation(
    panel: StatePanel,
    kind: AblationKind,
    horizon: int,
) -> EvaluationReport:
    """Run expanding-window chronological benchmark for one ablation specification."""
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
    regime_only = kind == "regime_rate"
    keys: tuple[ForecastModelKind, ...] = (
        ("no_change", "regime_rate")
        if regime_only
        else ("no_change", "regime_rate", "state_logistic", "trajectory_logistic")
    )
    pooled: dict[ForecastModelKind, list[FloatArray]] = {k: [] for k in keys}
    pooled_y: list[IntArray] = []
    cutoffs_used: list[int] = []
    max_yr = int(targets.years.max())
    min_train = 100 if len(targets.years) >= 400 else 15
    min_test = 20 if len(targets.years) >= 400 else 5
    for train_end in _cutoffs_for_panel(targets):
        test_end = min(train_end + 5, max_yr)
        tr_mask: BoolArray = (targets.outcome_ends <= train_end) & history
        te_mask: BoolArray = (
            (targets.years >= train_end + 1) & (targets.years <= test_end) & history
        )
        out = _fit_ablation_fold(
            values,
            changes,
            groups,
            targets,
            tr_mask,
            te_mask,
            regime_only=regime_only,
            min_train=min_train,
            min_test=min_test,
        )
        if out is None:
            continue
        preds, y_te = out
        for k in keys:
            pooled[k].append(preds[k])
        pooled_y.append(y_te)
        cutoffs_used.append(train_end)
    if not pooled_y:
        raise ValueError(f"No valid chronological folds for ablation {kind!r}.")
    events = np.concatenate(pooled_y)
    metrics = tuple(
        score_probabilities(k, _model_label(k), events, np.concatenate(pooled[k]))
        for k in keys
    )
    return EvaluationReport(
        target=f"{_ablation_label(kind)} ({horizon}yr regime change)",
        horizon=horizon,
        n_origins=len(events),
        n_events=int(events.sum()),
        metrics=metrics,
        split_cutoffs=tuple(cutoffs_used),
    )


def run_ablation_suite(
    panel: StatePanel,
    worldbank_df: pd.DataFrame | None = None,
    ica_df: pd.DataFrame | None = None,
    horizon: int = 3,
) -> tuple[EvaluationReport, ...]:
    """Run chronological regime-transition benchmarks across available feature blocks."""
    reports: list[EvaluationReport] = [
        _run_panel_ablation(panel, "regime_rate", horizon),
        _run_panel_ablation(panel, "vdem_only", horizon),
    ]
    if worldbank_df is not None and not worldbank_df.empty:
        mat_panel = _augment_panel(panel, [("Material", worldbank_df)])
        reports.append(_run_panel_ablation(mat_panel, "vdem_material", horizon))
    if ica_df is not None and not ica_df.empty:
        extras: list[tuple[str, pd.DataFrame]] = []
        if worldbank_df is not None and not worldbank_df.empty:
            extras.append(("Material", worldbank_df))
        extras.append(("ICA", ica_df))
        ica_panel = _augment_panel(panel, extras)
        reports.append(_run_panel_ablation(ica_panel, "vdem_material_ica", horizon))
    return tuple(reports)


def run_leave_country_out(
    panel: StatePanel,
    horizon: int = 3,
    n_splits: int = 5,
) -> EvaluationReport:
    """Grouped K-fold by country combined with a strict chronological split."""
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
    cutoff = int(np.quantile(targets.years, 0.70))
    country_arr = np.asarray(targets.countries)
    n_groups = len(set(targets.countries))
    eff_splits = min(max(2, n_splits), n_groups)
    gkf = GroupKFold(n_splits=eff_splits)
    keys: tuple[ForecastModelKind, ...] = (
        "no_change",
        "regime_rate",
        "state_logistic",
        "trajectory_logistic",
    )
    pooled: dict[ForecastModelKind, list[FloatArray]] = {k: [] for k in keys}
    pooled_y: list[IntArray] = []
    min_train = 100 if len(targets.years) >= 400 else 15
    min_test = 20 if len(targets.years) >= 400 else 5
    for tr_idx, te_idx in gkf.split(values, targets.events, groups=country_arr):
        tr_mask = np.zeros(len(targets.years), dtype=np.bool_)
        te_mask = np.zeros(len(targets.years), dtype=np.bool_)
        tr_mask[tr_idx] = True
        te_mask[te_idx] = True
        tr_mask &= (targets.outcome_ends <= cutoff) & history
        te_mask &= (targets.years >= cutoff + 1) & history
        out = _fit_ablation_fold(
            values,
            changes,
            groups,
            targets,
            tr_mask,
            te_mask,
            regime_only=False,
            min_train=min_train,
            min_test=min_test,
        )
        if out is None:
            continue
        preds, y_te = out
        for k in keys:
            pooled[k].append(preds[k])
        pooled_y.append(y_te)
    if not pooled_y:
        raise ValueError("No valid leave-country-out chronological folds available.")
    events = np.concatenate(pooled_y)
    metrics = tuple(
        score_probabilities(k, _model_label(k), events, np.concatenate(pooled[k]))
        for k in keys
    )
    return EvaluationReport(
        target=f"Leave-country-out chronological ({horizon}yr regime change)",
        horizon=horizon,
        n_origins=len(events),
        n_events=int(events.sum()),
        metrics=metrics,
        split_cutoffs=(cutoff,),
    )


def _impute_and_scale_train(
    x_tr: FloatArray,
    x_te: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Fit median imputation and z-scoring strictly on training rows."""
    medians = np.nanmedian(x_tr, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    tr_fill = np.where(np.isfinite(x_tr), x_tr, medians)
    te_fill = np.where(np.isfinite(x_te), x_te, medians)
    means = tr_fill.mean(axis=0)
    scales = tr_fill.std(axis=0)
    scales = np.where(scales > 1e-12, scales, 1.0)
    return (tr_fill - means) / scales, (te_fill - means) / scales


def _prepare_us_frame(
    fred_df: pd.DataFrame,
    elections_df: pd.DataFrame,
    us_ica_df: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame, tuple[str, ...], bool]:
    """Merge FRED, elections, and optional US ICA features by year."""
    fred = fred_df.copy()
    fred["year"] = pd.Series(
        pd.to_numeric(fred["year"], errors="coerce"), index=fred.index
    ).astype(int)
    feat_cols = [c for c in _FRED_FEATURES if c in fred.columns]
    used_ica = False
    if us_ica_df is not None and not us_ica_df.empty:
        ica = us_ica_df.copy()
        ica["year"] = pd.Series(
            pd.to_numeric(ica["year"], errors="coerce"), index=ica.index
        ).astype(int)
        ica_cols = _numeric_extra_cols(ica)
        if ica_cols:
            ica_dedup = pd.DataFrame(ica.loc[:, ["year", *ica_cols]]).drop_duplicates(
                subset=["year"]
            )
            fred = fred.merge(ica_dedup, on="year", how="left")
            feat_cols.extend(ica_cols)
            used_ica = True
    if not feat_cols:
        raise ValueError("No usable FRED or ICA features found for US backtest.")
    merged = elections_df.copy()
    merged["year"] = pd.Series(
        pd.to_numeric(merged["year"], errors="coerce"), index=merged.index
    ).astype(int)
    fred_dedup = pd.DataFrame(fred.loc[:, ["year", *feat_cols]]).drop_duplicates(subset=["year"])
    merged = merged.merge(fred_dedup, on="year", how="left")
    merged = merged.sort_values("year").reset_index(drop=True)
    return merged, fred, tuple(feat_cols), used_ica


def _upcoming_us_risk(
    merged: pd.DataFrame,
    fred: pd.DataFrame,
    feat_cols: tuple[str, ...],
) -> UsMacroRiskSummary | None:
    """Estimate macro-attitude risk summary for latest post-2024 FRED year if present."""
    max_elec_year = int(merged["year"].max())
    future_rows = fred.loc[fred["year"] > max_elec_year].sort_values(by="year")
    if future_rows.empty:
        return None
    latest = future_rows.iloc[-1:]
    yr = int(latest["year"].iloc[0])
    x_tr = finite_matrix(merged[list(feat_cols)].to_numpy(dtype=np.float64))
    y_cls = merged["incumbent_lost"].to_numpy(dtype=np.int64)
    y_reg = merged["incumbent_vote_margin"].to_numpy(dtype=np.float64)
    if len(np.unique(y_cls)) < 2:
        return None
    x_te = finite_matrix(latest[list(feat_cols)].to_numpy(dtype=np.float64))
    tr_s, te_s = _impute_and_scale_train(x_tr, x_te)
    clf = LogisticRegression(C=0.5, solver="lbfgs", max_iter=2000, random_state=DEFAULT_SEED)
    clf.fit(tr_s, y_cls)
    reg = RidgeCV(alphas=np.logspace(-1.0, 3.0, 9))
    reg.fit(tr_s, y_reg)
    prob = float(clf.predict_proba(te_s)[0, 1])
    margin = float(reg.predict(te_s)[0])
    level = "elevated" if prob >= 0.60 else ("moderate" if prob >= 0.40 else "low")
    return UsMacroRiskSummary(
        year=yr,
        prob_lost=prob,
        pred_margin=margin,
        summary=(
            f"{yr} macro-attitude incumbent-loss risk: {level} "
            f"(p={prob:.2f}, margin={margin:+.2f})"
        ),
    )


def run_us_materialist_backtest(
    fred_df: pd.DataFrame,
    elections_df: pd.DataFrame,
    us_ica_df: pd.DataFrame | None = None,
) -> UsBacktestReport:
    """Strictly expanding-window US election backtest (1972-2024) on FRED (+ optional ICA)."""
    merged, fred, feat_cols, used_ica = _prepare_us_frame(fred_df, elections_df, us_ica_df)
    x_all = finite_matrix(merged[list(feat_cols)].to_numpy(dtype=np.float64))
    y_cls = merged["incumbent_lost"].to_numpy(dtype=np.int64)
    y_reg = merged["incumbent_vote_margin"].to_numpy(dtype=np.float64)
    preds: list[UsElectionPrediction] = []
    min_train = 8
    for i in range(min_train, len(merged)):
        y_tr = y_cls[:i]
        if len(np.unique(y_tr)) < 2:
            continue
        active: BoolArray = np.asarray(np.isfinite(x_all[:i]).any(axis=0), dtype=np.bool_)
        if not bool(active.any()):
            continue
        tr_s, te_s = _impute_and_scale_train(x_all[:i, active], x_all[i : i + 1, active])
        clf = LogisticRegression(C=0.5, solver="lbfgs", max_iter=2000, random_state=DEFAULT_SEED)
        clf.fit(tr_s, y_tr)
        reg = RidgeCV(alphas=np.logspace(-1.0, 3.0, 9))
        reg.fit(tr_s, y_reg[:i])
        active_names = tuple(
            c for c, flag in zip(feat_cols, active.tolist(), strict=True) if flag
        )
        row = merged.iloc[i]
        preds.append(
            UsElectionPrediction(
                year=int(row["year"]),
                kind=str(row["kind"]),
                incumbent_party=str(row["incumbent_party"]),
                incumbent_lost=int(y_cls[i]),
                incumbent_vote_margin=float(y_reg[i]),
                prob_lost=float(clf.predict_proba(te_s)[0, 1]),
                pred_margin=float(reg.predict(te_s)[0]),
                features_used=active_names,
            )
        )
    if not preds:
        raise ValueError("Insufficient elections or features for expanding-window backtest.")
    yt_c = np.asarray([p.incumbent_lost for p in preds], dtype=np.int64)
    yp_c = np.asarray([p.prob_lost for p in preds], dtype=np.float64)
    yt_m = np.asarray([p.incumbent_vote_margin for p in preds], dtype=np.float64)
    yp_m = np.asarray([p.pred_margin for p in preds], dtype=np.float64)
    ss_tot = float(np.sum((yt_m - np.mean(yt_m)) ** 2))
    r2 = 1.0 - float(np.sum((yt_m - yp_m) ** 2)) / ss_tot if ss_tot > 1e-12 else 0.0
    auc = float(roc_auc_score(yt_c, yp_c)) if len(np.unique(yt_c)) == 2 else None
    return UsBacktestReport(
        n_elections=len(preds),
        accuracy=float(np.mean((yp_c >= 0.5).astype(np.int64) == yt_c)),
        brier=float(brier_score_loss(yt_c, yp_c)),
        roc_auc=auc,
        margin_rmse=float(np.sqrt(np.mean((yt_m - yp_m) ** 2))),
        margin_r2=r2,
        used_ica=used_ica,
        predictions=tuple(preds),
        upcoming_risk=_upcoming_us_risk(merged, fred, feat_cols),
    )
