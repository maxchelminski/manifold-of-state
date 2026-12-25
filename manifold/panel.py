"""Strictly typed panel loading, coverage gating, and domain-balanced scaling."""

from __future__ import annotations

import json
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from manifold.types import (
    BoolArray,
    Err,
    FeatureSpec,
    FloatArray,
    Ok,
    Result,
    ScalerState,
    StatePanel,
)

DEFAULT_SEED = 42
FORECAST_MIN_FEATURE_COV = 0.70
FORECAST_MIN_STATE_COV = 0.70
ATLAS_MIN_FEATURE_COV = 0.30
ATLAS_MIN_STATE_COV = 0.50


def finite_matrix(values: FloatArray) -> FloatArray:
    """Return a float64 copy with all non-finite entries mapped to NaN."""
    arr = np.asarray(values, dtype=np.float64).copy()
    arr[~np.isfinite(arr)] = np.nan
    return arr


def _drop_degenerate_features(
    values: FloatArray,
    keep: BoolArray,
    min_state_cov: float,
) -> tuple[BoolArray, FloatArray, FloatArray]:
    """Iteratively drop features constant/undefined on eligible fit rows."""
    active = keep.copy()
    while True:
        selected = values[:, active]
        eligible = np.isfinite(selected).mean(axis=1) >= min_state_cov
        if int(eligible.sum()) < 2:
            raise ValueError("Fewer than two training states meet the coverage threshold.")
        fit_vals = selected[eligible]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            medians = np.nanmedian(fit_vals, axis=0)
        filled = np.where(np.isfinite(fit_vals), fit_vals, medians)
        std = filled.std(axis=0)
        valid = np.isfinite(medians) & (std > 1e-12)
        if bool(valid.all()):
            return active, medians, filled
        indices = np.flatnonzero(active)
        active[indices[~valid]] = False
        if not bool(active.any()):
            raise ValueError("No nonconstant features remain on eligible training states.")


def fit_balanced_scaler(
    values: FloatArray,
    groups: tuple[str, ...],
    min_feature_cov: float = FORECAST_MIN_FEATURE_COV,
    min_state_cov: float = FORECAST_MIN_STATE_COV,
) -> ScalerState:
    """Fit coverage gates, median fill, z-scoring, and 1/sqrt(n_g) domain weights."""
    mat = finite_matrix(values)
    if mat.ndim != 2 or mat.shape[1] != len(groups) or mat.shape[0] == 0:
        raise ValueError("Training matrix must be non-empty 2D matching feature groups.")
    cov = np.isfinite(mat).mean(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        variation = np.nanstd(mat, axis=0)
    initial_keep: BoolArray = (cov >= min_feature_cov) & (variation > 1e-12)
    if not bool(initial_keep.any()):
        raise ValueError("No sufficiently observed, nonconstant training features remain.")
    keep, medians, filled = _drop_degenerate_features(mat, initial_keep, min_state_cov)
    means = filled.mean(axis=0)
    scales = filled.std(axis=0)
    scales[scales < 1e-12] = 1.0
    selected_groups = [g for g, flag in zip(groups, keep, strict=True) if flag]
    counts = Counter(selected_groups)
    weights = np.asarray([1.0 / np.sqrt(counts[g]) for g in selected_groups], dtype=np.float64)
    return ScalerState(
        keep=keep,
        feature_coverage=cov,
        medians=medians,
        means=means,
        scales=scales,
        weights=weights,
        group_counts=dict(sorted(counts.items())),
    )


def scaler_coverage(scaler: ScalerState, values: FloatArray) -> FloatArray:
    """Compute observed finite fraction across retained features for each row."""
    selected = finite_matrix(values)[:, scaler.keep]
    return np.asarray(np.isfinite(selected).mean(axis=1), dtype=np.float64)


def standardize(
    scaler: ScalerState,
    values: FloatArray,
    *,
    preserve_missing: bool = False,
) -> FloatArray:
    """Standardize retained features using fitted training medians, means, and scales."""
    selected = finite_matrix(values)[:, scaler.keep]
    if not preserve_missing:
        selected = np.where(np.isfinite(selected), selected, scaler.medians)
    return np.asarray((selected - scaler.means) / scaler.scales, dtype=np.float64)


def transform_balanced(scaler: ScalerState, values: FloatArray) -> FloatArray:
    """Apply median fill, z-scoring, and 1/sqrt(n_g) domain balancing."""
    return np.asarray(standardize(scaler, values) * scaler.weights, dtype=np.float64)


def load_features(path: Path) -> Result[tuple[FeatureSpec, ...]]:
    """Load and validate feature metadata descriptors from JSON."""
    if not path.exists():
        return Err(message=f"Features file missing: {path}", stage="load_features")
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw["features"] if isinstance(raw, dict) else raw
    specs: list[FeatureSpec] = []
    for item in items:
        specs.append(
            FeatureSpec(
                id=str(item["id"]),
                label=str(item.get("label", item["id"])),
                group=str(item["group"]),
                source=str(item.get("source", "V-Dem v16")),
                unit=str(item.get("unit", "")),
                analysis_role=str(item.get("analysis_role", "expert_interval")),
            )
        )
    if len({s.id for s in specs}) != len(specs):
        return Err(message="Duplicate feature identifiers found.", stage="load_features")
    return Ok(tuple(specs))


def load_state_panel(panel_path: Path, features_path: Path) -> Result[StatePanel]:
    """Load aligned country-year state matrix from cached parquet + feature JSON."""
    if not panel_path.exists():
        return Err(message=f"Panel file missing: {panel_path}", stage="load_state_panel")
    feat_res = load_features(features_path)
    if isinstance(feat_res, Err):
        return feat_res
    features = feat_res.value
    frame = pd.read_parquet(panel_path).copy()
    frame["country"] = frame["country"].astype(str)
    frame = frame.sort_values(["country", "year"]).reset_index(drop=True)
    if bool(frame.duplicated(["country", "year"]).any()):
        return Err(message="Duplicate country-year rows in panel.", stage="load_state_panel")
    ids = [f.id for f in features]
    hist_col = (
        tuple(None if pd.isna(v) else str(v) for v in frame["historical_name"])
        if "historical_name" in frame.columns
        else (None,) * len(frame)
    )
    code_col = (
        tuple(None if pd.isna(v) else str(v) for v in frame["source_code"])
        if "source_code" in frame.columns
        else (None,) * len(frame)
    )
    return Ok(
        StatePanel(
            countries=tuple(frame["country"].astype(str).tolist()),
            names=tuple(frame["name"].astype(str).tolist()),
            regions=tuple(frame["region"].astype(str).tolist()),
            years=frame["year"].to_numpy(dtype=np.int64),
            regimes=finite_matrix(frame["regime"].to_numpy(dtype=np.float64)),
            values=finite_matrix(frame[ids].to_numpy(dtype=np.float64)),
            features=features,
            historical_names=hist_col,
            source_codes=code_col,
        )
    )
