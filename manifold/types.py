"""Core immutable types and discriminated unions for Manifold of State."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeVar

import numpy as np
import numpy.typing as npt

T = TypeVar("T")

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

ChannelKind = Literal["institutional", "material", "attitude", "discourse"]
ProjectionKind = Literal["pca", "umap"]
ForecastModelKind = Literal[
    "no_change",
    "regime_rate",
    "state_logistic",
    "trajectory_logistic",
]

REGIMES: dict[int, str] = {
    0: "Closed autocracy",
    1: "Electoral autocracy",
    2: "Electoral democracy",
    3: "Liberal democracy",
}

FOCUS_NAMES: frozenset[str] = frozenset(
    {
        "united states",
        "united states of america",
        "china",
        "russia",
        "india",
        "japan",
        "south korea",
        "republic of korea",
        "brazil",
        "turkey",
        "türkiye",
        "rwanda",
        "poland",
        "ukraine",
        "syria",
        "israel",
    }
)


@dataclass(frozen=True, slots=True)
class Ok[T]:
    """Successful pipeline result."""

    value: T
    status: Literal["ok"] = "ok"


@dataclass(frozen=True, slots=True)
class Err:
    """Explicit pipeline failure without silent fallback."""

    message: str
    stage: str
    status: Literal["error"] = "error"


Result = Ok[T] | Err


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """Metadata describing one measured or derived state coordinate."""

    id: str
    label: str
    group: str
    source: str
    unit: str
    analysis_role: str = "expert_interval"


@dataclass(frozen=True, slots=True)
class StatePanel:
    """Aligned numeric country-year matrix with explicit metadata vectors."""

    countries: tuple[str, ...]
    names: tuple[str, ...]
    regions: tuple[str, ...]
    years: IntArray
    regimes: FloatArray
    values: FloatArray
    features: tuple[FeatureSpec, ...]
    historical_names: tuple[str | None, ...]
    source_codes: tuple[str | None, ...]

    @property
    def n_rows(self) -> int:
        return len(self.countries)

    @property
    def feature_ids(self) -> tuple[str, ...]:
        return tuple(f.id for f in self.features)

    @property
    def feature_groups(self) -> tuple[str, ...]:
        return tuple(f.group for f in self.features)


@dataclass(frozen=True, slots=True)
class ScalerState:
    """Fitted training-only feature gate, median imputation, scale, and block weights."""

    keep: BoolArray
    feature_coverage: FloatArray
    medians: FloatArray
    means: FloatArray
    scales: FloatArray
    weights: FloatArray
    group_counts: dict[str, int]


@dataclass(frozen=True, slots=True)
class ProjectionDiagnostics:
    """Sampling diagnostics measuring projection fidelity against full space."""

    trustworthiness: float | None
    neighbor_overlap: float | None
    sample_size: int
    neighbors: int


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    """One reliability bin comparing predicted probabilities against observed rate."""

    lower: float
    upper: float
    n: int
    mean_prediction: float
    event_rate: float


@dataclass(frozen=True, slots=True)
class ModelMetrics:
    """Held-out probability and ranking metrics for one model variant."""

    model: ForecastModelKind
    label: str
    n: int
    events: int
    brier: float
    average_precision: float | None
    roc_auc: float | None
    calibration: tuple[CalibrationBin, ...]


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Strictly chronological evaluation summary across expanding cutoffs."""

    target: str
    horizon: int
    n_origins: int
    n_events: int
    metrics: tuple[ModelMetrics, ...]
    split_cutoffs: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class TrajectoryFan:
    """Ceteris paribus multi-step forward distribution on the state manifold."""

    country: str
    origin_year: int
    horizons: tuple[int, ...]
    median_path: FloatArray
    lower_50: FloatArray
    upper_50: FloatArray
    lower_90: FloatArray
    upper_90: FloatArray
    sample_paths: FloatArray
    divergence_width: float
    local_density: float
