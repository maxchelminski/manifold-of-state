"""Strictly pre-election (Jan-Oct / Q1-Q3) US macro, attitude, and media forecasting."""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.stats import t as student_t
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from manifold.sources import (
    BLS_API_URL,
    DEFAULT_SOURCES_DIR,
    UMICH_CSV_URL,
)
from manifold.types import Err, FloatArray, IntArray, Ok, Result

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ICA_DIR = ROOT / ".cache" / "ica"
DEFAULT_RESULTS_DIR = ROOT / ".cache" / "results"
MAX_PRE_ELECTION_MONTH = 10

FRBSF_NEWS_SENT_URL = "https://www.frbsf.org/wp-content/uploads/news_sentiment_data.xlsx"
BBD_DAILY_EPU_URL = "https://www.policyuncertainty.com/media/All_Daily_Policy_Data.csv"

PREELECTION_BLS_SERIES: dict[str, str] = {
    "LNS14000000": "unrate",
    "LNS13008275": "uempmean",
    "CUSR0000SA0": "cpi",
    "APU000074714": "gas_price",
    "LES1252881600": "real_weekly_earnings",
    "PRS85006093": "labor_productivity",
}

MONTH_NAME_TO_NUM: dict[str, int] = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

QUARTER_TO_MONTH: dict[str, int] = {"Q01": 3, "Q02": 6, "Q03": 9}

# Pre-specified White House fatigue: 1 if incumbent party held presidency >=2 terms / >=6 yrs.
TWO_TERM_FATIGUE: dict[int, float] = {
    1972: 0.0,
    1974: 1.0,
    1976: 1.0,
    1978: 0.0,
    1980: 0.0,
    1982: 0.0,
    1984: 0.0,
    1986: 1.0,
    1988: 1.0,
    1990: 1.0,
    1992: 1.0,
    1994: 0.0,
    1996: 0.0,
    1998: 1.0,
    2000: 1.0,
    2002: 0.0,
    2004: 0.0,
    2006: 1.0,
    2008: 1.0,
    2010: 0.0,
    2012: 0.0,
    2014: 1.0,
    2016: 1.0,
    2018: 0.0,
    2020: 0.0,
    2022: 0.0,
    2024: 0.0,
    2026: 0.0,
}

# Verified historical popular-vote vs Electoral College winner divergences.
POPULAR_EC_DIVERGENCE_YEARS: frozenset[int] = frozenset({2000, 2016})

TEST_YEARS: tuple[int, ...] = (2008, 2010, 2012, 2014, 2016, 2018, 2020, 2022, 2024)
EXTENDED_TEST_YEARS: tuple[int, ...] = (
    1996,
    1998,
    2000,
    2002,
    2004,
    2006,
    *TEST_YEARS,
)
RIDGE_ALPHA = 5.0
PERMUTATION_REPS = 1000
PERMUTATION_SEED = 42
ENSEMBLE_MEMBER_IDS: tuple[str, ...] = ("ch_attitude", "ch_material", "ch_news")
ENSEMBLE_EFFECTIVE_P = 3
MIN_TRAIN_ROWS = 5

_DATE_HEADER_RE = re.compile(
    r"(?:Release Date:\s*)?"
    r"(January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+\d{1,2},\s+\d{4}",
)
_TOKEN_RE = re.compile(r"[a-z]+")

INFLATION_TERMS: frozenset[str] = frozenset(
    {"inflation", "price", "prices", "cost", "costs", "energy", "elevated", "tighten", "tightening"}
)
SLACK_TERMS: frozenset[str] = frozenset(
    {
        "unemployment",
        "layoff",
        "layoffs",
        "recession",
        "weak",
        "weakening",
        "slack",
        "downturn",
        "slowing",
        "contraction",
    }
)
UNCERTAINTY_TERMS: frozenset[str] = frozenset(
    {
        "uncertain",
        "uncertainty",
        "risk",
        "risks",
        "concern",
        "concerns",
        "volatile",
        "volatility",
        "strain",
        "strains",
        "downside",
        "adverse",
        "headwinds",
    }
)
POSITIVE_TERMS: frozenset[str] = frozenset(
    {
        "growth",
        "recovery",
        "strong",
        "solid",
        "expanding",
        "expansion",
        "robust",
        "gains",
        "healthy",
        "resilient",
        "improving",
        "improved",
    }
)


@dataclass(frozen=True, slots=True)
class ChannelSpec:
    """Pre-specified orthogonal Ridge channel specification."""

    model_id: str
    label: str
    features: tuple[str, ...]
    family: str
    note: str = ""


CHANNEL_SPECS: tuple[ChannelSpec, ...] = (
    ChannelSpec(
        "ch_structural",
        "Structural (midterm + two-term fatigue)",
        ("is_midterm", "two_term_fatigue"),
        "structural",
    ),
    ChannelSpec(
        "ch_attitude",
        "Attitude (UMich Q3 + structural)",
        ("umcsent_q3", "is_midterm", "two_term_fatigue"),
        "attitude",
    ),
    ChannelSpec(
        "ch_material",
        "Material (CPI/gas YoY + duration gap + structural)",
        (
            "cpi_yoy_q3",
            "gas_yoy_q3",
            "duration_vs_headline_gap_q3",
            "is_midterm",
            "two_term_fatigue",
        ),
        "material",
    ),
    ChannelSpec(
        "ch_news",
        "Non-gov News (FRBSF sentiment + BBD EPU + structural)",
        ("news_sent_q3", "epu_q3", "is_midterm", "two_term_fatigue"),
        "nongov_text",
        note="Daily US newspaper indices filtered strictly <=Oct.",
    ),
)

CHANNEL_SPEC_MAP: dict[str, ChannelSpec] = {c.model_id: c for c in CHANNEL_SPECS}


@dataclass(frozen=True, slots=True)
class FeatureContribution:
    """One standardized Ridge feature contribution (beta_j * z_j) in margin pp."""

    feature: str
    raw_value: float
    z_score: float
    beta: float
    contribution_pp: float


@dataclass(frozen=True, slots=True)
class StudentTPrediction:
    """Continuous margin forecast with LOO Student-t uncertainty and intervals."""

    pred_margin: float
    sigma_loo: float
    df: int
    prob_lost: float
    pred_lost: int
    interval_50: tuple[float, float]
    interval_90: tuple[float, float]
    n_train: int
    intercept_pp: float
    contributions: tuple[FeatureContribution, ...]


@dataclass(frozen=True, slots=True)
class ElectionPredictionRow:
    """One strictly out-of-sample expanding-window election prediction."""

    year: int
    kind: str
    incumbent_party: str
    actual_lost: int
    pred_lost: int
    hit: bool
    prob_lost: float
    actual_margin: float
    pred_margin: float
    sigma_loo: float
    interval_50: tuple[float, float]
    interval_90: tuple[float, float]
    n_train: int


@dataclass(frozen=True, slots=True)
class PermutationGuard:
    """Permutation test against shuffled outcomes (explicit overfitting guard)."""

    n_permutations: int
    seed: int
    perm_p_accuracy: float
    perm_p_brier: float
    perm_p_margin_rmse: float


@dataclass(frozen=True, slots=True)
class ModelBenchmarkSummary:
    """Out-of-sample performance summary for one orthogonal channel or ensemble."""

    model_id: str
    label: str
    family: str
    features: tuple[str, ...]
    note: str
    n_eval: int
    hits: int
    accuracy: float
    brier: float
    roc_auc: float | None
    margin_rmse: float
    margin_spearman: float | None
    margin_spearman_p: float | None
    coverage_50: float
    coverage_90: float
    permutation: PermutationGuard
    predictions: tuple[ElectionPredictionRow, ...]


@dataclass(frozen=True, slots=True)
class ResidualDecompositionRow:
    """Root-cause residual decomposition for one historical evaluation cycle."""

    year: int
    kind: str
    incumbent_party: str
    actual_lost: int
    actual_margin: float
    popular_ec_divergence: bool
    ensemble_pred_margin: float
    ensemble_error_pp: float
    ensemble_prob_lost: float
    ensemble_hit: bool
    channel_pred_margins: dict[str, float]
    channel_errors_pp: dict[str, float]
    best_channel: str
    worst_channel: str
    note: str


@dataclass(frozen=True, slots=True)
class TextCorrelationStat:
    """Diagnostic correlation between a pre-election text signal and attitude/vote margin."""

    feature: str
    source: str
    date_granularity: str
    n_elections: int
    year_min: int
    year_max: int
    spearman_umcsent_q3: float | None
    p_umcsent_q3: float | None
    spearman_vote_margin: float | None
    p_vote_margin: float | None


@dataclass(frozen=True, slots=True)
class ChannelForecastCard:
    """Single-channel entry inside a live --as-of YYYY Forecast Card."""

    model_id: str
    label: str
    n_train: int
    pred_margin: float
    sigma_loo: float
    df: int
    prob_lost: float
    pred_lost: int
    interval_50: tuple[float, float]
    interval_90: tuple[float, float]
    intercept_pp: float
    contributions: tuple[FeatureContribution, ...]


@dataclass(frozen=True, slots=True)
class ForecastCard:
    """Structured strictly pre-election Forecast Card for any target cycle YYYY."""

    as_of_year: int
    kind: str
    is_historical: bool
    actual_lost: int | None
    actual_margin: float | None
    popular_ec_divergence: bool
    ensemble_pred_margin: float
    ensemble_sigma_loo: float
    ensemble_df: int
    ensemble_prob_lost: float
    ensemble_pred_lost: int
    ensemble_interval_50: tuple[float, float]
    ensemble_interval_90: tuple[float, float]
    ensemble_members: tuple[str, ...]
    channels: tuple[ChannelForecastCard, ...]


def _download_bytes(url: str, timeout: int = 45) -> bytes:
    """Download URL bytes via urllib, falling back to curl on transient OS errors."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return bytes(resp.read())
    except OSError:
        proc = subprocess.run(
            ["curl.exe", "-fsSL", "--max-time", str(timeout), "-A", "Mozilla/5.0", url],
            capture_output=True,
            check=True,
        )
        return proc.stdout


def _parse_month_num(raw_value: object) -> int | None:
    return MONTH_NAME_TO_NUM.get(str(raw_value).strip().lower())


def _fetch_umich_monthly() -> pd.DataFrame:
    raw = _download_bytes(UMICH_CSV_URL, timeout=30)
    frame = pd.read_csv(io.BytesIO(raw))
    frame["year"] = pd.to_numeric(frame["YYYY"], errors="coerce")
    frame["month"] = frame["Month"].map(_parse_month_num)
    frame["umcsent"] = pd.to_numeric(frame["ICS_ALL"], errors="coerce")
    clean = frame.dropna(subset=["year", "month", "umcsent"]).copy()
    clean["year"] = clean["year"].astype(int)
    clean["month"] = clean["month"].astype(int)
    strict = clean.loc[(clean["year"] >= 1970) & (clean["month"] <= MAX_PRE_ELECTION_MONTH)]
    grouped = cast(
        pd.DataFrame,
        strict.groupby(["year", "month"], as_index=False)["umcsent"].mean(),
    )
    return grouped.sort_values(["year", "month"]).reset_index(drop=True)


def _parse_bls_period_to_month(period: str) -> int | None:
    code = period.strip().upper()
    if code.startswith("M") and len(code) == 3 and code[1:].isdigit():
        month = int(code[1:])
        return month if 1 <= month <= MAX_PRE_ELECTION_MONTH else None
    return QUARTER_TO_MONTH.get(code)


def _post_bls_chunk(start_year: int, end_year: int) -> list[dict[str, object]]:
    body = json.dumps(
        {
            "seriesid": list(PREELECTION_BLS_SERIES.keys()),
            "startyear": str(start_year),
            "endyear": str(end_year),
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        BLS_API_URL,
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = cast(dict[str, object], json.loads(resp.read().decode("utf-8")))
    results = cast(dict[str, object], payload.get("Results", {}))
    series_list = cast(list[dict[str, object]], results.get("series", []))
    rows: list[dict[str, object]] = []
    for series in series_list:
        col = PREELECTION_BLS_SERIES.get(str(series.get("seriesID", "")))
        if col is None:
            continue
        for pt in cast(list[dict[str, object]], series.get("data", [])):
            month = _parse_bls_period_to_month(str(pt.get("period", "")))
            if month is None:
                continue
            try:
                fval = float(str(pt.get("value", "nan")))
            except ValueError:
                continue
            if np.isfinite(fval):
                rows.append({"year": int(str(pt["year"])), "month": month, "col": col, "val": fval})
    return rows


def _fetch_bls_monthly() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for start in range(1970, 2027, 10):
        rows.extend(_post_bls_chunk(start, min(start + 9, 2026)))
    if not rows:
        return pd.DataFrame({"year": pd.Series(dtype=np.int64), "month": pd.Series(dtype=np.int64)})
    long_df = pd.DataFrame(rows)
    piv = (
        long_df.pivot_table(index=["year", "month"], columns="col", values="val", aggfunc="mean")
        .reset_index()
        .rename_axis(None, axis=1)
    )
    piv["year"] = piv["year"].astype(int)
    piv["month"] = piv["month"].astype(int)
    return piv.sort_values(["year", "month"]).reset_index(drop=True)


def _fetch_frbsf_news_monthly() -> pd.DataFrame:
    raw = _download_bytes(FRBSF_NEWS_SENT_URL, timeout=30)
    frame = pd.read_excel(io.BytesIO(raw), sheet_name="Data")
    dates = pd.to_datetime(frame["date"], errors="coerce")
    vals = pd.to_numeric(frame["News Sentiment"], errors="coerce")
    clean = pd.DataFrame(
        {"year": dates.dt.year, "month": dates.dt.month, "news_sentiment": vals}
    ).dropna()
    clean["year"] = clean["year"].astype(int)
    clean["month"] = clean["month"].astype(int)
    strict = clean.loc[(clean["year"] >= 1980) & (clean["month"] <= MAX_PRE_ELECTION_MONTH)]
    grouped = cast(
        pd.DataFrame,
        strict.groupby(["year", "month"], as_index=False)["news_sentiment"].mean(),
    )
    return grouped.sort_values(["year", "month"]).reset_index(drop=True)


def _fetch_bbd_epu_monthly() -> pd.DataFrame:
    raw = _download_bytes(BBD_DAILY_EPU_URL, timeout=30)
    frame = pd.read_csv(io.BytesIO(raw))
    clean = pd.DataFrame(
        {
            "year": pd.to_numeric(frame["year"], errors="coerce"),
            "month": pd.to_numeric(frame["month"], errors="coerce"),
            "epu_daily_mean": pd.to_numeric(frame["daily_policy_index"], errors="coerce"),
        }
    ).dropna()
    clean["year"] = clean["year"].astype(int)
    clean["month"] = clean["month"].astype(int)
    strict = clean.loc[(clean["year"] >= 1985) & (clean["month"] <= MAX_PRE_ELECTION_MONTH)]
    grouped = cast(
        pd.DataFrame,
        strict.groupby(["year", "month"], as_index=False)["epu_daily_mean"].mean(),
    )
    return grouped.sort_values(["year", "month"]).reset_index(drop=True)


def fetch_preelection_monthly(
    cache_dir: Path = DEFAULT_SOURCES_DIR,
    *,
    force: bool = False,
) -> Result[pd.DataFrame]:
    """Fetch and cache strictly Jan-Oct monthly US macro, attitude, and newspaper data."""
    out = cache_dir / "us_preelection_monthly.parquet"
    if out.exists() and not force:
        cached = pd.read_parquet(out)
        if int(cached["month"].max()) > MAX_PRE_ELECTION_MONTH:
            return Err("Cached monthly panel contains month > 10.", "fetch_preelection_monthly")
        return Ok(cached)
    try:
        umich = _fetch_umich_monthly()
        bls = _fetch_bls_monthly()
        frbsf = _fetch_frbsf_news_monthly()
        epu = _fetch_bbd_epu_monthly()
        merged = umich.merge(bls, on=["year", "month"], how="outer")
        merged = merged.merge(frbsf, on=["year", "month"], how="outer")
        merged = merged.merge(epu, on=["year", "month"], how="outer")
        merged = merged.loc[merged["month"] <= MAX_PRE_ELECTION_MONTH]
        merged = merged.sort_values(["year", "month"]).reset_index(drop=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(out, index=False)
        return Ok(merged)
    except (
        OSError,
        subprocess.SubprocessError,
        ValueError,
        KeyError,
        json.JSONDecodeError,
    ) as exc:
        return Err(str(exc), "fetch_preelection_monthly")


def strip_post_october_fomc(text: str) -> tuple[str, int]:
    """Strip any embedded FOMC statement blocks dated November or December."""
    matches = list(_DATE_HEADER_RE.finditer(text))
    if not matches:
        return text, 0
    kept_parts: list[str] = []
    if matches[0].start() > 0:
        kept_parts.append(text[: matches[0].start()])
    stripped = 0
    for idx, match in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        month_num = _parse_month_num(match.group(1))
        if month_num is not None and month_num > MAX_PRE_ELECTION_MONTH:
            stripped += 1
            continue
        kept_parts.append(text[match.start() : end])
    return "".join(kept_parts), stripped


def score_fed_text_tone(text: str) -> dict[str, float]:
    """Compute normalized per-1,000-token Fed lexical tone indices (zero tuned weights)."""
    tokens = _TOKEN_RE.findall(text.lower())
    scale = 1000.0 / float(max(len(tokens), 1))
    infl = sum(1 for tok in tokens if tok in INFLATION_TERMS) * scale
    slack = sum(1 for tok in tokens if tok in SLACK_TERMS) * scale
    uncert = sum(1 for tok in tokens if tok in UNCERTAINTY_TERMS) * scale
    pos = sum(1 for tok in tokens if tok in POSITIVE_TERMS) * scale
    return {
        "fed_inflation_rate": infl,
        "fed_slack_rate": slack,
        "fed_uncertainty_rate": uncert,
        "fed_positive_rate": pos,
        "fed_net_tone": pos - (slack + uncert),
        "fed_n_tokens": float(len(tokens)),
    }


def _build_fed_annual_tone(sources_dir: Path) -> pd.DataFrame:
    path = sources_dir / "nongov_political.parquet"
    if not path.exists():
        return pd.DataFrame({"year": pd.Series(dtype=np.int64)})
    frame = pd.read_parquet(path)
    usa = frame.loc[frame["iso3"] == "USA"].sort_values("year")
    rows: list[dict[str, float | int]] = []
    for _, row in usa.iterrows():
        cleaned, n_stripped = strip_post_october_fomc(str(row["text"]))
        rows.append(
            {
                "year": int(row["year"]),
                "fed_nov_dec_stripped": n_stripped,
                **score_fed_text_tone(cleaned),
            }
        )
    return pd.DataFrame(rows).sort_values("year").reset_index(drop=True)


def _expanding_percentile_rank(series: pd.Series) -> pd.Series:
    values = series.to_numpy(dtype=np.float64)
    out = np.full(len(values), np.nan, dtype=np.float64)
    for idx in range(len(values)):
        cur = values[idx]
        if not np.isfinite(cur):
            continue
        hist = values[: idx + 1]
        finite_hist = hist[np.isfinite(hist)]
        if len(finite_hist) >= 3:
            out[idx] = float(np.mean(finite_hist <= cur))
    return pd.Series(out, index=series.index)


def _window_mean(monthly: pd.DataFrame, col: str, min_m: int, max_m: int) -> pd.Series:
    if col not in monthly.columns:
        return pd.Series(dtype=np.float64)
    sub = monthly.loc[(monthly["month"] >= min_m) & (monthly["month"] <= max_m)]
    return cast(pd.Series, sub.groupby("year")[col].mean())


def _aggregate_pre_election_annual(monthly: pd.DataFrame) -> pd.DataFrame:
    if int(monthly["month"].max()) > MAX_PRE_ELECTION_MONTH:
        raise ValueError("Refusing to aggregate monthly data containing month > 10.")
    years = sorted(int(y) for y in monthly["year"].dropna().unique())
    df = pd.DataFrame({"year": years}).set_index("year")
    df["umcsent_q3"] = _window_mean(monthly, "umcsent", 7, 10)
    df["umcsent_pre"] = _window_mean(monthly, "umcsent", 4, 10)
    df["unrate_q3"] = _window_mean(monthly, "unrate", 7, 10)
    df["uempmean_q3"] = _window_mean(monthly, "uempmean", 7, 10)
    df["cpi_q3"] = _window_mean(monthly, "cpi", 7, 10)
    df["gas_price_q3"] = _window_mean(monthly, "gas_price", 7, 10)
    df["real_weekly_earnings_q3"] = _window_mean(monthly, "real_weekly_earnings", 7, 10)
    df["labor_productivity_q3"] = _window_mean(monthly, "labor_productivity", 7, 10)
    df["news_sent_q3"] = _window_mean(monthly, "news_sentiment", 7, 10)
    df["news_sent_pre"] = _window_mean(monthly, "news_sentiment", 1, 10)
    df["epu_q3"] = _window_mean(monthly, "epu_daily_mean", 7, 10)
    df["epu_pre"] = _window_mean(monthly, "epu_daily_mean", 1, 10)
    return _add_derived_preelection_features(df.reset_index())


def _add_derived_preelection_features(annual: pd.DataFrame) -> pd.DataFrame:
    df = annual.sort_values("year").reset_index(drop=True).copy()
    df["umcsent_yoy_q3"] = df["umcsent_q3"].diff()
    df["umcsent_pct_q3"] = _expanding_percentile_rank(cast(pd.Series, df["umcsent_q3"]))
    df["cpi_yoy_q3"] = df["cpi_q3"].pct_change(fill_method=None) * 100.0
    df["gas_yoy_q3"] = df["gas_price_q3"].pct_change(fill_method=None) * 100.0
    df["news_sent_yoy_q3"] = df["news_sent_q3"].diff()
    df["epu_yoy_q3"] = df["epu_q3"].pct_change(fill_method=None) * 100.0
    u_mean = df["unrate_q3"].expanding(min_periods=3).mean()
    u_std = df["unrate_q3"].expanding(min_periods=3).std().replace(0.0, np.nan)
    d_mean = df["uempmean_q3"].expanding(min_periods=3).mean()
    d_std = df["uempmean_q3"].expanding(min_periods=3).std().replace(0.0, np.nan)
    df["duration_vs_headline_gap_q3"] = ((df["uempmean_q3"] - d_mean) / d_std) - (
        (df["unrate_q3"] - u_mean) / u_std
    )
    return df


def build_preelection_election_panel(
    monthly: pd.DataFrame,
    elections: pd.DataFrame,
    cache_dir: Path = DEFAULT_SOURCES_DIR,
) -> pd.DataFrame:
    """Build annual pre-election panel (1970-2026) with structural fatigue and Fed tone."""
    annual = _aggregate_pre_election_annual(monthly)
    fed = _build_fed_annual_tone(cache_dir)
    if not fed.empty:
        annual = annual.merge(fed, on="year", how="left")
    panel = annual.merge(elections, on="year", how="left")
    is_mid_known = panel["kind"].eq("midterm").to_numpy(dtype=np.float64)
    is_mid_year = ((panel["year"].to_numpy(dtype=np.int64) % 4) == 2).astype(np.float64)
    has_kind = panel["kind"].notna().to_numpy(dtype=bool)
    panel["is_midterm"] = np.where(has_kind, is_mid_known, is_mid_year)
    panel["two_term_fatigue"] = np.array(
        [TWO_TERM_FATIGUE.get(int(y), np.nan) for y in panel["year"].to_numpy(dtype=np.int64)],
        dtype=np.float64,
    )
    return panel.sort_values("year").reset_index(drop=True)


def _safe_spearman(x: FloatArray, y: FloatArray) -> tuple[float | None, float | None]:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 5:
        return None, None
    res = spearmanr(x[mask], y[mask])
    rho = float(getattr(res, "statistic", float("nan")))
    pval = float(getattr(res, "pvalue", float("nan")))
    return (rho if np.isfinite(rho) else None), (pval if np.isfinite(pval) else None)


def _student_t_summary(
    pred_margin: float,
    sigma_loo: float,
    df: int,
) -> tuple[float, tuple[float, float], tuple[float, float]]:
    safe_sigma = max(sigma_loo, 1e-6)
    prob_lost = float(student_t.cdf(0.0, df=df, loc=pred_margin, scale=safe_sigma))
    lo50 = float(student_t.ppf(0.25, df=df, loc=pred_margin, scale=safe_sigma))
    hi50 = float(student_t.ppf(0.75, df=df, loc=pred_margin, scale=safe_sigma))
    lo90 = float(student_t.ppf(0.05, df=df, loc=pred_margin, scale=safe_sigma))
    hi90 = float(student_t.ppf(0.95, df=df, loc=pred_margin, scale=safe_sigma))
    return prob_lost, (lo50, hi50), (lo90, hi90)


def _loo_ridge_residuals(train_x: FloatArray, train_y: FloatArray) -> FloatArray:
    n = len(train_y)
    residuals = np.zeros(n, dtype=np.float64)
    for idx in range(n):
        mask = np.ones(n, dtype=bool)
        mask[idx] = False
        pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=RIDGE_ALPHA))])
        pipe.fit(train_x[mask], train_y[mask])
        pred = float(pipe.predict(train_x[idx : idx + 1])[0])
        residuals[idx] = float(train_y[idx]) - pred
    return residuals


def fit_ridge_student_t(
    train_x: FloatArray,
    train_y: FloatArray,
    test_x: FloatArray,
    features: tuple[str, ...],
) -> StudentTPrediction:
    """Fit Ridge strictly on training rows with exact LOO Student-t predictive interval."""
    n_train, n_feat = train_x.shape
    scaler = StandardScaler()
    z_train = cast(FloatArray, scaler.fit_transform(train_x))
    z_test = cast(FloatArray, scaler.transform(test_x))
    ridge = Ridge(alpha=RIDGE_ALPHA)
    ridge.fit(z_train, train_y)
    intercept = float(ridge.intercept_)
    coefs = np.asarray(ridge.coef_, dtype=np.float64)
    pred_margin = float(intercept + float(np.dot(coefs, z_test[0])))
    residuals = _loo_ridge_residuals(train_x, train_y)
    sigma_loo = float(np.sqrt(np.sum(residuals**2) / float(max(1, n_train - 1))))
    df = max(2, n_train - n_feat - 1)
    prob_lost, i50, i90 = _student_t_summary(pred_margin, sigma_loo, df)
    contribs = tuple(
        FeatureContribution(
            feature=feat,
            raw_value=float(test_x[0, j]),
            z_score=float(z_test[0, j]),
            beta=float(coefs[j]),
            contribution_pp=float(coefs[j] * z_test[0, j]),
        )
        for j, feat in enumerate(features)
    )
    return StudentTPrediction(
        pred_margin=pred_margin,
        sigma_loo=sigma_loo,
        df=df,
        prob_lost=prob_lost,
        pred_lost=int(prob_lost >= 0.5),
        interval_50=i50,
        interval_90=i90,
        n_train=n_train,
        intercept_pp=intercept,
        contributions=contribs,
    )


def _predict_channel_as_of(
    spec: ChannelSpec,
    panel: pd.DataFrame,
    as_of_year: int,
) -> StudentTPrediction | None:
    feats = list(spec.features)
    test_df = panel.loc[panel["year"] == as_of_year].dropna(subset=feats)
    train_df = (
        panel.loc[panel["year"] < as_of_year]
        .dropna(subset=["incumbent_vote_margin", *feats])
        .sort_values("year")
    )
    if test_df.empty or len(train_df) < MIN_TRAIN_ROWS:
        return None
    return fit_ridge_student_t(
        train_df[feats].to_numpy(dtype=np.float64),
        train_df["incumbent_vote_margin"].to_numpy(dtype=np.float64),
        test_df[feats].to_numpy(dtype=np.float64),
        spec.features,
    )


def _channel_loo_map(
    spec: ChannelSpec,
    train_panel: pd.DataFrame,
) -> dict[int, float]:
    feats = list(spec.features)
    sub = train_panel.dropna(subset=["incumbent_vote_margin", *feats]).sort_values("year")
    if len(sub) < MIN_TRAIN_ROWS + 1:
        return {}
    x_mat = sub[feats].to_numpy(dtype=np.float64)
    y_vec = sub["incumbent_vote_margin"].to_numpy(dtype=np.float64)
    years = sub["year"].to_numpy(dtype=np.int64)
    residuals = _loo_ridge_residuals(x_mat, y_vec)
    return {int(years[i]): float(y_vec[i] - residuals[i]) for i in range(len(years))}


def _ensemble_sigma_and_df(panel: pd.DataFrame, as_of_year: int) -> tuple[float, int, int]:
    train_panel = panel.loc[(panel["year"] < as_of_year) & panel["incumbent_vote_margin"].notna()]
    actual_map: dict[int, float] = {
        int(row["year"]): float(row["incumbent_vote_margin"]) for _, row in train_panel.iterrows()
    }
    member_loo: list[dict[int, float]] = [
        _channel_loo_map(CHANNEL_SPEC_MAP[mid], train_panel) for mid in ENSEMBLE_MEMBER_IDS
    ]
    sq_errs: list[float] = []
    for yr, actual in actual_map.items():
        preds = [m[yr] for m in member_loo if yr in m]
        if preds:
            sq_errs.append((actual - float(np.mean(preds))) ** 2)
    n_loo = len(sq_errs)
    sigma = float(np.sqrt(np.sum(sq_errs) / float(max(1, n_loo - 1)))) if n_loo else 5.0
    df = max(2, n_loo - ENSEMBLE_EFFECTIVE_P - 1)
    return sigma, df, n_loo


def build_forecast_card(panel: pd.DataFrame, as_of_year: int) -> ForecastCard | None:
    """Build strictly pre-election Forecast Card trained only on years < as_of_year."""
    target_rows = panel.loc[panel["year"] == as_of_year]
    if target_rows.empty:
        return None
    row = target_rows.iloc[0]
    channels: list[ChannelForecastCard] = []
    member_margins: list[float] = []
    member_ids: list[str] = []
    for spec in CHANNEL_SPECS:
        pred = _predict_channel_as_of(spec, panel, as_of_year)
        if pred is None:
            continue
        channels.append(
            ChannelForecastCard(
                model_id=spec.model_id,
                label=spec.label,
                n_train=pred.n_train,
                pred_margin=pred.pred_margin,
                sigma_loo=pred.sigma_loo,
                df=pred.df,
                prob_lost=pred.prob_lost,
                pred_lost=pred.pred_lost,
                interval_50=pred.interval_50,
                interval_90=pred.interval_90,
                intercept_pp=pred.intercept_pp,
                contributions=pred.contributions,
            )
        )
        if spec.model_id in ENSEMBLE_MEMBER_IDS:
            member_margins.append(pred.pred_margin)
            member_ids.append(spec.model_id)
    if not member_margins:
        return None
    ens_margin = float(np.mean(member_margins))
    ens_sigma, ens_df, _ = _ensemble_sigma_and_df(panel, as_of_year)
    ens_prob, i50, i90 = _student_t_summary(ens_margin, ens_sigma, ens_df)
    has_actual = bool(pd.notna(row.get("incumbent_vote_margin")))
    kind = str(row["kind"]) if pd.notna(row.get("kind")) else (
        "midterm" if (as_of_year % 4 == 2) else "presidential"
    )
    return ForecastCard(
        as_of_year=as_of_year,
        kind=kind,
        is_historical=has_actual,
        actual_lost=int(row["incumbent_lost"]) if has_actual else None,
        actual_margin=float(row["incumbent_vote_margin"]) if has_actual else None,
        popular_ec_divergence=as_of_year in POPULAR_EC_DIVERGENCE_YEARS,
        ensemble_pred_margin=ens_margin,
        ensemble_sigma_loo=ens_sigma,
        ensemble_df=ens_df,
        ensemble_prob_lost=ens_prob,
        ensemble_pred_lost=int(ens_prob >= 0.5),
        ensemble_interval_50=i50,
        ensemble_interval_90=i90,
        ensemble_members=tuple(member_ids),
        channels=tuple(channels),
    )


def _permutation_guard(
    y_true: IntArray,
    probs: FloatArray,
    margins_true: FloatArray,
    margins_pred: FloatArray,
    *,
    n_perm: int,
    seed: int,
) -> PermutationGuard:
    rng = np.random.default_rng(seed)
    pred_bin = (probs >= 0.5).astype(np.int64)
    obs_acc = float(np.mean(pred_bin == y_true))
    obs_brier = float(brier_score_loss(y_true, probs))
    obs_rmse = float(np.sqrt(np.mean((margins_true - margins_pred) ** 2)))
    acc_hits = 0
    brier_hits = 0
    rmse_hits = 0
    for _ in range(n_perm):
        py = rng.permutation(y_true)
        pm = rng.permutation(margins_true)
        if float(np.mean(pred_bin == py)) >= obs_acc - 1e-12:
            acc_hits += 1
        if float(brier_score_loss(py, probs)) <= obs_brier + 1e-12:
            brier_hits += 1
        if float(np.sqrt(np.mean((pm - margins_pred) ** 2))) <= obs_rmse + 1e-12:
            rmse_hits += 1
    denom = float(n_perm + 1)
    return PermutationGuard(
        n_permutations=n_perm,
        seed=seed,
        perm_p_accuracy=float((1 + acc_hits) / denom),
        perm_p_brier=float((1 + brier_hits) / denom),
        perm_p_margin_rmse=float((1 + rmse_hits) / denom),
    )


def _summarize_predictions(
    model_id: str,
    label: str,
    family: str,
    features: tuple[str, ...],
    note: str,
    preds: tuple[ElectionPredictionRow, ...],
    *,
    n_perm: int,
    seed: int,
) -> ModelBenchmarkSummary:
    y_true = np.array([p.actual_lost for p in preds], dtype=np.int64)
    probs = np.array([p.prob_lost for p in preds], dtype=np.float64)
    m_true = np.array([p.actual_margin for p in preds], dtype=np.float64)
    m_pred = np.array([p.pred_margin for p in preds], dtype=np.float64)
    auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) == 2 else None
    rho, rho_p = _safe_spearman(m_true, m_pred)
    hits = sum(1 for p in preds if p.hit)
    cov50 = float(np.mean([p.interval_50[0] <= p.actual_margin <= p.interval_50[1] for p in preds]))
    cov90 = float(np.mean([p.interval_90[0] <= p.actual_margin <= p.interval_90[1] for p in preds]))
    return ModelBenchmarkSummary(
        model_id=model_id,
        label=label,
        family=family,
        features=features,
        note=note,
        n_eval=len(preds),
        hits=hits,
        accuracy=float(hits / len(preds)),
        brier=float(brier_score_loss(y_true, probs)),
        roc_auc=auc,
        margin_rmse=float(np.sqrt(np.mean((m_true - m_pred) ** 2))),
        margin_spearman=rho,
        margin_spearman_p=rho_p,
        coverage_50=cov50,
        coverage_90=cov90,
        permutation=_permutation_guard(y_true, probs, m_true, m_pred, n_perm=n_perm, seed=seed),
        predictions=preds,
    )


def _pred_row_from_card(
    year: int,
    party: str,
    kind: str,
    actual_lost: int,
    actual_margin: float,
    pred_margin: float,
    prob_lost: float,
    sigma_loo: float,
    i50: tuple[float, float],
    i90: tuple[float, float],
    n_train: int,
) -> ElectionPredictionRow:
    pred_lost = int(prob_lost >= 0.5)
    return ElectionPredictionRow(
        year=year,
        kind=kind,
        incumbent_party=party,
        actual_lost=actual_lost,
        pred_lost=pred_lost,
        hit=(pred_lost == actual_lost),
        prob_lost=prob_lost,
        actual_margin=actual_margin,
        pred_margin=pred_margin,
        sigma_loo=sigma_loo,
        interval_50=i50,
        interval_90=i90,
        n_train=n_train,
    )


def run_expanding_benchmark(
    panel: pd.DataFrame,
    *,
    eval_years: tuple[int, ...] = TEST_YEARS,
    n_perm: int = PERMUTATION_REPS,
    seed: int = PERMUTATION_SEED,
) -> tuple[ModelBenchmarkSummary, ...]:
    """Run strictly expanding-window Student-t evaluation for all channels and ensemble."""
    by_model: dict[str, list[ElectionPredictionRow]] = {c.model_id: [] for c in CHANNEL_SPECS}
    by_model["unified_ensemble"] = []
    for yr in eval_years:
        target = panel.loc[(panel["year"] == yr) & panel["incumbent_vote_margin"].notna()]
        card = build_forecast_card(panel, yr)
        if target.empty or card is None:
            continue
        row = target.iloc[0]
        party = str(row["incumbent_party"])
        actual_lost = int(row["incumbent_lost"])
        actual_margin = float(row["incumbent_vote_margin"])
        for ch in card.channels:
            by_model[ch.model_id].append(
                _pred_row_from_card(
                    yr,
                    party,
                    card.kind,
                    actual_lost,
                    actual_margin,
                    ch.pred_margin,
                    ch.prob_lost,
                    ch.sigma_loo,
                    ch.interval_50,
                    ch.interval_90,
                    ch.n_train,
                )
            )
        ens_n = max(ch.n_train for ch in card.channels if ch.model_id in ENSEMBLE_MEMBER_IDS)
        by_model["unified_ensemble"].append(
            _pred_row_from_card(
                yr,
                party,
                card.kind,
                actual_lost,
                actual_margin,
                card.ensemble_pred_margin,
                card.ensemble_prob_lost,
                card.ensemble_sigma_loo,
                card.ensemble_interval_50,
                card.ensemble_interval_90,
                ens_n,
            )
        )
    return _finalize_summaries(by_model, n_perm=n_perm, seed=seed)


def _finalize_summaries(
    by_model: dict[str, list[ElectionPredictionRow]],
    *,
    n_perm: int,
    seed: int,
) -> tuple[ModelBenchmarkSummary, ...]:
    summaries: list[ModelBenchmarkSummary] = []
    for idx, spec in enumerate(CHANNEL_SPECS):
        preds = by_model[spec.model_id]
        if preds:
            summaries.append(
                _summarize_predictions(
                    spec.model_id,
                    spec.label,
                    spec.family,
                    spec.features,
                    spec.note,
                    tuple(preds),
                    n_perm=n_perm,
                    seed=seed + idx,
                )
            )
    ens_preds = by_model["unified_ensemble"]
    if ens_preds:
        summaries.append(
            _summarize_predictions(
                "unified_ensemble",
                "Unified Ensemble (equal-weight attitude + material + news)",
                "ensemble",
                ENSEMBLE_MEMBER_IDS,
                "Equal-weight mean of available orthogonal channels; LOO Student-t scale.",
                tuple(ens_preds),
                n_perm=n_perm,
                seed=seed + len(CHANNEL_SPECS),
            )
        )
    return tuple(summaries)


def _residual_note(year: int, actual_margin: float, error_pp: float, worst: str) -> str:
    if year in POPULAR_EC_DIVERGENCE_YEARS:
        return (
            f"Popular-vote vs Electoral College divergence ({actual_margin:+.2f} pp pop margin); "
            f"worst channel: {worst}."
        )
    if abs(error_pp) <= 2.5:
        return f"Tight calibration (|err| <= 2.5 pp); worst channel: {worst}."
    direction = "over-predicted incumbent" if error_pp < 0 else "under-predicted incumbent"
    return f"Ensemble {direction} by {abs(error_pp):.2f} pp; worst channel: {worst}."


def build_residual_decomposition(
    panel: pd.DataFrame,
    eval_years: tuple[int, ...] = TEST_YEARS,
) -> tuple[ResidualDecompositionRow, ...]:
    """Compute per-cycle root-cause residual decomposition across orthogonal channels."""
    rows: list[ResidualDecompositionRow] = []
    for yr in eval_years:
        card = build_forecast_card(panel, yr)
        target = panel.loc[(panel["year"] == yr) & panel["incumbent_vote_margin"].notna()]
        if card is None or target.empty:
            continue
        actual_margin = float(target.iloc[0]["incumbent_vote_margin"])
        actual_lost = int(target.iloc[0]["incumbent_lost"])
        ch_preds = {ch.model_id: ch.pred_margin for ch in card.channels}
        ch_errs = {mid: actual_margin - pm for mid, pm in ch_preds.items()}
        best_ch = min(ch_errs, key=lambda k: abs(ch_errs[k]))
        worst_ch = max(ch_errs, key=lambda k: abs(ch_errs[k]))
        ens_err = actual_margin - card.ensemble_pred_margin
        rows.append(
            ResidualDecompositionRow(
                year=yr,
                kind=card.kind,
                incumbent_party=str(target.iloc[0]["incumbent_party"]),
                actual_lost=actual_lost,
                actual_margin=actual_margin,
                popular_ec_divergence=yr in POPULAR_EC_DIVERGENCE_YEARS,
                ensemble_pred_margin=card.ensemble_pred_margin,
                ensemble_error_pp=ens_err,
                ensemble_prob_lost=card.ensemble_prob_lost,
                ensemble_hit=(card.ensemble_pred_lost == actual_lost),
                channel_pred_margins=ch_preds,
                channel_errors_pp=ch_errs,
                best_channel=best_ch,
                worst_channel=worst_ch,
                note=_residual_note(yr, actual_margin, ens_err, worst_ch),
            )
        )
    return tuple(rows)


def _load_sotu_ica_pc1(sotu_ica_path: Path) -> pd.DataFrame:
    if not sotu_ica_path.exists():
        return pd.DataFrame({"year": pd.Series(dtype=np.int64)})
    sotu = pd.read_parquet(sotu_ica_path)
    ica_cols = [c for c in sotu.columns if c.startswith("ica_")]
    if not ica_cols:
        return pd.DataFrame({"year": pd.Series(dtype=np.int64)})
    by_year = sotu.groupby("year")[ica_cols].mean().sort_index()
    matrix = by_year.to_numpy(dtype=np.float64)
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    pc1 = PCA(n_components=1, random_state=PERMUTATION_SEED).fit_transform(centered)[:, 0]
    return pd.DataFrame({"year": by_year.index.astype(int), "sotu_ica_pc1": pc1})


def compute_text_correlations(
    panel: pd.DataFrame,
    sotu_ica_path: Path = DEFAULT_ICA_DIR / "us_sotu_ica.parquet",
) -> tuple[TextCorrelationStat, ...]:
    """Compute Spearman correlations of pre-election text indices vs sentiment and vote margin."""
    elec = panel.loc[panel["incumbent_vote_margin"].notna()].copy()
    sotu = _load_sotu_ica_pc1(sotu_ica_path)
    if not sotu.empty:
        elec = elec.merge(sotu, on="year", how="left")
    specs: tuple[tuple[str, str, str], ...] = (
        (
            "fed_net_tone",
            "nongov_political.parquet (USA FOMC)",
            "annual_caveat_embedded_dates_le_oct",
        ),
        (
            "fed_inflation_rate",
            "nongov_political.parquet (USA FOMC)",
            "annual_caveat_embedded_dates_le_oct",
        ),
        (
            "fed_uncertainty_rate",
            "nongov_political.parquet (USA FOMC)",
            "annual_caveat_embedded_dates_le_oct",
        ),
        ("sotu_ica_pc1", "us_sotu_ica.parquet (Jan/Feb SOTU)", "strict_pre_election_jan_feb"),
        ("news_sent_q3", "FRBSF Daily News Sentiment (24 US papers)", "daily_filtered_jul_oct"),
        ("epu_q3", "Baker-Bloom-Davis Daily US EPU", "daily_filtered_jul_oct"),
    )
    out: list[TextCorrelationStat] = []
    for col, source, gran in specs:
        if col not in elec.columns:
            continue
        sub = elec.dropna(subset=[col])
        x = sub[col].to_numpy(dtype=np.float64)
        u = sub["umcsent_q3"].to_numpy(dtype=np.float64)
        v = sub["incumbent_vote_margin"].to_numpy(dtype=np.float64)
        rho_u, p_u = _safe_spearman(x, u)
        rho_v, p_v = _safe_spearman(x, v)
        out.append(
            TextCorrelationStat(
                feature=col,
                source=source,
                date_granularity=gran,
                n_elections=len(sub),
                year_min=int(sub["year"].min()) if not sub.empty else 0,
                year_max=int(sub["year"].max()) if not sub.empty else 0,
                spearman_umcsent_q3=rho_u,
                p_umcsent_q3=p_u,
                spearman_vote_margin=rho_v,
                p_vote_margin=p_v,
            )
        )
    return tuple(out)


def _summarize_2026_inputs(panel: pd.DataFrame) -> dict[str, float | None]:
    row = panel.loc[panel["year"] == 2026]
    if row.empty:
        return {}
    cols = (
        "umcsent_q3",
        "umcsent_pre",
        "umcsent_yoy_q3",
        "umcsent_pct_q3",
        "unrate_q3",
        "uempmean_q3",
        "cpi_yoy_q3",
        "gas_price_q3",
        "gas_yoy_q3",
        "duration_vs_headline_gap_q3",
        "fed_net_tone",
        "news_sent_q3",
        "news_sent_yoy_q3",
        "epu_q3",
        "epu_yoy_q3",
        "is_midterm",
        "two_term_fatigue",
    )
    out: dict[str, float | None] = {}
    for col in cols:
        if col not in row.columns:
            out[col] = None
            continue
        val = float(row.iloc[0][col])
        out[col] = val if np.isfinite(val) else None
    return out


def _base_rate_info(panel: pd.DataFrame, eval_years: tuple[int, ...]) -> dict[str, float | int]:
    sub = panel.loc[panel["year"].isin(eval_years) & panel["incumbent_lost"].notna()]
    n_loss = int(sub["incumbent_lost"].sum())
    n_total = len(sub)
    rate = float(n_loss / n_total) if n_total else 0.0
    brier = (
        float(np.mean((1.0 - sub["incumbent_lost"].to_numpy(dtype=np.float64)) ** 2))
        if n_total
        else 0.0
    )
    return {
        "n_eval": n_total,
        "n_incumbent_losses": n_loss,
        "n_incumbent_wins": n_total - n_loss,
        "loss_rate": rate,
        "always_loss_accuracy": rate,
        "always_loss_brier": brier,
    }


def format_forecast_card(card: ForecastCard) -> str:
    """Format a human-readable Forecast Card for CLI output."""
    outcome = "INCUMBENT LOSS" if card.ensemble_pred_lost == 1 else "INCUMBENT HOLD"
    lo50, hi50 = card.ensemble_interval_50
    lo90, hi90 = card.ensemble_interval_90
    lines = [
        f"=== US Pre-Election Forecast Card: --as-of {card.as_of_year} ({card.kind}) ===",
        (
            f"Cutoff: Jan-Oct {card.as_of_year} "
            f"(zero Nov/Dec leakage; trained on year < {card.as_of_year})"
        ),
        f"Ensemble ({', '.join(card.ensemble_members)}):",
        f"  Predicted vote margin : {card.ensemble_pred_margin:+.2f} pp",
        f"  50% predictive intv   : [{lo50:+.2f}, {hi50:+.2f}] pp",
        f"  90% predictive intv   : [{lo90:+.2f}, {hi90:+.2f}] pp",
        f"  P(margin < 0) [t={card.ensemble_df}] : {card.ensemble_prob_lost:.3f} -> {outcome}",
        f"  LOO residual sigma    : {card.ensemble_sigma_loo:.2f} pp",
    ]
    if card.is_historical and card.actual_margin is not None and card.actual_lost is not None:
        div = " [Popular/EC divergence]" if card.popular_ec_divergence else ""
        err = card.actual_margin - card.ensemble_pred_margin
        lines.append(
            f"  Actual outcome        : lost={card.actual_lost}, "
            f"margin={card.actual_margin:+.2f} pp (err={err:+.2f} pp){div}"
        )
    lines.append("\nOrthogonal Channel Breakdown (beta_j * z_j in vote-margin pp):")
    for ch in card.channels:
        lines.append(
            f"  [{ch.model_id}] n_train={ch.n_train} margin={ch.pred_margin:+.2f} pp "
            f"P(loss)={ch.prob_lost:.3f} 90%=[{ch.interval_90[0]:+.2f}, {ch.interval_90[1]:+.2f}] "
            f"(intercept={ch.intercept_pp:+.2f} pp)"
        )
        for fc in ch.contributions:
            lines.append(
                f"      {fc.feature:28s} raw={fc.raw_value:8.3f} z={fc.z_score:+6.2f} "
                f"beta={fc.beta:+6.2f} -> {fc.contribution_pp:+6.2f} pp"
            )
    return "\n".join(lines)


def run_us_preelection_pipeline(
    sources_dir: Path = DEFAULT_SOURCES_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    ica_dir: Path = DEFAULT_ICA_DIR,
    *,
    force_fetch: bool = False,
) -> Result[dict[str, object]]:
    """Run full strictly pre-election US forecasting pipeline and write JSON report."""
    monthly_res = fetch_preelection_monthly(sources_dir, force=force_fetch)
    if isinstance(monthly_res, Err):
        return monthly_res
    elections_path = sources_dir / "us_elections.parquet"
    if not elections_path.exists():
        return Err(f"Missing elections table: {elections_path}", "run_us_preelection_pipeline")
    elections = pd.read_parquet(elections_path)
    panel = build_preelection_election_panel(monthly_res.value, elections, sources_dir)
    text_corrs = compute_text_correlations(panel, ica_dir / "us_sotu_ica.parquet")
    bench_2008 = run_expanding_benchmark(panel, eval_years=TEST_YEARS)
    bench_1996 = run_expanding_benchmark(panel, eval_years=EXTENDED_TEST_YEARS)
    decomp_2008 = build_residual_decomposition(panel, eval_years=TEST_YEARS)
    card_2026 = build_forecast_card(panel, 2026)
    report: dict[str, object] = {
        "methodology": "ridge_margin_student_t_loo_orthogonal_channels",
        "leakage_guard": {
            "max_month_allowed": MAX_PRE_ELECTION_MONTH,
            "max_month_in_monthly_cache": int(monthly_res.value["month"].max()),
            "quarters_allowed": ["Q01", "Q02", "Q03"],
            "fed_date_granularity": "annual_caveat_embedded_dates_le_oct",
            "fed_nov_dec_blocks_stripped": int(panel["fed_nov_dec_stripped"].fillna(0).sum())
            if "fed_nov_dec_stripped" in panel.columns
            else 0,
            "news_text_sources": [
                "FRBSF Daily News Sentiment Index (24 major US newspapers, <=Oct)",
                "Baker-Bloom-Davis Daily US EPU (newspaper-based, <=Oct)",
            ],
        },
        "hyperparameters": {
            "ridge_alpha": RIDGE_ALPHA,
            "standard_scaler": "training_years_only_inside_exact_loo",
            "predictive_distribution": "student_t_from_loo_residuals",
            "ensemble_weights": "equal_weight_zero_free_parameters",
            "ensemble_members": list(ENSEMBLE_MEMBER_IDS),
            "permutation_reps": PERMUTATION_REPS,
            "permutation_seed": PERMUTATION_SEED,
        },
        "base_rate_2008_2024": _base_rate_info(panel, TEST_YEARS),
        "base_rate_1996_2024": _base_rate_info(panel, EXTENDED_TEST_YEARS),
        "text_correlations": [asdict(s) for s in text_corrs],
        "benchmark_2008_2024": [asdict(m) for m in bench_2008],
        "benchmark_1996_2024": [asdict(m) for m in bench_1996],
        "residual_decomposition_2008_2024": [asdict(r) for r in decomp_2008],
        "inputs_2026_pre_election": _summarize_2026_inputs(panel),
        "forecast_card_2026": asdict(card_2026) if card_2026 is not None else None,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "us_preelection_2008_2026.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return Ok(report)


def _load_panel_for_cli(sources_dir: Path = DEFAULT_SOURCES_DIR) -> Result[pd.DataFrame]:
    monthly_res = fetch_preelection_monthly(sources_dir)
    if isinstance(monthly_res, Err):
        return monthly_res
    elections_path = sources_dir / "us_elections.parquet"
    if not elections_path.exists():
        return Err(f"Missing elections table: {elections_path}", "cli")
    return Ok(
        build_preelection_election_panel(
            monthly_res.value,
            pd.read_parquet(elections_path),
            sources_dir,
        )
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint supporting full pipeline run or live --as-of YYYY Forecast Card."""
    parser = argparse.ArgumentParser(description="Strictly pre-election US forecasting pipeline.")
    parser.add_argument(
        "--as-of", type=int, default=None, help="Print Forecast Card for year YYYY."
    )
    parser.add_argument("--json", action="store_true", help="Emit --as-of Forecast Card as JSON.")
    args = parser.parse_args(argv)
    if args.as_of is not None:
        panel_res = _load_panel_for_cli()
        if isinstance(panel_res, Err):
            raise SystemExit(f"[{panel_res.stage}] {panel_res.message}")
        card = build_forecast_card(panel_res.value, int(args.as_of))
        if card is None:
            raise SystemExit(f"No pre-election Forecast Card available for year {args.as_of}.")
        print(json.dumps(asdict(card), indent=2) if args.json else format_forecast_card(card))
        return 0
    result = run_us_preelection_pipeline()
    if isinstance(result, Err):
        raise SystemExit(f"[{result.stage}] {result.message}")
    print("Wrote .cache/results/us_preelection_2008_2026.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
