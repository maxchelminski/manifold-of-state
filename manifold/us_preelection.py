"""Strictly pre-election (Jan-Oct / Q1-Q3) US macro, attitude, and media forecasting."""

from __future__ import annotations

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
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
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
LOGISTIC_C = 0.5
RIDGE_ALPHA = 5.0
PERMUTATION_REPS = 1000
PERMUTATION_SEED = 42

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
class ModelSpec:
    """Pre-specified low-DOF forecasting model specification."""

    model_id: str
    label: str
    features: tuple[str, ...]
    family: str
    note: str = ""


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec("model_a_structural", "Structural (midterm only)", ("is_midterm",), "baseline"),
    ModelSpec(
        "model_b_attitude",
        "UMich attitude + midterm",
        ("umcsent_q3", "umcsent_yoy_q3", "is_midterm"),
        "attitude",
    ),
    ModelSpec(
        "model_c_material",
        "Material gaps/inflation + midterm",
        ("cpi_yoy_q3", "gas_yoy_q3", "duration_vs_headline_gap_q3", "is_midterm"),
        "material",
    ),
    ModelSpec(
        "model_d_combined",
        "Attitude + material + midterm",
        (
            "umcsent_q3",
            "umcsent_yoy_q3",
            "cpi_yoy_q3",
            "gas_yoy_q3",
            "duration_vs_headline_gap_q3",
            "is_midterm",
        ),
        "combined",
    ),
    ModelSpec(
        "model_e_attitude_headline",
        "Attitude + headline macro + midterm",
        ("umcsent_q3", "umcsent_yoy_q3", "unrate_q3", "cpi_yoy_q3", "is_midterm"),
        "combined",
    ),
    ModelSpec(
        "model_f_plus_fed_tone",
        "Attitude + Fed tone + midterm",
        ("umcsent_q3", "umcsent_yoy_q3", "is_midterm", "fed_net_tone"),
        "institutional_text",
        note="Trained on Fed-covered cycles >=1996 (annual parquet schema; embedded <=Oct).",
    ),
    ModelSpec(
        "model_g_news_sentiment",
        "FRBSF newspaper sentiment + midterm",
        ("news_sent_q3", "news_sent_yoy_q3", "is_midterm"),
        "nongov_text",
        note="24 US newspapers, daily dates strictly <=Oct (1980-2026).",
    ),
    ModelSpec(
        "model_h_news_plus_epu",
        "FRBSF news sentiment + BBD EPU + midterm",
        ("news_sent_q3", "news_sent_yoy_q3", "epu_q3", "is_midterm"),
        "nongov_text",
        note="Non-gov US newspaper sentiment + EPU, strictly <=Oct (1985-2026).",
    ),
    ModelSpec(
        "model_i_attitude_plus_news",
        "Attitude + FRBSF news + BBD EPU + midterm",
        ("umcsent_q3", "umcsent_yoy_q3", "news_sent_q3", "epu_q3", "is_midterm"),
        "combined_nongov",
        note="Combines UMich attitude with daily non-gov newspaper indices (<=Oct).",
    ),
)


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
    """Out-of-sample performance summary for one pre-specified model."""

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
    permutation: PermutationGuard
    predictions: tuple[ElectionPredictionRow, ...]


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
class PreElectionForecast2026:
    """Strictly pre-election (Jan-Oct 2026) forecast from one fitted model."""

    model_id: str
    label: str
    n_train: int
    prob_incumbent_loss: float
    predicted_incumbent_lost: int
    predicted_vote_margin: float
    feature_values: dict[str, float]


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
    text = str(raw_value).strip().lower()
    return MONTH_NAME_TO_NUM.get(text)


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
    n_tok = max(len(tokens), 1)
    scale = 1000.0 / float(n_tok)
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
        scores = score_fed_text_tone(cleaned)
        rows.append(
            {
                "year": int(row["year"]),
                "fed_nov_dec_stripped": n_stripped,
                **scores,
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
    """Build annual pre-election panel (1970-2026) merged with election outcomes and Fed tone."""
    annual = _aggregate_pre_election_annual(monthly)
    fed = _build_fed_annual_tone(cache_dir)
    if not fed.empty:
        annual = annual.merge(fed, on="year", how="left")
    panel = annual.merge(elections, on="year", how="left")
    is_mid_known = panel["kind"].eq("midterm").to_numpy(dtype=np.float64)
    is_mid_year = ((panel["year"].to_numpy(dtype=np.int64) % 4) == 2).astype(np.float64)
    has_kind = panel["kind"].notna().to_numpy(dtype=bool)
    panel["is_midterm"] = np.where(has_kind, is_mid_known, is_mid_year)
    return panel.sort_values("year").reset_index(drop=True)


def _safe_spearman(x: FloatArray, y: FloatArray) -> tuple[float | None, float | None]:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 5:
        return None, None
    res = spearmanr(x[mask], y[mask])
    rho = float(getattr(res, "statistic", float("nan")))
    pval = float(getattr(res, "pvalue", float("nan")))
    return (rho if np.isfinite(rho) else None), (pval if np.isfinite(pval) else None)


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
        (
            "news_sent_q3",
            "FRBSF Daily News Sentiment (24 US papers)",
            "daily_filtered_jul_oct",
        ),
        (
            "epu_q3",
            "Baker-Bloom-Davis Daily US EPU",
            "daily_filtered_jul_oct",
        ),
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


def _fit_predict_pair(
    train_x: FloatArray,
    train_y: IntArray,
    train_margin: FloatArray,
    test_x: FloatArray,
) -> tuple[float, float]:
    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(C=LOGISTIC_C, max_iter=500, random_state=PERMUTATION_SEED)),
        ]
    )
    reg = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=RIDGE_ALPHA)),
        ]
    )
    clf.fit(train_x, train_y)
    reg.fit(train_x, train_margin)
    prob = float(clf.predict_proba(test_x)[0, 1])
    margin = float(reg.predict(test_x)[0])
    return prob, margin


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


def _evaluate_one_model(
    spec: ModelSpec,
    panel: pd.DataFrame,
    eval_years: tuple[int, ...],
    *,
    n_perm: int,
    seed: int,
) -> ModelBenchmarkSummary | None:
    feat_cols = list(spec.features)
    needed = ["incumbent_lost", "incumbent_vote_margin", *feat_cols]
    elec = panel.dropna(subset=needed).sort_values("year")
    preds: list[ElectionPredictionRow] = []
    for yr in eval_years:
        test_df = elec.loc[elec["year"] == yr]
        train_df = elec.loc[elec["year"] < yr]
        if test_df.empty or len(train_df) < 5:
            continue
        y_tr = train_df["incumbent_lost"].to_numpy(dtype=np.int64)
        if len(np.unique(y_tr)) < 2:
            continue
        prob, margin_hat = _fit_predict_pair(
            train_df[feat_cols].to_numpy(dtype=np.float64),
            y_tr,
            train_df["incumbent_vote_margin"].to_numpy(dtype=np.float64),
            test_df[feat_cols].to_numpy(dtype=np.float64),
        )
        row = test_df.iloc[0]
        actual = int(row["incumbent_lost"])
        pred_lost = int(prob >= 0.5)
        preds.append(
            ElectionPredictionRow(
                year=yr,
                kind=str(row["kind"]),
                incumbent_party=str(row["incumbent_party"]),
                actual_lost=actual,
                pred_lost=pred_lost,
                hit=(pred_lost == actual),
                prob_lost=prob,
                actual_margin=float(row["incumbent_vote_margin"]),
                pred_margin=margin_hat,
                n_train=len(train_df),
            )
        )
    if not preds:
        return None
    y_true = np.array([p.actual_lost for p in preds], dtype=np.int64)
    probs = np.array([p.prob_lost for p in preds], dtype=np.float64)
    m_true = np.array([p.actual_margin for p in preds], dtype=np.float64)
    m_pred = np.array([p.pred_margin for p in preds], dtype=np.float64)
    auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) == 2 else None
    rho, rho_p = _safe_spearman(m_true, m_pred)
    hits = sum(1 for p in preds if p.hit)
    return ModelBenchmarkSummary(
        model_id=spec.model_id,
        label=spec.label,
        family=spec.family,
        features=spec.features,
        note=spec.note,
        n_eval=len(preds),
        hits=hits,
        accuracy=float(hits / len(preds)),
        brier=float(brier_score_loss(y_true, probs)),
        roc_auc=auc,
        margin_rmse=float(np.sqrt(np.mean((m_true - m_pred) ** 2))),
        margin_spearman=rho,
        margin_spearman_p=rho_p,
        permutation=_permutation_guard(y_true, probs, m_true, m_pred, n_perm=n_perm, seed=seed),
        predictions=tuple(preds),
    )


def run_expanding_benchmark(
    panel: pd.DataFrame,
    *,
    eval_years: tuple[int, ...] = TEST_YEARS,
    n_perm: int = PERMUTATION_REPS,
    seed: int = PERMUTATION_SEED,
) -> tuple[ModelBenchmarkSummary, ...]:
    """Run strictly expanding-window out-of-sample evaluation across all pre-specified models."""
    results: list[ModelBenchmarkSummary] = []
    for idx, spec in enumerate(MODEL_SPECS):
        summary = _evaluate_one_model(spec, panel, eval_years, n_perm=n_perm, seed=seed + idx)
        if summary is not None:
            results.append(summary)
    return tuple(results)


def forecast_2026(panel: pd.DataFrame) -> tuple[PreElectionForecast2026, ...]:
    """Generate strictly pre-election (Jan-Oct 2026) forecasts trained on all elections <2026."""
    row_2026 = panel.loc[panel["year"] == 2026]
    if row_2026.empty:
        return ()
    forecasts: list[PreElectionForecast2026] = []
    for spec in MODEL_SPECS:
        feat_cols = list(spec.features)
        test_df = row_2026.dropna(subset=feat_cols)
        train_df = panel.loc[panel["year"] < 2026].dropna(
            subset=["incumbent_lost", "incumbent_vote_margin", *feat_cols]
        )
        if test_df.empty or len(train_df) < 5:
            continue
        y_tr = train_df["incumbent_lost"].to_numpy(dtype=np.int64)
        if len(np.unique(y_tr)) < 2:
            continue
        prob, margin_hat = _fit_predict_pair(
            train_df[feat_cols].to_numpy(dtype=np.float64),
            y_tr,
            train_df["incumbent_vote_margin"].to_numpy(dtype=np.float64),
            test_df[feat_cols].to_numpy(dtype=np.float64),
        )
        vals = {col: float(test_df.iloc[0][col]) for col in feat_cols}
        forecasts.append(
            PreElectionForecast2026(
                model_id=spec.model_id,
                label=spec.label,
                n_train=len(train_df),
                prob_incumbent_loss=prob,
                predicted_incumbent_lost=int(prob >= 0.5),
                predicted_vote_margin=margin_hat,
                feature_values=vals,
            )
        )
    return tuple(forecasts)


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
    return {
        "n_eval": n_total,
        "n_incumbent_losses": n_loss,
        "n_incumbent_wins": n_total - n_loss,
        "loss_rate": rate,
        "always_loss_accuracy": rate,
        "always_loss_brier": float(np.mean((1.0 - sub["incumbent_lost"].to_numpy(float)) ** 2))
        if n_total
        else 0.0,
    }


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
    fc_2026 = forecast_2026(panel)
    report: dict[str, object] = {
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
            "logistic_c": LOGISTIC_C,
            "ridge_alpha": RIDGE_ALPHA,
            "standard_scaler": "training_years_only",
            "permutation_reps": PERMUTATION_REPS,
            "permutation_seed": PERMUTATION_SEED,
        },
        "base_rate_2008_2024": _base_rate_info(panel, TEST_YEARS),
        "base_rate_1996_2024": _base_rate_info(panel, EXTENDED_TEST_YEARS),
        "text_correlations": [asdict(s) for s in text_corrs],
        "benchmark_2008_2024": [asdict(m) for m in bench_2008],
        "benchmark_1996_2024": [asdict(m) for m in bench_1996],
        "inputs_2026_pre_election": _summarize_2026_inputs(panel),
        "forecast_2026": [asdict(f) for f in fc_2026],
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "us_preelection_2008_2026.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return Ok(report)


if __name__ == "__main__":
    result = run_us_preelection_pipeline()
    if isinstance(result, Err):
        raise SystemExit(f"[{result.stage}] {result.message}")
    print("Wrote .cache/results/us_preelection_2008_2026.json")
