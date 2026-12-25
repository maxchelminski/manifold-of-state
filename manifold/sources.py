"""Multi-channel public data fetchers: World Bank WDI, BLS+UMich US, elections, and UNGD."""

from __future__ import annotations

import io
import json
import subprocess
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from manifold.types import Err, Ok, Result

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCES_DIR = ROOT / ".cache" / "sources"

WDI_INDICATORS: dict[str, str] = {
    "NY.GDP.PCAP.PP.KD": "gdp_pcap_ppp",
    "SI.POV.GINI": "gini",
    "FP.CPI.TOTL.ZG": "cpi_inflation",
    "SL.UEM.TOTL.ZS": "unemployment_rate",
    "SL.UEM.LTRM.ZS": "long_term_unemployment",
    "SL.TLF.CACT.ZS": "labor_force_part",
    "SP.DYN.LE00.IN": "life_expectancy",
    "SP.DYN.IMRT.IN": "infant_mortality",
}

BLS_SERIES: dict[str, str] = {
    "LNS13025703": "uemp27ov",
    "LNS13008275": "uempmean",
    "LNS14000000": "unrate",
    "LES1252881600": "real_weekly_earnings",
    "PRS85006093": "labor_productivity",
    "CUSR0000SA0": "cpi",
    "APU000074714": "gas_price",
}

UMICH_CSV_URL = "https://www.sca.isr.umich.edu/files/tbmics.csv"
BLS_API_URL = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
UNGDC_ZIP_URL = (
    "https://raw.githubusercontent.com/aflueckiger/ungdc/master/"
    "ungdc_dataset_cleaned_augmented.zip"
)


@dataclass(frozen=True, slots=True)
class ElectionOutcome:
    """Verified US presidential or midterm incumbent-party national outcome."""

    year: int
    kind: str
    incumbent_party: str
    incumbent_lost: int
    incumbent_vote_margin: float


# Source: MIT Election Lab / FEC / Cook Political Report historical national results.
US_ELECTION_OUTCOMES: tuple[ElectionOutcome, ...] = (
    ElectionOutcome(1972, "presidential", "R", 0, 23.15),
    ElectionOutcome(1974, "midterm", "R", 1, -17.00),
    ElectionOutcome(1976, "presidential", "R", 1, -2.06),
    ElectionOutcome(1978, "midterm", "D", 0, 8.70),
    ElectionOutcome(1980, "presidential", "D", 1, -9.74),
    ElectionOutcome(1982, "midterm", "R", 1, -11.90),
    ElectionOutcome(1984, "presidential", "R", 0, 18.21),
    ElectionOutcome(1986, "midterm", "R", 1, -9.70),
    ElectionOutcome(1988, "presidential", "R", 0, 7.72),
    ElectionOutcome(1990, "midterm", "R", 0, -7.20),
    ElectionOutcome(1992, "presidential", "R", 1, -5.56),
    ElectionOutcome(1994, "midterm", "D", 1, -6.80),
    ElectionOutcome(1996, "presidential", "D", 0, 8.51),
    ElectionOutcome(1998, "midterm", "D", 0, -1.10),
    ElectionOutcome(2000, "presidential", "D", 1, 0.51),
    ElectionOutcome(2002, "midterm", "R", 0, 4.70),
    ElectionOutcome(2004, "presidential", "R", 0, 2.46),
    ElectionOutcome(2006, "midterm", "R", 1, -8.00),
    ElectionOutcome(2008, "presidential", "R", 1, -7.27),
    ElectionOutcome(2010, "midterm", "D", 1, -6.80),
    ElectionOutcome(2012, "presidential", "D", 0, 3.86),
    ElectionOutcome(2014, "midterm", "D", 1, -5.70),
    ElectionOutcome(2016, "presidential", "D", 1, 2.10),
    ElectionOutcome(2018, "midterm", "R", 1, -8.60),
    ElectionOutcome(2020, "presidential", "R", 1, -4.45),
    ElectionOutcome(2022, "midterm", "D", 1, -2.80),
    ElectionOutcome(2024, "presidential", "D", 1, -1.48),
)


def _http_get_bytes(url: str, timeout: int = 45) -> bytes:
    """Download URL bytes via urllib, falling back to curl on timeout."""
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


def _fetch_wdi_bulk_indicator(code: str, col_name: str) -> pd.DataFrame:
    """Download one World Bank WDI indicator via its fast bulk CSV ZIP endpoint."""
    url = f"https://api.worldbank.org/v2/en/indicator/{code}?downloadformat=csv"
    raw = _http_get_bytes(url, timeout=45)
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        data_files = [n for n in zf.namelist() if n.startswith("API_") and n.endswith(".csv")]
        if not data_files:
            raise ValueError(f"No data CSV inside World Bank ZIP for {code}")
        with zf.open(data_files[0]) as fh:
            wide = pd.read_csv(fh, skiprows=4)
    yr_cols = [c for c in wide.columns if str(c).isdigit() and 1970 <= int(str(c)) <= 2025]
    melted = wide.melt(
        id_vars=["Country Code"], value_vars=yr_cols, var_name="year", value_name=col_name
    )
    melted = melted.rename(columns={"Country Code": "iso3"}).dropna(subset=[col_name])
    melted["year"] = melted["year"].astype(int)
    melted[col_name] = pd.to_numeric(melted[col_name], errors="coerce")
    return melted.dropna(subset=[col_name]).reset_index(drop=True)


def fetch_worldbank(
    cache_dir: Path = DEFAULT_SOURCES_DIR,
    *,
    force: bool = False,
) -> Result[pd.DataFrame]:
    """Fetch and cache global World Bank WDI indicators (1970-2025) by ISO3-year."""
    out = cache_dir / "worldbank.parquet"
    if out.exists() and not force:
        return Ok(pd.read_parquet(out))
    try:
        merged: pd.DataFrame | None = None
        for code, col in WDI_INDICATORS.items():
            part = _fetch_wdi_bulk_indicator(code, col)
            if part.empty:
                continue
            merged = (
                part
                if merged is None
                else cast(pd.DataFrame, merged.merge(part, on=["iso3", "year"], how="outer"))
            )
        if merged is None or merged.empty:
            return Err("No World Bank data retrieved.", "fetch_worldbank")
        merged = merged.sort_values(["iso3", "year"]).reset_index(drop=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(out, index=False)
        return Ok(merged)
    except (OSError, subprocess.SubprocessError, zipfile.BadZipFile, ValueError, KeyError) as exc:
        return Err(str(exc), "fetch_worldbank")


def _compute_fred_derived_gaps(annual: pd.DataFrame) -> pd.DataFrame:
    """Compute headline-vs-duration unemployment gap, wage-vs-productivity gap, and YoY deltas."""
    df = pd.DataFrame(annual.sort_values("year").reset_index(drop=True).copy())
    if "cpi" in df.columns:
        df["cpi_yoy"] = df["cpi"].pct_change(fill_method=None) * 100.0
    if "gas_price" in df.columns:
        df["gas_yoy"] = df["gas_price"].pct_change(fill_method=None) * 100.0
    if "uempmean" in df.columns and "unrate" in df.columns:
        u_mean = df["unrate"].expanding(min_periods=3).mean()
        u_std = df["unrate"].expanding(min_periods=3).std().replace(0, np.nan)
        d_mean = df["uempmean"].expanding(min_periods=3).mean()
        d_std = df["uempmean"].expanding(min_periods=3).std().replace(0, np.nan)
        df["duration_vs_headline_gap"] = ((df["uempmean"] - d_mean) / d_std) - (
            (df["unrate"] - u_mean) / u_std
        )
    if "labor_productivity" in df.columns and "real_weekly_earnings" in df.columns:
        prod_base = float(df["labor_productivity"].dropna().iloc[0])
        wage_base = float(df["real_weekly_earnings"].dropna().iloc[0])
        df["prod_vs_wage_gap"] = (df["labor_productivity"] / prod_base) - (
            df["real_weekly_earnings"] / wage_base
        )
    return df


def _fetch_umich_sentiment() -> pd.DataFrame:
    raw = _http_get_bytes(UMICH_CSV_URL, timeout=30)
    frame = pd.read_csv(io.BytesIO(raw))
    frame["year"] = pd.to_numeric(frame["YYYY"], errors="coerce")
    frame["umcsent"] = pd.to_numeric(frame["ICS_ALL"], errors="coerce")
    clean = frame.dropna(subset=["year", "umcsent"])
    grp = cast(pd.DataFrame, clean.groupby("year", as_index=False)["umcsent"].mean())
    grp["year"] = grp["year"].astype(int)
    return cast(pd.DataFrame, grp.loc[grp["year"] >= 1970].reset_index(drop=True))


def _fetch_bls_annual() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    sids = list(BLS_SERIES.keys())
    for start in range(1970, 2027, 10):
        end = min(start + 9, 2026)
        body = json.dumps(
            {"seriesid": sids, "startyear": str(start), "endyear": str(end)}
        ).encode("utf-8")
        req = urllib.request.Request(
            BLS_API_URL,
            data=body,
            headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for series in payload.get("Results", {}).get("series", []):
            col = BLS_SERIES.get(str(series.get("seriesID", "")))
            if col is None:
                continue
            for pt in series.get("data", []):
                try:
                    fval = float(pt.get("value", "nan"))
                except (TypeError, ValueError):
                    continue
                if np.isfinite(fval):
                    rows.append({"year": int(pt["year"]), "col": col, "val": fval})
    long_df = pd.DataFrame(rows)
    if long_df.empty:
        return pd.DataFrame({"year": pd.Series(dtype=np.int64)})
    return (
        long_df.pivot_table(index="year", columns="col", values="val", aggfunc="mean")
        .reset_index()
        .rename_axis(None, axis=1)
    )


def fetch_fred_us(
    cache_dir: Path = DEFAULT_SOURCES_DIR,
    *,
    force: bool = False,
) -> Result[pd.DataFrame]:
    """Fetch official UMich Consumer Sentiment + BLS labor/wage/productivity/CPI (1970-2026)."""
    out = cache_dir / "fred_us.parquet"
    if out.exists() and not force:
        return Ok(pd.read_parquet(out))
    try:
        umich = _fetch_umich_sentiment()
        bls = _fetch_bls_annual()
        annual = umich.merge(bls, on="year", how="outer")
        if annual.empty:
            return Err("No US macro/attitude data retrieved.", "fetch_fred_us")
        derived = _compute_fred_derived_gaps(annual)
        cache_dir.mkdir(parents=True, exist_ok=True)
        derived.to_parquet(out, index=False)
        return Ok(derived)
    except (
        OSError,
        subprocess.SubprocessError,
        ValueError,
        KeyError,
        json.JSONDecodeError,
    ) as exc:
        return Err(str(exc), "fetch_fred_us")


def build_us_elections_table(cache_dir: Path = DEFAULT_SOURCES_DIR) -> pd.DataFrame:
    """Save and return the verified US presidential & midterm incumbent outcome table."""
    df = pd.DataFrame(
        [
            {
                "year": o.year,
                "kind": o.kind,
                "incumbent_party": o.incumbent_party,
                "incumbent_lost": o.incumbent_lost,
                "incumbent_vote_margin": o.incumbent_vote_margin,
            }
            for o in US_ELECTION_OUTCOMES
        ]
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_dir / "us_elections.parquet", index=False)
    return df


def _read_ungdc_zip(raw_zip: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        candidates = [n for n in zf.namelist() if n.endswith(".csv") and "excl_texts" not in n]
        if not candidates:
            raise ValueError("No CSV text file found inside UNGDC zip archive.")
        with zf.open(candidates[0]) as fh:
            frame = pd.read_csv(fh)
    cols = {str(c).lower(): str(c) for c in frame.columns}
    text_col = cols.get("text") or cols.get("speech") or str(frame.columns[-1])
    iso_col = (
        cols.get("country") or cols.get("ccodealp") or cols.get("iso3") or str(frame.columns[0])
    )
    yr_col = cols.get("year") or str(frame.columns[1])
    years_num = cast(pd.Series, pd.to_numeric(frame[yr_col], errors="coerce"))
    df = pd.DataFrame(
        {
            "iso3": frame[iso_col].astype(str).str.upper(),
            "year": years_num,
            "text": frame[text_col].astype(str),
        }
    )
    df = df.dropna(subset=["year"]).copy()
    df["year"] = df["year"].astype(int)
    return cast(pd.DataFrame, df.loc[df["year"] >= 1970].reset_index(drop=True))


def fetch_ungd(
    cache_dir: Path = DEFAULT_SOURCES_DIR,
    *,
    force: bool = False,
) -> Result[pd.DataFrame]:
    """Fetch public UN General Debate Corpus zip archive from GitHub."""
    out = cache_dir / "ungd.parquet"
    if out.exists() and not force:
        return Ok(pd.read_parquet(out))
    try:
        raw = _http_get_bytes(UNGDC_ZIP_URL, timeout=180)
        df = _read_ungdc_zip(raw)
        cache_dir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False)
        return Ok(df)
    except (OSError, subprocess.SubprocessError, zipfile.BadZipFile, ValueError, KeyError) as exc:
        return Err(str(exc), "fetch_ungd")
