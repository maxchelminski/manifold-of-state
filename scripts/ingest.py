"""Build an un-imputed country-year panel from a pinned official V-Dem release.

Downloads are cached outside version control. Run with the project interpreter:
    python scripts/ingest.py
    python scripts/ingest.py --offline

Only source measurements are exported here. Coverage selection, transformation,
imputation, fitting and forecasting belong to the modeling stage.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import urllib.request

import numpy as np
import pandas as pd
import pyreadr

ROOT = Path(__file__).resolve().parents[1]
REVIEWED_FEATURES = ROOT / "config/reviewed_features.json"
COMMIT = "f4dd26922e658442524dfd954bf14f7ebe622d5d"
BASE = f"https://raw.githubusercontent.com/vdeminstitute/vdemdata/{COMMIT}/data/"
EXPECTED = {
    "vdem.RData": "39b412d39a061c18f20c98e4ad4d6355b05a0441df31be4ee9aec420dc3d95ea",
    "codebook.RData": "2840d879cb9071b1f742f5f18c5373518a586ac90454b58dbf5f4309077f0700",
}
REGIONS = {
    1: "Eastern Europe and post-Soviet region",
    2: "Latin America",
    3: "Middle East and North Africa",
    4: "Sub-Saharan Africa",
    5: "Western Europe, North America and Australasia",
    6: "East Asia",
    7: "Southeast Asia",
    8: "South Asia",
    9: "Pacific",
    10: "Caribbean",
}
GROUPS = {
    "v2el": "Elections",
    "v2ps": "Political parties",
    "v2ex": "Executive institutions",
    "v2lg": "Legislature",
    "v2ju": "Judiciary",
    "v2cl": "Civil liberties",
    "v2me": "Media and expression",
    "v2cs": "Civil society",
    "v2ca": "Participation and mobilization",
    "v2dl": "Deliberation and public policy",
    "v2pe": "Equality and exclusion",
    "v2ed": "Education and ideology",
    "v2re": "Regime support",
    "v2sm": "Digital society",
    "v2sv": "State sovereignty",
}
# Prefixes are source families, not a complete semantic taxonomy. These
# codebook-reviewed exceptions prevent teacher inspection/academic freedom
# from acquiring an unrelated domain and therefore an inappropriate weight.
DOMAIN_OVERRIDES = {
    "v2temonitor": "Education and ideology",
    "v2cacritic": "Education and ideology",
    "v2cafexch": "Education and ideology",
    "v2cafres": "Education and ideology",
    "v2cainsaut": "Education and ideology",
    "v2casurv": "Education and ideology",
    "v2clstown": "Deliberation and public policy",
    "v2clrspct": "Executive institutions",
    "v2exl_legitideol": "Regime support",
    "v2exl_legitlead": "Regime support",
    "v2exl_legitperf": "Regime support",
    "v2exl_legitratio": "Regime support",
}
EXPLICIT_EXCLUSIONS = {
    "v2lgdsadlobin": "Applicability gate: existence of disadvantaged groups, split from the original representation item",
    "v2elffelrbin": "Applicability gate: existence of subnational elections, split from the original election-quality item",
    "v2mecenefibin": "Applicability gate: existence of Internet, rather than degree of censorship",
}
EXCLUDED_SUFFIX = re.compile(
    r"_(?:rec|osp|ord|codelow|codehigh|sd|mean|nr)(?:_|$)"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cache_file(cache: Path, name: str, offline: bool) -> dict:
    target = cache / name
    if not target.exists():
        if offline:
            raise FileNotFoundError(f"Missing cached source {target}; rerun without --offline.")
        request = urllib.request.Request(BASE + name, headers={"User-Agent": "GovernanceManifoldResearch/0.1"})
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = response.read()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != EXPECTED[name]:
            raise ValueError(f"Source checksum mismatch for {name}: {digest}")
        temporary = target.with_suffix(target.suffix + ".part")
        temporary.write_bytes(payload)
        temporary.replace(target)
    digest = sha256(target)
    if digest != EXPECTED[name]:
        raise ValueError(f"Cached source checksum mismatch for {name}: {digest}")
    return {
        "file": name,
        "url": BASE + name,
        "sha256": digest,
        "bytes": target.stat().st_size,
        "retrieved_at": datetime.fromtimestamp(target.stat().st_mtime, timezone.utc).isoformat(),
    }


def string_value(value) -> str:
    return "" if pd.isna(value) else str(value).strip()


def select_features(codebook: pd.DataFrame, frame: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """Use codebook semantics, not numeric dtype alone, to identify measurements.

    Type C is expert-coded. Only model-converted interval scales from the v2
    contemporary series qualify. No index, nominal category, factual identifier,
    uncertainty, coder count, or alternate representation becomes a feature.
    Missingness is reported, never used to choose this ingestion schema.
    """
    selected, excluded = [], []
    for item in codebook.to_dict("records"):
        tag = string_value(item["tag"])
        scale = string_value(item["scale"])
        reason = None
        if string_value(item["vartype"]) != "C":
            reason = "Not a type-C expert-coded base indicator"
        elif not tag.startswith("v2") or tag.startswith("v2x"):
            reason = "Historical-series variant or composite index"
        elif EXCLUDED_SUFFIX.search(tag):
            reason = "Recoding, alternate representation, or uncertainty/count column"
        elif tag in EXPLICIT_EXCLUSIONS:
            reason = EXPLICIT_EXCLUSIONS[tag]
        elif "converted to interval" not in scale.lower():
            reason = "Scale is not an expert-model interval measurement"
        elif tag not in frame:
            reason = "Not available in this country-year package"
        elif not pd.api.types.is_numeric_dtype(frame[tag]):
            reason = "Not numeric"
        if reason:
            excluded.append({"id": tag, "reason": reason})
            continue
        group = DOMAIN_OVERRIDES.get(tag, GROUPS.get(tag[:4]))
        if group is None:
            raise ValueError(f"Unmapped feature domain: {tag}")
        selected.append({
            "id": tag,
            "analysis_role": "expert_interval",
            "measurement_kind": "expert_model",
            "label": string_value(item["name"]),
            "group": group,
            "source": "V-Dem v16",
            "unit": "Expert-model interval score",
            "scale": scale,
            "question": string_value(item["question"]),
            "responses": string_value(item["responses"]),
            "clarification": string_value(item["clarification"]),
            "aggregation": string_value(item["cy_aggregation"]),
            "source_years": string_value(item["years"]),
            "source_convergence_note": string_value(item["convergence"]),
            "source_notes": string_value(item["notes"]),
            "coverage": round(float(frame[tag].notna().mean()), 6),
            "license": "CC-BY-SA-4.0",
            "url": "https://www.v-dem.net/documents/70/codebook_v16.pdf",
        })
    selected.sort(key=lambda item: item["id"])
    if len({item["id"] for item in selected}) != len(selected):
        raise ValueError("Duplicate substantive indicator in codebook selection")
    if not selected:
        raise ValueError("No eligible source features")
    return selected, excluded


def load_reviewed_features(path: Path = REVIEWED_FEATURES) -> dict:
    registry = json.loads(path.read_text(encoding="utf-8"))
    if registry["pinned_vdem_commit"] != COMMIT:
        raise ValueError("Reviewed feature registry is for a different source version")
    original = registry["original_expert_interval_ids"]
    extensions = [item["id"] for item in registry["extensions"]]
    if len(original) != len(set(original)) or len(extensions) != len(set(extensions)):
        raise ValueError("Duplicate indicator in reviewed feature registry")
    if set(original) & set(extensions):
        raise ValueError("An extension duplicates an original forecast indicator")
    for item in registry["extensions"]:
        if item.get("analysis_role") != "extended_measurement":
            raise ValueError("Reviewed additions must remain outside frozen forecast inputs")
        if item["id"].startswith(("v2x", "v3")) or EXCLUDED_SUFFIX.search(item["id"]):
            raise ValueError("An index, historical variant or alternate representation is not an extension")
    return registry


def extended_features(codebook: pd.DataFrame, frame: pd.DataFrame, registry: dict) -> tuple[list[dict], pd.DataFrame]:
    """Apply an explicit source-semantic registry, never infer meaning from dtype.

    The only cleaning currently allowed maps documented non-measurement codes to
    null. No gap is filled and no applicability condition is assigned a value.
    """
    lookup = codebook.set_index("tag")
    selected, columns = [], {}
    for reviewed in registry["extensions"]:
        tag = reviewed["id"]
        if tag not in lookup.index or tag not in frame:
            raise ValueError(f"Reviewed source feature is absent: {tag}")
        item = lookup.loc[tag]
        if isinstance(item, pd.DataFrame):
            raise ValueError(f"Duplicate source codebook item: {tag}")
        if string_value(item["vartype"]) != reviewed["expected_vartype"]:
            raise ValueError(f"Source variable type changed for {tag}")
        if not pd.api.types.is_numeric_dtype(frame[tag]):
            raise ValueError(f"Reviewed source feature is not numeric: {tag}")
        series = frame[tag].copy()
        transform = reviewed["transform"]
        masked_count = 0
        if transform == "source_missing_codes_to_null":
            mask = series.isin(reviewed["missing_codes"])
            masked_count = int(mask.sum())
            series = series.mask(mask)
        elif transform != "identity":
            raise ValueError(f"Unknown reviewed transform for {tag}: {transform}")
        observed = series.dropna()
        if not np.isfinite(observed.to_numpy(dtype=float)).all():
            raise ValueError(f"Nonfinite source measurement in {tag}")
        if "valid_values" in reviewed and not observed.isin(reviewed["valid_values"]).all():
            raise ValueError(f"Unexpected source category in {tag}")
        if "valid_range" in reviewed:
            low, high = reviewed["valid_range"]
            if (low is not None and (observed < low).any()) or (high is not None and (observed > high).any()):
                raise ValueError(f"Unexpected source range in {tag}")
        if reviewed["measurement_kind"] == "factual_count" and not np.equal(observed, np.floor(observed)).all():
            raise ValueError(f"Noninteger event count in {tag}")
        if reviewed["measurement_kind"] == "expert_model" and "measurement model" not in string_value(item["crosscoder_aggregation"]).lower():
            raise ValueError(f"Expert extension lacks source measurement-model documentation: {tag}")
        columns[tag] = series
        selected.append({
            **reviewed,
            "label": reviewed.get("label", string_value(item["name"])),
            "source_label": string_value(item["name"]),
            "source": reviewed.get("source", "V-Dem v16"),
            "scale": string_value(item["scale"]),
            "question": string_value(item["question"]),
            "responses": string_value(item["responses"]),
            "clarification": string_value(item["clarification"]),
            "aggregation": string_value(item["cy_aggregation"]),
            "crosscoder_aggregation": string_value(item["crosscoder_aggregation"]),
            "source_years": string_value(item["years"]),
            "source_convergence_note": string_value(item["convergence"]),
            "source_notes": string_value(item["notes"]),
            "source_vartype": string_value(item["vartype"]),
            "source_codes_masked_to_null": masked_count,
            "coverage": round(float(series.notna().mean()), 6),
            "license": "CC-BY-SA-4.0",
            "url": "https://www.v-dem.net/documents/70/codebook_v16.pdf",
        })
    return selected, pd.DataFrame(columns, index=frame.index)


def build(cache: Path, start: int, end: int, offline: bool) -> dict:
    cache.mkdir(parents=True, exist_ok=True)
    files = [cache_file(cache, name, offline) for name in EXPECTED]
    print("Verified pinned V-Dem source checksums", flush=True)
    frame = pyreadr.read_r(str(cache / "vdem.RData"))["vdem"]
    codebook = pyreadr.read_r(str(cache / "codebook.RData"))["codebook"]
    available_years = [int(frame.year.min()), int(frame.year.max())]
    if end > available_years[1]:
        raise ValueError(f"Requested {end}, but pinned source ends in {available_years[1]}")
    frame = frame.loc[frame.year.between(start, end)].copy()
    if frame.empty:
        raise ValueError("Requested period has no source observations")
    original_features, excluded = select_features(codebook, frame)
    registry = load_reviewed_features()
    if {item["id"] for item in original_features} != set(registry["original_expert_interval_ids"]):
        raise ValueError("The original forecast candidate set changed; review the pinned registry explicitly")
    added_features, added_values = extended_features(codebook, frame, registry)
    features = sorted(original_features + added_features, key=lambda item: item["id"])
    columns = [feature["id"] for feature in features]
    excluded = [item for item in excluded if item["id"] not in columns]
    panel = pd.DataFrame({
        "country": frame.country_id.astype(int).astype(str),
        "name": frame.country_name.astype(str),
        "region": frame.e_regionpol.map(REGIONS).fillna("Unclassified"),
        "year": frame.year.astype(int),
        "regime": pd.to_numeric(frame.v2x_regime, errors="coerce"),
        "source_code": frame.country_text_id.astype(str),
        "historical_name": frame.histname.fillna(frame.country_name).astype(str),
        "gap_index": frame.gap_index,
        "cow_code": frame.COWcode,
        "regime_ambiguous": frame.v2x_regime_amb if "v2x_regime_amb" in frame else np.nan,
    })
    panel = pd.concat([panel, frame[[item["id"] for item in original_features]], added_values], axis=1)
    panel = panel.sort_values(["country", "year"]).reset_index(drop=True)
    if panel.duplicated(["country", "year"]).any():
        raise ValueError("Country-year key is not unique")
    values = panel[columns].to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("Infinite source measurements")
    nonmissing_regimes = set(panel.regime.dropna().astype(int))
    if not nonmissing_regimes.issubset({0, 1, 2, 3}):
        raise ValueError(f"Unexpected regime codes: {nonmissing_regimes}")
    panel.to_parquet(cache / "panel.parquet", index=False)
    (cache / "features.json").write_text(json.dumps(features, indent=2, ensure_ascii=False), encoding="utf-8")
    (cache / "feature_selection.json").write_text(json.dumps({
        "selected": columns, "excluded": excluded,
        "original_forecast_candidates": registry["original_expert_interval_ids"],
        "reviewed_extensions": [item["id"] for item in added_features],
        "registry_sha256": sha256(REVIEWED_FEATURES),
    }, indent=2), encoding="utf-8")
    provenance = {
        "schema_version": "1.1.0",
        "built_at": datetime.now(timezone.utc).isoformat(),
        "sources": [{
            "id": "vdem16",
            "name": "V-Dem Country-Year Dataset v16",
            "version": "16",
            "published": "2026-03",
            "repository_commit": COMMIT,
            "url": "https://www.v-dem.net/data/the-v-dem-dataset/",
            "doi": "https://doi.org/10.23696/vdemds26",
            "license": "CC-BY-SA-4.0",
            "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
            "citation": "Coppedge, Michael, et al. (2026). V-Dem Country-Year Dataset v16. Varieties of Democracy (V-Dem) Project. https://doi.org/10.23696/vdemds26",
            "package_citation": "Maerz, Seraphine F., Amanda B. Edgell, Sebastian Hellemeier, Nina Illchenko, and Linnea Fox (2026). vdemdata: An R package to load, explore and work with the most recent V-Dem dataset.",
            "files": files,
            "external_series_attribution": {
                "ids": ["e_pelifeex", "e_miferrat", "e_pechmor"],
                "citation": "Gapminder (2026), drawing on United Nations Population Division (2019); child mortality also cites UN IGME (2025), as documented by V-Dem v16 sections 10.6.1, 10.6.5 and 10.6.7.",
                "url": "https://www.gapminder.org/data/",
                "license_url": "https://www.gapminder.org/free-material/",
                "status": "Source-compiled demographic estimates; source interpolation and possible projections are not individually flagged in this package.",
            },
        }],
        "feature_registry": {"path": "config/reviewed_features.json", "version": registry["version"], "sha256": sha256(REVIEWED_FEATURES)},
        "panel": {
            "rows": len(panel), "countries": int(panel.country.nunique()),
            "start_year": int(panel.year.min()), "end_year": int(panel.year.max()),
            "source_features": len(columns),
            "original_forecast_candidates": len(original_features),
            "reviewed_extensions": len(added_features),
            "missing_fraction": float(panel[columns].isna().to_numpy().mean()),
            "groups": pd.Series([f["group"] for f in features]).value_counts().to_dict(),
        },
        "selection_notes": [
            "Country-year rows from 1945 through 2025 by default; source country_id retained as a string key.",
            "The original 225 expert_interval candidates are frozen by ID for forecasting. An explicit reviewed registry adds extended_measurement features for the visual atlas.",
            "Extensions include eight expert interval/percentage items, 22 factual binary/ordered/count/percentage items, and three demographic estimates already distributed in the pinned V-Dem package.",
            "Composite indices, historical v3 variants, nominal/identifier fields, recodings, uncertainty, coder counts, and alternate scale variants remain excluded.",
            "No source rows or feature columns are excluded for missingness during ingestion; each modeling training window applies its own coverage and variance rules.",
            "Three applicability gates (v2lgdsadlobin, v2elffelrbin, v2mecenefibin) are explicitly excluded; they are distinct source questions, not duplicate continuous-scale measurements.",
            "Domain assignment uses source variable families plus codebook-reviewed overrides for academic freedom, teacher inspection, state ownership, public administration and regime legitimation; it is an analytic grouping rather than a validated taxonomy.",
            "Regimes of the World (v2x_regime) is metadata/a separately specified prediction target, not a manifold feature. Source category ambiguity is retained separately.",
            "No imputation, interpolation, standardization, embedding or forecast is performed by ingestion.",
            "Only documented non-measurement codes in v2caprotac (95, 97, 99) are mapped to null; binary/ordinal ranges are validated, not guessed from numeric dtype.",
            "V-Dem interval scores can be negative; negative numbers must not be treated as missing sentinels.",
            "Observed gaps remain null; the upstream country-year package itself may contain annual aggregation or carried values described by the source codebook.",
            "Country lineages may include predecessor regimes, colonies or changed borders. Historical names, gap_index, source codes and COW codes are retained; no current-country ISO merge is performed.",
            "The dataset is a retrospective 2026 release. Earlier observations can reflect later revisions; an evaluation on this release is not an as-of historical forecast.",
            "This institutional/elite-assessment backbone and small demographic block do not directly measure population culture or all social conditions. Survey and text evidence require separate provenance and representations.",
        ],
    }
    (cache / "sources.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(provenance["panel"], indent=2), flush=True)
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache")
    parser.add_argument("--start-year", type=int, default=1945)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--offline", action="store_true", help="Require the pinned source files to exist locally")
    args = parser.parse_args()
    if args.start_year > args.end_year:
        parser.error("start-year must not exceed end-year")
    build(args.cache_dir, args.start_year, args.end_year, args.offline)


if __name__ == "__main__":
    main()
