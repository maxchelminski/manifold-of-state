"""Project real private document embeddings into a small, separate text atlas.

This command is offline. It exports derived geometry and aggregate counts only;
no document text, source names, full vectors or named-concept scores leave cache.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import numpy as np
from sklearn.decomposition import PCA

from embedding_pilot import PREFIX, PROTOCOL_VERSION, aggregate_channels, normalize_vector, request_identity
from text_pilot import read_documents

ROOT = Path(__file__).resolve().parents[1]
COUNTRIES = {
    "CHN": ("China", "East Asia"), "RWA": ("Rwanda", "Sub-Saharan Africa"),
    "UKR": ("Ukraine", "Eastern Europe"), "IND": ("India", "South Asia"),
}
CHANNELS = ("news", "official")


def build_text_atlas(documents, result):
    dimensions = result.get("dimensions")
    if dimensions not in (768, 1536, 3072) or type(dimensions) is not int:
        raise ValueError("Unsupported embedding dimensions")
    model = result.get("model", "")
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{1,79}", model):
        raise ValueError("Invalid model identifier")
    if result.get("channel_weights") is not None:
        raise ValueError("This view requires separate, unweighted channels")
    if result.get("protocol_version") != PROTOCOL_VERSION or result.get("prefix") != PREFIX:
        raise ValueError("Embedding protocol does not match this projection adapter")
    observations = result.get("observations")
    if not isinstance(observations, dict):
        raise ValueError("Full embedding results are required")
    if len({doc["id"] for doc in documents}) != len(documents):
        raise ValueError("Duplicate document IDs")
    docs = sorted(documents, key=lambda doc: doc["id"])
    if any(doc["country"] not in COUNTRIES or doc["channel"] not in CHANNELS for doc in docs):
        raise ValueError("Only the reviewed four-country news/official pilot is supported")
    years = {doc["year"] for doc in docs}
    if len(years) != 1:
        raise ValueError("This first view supports one observed publication year")
    selected_ids = {doc["id"] for doc in docs}
    if set(observations) - selected_ids:
        raise ValueError("Embedding result contains documents outside the supplied corpus")
    accepted, vectors = [], []
    for doc in docs:
        item = observations.get(doc["id"])
        if item is None:
            continue
        provenance = item.get("provenance", {})
        for field in ("country", "year", "channel", "source_group", "content_hash"):
            if provenance.get(field) != doc.get(field):
                raise ValueError("Embedding provenance does not match the supplied document")
        if item.get("request_identity") != request_identity(doc, model, dimensions):
            raise ValueError("Embedding identity does not match the content, model and protocol")
        vector = normalize_vector(item.get("vector"), dimensions)
        vectors.append(vector)
        accepted.append(doc)
    if len(accepted) < 4:
        raise ValueError("At least four accepted documents are required for this projection")
    matrix = np.asarray(vectors, dtype=float)
    if np.linalg.matrix_rank(matrix - matrix.mean(axis=0)) < 3:
        raise ValueError("The document sample cannot support three nonconstant PCA axes")
    reducer = PCA(n_components=3, svd_solver="full")
    reducer.fit(matrix)
    # Recompute source-balanced profiles from verified document vectors; never
    # trust a stale or hand-edited cached profile/centroid.
    profiles = aggregate_channels(docs, observations, dimensions)
    channels, extent = {}, 0.0
    for channel in CHANNELS:
        available = [profile for profile in profiles if profile["channels"].get(channel)]
        rows = []
        if available:
            centroids = np.asarray([profile["channels"][channel]["vector"] for profile in available])
            projected = reducer.transform(centroids)
            distances = np.clip(1 - centroids @ centroids.T, 0, 2)
            extent = max(extent, float(np.abs(projected).max()))
            for index, profile in enumerate(available):
                stats = profile["channels"][channel]
                availability = profile["availability"][channel]
                nearest = sorted((j for j in range(len(available)) if j != index),
                                 key=lambda j: (float(distances[index, j]), available[j]["country"]))
                rows.append({
                    "country": profile["country"], "year": profile["year"],
                    "positions": {"pca": projected[index].tolist()},
                    "documents": stats["documents_embedded"], "sources": stats["publishers_observed"],
                    "documents_selected": availability["documents_selected"],
                    "documents_missing": availability["documents_failed_or_pending"],
                    "coverage": stats["documents_embedded"] / availability["documents_selected"],
                    "neighbors": [{"country": available[j]["country"], "distance": float(distances[index, j])}
                                  for j in nearest],
                })
        channels[channel] = {
            "description": "Separate publisher-balanced centroids of selected " + channel + " excerpts.",
            "observations": rows,
        }
    present = sorted({row["country"] for channel in channels.values() for row in channel["observations"]})
    return {
        "schema_version": "1.0", "kind": "text_atlas", "global_scale_extent": extent,
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(), "model": model,
            "dimensions": dimensions, "year": next(iter(years)), "document_count": len(accepted),
            "documents_selected": len(docs), "country_count": len(present),
            "selected_country_count": len({doc["country"] for doc in docs}), "channels": list(CHANNELS),
            "included_in_institutional_atlas": False, "named_concepts_in_geometry": False,
            "channel_weights": None, "distance": "Cosine distance between channel centroids in the full embedding space.",
            "aggregation": "Average normalized document vectors within publisher, average publishers equally within channel, then unit-normalize. No channel mixing.",
            "projection": {
                "method": "PCA", "explained_variance": reducer.explained_variance_ratio_.tolist(),
                "reference": f"The same {len(accepted)} accepted country-document vectors, fitted once across both source channels.",
                "description": "A shared three-axis projection of document semantics. Switching channels changes the source evidence, not the fitted axes or camera scale. Variance describes the document reference sample, not national variation.",
            },
            "limitations": [
                "Four purposively selected country cases in one year; this is not a global or historical text model.",
                "Positions describe selected document semantics and may primarily reflect topic, language or official rhetoric rather than societal conditions.",
                "One official and two news excerpts per case cannot represent a national population; all current excerpts are English originals or English editions.",
                "Different publishers may repeat the same official claims. Equal publisher weights do not establish independent evidence.",
                "Social discourse, cultural expression and survey attitudes have not been observed here.",
                f"{dimensions:,} learned coordinates are not {dimensions:,} independent concepts or calibrated social measurements.",
                "Named-concept scores remain outside both maps during calibration. No integrated national channel weights have been selected.",
            ],
        },
        "countries": [{"id": country, "name": COUNTRIES[country][0], "region": COUNTRIES[country][1],
                       "source_code": country, "focus": True} for country in present],
        "channels": channels,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / ".cache/country-pilot.jsonl")
    parser.add_argument("--embeddings", type=Path, default=ROOT / ".cache/country-embedding-results.json")
    parser.add_argument("--output", type=Path, default=ROOT / "public/data/text-atlas.json")
    args = parser.parse_args()
    if args.output.name != "text-atlas.json":
        parser.error("Output must be named text-atlas.json; the institutional atlas cannot be overwritten")
    result = build_text_atlas(read_documents(args.input), json.loads(args.embeddings.read_text(encoding="utf-8")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.part")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({"countries": len(result["countries"]), "documents": result["meta"]["document_count"],
                      "dimensions": result["meta"]["dimensions"], "channels": list(result["channels"]),
                      "document_variance_in_3d": sum(result["meta"]["projection"]["explained_variance"]),
                      "api_calls": 0, "raw_vectors_exported": False}, indent=2))


if __name__ == "__main__":
    main()
