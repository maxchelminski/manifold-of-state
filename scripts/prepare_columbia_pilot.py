"""Prepare private, source-balanced method-calibration inputs from supplied files.

This does not attribute article framing to a country's national state. Inputs are
UNASSIGNED and the previous model scores are kept separately from prompts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import pandas as pd

FRAMES = ["kinetic_focus", "humanitarian_focus", "diplomatic_focus", "economic_focus", "culpability_bias"]


def prepare(paths, max_sources=8, per_source=1):
    candidates = []
    seen = set()
    for path in paths:
        path = Path(path)
        frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        for _, row in frame.iterrows():
            text, source, url = row.get("article_text"), row.get("media_name"), row.get("url")
            if not all(isinstance(v, str) and v.strip() for v in [text, source, url]):
                continue
            digest = hashlib.sha256(re.sub(r"\s+", " ", text).strip().encode()).hexdigest()
            if digest in seen:
                continue
            date = None
            for field in ["published_datetime", "publish_date"]:
                raw_date = row.get(field)
                if pd.notna(raw_date):
                    parsed = pd.to_datetime(raw_date, errors="coerce", utc=True)
                    if pd.notna(parsed):
                        date = parsed
                        break
            if date is None:
                continue  # Crawl/index date is not silently substituted for publication.
            seen.add(digest)
            doc = {
                "id": "columbia-" + digest[:20], "country": "UNASSIGNED",
                "year": int(date.year), "source": source.strip(), "source_group": source.strip(),
                "url": url, "published_at": date.isoformat(), "channel": "news",
                "language": str(row.get("language", "unspecified")), "text": text,
                "purpose": "Method calibration only; article framing is not a national-state observation.",
                "publication_timestamp_note": "Parsed from supplied publication field; naive timestamps interpreted as UTC for transport only.",
            }
            previous = {key: float(row[key]) for key in FRAMES if key in row and pd.notna(row[key])}
            candidates.append((doc, previous))
    # Stable selection makes repeated pilot comparisons inspectable.
    candidates.sort(key=lambda item: (item[0]["source"].casefold(), item[0]["id"]))
    sources, chosen, counts = set(), [], {}
    for item in candidates:
        source = item[0]["source"]
        if source not in sources and len(sources) >= max_sources:
            continue
        if counts.get(source, 0) >= per_source:
            continue
        sources.add(source)
        counts[source] = counts.get(source, 0) + 1
        chosen.append(item)
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path(".cache/columbia-pilot.jsonl"))
    parser.add_argument("--max-sources", type=int, default=8)
    parser.add_argument("--per-source", type=int, default=1)
    args = parser.parse_args()
    if args.max_sources < 1 or args.per_source < 1:
        parser.error("Source/sample limits must be positive.")
    chosen = prepare(args.input, args.max_sources, args.per_source)
    if not chosen:
        raise SystemExit("No eligible documents with publication dates were found.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(doc, ensure_ascii=False) for doc, _ in chosen) + "\n", encoding="utf-8")
    reference = {"purpose": "Previous LLM outputs, not human gold labels. Excluded from new model prompts.",
                 "scores": {doc["id"]: values for doc, values in chosen}}
    args.output.with_suffix(".previous-scores.json").write_text(json.dumps(reference, indent=2), encoding="utf-8")
    print(f"Prepared {len(chosen)} private calibration documents from {len({doc['source'] for doc, _ in chosen})} sources. Country attribution remains UNASSIGNED.")


if __name__ == "__main__":
    main()
