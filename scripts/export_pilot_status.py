"""Export an allowlisted, aggregate-only status snapshot from private pilot artifacts."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
CHANNELS = ("news", "official", "social", "culture")
REQUEST_STATES = ("success", "failed", "pending", "reserved")
DIMENSIONS = (768, 1536, 3072)


class ExportError(ValueError):
    """Deliberately generic messages never interpolate private input values."""


def count(value, default=0):
    value = default if value is None else value
    if type(value) is not int or not 0 <= value <= 1_000_000_000:
        raise ExportError("Invalid aggregate count; no status file was exported")
    return value


def model_identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"(?:gemini|gemma)-[a-z0-9][a-z0-9._-]{0,78}", value):
        raise ExportError("Unrecognized model identifier; no private value is included in this error")
    return value


def stop_category(reason):
    """Classify privately; never export raw provider/configuration/error messages."""
    if not reason:
        return None
    if not isinstance(reason, str):
        raise ExportError("Invalid stop status")
    value = reason.lower()
    if "429" in value:
        return "provider_quota"
    if "daily" in value:
        return "local_daily_budget"
    if "token budget" in value or "input exceeds" in value:
        return "local_input_budget"
    if "cap reached" in value:
        return "run_request_cap"
    if "http" in value:
        return "provider_error"
    return "validation_or_execution_stop"


def completion_status(states):
    if states["success"]:
        return "partial" if sum(states[state] for state in ("failed", "pending", "reserved")) else "complete"
    if states["failed"]:
        return "failed"
    if states["reserved"]:
        return "uncertain"
    return "pending" if states["pending"] else "not_started"


def country_cases(profiles, kind):
    """Only bounded codes/years/channel counts leave the private profile objects."""
    cases, omitted = [], 0
    for profile in profiles:
        if not isinstance(profile, dict):
            raise ExportError("Invalid private profile structure")
        code = profile.get("country")
        if code == "UNASSIGNED":
            continue
        if not isinstance(code, str) or not re.fullmatch(r"(?:[A-Z]{2,3}|[0-9]{1,4})", code):
            omitted += 1
            continue
        year = profile.get("year")
        if type(year) is not int or not 1800 <= year <= 2200:
            raise ExportError("Invalid country-period year")
        channels = {channel: 0 for channel in CHANNELS}
        if kind == "document_embeddings":
            availability = profile.get("availability", {})
            if not isinstance(availability, dict):
                raise ExportError("Invalid channel availability structure")
            for channel in CHANNELS:
                stats = availability.get(channel, {})
                if not isinstance(stats, dict):
                    raise ExportError("Invalid channel count structure")
                channels[channel] = count(stats.get("documents_selected"))
        else:
            concepts = profile.get("concepts", {})
            if not isinstance(concepts, dict):
                raise ExportError("Invalid concept profile structure")
            # The same selected documents recur for every concept: never sum them.
            for concept in concepts.values():
                if not isinstance(concept, dict) or not isinstance(concept.get("channels", {}), dict):
                    raise ExportError("Invalid concept channel structure")
                for channel in CHANNELS:
                    stats = concept.get("channels", {}).get(channel, {})
                    if not isinstance(stats, dict):
                        raise ExportError("Invalid channel count structure")
                    channels[channel] = max(channels[channel], count(stats.get("documents_selected")))
        cases.append({"country": code, "year": year, "selected_documents_by_channel": channels})
    return sorted(cases, key=lambda item: (item["country"], item["year"])), omitted


def summarize(result, kind):
    if not isinstance(result, dict) or not isinstance(result.get("request_statuses"), dict):
        raise ExportError("Expected a full pilot result artifact with request statuses")
    if set(result["request_statuses"]) - set(REQUEST_STATES):
        raise ExportError("Unrecognized request state; no private key is included in this error")
    states = {state: count(result["request_statuses"].get(state)) for state in REQUEST_STATES}
    observations, profiles = result.get("observations"), result.get("profiles")
    if not isinstance(observations, dict) or not isinstance(profiles, list):
        raise ExportError("Expected full observations and profiles, not a command summary or raw response")
    selection = result.get("selection", {})
    if not isinstance(selection, dict):
        raise ExportError("Invalid selection summary")
    cases, omitted = country_cases(profiles, kind)
    result_status = {
        "model": model_identifier(result.get("model")), "status": completion_status(states),
        "request_counts": states, "requests_total": sum(states.values()),
        "calls_in_latest_run": count(result.get("api_calls_this_run")),
        "documents_selected": count(selection.get("selected_documents")),
        "documents_with_accepted_output": len(observations),
        "scope": "country_case_calibration" if cases or omitted else "unassigned_calibration",
        "country_periods": cases, "omitted_country_period_count": omitted,
        "stop_category": stop_category(result.get("stop_reason")),
        "validation": "local_checks_only", "included_in_atlas": False,
    }
    if kind == "document_embeddings":
        dimensions = result.get("dimensions")
        if type(dimensions) is not int or dimensions not in DIMENSIONS:
            raise ExportError("Unrecognized embedding dimensionality")
        for observation in observations.values():
            vector = observation.get("vector") if isinstance(observation, dict) else None
            if not isinstance(vector, list) or len(vector) != dimensions:
                raise ExportError("Accepted embedding has an inconsistent dimensionality")
            try:
                valid = all(type(value) in (int, float) and math.isfinite(value) for value in vector)
            except OverflowError:
                valid = False
            if not valid or not any(vector):
                raise ExportError("Accepted embedding is not a finite nonzero vector")
        result_status["dimensions"] = dimensions
    else:
        supported, unknown = 0, 0
        for observation in observations.values():
            concepts = observation.get("concepts") if isinstance(observation, dict) else None
            if not isinstance(concepts, dict):
                raise ExportError("Invalid accepted concept observation")
            for item in concepts.values():
                if not isinstance(item, dict) or "score" not in item:
                    raise ExportError("Invalid accepted concept measurement")
                score = item["score"]
                if score is None:
                    unknown += 1
                elif type(score) in (int, float) and 0 <= score <= 1:
                    supported += 1
                else:
                    raise ExportError("Invalid accepted concept score")
        result_status["concept_observations_with_scores"] = supported
        result_status["concept_observations_unknown"] = unknown
    return result_status


def export_status(text_results=None, embedding_results=None, generated_at=None):
    if text_results is None and embedding_results is None:
        raise ExportError("Supply at least one full pilot result artifact")
    runs = []
    for kind, values in (("named_concepts", text_results), ("document_embeddings", embedding_results)):
        if values is not None:
            values = values if isinstance(values, list) else [values]
            for index, value in enumerate(values, 1):
                runs.append({"id": f"{kind}_{index}", "pipeline": kind, **summarize(value, kind)})
    if not runs:
        raise ExportError("Supply at least one full pilot result artifact")
    if generated_at is not None:
        try:
            timestamp = datetime.fromisoformat(generated_at.replace("Z", "+00:00"))
        except (TypeError, AttributeError, ValueError):
            raise ExportError("Status timestamp must be an ISO date with a time zone") from None
        if timestamp.tzinfo is None:
            raise ExportError("Status timestamp must include a time zone")
        generated_at = timestamp.isoformat()
    return {
        "schema_version": "1.0", "kind": "pilot_status",
        "generated_at": generated_at or datetime.now(timezone.utc).isoformat(),
        "included_in_atlas": False, "runs": runs,
        "disclaimers": [
            "This snapshot contains aggregate processing status only, not source text, quotations, vectors, or national trait scores.",
            "Passing local response checks is not scientific calibration or proof that a model interpretation is correct.",
            "A small selected corpus is not representative of a country's population, culture, media, or political institutions.",
            "UNASSIGNED calibration material has no reviewed national attribution and creates no national profile.",
            "Source channels remain separate; no national channel weights or integrated text score have been selected.",
            "API-derived text outputs do not contribute to the institutional atlas coordinates or its forecasts.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text-results", type=Path, action="append", help="Full private result artifact; repeat for separate corpora")
    parser.add_argument("--embedding-results", type=Path, action="append", help="Full private result artifact; repeat for separate corpora")
    parser.add_argument("--output", type=Path, default=ROOT / "public/data/pilot-status.json")
    args = parser.parse_args()
    try:
        # Never let a mistaken output path overwrite source artifacts or the atlas.
        output = args.output.resolve()
        inputs = (args.text_results or []) + (args.embedding_results or [])
        if output.name != "pilot-status.json" or any(source.resolve() == output for source in inputs):
            raise ExportError("The status output filename must be pilot-status.json and distinct from input artifacts")
        values = [[json.loads(path.read_text(encoding="utf-8")) for path in paths] if paths else None
                  for paths in (args.text_results, args.embedding_results)]
        status = export_status(*values)
        encoded = json.dumps(status, indent=2, ensure_ascii=False, allow_nan=False)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".json.part")
        temporary.write_text(encoded, encoding="utf-8")
        temporary.replace(output)
    except (ExportError, OSError, json.JSONDecodeError):
        # File errors and malformed JSON can contain private paths or content.
        print("Pilot status was not exported: check the full result artifacts and aggregate schema locally.")
        return 2
    print(f"Exported aggregate status for {len(status['runs'])} run snapshot(s); no private text or scores copied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
