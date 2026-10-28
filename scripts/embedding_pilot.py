"""Offline-first document embedding preview; provider execution is explicitly gated."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request

# Support both direct CLI invocation and unittest/importlib loading.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_pilot import (  # noqa: E402
    CHANNELS, ROOT, NoRedirect, PilotError, ProviderError, QuotaStop,
    RequestLedger, archive_checkpoint, atomic_json, canonical, digest, execution_config,
    ledger_lock, load_env, read_documents, select_documents,
)

DEFAULT_MODEL = "gemini-embedding-2"
DIMENSIONS = (768, 1536, 3072)
PREFIX = "task: clustering | query: "
PROTOCOL_VERSION = "document-embedding-calibration-v1"
INPUT_TOKEN_LIMIT = 8192
MAX_REQUESTS = 12


def provider_body(text: str, model: str = DEFAULT_MODEL, dimensions: int = 3072,
                  prefix: str = PREFIX) -> dict:
    if model != DEFAULT_MODEL:
        raise PilotError("This adapter currently supports gemini-embedding-2 only; no model fallback")
    if type(dimensions) is not int or dimensions not in DIMENSIONS:
        raise PilotError("Embedding dimensions must be 768, 1536, or 3072")
    if not isinstance(text, str) or not text.strip():
        raise PilotError("Embedding input must be nonempty text")
    return {"model": f"models/{model}", "content": {"parts": [{"text": prefix + text}]},
            "embedContentConfig": {"outputDimensionality": dimensions, "autoTruncate": False}}


def request_identity(doc: dict, model: str, dimensions: int, prefix: str = PREFIX) -> str:
    return digest({"content": doc["text"], "model": model, "dimensions": dimensions,
                   "prefix": prefix, "protocol_version": PROTOCOL_VERSION})


def embedding_execution_config(model: str, environ: dict, rpm=6, rpd=450, tpm=10000, local_pilot=False):
    """Do not borrow Flash-Lite's quotas: require embedding-specific project values."""
    mapped = dict(environ)
    required = ["GEMINI_EMBEDDING_LIMITS_MODEL", "GEMINI_EMBEDDING_RPM",
                "GEMINI_EMBEDDING_RPD", "GEMINI_EMBEDDING_TPM"]
    if not local_pilot and any(not str(environ.get(name, "")).strip() for name in required):
        raise PilotError("Execution disabled: configure GEMINI_EMBEDDING_LIMITS_MODEL and GEMINI_EMBEDDING_RPM/RPD/TPM from this project's embedding quotas")
    mapped["GEMINI_LIMITS_MODEL"] = environ.get("GEMINI_EMBEDDING_LIMITS_MODEL", "")
    for unit in ("RPM", "RPD", "TPM"):
        mapped[f"GEMINI_PROJECT_{unit}"] = environ.get(f"GEMINI_EMBEDDING_{unit}", "")
    return execution_config(model, mapped, rpm, rpd, tpm, local_pilot=local_pilot)


def normalize_vector(values, dimensions: int) -> list[float]:
    if not isinstance(values, list) or len(values) != dimensions:
        raise PilotError("Embedding response does not have the exact requested vector length")
    if any(type(value) not in (int, float) for value in values):
        raise PilotError("Embedding coordinates must be finite numbers, not booleans or strings")
    try:
        numbers = [float(value) for value in values]
    except OverflowError:
        raise PilotError("Embedding coordinates exceed finite numeric range") from None
    if not all(math.isfinite(value) for value in numbers):
        raise PilotError("Embedding coordinates must be finite numbers")
    scale = max(abs(value) for value in numbers)
    if scale == 0:
        raise PilotError("A zero embedding cannot be normalized")
    scaled = [value / scale for value in numbers]
    length = math.sqrt(math.fsum(value * value for value in scaled))
    return [value / length for value in scaled]


def validate_response(response: dict, dimensions: int) -> tuple[list[float], dict]:
    if not isinstance(response, dict) or not isinstance(response.get("embedding"), dict):
        raise PilotError("Provider returned no single embedding object")
    if response.get("truncated") is True or response["embedding"].get("truncated") is True:
        raise PilotError("Provider reported truncated input; no embedding accepted")
    vector = normalize_vector(response["embedding"].get("values"), dimensions)
    usage = response.get("usageMetadata", {})
    if not isinstance(usage, dict):
        raise PilotError("Provider usage metadata is invalid")
    tokens = usage.get("promptTokenCount")
    safe_usage = {"promptTokenCount": tokens, "totalTokenCount": tokens} if type(tokens) is int and tokens >= 0 else {}
    return vector, safe_usage


def request_provider(model: str, key: str, body: dict) -> dict:
    if model != DEFAULT_MODEL:
        raise PilotError("Unsupported embedding model")
    request = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:embedContent",
        data=canonical(body).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
    )
    try:
        with urllib.request.build_opener(NoRedirect).open(request, timeout=90) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise ProviderError(error.code) from None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        raise PilotError("Embedding provider response unavailable/invalid; attempt recorded, no automatic retry") from None


def aggregate_channels(docs: list[dict], observations: dict, dimensions: int) -> list[dict]:
    """Equal publisher means within each channel; never mix channels or impute gaps."""
    periods = defaultdict(list)
    for doc in docs:
        if doc["country"] != "UNASSIGNED":
            periods[(doc["country"], doc["year"])].append(doc)
    result = []
    for (country, year), members in sorted(periods.items()):
        channels, availability = {}, {}
        for channel in CHANNELS:
            selected = [doc for doc in members if doc["channel"] == channel]
            publishers = defaultdict(list)
            for doc in selected:
                observed = observations.get(doc["id"])
                if observed is not None:
                    publishers[doc["source_group"]].append(normalize_vector(observed["vector"], dimensions))
            means = {publisher: [math.fsum(vector[i] for vector in vectors) / len(vectors)
                                 for i in range(dimensions)] for publisher, vectors in sorted(publishers.items())}
            scored = sum(len(vectors) for vectors in publishers.values())
            availability[channel] = {"documents_selected": len(selected), "documents_embedded": scored,
                                     "documents_failed_or_pending": len(selected) - scored,
                                     "publishers_observed": len(means)}
            if not means:
                channels[channel] = None
                continue
            average = [math.fsum(vector[i] for vector in means.values()) / len(means) for i in range(dimensions)]
            if not any(average):
                channels[channel] = None
                availability[channel]["reason"] = "Publisher means cancel to a zero vector; no direction inferred"
                continue
            channels[channel] = {"vector": normalize_vector(average, dimensions),
                                 "publisher_means": means, "publisher_weights": {publisher: 1 / len(means) for publisher in means},
                                 "documents_embedded": scored, "publishers_observed": len(means)}
        result.append({"country": country, "year": year, "status": "separate_channel_calibration",
                       "dimensions_per_channel": dimensions, "channels": channels,
                       "availability": availability, "channel_weights": None,
                       "combined_vector": None, "combined_score": None, "joint_distance": None})
    return result


def run(args, environ=None, transport=request_provider) -> dict:
    environ = os.environ if environ is None else environ
    if any(type(getattr(args, name)) is not int or getattr(args, name) <= 0
           for name in ("rpm", "rpd", "tpm", "source_cap", "max_documents", "max_requests")):
        raise PilotError("Request and sampling limits must be positive integers")
    if args.max_requests > MAX_REQUESTS:
        raise PilotError("This calibration adapter permits at most 12 provider requests per run")
    docs, selection = select_documents(read_documents(args.input), args.source_cap, args.max_documents)
    tasks = []
    for doc in docs:
        body = provider_body(doc["text"], args.model, args.dimensions)
        input_bytes = len((PREFIX + doc["text"]).encode("utf-8"))
        tasks.append({"identity": request_identity(doc, args.model, args.dimensions),
                      "document_id": doc["id"], "content_hash": doc["content_hash"],
                      "country": doc["country"], "year": doc["year"], "channel": doc["channel"],
                      "source_group": doc["source_group"], "body": body,
                      "input_utf8_bytes": input_bytes,
                      "preflight": "blocked_input_size" if input_bytes > INPUT_TOKEN_LIMIT else "ready_for_review",
                      "tokens_reserved": len(canonical(body).encode("utf-8")) + 256})
    preview = {"mode": "offline preview", "api_calls": 0, "model": args.model,
               "dimensions": args.dimensions, "protocol_version": PROTOCOL_VERSION,
               "prefix": PREFIX, "input_token_limit": INPUT_TOKEN_LIMIT,
               "input_size_check": "Conservative UTF-8 byte guard, not a provider-certified token count; autoTruncate is false.",
               "selection": selection, "requests": tasks, "channel_weights": None,
               "note": "Private review only. No embeddings or scores have been generated and no API calls have been made."}
    atomic_json(args.cache_dir / "embedding-preview.json", preview)
    if not args.execute:
        return {"mode": "offline preview", "api_calls": 0, "requests_previewed": len(tasks),
                "blocked_inputs": sum(task["preflight"] != "ready_for_review" for task in tasks),
                "model": args.model, "dimensions": args.dimensions, "selection": selection}
    key, limits = embedding_execution_config(args.model, environ, args.rpm, args.rpd, args.tpm,
                                             local_pilot=args.local_pilot_budget)
    if any(task["preflight"] != "ready_for_review" for task in tasks):
        raise PilotError("Input exceeds the conservative 8192-byte preflight guard; choose and document a shorter excerpt, never silent truncation")
    checkpoints_path = args.cache_dir / "embedding-checkpoints.json"
    # Same lock and ledger as the concept pilot; quotas remain scoped by project/model.
    with ledger_lock(args.cache_dir / "text-ledger.lock"):
        checkpoints = json.loads(checkpoints_path.read_text(encoding="utf-8")) if checkpoints_path.exists() else {}
        if not isinstance(checkpoints, dict):
            raise PilotError("Invalid embedding checkpoints; existing state was not discarded")
        for task in tasks:
            cached = checkpoints.get(task["identity"])
            if cached is not None:
                if not isinstance(cached, dict) or cached.get("status") not in {"success", "failed", "reserved"}:
                    raise PilotError("Invalid embedding checkpoint status")
                if cached["status"] == "success":
                    normalize_vector(cached.get("vector"), args.dimensions)
        ledger = RequestLedger(args.cache_dir / "text-request-ledger.json", limits)
        attempted, stop_reason = 0, None
        for task in tasks:
            identity = task["identity"]
            cached = checkpoints.get(identity)
            if cached and (cached["status"] == "success" or not args.retry_failed):
                continue
            if attempted >= args.max_requests:
                stop_reason = "Per-run request cap reached; remaining documents stay pending"
                break
            try:
                reservation = ledger.reserve(identity, task["tokens_reserved"])
            except QuotaStop as error:
                stop_reason = str(error)
                break
            attempted += 1
            if cached is not None:
                archive_checkpoint(args.cache_dir / "embedding-checkpoint-history.jsonl", identity, cached)
            record = {"status": "reserved", "model": args.model, "dimensions": args.dimensions,
                      "protocol_version": PROTOCOL_VERSION, "prefix": PREFIX, "content_hash": task["content_hash"]}
            checkpoints[identity] = record
            atomic_json(checkpoints_path, checkpoints)
            usage = {}
            try:
                vector, usage = validate_response(transport(args.model, key, task["body"]), args.dimensions)
                checkpoints[identity] = {**record, "status": "success", "vector": vector,
                                         "completed_at": datetime.now(timezone.utc).isoformat()}
                ledger.finish(reservation, "success", usage)
            except (PilotError, TypeError, KeyError, OSError) as error:
                failure = str(error) if isinstance(error, PilotError) else "Invalid or unavailable embedding response"
                checkpoints[identity] = {**record, "status": "failed", "error": failure}
                ledger.finish(reservation, "failed", usage)
                # Includes 429: never retry automatically, switch model, or proceed after failure.
                stop_reason = failure
            atomic_json(checkpoints_path, checkpoints)
            if stop_reason:
                break
        by_id = {doc["id"]: doc for doc in docs}
        observations, statuses = {}, Counter()
        for task in tasks:
            cached = checkpoints.get(task["identity"])
            statuses[cached["status"] if cached else "pending"] += 1
            if not cached or cached["status"] != "success":
                continue
            doc = by_id[task["document_id"]]
            observations[doc["id"]] = {"vector": normalize_vector(cached["vector"], args.dimensions),
                                      "request_identity": task["identity"],
                                      "provenance": {name: doc.get(name) for name in (
                                          "country", "year", "channel", "source", "source_group", "url",
                                          "published_at", "language", "translation_provenance", "content_hash")}}
        result = {"mode": "private embedding calibration", "api_calls_this_run": attempted,
                  "quota_basis": "local calibration ceilings; provider quotas unverified" if args.local_pilot_budget else "configured project quotas",
                  "billing_basis": "User-declared free account; billing state is not verified by this program",
                  "local_scope": limits.project, "local_limits": {"rpm": limits.rpm, "rpd": limits.rpd, "tpm": limits.tpm},
                  "model": args.model, "dimensions": args.dimensions, "prefix": PREFIX,
                  "protocol_version": PROTOCOL_VERSION, "request_statuses": dict(statuses),
                  "selection": selection, "stop_reason": stop_reason, "channel_weights": None,
                  "observations": observations, "profiles": aggregate_channels(docs, observations, args.dimensions),
                  "note": "Separate-channel experimental representations only; no combined national vector, distance, score, or automatic atlas export. Free-tier assertion does not verify project billing."}
        atomic_json(args.cache_dir / "embedding-pilot-results.json", result)
        return {key: value for key, value in result.items() if key not in {"observations", "profiles"}}


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--input", required=True, type=Path)
    result.add_argument("--model", default=DEFAULT_MODEL)
    result.add_argument("--dimensions", type=int, choices=DIMENSIONS, default=3072)
    result.add_argument("--cache-dir", type=Path, default=ROOT / ".cache")
    result.add_argument("--env-file", type=Path, default=ROOT / ".env")
    result.add_argument("--execute", action="store_true")
    result.add_argument("--local-pilot-budget", action="store_true", help="Use bounded local ceilings when provider quotas are unknown; free-tier confirmation is still required")
    result.add_argument("--retry-failed", action="store_true", help="Explicitly retry failed or uncertain requests; every attempt counts")
    for name, default in (("rpm", 6), ("rpd", 450), ("tpm", 10000), ("source-cap", 5),
                          ("max-documents", 12), ("max-requests", 12)):
        result.add_argument("--" + name, type=int, default=default)
    return result


def main() -> int:
    args = parser().parse_args()
    try:
        load_env(args.env_file)
        summary = run(args)
    except (PilotError, OSError, json.JSONDecodeError) as error:
        print(f"Embedding pilot stopped: {error}")
        return 2
    print(json.dumps(summary, indent=2))
    return 2 if summary.get("stop_reason") else 0


if __name__ == "__main__":
    raise SystemExit(main())
