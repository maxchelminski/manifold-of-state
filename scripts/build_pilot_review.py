"""Build a private, script-free evidence review page from actual local pilot artifacts."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from html import escape
import json
import math
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

ROOT = Path(__file__).resolve().parents[1]


class ReviewError(ValueError):
    pass


def html(value):
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False)
    return escape(value, quote=True)


def safe_url(value):
    if not isinstance(value, str) or any(ord(char) < 32 for char in value):
        return None
    try:
        parsed = urlsplit(value)
        if parsed.scheme not in {"https", "http"} or not parsed.hostname or parsed.username or parsed.password:
            return None
        if any(key.lower() in {"key", "api_key", "apikey", "token", "access_token", "authorization"}
               for key, _ in parse_qsl(parsed.query)):
            return None
    except ValueError:
        return None
    return value


def read_documents(path):
    documents, identifiers = [], set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        document = json.loads(line)
        if not isinstance(document, dict) or not isinstance(document.get("id"), str) or not isinstance(document.get("text"), str):
            raise ReviewError("Invalid document structure")
        if document["id"] in identifiers:
            raise ReviewError("Duplicate source document identifier")
        identifiers.add(document["id"])
        documents.append(document)
    return documents


def publication_date(document):
    precision = document.get("date_precision")
    if precision == "year":
        return f"{document.get('year', 'Unknown')} (year precision; not an exact publication date)"
    if precision == "month":
        return f"{str(document.get('published_at', 'Unknown'))[:7]} (month precision)"
    return str(document.get("published_at", "Publication date unavailable"))


def review_flag_map(payload):
    if payload is None:
        return {}
    flags = payload.get("flags") if isinstance(payload, dict) else None
    if not isinstance(flags, list):
        raise ReviewError("Review flags must contain a flags array")
    mapped = {}
    for flag in flags:
        if not isinstance(flag, dict) or not all(isinstance(flag.get(key), str) for key in ("document_id", "concept_id", "reason")):
            raise ReviewError("Each review flag needs document_id, concept_id, and reason")
        mapped.setdefault((flag["document_id"], flag["concept_id"]), []).append(flag)
    return mapped


def concept_card(identifier, rubric, item, source_text, flags):
    label = rubric.get("label", identifier)
    if item is None:
        status, score, reason = "missing", "No accepted output", "This concept has no accepted result in this artifact; it is not an inferred null score."
        quotes, assessment = [], None
    else:
        if not isinstance(item, dict) or "score" not in item:
            raise ReviewError("Invalid concept result")
        value = item["score"]
        if value is None:
            status, score = "null", "Null · insufficient evidence"
        elif type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1:
            status, score = "numeric", str(value)
        else:
            raise ReviewError("Invalid concept score")
        reason = item.get("reason", "No reason recorded")
        quotes = item.get("evidence", [])
        assessment = item.get("model_self_assessment")
        if not isinstance(quotes, list) or any(not isinstance(quote, str) for quote in quotes):
            raise ReviewError("Invalid evidence quote structure")
    flag_html = ''.join(f'<div class="audit-flag"><strong>Audit flag · human review pending</strong><p>{html(flag["reason"])}</p></div>' for flag in flags)
    quotes_html = ''.join(f'<div class="quote"><span class="quote-check">{"Exact substring found in supplied text" if quote and quote in source_text else "QUOTE MISMATCH — inspect before use"}</span><blockquote>{html(quote)}</blockquote></div>' for quote in quotes)
    rubric_html = ''
    if rubric:
        rubric_html = f'<details class="rubric"><summary>Read the measurement rubric</summary><p>{html(rubric.get("definition", ""))}</p><p><strong>Low endpoint:</strong> {html(rubric.get("low", "Not supplied"))}</p><p><strong>High endpoint:</strong> {html(rubric.get("high", "Not supplied"))}</p></details>'
    return f'''<section class="concept {status}"><div class="concept-heading"><div><h4>{html(label)}</h4><code>{html(identifier)}</code></div><div class="score"><strong>{html(score)}</strong><span>Uncalibrated document claim<br>Not a country trait</span></div></div>{flag_html}<p class="reason"><strong>Model's reason:</strong> {html(reason)}</p>{quotes_html if quotes else '<p class="no-quotes">No evidence quotations recorded.</p>'}{f'<p class="assessment">Model self-assessment: {html(assessment)}. This is not calibrated confidence.</p>' if assessment else ''}{rubric_html}</section>'''


def render_corpus(corpus, flags):
    documents, result, config = corpus["documents"], corpus["result"], corpus["config"]
    if not config.get("id") or not config.get("version") or (result.get("config_id"), result.get("config_version")) != (config["id"], config["version"]):
        raise ReviewError("The codebook identity and version must match the original result artifact")
    observations = result.get("observations")
    if not isinstance(observations, dict):
        raise ReviewError("Expected full pilot observations")
    identifiers = {document["id"] for document in documents}
    if set(observations) - identifiers:
        raise ReviewError("Result artifact contains observations with no matching supplied source")
    rubric = {concept["id"]: concept for concept in config.get("concepts", [])}
    concept_ids = list(rubric)
    if not concept_ids:
        raise ReviewError("A concept configuration is needed to distinguish missing output from null scores")
    selection = result.get("selection", {})
    excluded = set(selection.get("source_cap_excluded", [])) | set(selection.get("run_cap_deferred", []))
    excluded.update(item.get("id") for item in selection.get("duplicates", []) if isinstance(item, dict))
    states = result.get("request_statuses", {})
    accepted = sum(document["id"] in observations for document in documents)
    complete = sum(set(observations.get(document["id"], {}).get("concepts", {})) >= set(concept_ids) for document in documents)
    parts = [f'''<section class="corpus" id="{html(corpus["id"])}"><div class="corpus-heading"><span class="eyebrow">{html(corpus["scope"])}</span><h2>{html(corpus["label"])}</h2><p><strong>{accepted} of {len(documents)}</strong> documents have accepted output; <strong>{complete}</strong> contain all {len(concept_ids)} requested concept results.</p><p class="run-metadata">Model {html(result.get("model", "unknown"))} · Codebook {html(config["id"])} {html(config["version"])} · Prompt {html(result.get("prompt_version", "unknown"))}</p><div class="counts"><span>Passed requests: {html(states.get("success", 0))}</span><span>Failed: {html(states.get("failed", 0))}</span><span>Pending: {html(states.get("pending", 0))}</span><span>Uncertain: {html(states.get("reserved", 0))}</span></div></div>''']
    for index, document in enumerate(documents, 1):
        observation = observations.get(document["id"])
        title = document.get("title") or f'{document.get("source", "Source")} · {document["id"]}'
        if observation is not None:
            label = "Accepted output · human review pending"
        elif document["id"] in excluded:
            label = "Not selected for this run"
        elif states.get("failed", 0) and not states.get("pending", 0) and not states.get("reserved", 0):
            label = "No accepted output · run has failed requests"
        else:
            label = "No accepted output · pending, uncertain, or rejected"
        source_url = safe_url(document.get("url"))
        link = f'<a href="{html(source_url)}" target="_blank" rel="noopener noreferrer">Open the original source ↗</a>' if source_url else '<span>Original-source link unavailable or unsupported</span>'
        metadata = ''.join(f'<div><dt>{html(name)}</dt><dd>{html(value)}</dd></div>' for name, value in (
            ("Source / publisher", document.get("source", "Unknown")),
            ("Country attribution", document.get("country", "UNASSIGNED")),
            ("Channel", document.get("channel", "Unknown")),
            ("Publication", publication_date(document)),
            ("Language", document.get("language", "Not recorded")),
        ))
        notes = ''.join(f'<p class="source-note"><strong>{html(name)}:</strong> {html(document[key])}</p>' for key, name in (
            ("date_basis", "Publication-date basis"), ("publication_timestamp_note", "Timestamp note"),
            ("event_period_note", "Event-period note"), ("translation_provenance", "Translation provenance"),
            ("document_perspective", "Recorded source perspective"), ("publisher_context", "Publisher context"),
        ) if document.get(key))
        source = f'<details class="source-body"><summary>Read the supplied source text · {len(document["text"]):,} characters</summary><div class="source-text">{html(document["text"])}</div></details>'
        content = ''
        if observation is not None:
            concepts = observation.get("concepts")
            if not isinstance(concepts, dict):
                raise ReviewError("Invalid accepted concept observations")
            perspectives = observation.get("perspectives_by_batch", [])
            if perspectives:
                content += '<div class="model-perspective"><strong>Model-described perspective · uncalibrated</strong>' + ''.join(f'<p>{html(p)}</p>' for p in perspectives) + '</div>'
            content += ''.join(concept_card(concept_id, rubric[concept_id], concepts.get(concept_id), document["text"], flags.get((document["id"], concept_id), [])) for concept_id in concept_ids)
        else:
            content = '<div class="no-output"><strong>No accepted model observations for this document.</strong><p>This is a missing/rejected processing result, not a set of null concept scores. The source remains available for review; no numeric values have been filled in.</p></div>'
        parts.append(f'''<details class="document"><summary><span class="document-number">{index:02}</span><span class="document-summary"><strong>{html(title)}</strong><small>{html(document.get("country", "UNASSIGNED"))} · {html(document.get("channel", "unknown"))} · {html(label)}</small></span></summary><div class="document-content"><p class="document-id">Document ID: {html(document["id"])}</p><dl class="document-metadata">{metadata}</dl><p class="source-link">{link}</p>{notes}<div class="claim-notice">Every score below is an uncalibrated observation of a claim or framing in this document. A quotation's literal presence does not prove it supports the score. It is not a national trait, population estimate, or independently established fact.</div>{source}{content}</div></details>''')
    parts.append('</section>')
    return ''.join(parts), {"documents": len(documents), "accepted_documents": accepted, "complete_documents": complete}


STYLE = '''
:root{color-scheme:light;font-family:Arial,Helvetica,sans-serif;background:#f3f1e9;color:#243132}*{box-sizing:border-box}body{margin:0}main{max-width:1100px;margin:auto;padding:46px 30px 70px}h1,h2,h3,h4,p{margin:0}h1{font-size:39px;font-weight:500;letter-spacing:-.04em;margin:13px 0 18px}h2{font-size:27px;font-weight:500;letter-spacing:-.03em;margin:9px 0 14px}p{line-height:1.7}a{color:#245e52;text-underline-offset:3px}code,.eyebrow,.document-id,.run-metadata{font-family:Consolas,monospace}.eyebrow{font-size:11px;letter-spacing:.1em;color:#60766b}.intro{max-width:850px;font-size:14px;color:#596867}.warning{margin:25px 0;background:#fbf0d7;border:1px solid #d5b779;border-radius:6px;padding:19px 22px}.warning strong{display:block;font-size:17px;margin-bottom:6px}.warning p{font-size:13px}.audit-summary{margin-top:12px;font-size:13px;font-weight:bold}.navigation{display:flex;gap:20px;margin:25px 0;flex-wrap:wrap;font-size:13px}.corpus{margin-top:42px}.corpus-heading{padding:0 0 22px;border-bottom:1px solid #cbd1c7}.corpus-heading>p{font-size:13px;color:#596867}.run-metadata{font-size:10px!important;margin-top:11px;overflow-wrap:anywhere}.counts{display:flex;gap:14px;flex-wrap:wrap;font-size:11px;color:#65756d;margin-top:16px}.document{border:1px solid #d2d8ce;border-radius:5px;background:#fcfcf7;margin-top:14px}.document>summary{padding:19px 22px;display:flex;gap:17px;cursor:pointer;list-style:none}.document>summary::before{content:'+';color:#60766b;font-size:18px}.document[open]>summary::before{content:'−'}.document-number{font:12px Consolas,monospace;color:#809286;padding-top:2px}.document-summary strong{font-weight:500;font-size:15px;line-height:1.5}.document-summary small{display:block;font-size:11px;line-height:1.6;color:#6b756f;margin-top:6px}.document-content{padding:0 27px 27px;border-top:1px solid #e2e6db}.document-id{font-size:10px;color:#7d8d80;margin-top:20px;overflow-wrap:anywhere}.document-metadata{display:grid;grid-template-columns:1fr 1fr;gap:12px 25px;font-size:12px}.document-metadata dt{color:#718074;font-size:10px;margin-bottom:5px}.document-metadata dd{margin:0;line-height:1.5}.source-link{font-size:12px;margin:16px 0}.source-note{font-size:11px;color:#68756b;margin:8px 0}.claim-notice{font-size:12px;line-height:1.7;background:#f2f1e6;border-left:3px solid #b6ab7d;padding:14px 17px;margin:20px 0}.source-body{margin:21px 0;border:1px solid #d9e0d2;border-radius:4px}.source-body>summary{padding:13px 15px;font-size:12px;cursor:pointer;color:#3d6b58}.source-text{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.8;padding:18px 22px;font-family:Georgia,serif;font-size:14px;max-height:600px;overflow:auto;border-top:1px solid #d9e0d2}.model-perspective{font-size:12px;background:#edf2eb;padding:15px 18px;margin:22px 0}.model-perspective p{margin-top:6px;color:#5b6c60}.concept{padding:24px 0;border-top:1px solid #d8dfd1}.concept-heading{display:flex;justify-content:space-between;gap:20px}.concept-heading h4{font-size:16px;font-weight:500;line-height:1.4}.concept-heading code{display:block;font-size:10px;color:#83927e;margin-top:7px;overflow-wrap:anywhere}.score{text-align:right;min-width:160px}.score>strong{font:20px Consolas,monospace;color:#355946;font-weight:400}.score>span{display:block;font-size:9px;line-height:1.6;color:#7e886e;margin-top:6px}.null .score>strong,.missing .score>strong{font-size:13px;color:#8b774c}.reason{font-size:13px;color:#52634f;margin-top:18px}.reason>strong{font-weight:500}.quote{margin-top:17px}.quote-check{font-size:9px;color:#7b8c72;text-transform:uppercase;letter-spacing:.04em}blockquote{font-family:Georgia,serif;font-size:15px;line-height:1.7;color:#364b38;margin:9px 0;padding:12px 17px;border-left:2px solid #aebf9e;background:#f4f6ed;white-space:pre-wrap;overflow-wrap:anywhere}.assessment,.no-quotes{font-size:10px;color:#7c8873;margin-top:14px}.rubric{margin-top:17px;color:#69775f;font-size:11px}.rubric summary{cursor:pointer}.rubric p{margin-top:10px}.audit-flag{border:1px solid #d3aa71;background:#fcf0df;border-radius:4px;padding:13px 16px;margin-top:17px}.audit-flag strong{font-size:12px;color:#8c6134}.audit-flag p{font-size:12px;margin-top:7px;color:#795f43}.no-output{margin:25px 0 0;padding:20px;border:1px dashed #c3ad8d;background:#f7f0e7;font-size:13px}.no-output p{color:#81725b;margin-top:9px}.footer{border-top:1px solid #cbd1c7;margin-top:35px;padding-top:20px;color:#7b8a79;font-size:10px;line-height:1.8}@media(max-width:650px){main{padding:28px 15px}h1{font-size:30px}.document>summary{padding:17px 13px;gap:10px}.document-content{padding:0 16px 18px}.document-metadata{grid-template-columns:1fr}.concept-heading{flex-direction:column;gap:12px}.score{text-align:left;min-width:0}.score>span br{display:none}.document-summary strong{font-size:13px}.document-number{display:none}.source-text{padding:15px}.warning{padding:17px}.counts{gap:10px}}
'''


def build_page(corpora, audit=None):
    flags = review_flag_map(audit)
    sections, counts = [], []
    for corpus in corpora:
        section, info = render_corpus(corpus, flags)
        sections.append(section); counts.append(info)
    flag_count = sum(len(items) for items in flags.values())
    navigation = ''.join(f'<a href="#{html(corpus["id"])}">{html(corpus["label"])}</a>' for corpus in corpora)
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"><meta name="referrer" content="no-referrer"><title>Private pilot evidence review</title><style>{STYLE}</style></head><body><main><span class="eyebrow">STATE SPACE / PRIVATE CALIBRATION REVIEW</span><h1>Review the evidence.</h1><p class="intro">Actual source material and accepted model observations from the local pilot. This page is a private reading aid. It contains no scripts, external styles, tracking, or automatic network requests; original-source links open only when you choose them.</p><div class="warning"><strong>Uncalibrated outputs. Human review is pending.</strong><p>Literal quotation checks establish traceability, not whether evidence supports a score. Inspect the source, viewpoint, time period, rubric, and quoted passage before accepting any interpretation. No score here is a country trait, population estimate, causal finding, or validated national measurement. Raw model outputs are preserved unchanged.</p>{f'<p class="audit-summary">{flag_count} audit flag(s) need review; notes appear beside the original measurements.</p>' if flag_count else ''}</div><nav class="navigation" aria-label="Review corpora">{navigation}</nav>{''.join(sections)}<p class="footer">Private generated review · {html(datetime.now(timezone.utc).isoformat())}<br>Source texts and measurements remain under .cache/. Only aggregate processing status belongs in the public Evidence view. No scores are written back, and this page cannot approve, edit, or export observations.</p></main></body></html>''', counts


def validate_output_path(path):
    resolved = path.resolve()
    if not resolved.is_relative_to((ROOT / ".cache").resolve()) or resolved.suffix.lower() != ".html":
        raise ReviewError("Private review HTML must remain inside this repository's .cache directory")
    return resolved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--columbia-input", type=Path, default=ROOT / ".cache/columbia-pilot.jsonl")
    parser.add_argument("--columbia-results", type=Path, default=ROOT / ".cache/columbia-text-results.json")
    parser.add_argument("--columbia-config", type=Path, default=ROOT / "config/columbia_frames.json")
    parser.add_argument("--country-input", type=Path, default=ROOT / ".cache/country-pilot.jsonl")
    parser.add_argument("--country-results", type=Path, default=ROOT / ".cache/country-text-results.json")
    parser.add_argument("--country-config", type=Path, default=ROOT / "config/history/governance_bootstrap.v1.0.0.json")
    parser.add_argument("--review-flags", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/pilot-review.html")
    args = parser.parse_args()
    try:
        output = validate_output_path(args.output)
        corpora = []
        for prefix, label, scope in (("columbia", "Columbia framing calibration", "UNASSIGNED · NO NATIONAL ATTRIBUTION"),
                                     ("country", "First country-source calibration", "ATTRIBUTED SOURCE EXCERPTS · NOT NATIONAL TRAITS")):
            corpora.append({"id": prefix, "label": label, "scope": scope,
                "documents": read_documents(getattr(args, prefix + "_input")),
                "result": json.loads(getattr(args, prefix + "_results").read_text(encoding="utf-8")),
                "config": json.loads(getattr(args, prefix + "_config").read_text(encoding="utf-8"))})
        audit = json.loads(args.review_flags.read_text(encoding="utf-8")) if args.review_flags else None
        page, counts = build_page(corpora, audit)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".html.part")
        temporary.write_text(page, encoding="utf-8")
        temporary.replace(output)
    except (OSError, ValueError, KeyError, TypeError):
        print("Private review was not generated; inspect the local document/result/configuration inputs.")
        return 2
    print(json.dumps({"private_review": ".cache/" + output.name, "corpora": counts,
                      "human_review": "pending", "api_calls": 0}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
