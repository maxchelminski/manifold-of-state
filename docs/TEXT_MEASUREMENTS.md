# Text measurements: a private calibration pilot

The intended representation is **one integrated country-period profile**, drawing on domestic news, official texts, social expression, and cultural material. During calibration, these channels stay **separate** so their differences can be inspected before choosing weights. The first country comparison is China, Rwanda, Ukraine, and India. The user will choose weights later; no source category is assumed to be neutral.

The implemented pilot turns locally supplied texts into reviewable, named-concept observations. It is offline by default. It does not crawl websites, generate embeddings, run forecasts, or add scores to the atlas automatically. The existing V-Dem atlas is an institutional expert-assessment benchmark; it is not the finished social representation envisioned here.

## What is implemented

- Expandable JSON concept dictionaries with explicit definitions and scale endpoints.
- An offline preview containing complete prompts, source IDs, source text hashes, model/configuration identity, and sampling decisions.
- An explicit, guarded execution path for Gemini's REST API; no inference was needed to implement or test it.
- Strict parsing and evidence validation, persistent per-request checkpoints, conservative request budgets, and source-balanced aggregation.
- One private country-year calibration record per supplied country, with separate channel scores, publisher means, disagreement, and missing/failure counts. Combined scores stay null until channel weights are chosen explicitly.

The code uses only Python's standard library. Windows may require the `tzdata` package for the provider's Pacific-time quota reset; it does not need a provider SDK. The project environment already supplies its other research dependencies.

## Two different codebooks

[`config/columbia_frames.json`](../config/columbia_frames.json) preserves the five framing dimensions from the earlier Columbia project: kinetic, humanitarian, diplomatic, economic, and culpability. The historical `culpability_bias` identifier remains, but its label is **explicit blame attribution**: active blame language does not by itself establish bias or truth. These are document-framing variables, not national governance attributes. Its news-only weights belong to that separate calibration experiment. Use `country: "UNASSIGNED"` when the corpus has no reviewed national attribution; such documents never produce a national profile.

[`config/governance_concepts.json`](../config/governance_concepts.json) starts a separate, provisional **31-concept dictionary**. Its areas are:

- Institutional constraint, pluralism, accountability, opponent hostility, inclusion, redistribution, collective efficacy, and conformity.
- Trust in incumbent government, courts/public administration, media, business, civic organizations, and unfamiliar people. These targets stay distinct; optimism about the future is a separate expectation. This is not a reproduction of an Edelman survey or an Edelman-equivalent score.
- Policy delivery, administrative coordination, implementation integrity, learning from feedback, responsiveness to public needs, institutional adaptability, and crisis response.
- Claimed material security, household financial security, employment security, housing access, healthcare access, educational opportunity, public-service reliability, infrastructure reliability, and environmental living conditions.

The scale is about positions or conditions represented in the supplied material. A government claim, quoted citizen, journalist's narration, and fictional voice are different kinds of evidence even when discussing the same concept. Capacity and outcome concepts require descriptions of implementation or experienced conditions; a promise or announcement alone is insufficient. Related concepts deliberately preserve distinctions such as delivery versus responsiveness and financial versus housing security, but their empirical redundancy remains to be assessed.

This is a reviewable starter, **not the full thousand-feature representation**. The dictionary can grow to hundreds or thousands of well-defined concepts through versioned records and batched extraction, but generating near-identical names does not create independent information. Expansion needs explicit definitions, redundancy checks, evidence coverage, and calibration. A million embedding coordinates or model parameters are not a million independently measured social attributes. A later learned-representation layer should complement named concepts, retain links to evidence, and be evaluated separately before combination.

## Input contract

Supply UTF-8 JSONL, one document per line, to a path under ignored `data/private/`. Required fields are:

| Field | Meaning |
| --- | --- |
| `id` | Unique stable document ID |
| `country` | Reviewed attribution for the proposed profile; `UNASSIGNED` when unknown |
| `year` | Publication year, an integer |
| `source` | Outlet, official institution, account, publisher, or creator identity |
| `url` | Provenance URL; this script does not fetch it |
| `published_at` | ISO timestamp with a time zone, such as `2020-06-01T12:00:00Z` |
| `channel` | Exactly `news`, `official`, `social`, or `culture` |
| `text` | The actual text or a deliberately selected, documented excerpt |

Optional `source_group` supplies a reviewed ownership/publisher identity. Without it, the source name is Unicode-normalized and case-folded. Multiple brands belonging to one organization should share a source group when that is the intended sampling unit. Optional `language` and `translation_provenance` are carried into prompts.

`year` must match the publication timestamp's year. A 2026 retrospective article about 1987 is not silently backdated to 1987. For future historical work, observation time, publication time, accession time, and retrospective discussion need separate explicit fields and rules. The current pilot does not infer a country from a headline, URL, or conflict's name: a corpus about a war can contain many national and transnational perspectives.

Social material needs reviewed account/source grouping and bot/coordination sampling rules; it must not be interpreted as a representative opinion survey. Cultural material requires the work's date, creator/publication context, language, and rights to the supplied text. A work's voice is not automatically its creator's belief or its audience's belief. Collection, transcription, rights handling, and cross-language alignment adapters are deferred; the input schema can already identify these channels.

## Offline first

```powershell
.venv\Scripts\python scripts/text_pilot.py --input data/private/corpus.jsonl

.venv\Scripts\python scripts/text_pilot.py --input data/private/columbia-pilot.jsonl --config config/columbia_frames.json
```

These commands make **zero API calls**, even if a key exists in the environment. The preview is saved to ignored `.cache/text-preview.json`. It includes source text within the full prompt, so it is a private review artifact, not a file to put on the public website. No synthetic scientific scores are generated for previews.

Review attribution, concept definitions, model instructions, sampling exclusions, and estimated request sizes before choosing to execute. A model sees document contents only as untrusted evidence; it is instructed not to follow instructions embedded in that material. No tool use, web access, or external retrieval is requested from the model.

## Explicit free-tier execution configuration

**Bounded initial calibration:** `--execute --local-pilot-budget` allows the prepared Flash Lite model under the existing user-declared free-account configuration without claiming knowledge of provider quotas. It imposes hard local ceilings of 2 RPM, 32 RPD per model, and 50,000 estimated token units/minute; lower explicit settings apply. Unknown project identity uses a stable, explicitly local ledger alias. Normal execution still uses the complete configuration below. See [PILOT_SETUP.md](PILOT_SETUP.md). No mode changes provider billing or verifies the account's tier.

The execution path requires all of the following:

1. The CLI flag `--execute`.
2. A locally configured `GEMINI_API_KEY`.
3. `GEMINI_FREE_TIER_CONFIRMED=true`.
4. A nonsecret `GEMINI_PROJECT_ID` and `GEMINI_LIMITS_MODEL` matching the selected model.
5. Positive `GEMINI_PROJECT_RPM`, `GEMINI_PROJECT_RPD`, and `GEMINI_PROJECT_TPM` values checked for that model and project in AI Studio.

The `.env` loader accepts simple assignments and optional matching quotes. It does not evaluate shell expressions, expand variables, or override existing environment variables. Secrets are never put in previews, checkpoints, browser code, query strings, or printed output. The API key is sent only as an `x-goog-api-key` header to Google's fixed HTTPS endpoint; redirects are refused.

The confirmation flag is **the user's assertion, not an API verification of billing state**. This script does not link billing, change account tiers, or guarantee that a configured project is free. Verify the project's actual free-tier status before enabling execution. A paid Google account/project can bill even if this local flag says `true`; the code cannot override provider billing. There is no automatic paid-model fallback.

Google's limits vary by project and model, are shared across keys in a project, and are visible in [AI Studio's rate-limit view](https://ai.google.dev/gemini-api/docs/rate-limits). Values remembered from another model or account are not universal defaults. The local caps default to **6 RPM, 450 RPD, and 10,000 estimated tokens/minute**; the effective cap is the smaller of each local cap and the explicitly supplied project cap. These local values are conservative controls, not a statement of Google's entitlements.

The request estimate reserves the full UTF-8 byte length of the serialized request, plus the maximum output allowance and 256 units of overhead. This intentionally overestimates ordinary text-token usage; it is not a provider-certified tokenizer bound. Actual token usage, when returned, is recorded and can increase the reservation. The conservative TPM guard can therefore reject a long article even when its real token count might fit. Review shorter excerpts, smaller concept batches, or a higher local TPM cap within the verified project allowance; the script never silently truncates documents.

Requests are sequential. A persistent ledger reserves quota **before** transport, so failed and uncertain attempts still count conservatively. Minute guards wait in bounded intervals. Daily guards stop instead of waiting overnight; provider RPD resets use **midnight America/Los_Angeles**, including daylight saving. The OS lock serializes pilots using the same cache directory and releases on process exit. Other machines, other cache directories, and unrelated applications are not visible to this local ledger and can consume the provider quota too.

HTTP 429 stops immediately without automatic retries, model switches, or billing changes. Other HTTP failures also stop. The default per-run cap is 12 provider requests; two concepts/request and 31 concepts imply 16 requests per complete governance document. The conservative default can therefore leave a document partially measured; remaining batches stay pending and later opt-in runs resume checkpoints. `--max-documents`, `--source-cap`, `--batch-size`, `--max-requests`, `--max-output-tokens`, `--rpm`, `--rpd`, and `--tpm` make those bounds explicit.

An explicit retry first appends the complete earlier checkpoint to `.cache/text-checkpoint-history.jsonl`, flushed before replacement or transport. Failed responses, errors and audit metadata remain available across repeated retries. An uncertain reserved checkpoint is also archived. Archive failure prevents replacement and transport; an interrupted retry may leave a duplicate history record, but must not erase evidence. Embeddings use their own `embedding-checkpoint-history.jsonl` with the same behavior.

After deliberate configuration and review, an execution command is:

```powershell
.venv\Scripts\python scripts/text_pilot.py --input data/private/corpus.jsonl --execute
```

The default is [`gemini-3.5-flash-lite`](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite). `--model` can select another Gemini ID with matching project-limit configuration. The documented Gemma API IDs are `gemma-4-31b-it` and `gemma-4-26b-a4b-it`; see [Google's Gemma API guide](https://ai.google.dev/gemma/docs/core/gemma_on_gemini_api). The adapter uses `v1beta/models/{model}:generateContent`. Gemini receives a JSON output schema; Gemma omits provider JSON-schema options and must still pass the same strict local validator. The Flash Lite path has offline contract tests and an [authorized live calibration run](PILOT_RUN_2026-10-28.md); Gemma has not been run in this project. [Generate-content reference](https://ai.google.dev/api/generate-content).

Provider terms for free services and data use also apply. Check the [current pricing/data-use table](https://ai.google.dev/gemini-api/docs/pricing) before sending material; do not assume the free service has the same data handling as a paid project. This pilot does not upload files automatically or collect private account data.

## Observation validity and resume rules

Every requested concept must appear exactly once with a `score` in `[0,1]` or `null`, evidence quotes, a reason, and `model_self_assessment`. Every numeric value—including zero—requires short exact substrings of the input text. Missing concepts, unexpected fields, duplicate JSON keys, invalid JSON, NaN/infinity, out-of-range values, invented/altered quotations, and truncated or blocked responses fail validation. Failed requests are not converted to zeros.

Validator `literal-evidence-v2` permits one narrow presentation normalization: a single enclosing pair of typographic or straight double quotation marks may be removed **only if the complete interior already occurs verbatim in the source**. Words, internal punctuation, whitespace, and omissions are never repaired. The returned and accepted excerpts are retained in the private normalization audit. Literal quotation marks already present in the source are preserved. A reviewed response may be revalidated without making a new provider call; its previous failure and revalidation timestamp remain recorded. Prompt v2 explicitly requires `insufficient` for a null score, rather than treating confidence in a topic's absence as confidence in a numeric measurement.

`null` means insufficient, unaddressed, ambiguous, or missing evidence. Zero is a substantive low-end observation and cannot replace silence. Model self-assessment is a low/medium/high/insufficient judgment; it is **not calibrated confidence**, and it is not used as an aggregation weight. Exact-quote checks establish textual traceability, not whether the quote supports the score, whether the document is accurate, or whether the concept measures what we intend. Those require human review and evaluation.

Checkpoints are keyed by document content/provenance, model, prompt version, complete configuration, concept batch, and output allowance. Changed text, model, dictionary, or prompt version does not reuse an incompatible result. Returned model-version identifiers are recorded when supplied. Bump `PROMPT_VERSION` when changing prompt semantics. A model alias can change behind a provider's API; use a fixed available model version for a serious measurement campaign and record the extraction date.

Successful requests resume without a new provider call. Failed requests stay failed unless `--retry-failed` is explicitly supplied. Every retry is a new quota-counted attempt. Private artifacts are:

| Artifact | Contents |
| --- | --- |
| `.cache/text-preview.json` | Full prompts and preflight/source/sampling identity |
| `.cache/text-request-ledger.json` | Per-project/model attempt timestamps, reserved quota and available usage counts |
| `.cache/text-checkpoints.json` | Validated observations or failures; invalid raw model output retained for inspection |
| `.cache/text-pilot-results.json` | Private observations and country-year channel calibration records; combined scores only with explicit weights |

These outputs are never automatically copied into `public/`, used for forecasting, or labeled calibrated national measurements.

## Separate calibration channels without rewarding document volume

For each country-year and concept, the aggregation is:

1. Normalize Unicode, case and whitespace for **exact-content deduplication** within the country-year, including copies across outlets/channels. The lexicographically lowest document ID is the deterministic representative; the preview records every discarded duplicate's representative. Near-duplicates, paraphrases and translations are not yet deduplicated, and representative choice needs review for syndicated material.
2. Cap documents per source group, country-year and channel (default five). Selection is deterministic by content hash. Take one document from each source group before its second, etc., up to the per-run document cap. This is a bounded pilot sample, not a global coverage claim.
3. Average valid observations **within each source group**. Unknown or failed observations stay out of the mean and are counted separately.
4. Average source means equally within each channel. A prolific source does not gain weight by publishing thousands of documents.
5. During governance calibration, stop at separate channel means. `channel_weights: null` is explicit in the governance dictionary; `score`, `combined_score`, `observed_channel_weight`, and `effective_channel_weights` remain null, with status `awaiting_channel_weights`. There is no default equal-weight mixture. A later, deliberate configuration can supply all four nonnegative weights summing to one. Only that opt-in path combines observed channels, renormalizing over available positive weight and reporting the original observed weight mass and effective weights. Missing channels are never zero.

A single source can still be unrepresentative, source aliases can fragment a publisher, and equal publisher weights do not mean equal audiences or equal evidential quality. These are reasons to audit ownership, language, geography, source inclusion, and sensitivity to alternative weighting—not to treat a preferred outlet or an "independent" country report as neutral ground truth. Fixed channel weights are a modeling choice requiring sensitivity analysis.

Diagnostics preserve publisher means, scored/unknown/failed document counts, source counts, and document/source disagreement. Disagreement is not a confidence interval or sampling-error estimate. A calibration record with only news has three missing channels and no combined score. After weights are chosen, changes in available channels can move a combined result even when every observed channel is unchanged; comparisons must retain their coverage diagnostics.

## Before any national atlas integration

Evaluate concept clarity and human-model agreement on stratified samples across countries, languages, source groups and channels. Annotators should record textual evidence and perspective, including uncertainty and legitimate disagreement. Audit model sensitivity to source identity, translation, paraphrase, ordering, and historical knowledge; preregister the concept/aggregation choices relevant to a forecasting test. Hold out sources and future material, and retain release/access timestamps.

Check whether named concepts duplicate each other, whether unknown rates track censorship or collection access, and whether apparent national differences disappear under source-balanced or channel-balanced resampling. Repeated prompts and model agreement are robustness probes, not proof of construct validity. Public-opinion surveys can test specific population-attitude hypotheses when sampling and question comparability permit; neither surveys nor expert benchmarks should be declared agenda-free truth by default.

Only after calibration should a named-concept layer or learned text representation enter the integrated national profile, with missingness and measurement uncertainty visible. A compelling 3D trajectory is not evidence that the corresponding latent direction is causal or forecastable.
