# Document embeddings: private, separate-channel calibration

The intended state representation combines many named concepts with learned coordinates. This adapter prepares the learned-representation side without pretending that thousands of coordinates are thousands of independently interpretable social attributes. The global atlas remains an indicator-based representation. The separate **Text space** tab now uses these embeddings to position four country-channel profiles; [TEXT_ATLAS.md](TEXT_ATLAS.md) documents its aggregation, shared projection and export boundary. No document embeddings enter the global institutional coordinates.

`scripts/embedding_pilot.py` reads the same provenance-bearing JSONL as the [concept pilot](TEXT_MEASUREMENTS.md). The default operation is offline, even when a key is configured. It produces complete request previews, not synthetic vectors. The provider path has offline contract tests using explicitly synthetic test fixtures. An authorized live run on 28 October 2026 returned 20 validated 3,072-dimensional document vectors; see the [run report](PILOT_RUN_2026-10-28.md) for corpus and interpretation limits.

## Model and request contract

The adapter currently supports `gemini-embedding-2`. It requests **3,072 dimensions per document** by default, with explicit `--dimensions 768` or `1536` alternatives. It uses the clustering instruction prefix `task: clustering | query: ` consistently, and does not send a `taskType` field. Google documents these dimensions, the prefix, and an 8,192-token input limit in its [embedding guide](https://ai.google.dev/gemini-api/docs/embeddings).

Each document is sent separately to the fixed HTTPS `models/gemini-embedding-2:embedContent` REST endpoint, with `embedContentConfig.outputDimensionality` and `embedContentConfig.autoTruncate: false`. The key is sent only in the `x-goog-api-key` header. Redirects are refused. The expected result is one `embedding.values` array; see the [REST reference](https://ai.google.dev/api/embeddings).

The preview records the prefixed input's UTF-8 byte length. Inputs above 8,192 bytes are blocked locally as a conservative guard, even if a provider tokenizer might accept them. This is not a provider-certified token count. The provider must also reject oversized input because automatic truncation is disabled. The script neither truncates nor chunks documents silently: select a shorter documented excerpt, or design and review a separate chunking protocol. Previewing oversized text is permitted and visibly marked blocked; execution refuses the run before any request.

Vectors must have exactly the requested length, contain only finite numbers, and have nonzero magnitude. Each accepted vector is L2-normalized locally. Incorrect lengths, booleans, strings, NaN/infinity, zero vectors, and reported truncation are rejected. These checks validate the transport representation, not semantic validity or cross-language comparability.

## Preview with zero calls

```powershell
.venv\Scripts\python scripts/embedding_pilot.py --input data/private/corpus.jsonl

# Existing eight-document Columbia framing calibration sample, when present locally:
.venv\Scripts\python scripts/embedding_pilot.py --input .cache/columbia-pilot.jsonl
```

The private preview is `.cache/embedding-preview.json`. It contains source text inside request bodies and should remain ignored. The Columbia corpus has `country: "UNASSIGNED"`; document representations can be reviewed, but it cannot silently become evidence for a national profile.

## Separate model quota configuration

For an initial bounded calibration, `--execute --local-pilot-budget` uses explicit local ceilings instead of claiming verified provider quotas. It still requires the key and the user-declared free-account assertion. The hard limits are 2 RPM, 32 RPD per model, and 50,000 estimated token units/minute, with lower settings honored; the existing twelve-request run cap also remains. Unknown project identity has a stable local ledger alias. Normal execution requires the complete embedding-specific settings below. See [PILOT_SETUP.md](PILOT_SETUP.md).

Future execution requires `--execute` plus all of these local settings:

```dotenv
GEMINI_API_KEY=your-local-secret
GEMINI_PROJECT_ID=your-project-id
GEMINI_FREE_TIER_CONFIRMED=true
GEMINI_EMBEDDING_LIMITS_MODEL=gemini-embedding-2
GEMINI_EMBEDDING_RPM=
GEMINI_EMBEDDING_RPD=
GEMINI_EMBEDDING_TPM=
```

Fill the three blank limits from the embedding model's actual project quota in AI Studio. **Flash-Lite's limits do not configure embedding quotas.** Google lists an embedding free tier in its [pricing table](https://ai.google.dev/gemini-api/docs/pricing), but entitlement and limits are project-specific; consult its [rate-limit documentation](https://ai.google.dev/gemini-api/docs/rate-limits). The confirmation flag is the user's assertion, not a verification of billing state. This program does not create billing accounts, change tiers, or guarantee a configured paid project cannot incur charges. Provider free-service data-use terms still apply to supplied material.

The effective limits are the smaller of the explicit embedding project limits and the local defaults: 6 requests/minute, 450 requests/day, and 10,000 estimated input-token units/minute. These are local caps, not claimed provider entitlements. Serialized UTF-8 request bytes plus 256 overhead units are reserved conservatively; returned input usage can increase that reservation.

The concept and embedding adapters share `.cache/text-request-ledger.json` and its lock to avoid lost updates. Quota accounting is separated by project and model. Reservations are persisted before transport; failed and uncertain attempts count. An uncertain embedding checkpoint requires `--retry-failed` before another attempt. Other processes using another cache directory or machine remain outside this local accounting.

An execution run is capped at **12 requests**; `--max-requests` may lower that bound but cannot raise it. HTTP 429 and other provider/validation failures stop immediately. There are no automatic retries or model fallbacks. Minute guards wait in bounded intervals; daily guards stop until a later deliberate run. Daily resets use midnight America/Los_Angeles, matching the shared helper.

After a separately authorized review and configuration, an execution command would be:

```powershell
.venv\Scripts\python scripts/embedding_pilot.py --input data/private/corpus.jsonl --execute --max-requests 4
```

No execution command was needed to build the adapter or produce its preview.

## Source-balanced channels, no implicit national mixture

The shared document selector performs normalized exact-content deduplication, a reviewed publisher/source-group cap, and deterministic round-robin selection. Near-duplicates, translations, source aliases, audience representativeness, and language balance still require research work.

For each country-year, the adapter:

1. Normalizes each valid document vector.
2. Averages document vectors within each publisher and channel.
3. Averages publisher means equally within that channel, then normalizes the resulting channel centroid.
4. Retains four separate channels: news, official, social, and culture. Missing or directionless channels are `null`, with counts and reasons recorded. Publisher means and equal within-channel weights remain inspectable.

Publishing more documents does not give one publisher more total weight in its channel. This is a transparent aggregation choice, not proof that publishers are representative or equally reliable. Cancellation or dispersed document vectors also require inspection; a centroid loses information about within-channel variation.

**Channel weights remain unselected.** The output sets `combined_vector`, `combined_score`, and `joint_distance` to `null`; it never concatenates channels and silently treats them as a unified metric. Four observed channels at 3,072 coordinates each store **12,288 embedding coordinates**, not 12,288 validated social concepts. A later joint metric needs explicit channel weights, block scaling, missingness rules, and sensitivity analysis. Named concept vectors remain a complementary, interpretable representation.

## Checkpoints and provenance

| Artifact | Purpose |
| --- | --- |
| `.cache/embedding-preview.json` | Complete offline requests and preflight decisions; zero generated vectors |
| `.cache/embedding-checkpoints.json` | Successful normalized document vectors, failures, or uncertain reservations |
| `.cache/embedding-pilot-results.json` | Private document vectors and separate-channel calibration profiles |
| `.cache/text-request-ledger.json` | Shared project/model quota reservation history |

Content, model ID, dimensionality, task prefix, and adapter protocol version determine cache identity. Reassigning country/source metadata reuses the same content embedding but rebuilds provenance-bearing profiles from current input assignments. Changing actual text, model, dimensions, prefix, or protocol never reuses an incompatible vector. Successful vectors are validated again before resume; corrupt checkpoints are not silently discarded. Model aliases can change over time, so serious campaigns should additionally pin an available immutable model version and record provider/version evidence when that is supported.

No artifacts are automatically copied into `public/`, used in the existing forecast, or advertised as calibrated national measurements. The first intended country comparison remains China, Rwanda, Ukraine, and India, with news/official/social/cultural channels inspected separately before choosing weights.
