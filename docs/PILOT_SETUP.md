# Enable the first API pilot locally

The website works without a key. API setup is only needed to generate new named-concept scores or document embeddings. Both adapters have been tested offline; **no live provider calls have been made**.

1. Copy `.env.example` to `.env` in the repository root if a local file does not already exist. `.env` is ignored by Git. Keep the key there, not in chat or any `VITE_` variable.
2. In [Google AI Studio](https://aistudio.google.com/), choose your intended free-tier project and create or retrieve its API key. Record its project ID and check the model-specific limits. The local confirmation flag cannot verify Google's billing configuration.
3. Fill `GEMINI_API_KEY`, `GEMINI_PROJECT_ID`, and `GEMINI_FREE_TIER_CONFIRMED`. Set the last value to `true` only after verifying that project is on the intended free tier.
4. For named concepts, fill `GEMINI_LIMITS_MODEL` and the three `GEMINI_PROJECT_*` quota fields using that exact generation model's limits. The prepared default is `gemini-3.5-flash-lite`; actual availability and quota must come from your account.
5. For embeddings, independently fill `GEMINI_EMBEDDING_LIMITS_MODEL` and its three quota fields. The supported embedding model is `gemini-embedding-2`. Generation quotas must not be substituted for embedding quotas.

The prepared local review artifacts are:

- `.cache/columbia-pilot.jsonl`: eight source-balanced calibration articles, with national attribution deliberately unset.
- `.cache/text-preview.json`: 24 proposed requests using the original five framing concepts.
- `.cache/embedding-preview.json`: eight proposed 3,072-dimensional embedding requests.

These contain supplied article text and remain private. Review the sources and request contents before executing. The earlier Columbia scores are separate reference predictions, not human labels or prompt inputs. This is a method-calibration sample; the China/Rwanda/Ukraine/India corpus still needs source selection and national attribution.

Preview commands never call the provider:

```powershell
.venv\Scripts\python scripts/text_pilot.py --input .cache/columbia-pilot.jsonl --config config/columbia_frames.json
.venv\Scripts\python scripts/embedding_pilot.py --input .cache/columbia-pilot.jsonl
```

Only after local setup and request review, add `--execute --max-requests 4` for a small first run. Existing checkpoints allow later continuation. The concept adapter's conservative default token guard blocks some full-article requests; review shorter documented excerpts or a local cap within the verified project allowance. Do not silently truncate inputs to force them through.

Named concepts start with 31 provisional governance constructs in `config/governance_concepts.json`. The first calibration channels remain separate, and their combined score remains null until weights are deliberately chosen. The embedding adapter likewise produces separate source-balanced channel centroids, never an implicit integrated national vector.

Read [TEXT_MEASUREMENTS.md](TEXT_MEASUREMENTS.md) and [EMBEDDINGS.md](EMBEDDINGS.md) for precise contracts, retry behavior, quota accounting, model limitations, and provider data-use considerations.
