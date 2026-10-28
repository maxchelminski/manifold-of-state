# Enable the first API pilot locally

The website works without a key. API setup is only needed to generate new named-concept scores or document embeddings. The adapters were first checked offline; live calibration began on 28 October 2026 after the researcher supplied a key and asked to proceed. Institutional map coordinates remain independent of these calibration outputs.

1. Copy `.env.example` to `.env` in the repository root if a local file does not already exist. `.env` is ignored by Git. Keep the key there, not in chat or any `VITE_` variable.
2. In [Google AI Studio](https://aistudio.google.com/), choose your intended free-tier project and create or retrieve its API key. Record its project ID and check the model-specific limits. The local confirmation flag cannot verify Google's billing configuration.
3. Fill `GEMINI_API_KEY`, `GEMINI_PROJECT_ID`, and `GEMINI_FREE_TIER_CONFIRMED`. Set the last value to `true` only after verifying that project is on the intended free tier.
4. For a bounded first run with unknown project quotas, use `--local-pilot-budget` alongside `--execute`. It permits only the prepared Flash Lite and embedding models and imposes local ceilings of **2 requests/minute, 32 requests/day per model, and 50,000 estimated token units/minute**. Lower CLI or applicable configured limits still apply. These are application ceilings, not Google quota entitlements. Provider failures stop the run.
5. For normal execution beyond the initial calibration mode, fill `GEMINI_LIMITS_MODEL` and the three `GEMINI_PROJECT_*` quota fields using that exact generation model's limits. Independently fill the embedding model's `GEMINI_EMBEDDING_*` fields. Generation quotas must not be substituted for embedding quotas.

The bounded mode still requires the key and free-account assertion. If the provider project ID is unknown, its persistent ledger uses the explicit local alias `local-pilot-unresolved-project`; that is not represented as a Google project ID. Unresolved reservations count toward any later configured project's same-model limits; unresolved mode conservatively counts all same-model reservations in this cache. Adding or removing a project ID therefore does not reset the allowance. This can overcount unrelated projects sharing the cache. Do not change the cache directory or erase history to evade a quota. Other applications and machines remain outside this local accounting. Neither model-list access nor a successful call proves billing status.

The prepared local review artifacts are:

- `.cache/columbia-pilot.jsonl`: eight source-balanced calibration articles, with national attribution deliberately unset.
- `.cache/text-preview.json`: requests for the most recent concept invocation; this file changes when a different corpus or rubric is previewed.
- `.cache/embedding-preview.json`: requests for the most recent embedding invocation.

These contain supplied article text and remain private. Review the sources and request contents before executing. The earlier Columbia scores are separate reference predictions, not human labels or prompt inputs. The China/Rwanda/Ukraine/India corpus now has twelve attributed excerpts. Results from the [first live run and development recheck](PILOT_RUN_2026-10-28.md) are preserved separately from the previews.

Preview commands never call the provider:

```powershell
.venv\Scripts\python scripts/text_pilot.py --input .cache/columbia-pilot.jsonl --config config/columbia_frames.json
.venv\Scripts\python scripts/embedding_pilot.py --input .cache/columbia-pilot.jsonl
```

After local setup and request review, the bounded first-run command can add `--execute --local-pilot-budget --max-requests 4 --tpm 50000`. Existing checkpoints allow later continuation. A failed or uncertain request is not retried automatically. Inputs remain complete unless a documented excerpt was explicitly prepared; they are never silently truncated to force them through.

The first country corpus is `.cache/country-pilot.jsonl`: twelve reviewed excerpts, with a public provenance manifest and [curation notes](COUNTRY_TEXT_PILOT.md). `config/governance_bootstrap.json` selects eight named concepts from the full dictionary so one eight-concept batch per document fits a twelve-request calibration pass (`--batch-size 8 --max-output-tokens 6000`). This is a pilot subset, not a reduction of the intended representation.

Named concepts start with 31 provisional governance constructs in `config/governance_concepts.json`. The first calibration channels remain separate, and their combined score remains null until weights are deliberately chosen. The embedding adapter likewise produces separate source-balanced channel centroids, never an implicit integrated national vector.

Read [TEXT_MEASUREMENTS.md](TEXT_MEASUREMENTS.md) and [EMBEDDINGS.md](EMBEDDINGS.md) for precise contracts, retry behavior, quota accounting, model limitations, and provider data-use considerations.
