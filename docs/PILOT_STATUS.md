# Public pilot status without private measurements

The Evidence view optionally reads `public/data/pilot-status.json`. When that file is absent or incompatible, the existing planned-pilot view remains available. The institutional atlas and its forecasts never read private pilot outputs.

After a real pilot has produced full local result artifacts, export an aggregate snapshot:

```powershell
.venv\Scripts\python scripts/export_pilot_status.py `
  --text-results .cache/columbia-text-results.json `
  --embedding-results .cache/columbia-embedding-results.json `
  --text-results .cache/country-text-results.json `
  --embedding-results .cache/country-embedding-results.json
```

Either input type may be omitted, and both flags are repeatable. Include only files that actually exist. Each artifact remains a separate run snapshot; unassigned framing calibration and attributed country cases are not combined into one reported result. At least one full result artifact is required; the terminal's short command summary and raw provider responses are not accepted. The output filename must be `pilot-status.json`, so this command cannot accidentally overwrite `atlas.json`. Exporting makes no API requests and does not read `.env`.

The exporter uses an allowlist. It writes model identifiers, embedding dimensions, aggregate selected/accepted-document and concept counts, request completion states, and fixed interpretation notices. Optional country metadata is restricted to bounded country codes, years, and selected-document counts by channel. Repeated concept-level counts are not summed into inflated document counts.

It does **not** publish article text, quotations, source/account/publisher names, URLs, document IDs, raw provider messages, API keys, concept scores, embeddings, centroids, or source-level profiles. Raw stopping errors become fixed categories such as `provider_quota`; private error text is never copied into the status file or printed by the exporter. Unknown country labels are omitted rather than forwarded as arbitrary strings. Existing status files remain intact if input validation fails.

`complete` means all requests represented by that result artifact passed their local response checks. It does not mean representative sampling, calibrated social measurements, or scientific validation. Partial, failed, pending, and uncertain states remain distinct. “Calls in latest run” reports only the most recent invocation; accepted-output counts may include successful checkpoints from earlier invocations.

An artifact with no country profiles is shown as unassigned calibration material. `UNASSIGNED` records never become country cases. Country-case metadata, when present, describes only the small selected corpus; it is not a statement about a national population. Channels remain separate, weights are unselected, and no API-derived text measurements enter the institutional coordinates or the existing forecast.

The exporter tests use private-looking synthetic fixtures and assert that their marker text cannot appear in exported JSON. They do not produce a public status file or claim successful provider execution.

## Private evidence review

The local review page exposes actual source excerpts, document dates and perspectives, model reasons, exact quotations and optional separate audit flags. Generate it without API access:

```powershell
.venv\Scripts\python scripts/build_pilot_review.py --review-flags .cache/pilot-review-flags.json
```

Open `.cache/pilot-review.html` locally. The default country rubric is archived version 1.0.0, matching the original results. A mismatched rubric ID or version is rejected so revised instructions cannot be mistaken for the rules used to generate old scores. The HTML escapes document/model content, has no JavaScript or external assets, and restricts source links to HTTP(S) without embedded credentials. It cannot edit or approve measurements and does not mark unflagged observations as reviewed.

The separate development recheck uses three excerpts and rubric 1.1.0:

```powershell
.venv\Scripts\python scripts/build_pilot_review.py --country-input .cache/country-recheck.jsonl --country-results .cache/country-recheck-text-results.json --country-config config/governance_bootstrap.json --output .cache/pilot-recheck-review.html
```

The generator only writes HTML inside this repository's ignored `.cache/` directory. Keep both pages private; neither belongs in `public/` or the production bundle. The actual run and qualitative findings are described in the [28 October report](PILOT_RUN_2026-10-28.md).
