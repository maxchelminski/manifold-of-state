# Four-country text calibration corpus

The first country pilot contains **12 authentic documents published in 2025**: one official publication and two domestic news publishers each for China, Rwanda, Ukraine, and India. Retrieval was completed on 28 October 2026. The private corpus contains 1,851 words in short, contiguous excerpts of 111–193 words each. No generated text, model scores, or inferred country attitudes were added during curation.

This is a small test of attribution, evidence extraction, and concept behavior. Its purposive selection concerns services, household material conditions, budgets, and implementation. It cannot represent a country's population, media system, or cultural life. Publication months and topics are not matched closely enough for a national ranking or causal comparison.

The reviewable metadata is in [`config/country_pilot_sources.json`](../config/country_pilot_sources.json). Copyrighted source text, retrieved HTML, extraction intermediates, and any later model outputs remain in ignored `.cache/` files. The JSONL input is `.cache/country-pilot.jsonl`; it is not part of a public dataset or browser bundle. Public URLs and metadata are recorded here so another researcher can inspect the selection without receiving redistributed articles.

## Selected documents

Dates below are publication dates, not necessarily the date of an event or the period measured. The manifest records timezone, precision, and any visible timestamp ambiguity.

| Country / channel | Publication | Source and topic | Perspective and scope |
|---|---|---|---|
| China / official | 2025-10-21 | [National Bureau of Statistics: household income and consumption, first three quarters](https://www.stats.gov.cn/english/PressRelease/202510/t20251022_1961664.html) | Official statistical release. The excerpt reports income estimates, attributed to the agency's survey. The visible date is October 21 although the URL contains October 22. |
| China / news | 2025-07-30 | [Sixth Tone: national childcare subsidy](https://www.sixthtone.com/news/1017423) | Policy report with official claims and implementation plans; no recipient attitude sample. |
| China / news | 2025-04-03 | [China Daily: senior care services, republished by gov.cn](https://english.www.gov.cn/policies/policywatch/202504/03/content_WS67edfa60c6d0868f4e8f16a7.html) | Reporting about an official guideline. The government mirror is not an additional publisher or independent observation. |
| Rwanda / official | 2025-06-12 | [Finance Ministry: FY 2025/26 budget](https://www.minecofin.gov.rw/news-detail/government-unveils-frw-70325-billion-budget-for-fy-2025-26) | Government priorities, projected financing and proposed expenditure. These are not verified delivery outcomes. |
| Rwanda / news | 2025-03-02 | [The New Times: healthcare funding gaps after the USAID freeze](https://www.newtimes.co.rw/article/24493/news/health/how-rwanda-is-moving-to-address-healthcare-gaps-left-by-usaid-freeze/amp) | Domestic report substantially quoting the health minister. The excerpt preserves that attribution. |
| Rwanda / news | 2025-06-12 | [KT Press: budget financing](https://www.ktpress.rw/2025/06/budget-day-in-rwanda-foreign-grants-fall-by-just-rwf-36bn-domestic-revenues-soar/) | Fiscal-resilience framing and official claims about the same budget event as the ministry release. |
| Ukraine / official | 2025-12-03 | [Cabinet: adoption of the 2026 budget](https://www.kmu.gov.ua/en/news/derzhavnyi-biudzhet-na-2026-rik-ukhvaleno-iuliia-svyrydenko) | A 2025 announcement about a future budget, quoting the prime minister during wartime. |
| Ukraine / news | 2025-06-25 | [Ukrainska Pravda: proposed 2025 budget increase](https://www.pravda.com.ua/eng/news/2025/06/25/7518699/index.amp) | Relay of Ekonomichna Pravda reporting citing the draft law. Proposed funding is not realized expenditure. |
| Ukraine / news | 2025-01-01 | [Ukrinform: medical guarantees program](https://www.ukrinform.net/rubric-society/3943899-program-of-medical-guarantees-for-2025-launched-in-ukraine.html) | State news agency covering a government resolution and planned service financing. |
| India / official | 2025-02-01 | [Press Information Bureau: Union Budget highlights](https://www.pib.gov.in/Pressreleaseshare.aspx?PRID=2098353&lang=2&reg=48) | Contiguous sections on medical education, cancer care, urban livelihoods and gig-worker social protection. |
| India / news | 2025-02-01 | [The Indian Express: health spending and gig-worker coverage](https://indianexpress.com/article/india/union-budget-2025-health-ministry-allocation-9812313/) | Only two freely retrieved opening paragraphs, including a finance-minister quotation. No restricted remainder was recovered. |
| India / news | 2025-11-21 | [ThePrint: labour codes and delayed implementation](https://theprint.in/india/labour-codes-kick-in-after-6-yrs-minimum-wage-social-security-advance-notice-for-strikes/2789550/) | News framing and government implementation announcements. Expected effects are not measured results. |

## What the source metadata preserves

Each JSONL record follows the existing text-pilot schema: `id`, `country`, `year`, `source`, `url`, `published_at`, `channel`, and `text`, with publisher grouping, language, translation provenance, source perspective, rights notes, and extraction metadata added. ISO3 identifiers `CHN`, `RWA`, `UKR`, and `IND` identify contemporary document subjects here; they are not a historical territorial crosswalk or an automatic join to V-Dem identifiers.

All 12 excerpts are English originals or publisher-provided English editions. No assistant translation was used. This substantially narrows the linguistic and editorial population: it does not cover Chinese-language domestic discourse, Kinyarwanda reporting, Ukrainian-language reporting, or India's many language publics.

Publisher groups are recorded to avoid counting related editions or mirrors as new sources. [Sixth Tone's own description](https://www.sixthtone.com/about-us) identifies Shanghai United Media Group; [KT Press's description](https://www.ktpress.rw/about-us/) identifies Kigali Today Ltd; ThePrint's page footer identifies Printline Media. Where ultimate ownership was not established, the manifest says so. Grouping a publisher does not establish neutrality or political independence. Several different publishers also rely on the same official announcement; their scores would be correlated even after publisher balancing.

No source was selected as neutral ground truth. The NBS document describes reported statistical outcomes, while most other excerpts contain proposals, claims or expectations. LLM coding can describe those texts. It cannot authenticate expenditure, service delivery, population trust, or causal effects. Direct outcome measurements need their own definitions, sampling methods and provenance, as discussed in [`OUTCOME_SOURCES.md`](OUTCOME_SOURCES.md).

## Excerpts, access, and reproducibility

Ordinary public retrieval used no account, login, subscription, consent acceptance, or access-control bypass. A Chinese National Health Commission candidate returned HTTP 412 and an NDTV candidate returned HTTP 403. They were excluded and replaced, and their URLs and failure reasons remain in the manifest. The Indian Express input is explicitly partial.

HTML extraction used `trafilatura` with precision favored, comments/tables/links excluded, followed by manual selection of complete contiguous body paragraphs or lines. For Ukrinform, the visible `.newsHeading` lead was restored before the extracted body because the generic extractor omitted it. Source HTML and extracted text remain private in `.cache/country-pilot-curation/`. Each included manifest entry records SHA-256 hashes for HTML, full extracted text and excerpt, plus exact character/line boundaries. These allow a local integrity check against the retrieved snapshot; they do not guarantee that the live page will remain unchanged.

Most excerpts use opening substantive paragraphs. The long Indian budget publication uses a manually chosen contiguous services section. The New Times excerpt begins after an unrelated related-article link. This selection deliberately favors a small policy calibration exercise and may emphasize official claims. The manifest records each selection rationale. Whitespace-normalized extraction is not a verbatim HTML-byte reproduction, but excerpt quotes must be exact substrings of the model's supplied source text.

Public availability does not establish an open reuse license. Source-specific rights notes are in the manifest, including all-rights-reserved notices and uncertain terms. No news text is licensed by this repository. Source copying, downstream redistribution, and external-provider processing remain distinct uses; this corpus record does not claim permission for every possible use. Only metadata and review notes are intended for the tracked repository.

## Calibration remains separated by channel

The manifest's `channel_weights` is **null**, matching the current governance codebook. Official and news evidence can be examined separately. A combined national score is not defined, and missing social or cultural observations must not be replaced with zeros, equal weights, or synthetic material.

There are no social-media or cultural-expression documents in this first corpus. Appropriate sources still require dated provenance, source/account grouping, rights and access review, and interpretation of who is speaking. A character in a work of art is not automatically the creator's belief, and a prolific social account is not a representative citizen sample. These are coverage gaps, not evidence that those channels are unimportant.

Even within the two present channels, one official source and two news publishers per country are far too few to estimate coverage or stable country scores. Most trust concepts may correctly remain null. This pilot is useful for checking whether the model differentiates a budget promise, an attributed claim, a statistical result and an unsupported inference.

Before expanding the corpus, inspect unsupported scores, quote validity, attributed voice, concept disagreement, repeated-event dependencies, null rates and sensitivity to excerpt selection. Human review should focus on the evidence and rubric, not on whether a score agrees with an expected country ranking. Named concepts and learned embeddings remain different representations to evaluate; this corpus does not train an embedding or enter the national atlas.

## Local validation and preview

The corpus was parsed with `read_documents` and selected with `select_documents`: 12 unique records, 12 publisher groups across four country-periods, no duplicate-content rejection, and all required provenance fields present. The count of publisher groups must not be interpreted as 12 politically independent sources.

To create an offline preview without reading the project's key-bearing `.env`, use a dedicated preview directory and an explicitly nonexistent environment-file path:

```powershell
.venv\Scripts\python scripts/text_pilot.py --input .cache/country-pilot.jsonl --config config/governance_concepts.json --cache-dir .cache/country-pilot-preview --env-file .cache/no-environment-file --max-documents 12
```

Do not add `--execute` for this preview. Provider execution, quotas, prompts and any returned observations are controlled separately by the main pilot workflow. No provider calls or API-key access were performed as part of source curation.

The completed offline run produced **192 request previews and zero API calls** with the codebook/configuration present at validation time. That is a preview inventory, not an authorized request count or a claim that all requests fit a free daily quota. Execution should use a deliberately bounded document/concept selection under the actual configured project limits.
