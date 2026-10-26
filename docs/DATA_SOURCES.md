# Data sources and measurement scope

The first atlas uses real country-year observations from **V-Dem v16**, released in March 2026 and covering observations through 2025. It is an institutional and expert-assessment starting point. It does not yet measure the full cultural, material, environmental, or informational state of a society.

## Included source: V-Dem

The [V-Dem dataset page](https://www.v-dem.net/data/the-v-dem-dataset/) explicitly recommends the institute's [official `vdemdata` R package](https://github.com/vdeminstitute/vdemdata). This project reads that public package's data files directly. No account, email, API key, or privacy-form submission is required for this distribution channel.

The package is pinned to commit `f4dd26922e658442524dfd954bf14f7ebe622d5d`, published on March 17, 2026 with the message `v16 release`.

| Artifact | Pinned source | SHA-256 |
| --- | --- | --- |
| Full country-year data | [vdem.RData](https://raw.githubusercontent.com/vdeminstitute/vdemdata/f4dd26922e658442524dfd954bf14f7ebe622d5d/data/vdem.RData) | `39b412d39a061c18f20c98e4ad4d6355b05a0441df31be4ee9aec420dc3d95ea` |
| Machine-readable codebook | [codebook.RData](https://raw.githubusercontent.com/vdeminstitute/vdemdata/f4dd26922e658442524dfd954bf14f7ebe622d5d/data/codebook.RData) | `2840d879cb9071b1f742f5f18c5373518a586ac90454b58dbf5f4309077f0700` |

`scripts/ingest.py` verifies both checksums before parsing. Downloads stay in ignored `.cache/`; a changed upstream response fails verification rather than silently replacing the research input.

The default extraction has **13,408 country-year rows**, **183 source country units**, and **225 candidate measurements** for **1945–2025**. Country coverage varies by year. These counts describe the raw extraction, before modeling eligibility filters. The source package is larger: V-Dem describes Full+Others as 531 indicators, 251 indices, and 62 indicators from other providers. Those counts must not be confused with independent measured dimensions in this atlas.

### Feature selection

Selection follows the source codebook, not the presence of a numeric dtype:

1. The variable must be a type-`C`, expert-coded indicator in the contemporary `v2` series.
2. Its codebook scale must explicitly say that it is converted to an interval scale by the measurement model.
3. Composite `v2x*` indices and historical `v3*` variants are excluded.
4. Recodings and alternate representations (`_rec`, `_osp`, `_ord`, `_mean`), uncertainty columns (`_sd`, `_codelow`, `_codehigh`), and coder counts (`_nr`) are excluded from the feature matrix.
5. Three applicability gates are excluded explicitly: `v2lgdsadlobin` (existence of disadvantaged groups), `v2elffelrbin` (whether subnational elections occur), and `v2mecenefibin` (whether Internet exists). These are distinct source questions, not duplicates of their corresponding quality measurements; the first two were separated from former response categories. They are omitted from this continuous geometry schema to avoid blending applicability with the degree of representation, election quality, or censorship.
6. The base variable must exist and be numeric in the pinned country-year package.

This excludes nominal numeric categories, dates, identifiers, factual numeric fields with incompatible meanings, and duplicated representations of the same question. It also deliberately excludes many useful factual variables; separate adapters should add those with appropriate transforms and measurement documentation.

No feature is selected or dropped using full-history missingness during ingestion. The modeling stage must select coverage and nonconstant columns separately for each fit, including each historical training window. In the default panel, 184 candidates have at least 70% nonmissing coverage; newer digital-society questions have substantially shorter histories. A long-history representation and a contemporary representation can therefore use different eligible feature sets and must disclose that difference.

The 15 domain names are this project's explicit grouping of V-Dem variable families: elections; political parties; executive institutions; legislature; judiciary; civil liberties; media and expression; civil society; participation and mobilization; deliberation and public policy; equality and exclusion; education and ideology; regime support; digital society; and state sovereignty. Codebook-reviewed overrides put teacher inspection and academic-freedom questions in education, executive legitimation in regime support, state ownership in public policy, and public administration in executive institutions. The explicit mapping lives in `GROUPS` and `DOMAIN_OVERRIDES` in `scripts/ingest.py`. These groups affect domain balancing and are transparent modeling choices, not an empirically established taxonomy of all society.

Questions about political polarization, reasons offered by officials, common-good justification, ideology in education, and unequal access to power provide information beyond economic statistics. They remain expert assessments of specific constructs. They do not substitute for population surveys about trust, religion, values, or identity.

### Observation and identity rules

- `country` preserves V-Dem's numeric `country_id` as a string. `source_code` preserves `country_text_id`; it is not assumed to be a timeless ISO country identity.
- `historical_name`, `gap_index`, and `cow_code` preserve source information about historical identities and discontinuities.
- Modern display names can describe predecessor states. For example, the Russia series includes Soviet-era observations, Czechia includes Czechoslovakia, and Serbia includes Yugoslav periods. This does not establish geographic, demographic, institutional, or sovereign continuity.
- The source region is `e_regionpol`, a politico-geographic classification. Its Western group includes Australia and New Zealand; it is not a continent map.
- `regime` preserves `v2x_regime`: 0 closed autocracy, 1 electoral autocracy, 2 electoral democracy, 3 liberal democracy. These are the source's categorical judgments, not an objective ranking created by this project. This field is a separately defined target/annotation and is excluded from the manifold features.
- `regime_ambiguous` retains the source's alternative classification with ambiguity; it is not a Boolean confidence flag. See the [v16 codebook](https://www.v-dem.net/documents/70/codebook_v16.pdf) for its categories.
- Missing values remain null. The ingestion script does not interpolate or carry values forward. The upstream country-year package already applies source-specific annual aggregation and may carry certain underlying observations; feature metadata includes the source aggregation description.
- Negative interval scores are valid measurements, not missing-value codes.

V-Dem's measurement model provides uncertainty estimates; its commonly supplied low/high bounds describe approximately **68% credible regions**, not 95% intervals. Those bounds are deliberately not treated as extra independent features. The current ingestion exports point estimates and source convergence notes, so model output does not automatically propagate all source measurement uncertainty. See [V-Dem's methodology explanation](https://www.v-dem.net/about/v-dem-project/methodology/).

### Reproduction and artifacts

From the repository root, using the project's Python environment:

```powershell
.venv\Scripts\python scripts/ingest.py
.venv\Scripts\python scripts/ingest.py --offline
```

The second command requires the two verified source files already in `.cache/`. `--start-year`, `--end-year`, and `--cache-dir` are available. The pinned source ends in 2025; asking for a later year fails explicitly.

| Local artifact | Contents |
| --- | --- |
| `.cache/panel.parquet` | Unique country-year keys, source identity metadata, regime annotations, and raw candidate measurements |
| `.cache/features.json` | Feature ID, source label, analytic domain, unit, question, responses, source aggregation, convergence notes, coverage, license and reference |
| `.cache/sources.json` | Pinned sources, citations, licenses, URLs, checksums, retrieval timestamps, panel counts and selection notes |
| `.cache/feature_selection.json` | Exact selected IDs and reasons for excluding other codebook entries |

No imputation, standardization, embedding, or forecasting is performed by ingestion. Retrospective rows are from a single 2026 release. V-Dem revises historical estimates as evidence and its measurement model change. Accordingly, a time-split evaluation on this snapshot is a **retrospective reconstruction evaluation**, not a claim that these exact inputs were available at the historical forecast date. True as-of evaluation requires archived vintages and release timestamps. Do not append new releases to old ones without rebuilding and reviewing the whole representation: [V-Dem's cross-version comparison guidance](https://www.v-dem.net/data/the-v-dem-dataset/).

### Data rights and citation

V-Dem publishes its dataset under [Creative Commons Attribution–ShareAlike 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Include attribution, the license link, and an indication of transformations in redistributed data and visualizations; adaptations of the data must follow the license's share-alike terms. A software license does not replace these source-data terms.

> Coppedge, Michael, et al. (2026). *V-Dem Country-Year Dataset v16*. Varieties of Democracy (V-Dem) Project. https://doi.org/10.23696/vdemds26

> Maerz, Seraphine F., Amanda B. Edgell, Sebastian Hellemeier, Nina Illchenko, and Linnea Fox (2026). *vdemdata: An R package to load, explore and work with the most recent V-Dem (Varieties of Democracy) dataset*. https://github.com/vdeminstitute/vdemdata

## Planned complementary sources

These are researched integration routes, **not data already present in the prototype**.

### Material conditions: World Development Indicators

The [World Bank Indicators API](https://datahelpdesk.worldbank.org/knowledgebase/articles/889392) requires no key. Ordinary WDI requests were verified on October 26, 2026, including:

```text
https://api.worldbank.org/v2/country/USA/indicator/SP.POP.TOTL?format=json&date=2024
```

The response has pagination metadata and records with `indicator`, `country`, `countryiso3code`, `date`, `value`, `unit`, and observation status. Prefer a small reviewed block covering health, education, demography, material conditions and infrastructure over indiscriminately importing every numeric field. Preserve nulls, source dates, units, transformations and reporting gaps. Exclude regional/income aggregates.

WDI is generally [CC BY 4.0 with World Bank additional terms](https://data.worldbank.org/summary-terms-of-use), with exceptions in individual indicator metadata. The [catalogue](https://datacatalog.worldbank.org/infrastructure-data/search/dataset/0037712/world-development-indicators) describes annual coverage extending from 1960, although actual coverage varies by series and country.

This source was not automatically joined in the first panel: a matching current three-letter code does not resolve changing borders, predecessor states, or retrospective territorial statistics. A reviewed country-year crosswalk is required, particularly for Soviet/Yugoslav/Czechoslovak successions, German reunification, Sudan, Yemen, and divided Vietnam. Preserving a gap is preferable to silently merging unlike units.

### Population values: WVS and EVS

The [World Values Survey / European Values Study trend documentation](https://www.worldvaluessurvey.org/WVSEVStrend.jsp) describes repeated cross-sectional surveys from 1981–2022. Respondents differ across waves. These are irregular survey observations, not annual country measurements or a panel following the same individuals.

The actual [WVS download form](https://www.worldvaluessurvey.org/AJDownloadLicense.jsp) requests identity/project details and agreement to conditions, despite a general overview describing access as free without registration. Conditions permit nonprofit use with citation and prohibit redistribution of the original data files. Therefore, a future adapter should accept an officially downloaded local file, leave microdata out of Git and browser artifacts, and document the basis for published aggregate results. EVS files have their own access and use terms.

Retain fieldwork dates, national weights, effective/valid sample counts, questionnaire versions, response distributions, and uncertainty. Cross-national equivalence of a question is an empirical issue. An unobserved year's cultural attributes should remain missing or be explicitly labeled as modeled/last observed with age, never displayed as fresh survey evidence. Candidate constructs include interpersonal trust, institutional confidence, attitudes toward authority and redistribution, religious importance, political interest, belonging, and within-country disagreement.

### Discourse and reported events: GDELT

[GDELT](https://gdeltproject.org/data.html) provides no-key raw data and recent search APIs. Relevant routes include:

```text
https://data.gdeltproject.org/gdeltv2/lastupdate.txt
https://data.gdeltproject.org/gdeltv2/masterfilelist.txt
https://api.gdeltproject.org/api/v2/doc/doc?query=Ukraine&mode=timelinevolraw&format=json&timespan=7d
```

The manifests identify bounded files for Events, Mentions, and the Global Knowledge Graph. [GDELT 2.0](https://blog.gdeltproject.org/gdelt-2-0-our-global-world-in-realtime/) began in February 2015; earlier event history uses different data versions and source coverage. The [DOC API](https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/) documents a recent rolling search window and bounded article lists, not an unrestricted 1945–present full-text archive.

Use news as evidence about the information environment. Coverage changes, censorship, translation, syndication, and attention produce measurement effects. Retain languages, source domains, time windows, denominators and provenance; distinguish reported event time from article publication and detection times. Text embeddings are learned representations of these documents, not millions of separately validated social variables.

[GDELT's own datasets](https://gdeltproject.org/about.html#termsofuse) allow reuse and redistribution with attribution and a link. This does not grant blanket republication rights to publishers' full article text. A later text adapter should record document rights separately from metadata rights.

### Longer historical scope: Seshat

[Seshat's current terms](https://www.seshat-db.com/signup/) describe public data under CC BY-SA 4.0 and require a free account and terms acceptance for downloads. Older official snapshots, including [Equinox](https://github.com/seshatdb/Equinox_Data), display differing notices; use and document the terms attached to the exact snapshot rather than assuming a single license across every release.

Historical polity observations and uncertain time intervals need a separate unit model. They should not be appended to modern country-year rows merely because both describe governance.
