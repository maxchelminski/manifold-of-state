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

The default extraction has **13,408 country-year rows**, **183 source country units**, and **258 candidate source measurements** for **1945–2025**. Country coverage varies by year. These counts describe the extraction, before modeling eligibility filters: 225 original expert indicators and 33 reviewed additions. The source package is larger: V-Dem describes Full+Others as 531 indicators, 251 indices, and 62 indicators from other providers. Those counts must not be confused with independent measured dimensions in this atlas.

### Feature selection

Selection follows the source codebook, not the presence of a numeric dtype. The **original 225 indicators** retain `analysis_role: expert_interval` and remain the complete candidate set for the existing forecast experiment:

1. The variable must be a type-`C`, expert-coded indicator in the contemporary `v2` series.
2. Its codebook scale must explicitly say that it is converted to an interval scale by the measurement model.
3. Composite `v2x*` indices and historical `v3*` variants are excluded.
4. Recodings and alternate representations (`_rec`, `_osp`, `_ord`, `_mean`), uncertainty columns (`_sd`, `_codelow`, `_codehigh`), and coder counts (`_nr`) are excluded from the feature matrix.
5. Three applicability gates are excluded explicitly: `v2lgdsadlobin` (existence of disadvantaged groups), `v2elffelrbin` (whether subnational elections occur), and `v2mecenefibin` (whether Internet exists). These are distinct source questions, not duplicates of their corresponding quality measurements; the first two were separated from former response categories. They are omitted from this continuous geometry schema to avoid blending applicability with the degree of representation, election quality, or censorship.
6. The base variable must exist and be numeric in the pinned country-year package.

The original set is frozen by exact ID in [`config/reviewed_features.json`](../config/reviewed_features.json). A regression check rejects accidental changes to this set. Expanding the visual representation therefore does not silently change the forecasting experiment.

The same registry explicitly admits **33 additions**, all marked `analysis_role: extended_measurement`:

| Added block | Count | Included constructs and interpretation |
| --- | ---: | --- |
| State-capacity expert estimates | 5 | Civil and military remuneration, civil and military appointment criteria, and fiscal revenue basis. The R codebook's short `scale` field omitted the exact phrase used by the original filter, but `crosscoder_aggregation` explicitly documents the Bayesian measurement model. |
| Direct expert percentages | 3 | Women among journalists, population in areas with weaker civil liberties, and effective territorial control. These use the source percentage scale. |
| Reviewed factual variables | 22 | Legal/de facto suffrage; compulsory voting; literal source candidate-restriction categories; legislative chambers; combined HOS/HOG office and HOS gender; regional/local government existence; direct-democracy legal mechanisms and separate event counts; academic legal protection; independence; universities having ever existed. |
| Source-compiled demographic estimates | 3 | Life expectancy, fertility and under-five mortality, already distributed and matched to source country units in the pinned package. These can contain upstream modeled or interpolated values. |

This registry records the source type, unit, admissible values, rationale and transformation for each addition. It excludes nominal category codes, future death dates, regime-end types, conditional HOG/chamber percentages, and special term-length codes. It excludes the aggregate direct-democracy count alongside its components, sex-specific suffrage alongside the selected aggregate, and constructed “credible threat” scores. No one-hot encodings, source uncertainty bounds or duplicate alternate scales are counted as extra social measurements.

The only new cleaning operation maps `v2caprotac` codes 95 (constitution suspended), 97 (other/undetermined), and 99 (missing) to null, consistent with the codebook's display rule. This masks 285 source entries in the current extraction. Valid zero and one values remain unchanged. Other binary/ordered categories and percentage/count ranges are validated; an unexpected source code stops ingestion. Expert-model negative values remain valid.

Several factual variables need literal interpretation. A candidate-restriction value of one also covers offices that are not elected; it does not establish electoral openness. University existence means universities have **ever** existed, even if temporarily closed. Chamber count is top-coded at two or more. Ordered categories are not physical interval units; standardized distances impose an additional modeling assumption.

No feature is selected or dropped using full-history missingness during ingestion. The modeling stage selects coverage and nonconstant columns separately for each fit, including each historical training window. Among the original 225 candidates, a 70% feature-coverage rule retains 184; a 50% rule retains 190; a 30% rule retains all 225. The corresponding expanded counts are 217, 223 and 258. Newer digital-society questions have shorter histories, so a missing early-year value is often outside the source module's measurement period.

For China in 2025, 161 of the original 225 and all 33 additions are present: **194/258 source values (75.2%)**. Under the former feature subset, only 122/184 were present (66.3%), below the former 70% row gate. This exclusion was a modeling eligibility decision, not an absence of China from V-Dem. A lower gate changes which states can be projected; it does not recover missing observations, make imputation observed data, or guarantee equally reliable geometry.

The **17 domain names** are this project's explicit grouping of V-Dem variable families, with state capacity and health/demography added to the original 15. Codebook-reviewed overrides put teacher inspection and academic-freedom questions in education, executive legitimation in regime support, state ownership in public policy, and public administration in executive institutions. The mapping lives in `GROUPS` and `DOMAIN_OVERRIDES` in `scripts/ingest.py`, plus the extension registry. These groups affect domain balancing and are transparent modeling choices, not an empirically established taxonomy of all society.

Questions about political polarization, reasons offered by officials, common-good justification, ideology in education, and unequal access to power provide information beyond economic statistics. They remain expert assessments of specific constructs. They do not substitute for population surveys about trust, religion, values, or identity.

### Observation and identity rules

- `country` preserves V-Dem's numeric `country_id` as a string. `source_code` preserves `country_text_id`; it is not assumed to be a timeless ISO country identity.
- `historical_name`, `gap_index`, and `cow_code` preserve source information about historical identities and discontinuities.
- Modern display names can describe predecessor states. For example, the Russia series includes Soviet-era observations, Czechia includes Czechoslovakia, and Serbia includes Yugoslav periods. This does not establish geographic, demographic, institutional, or sovereign continuity.
- The source region is `e_regionpol`, a politico-geographic classification. Its Western group includes Australia and New Zealand; it is not a continent map.
- `regime` preserves `v2x_regime`: 0 closed autocracy, 1 electoral autocracy, 2 electoral democracy, 3 liberal democracy. These are the source's categorical judgments, not an objective ranking created by this project. This field is a separately defined target/annotation and is excluded from the manifold features.
- `regime_ambiguous` retains the source's alternative classification with ambiguity; it is not a Boolean confidence flag. See the [v16 codebook](https://www.v-dem.net/documents/70/codebook_v16.pdf) for its categories.
- Missing values remain null; explicitly documented non-measurement codes are also made null. The ingestion script does not interpolate or carry values forward. The upstream country-year package already applies source-specific annual aggregation and may carry certain underlying observations; feature metadata includes the source aggregation description.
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

### Demographic series already included through V-Dem

The [v16 codebook](https://www.v-dem.net/documents/70/codebook_v16.pdf), sections 10.6.1, 10.6.5 and 10.6.7, attributes `e_miferrat`, `e_pechmor` and `e_pelifeex` to Gapminder (2026), drawing on UN Population Division (2019), with UN IGME (2025) also cited for child mortality. Units are children per woman, deaths before age five per 1,000 live births, and years at birth. Gapminder [permits reuse with original-source and Gapminder attribution](https://www.gapminder.org/data/) under its [attribution terms](https://www.gapminder.org/free-material/). These are upstream series supplied inside the pinned V-Dem distribution, not fresh downloads from UN services.

The source documents interpolation for life expectancy and child mortality. The package does not supply a per-row observed/estimated/projected status flag, so a recent nonmissing value cannot be presented as a final directly observed outcome. Metadata explicitly retains this uncertainty. All three have about 97.6% nonmissing coverage over 1945–2025 and are present for China in 2025. They broaden the atlas slightly; they do not implement the full material-outcomes agenda or replace a versioned direct-source pipeline.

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
