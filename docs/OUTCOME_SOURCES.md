# Outcome, capacity, and trust sources for the four-country pilot

Research checked **26 October 2026** for **China, Rwanda, Ukraine, and India**. This is a source plan, not an implemented ingestion layer. Only public documentation and small, unauthenticated metadata/data responses were inspected. No accounts were created, terms accepted, restricted microdata downloaded, or paid services used.

The most practical first addition is a small World Bank/UN material-outcome panel. There is no verified, freely downloadable, current annual trust panel covering all four countries in the sources reviewed here. WVS provides a useful older common survey wave; Edelman does not cover Rwanda or Ukraine. Implementation and adaptation need narrower operational definitions before a single score would be defensible.

## Keep four measurement types distinguishable

| Type | Example | What an observation establishes |
| --- | --- | --- |
| Material condition or delivered service | Child mortality estimate, drinking-water access, completed vaccination | An estimated condition or service output for a specified population and period |
| Capacity/process assessment | Public-health preparedness self-assessment, budget execution, digital-service maturity | Evidence about a defined administrative process or claimed capability |
| Population survey response | Trust in government, interpersonal trust | Responses to a specified question under a particular sampling design |
| Textual observation | An official claims delivery improved; an artist expresses distrust | A documented voice or claim, with evidence and perspective |

An LLM can help locate and code statements, but a claim about implementation is not an observed delivery outcome. None of these measurement types alone identifies a government's causal contribution. War, demographics, geography, external assistance, prior investment, and measurement changes can affect outcomes.

## A public material-outcome starter

The following latest nonmissing years were **verified in the World Bank v2 API**, querying 1990–2025 on the research date. The response's dataset update date was **2026-10-08**. These are current-release observations, not proof that the same values were available during the historical year. Coverage is for the specified series, not a promise that every year is observed.

| Candidate series | Unit and interpretation | China | Rwanda | Ukraine | India |
| --- | --- | --- | --- | --- | --- |
| `SH.DYN.MORT` | Under-five mortality, deaths per 1,000 live births; lower is better for this outcome | 2024 | 2024 | 2024 | 2024 |
| `SP.DYN.LE00.IN` | Life expectancy at birth, years; a period mortality summary | 2024 | 2024 | 2024 | 2024 |
| `SH.IMM.IDPT` | DPT immunization coverage, % of children aged 12–23 months; a service-delivery measure | 2024 | 2024 | 2024 | 2024 |
| `SH.H2O.BASW.ZS` | Population using at least basic drinking-water services, % | 2024 | 2024 | 2024 | 2024 |
| `EG.ELC.ACCS.ZS` | Population with electricity access, %; does not measure uptime | 2024 | 2024 | 2024 | 2024 |
| `SI.POV.DDAY` | Population below $3.00/day in 2021 PPP international dollars, % | 2022 | 2023 | 2020 | 2023 |

The [verified six-series API query](https://api.worldbank.org/v2/country/CHN;RWA;UKR;IND/indicator/SP.DYN.LE00.IN;SH.DYN.MORT;EG.ELC.ACCS.ZS;SH.H2O.BASW.ZS;SI.POV.DDAY;SH.IMM.IDPT?source=2&format=json&per_page=2000&date=1990:2025) returns pagination metadata followed by records with `indicator`, `country`, `countryiso3code`, `date`, `value`, and related fields. A small single-series example is:

```text
https://api.worldbank.org/v2/country/CHN;RWA;UKR;IND/indicator/SH.DYN.MORT?format=json&date=2024&per_page=100
```

Use source-specific units, original values, nulls, release dates, and any supplied observation-status flags. Do not silently interpolate gaps or overwrite old releases. The Bank's general data terms use **CC BY 4.0 unless indicated otherwise**, with source-specific exceptions requiring review. Attribute both the Bank's distribution and the underlying producing agency. [World Bank data terms](https://data.worldbank.org/summary-terms-of-use).

### What these indicators leave out

- **Health:** UN IGME mortality series combine registration and survey evidence with statistical estimation; a smooth annual series is not an annual census of deaths. Prefer the direct [UN IGME download portal](https://childmortality.org/all-cause-mortality/data/download) when uncertainty bounds and source details are required. [UNICEF methodology](https://data.unicef.org/topic/child-survival/under-five-mortality/).
- **Water:** Basic service concerns an improved source and collection time of at most 30 minutes, including queuing. It does not establish all the quality, availability, and on-premises requirements of safely managed water. All four have basic-service observations from 2000–2024 in the checked WDI response. The WHO/UNICEF JMP also provides a [documented public API](https://washdata.org/data/api) and [service definitions](https://washdata.org/topics/drinking-water). Do not replace missing safely-managed values with basic-service values.
- **Electricity:** The checked Ukraine series reports 100% access in 2024. That is not evidence of uninterrupted electricity during wartime. Reliability would need a separate outage/duration measure with comparable coverage. Likewise, national access averages hide subnational deprivation.
- **Poverty:** The current international line is $3.00 in **2021 PPP**, replacing $2.15 in 2017 PPP. Do not splice these vintages as if the threshold were unchanged. Survey years are sparse: within 1990–2025, the checked series has only six nonmissing years each for India and Rwanda. Ukraine's latest value is pre-2022 and must not be carried forward as a wartime estimate. [World Bank poverty-line revision](https://www.worldbank.org/en/news/factsheet/2025/06/05/june-2025-update-to-global-poverty-lines).

These are six initial outcome/service series, not a complete account of material welfare. Housing affordability, employment security, service quality, distribution, and environmental exposure need additional reviewed sources. Hundreds of highly overlapping indicators should not automatically receive more weight than a sparsely measured domain.

## Implementation and adaptation: usable but qualified sources

| Source | Four-country coverage evidence | Useful next variables | Scope and access limits |
| --- | --- | --- | --- |
| **WHO IHR SPAR** | Public API returned 2024 records for all four | Health-emergency management, coordination, financing, health-service provision | Government self-assessment of health-security capacities; not observed crisis performance |
| **World Bank GovTech dataset** | All four explicitly appear in the 2022 report; 2025 is a newer broad-country release whose exact rows should be inspected before ingestion | Operational digital services, uptake/performance fields where available, interoperability | Specific digital-government maturity; mixed self-report and remote evidence; not general adaptive capacity |
| **WGI Government Effectiveness** | Broad global source covering 1996–2025; exact four-country rows and source composition still need a pinned-release check | Perceptions of service quality and policy implementation | A perception composite, not direct outcome data; overlaps other governance benchmarks |
| **PEFA** | Verified national reports for Rwanda 2022 and Ukraine 2019; China example found is subnational; current comparable national India coverage not verified | Actual versus originally approved expenditure; procurement and audit follow-up | Irregular assessment dates, changing frameworks and jurisdiction levels; no common four-country annual panel established |

### WHO SPAR: a concrete no-key capacity endpoint

The current second-edition instrument has **15 capacities and 35 indicators**, with a 2021 instrument revision. The checked 2024 API response has **51 rows per country**: overall totals, capacity totals, and individual indicators. Preserve `Dim1` and `Dim2`; collapsing to `country/year` would destroy distinctions or double-count aggregates. [WHO SPAR documentation](https://www.who.int/emergencies/operations/international-health-regulations-monitoring-evaluation-framework/states-parties-self-assessment-annual-reporting), [WHO GHO API documentation](https://www.who.int/data/gho/info/gho-odata-api).

```text
https://ghoapi.azureedge.net/api/SDGIHR2021?$filter=TimeDim%20eq%202024%20and%20(SpatialDim%20eq%20'CHN'%20or%20SpatialDim%20eq%20'RWA'%20or%20SpatialDim%20eq%20'UKR'%20or%20SpatialDim%20eq%20'IND')
```

An overall row uses `Dim1=IHRSPARCAPACITYLEVEL_TOTL` and `Dim2=IHRSPARINDICATORSCORE_TOTL`. Retain `NumericValue`, source dates, dimension codes, and instrument version. The first checked row carried a May 2026 update timestamp for a 2024 observation, demonstrating why observation year and availability date must differ. Public access was verified; the exact WHO redistribution terms for the selected export still need to be recorded before a public data artifact is created. Do not present self-assessed readiness as demonstrated adaptation under a shock.

### GovTech and budget execution

The [GovTech catalog](https://datacatalog.worldbank.org/search/dataset/0037889/govtech-dataset) lists an openly downloadable December 2025 workbook under **CC BY 4.0** and editions for 2020, 2022, and 2025. It specifies **197 economies** in 2025, excluding Nicaragua, whereas earlier editions covered 198. The [program overview](https://www.worldbank.org/en/programs/govtech/gtmi) describes 48 core indicators and warns that the index is not a performance ranking. The [2022 official report](https://documents1.worldbank.org/curated/en/099035001132365997/pdf/P1694820bcef0903e091160315d2050d03b.pdf) confirms all four pilot countries, and marks China as not participating in that year's survey. Retain evidence mode and question changes; a portal's existence does not establish usage or better outcomes. The workbook was not downloaded in this audit.

For a narrower implementation question, **PEFA PI-1** compares actual aggregate expenditure with the originally approved budget. It is useful for delivery consistency but a deviation can also reflect a legitimate response to a shock. Preserve the underlying fiscal years and ratios rather than assuming letter scores are interval measurements. [PEFA indicator definition](https://www.pefa.org/node/4762), [Rwanda 2022 publication](https://www.pefa.org/news/pefa-newsflash-january-2023), [Ukraine 2019 assessment covering fiscal years 2016–2018](https://www.pefa.org/node/3676), [assessment catalog including China Rucheng County](https://www.pefa.org/assessments/list). A county report cannot stand in for China as a whole. National India coverage remains unresolved.

The [WGI documentation](https://www.worldbank.org/en/publication/worldwide-governance-indicators/documentation) describes a 2026 release using 35 perception sources and recalculated history. Keep Government Effectiveness as a separately labeled benchmark; preserve uncertainty and source composition. Do not ingest restricted underlying providers merely because the composite is public. See [existing source notes](DATA_SOURCES.md) for the current download and legacy-API issue.

No broad, validated measure of general governmental adaptation was established here. A defensible research target could instead specify a shock, response action, implementation delay, and subsequent service recovery, with pre-shock conditions and outside assistance documented. That design remains to be built. UNDP's [Future-Ready Governance Index initiative](https://www.undp.org/asia-pacific/projects/governing-through-change-towards-building-dynamic-governance-asia-and-pacific) is a relevant developing framework, but its announced 2026–2027 pilots are not an established historical four-country dataset.

## Trust: actual coverage and access

| Source | China | Rwanda | Ukraine | India | Access and temporal suitability |
| --- | --- | --- | --- | --- | --- |
| **Edelman 2026** | Included | Not included | Not included | Included | Public report; full datasets case-by-case; not a four-country solution |
| **WVS wave 7 country list** | 2018 | Not listed | 2020 | 2023 | Free download requires registration/use terms; different survey years |
| **WVS wave 6 country list** | 2012/13 | 2012 | 2011 | 2012 | An older common wave for all four, not a present-day or annual panel |
| **Afrobarometer current country roster** | Outside region | Not listed | Outside region | Outside region | Does not supply the missing Rwanda panel |
| **Gallup World Poll** | 2024 fieldwork verified | 2024 fieldwork verified | 2024 fieldwork verified | 2024 fieldwork verified | Full microdata purchased/subscribed; specific public partner datasets have narrower content |

### Edelman is relevant inspiration, with important coverage boundaries

The [2026 global report](https://www.edelman.com/sites/g/files/aatuss191/files/2026-01/2026%20Edelman%20Trust%20Barometer%20Global%20Report_Final.pdf) lists 28 markets, including China and India, but not Rwanda or Ukraine. The [release page](https://www.edelman.com/trust/2026/trust-barometer) dates fieldwork to October–November **2025**, although the report is labeled 2026.

The [official dashboard FAQ](https://www.edelman.com/trust/edelman-trust-institute/faqs) describes aggregate Excel exports for 2012–2025, with trust measured as the upper four response categories on a nine-point item. Full datasets are offered to researchers **case-by-case**, not as a verified public microdata download. It requests contact before publishing exported tables/graphics and notes online-sample bias where internet access is uneven. No request was sent. Use this as a possible licensed comparison for two countries; do not manufacture the other two or equate our document scores with its survey percentages.

### WVS offers a common older comparison, not continuous tracking

Coverage above comes from the actual [wave 7 country list](https://worldvaluessurvey.org/AJDocumentation.jsp?COUNTRY=&CndWAVE=7) and [wave 6 country list](https://www.worldvaluessurvey.org/AJDocumentation.jsp?COUNTRY=&CndWAVE=6). Wave labels are not exact fieldwork dates: the wave 7 list includes India 2023 even where general descriptions still say 2017–2022. The [wave 5 list](https://www.worldvaluessurvey.org/AJDocumentation.jsp?CndWAVE=5) also lists Rwanda 2007, China 2007, India 2006/07, and Ukraine 2006.

Candidate items are generalized interpersonal trust and confidence in specific institutions. Before comparing, review exact wording, translations, response scales, country technical reports, sampling exclusions, weights, and missing codes. Do not assume all items appear in every country/wave or use a late survey to fill earlier years. Political sensitivity and mode can affect reported trust; none of the instruments is an agenda-free reference.

The [official download conditions](https://www.worldvaluessurvey.org/AJDownloadLicense.jsp) require identity/project details and agreement, permit nonprofit research with attribution, and prohibit redistributing original files. A future adapter should read a user-obtained local file and keep it out of Git and browser assets. No form was submitted.

### Afrobarometer and Gallup

The [Afrobarometer country roster](https://www.afrobarometer.org/countries/) does **not** include Rwanda. Its [free-data offering](https://www.afrobarometer.org/data/) is valuable elsewhere but must not be mistaken for complete African coverage.

Gallup's [country fieldwork documentation](https://www.gallup.com/file/services/177797/World_Poll_Dataset_Details_081525.pdf) verifies 2024 surveys in all four. It reports telephone interviewing in China and Ukraine, face-to-face interviewing in India and Rwanda, and important territorial exclusions—for example, occupied Ukrainian areas without Ukrainian mobile coverage. Coverage of a country does not prove a particular trust question was asked there that year. The [public-datasets page](https://www.gallup.com/analytics/318923/world-poll-public-datasets.aspx) distinguishes partner-released datasets from purchased respondent-level data and subscription access. No public universal price was verified; institutional access may exist, but paid access is outside this free-only project scope. Do not scrape restricted data or infer that public country summaries license microdata redistribution.

## Crosswalk and availability work still required

Proposed identifiers for **modern observations**, to be reviewed rather than blindly merged:

| Pilot country | World Bank/WHO code | Existing V-Dem source ID |
| --- | --- | --- |
| China | `CHN` | `110` |
| Rwanda | `RWA` | `129` |
| Ukraine | `UKR` | `100` |
| India | `IND` | `39` |

The existing atlas spans 1945–2025; the sources above do not establish an equivalent time span. Current-country codes do not resolve historical sovereignty, borders, predecessor entities, excluded territories, or displaced populations. Country names also do not identify the sample universe. Keep national/subnational level, territorial coverage, reference population, source country ID, survey wave, and actual fieldwork/reference dates alongside any crosswalk.

For the next ingestion step:

1. Pin the six-series public outcome snapshot and its metadata; preserve raw gaps and underlying agency provenance. Treat 2024 outcomes as lagged observations, not live measurements of 2026.
2. Build a four-country survey inventory using original fieldwork dates; add WVS only from an authorized local download. Keep unmatched countries and years missing.
3. Review SPAR dimensions and GovTech questions as separately typed capacity evidence before choosing features. Do not add a composite and all its components with full weight.
4. Define a narrow, testable adaptation/implementation target before forecasting it. Record release availability so historical evaluation cannot use later revisions unnoticed.
5. Keep textual channels separate during calibration, with no automatic national mixture. Outcome series can test specific hypotheses about textual signals; they cannot turn rhetoric into measured performance by relabeling it.
