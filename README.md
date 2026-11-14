# Manifold of State

**An experimental atlas of societal states and historical trajectories.**

Manifold of State explores the governance-manifold idea through **State Space**, its interactive atlas: represent a country at a particular time through many measured features, inspect its position among other societies, follow its path through history, and test whether past trajectories help predict political transitions.

The repository is [maxchelminski/manifold-of-state](https://github.com/maxchelminski/manifold-of-state). This research project is separate from Eigenpolitics. The global view uses 258 recorded indicators from the pinned V-Dem country-year package, with a reproducible Python pipeline and an interactive Three.js atlas spanning 1945–2025. A separate **Text space** view uses actual 3,072-dimensional document embeddings for four country cases in 2025. Neither view is a comprehensive representation of national culture; named-concept scores remain under calibration.

![Actual text-embedding geometry for news and official texts, with shared axes](docs/images/text-space.png)

The figure uses the same fitted coordinates as the interactive Text space tab.

## Explore locally

Requirements: Node.js 22.12+ (or a supported newer release) and a modern browser with WebGL2. The included generated JSON lets you explore without running the scientific pipeline or configuring an API key.

```powershell
npm ci
npm run dev
```

Open **http://127.0.0.1:4175/**. The development server binds to loopback. `npm run build` creates a static `dist/` site; `npm run preview` previews that build.

In the atlas:

- Orbit and zoom through an actual 3D projection; reset the camera at any time.
- Move the year slider or play the history, with a shared coordinate frame across years.
- Select a country to inspect its historical trail, source coverage, raw measurements, and nearest countries in the full analysis space.
- Compare PCA with a nonlinear UMAP projection and inspect projection quality.
- Switch to **Text space** to compare China, India, Rwanda and Ukraine through news or official-text embeddings, with shared axes and full-dimensional cosine neighbors.
- Open the forecast experiment to compare simple baselines with current-state and historical-change models on withheld future years.

The keyboard-accessible country list also supports selection. Empty-space clicks clear the selected country. Gaps in observations break trails.

## First measured release

The expanded artifact contains **13,380 country-year states**, **182 source-defined country units**, and **258 recorded indicators across 17 domains** over 1945–2025. It restores newer modules and adds reviewed measures of state capacity, legal and institutional arrangements, health and demography. The visual atlas now admits features present in at least 30% of source rows and states with at least 50% of retained features present, uniformly across countries. Another 28 source rows remain outside that rule.

China is plotted for all 81 source years, including 2025: **194/258 reference measures are present (75.2%)**, or **194/209 source-active measures that year (92.8%)**. Forty-nine measures stop globally before 2024. The inspector distinguishes source-wide inactivity, observed values and median-filled modeling inputs; missing raw values stay null.

The three PCA coordinates retain **48.88%** of variance in the expanded transformed feature space. Both projections have diagnostics: PCA has higher sampled trustworthiness, while UMAP has slightly higher nearest-neighbor overlap. Similarity lists use the full feature space regardless of the visible projection.

The forecasting experiment retains the original 225 candidate inputs and training-only 70% coverage gates. Its predictions and metrics are unchanged by the visual expansion: 5,761 held-out country-year origins across seven chronological folds, including 805 three-year regime-change outcomes:

| Model | Brier score, lower is better | ROC AUC |
| --- | ---: | ---: |
| Regime base rate | 0.12034 | 0.57451 |
| Current-state logistic model | 0.12536 | 0.69120 |
| State plus trailing-change model | 0.12875 | 0.68964 |

**Adding the chosen trajectory features did not improve prediction.** The richer models rank events better than the regime baseline but make worse probability estimates by Brier score. These results support further measurement work, not a claim of validated governance forecasting. Details, per-fold results, and uncertainty limits are in [METHODOLOGY.md](docs/METHODOLOGY.md) and the site's Forecast lab.

## Rebuild the research outputs

Python 3.11+ is recommended; this prototype was built and checked with Python 3.13. Downloaded source data and intermediate artifacts stay in ignored `.cache/`.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts/ingest.py
.venv\Scripts\python scripts/build_atlas.py
.venv\Scripts\python -m unittest discover -s tests -v
```

Ingestion verifies pinned source SHA-256 checksums. `scripts/ingest.py --offline` reuses a verified existing cache. Building the atlas fits the retrospective projections separately from the training-only transformations used for prediction. The first UMAP run may take longer while numerical kernels compile.

## The richer text direction

The intended representation combines a large, expandable set of **named LLM-scored concepts** with learned document embeddings and other measured evidence. One integrated national profile will retain source contributions underneath. Domestic news, official documents, social discourse, and cultural expression are candidate channels; publication volume must not determine a country's position.

The first country-text comparison focuses on **China, Rwanda, Ukraine, and India**. Source channels stay separate during calibration; their eventual weights have not been selected.

The confirmed scale is thousands of total features: many named concepts complemented by large learned embeddings. Material outcomes, adaptation, policy implementation capacity, and trust are central interests. The institutional baseline is not the limit of that representation.

The implementation includes a **31-concept starter dictionary** and a separate **3,072-dimensional document embedding adapter**. Provider adapters are offline by default. The first authorized live run on 28 October 2026 produced embeddings for eight Columbia calibration articles and twelve country excerpts. The country concept run used an eight-concept subset to test material conditions, implementation, adaptation and trust. The **Text space** view now projects the twelve country embeddings into a shared PCA frame, retaining **54.61% of document-reference variance**. It preserves separate publisher-balanced news and official centroids and uses all 3,072 coordinates for neighbor distances. There is no combined national text vector or joint institutional/text distance while channel weights remain unselected. See [how the text map works](docs/TEXT_ATLAS.md), the [pilot findings](docs/PILOT_RUN_2026-10-28.md) and the [embedding protocol](docs/EMBEDDINGS.md).

```powershell
.venv\Scripts\python scripts/embedding_pilot.py --input .cache/columbia-pilot.jsonl
```

This approach is inspired by the author's Columbia media-framing project: language-model ratings on explicit semantic axes, followed by aggregation and geometric analysis. The new text pilot adds source balancing, evidence validation, explicit unknowns, prompt/model versioning, and resumable execution. Named-concept scores remain outside both maps during calibration. Document embeddings are inspectable in their own experimental view and do not alter the global institutional coordinates.

To regenerate the text geometry from the already-computed private embeddings, run `.venv\Scripts\python scripts/build_text_atlas.py`. This makes no API calls and exports derived coordinates and aggregate counts without source text or full vectors.

The local Columbia calibration contains eight deduplicated articles from eight publishers. Its initial offline preview made zero API calls; the later authorized live run is recorded separately. The articles have no inferred national attribution and cannot populate country profiles. Source texts, quotations, model responses and vectors stay in ignored local storage. The site's Evidence view shows only an aggregate processing snapshot.

```powershell
.venv\Scripts\python scripts/text_pilot.py --input .cache/columbia-pilot.jsonl --config config/columbia_frames.json
```

That command previews an already prepared local subset. To prepare your own subset from the original project, run `scripts/prepare_columbia_pilot.py --input PATH_TO_PARQUET`; repeat `--input` to combine files. The original files are not distributed here. See the [Columbia inspiration audit](docs/COLUMBIA_INSPIRATION.md) for what carries over and what changes.

See [TEXT_MEASUREMENTS.md](docs/TEXT_MEASUREMENTS.md) for the local pilot format, preview and execution commands, free-tier configuration, and its limits. API keys belong only in the ignored local `.env` file or the Python process environment. No API key is required or sent by the website. No paid API usage is authorized; execution requires explicit confirmation of a free-tier project.

## What the picture means

The 3D scene is a projection of selected measurements, not a demonstration that societies literally occupy a three-dimensional manifold. Its neighbors, coverage, feature values, and diagnostics make that projection inspectable. The institutional baseline reflects a particular expert-coded source and does not encompass a country's culture or all perspectives within it.

The event experiment uses V-Dem's regime categories and retrospective revised data. It is an evaluation of a specific measurable target, not a general revolution detector, a causal model of history, or a validated policy simulator. Past and future records are separated in model fitting, but historical source revisions still limit claims about what would have been knowable at the time.

Read the [research vision](docs/VISION.md), [source audit](docs/DATA_SOURCES.md), [methodology](docs/METHODOLOGY.md), and [browser data contract](docs/DATA_CONTRACT.md). These distinguish implemented behavior from research questions and future integrations.

The [outcome and trust source plan](docs/OUTCOME_SOURCES.md) records verified coverage for the four-country comparison, including publicly accessible material outcomes and the limits of Edelman, WVS, and other survey sources. Those additional datasets have not yet been integrated into the map.

## Verification

All **101 offline tests pass**, covering temporal evaluation, missingness, source balancing, request quotas, resumability, evidence validation, embedding contracts, reviewed feature selection and derived-geometry exports. The production site builds successfully. Initial-release browser checks covered historical identities, timeline playback, PCA/UMAP switching, camera orbit/zoom, whitespace deselection, excluded records, and the forecast/evidence views, with no console errors observed. The new Text space interaction/layout has not been browser-verified: app approval timed out before input. Its actual numerical geometry was independently rendered and inspected in the documentation figure. Live concept and embedding requests have run on the user's declared free account; this expansion reused those vectors without additional API calls. Passing response checks does not establish measurement validity: review found unsupported inferences from proposed policies to delivered outcomes, documented in the [pilot report](docs/PILOT_RUN_2026-10-28.md).

![The forecast lab reports the first experiment's negative result](docs/images/forecast-lab.png)

![Initial atlas interface, before the expansion to 258 indicators](docs/images/atlas-desktop.png)

The institutional screenshot shows the initial interface and its earlier 184-feature dataset. Current numerical outputs are the expanded release described above.

The included [GitHub Actions workflow](.github/workflows/check.yml) runs offline tests and a static build on pushes and pull requests. Check [the repository's Actions page](https://github.com/maxchelminski/manifold-of-state/actions) for remote run results. The workflow does not deploy a hosted website or make provider API calls.

## Attribution and rights

V-Dem-derived atlas data is **CC BY-SA 4.0**; see [DATA_LICENSE.md](DATA_LICENSE.md) for attribution, transformations, and scope. Software licensing for this new repository has not yet been selected. The Columbia source files and Eigenpolitics thesis are not copied into this repository.
