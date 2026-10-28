# State Space

**An experimental atlas of societal states and historical trajectories.**

State Space explores the governance-manifold idea: represent a country at a particular time through many measured features, inspect its position among other societies, follow its path through history, and test whether past trajectories help predict political transitions.

This is a new, local research repository, separate from Eigenpolitics. Its first view uses real institutional observations from V-Dem, with a reproducible Python pipeline and an interactive Three.js atlas. It starts in 1945 and uses the latest observed year in the pinned source, currently 2025. It does not yet contain a comprehensive cultural representation or live LLM-derived country scores.

![The atlas with China's historical trail and its 2020 institutional profile](docs/images/atlas-desktop.png)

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
- Open the forecast experiment to compare simple baselines with current-state and historical-change models on withheld future years.

The keyboard-accessible country list also supports selection. Empty-space clicks clear the selected country. Gaps in observations break trails.

## First measured release

The checked artifact contains **13,102 country-year states**, **180 source-defined country units**, and **184 institutional measures across 14 domains** over 1945–2025. Another 306 source rows are explicitly excluded because fewer than 70% of selected measures are observed. The inspector distinguishes these coverage exclusions from absent source records. Some modules stop earlier than others, which particularly affects recent years.

The three PCA coordinates retain 56.30% of variance in the transformed feature space. Both projections have diagnostics; UMAP does not outperform PCA on the current sampled neighborhood checks. Similarity lists use the full feature space regardless of the visible projection.

The first forecasting experiment evaluates 5,761 held-out country-year origins across seven chronological folds, including 805 three-year regime-change outcomes:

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

The implementation includes a **31-concept starter dictionary** and a separate **3,072-dimensional document embedding adapter**. Both are offline by default. The first authorized live run on 28 October 2026 produced embeddings for eight Columbia calibration articles and twelve country excerpts. The country concept run used an eight-concept subset to test material conditions, implementation, adaptation and trust. The embedding adapter preserves separate source-balanced channel centroids; it does not impose a combined national vector or joint distance while channel weights remain unselected. See the [pilot run and calibration findings](docs/PILOT_RUN_2026-10-28.md) and [embedding protocol](docs/EMBEDDINGS.md).

```powershell
.venv\Scripts\python scripts/embedding_pilot.py --input .cache/columbia-pilot.jsonl
```

This approach is inspired by the author's Columbia media-framing project: language-model ratings on explicit semantic axes, followed by aggregation and geometric analysis. The new text pilot adds source balancing, evidence validation, explicit unknowns, prompt/model versioning, and resumable execution. Its outputs remain separate from the atlas until calibration supports their use.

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

Offline tests cover temporal evaluation, missingness, source balancing, request quotas, resumability, evidence validation, embedding contracts and private-to-public status export. The production site builds successfully. Initial-release browser checks covered historical identities, timeline playback, PCA/UMAP switching, camera orbit/zoom, whitespace deselection, excluded records, and the forecast/evidence views, with no console errors observed. Live concept and embedding requests have now run on the user's declared free account. Passing response checks does not establish measurement validity: review found unsupported inferences from proposed policies to delivered outcomes, documented in the [pilot report](docs/PILOT_RUN_2026-10-28.md).

![The forecast lab reports the first experiment's negative result](docs/images/forecast-lab.png)

The included GitHub Actions workflow runs offline tests and a static build when this repository is eventually pushed. It has not been run remotely, and this repository has not been published or given a GitHub remote.

## Attribution and rights

V-Dem-derived atlas data is **CC BY-SA 4.0**; see [DATA_LICENSE.md](DATA_LICENSE.md) for attribution, transformations, and scope. Software licensing for this new repository has not yet been selected. The Columbia source files and Eigenpolitics thesis are not copied into this repository.
