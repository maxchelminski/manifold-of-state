# How the text embeddings enter the interface

The **Text space** tab uses actual Gemini document embeddings to position country-channel bubbles. This is a separate representation from the global institutional atlas. The four pilot countries are China, India, Rwanda and Ukraine; the only observed publication year is 2025.

![Actual geometry in the two source channels, with shared axes](images/text-space.png)

## From an excerpt to a bubble

1. Twelve reviewed source excerpts were sent to `gemini-embedding-2` in the authorized first pilot: one official publication and two news publishers per country. Each returned a 3,072-dimensional vector. No new API calls are needed to build this view.
2. Every vector is checked for the correct dimension, finite values and nonzero length, then normalized to unit length. The projection builder verifies document-content hashes, country, publication year, channel, publisher grouping and the request identity binding the text to the model and protocol.
3. Within each country-year-channel, document vectors are averaged within publisher, then publisher averages receive equal weight. The resulting channel centroid is normalized again. This prevents publication volume alone from increasing a publisher's weight. Different publishers can still repeat the same announcement.
4. One PCA basis is fitted to the twelve document vectors. All eight country-channel centroids are projected through that same basis. Switching News / Official texts changes the selected evidence, while the PCA axes and plot scale stay fixed. This basis is not refitted by country or channel.
5. Neighbor lists use **cosine distance in all 3,072 dimensions**, calculated between country centroids in the selected channel. They do not use the three visible screen coordinates.

The first three components retain **54.61% of variance in the twelve-document reference sample**. That percentage describes the documents used to fit PCA, not the fraction of a country's society explained. PCA axes are combinations of learned coordinates; they are not named social traits or an ordering of desirable governance.

The browser receives three coordinates, nearest-neighbor distances, aggregate document/source counts, model metadata and limitations. It does not receive full document vectors, article text, quotations, publisher identities or named-concept scores. The full vectors remain in ignored local cache files.

## What has and has not been combined

| Representation | What determines its positions | Scope |
|---|---|---|
| Global institutional atlas | Recorded indicators, standardized and balanced by domain, with explicit modeling of missing values | Source country-years from 1945–2025 |
| Text space: News | Publisher-balanced embeddings of the selected news excerpts | Four countries, 2025 |
| Text space: Official texts | Embeddings of the selected official publications | Four countries, 2025 |
| Named LLM concepts | No geometry yet; responses remain under calibration and evidence review | Original and revised pilot rubrics |

No channel weights have been selected, so there is no combined national text vector and no joint institutional/text distance. The Columbia articles helped test the pipeline but have no reviewed national attribution and are excluded from this map. Missing channels never become zero vectors or invented positions. Social discourse, art and survey attitudes have not yet been collected for these profiles.

The dimensional count is real: each centroid uses 3,072 learned coordinates. Those coordinates are not 3,072 independent concepts, indicators or observations. Topic selection, language, translation and official rhetoric can dominate this tiny corpus. A bubble currently summarizes selected texts about a country; it is not a validated representation of the entire population.

## Rebuild locally

```powershell
.venv\Scripts\python scripts/build_text_atlas.py
```

This offline command reads `.cache/country-pilot.jsonl` and `.cache/country-embedding-results.json`, verifies their relationship, recomputes source-balanced centroids, and writes `public/data/text-atlas.json`. It does not read `.env` or call a provider. The public JSON allows the static site to display the view without exposing the private corpus.

The documentation figure is rendered from the same public coordinates with `scripts/render_text_figure.py`. Its optional plotting dependencies are in `requirements-figures.txt`; they are not required to run the site.

The software tests use clearly synthetic vectors and check shared axes, full-dimensional neighbor calculations, provenance mismatch rejection, absent observations, rank deficiency, and the private-data export boundary. No test fixture is exported as research data.

Extending this to a global historical representation requires a much broader dated corpus, additional languages and channels, support-type coding, and held-out measurement checks. The visual demonstrates the implemented representation; it does not establish that text similarity is social similarity or that these coordinates predict political change.
