# Manifold of State

*Can we model historical societies as points along a high-dimensional manifold, and can modern LLM interpretability allow us to quantify social and cultural formations that standard indicators do not directly speak to?*

I came to this project from a background in economics and quantitative social science, after spending a lot of time wondering how far relatively simple mathematics can actually take us when studying complex human systems. Critics of cliodynamics make a serious objection: the social formations of the past cannot, and should not, be reduced to quantifiable points in phase space, because doing so flattens each society's particular circumstances, cultural norms, and internal dynamics. That skepticism deserves an honest empirical test rather than a hand-wave.

My working hypothesis is that there exists a probabilistic order governing how states evolve — one where societies occupy a high-dimensional manifold with basins of attraction pulling them toward stable equilibria, saddle points hosting periods of transition, and familiar economic regularities like the Kuznets curve appearing as low-dimensional slices of that deeper geometry. To test this with statistical rigor, I combined institutional and macroeconomic panels (`13,380` country-years, `1945–2025`) with a late-2026 mechanistic interpretability method, **ICA Lens**, applied to **`Qwen/Qwen3.5-9B-Base`** across thousands of diplomatic, central bank, and parliamentary texts.

---

## Core findings

Every claim below was evaluated out of sample (`GroupKFold(5)` by country or chronological folds with `outcome_end <= train_end`), with `1,000×` country-clustered bootstrap intervals. Inside the cultural/AI circuit suite (`manifold/cultural_circuits.py`), unsupervised quant OLS orthogonalization, calendar-year demeaning, and entity-neuron filtering all exclude test-fold countries completely (`~te_mask`).

### 1. Kinetic instability beats static position
My original intuition was that transitions happen in sparse, empty regions of the state space — "saddle points." Testing that directly refuted it (`ρ = −0.012, p = 0.189`). What *does* predict three-year regime transitions is rotationally invariant **scalar manifold speed**, `s_k(t) = log(1 + ‖x(t) − x(t − k)‖₂)`:

- Across the matured panel (`n = 12,077` origins), scalar speed strongly correlates with upcoming 3-year change (**`ρ = +0.1909, p = 4.45×10⁻¹⁰³`**; top-quartile rate `23.8%` vs. bottom-quartile `6.9%`, **`3.45×`**), symmetrically across democratization (`AUC = 0.638`) and backsliding (`AUC = 0.649`).
- On the frozen chronological benchmark (`n = 5,761` held-out origins, `805` transitions, 7 folds `1989–2019`), adding just **two scalar speeds** strictly improves both Brier score and ROC AUC inside every model family we tested — linear, Platt-calibrated linear, and `HistGradientBoosting` (**`Brier 0.11221, AUC 0.72321`** vs. `0.12034` regime base rate).
- A 6-parameter speed-only model beats both the base rate and a 225-feature model on **wholly unseen countries and continents**, and transfers to an independent non-V-Dem target: World Bank high-inflation crisis onset (`>20%`, `n = 4,137`, adding `speed_1y`: **`AUC 0.720 → 0.753`**, `ΔBrier = +0.00183 [+0.00087, +0.00288]`).
- Breaking speed down by institutional domain shows a consistent first-mover ordering: **regime support** (`AUC = 0.621`) and **civil liberties** (`0.616`) destabilize first, executive/judicial/legislative constraints lean strongly toward backsliding, and formal **voting institutions** (`0.570`) and **education/ideology** (`0.569`) move last.

### 2. Intrinsic compression and the Kuznets residual
Naive pooled TwoNN estimates suggest the governance manifold is only `~1.7–2.2` dimensions, which turned out to be an autocorrelation artifact (each country's nearest neighbors are its own adjacent years). Restricting to **122 fixed indicators (`≥98%` observed, `1955–2025`)** with cross-sectional annual slices reveals a real **`~12–18` dimensional manifold** (balanced; `~14–22` global z-score) that compressed substantially after the Cold War (`~18` dims in 1970 → `~12–14` in 2005–2025). On all-years World Bank data (`n = 2,241`), the Kuznets inverted-U peaks at **`$3,752` PPP GDP/capita** (`R² = 0.202`), and 10-D institutional PCA recovers **`35%–44%` of the unexplained Kuznets Gini residual** (`5-fold random KFold`, within-country/cross-year; `n = 2,210` `1990–2024` V-Dem join peaks at `$3,587`, `CV R² = +0.442`).

### 3. Quantifying cultural formations *beyond* GDP and V-Dem via ICA Lens
Demonstrating that LLM activations recover existing metrics like GDP or V-Dem would not answer the cliodynamics critique. Instead, I asked whether **Layer-15 activations of `Qwen/Qwen3.5-9B-Base`** projected through pretrained **`neuronpedia/icalens-qwen3.5-9b-pt`** capture cultural values that **15 quantitative macro and institutional indicators** (V-Dem PC1–10, regime, GDP, life expectancy, Gini, CPI inflation) miss.

Using **`7,897` UN General Debate speeches (`1970–2017`, `202` countries, `12.03M` tokens)**, **`620` Central Bank communications (`1995–2026`, `25` countries)**, and **`267` multilingual `ParlaSent` parliamentary debates (`1995–2022`, `7` countries)**:

- **Unseen-country recovery:** On held-out countries from UN speeches alone, ICA Lens recovers `V-Dem PC1` (`R² = +0.717`), `life expectancy` (`+0.702`), `TI CPI` (`+0.695`), `log GDP/capita` (`+0.650`), `regime` (`+0.593`), and `Cantril life satisfaction` (`+0.528`), decisively beating TF-IDF and SVD baselines across both UN and Central Bank corpora.
- **Zero-shot cross-lingual transfer:** On unseen European/Balkan parliamentary debates, ICA Lens separates `opposition` from `coalition` speakers zero-shot at **`AUC = 0.807` (`75.3%` accuracy)** vs. TF-IDF `0.599` (`60.9%`).
- **Orthogonal cultural circuits (16-dimension atlas, strict in-fold preprocessing):** With test-fold countries excluded from OLS orthogonalization, year-demeaning, and entity filtering, **7 of 16 cultural dimensions pass a strict 95% bootstrap CI `> 0`**: `Uncertainty Avoidance` (`UAI`, **`ΔR² = +0.313 [+0.194, +0.440]`**), `Long-Term Orientation` (`LTO`, **`+0.274 [+0.164, +0.387]`**), `Individualism` (`IDV`, **`+0.214 [+0.087, +0.325]`**), `Indulgence vs. Restraint` (`IVR`, **`+0.204 [+0.108, +0.294]`**), `WVS Social Trust` (`+0.183 [+0.066, +0.306]`), `TI CPI` (`+0.026 [+0.004, +0.051]`), and `WVS Moral Traditionalism` (`+0.021 [+0.001, +0.041]`). *(`Wellcome Science Trust`, `n = 138`, drops from `+0.133` to `+0.096 [−0.032, +0.220]` under strict fold-only preprocessing.)* Deep culture is not encoded in single toggle neurons — it lives in **nearly disjoint multi-neuron circuits** (mean pairwise top-25 Jaccard overlap **`0.008`**, median **`0.000`**), and weighted `K = 15` circuit steering beats single-neuron steering on **`7/8` axes (`one-sided sign test p = 0.035`)**.
- **Material base → elite discourse:** Bidirectional two-way fixed-effects lead–lag tests across both UN speeches and Central Bank communications show the same asymmetry: **institutional and inflation shifts precede elite rhetorical shifts** (`p < 0.001`), while the reverse direction is null.

![16-dimension orthogonal cultural atlas and multi-neuron circuit steering](docs/figures/fig8_cultural_circuits.png)

### 4. The post-GenAI phase transition in global AI attitudes (`2019–2021` → `2025`)
Pairing the pre-ChatGPT **Lloyd's Register Foundation World Risk Poll (`2019–2021`, `n = 144`)** with the **Stanford HAI AI Index Report 2026** (`arXiv:2606.15708`, Fig. 9.1.5 — **Ipsos AI Monitor 2025**, `n = 30`, the latest open country-level wave available) reveals a dramatic structural inversion:

- Before consumer GenAI (`2019–2021`), AI optimism was orthogonal to democracy (`ρ = −0.053`) and GDP (`+0.048`), tracking general trust in people and technology.
- By `2025`, **every structural correlate flipped sign** into a sharp core–periphery divide: `Individualism` (`+0.169 → −0.790`), `Democracy / V-Dem` (`+0.296 → −0.753`), `Integrity / CPI` (`+0.476 → −0.670`), `Power Distance` (`−0.390 → +0.612`), `log GDP/capita` (`+0.426 → −0.596`), `Life Expectancy` (`+0.467 → −0.573`), and `WVS Social Trust` (`+0.774 → −0.443`).
- Most strikingly, **pre-AI (`1970–2017`) `Qwen3.5-9B` ICA activations** — extracted from UN speeches written **8+ years before** the 2025 survey — predict **`2025` AI nervousness strictly beyond all 15 quantitative metrics** (`Quant R² = −0.094` → `Quant + Pre-AI ICA R² = +0.311` [`ICA on residual R² = +0.370`], **`ΔR² = +0.405 [+0.079, +0.651]`**), as well as `AI Net Mood` (`ΔR² = +0.236 [+0.026, +0.394]`) and `AI Excited %` (`ΔR² = +0.100 [+0.016, +0.198]`).

![Post-GenAI phase transition (2019-2021 to 2025) and pre-AI ICA prediction](docs/figures/fig9_ai_attitudes_manifold.png)

---

## What did not hold

As I audited the pipeline, several tempting ideas failed under control checks. I keep them here because the positive findings only matter relative to what did *not* survive:

1. **Static sparse density is not a saddle point:** same-year k-NN density does not predict transitions (`ρ = −0.012, p = 0.189`).
2. **Signed 225-D change vectors hurt forecasting:** `Brier 0.12536 → 0.12875` (`95% CI [−0.00684, −0.00003]`).
3. **Pooled TwoNN collapses to `1.73–2.23`:** pure within-country temporal autocorrelation, not manifold dimension.
4. **Entity artifact neuron caught:** `ica_0194` collapsed from `r = +0.379` to `+0.058 (p = 0.19)` when China was removed; logit-lens revealed Chinese surnames.
5. **Wikimedia civic velocity confound:** raw cosine velocity (`AUC = 0.736`) matched article-length delta (`0.738`); length-residualized within-country velocity vanished to null (`ρ = +0.0001, p = 0.999`).
6. **Kinetic speed boundary on armed conflict:** on UCDP/PRIO v25.1 conflict onset, static V-Dem levels are strong (`AUC = 0.842 / 0.858`), while scalar kinetic speed adds zero.
7. **Diplomatic rhetoric lags institutions:** orthogonal UNGD cultural axes do not improve short-horizon regime-change (`ΔBrier = −0.00028`), inflation (`−0.00003`), or conflict (`−0.00094`) onset prediction, and single year-demeaned cultural neurons steer weakly on their own despite strong leave-one-topic-out correlations.

---

## Explore the interactive atlas

The included generated JSON lets you inspect the 3D **State Space** explorer (`1945–2025`, PCA vs. UMAP, historical trails, nearest neighbors, and separate **Text space** view) locally without running the Python pipeline or setting any API keys.

Requirements: Node.js 22.12+ and a browser with WebGL2.

```powershell
npm ci
npm run dev
```

Open **http://127.0.0.1:4175/**. Run `npm run build` for a static production bundle.

---

## Reproduce and verify

Python 3.11+ is recommended (checked with Python 3.13). Raw corpora, model weights, and intermediate artifacts stay in ignored `.cache/`.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt

# Strict lint, typing, and offline tests
.venv\Scripts\ruff check manifold tests/test_manifold_core.py tests/test_sources.py tests/test_dynamics_forecast.py tests/test_ica_lens.py tests/test_benchmarks.py tests/test_cultural_manifold.py tests/test_cultural_circuits.py tests/test_domestic_dynamics.py tests/test_ai_attitudes.py tests/test_ai_attitudes_2026.py
.venv\Scripts\pyright manifold
.venv\Scripts\python -W ignore::DeprecationWarning -m unittest discover -s tests -v
.venv\Scripts\python -m pytest tests/test_ica_lens.py -q

# Rebuild core institutional atlas & analysis modules
.venv\Scripts\python scripts/ingest.py
.venv\Scripts\python scripts/build_atlas.py
.venv\Scripts\python -m manifold.cultural_manifold
.venv\Scripts\python -m manifold.cultural_circuits
.venv\Scripts\python -m manifold.domestic_dynamics
.venv\Scripts\python -m manifold.ai_attitudes
.venv\Scripts\python -m manifold.ai_attitudes_2026
```

The GitHub Actions workflow in [.github/workflows/check.yml](.github/workflows/check.yml) runs `ruff`, `pyright`, unit tests, `pytest`, and `npm run build` on every push and pull request.

---

## Documentation & attribution

- [docs/PAPER_DRAFT_2026.md](docs/PAPER_DRAFT_2026.md) — full draft paper with tables, methods, and limitations
- [docs/METHODOLOGY.md](docs/METHODOLOGY.md) — modeling protocol, coverage gates, and chronological splits
- [docs/VISION.md](docs/VISION.md) — original project design and open research questions
- [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) — source audit and checksum verification
- [LICENSE](LICENSE) — original software and project documentation are licensed under the **MIT License** (`Copyright (c) 2026 Maximilian Chelminski`)
- [CITATION.cff](CITATION.cff) — machine-readable citation metadata (adds GitHub's *Cite this repository* button)
- [DATA_LICENSE.md](DATA_LICENSE.md) — V-Dem-derived atlas data is **CC BY-SA 4.0**; third-party datasets retain their respective licenses and attribution
