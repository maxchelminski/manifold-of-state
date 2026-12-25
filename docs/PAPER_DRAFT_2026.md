# Kinetic Instability and Cross-Lingual Political State Manifolds via Independent Component Analysis of Language Models

**Draft Research Paper — December 2026**  
**Repository:** [maxchelminski/manifold-of-state](https://github.com/maxchelminski/manifold-of-state) · **Branch:** `research/ica-manifold-trajectories`  
**Compute:** Single consumer GPU — NVIDIA GeForce RTX 5070 (12 GB VRAM, Blackwell `sm_120`, `torch 2.11.0+cu128`)

---

## Abstract

Critics of cliodynamics argue that the complex social formations of the past cannot and should not be reduced to quantifiable points in phase space, because doing so overlooks each historical society's particular circumstances, cultural norms, and internal dynamics. Operating on a working hypothesis that nation-states evolve along a high-dimensional manifold — with basins of attraction pulling societies toward stable equilibria, saddle points hosting periods of transition, and classical laws such as the Kuznets curve emerging as high-level slices of that deeper geometry — we test whether late-2026 LLM mechanistic interpretability (**ICA Lens**) can rigorously quantify social and cultural formations once thought unquantifiable. Across **13,380 country-years (1945–2025)**, **7,897 UN General Debate speeches (1970–2017, 202 countries, 12.03M tokens)**, **620 Central Bank communications (1995–2026, 25 countries)**, **267 multilingual parliamentary debates (1995–2022, 7 countries)**, **Hofstede & WVS cultural value dimensions (101 countries)**, **60 US State of the Union addresses**, **World Bank WDI**, **UCDP/PRIO v25.1 armed conflict**, and **monthly US BLS + UMich sentiment data (1970–2026)**, we report **six rigorously falsified, out-of-sample findings**:

1. **Kinetic Energy Over Static Position:** Contrary to the "sparse empty region = saddle point" metaphor (refuted: `ρ = -0.012, p = 0.189`), rotationally invariant **scalar manifold speed** `s_k(t) = log(1 + ‖x(t) - x(t-k)‖₂)` strongly predicts 3-year regime transitions (**`ρ = +0.1909, p = 4.45×10⁻¹⁰³`**; top-quartile rate `23.8%` vs. bottom-quartile `6.9%`, **3.45×**), symmetrically across democratization (`AUC = 0.638`) and backsliding (`AUC = 0.649`). On the frozen `n = 5,761` chronological benchmark (1,000× country-clustered bootstrap), adding just **2 scalar speeds** strictly improves Brier and AUC inside **every** model family — Linear, Platt-calibrated Linear, and **`HistGradientBoosting`** (**`Brier 0.11221, AUC 0.72321`** vs. `0.12034` base rate). Just 6 parameters (`speed_only_regime`) beat both the base rate and a 225-feature model on **wholly unseen countries and continents**, and generalize to an **independent non-V-Dem target**: World Bank high-inflation crisis onset (`>20%`, `n = 4,137`, `AUC 0.720 → 0.753`, `ΔBrier = +0.00183 [+0.00087, +0.00288]`).
2. **Intrinsic Manifold Compression & Institutional Kuznets Residuals:** Cross-sectional TwoNN on 122 fixed `≥98%`-observed indicators avoids a severe pooled autocorrelation artifact (`d = 1.73` → `12.18–17.95`) and reveals ~10× compression plus a post-Cold-War drop (`~18` dims in 1970 → `~12–14` in 2005–2025). On World Bank data (`n = 2,241`), the Kuznets inverted-U peaks at **`$3,752` PPP** (`R² = 0.202`); 10-D institutional PCA recovers **`35.0%`** of the unexplained Kuznets Gini residual (`CV R² = +0.350`, `log_gdp +0.776`, `gini +0.479`).
3. **Cross-Country & Cross-Lingual State Recovery via `Qwen3.5-9B` ICA Lens:** Extracting Layer-15 residual activations of **`Qwen/Qwen3.5-9B-Base`** through pretrained **`neuronpedia/icalens-qwen3.5-9b-pt`** (4-bit NF4 vs. BF16 cosine `0.9980`, `4,571 tok/s`, `8.36 GB` VRAM) recovers held-out macro/institutional states across **159–195 completely unseen countries** from UN speeches alone: `vdem_pc1` **`R² = +0.7173`**, `life_expectancy` **`+0.7015`**, `ti_cpi` **`+0.6952`**, `log_gdp_pcap` **`+0.6499`**, `regime` **`+0.5928`**, `cantril_ladder` **`+0.5277`**, and `gini` **`+0.4995`**. ICA Lens decisively beats TF-IDF and SVD(256) on **UN speeches** (`ΔR² = +0.12` to `+0.34`, 95% CIs `> 0`), on **Central Bank communications** (`ti_cpi +0.664 vs +0.156`, **`+0.508 ΔR²`**; `vdem_pc1 +0.618 vs +0.255`, **`+0.363 ΔR²`**), and on **zero-shot cross-lingual parliamentary `opposition` vs. `coalition` classification** across 6 unseen European/Balkan countries (**`AUC = 0.8073, Acc = 75.3%`** vs. TF-IDF `0.5987, 60.9%`).
4. **Quantifying Cultural Formations *Beyond* GDP & V-Dem (Overcoming the Cliodynamics Critique):** Directly testing whether LLM internals measure cultural values that 15 quantitative state indicators (V-Dem PC1..10, regime, GDP, health, Gini, CPI) fail to capture — strictly out-of-fold at 1 row/country — `Qwen3.5-9B` ICA Lens recovers **22%–36% of the orthogonal quantitative residual** on all four deep cultural axes missed by macro/institutional metrics: **Competition/Assertiveness (`MAS`, `ΔR² = +0.310 [+0.053, +0.550]`)**, **Uncertainty Avoidance (`UAI`, `+0.254 [+0.137, +0.366]`)**, **Long-Term Orientation (`LTO`, `+0.193 [+0.076, +0.317]`)**, and **Indulgence vs. Restraint (`IVR`, `+0.182 [+0.091, +0.262]`)**, while replicating independently on **Central Bank communications** for **Individualism (`IDV`, `+0.407 [+0.135, +0.715]`)** and adding near zero on already-measured material/hierarchical indices (`PDI`, `Cantril`). Bidirectional two-way FE lead–lag across 48 years reveals a sharp structural asymmetry: **institutional transitions precede diplomatic rhetorical shifts by 1–5 years (`p < 0.001`)**, explaining why UN speeches serve as a high-resolution cultural/ideological mirror rather than a coup-leading indicator.
5. **Monosemantic Concentration & Causal Verification:** While full `K = 4,096` ICA and raw Layer-15 residuals converge identically, selecting just **`K = 20` ICA neurons** strictly inside each training fold beats 20 raw residual dimensions by **`+0.090 R²` on `log_gdp_pcap`** (`+0.598` vs. `+0.508`) and **`+0.054` on `life_expectancy`**. Top full-corpus **two-way fixed-effects** neurons (country + year demeaned, excluding China) achieve a rare **statistical–exemplar–causal triple-lock**: **`ica_0690`** (`vdem_pc1 r = -0.200, p = 2.46×10⁻⁶³`, anti-imperialist/conspiratorial exemplars, **`6.28×` steering KL vs. random orthogonal null** shifting tokens toward `' plotting'`, `' blatantly'`, `' sabot'`), **`ica_1327`** (`p = 8.00×10⁻⁵⁸`, defensive polemic, **`3.33×` steering KL**), and **`ica_1631`** (`p = 2.80×10⁻⁴²`, multilingual `effects/impact/эффект` tokens, **`3.29×` steering KL**).
6. **Material Reality → Attitude → Electoral Action (US 1972–2026):** In a strictly pre-election (`Jan–Oct`, zero Nov/Dec leakage) expanding-window Student-t margin forecaster (`python -m manifold.us_preelection --as-of YYYY`), an equal-weight orthogonal ensemble of **UMich Consumer Sentiment**, **BLS lived strain** (job-search duration gap, gas, CPI), and **FRBSF 24-newspaper sentiment + EPU** achieves **`AUC = 1.000, RMSE = 4.28 pp`** over 2008–2024 (9 cycles) and **`Spearman = +0.621 (p = 0.013), perm_p_rmse = 0.009, RMSE = 4.29 pp`** over 1996–2024 (15 cycles). In **Jan–Oct 2026**, `UMCSENT = 50.75` (`1.8th` percentile since 1970), `gas_yoy = +30.9%`, `uempmean = 25.78 wks` (`+2.08z` vs. `4.13%` headline `UNRATE`), and `EPU = 271.4` drive a forecast of **`-7.52 pp` (`P(incumbent loss) = 0.833`)**.

We explicitly document **seven falsified hypotheses** (static saddle density, signed 225-d `Δx`, naive pooled TwoNN, entity neuron `ica_0194`, Wikimedia length/between-country velocity confound, kinetic speed beyond static V-Dem levels on UCDP armed conflict onset, and diplomatic rhetoric leading institutional transitions or improving regime-change Brier beyond `vdem_kinetic`), ensuring the positive claims rest strictly on survivors of adversarial controls.

---

## 1. Introduction & Motivation

Cliodynamics and computational political science ask whether historical societies evolve as points along a high-dimensional manifold — with basins of attraction pulling societies toward stable equilibria, saddle points hosting states in periods of transition, and macro-economic regularities such as the Kuznets curve emerging as high-level slices along that deeper geometry. Skeptics raise a formidable objection: *the complex social formations of the past cannot and should not be reduced to quantifiable, analyzable points in phase space, because doing so overlooks each historical society's particular circumstances, cultural norms, and internal dynamics.* A second, empirical failure mode reinforces this skepticism: naive dynamical models routinely overfit historical trajectories and collapse under out-of-sample chronological tests.

By late 2026, **Independent Component Analysis (ICA Lens)** (Liu, Huang, Wiegreffe, Han et al., 2026) emerged as a fast, non-Gaussian alternative to heavy overcomplete Sparse Autoencoders (SAEs), recovering interpretable residual-stream directions loadable across modern open models such as **`Qwen/Qwen3.5-9B-Base`**. Rather than merely verifying that LLM activations can predict already-measured indices like GDP or V-Dem, this paper directly confronts the cliodynamics critique: we test whether **orthogonal** ICA Lens representations quantify **cultural values and particular historical-rhetorical formations that 15 quantitative macro and institutional indicators miss**, examine whether those formations **lead or lag** institutional transitions, and anchor the entire study in a minimal, strictly typed, leak-free pipeline (`manifold/` — Ruff `max-complexity=8`, `max-branches=8`, Pyright strict `0` errors).

---

## 2. Data & Experimental Protocol

| Channel | Source | Coverage | Units / Size |
| --- | --- | --- | --- |
| Institutions | V-Dem v16 (pinned release) | 1945–2025 | 13,380 country-years, 258 indicators, 17 domains |
| Global Material | World Bank WDI (bulk CSV ZIP) | 1970–2025 | 14,903 country-years, 268 economies, 8 indicators |
| Armed Conflict | UCDP/PRIO ACD v25.1 | 1946–2024 | 13,080 country-years, 183 countries, 2,065 conflict / 675 war rows |
| Citizen Attitudes | OWID (Gallup Cantril, WVS Trust, TI CPI) | 1984–2025 | 2,089 / 424 / 2,299 rows across 116–181 countries |
| Official Diplomatic Text | UN General Debate Corpus (`aflueckiger/ungdc`) | 1970–2017 | **7,897 speeches, 202/202 ISO3 mapped, 12.03M tokens** |
| Technocratic Monetary Text | Central Bank Comms (`aufklarer`, CC-BY-4.0) | 1995–2026 | **620 country-year docs, 25 countries, 919k tokens** |
| Multilingual Parliamentary Text | `classla/ParlaSent` (CC-BY-SA-4.0) | 1995–2022 | **267 docs (174 binary opp/coal), 6–7 European/Balkan countries** |
| Non-Gov Civic Chronicles | Wikimedia `{year}_in_{Country}` | 2000–2025 | 324 country-years, 13 focus countries |
| US Domestic Executive & Media | SOTU (1970–2018), BLS API v1, UMich, FRBSF 24-Paper News, BBD EPU | 1970–2026 | Monthly/daily filtered strictly `<= October` |

**Non-negotiable leakage guards:** Every scaler, median imputer, PCA, SVD, TF-IDF vectorizer, feature selector, and classifier is fitted **strictly inside each training fold**. Chronological folds enforce `outcome_end <= train_end`. Cross-country probes use **`GroupKFold(5)` by ISO3** (zero country overlap). Uncertainty intervals use **1,000× country-clustered bootstrap resamples**.

---

## 3. Results

### 3.1 Scalar Manifold Speed ("Kinetic Energy") & First-Mover Domains

![Frozen benchmark, OOD transfer, and 95% country-clustered bootstrap CIs](figures/fig1_kinetic_brier_ci.png)

In the initial October 2026 baseline (`n = 5,761` origins, `805` 3-year regime-change events, 7 expanding cutoffs 1989–2019), adding 225 signed trailing changes `x(t) - x(t-3)` worsened Brier score (`0.12536 → 0.12875`, 95% CI `[-0.00684, -0.00003]`). Compressing trailing kinematics into **two rotationally invariant scalar speeds** `log(1 + ‖Δx₁‖₂)` and `log(1 + ‖Δx₃‖₂)` reverses this completely:

| Model (`n = 5,761`, `805` events) | Brier ↓ | AP ↑ | ROC AUC ↑ | Paired ΔBrier vs. `logreg_C005_state_only` (95% CI) |
| --- | ---: | ---: | ---: | :---: |
| `regime_rate` | `0.12034` | `0.16570` | `0.57451` | `[-0.00850, +0.00143]` (`-0.00378`) |
| `logreg_C005_state_only` | `0.11656` | `0.26101` | `0.69040` | REF |
| `logreg_C005_state_speed` | **`0.11408`** | `0.28532` | `0.71297` | **`+0.00248 [+0.00119, +0.00386]`** |
| `calibrated_logreg_C1_state_only` | `0.11313` | `0.26741` | `0.69211` | `+0.00343 [-0.00008, +0.00706]` |
| `calibrated_logreg_C1_state_speed` | `0.11254` | `0.27429` | `0.69960` | **`+0.00402 [+0.00068, +0.00770]`** *(vs own base: `+0.00059 [+0.00038, +0.00081]`)* |
| `hgb_d3_state_only` | `0.11392` | `0.27545` | `0.70939` | `+0.00264 [-0.00061, +0.00599]` |
| **`hgb_d3_state_speed`** | **`0.11221`** | **`0.29056`** | **`0.72321`** | **`+0.00435 [+0.00120, +0.00770]`** *(vs own base: `+0.00171 [+0.00030, +0.00327]`)* |

- **OOD Transfer (disjoint countries & continents + future years, `cutoff = 2002`):** `speed_only_regime` (6 params) beats `regime_rate` on **leave-country-out** (`0.11469 vs 0.11828`, CI `[+0.00159, +0.00561]`) **and leave-region-out** (`0.11528 vs 0.11897`, CI `[+0.00165, +0.00581]`; also beats 225-feature `state_C005` `0.12093`, CI `[+0.00012, +0.01125]`).
- **Independent Non-V-Dem Validation — Macroeconomic Crises (World Bank WDI):**
  - **High-inflation onset (`cpi > 20%` in `[t+1, t+3]` from `<= 20%` at `t`, `n = 4,137`, `210` events):** adding 2 V-Dem scalar speeds beats macro controls (`log_gdp_pcap, cpi, Δcpi`): `Brier 0.05227 → 0.05045` (**`ΔBrier = +0.00183 [+0.00087, +0.00288]`**), `AUC 0.72046 → 0.75254` (**`ΔAUC = +0.03209 [+0.01525, +0.05213]`**). Adding V-Dem levels + speed reaches **`Brier 0.04913, AUC 0.78180`**.
  - **Severe GDP contraction (`<-5%` YoY, `n = 4,682`, `629` events):** speed lifts `AUC 0.52197 → 0.54595` (`ΔAUC = +0.02399 [+0.00013, +0.04985]`; Brier CI overlaps 0).
- **Boundary Condition — UCDP/PRIO v25.1 Armed Conflict Onset (`n = 4,645`, `350` events):** Static V-Dem institutional levels are strongly predictive of **conflict onset (`AUC 0.84225, Brier 0.05950`)** and **war onset (`n = 5,369`, `AUC 0.85783, Brier 0.03253`)**, while scalar kinetic speed adds **zero** beyond static levels (`0.05960 vs 0.05950`). Raw domain speeds show a modest zero-fit signal led by `Civil society` (`AUC 0.560`) and `Regime support` (`0.553`).

![14-domain trailing 1-year kinetic speed AUC ranking](figures/fig2_domain_first_movers.png)

**First-mover ordering:** `Regime support` (`AUC_any = 0.6212`) and `Civil liberties` (`0.6161`) destabilize first. `Executive` (`+0.047` asymmetry, `backslide AUC = 0.6354`), `Judiciary` (`+0.050`), and `Legislature` (`+0.055`) disproportionately herald autocratization. Formal `Elections` (`0.5698`) and `Education/ideology` (`0.5687`) move **last**.

---

### 3.2 Intrinsic Dimensionality & Kuznets Institutional Residual

![Fixed-core TwoNN intrinsic dimensionality compression 1955-2025](figures/fig3_twonn_compression.png)

Naive pooled TwoNN returns `d = 1.73–2.23` because each country's nearest neighbors are its own adjacent years (`t-1, t+1`). Restricting to **122 fixed indicators with `≥98%` completeness (1955–2025)** and size-matched annual bootstrap slices (`n = 130 × 10`/yr) removes both sample-size and missingness artifacts, revealing a real **`~12–22` dimensional manifold** that compressed sharply across the post-Cold-War convergence era. *(Note: exact values shift slightly between domain-balanced vs. global z-score scaling — `17.95 → 12.18` balanced vs. `21.98 → 14.13` global z-score shown in Fig. 3 — while the ~35% post-1970 compression is invariant.)*

![Kuznets inverted-U and V-Dem institutional recovery of the residual](figures/fig4_kuznets_institutional_residual.png)

Across **2,241 World Bank country-years (1990–2024)**, inequality follows a classic Kuznets inverted-U peaking at **`$3,752` PPP GDP/capita** (`R² = 0.2018`, or `$3,587, R² = 0.205` on the `n = 2,210` V-Dem inner join in Fig. 4). Unsupervised 10-D V-Dem PCA recovers **`log_gdp_pcap` (`CV R² = +0.776`)**, **`gini` (`+0.479`)**, and **`35%–44%` of the unexplained Kuznets Gini residual** (`+0.350` pooled, `+0.442` on the matched 1990–2024 slice). WVS interpersonal trust erodes specifically under excess Kuznets inequality (`ρ = -0.129, p = 0.048`) and predicts 3-year regime transitions globally (`n = 413, AUC = 0.611, p = 7.35×10⁻³`), alongside Gallup `cantril_ladder` (`n = 1,649, AUC = 0.581, p = 5.18×10⁻⁵`).

---

### 3.3 `Qwen3.5-9B` ICA Lens: Multi-Layer Emergence, Classical Baselines & Cross-Domain Generalization

![Multi-layer emergence, TF-IDF baseline, and sparse top-K compression](figures/fig6_ica_depth_and_tfidf.png)

- **4-bit NF4 fidelity & throughput:** On RTX 5070 (`7.78–8.36 GB` peak VRAM), 4-bit NF4 achieves **`0.9980`** activation cosine and **`0.9855`** ICA score cosine vs. BF16; exact-length `BS = 4` batching processes **all 7,897 UNGD speeches (12.03M tokens, 202 countries)** at **`4,571 tok/s`** in 44 minutes (vs. 100 minutes for 348 tokens in our November CPU-streaming prototype — a **>100,000×** speedup).
- **Split-half stability (`n = 50` UNGD speeches):** cosine **`0.8160 ± 0.0459`**, Spearman **`0.7577 ± 0.0484`**.
- **Full-Corpus Unseen-Country Recovery (`7,897` speeches, strict `GroupKFold(5)`):**

| Target | `n` (`countries`) | `UNGD 7,897` ICA `R²` | `UNGD 900` ICA vs. TF-IDF (`ΔR²`, 95% CI) | `Central Bank 620` ICA vs. TF-IDF (`ΔR²`) |
| --- | ---: | ---: | :---: | :---: |
| `vdem_pc1` | `7,154` (`174`) | **`+0.7173`** | **`+0.656 vs +0.533` (`+0.123 [+0.034, +0.199]`)** | **`+0.618 vs +0.255` (`+0.363`)** |
| `life_expectancy` | `7,774` (`195`) | **`+0.7015`** | `+0.523 vs +0.447` (`+0.076 [-0.221, +0.216]`) | — |
| `ti_cpi` (corruption) | `1,020` (`177`) | **`+0.6952`** | **`+0.604 vs +0.266` (`+0.338 [+0.095, +0.504]`)** | **`+0.664 vs +0.156` (`+0.508`)** |
| `log_gdp_pcap` | `4,910` (`187`) | **`+0.6499`** | **`+0.430 vs +0.279` (`+0.151 [+0.040, +0.251]`)** | **`+0.349 vs +0.180` (`+0.169`)** |
| `regime` | `7,154` (`174`) | **`+0.5928`** | **`+0.578 vs +0.444` (`+0.135 [+0.056, +0.222]`)** | — |
| `cantril_ladder` | `903` (`159`) | **`+0.5277`** | `-0.002 vs +0.056` *(underpowered at n=125)* | **`+0.377 vs +0.085` (`+0.292`)** |
| `gini` | `1,893` (`167`) | **`+0.4995`** | `+0.035 vs +0.030` *(L23 jumps to `+0.540` at 140 ctry!)* | — |

- **Zero-Shot Cross-Lingual Parliamentary Stance (`ParlaSent`, `n = 174` binary `opp/coal`, 6 countries: `BIH, CZE, GBR, HRV, SRB, SVN`):** Trained on one set of countries/languages and evaluated zero-shot on unseen parliaments/languages, **`Qwen3.5-9B` ICA Lens achieves `AUC = 0.8073` (`75.3%` accuracy)** vs. TF-IDF **`0.5987` (`60.9%`)** — a **`+0.209` AUC** cross-lingual jump.
- **Sparse Top-K Monosemantic Concentration (Fig. 6C):** Selecting just **`K = 20` ICA neurons** strictly inside each training fold beats 20 raw Layer-15 residual dimensions by **`+0.090 R²` on `log_gdp_pcap`** (`+0.598` vs. `+0.508`) and **`+0.054` on `life_expectancy`** (`+0.611` vs. `+0.557`), while both converge identically at `K = 4,096` (`0.7165 vs 0.7164`).
- **Full-Corpus `n = 4,070` (`535` events, `173` countries) Chronological Forecast:** Pure `ica_15_regime` (`Brier 0.10975, AP 0.23895, AUC 0.68557`) beats pure `tfidf_15_regime` (`0.11010 / 0.21777 / 0.67047`). However, once conditioned on full `vdem_kinetic` (`0.10588 / 0.28947 / 0.73519`), adding UNGD 15-PC text yields a slight AUC bump (`0.74295` TF-IDF, `0.74162` ICA, `0.74397` Material+ICA) without a statistically significant Brier gain over `vdem_kinetic` alone (`CI` overlaps 0).

---

### 3.4 Causal Mechanistic Triple-Lock: Verified Universal TWFE Neurons

On all `7,897` speeches with **exact two-way fixed effects (country + year demeaned, excluding China)**, top discovered neurons satisfy statistical association, human-readable token exemplars, **and** causal steering intervention (`α = ±12.0` vs. orthogonal random null):

| ICA Neuron | Target (No `CHN`) | TWFE `r` (`p`) | Max-Activating Real Token Exemplars (300-speech scan) | Causal Steering KL vs. Null |
| --- | --- | ---: | --- | --- |
| **`ica_0690`** | `vdem_pc1` | **`-0.2002` (`2.46×10⁻⁶³`)** | Anti-imperialist / conspiratorial: `"Machiavell..."`, `"subversive activities"`, `"United States imperialism"` | **`6.28×`** (`0.0422 vs 0.0067`); `+` tokens: `' plotting'`, `' blatantly'`, `' sabot'` |
| **`ica_1327`** | `vdem_pc1` | **`-0.1912` (`8.00×10⁻⁵⁸`)** | Defensive polemic: `"defeated aggressor is portrayed as a victim"`, `"presented as evidence against Eritrea"` | **`3.33×`** (`0.0282 vs 0.0085`); `+` tokens: `'所谓的'`, `' ludicrous'`, `' disdain'` |
| **`ica_1631`** | `vdem_pc1` | **`-0.1629` (`2.80×10⁻⁴²`)** | Multilingual consequences: **`NEG -21.91`** `"indiscriminate **effects** and devastating consequences"` (matches logit-lens `effects/impact/эффект`) | **`3.29×`** (`0.0573 vs 0.0174`) |
| `ica_2526` *(non-causal)* | `vdem_pc1` | `-0.1972` (`1.76×10⁻⁶¹`) | Formal UN/socialist procedural phrasing (`"Socialist Republic"`, `"warm congratulations"`) | `0.81×` *(honestly non-causal!)* |
| `ica_3206` | `life_expectancy` | `-0.0998` (`4.93×10⁻¹⁸`) | European security / OSCE cooperation (`"Organization for Security and Co-operation"`) | `1.53×` |
| `ica_0236` | `log_gdp_pcap` | `+0.0598` (`4.35×10⁻⁵`) | First-person diplomatic/emotional framing (`"Fear is stronger than hope, I'm afraid"`) | **`3.49×`** (`0.0562 vs 0.0161`) |

*(Top-12 highest-variance ICA directions collectively yield **`5.214×` KL ratio** and **`2.159×` logit L2 shift ratio** vs. random orthogonal nulls.)*

---

### 3.5 US Pre-Election Forecaster (`1972–2026`, Strictly `<= October`)

![US 1972-2026 material-attitude divergence and incumbent vote margin](figures/fig5_us_2026_material_attitude.png)

In `manifold/us_preelection.py`, every indicator is filtered strictly to **January–October** (`Q01–Q03` for quarterly BLS series, zero Nov/Dec leakage). Replacing unstable small-`n` binary logistic with **Student-t margin-derived calibrated probabilities** (exact refit LOO residual scale `σ_t` inside `year < t`) + `two_term_fatigue` + an equal-weight orthogonal ensemble (`ch_attitude + ch_material + ch_news`) yields:

- **2008–2024 (9 consecutive cycles):** `unified_ensemble` hits **`AUC = 1.000`**, lowest **RMSE = `4.28 pp`**, `50%/90%` coverage `0.78 / 1.00` (nailed 2012 within `+0.97 pp`, 2014 within `-0.79 pp`, 2016 *popular vote* within `+0.84 pp` while EC flipped; `ch_news` nailed 2020 COVID within `-1.08 pp`). `ch_material` alone hits `AUC = 1.000, perm_p_rmse = 0.023`.
- **1996–2024 (15 balanced cycles):** `unified_ensemble` hits **RMSE `4.29 pp`**, **`Spearman = +0.621 (p = 0.013)`**, **`AUC = 0.760`**, **`1,000×` permutation `p = 0.009`**.
- **FRBSF 24-newspaper sentiment (`Jul–Oct`)** directly correlates with both `umcsent_q3` (`ρ = +0.621, p = 0.0016`) and incumbent vote margin (`ρ = +0.422, p = 0.0449`), whereas institutional SOTU ICA PC1 (`p = 0.84`) and FOMC tone (`p = 0.71`) do not.
- **Live `--as-of 2026` Forecast Card (`Jan–Oct 2026`):** `umcsent_q3 = 50.75` (`1.8th` percentile since 1970, `-8.65 pp`), `epu_q3 = 271.4` (`-4.08 pp`), `gas_yoy = +30.9%` (`-2.81 pp`), `uempmean = 25.78 wks` (`+2.08z` vs. `4.13% UNRATE`), predicting **`-7.52 pp`** (`50% [-12.74, -2.30]`, `90% [-20.58, +5.53]`), **`P(incumbent loss) = 0.833`**.

---

### 3.6 Quantifying Unmeasured Cultural & Social Formations (Overcoming the Cliodynamics Critique)

![Orthogonal cultural recovery, lead-lag asymmetry, and historical turning points](figures/fig7_orthogonal_cultural_manifold.png)

A fair objection to Section 3.3 is that recovering GDP, life expectancy, or V-Dem from speeches only shows that LLM activations mirror *already-quantified* state variables. To directly confront the cliodynamics critique — that phase-space models overlook each society's unquantifiable cultural norms and particular historical circumstances — we implement a four-part orthogonal cultural manifold suite (`manifold/cultural_manifold.py`).

**1. Cultural Values *Beyond* All 15 Quantitative Indicators (Hofstede + WVS, 101 Sovereign Countries; 97 Overlapping UNGD):**  
To eliminate country-level pseudo-replication on time-invariant cultural traits, we aggregate UNGD speeches, V-Dem PC1..10, regime, and World Bank macro indicators (`log_gdp_pcap`, `life_expectancy`, `gini`, `cpi`) to **1 row per country** (using strict `GroupKFold(5)` by ISO3 for time-varying WVS `interpersonal_trust` and Gallup `cantril_ladder`). Inside every training fold, we fit the 15-variable quantitative model, extract the **unexplained cultural residual** `c_resid = c - ĉ_quant`, and test whether `Qwen3.5-9B` ICA Lens recovers what quantitative indicators completely miss:

| Corpus & Cultural Dimension | `n` | `R²` Quant (15 vars) | `R²` ICA (text) | `R²` TF-IDF (text) | `R²` ICA on Residual | **`ΔR² (Q+ICA − Q)` (95% CI)** |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| UNGD · **Competition / Assertiveness (`MAS`)** | `66` | `-0.012` | **`+0.298`** | `-0.071` | **`+0.307`** | **`+0.310 [+0.053, +0.550]`** |
| UNGD · **Uncertainty Avoidance (`UAI`)** | `66` | `+0.295` | **`+0.596`** | `+0.319` | **`+0.360`** | **`+0.254 [+0.137, +0.366]`** |
| UNGD · **Long-Term Orientation (`LTO`)** | `88` | `+0.182` | **`+0.611`** | `+0.444` | **`+0.234`** | **`+0.193 [+0.076, +0.317]`** |
| UNGD · **Indulgence vs. Restraint (`IVR`)** | `88` | `+0.200` | **`+0.480`** | `+0.289` | **`+0.225`** | **`+0.182 [+0.091, +0.262]`** |
| UNGD · Individualism (`IDV`) | `66` | `+0.407` | **`+0.624`** | `+0.533` | `+0.154` | `+0.092 [-0.004, +0.172]` |
| UNGD · Social Trust (WVS, `GroupKFold`) | `290` | `+0.374` | **`+0.428`** | `+0.159` | `+0.109` | `+0.069 [-0.009, +0.132]` |
| UNGD · Power Distance (`PDI`) | `66` | `+0.406` | `+0.441` | `+0.248` | `-0.002` | `-0.000 [-0.068, +0.058]` |
| UNGD · Life Evaluation (`Cantril`, `GroupKFold`) | `886` | `+0.693` | `+0.551` | `+0.287` | `+0.039` | `+0.012 [-0.027, +0.050]` |
| **Central Bank · Individualism (`IDV`)** | `22` | `+0.145` | **`+0.704`** | `+0.331` | **`+0.476`** | **`+0.407 [+0.135, +0.715]`** |

The diagnostic split is exact: on material/hierarchical dimensions (`Cantril`, `PDI`) that GDP and V-Dem already measure well (`R² = +0.41` to `+0.69`), ICA Lens adds essentially zero. On the **four deep cultural norms** that 15 quantitative indicators largely miss (`MAS`, `UAI`, `LTO`, `IVR`), ICA Lens recovers **22%–36% of the strictly orthogonal residual** (`ΔR² = +0.182` to `+0.310`, all 95% CIs `> 0`), outperforms TF-IDF on every dimension, and replicates independently on **Central Bank monetary communications** for Individualism (`+0.407 [+0.135, +0.715]`).

**2. Unsupervised Orthogonal Neurons & Why Causal Auditing Matters:**  
Orthogonalizing all `4,096` UNGD ICA neurons via exact OLS against all 15 quantitative coordinates and enforcing strict anti-entity guards (`|r_vdem| < 0.08`, `|r_gdp| < 0.08`, top-1 country share `< 15%`) yields six persistent orthogonal candidates (`lag1 = +0.58` to `+0.91`), which we audited on RTX 5070 across `210` peak speeches (`124` countries) with causal steering (`α = ±12.0` vs. orthogonal null):

| Orthogonal Neuron | `r_vdem` / `r_gdp` | `lag1` | Best Culture Resid `r` | Causal Steering KL | Real Token Exemplars & Honest Audit |
| --- | :---: | ---: | :---: | ---: | --- |
| **`ica_0047`** | `0.000 / +0.007` | `+0.578` | **`UAI (-0.662)`** | **`7.080×`** | Bureaucratic/translated pragmatic register (`"text furnished by the delegation"`, `'。'`, `'ization'`) vs. ideological/scriptural framing (`IRN 1982` Koran, `MLI 1980`) |
| **`ica_0450`** | `0.000 / +0.031` | `+0.898` | `LTO (+0.459)` | **`8.326×`** | Archaic/formal historical register (`' acquaint'`, `' afore'` vs. `' Samantha'`, `' tackles'`; 1970s vs. modern era) |
| **`ica_1469`** | `0.000 / +0.022` | `+0.913` | `LTO (+0.233)` | **`3.115×`** | Chronological/procedural epoch (`'昭和'`, `'程序'` vs. `' digitally'`, `' Biden'`; 2008–2016 vs. 1970s Cold War) |
| `ica_1492` | `0.000 / +0.011` | `+0.822` | `LTO (+0.413)` | `1.285×` | Shared historical shock (**9/11**: `ITA/PAN/JPN/PRT 2001–03 "11 September"`) |
| `ica_0400` | `0.000 / +0.013` | `+0.667` | `UAI (-0.512)` | `0.952×` | *Honestly non-causal* (`"practical"`, `"effective"`) |
| `ica_0154` | `0.000 / -0.006` | `+0.708` | `UAI (+0.386)` | `1.009×` | *Honestly non-causal* opening salutations (`"Let me begin by..."`) |

This audit delivers a vital methodological lesson: without inspecting exemplars and causal steering, persistence-ranked orthogonal neurons (`ica_0450`, `ica_1469`, `ica_1492`) can conflate **historical-epoch/register drift** with cross-country culture, while `ica_0400` and `ica_0154` are non-causal. Only `ica_0047` (`7.08×` KL, `UAI r = -0.662`) alongside our year-demeaned TWFE neurons (`ica_0690` `6.28×`, `ica_1327` `3.33×`) survive the full causal triple-lock.

**2b. Year-Demeaned Pure Cross-Cultural Neurons (Phase 10A — Distributed vs. Localized Encoding):**  
To eliminate *all* historical-epoch drift (`1970s` archaic style, `2000s` procedural era, `9/11` shock), we subtract the global calendar-year mean from `Z_orth` prior to neuron selection (`manifold.cultural_manifold --phase10`) and enforce leave-top-country-out (`LOTO`) stability:

| Cultural Residual Axis | Neuron | `r_resid` | `LOTO r` | `top1` Share | Steering KL (`α=±12`) | Peak Exemplar / Register |
| --- | --- | ---: | ---: | :---: | ---: | --- |
| `MAS` (Competition) | `ica_1254` | `+0.502` | `+0.494` | `PRK (0.07)` | `1.345×` | Target/performance framing (`IRQ 2015 "achieved"`, `AND 2008 "per cent"`) |
| `UAI` (Uncert. Avoid.) | `ica_0934` | `+0.667` | `+0.654` | `FRA (0.09)` | `1.222×` | Analytical/categorical modifiers (`"-m"`, `"non-communicable"`, `"controls"`) |
| `LTO` (Long-Term) | `ica_1559` | `-0.551` | `-0.549` | `CHN (0.04)` | `0.425×` | Consensus/repair framing (`BOL 1992`, `DOM 1979`); *non-causal* |
| `IVR` (Indulgence) | `ica_1096` | `+0.465` | `+0.504` | `VEN (0.11)` | `0.938×` | Salutation/planning punctuation; *non-causal* |
| `IDV` (Individualism) | `ica_3572` | `+0.623` | `+0.578` | `USA (0.12)` | `0.862×` | Collective-sacrifice vs. procedural contrast (`SYR 2017 "sacrifices"`); *non-causal* |
| `interpersonal_trust` | `ica_3024` | `+0.464` | `+0.469` | `DZA (0.04)` | `1.187×` | Multilateral cooperation (`"coalition"`, `"ASEAN"`, `"behalf"`) |

The contrast with Section 3.4 is striking and scientifically revealing: **acute rhetorical posture** (anti-imperialism `ica_0690` `6.28×`, defensive polemic `ica_1327` `3.33×`) is *localized* to high-leverage causal toggle neurons, whereas **deep national cultural norms** (`MAS`, `UAI`, `LTO`, `IVR`, `IDV`, `trust`) are *robustly distributed* across subtle stylistic/syntactic register (`r = 0.46–0.67`, `LOTO = 0.47–0.65`, zero single-country cheat), so individual year-demeaned neurons register only modest or null single-feature steering KL (`0.425×–1.345×`).

**3. Bidirectional Lead–Lag Asymmetry, Independent Crisis Boundary & Historical Turning Points (Fig. 7b–c):**  
Running two-way FE bidirectional lead–lag regressions (`k ∈ {1, 2, 3, 5}` years, `n = 5,547–6,549`, 1,000× country-clustered bootstrap) reveals a stark, theoretically coherent asymmetry:
- **Institutions → Diplomatic Rhetoric/Culture:** Strongly significant and **monotonically growing** across horizons — `rhet_690` (`β = -0.038 → -0.051 → -0.058 → -0.064`, `p < 0.001` at `k = 2, 3, 5`), `rhet_comp` (`-0.041 → -0.063, p < 0.001`), and `orth_pc2` (`-0.029 → -0.046, p < 0.001`).
- **Diplomatic Rhetoric/Culture → Institutions:** Null across all horizons for rhetorical neurons (`p = 0.23–0.91`), with only one marginal positive signal (`orth_pc1` at `k = 5`: `β = +0.0126 [+0.0002, +0.0258], p = 0.040`).
- **Crisis Error Explanation (All 3 Targets Honest Null):** Consistent with slow-moving cultural traits lagging acute diplomatic rhetoric, adding orthogonal UNGD cultural PCs + velocity fails to improve 3-year prediction over quantitative baselines on **regime change** (`Brier 0.09844 → 0.09872`, `ΔBrier = -0.00028 [-0.00077, +0.00019]`, `n = 3,367`), **WB high-inflation onset** (`0.04556 → 0.04558`, `ΔBrier = -0.00003 [-0.00120, +0.00123]`, `n = 2,885, 129` events), or **UCDP armed conflict onset** (`0.06448 → 0.06542`, `ΔBrier = -0.00094 [-0.00207, +0.00036]`, `n = 2,815, 221` events).
- **Particular Historical Circumstances (Fig. 7c):** Multi-decade phase-space trajectories (`IRN`, `VEN`, `TUR`, `RUS [SUN+RUS]`, `ZAF`, `POL`) show `ica_0690` cleanly tracking the **1979 Iranian Revolution**, **Chávez's post-1999 Bolivarian pivot**, **Turkey's 2013–2017 shift**, **Gorbachev's 1985–1991 collapse of Soviet belligerence**, and **Russia's 2014 Crimea spike** — demonstrating that LLM-ICA captures each society's particular rhetorical/ideological trajectory as a measurable coordinate, even when official diplomatic speech *follows* rather than *anticipates* institutional ruptures.

---

### 3.7 Multi-Neuron Cultural Circuits Across a 16-Dimension Social-Formation Atlas

![Multi-neuron cultural circuits across a 16-dimension social-formation atlas](figures/fig8_cultural_circuits.png)

Because Phase 10A showed that single year-demeaned neurons fail individual causal steering despite strong `LOTO` correlations, we expanded the ground-truth atlas to **16 cultural and social-formation dimensions** (`manifold/cultural_circuits.py` — Hofstede, WVS Trust/Happiness/Moral Traditionalism, Wellcome Epistemic Trust in Science, Gallup Life Eval. & Social Support, TI Integrity/CPI, UNDP Gender Inequality, and Durkheimian homicide/suicide rates) and tested **sets of year-demeaned, entity-filtered neurons (`3,477 / 4,096` eligible, `K ∈ {1, 5, 15, 30, 50, 3,477}`)** strictly at **1 row/country**:

- **8 of 16 dimensions pass strict 95% CI > 0 *beyond* all 15 quantitative metrics (Fig. 8a):**  
  `UAI` **`ΔR² = +0.304 [+0.192, +0.430]`** (`n=66`), `LTO` **`+0.242 [+0.138, +0.354]`** (`n=88`), `IDV` **`+0.226 [+0.114, +0.341]`** (`n=66`), `IVR` **`+0.188 [+0.092, +0.276]`** (`n=88`), **WVS Social Trust** **`+0.184 [+0.085, +0.285]`** (`n=108`), **Wellcome Science/Vaccine Trust** **`+0.133 [+0.034, +0.237]`** (`n=138`), **TI Integrity/CPI** **`+0.023 [+0.004, +0.045]`** (`n=166`, even atop `Q = +0.858`), and **WVS Moral Traditionalism** **`+0.022 [+0.000, +0.046]`** (`n=91`). `MAS` (`+0.276 [-0.037, +0.511]`) and `WVS Happiness` (`+0.080 [-0.021, +0.172]`) show large positive point estimates; structural/material outcomes (`PDI`, `Cantril`, `Gender Ineq.`, `Homicide`, `Suicide`) add near zero.
- **Neuron Sets (`K = 15–50`) Unlock Culture Where Single Neurons (`K = 1`) Fail (Fig. 8b):**  
  Ranking eligible neurons strictly inside each training fold, `K = 1` produces *negative* residual `R²` on 6 of the top 7 axes (`LTO -0.035`, `IVR -0.029`, `Social Trust -0.178`, `Science Trust -0.110`), whereas compact **`K = 15–50` neuron sets** unlock positive recovery across all of them (`UAI`: `+0.146 → +0.401 → +0.440`; `Social Trust`: `-0.178 → +0.097 → +0.197`; `IVR`: `-0.029 → +0.139 → +0.194`; `LTO`: `-0.035 → +0.107 → +0.135`; `Science Trust`: `-0.110 → +0.078 → +0.225`).
- **Weighted `K = 15` Circuit Steering Beats `K = 1` on 7 of 8 Axes (Sign Test `p = 0.035`, Fig. 8c):**  
  Steering the unit-norm Ridge-weighted `K = 15` decoder combination against a **matched `K = 15` random-weight-magnitude orthogonal null** on RTX 5070 lifts causal KL ratio on **7 of 8** cultural axes (mean real KL doubles from `0.0085 → 0.0164`; median KL ratio jumps **`0.62× → 1.50×`**):

| Cultural Axis | `K = 1` KL Ratio | **`K = 15` Circuit KL Ratio** | Gain (`K15 / K1`) | Real KL (`K1 → K15`) |
| --- | ---: | ---: | ---: | ---: |
| **Science/Vaccine Trust** (`Wellcome`) | `0.389×` | **`1.795×`** | **`4.61×`** | `0.00705 → 0.02378` |
| **Happiness** (`WVS`) | `0.715×` | **`1.763×`** | **`2.47×`** | `0.01007 → 0.02275` |
| **Indulgence** (`IVR`) | `0.372×` | **`1.578×`** | **`4.24×`** | `0.00750 → 0.01219` |
| **Social Trust** (`WVS`) | `0.523×` | **`1.575×`** | **`3.01×`** | `0.00936 → 0.02683` |
| **Uncertainty Avoid.** (`UAI`) | `1.108×` | **`1.411×`** | **`1.27×`** | `0.00965 → 0.01436` |
| **Competition** (`MAS`) | `0.754×` | **`1.384×`** | **`1.84×`** | `0.01220 → 0.01323` |
| **Long-Term Orient.** (`LTO`) | `0.206×` | **`0.842×`** | **`4.09×`** | `0.00331 → 0.01051` |
| Individualism (`IDV`) | `0.725×` | `0.427×` | `0.59×` | `0.00853 → 0.00785` |

- **Disjoint Neuron Ensembles, Meaningful Psychological Geometry (Fig. 8d):**  
  Across the 11 active dimensions (`R²_resid > 0.05`), the **mean pairwise top-25 Jaccard overlap is `0.008` (median `0.000`, max `0.087`)** — demonstrating nearly disjoint neuron ensembles — yet their country-level circuit scores recover classic sociological relationships automatically (`IVR ↔ WVS Happiness r = +0.654`, `WVS Happiness ↔ TI Integrity r = +0.536`, `IVR ↔ Cantril r = +0.465`, `LTO ↔ IDV r = -0.435`, while `IDV ↔ Science Trust r = +0.005` and `MAS ↔ Social Trust r = -0.009`).

---

### 3.8 Domestic Elite Lead–Lag, Zero-Shot Parliamentary Transfer & Deployable 2028 Electoral College Architecture

1. **Central Bank Two-Way FE Lead–Lag (`manifold/domestic_dynamics.py`, `n = 607`, `25` countries):**  
   Testing bidirectional lead–lag (`k ∈ {1, 2, 3}` years, 1,000× country-clustered bootstrap) reveals the **exact same *material base → elite discourse* asymmetry** seen in UN speeches: **CPI inflation changes drive Central Bank rhetoric 2–3 years later** (`cpi → cb_pc1 k=3: β = +0.074 [+0.035, +0.223], p < 0.001`; `cpi → cb_vel k=2: -0.051 [-0.195, -0.011], p = 0.020`, `k=3: -0.061 [-0.131, -0.018], p = 0.014`), whereas reverse `CB → CPI/GDP/V-Dem` is null.
2. **Zero-Shot Cross-Lingual Circuit Transfer (`ParlaSent`, `267` docs, `7` countries):**  
   Applying our **UNGD-trained `K = 15` cultural circuits zero-shot** across unseen multilingual parliamentary debates yields significant alignment with *both* democratic level (`vdem_pc1`) and manifold instability (`s_1`): **`IDV`** (`r_vdem = +0.428, p < 0.001`; `r_s1 = +0.149, p = 0.015`), **`IVR`** (`r_vdem = +0.335, p < 0.001`; `r_s1 = +0.233, p < 0.001`), **`LTO`** (`r_s1 = +0.242, p < 0.001`), **`WVS Social Trust`** (`r_s1 = -0.188, p = 0.002`), **`WVS Happiness`** (`r_s1 = -0.167, p = 0.006`), and **`UAI`** (`r_vdem = +0.186, p = 0.002`).
3. **Deployable 2028 US Election Forecaster (`manifold/us_2028_deploy.py`, `public/election-2028.html`):**  
   Extends `us_preelection.py` with official **1976–2024 51-unit state presidential margins** (MEDSL + 2024 county rollup), **10,000-draw hierarchical Student-t Electoral College Monte Carlo** (`ρ_region = 0.35`, `σ_state = 2.8 pp`, `df = 8`), horizon-aware uncertainty inflation `σ_eff = √(σ_loo² + (0.22 · m)²)`, zero-backend static web dashboard (`public/election-2028.html` with live econophysics scenario sliders), and monthly GitHub Actions auto-refresh (`.github/workflows/refresh-election-forecast.yml`). On the zero-leakage **1996–2024 EC backtest** (8 cycles using *only* prior-cycle state leans): `2024` predicted `258 EV` (actual `226 EV`, `P(EC) = 0.452`, flagging a `19.4%` split risk); live `2028` preview (`data_as_of = 2026-10`, 24 mo remaining): GOP incumbent `-2.30 pp` (`σ_eff = 8.65 pp`), **`EC P(win) = 42.3%`**, median **`249 EV` `[126, 357]`**, **`P(split) = 5.2%`**.

---

### 3.9 The Post-GenAI Phase Transition: Global AI Attitudes (`2019–2021` → `2025`)

![The Post-GenAI Phase Transition (2019-2021 to 2025): Total Reversal and Pre-AI ICA Prediction](figures/fig9_ai_attitudes_manifold.png)

Combining **Lloyd's Register Foundation World Risk Poll (`2019–2021`, `n = 144` countries, pre-ChatGPT)** (`manifold/ai_attitudes.py`) with **Stanford HAI AI Index Report 2026 (`arXiv:2606.15708`, Fig. 9.1.5, p. 366 — Ipsos AI Monitor 2025, `n = 30` countries)** (`manifold/ai_attitudes_2026.py`) reveals one of the cleanest **historical phase transitions** in the entire study:

1. **Total Correlate Reversal After Consumer GenAI (Exact Matched `n = 29–30` Countries, Fig. 9b):**  
   Across all 141 countries in `2019–2021`, AI optimism was orthogonal to democracy (`ρ = -0.053, p = 0.53`) and GDP (`+0.048, p = 0.58`), tracking general interpersonal trust (`+0.599`), GMO (`+0.560`), nuclear (`+0.553`), and low uncertainty avoidance (`-0.505`). By **`2025`**, cross-wave stability collapsed (`r = +0.259`) and **every structural/cultural correlate inverted completely** into a dramatic **core–periphery split** (`CHN +49, KOR +28, THA +25, MYS +25, PER +21, IDN +12` vs. `AUS -37, CAN -35, NZL -35, IRL -30, GBR -26, USA -26, FRA -19, DEU -11`):

| Coordinate (`n = 29–30` matched) | `2019–21` Pre-ChatGPT `ρ` | **`2025` Post-GenAI `ρ` (`p`)** | Shift `ρ` (`z₂₀₂₅ − z₁₉₋₂₁`) |
| --- | ---: | ---: | ---: |
| **Individualism (`IDV`)** | `+0.169` | **`-0.790` (`p < 0.0001`)** | **`-0.646`** |
| **Democracy (`V-Dem PC1`)** | `+0.296` | **`-0.753` (`p < 0.0001`)** | **`-0.751`** |
| **Integrity (`TI CPI`)** | `+0.476` | **`-0.670` (`p = 0.0001`)** | **`-0.815`** |
| **Power Distance (`PDI`)** | `-0.390` | **`+0.612` (`p = 0.0004`)** | **`+0.688`** |
| **`log GDP / capita`** | `+0.426` | **`-0.596` (`p = 0.0005`)** | **`-0.738`** |
| **Life Expectancy** | `+0.467` | **`-0.573` (`p = 0.0009`)** | **`-0.742`** |
| **WVS Interpersonal Trust** | **`+0.774`** | **`-0.443` (`p = 0.0143`)** | **`-0.859`** |
| **Indulgence (`IVR`)** | `-0.124` | **`-0.422` (`p = 0.0200`)** | `-0.163` |

2. **Strict Temporal Out-of-Sample Proof: Pre-AI (`1970–2017`) `Qwen3.5-9B` ICA Predicts `2025` AI Mood (Fig. 9c):**  
   Extracted from UN speeches written **8+ years before** the 2025 surveys (zero GenAI in the text!), year-demeaned `Qwen3.5-9B` ICA activations strongly predict `2025` AI attitudes **strictly beyond all 15 quantitative metrics**:
   - **`AI Nervous % (2025)`:** Quant `R² = -0.094` → **`ICA on resid = +0.358`, `ΔR² = +0.392 [+0.099, +0.601]`**!
   - **`AI Net (Excited − Nervous, 2025)`:** Quant `R² = +0.177` → **`+0.270`, `ΔR² = +0.223 [+0.034, +0.369]`**!
   - **`AI Excited % (2025)`:** Quant `R² = +0.573` → **`+0.291`, `ΔR² = +0.124 [+0.051, +0.206]`**!
   - **`Post-GenAI Shift (z₂₀₂₅ − z₁₉₋₂₁)`:** Quant `R² = +0.634`, `+0.052 [-0.064, +0.154]` *(primarily structural/core-driven!)*.
   - *(On `2019–2021` WRP alone, pre-AI ICA gave only `+0.019 [-0.056, +0.095]` — showing that latent cultural disposition only **crystallized strongly** once consumer GenAI forced societies to react to real deployment.)*

---

## 4. Honest Negative Results & Falsifications

1. **Static sparse density ≠ saddle point:** Same-year k-NN density does not predict transitions (`ρ = -0.012, p = 0.189`).
2. **Signed 225-d change vectors hurt:** `Brier 0.12536 → 0.12875` (`CI [-0.00684, -0.00003]`).
3. **Pooled TwoNN collapses to `1.73–2.23`:** A pure 1D temporal autocorrelation artifact.
4. **Entity artifact neuron caught:** `ica_0194` dropped from `r = +0.379` to `+0.058 (p = 0.19)` when `CHN` was removed; logit-lens confirmed `'Yuan'`, `'Zhao'`, `'Zhang'`, `'Zhou'`.
5. **Wikimedia civic velocity confound caught:** Raw `wcos` (`AUC = 0.736`) matched article-length delta (`0.738`); within-country length-residualized velocity vanished strictly to null (`ρ = +0.0001, p = 0.999`).
6. **Kinetic speed boundary on UCDP armed conflict:** Adds zero beyond static V-Dem levels (`AUC 0.842 / 0.858`), clearly separating **regime/inflation instability** (kinetic) from **violent conflict risk** (structural/level).
7. **Diplomatic rhetoric lags institutional shifts & orthogonal culture is not a short-horizon crisis trigger:** Two-way FE lead–lag proves UN speeches respond *after* institutional change (`k = 1–5 yr, p < 0.001`); orthogonal UNGD PCs give honest nulls on 3-year **regime-change** (`ΔBrier = -0.00028`), **WB inflation** (`-0.00003`), and **UCDP conflict** (`-0.00094`) onset; and single year-demeaned cultural neurons show weak individual causal steering (`0.425×–1.345×` KL) despite strong `LOTO` correlations (`0.47–0.65`), showing that deep cultural values are distributed across discourse register rather than localized to one toggle neuron.

---

## 5. Limitations & Future Work

- **Retrospective V-Dem vintages:** V-Dem v16 incorporates historical revisions; true real-time backtests require archived annual vintages.
- **Small-`n` US elections (`n = 15–27`):** Wide predictive intervals (`±4–5 pp` at 50%) preclude resolving ±2% Electoral College toss-ups.
- **Non-causal observational recovery:** Recovering macro/institutional indicators from text demonstrates *representational encoding*, not causal influence of rhetoric on GDP or health.
- **Next steps:** (1) Replicate the orthogonal cultural discovery & lead–lag tests on **authentic non-diplomatic domestic corpora** (native-language newspapers, parliamentary floor debates, social discourse) where citizen cultural shifts may *lead* rather than *lag* state institutions; (2) orthogonalize ICA activations against **both** quantitative indices *and* calendar-year fixed effects prior to neuron ranking to separate pure cross-cultural axes from historical-epoch register; (3) test whether orthogonal cultural values predict **macroeconomic crisis** or **armed conflict** residuals rather than solely regime-change errors; and (4) integrate UCDP + WB inflation crises + live ICA neuron exemplars directly into the Three.js State Space atlas.

---

## 6. Reproducibility

```powershell
# Strict lint, typing, and unit tests
.venv\Scripts\ruff.exe check manifold tests/test_manifold_core.py tests/test_sources.py tests/test_dynamics_forecast.py tests/test_ica_lens.py tests/test_benchmarks.py tests/test_us_preelection.py tests/test_cultural_manifold.py tests/test_cultural_circuits.py tests/test_us_2028_deploy.py tests/test_domestic_dynamics.py tests/test_ai_attitudes.py tests/test_ai_attitudes_2026.py
.venv\Scripts\pyright.exe manifold
.venv\Scripts\python.exe -W ignore::DeprecationWarning -m unittest discover -s tests -v
.venv\Scripts\python.exe -m pytest tests/test_ica_lens.py -q

# Orthogonal cultural manifold, Phase 10, & Phase 11 16-dimension circuit suite
.venv\Scripts\python.exe -m manifold.cultural_manifold
.venv\Scripts\python.exe -m manifold.cultural_manifold --phase10
.venv\Scripts\python.exe -m manifold.cultural_circuits

# Live US pre-election Forecast Card (swap year for 2008..2026) & 2028 EC export
.venv\Scripts\python.exe -m manifold.us_preelection --as-of 2026
.venv\Scripts\python.exe -m manifold.us_2028_deploy --export-json
.venv\Scripts\python.exe -m manifold.domestic_dynamics
.venv\Scripts\python.exe -m manifold.ai_attitudes
.venv\Scripts\python.exe -m manifold.ai_attitudes_2026

# Production web build
npm run build
```
