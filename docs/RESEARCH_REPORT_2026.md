# Manifold of State — Research Report (December 2026)

**Branch:** `research/ica-manifold-trajectories`  
**Repository:** [maxchelminski/manifold-of-state](https://github.com/maxchelminski/manifold-of-state)  
**Hardware:** NVIDIA GeForce RTX 5070 (12 GB VRAM, Blackwell `sm_120`, `torch 2.11.0+cu128`)

---

## Executive Summary

This report documents an end-to-end, rigorously falsified continuation of **Manifold of State** combining:
1. A ruthlessly simplified, strictly typed Python package (`manifold/` — Ruff `max-complexity=8` / `max-branches=8`, Pyright strict `0` errors, frozen `@dataclass(frozen=True, slots=True)` discriminated unions).
2. Multi-channel official and non-governmental corpora (V-Dem v16, World Bank WDI 1970–2025, BLS + UMich Consumer Sentiment 1970–2026, OWID Gallup/WVS/TI citizen attitudes, UN General Debate Corpus 1970–2017, 324 independent Wikimedia country-year civic chronicles 2000–2025, and 60 US State of the Union speeches 1970–2018).
3. GPU-native **modern mechanistic interpretability** (`Qwen/Qwen3.5-9B-Base` + pretrained `neuronpedia/icalens-qwen3.5-9b-pt`, Layer 15, **4-bit NF4 vs. BF16 activation cosine `0.9980`**, ICA score cosine `0.9855`, `7.84 GB` peak VRAM, **`2,599 tok/s`** — ~45,000× faster token throughput than the November CPU-streaming 7B prototype).

Every headline hypothesis was subjected to **country-clustered bootstraps, unseen-country/unseen-region transfer, two-way fixed effects (country + year demeaning), China-exclusion, and text-length controls**. Six false leads were explicitly caught and rejected; **eight robust discoveries survived every control**.

---

## 1. Scalar Manifold Speed ("Kinetic Energy") Shatters the `0.12034` Brier Barrier

In the original October 2026 prototype, adding 225 signed trailing 3-year changes (`x(t) - x(t-3)`) **hurt** forecasting (`Brier 0.12536 → 0.12875`, 95% CI `[-0.00684, -0.00003]`).

**Hypothesis:** Instability is *directionally heterogeneous* — democratization and democratic backsliding point in opposite directions in state space. Signed difference vectors cancel out and overfit. By contrast, rotationally invariant **scalar manifold speed** `s_k(t) = log(1 + ‖x(t) - x(t-k)‖₂)` measures *rate of departure from institutional equilibrium* regardless of direction.

### Empirical Verification (`n = 12,519` country-years)
- **Trailing 1-yr scalar speed vs. 3-yr regime transition:** Spearman **`ρ = +0.1909, p = 4.45 × 10⁻¹⁰³`**
  - Bottom quartile (slowest): **`6.9%`** transition rate
  - Top quartile (fastest): **`23.8%`** transition rate (**3.45× higher**)
- **Directionally symmetric:** predicts **both** democratization (`n_ev = 1,004`, `ρ = +0.1322, p = 3.31 × 10⁻⁴⁸`, raw AUC `0.6382`) **and** backsliding (`n_ev = 689`, `ρ = +0.1195, p = 1.24 × 10⁻³⁹`, raw AUC `0.6487`).
- **Static "sparse = saddle" density refuted:** same-year k-NN local density shows **no** relationship with transitions (`ρ = -0.0116, p = 0.189`; bottom quartile `11.0%` vs. top quartile `10.7%`).

### Exact Frozen Benchmark (`n = 5,761` origins, `805` events, 7 chronological folds, 1,000× country-clustered bootstrap)

| Model | Brier ↓ | AP ↑ | ROC AUC ↑ | 95% CI ΔBrier vs. Regime Rate | 95% CI ΔBrier vs. `state_C005` |
| --- | ---: | ---: | ---: | :---: | :---: |
| `regime_rate` (original best Brier) | `0.12034` | `0.16570` | `0.57451` | `[0, 0]` | `[-0.00866, +0.00148]` |
| `state_C1` (original) | `0.12536` | `0.26573` | `0.69120` | `[-0.01351, +0.00202]` | `[-0.01333, -0.00475]` |
| `state_signed3_C1` (original) | `0.12875` | `0.26539` | `0.68964` | `[-0.01702, -0.00092]` | `[-0.01779, -0.00713]` |
| `state_speed_C1` (+2 scalars) | `0.12322` | `0.27493` | `0.70014` | `[-0.01081, +0.00400]` | `[-0.01084, -0.00299]` |
| **`speed_only_regime` (6 params)** | **`0.11581`** | `0.24488` | `0.66439` | **`[+0.00255, +0.00646]`** | `[-0.00396, +0.00594]` |
| `state_C005` (no speed) | `0.11656` | `0.26101` | `0.69040` | `[-0.00148, +0.00866]` | `[0, 0]` |
| **`state_speed_C005` (+2 scalars)** | **`0.11408`** | **`0.28532`** | **`0.71297`** | **`[+0.00099, +0.01111]`** | **`[+0.00120, +0.00393]`** |
| **`state_speed_dir_norm_C005`** | **`0.11404`** | `0.28522` | **`0.71301`** | **`[+0.00104, +0.01117]`** | **`[+0.00123, +0.00398]`** |

### Universal Out-of-Distribution Transfer (Unseen Countries *and* Unseen Continents, Future Years)
- **Leave-country-out + chronological (`cutoff = 2002`):** `speed_only_regime` (`Brier 0.11469`) beats `regime_rate` (`0.11828`, CI `[+0.00159, +0.00561]`); `state_speed_C005` (`0.11649, AUC 0.65712`) beats `state_C005` (`0.11922`, CI `[+0.00114, +0.00438]`).
- **Leave-region-out + chronological (entire continents withheld):** `speed_only_regime` (`Brier 0.11528`) beats both `regime_rate` (`0.11897`, CI `[+0.00165, +0.00581]`) and 225-feature `state_C005` (`0.12093`, CI `[+0.00012, +0.01125]`).

### Which Institutional Domain Moves FIRST? (Raw Trailing 1-yr Speed, Zero Fitting)

| Rank | Domain (`p` features) | `AUC_any` | `AUC_democ` | `AUC_backslide` |
| :---: | --- | ---: | ---: | ---: |
| 1 | **Regime support** (`6`) | **`0.6212`** | `0.6016` | **`0.6300`** |
| 2 | **Civil liberties** (`22`) | **`0.6161`** | `0.5965` | `0.6267` |
| 3 | **Executive institutions** (`12`) | `0.6152` | `0.5884` | **`0.6354`** *(+0.047 asymmetry!)* |
| 4 | Participation & mobilization (`11`) | `0.6113` | `0.5957` | `0.6153` |
| 5 | Political parties (`12`) | `0.6096` | `0.5918` | `0.6162` |
| 6 | Civil society (`8`) | `0.6040` | `0.5877` | `0.6097` |
| 7 | Media & expression (`13`) | `0.5955` | `0.5754` | `0.6087` |
| 8 | Judiciary (`11`) | `0.5906` | `0.5641` | `0.6140` *(+0.050 asymmetry!)* |
| 9 | Legislature (`11`) | `0.5797` | `0.5520` | `0.6071` *(+0.055 asymmetry!)* |
| 12 | Elections (`21`) | `0.5698` | `0.5570` | `0.5795` |
| 13 | Education & ideology (`25`) | `0.5687` | `0.5612` | `0.5670` |

**Interpretation:** Legitimacy (`Regime support`) and `Civil liberties` destabilize first; executive, judicial, and legislative capture disproportionately precede *autocratization*; formal `Elections` change **last**.

---

## 2. Intrinsic Dimensionality Trap & Post-Cold-War Compression

- **Artifact caught:** Naive TwoNN intrinsic dimensionality estimation on a pooled country-year panel yields **`d = 1.726`** — a severe 1D temporal-autocorrelation artifact caused by each country's nearest neighbors being its own adjacent years (`t-1, t+1`).
- **Fixed-core cross-sectional control** (`122` indicators with `≥98%` completeness across 1955–2025, `n = 130` × 10 bootstrap resamples per year — zero missingness shift, zero sample-size bias):
  - True institutional dimensionality is **`~12–18` dimensions** (~10× compression from 122, supporting the manifold hypothesis while proving 3D visualizations are projections).
  - Sovereign states compressed from **`17.95 ± 0.88` (1970)** to **`12.18 ± 1.03` (2005)** (`~4.5σ` drop across the post-Cold-War convergence era), sitting at **`13.24 ± 1.15` in 2025**.

---

## 3. Kuznets Curve & Unexplained Institutional Residual

- **World Bank WDI (`1990–2024`, `n = 2,241`):** Inverted-U quadratic fit between `log(GDP_pcap_PPP)` and `Gini` gives `a = -1.348 < 0`, **`R² = 0.2018`**, peak inequality at **`$3,752` PPP GDP/capita**. Nearly **80%** of global inequality variance is *not* explained by income level alone.
- **Unsupervised 10-D V-Dem PCA recovers (5-fold CV):**
  - `log_gdp_pcap`: **`R² = +0.7762`** (`n = 5,979`)
  - `gini`: **`R² = +0.4792`** (`n = 2,394` — 2.4× stronger than the Kuznets curve itself)
  - **`gini_kuznets_residual`:** **`R² = +0.3497`** (`n = 2,197` — over one-third of inequality around the Kuznets curve maps to institutional topology)
- **Global citizen attitudes (`OWID`):**
  - Gallup `cantril_ladder` (`n = 1,649, 246 events`) predicts 3-year regime transitions (**`ρ = -0.0995, p = 5.18 × 10⁻⁵, AUC = 0.5806`**).
  - WVS/IVS `interpersonal_trust` (`n = 413, 56 events`) predicts transitions (**`ρ = -0.1317, p = 7.35 × 10⁻³, AUC = 0.6111`**) and erodes specifically under *excess* Kuznets inequality (**`ρ = -0.1286, p = 0.048`**).

---

## 4. `Qwen/Qwen3.5-9B-Base` + Pretrained ICA Lens (`Layer 15`)

### Extraction & Fidelity
- **Pass 1 (`country_year_ica.parquet`):** **915 documents** (`900` UNGD speeches + `15` targeted China 5th Plenum / Xi explanation / U.S. Management Agenda / pilot passages), **62 countries**, **1970–2025**, **2,019,914 tokens** at **2,599 tok/s**, peak VRAM **7.84 GB**.
- **Pass 2 (`nongov_civic_ica.parquet`, `us_sotu_ica.parquet`):** **324 independent Wikimedia country-year civic chronicles** (`2000–2025`, 13 focus countries, `97,540` tokens) + **60 US State of the Union speeches** (`1970–2018`, `138,240` tokens) in **245.8s**.
- **4-bit NF4 vs. BF16 fidelity (5 passages):** mean activation cosine **`0.99802`**, mean ICA score cosine **`0.98554`**.
- **Split-half stability (`n = 50` UNGD speeches):** cosine **`0.8160 ± 0.0459`**, Spearman **`0.7577 ± 0.0484`**.
- **Causal steering vs. random orthogonal null (`α = ±12.0`):** top-12 variance components yield **`5.214×` KL divergence ratio** (`0.4114` vs. `0.0789`) and **`2.159×` logit L2 shift ratio** (`366.64` vs. `169.85`).

### Unseen-Country Recovery from Pure UN-Speech Activations (Zero V-Dem/GDP Inputs!)

| Ground-Truth Target | `n` (`countries`) | Standard 5-Fold `R²` | **Strict Country-Grouped `GroupKFold(5)` `R²`** |
| --- | ---: | ---: | ---: |
| `vdem_pc1` (democracy/institutions) | `858` (`61`) | `+0.8449` | **`+0.6185`** |
| `ti_cpi` (corruption perception) | `121` (`45`) | `+0.8283` | **`+0.6043`** |
| `life_expectancy` | `878` (`61`) | `+0.8393` | **`+0.5202`** |
| `vdem_pc2` | `858` (`61`) | `+0.7443` | **`+0.4612`** |
| `log_gdp_pcap` | `526` (`58`) | `+0.8020` | **`+0.4607`** |
| `regime` | `858` (`61`) | `+0.7609` | **`+0.4518`** |
| `gini` | `352` (`52`) | `+0.7053` | `+0.0351` *(country-specific)* |
| `gini_kuznets_res` | `293` (`49`) | `+0.6841` | `-0.0585` *(country-specific)* |
| `cantril_ladder` | `125` (`47`) | `+0.5836` | `-0.0010` *(country-specific)* |

### Universal Two-Way Fixed-Effects Neurons (Country-Demeaned, Year-Demeaned, *and* China Removed!)

| ICA Component | Target | TWFE `r` (All) | **TWFE `r` (No `CHN`)** | Logit-Lens / Causal Steering Audit |
| --- | --- | ---: | ---: | --- |
| **`ica_1631`** | `vdem_pc1` | `+0.247` (`p = 1.98×10⁻¹³`) | **`+0.261` (`p = 4.65×10⁻¹⁴`)** | Top+ tokens: `['/effects', ' effects', ' воздействия', ' impact', ' эффект']`; **`3.29×` steering KL** vs. null (`0.0573` vs `0.0174`) |
| **`ica_0897`** | `vdem_pc1` | `+0.251` (`p = 8.33×10⁻¹⁴`) | **`+0.283` (`p = 2.11×10⁻¹⁶`)** | Generic placeholder tokens (`something/foo`) at mid-layer; survives TWFE + no-CHN strongly |
| **`ica_3206`** | `life_expectancy` | `-0.350` (`p = 1.19×10⁻²⁶`) | **`-0.343` (`p = 2.07×10⁻²⁴`)** | Mid-layer representation; `1.53×` steering KL |
| **`ica_3015`** | `log_gdp_pcap` | `-0.364` (`p = 6.63×10⁻¹⁸`) | **`-0.199` (`p = 7.77×10⁻⁶`)** | Mid-layer representation |
| `ica_0194` *(rejected)* | `log_gdp_pcap` | `+0.379` | `+0.058` (`p = 0.19`) | Top+ tokens: `['Yuan', 'Yue', '万方', 'Zhao', 'Xia', 'Zhang', 'Zhou']` — **China entity artifact caught!** |
| `ica_0236` *(cross-sec)* | `vdem_pc1` / `log_gdp` | `-0.629` / `+0.555` | TWFE `+0.017` | Diplomatic vs. colloquial register (`3.49×` steering KL vs. null) |

### Matched UNGD-Cohort Chronological Forecast (`n = 386`, `31` events, cutoffs `1995/2000/2005/2010`)
- `Regime base rate`: `Brier 0.07960`, `AUC 0.62903`
- **`ICA Lens (15 PCs) + Regime` (zero V-Dem features!):** **`Brier 0.07384`, `AUC 0.71068`**
- `V-Dem 3D PCA only`: `Brier 0.07246`, `AUC 0.71713`
- `V-Dem + Kinetic Speed`: `Brier 0.07069`, `AUC 0.75629`
- **`V-Dem + Kinetic Speed + Qwen3.5-9B ICA Lens (15 PCs)`:** **`Brier 0.07037`, `AUC 0.76502`** *(new all-time best!)*

### Non-Governmental Civic Chronicles Control Check (Honest Negative Result)
- Raw Wikimedia ICA cosine velocity `cos_dist(t)` appeared to strongly predict `3yr-event(t+2)` (`ρ = +0.2566, p = 4.99 × 10⁻⁵, AUC = 0.7361`, `n = 244, 27 events`).
- **Torture test caught a confound:** raw article text-length delta (`|Δlen|`) gave an identical signal (`ρ = +0.2596, AUC = 0.7384`), and within-country demeaned `wcos` vanished (`ρ = +0.0107, p = 0.87`) because `12/27` events occurred in `UKR`. Recorded honestly as a negative result rather than overclaimed.

---

## 5. US Historical Materialism (`1972–2026`): Attitude Mediates Reality

### Headline Macro vs. Consumer Attitude (`UMCSENT`) vs. Incumbent Vote Margin
- **All elections (`1972–2024`, `n = 27`):**
  - `unrate`: `ρ = -0.173 (p = 0.39)` | `cpi_yoy`: `ρ = -0.158 (p = 0.43)` | `gas_yoy`: `ρ = -0.127 (p = 0.55)` | `prod_vs_wage_gap`: `ρ = +0.124 (p = 0.57)`
  - **`umcsent` (level):** **`ρ = +0.401 (p = 0.038)`** | **`umcsent_yoy`:** **`ρ = +0.436 (p = 0.023)`**
- **Presidential cycles (`n = 14`):**
  - `unrate`: `ρ = -0.200 (p = 0.49)` | `cpi_yoy`: `ρ = -0.147 (p = 0.62)` | `gas_yoy`: `ρ = -0.168 (p = 0.60)`
  - **`umcsent` (level):** **`ρ = +0.653 (p = 0.011)`** | **`umcsent_yoy`:** **`ρ = +0.604 (p = 0.022)`**
- **Domestic executive discourse (`60` US State of the Union speeches, `1970–2018`, `Qwen3.5-9B` ICA Lens):**
  - Predicts **`UMCSENT`** (`5-fold R² = +0.4802, ρ = +0.677, p < 10⁻⁶`), **`unrate`** (`R² = +0.5550, ρ = +0.712`), and **`cpi_yoy`** (`R² = +0.5538, ρ = +0.724`).
  - *(Note: LOOCV vote-margin Ridge shrunk to the constant-sum leave-one-out mean, yielding `R² = -0.092` and the classic `ρ = -0.997` artifact — flagged explicitly.)*

### Real 2026 US Material-Attitude Divergence (Official BLS + UMich Data)

| Year | `UMCSENT` | `UNRATE` | Mean Duration (wks) | Duration-vs-Headline Gap (`σ`) | Prod-vs-Wage Gap | `CPI YoY` | `Gas YoY` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2008 | `63.75` | `5.80%` | `17.79` | `+1.25` | `1.11` | `3.81%` | `+16.63%` |
| 2016 | `91.84` | `4.88%` | `27.49` | `+2.22` | `1.33` | `1.27%` | `-12.50%` |
| 2020 | `81.54` | `8.10%` | `18.21` | `-1.17` | `1.48` | `1.25%` | `-17.52%` |
| 2024 | `72.54` | `4.03%` | `21.66` | `+1.69` | `1.67` | `2.95%` | `-5.72%` |
| 2025 | `57.58` | `4.26%` | `23.15` | `+1.71` | `1.73` | `2.63%` | `-5.56%` |
| **2026** | **`51.78`** | **`4.21%`** | **`25.55`** | **`+2.04`** | **`1.79`** *(all-time high)* | `3.38%` | **`+23.25%`** |

---

## 6. Probabilistic "Cone of Possible Paths" & 3D Atlas Integration

- **10-D PCA chronological backtest (`n = 7,179` origins):** Ridge local vector field outperforms both Random Walk and VAR(1) on 1–2 yr RMSE `(0.3718, 0.5799, 0.7485)` with calibrated `88.2%` conformal 90% coverage.
- **3D Atlas toggle:** Exported `public/data/trajectory-cones.json` (**182 countries, 253.8 KB, `cov90 = 0.887`, `rmse = 0.4603`**) and wired a minimal **Trajectory Cone** toggle (`src/scene.js`, `src/main.js`, `src/style.css`; `+122 / -7` LOC) displaying the median forward path, 15 sample trajectories, and 50%/90% uncertainty spheres in the shared PCA frame.

---

## 7. Reproduction Commands

```powershell
# Static checks & unit tests
.venv\Scripts\ruff.exe check manifold tests/test_manifold_core.py tests/test_sources.py tests/test_dynamics_forecast.py tests/test_ica_lens.py
.venv\Scripts\pyright.exe manifold
.venv\Scripts\python.exe -W ignore::DeprecationWarning -m unittest discover -s tests -v

# Frontend production build
npm run build
```

All large Hugging Face models (`Qwen/Qwen3.5-9B-Base`, `neuronpedia/icalens-qwen3.5-9b-pt`), source datasets, and extracted ICA parquets live strictly under `.cache/` (gitignored).
