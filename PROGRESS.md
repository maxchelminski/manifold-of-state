# Progress Log — `research/ica-manifold-trajectories`

Started: 2026-12-25
Hardware: NVIDIA GeForce RTX 5070 (12,227 MiB VRAM, `sm_120`, `torch 2.11.0+cu128`) | ~185 GB free on `E:\`
Branch: `research/ica-manifold-trajectories` (origin: `https://github.com/maxchelminski/manifold-of-state`)

## Milestones (ALL COMPLETE)
- [x] **Phase 1–4**: Core strictly typed `manifold/` package (`types.py`, `panel.py`, `atlas.py`, `sources.py`, `dynamics.py`, `forecast.py`, `ica_lens.py`), 3D Trajectory Cone toggle (`public/data/trajectory-cones.json`), `docs/RESEARCH_REPORT_2026.md`.
- [x] **Phase 5 — Full-Corpus & Multi-Layer `Qwen3.5-9B` ICA Lens**:
  - Multi-layer sweep (`L6/L15/L23/L28` + raw L15 residual, `n=400`, `140` ISO3s): `gini` jumps to **`+0.540`** at L23; L15 wins Core-3 (`+0.6785`) and beats `tfidf_4096` by `+0.111` Mean-5 `R²`.
  - **ALL `7,897` UNGD speeches (`202/202` countries, `1970–2017`, `12.03M` tokens)** extracted at L15 (`4,571 tok/s`, `8.36 GB` peak VRAM, `0` NaNs, `161 MB` zstd parquet). Intermediate `full_ungd_parts/` cleaned up.
  - **Unseen-country `GroupKFold(5)` (`7,897` speeches):** `vdem_pc1 +0.7173`, `life_expectancy +0.7015`, `ti_cpi +0.6952`, `log_gdp_pcap +0.6499`, `regime +0.5928`, `cantril_ladder +0.5277`, `gini +0.4995`.
  - **Sparse top-K monosemantic concentration:** `K=20` ICA beats raw L15 by `+0.090 R²` (`log_gdp_pcap`) and `+0.054` (`life_expectancy`), converging identically at `K=4,096`.
  - **Max-activating token exemplars + causal steering triple-lock:** `ica_0690` (`p=2.46e-63`, **`6.28×` KL**), `ica_1327` (`p=8.00e-58`, **`3.33×` KL**), `ica_1631` (`p=2.80e-42`, `' effects'`, **`3.29×` KL**).
- [x] **Phase 6 — Non-V-Dem Baselines, Independent Outcomes & Non-Executive Corpora**:
  - `manifold/benchmarks.py` + `tests/test_benchmarks.py`: ICA Lens beats TF-IDF & SVD(256) by **`+0.12` to `+0.34` `ΔR²`** (95% CIs `> 0`).
  - Independent WB inflation crisis onset (`>20%`, `n=4,137`): speed beats macro controls (`ΔBrier +0.00183 [+0.00087, +0.00288]`, `AUC 0.720 → 0.753`; `+V-Dem` hits `0.782`).
  - UCDP/PRIO v25.1 armed conflict/war onset: static V-Dem levels hit `AUC 0.842 / 0.858`; speed adds zero beyond state.
  - Nonlinear ceiling (`n=5,761`): speed improves every model family; `HistGradientBoosting` + speed hits **`Brier 0.11221, AUC 0.72321`**.
  - **Central Bank (`620` docs, `25` ctry, `1995–2026`):** ICA crushes TF-IDF (`ti_cpi +0.664 vs +0.156`, `vdem_pc1 +0.618 vs +0.255`, `cantril_ladder +0.377 vs +0.085`).
  - **Multilingual Parliamentary (`174` binary opp/coal, `6` unseen ctry):** **zero-shot cross-lingual `AUC = 0.8073, Acc = 75.3%`** vs. TF-IDF `0.5987, 60.9%`!
  - Full-corpus `n=4,070` (`535` events) chronological forecast: `ica_15_regime` beats `tfidf_15_regime` (`AUC 0.686 vs 0.670`); `vdem_kinetic` beats `regime_rate` (`0.10588 vs 0.11176`).
  - Wikimedia civic velocity confound confirmed strictly null (`ρ=+0.0001, p=0.999` within-country length-residualized).
- [x] **Phase 7 — US Pre-Election Forecaster (`--as-of YYYY`)**:
  - `manifold/us_preelection.py` + `tests/test_us_preelection.py`: Student-t margin ensemble (`2008–2024 AUC 1.000, RMSE 4.28 pp`; `1996–2024 ρ=+0.621, p=0.013, perm_p_rmse=0.009`; `2026`: `-7.52 pp, P(loss)=0.833`).
- [x] **Phase 8 — Publication Figures & Paper Draft**:
  - All 7 crisp 300-DPI figures (`docs/figures/fig1..7.png`) generated and visually verified.
  - Full manuscript: `docs/PAPER_DRAFT_2026.md`.
- [x] **Phase 9 — Orthogonal Cultural Manifold & Overcoming the Cliodynamics Critique**:
  - Fixed GitHub Actions CI (`huggingface-hub==1.9.0`, `safetensors==0.7.0` in `requirements.txt`, `pytest` step in `.github/workflows/check.yml`; verified green on run `51813328187`).
  - `manifold/cultural_manifold.py` + `tests/test_cultural_manifold.py` (Ruff 0, Pyright 0, 4/4 tests) + Hofstede/WVS 101-country cultural ground truth (98 UNGD overlap).
  - **Orthogonal cultural recovery beyond 15 quantitative metrics (1 row/country):** `MAS ΔR² = +0.310 [+0.053, +0.550]`, `UAI +0.254 [+0.137, +0.366]`, `LTO +0.193 [+0.076, +0.317]`, `IVR +0.182 [+0.091, +0.262]`; Central Bank `IDV +0.407 [+0.135, +0.715]`.
  - **RTX 5070 GPU audit of top 6 orthogonal non-entity neurons:** `ica_0047` (`7.080×` KL, `UAI r=-0.662`), `ica_0450` (`8.326×` archaic/formal register), `ica_1469` (`3.115×` procedural/epoch), `ica_1492` (`1.285×` 9/11 shock), plus honest non-causal `ica_0400`/`ica_0154`.
  - **Bidirectional two-way FE lead–lag (`k=1..5`):** Institutions precede diplomatic UN rhetoric (`p < 0.001` at `k=3, 5`); reverse null on rhetoric; regime-change error explanation honest null (`ΔBrier = -0.00028`); 6 landmark turning points (`IRN, VEN, TUR, RUS, ZAF, POL`) plotted in `docs/figures/fig7_orthogonal_cultural_manifold.png`.
- [x] **Phase 10 — Year-Demeaned Pure Cross-Cultural Neurons & Independent Crisis Boundaries**:
  - `demean_by_year` + `discover_pure_cultural_neurons` + `run_phase10_experiments` (6/6 unit tests, Pyright 0, Ruff 0).
  - 6 distinct year-demeaned, leave-top-country-out-stable orthogonal neurons: `MAS ica_1254` (`r=+0.502, loto=+0.494, KL=1.345×`), `UAI ica_0934` (`+0.667, +0.654, 1.222×`), `LTO ica_1559` (`-0.551, -0.549, 0.425×`), `IVR ica_1096` (`+0.465, +0.504, 0.938×`), `IDV ica_3572` (`+0.623, +0.578, 0.862×`), `trust ica_3024` (`+0.464, +0.469, 1.187×`) — demonstrating **distributed cultural encoding** vs. **localized polemical toggle neurons** (`ica_0690` `6.28×`).
  - Independent crisis tests (honest nulls): WB inflation onset `ΔBrier = -0.00003 [-0.00120, +0.00123]`; UCDP conflict onset `ΔBrier = -0.00094 [-0.00207, +0.00036]`.
- [x] **Phase 11 — 16-Dimension Cultural Atlas & Multi-Neuron Cultural Circuits ("Sets of Neurons")**:
  - `manifold/cultural_circuits.py` + `tests/test_cultural_circuits.py` + `scripts/generate_fig8_circuits.py` + `docs/figures/fig8_cultural_circuits.png` (visually verified).
  - **8/16 cultural & social-formation axes pass strict 95% CI > 0 *beyond* all 15 quant metrics (1 row/country, year-demeaned, `3,477` eligible neurons):** `UAI +0.304`, `LTO +0.242`, `IDV +0.226`, `IVR +0.188`, `WVS Trust +0.184`, **Wellcome Science/Vaccine Trust (`n=138`) `+0.133`**, `TI Integrity/CPI +0.023`, `WVS Moral Trad. +0.022`.
  - **Sparse neuron sets (`K=15–50`) unlock culture where `K=1` fails** (`UAI +0.146→+0.440`, `Trust -0.178→+0.197`, `IVR -0.029→+0.194`, `Science -0.110→+0.078`), with **nearly disjoint top-25 circuits (mean Jaccard `0.008`, median `0.000`)**.
  - **Weighted `K=15` circuit steering beats `K=1` on 7/8 cultural axes (`p = 0.035`)** on RTX 5070 (mean real KL `0.0085 → 0.0164`, median ratio `0.62× → 1.50×`, peaking at `Science Trust 1.795×`, `WVS Happy 1.763×`, `IVR 1.578×`, `Social Trust 1.575×`).
- [x] **Phase 12 — Deployable 2028 Electoral College Forecaster & Domestic Lead–Lag**:
  - `manifold/us_2028_deploy.py` + `tests/test_us_2028_deploy.py`: Official MEDSL 1976–2020 + 2024 51-unit state margins, 10,000-draw hierarchical Student-t EC Monte Carlo (`sum=538`), zero-leakage 1996–2024 EC backtest (`2024` hit `258 vs 226 EV, P(split)=19.4%`), live 2028 preview (`-2.30 pp, EC P(win)=42.3%, 249 EV`).
  - Zero-backend interactive dashboard `public/election-2028.html` + `public/data/us-election-2028.json` + `.github/workflows/refresh-election-forecast.yml`.
  - `manifold/domestic_dynamics.py` + `tests/test_domestic_dynamics.py`: Central Bank two-way FE (`cpi → cb_pc1 k=3: +0.074, p<0.001`) confirms *base → elite discourse*; UNGD `K=15` cultural circuits transfer zero-shot to multilingual `ParlaSent` (`IDV r_vdem=+0.428`, `IVR +0.335`, `LTO r_s1=+0.242`, `Social Trust r_s1=-0.188`).
- [x] **Phase 13 — Post-GenAI Phase Transition (`2019–21 WRP` → `2025 Stanford AI Index 2026`)**:
  - `manifold/ai_attitudes.py` (WRP `n=144` pre-ChatGPT) + `manifold/ai_attitudes_2026.py` (Stanford AI Index 2026 Fig. 9.1.5, `n=30` exact 2025 values) + `docs/figures/fig9_ai_attitudes_manifold.png` (visually verified).
  - **Total correlate reversal on exact matched `n=29–30` countries (`r(2019-21, 2025)=+0.259`):** `IDV +0.169 → -0.790`, `V-Dem +0.296 → -0.753`, `TI CPI +0.476 → -0.670`, `PDI -0.390 → +0.612`, `log GDP +0.426 → -0.596`, `WVS Trust +0.774 → -0.443`.
  - **Pre-AI (`1970–2017`) `Qwen3.5-9B` ICA predicts `2025` AI mood 8+ yrs later beyond all 15 quant metrics:** `AI Nervous % ΔR² = +0.392 [+0.099, +0.601]` (vs. Quant `-0.094`!), `AI Net +0.223 [+0.034, +0.369]`, `AI Excited % +0.124 [+0.051, +0.206]`.
