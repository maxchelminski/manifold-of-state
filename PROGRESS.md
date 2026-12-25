# Progress Log — `research/ica-manifold-trajectories`

Started: 2026-12-25
Hardware: NVIDIA GeForce RTX 5070 (12,227 MiB VRAM, `sm_120`, `torch 2.11.0+cu128`) | 212 GB free on `E:\`
Branch: `research/ica-manifold-trajectories` (origin: `https://github.com/maxchelminski/manifold-of-state`)

## Milestones
- [x] **Phase 1**: Branch setup, non-interactive git auth (`GCM_INTERACTIVE=never`), strict `pyproject.toml` (Ruff + Pyright strict, 0 errors/warnings), RTX 5070 CUDA 12.8 verified, core `manifold/` package (`types.py`, `panel.py`, `atlas.py`), CI updated, exact frozen V-Dem baseline reproduced (`n=5,761`, `Brier 0.12034 / 0.12536 / 0.12875`).
- [x] **Phase 2**: Multi-channel official + non-governmental data (`manifold/sources.py` + cached parquets):
  - World Bank WDI bulk CSV ZIP: **14,903 rows** (1970–2025, 268 economies, 8 indicators)
  - Official UMich Consumer Sentiment + BLS API v1: **57 rows (1970–2026)**
  - US Presidential/Midterm Incumbent Outcomes: **27 cycles (1972–2024)**
  - UN General Debate Corpus (`aflueckiger/ungdc`): **7,897 speeches (1970–2017, 202 countries)**
  - OWID citizen attitudes: Gallup `cantril_ladder` (`2,089`), WVS `interpersonal_trust` (`424`), TI `ti_cpi` (`2,299`)
  - Independent Wikimedia civic chronicles: **324 country-years (13 focus countries, 2000–2025)**
  - US State of the Union transcripts: **60 speeches (1970–2018)**
- [x] **Phase 3**: GPU-native `Qwen/Qwen3.5-9B-Base` + `neuronpedia/icalens-qwen3.5-9b-pt` (Layer 15):
  - 4-bit NF4 vs. BF16 fidelity: **0.9980** activation cosine, **0.9855** ICA score cosine, **7.78 GB** peak VRAM
  - Pass 1: **915 docs** (900 UNGD + 15 targeted China 5th Plenum / Xi / U.S. Management Agenda / pilot passages), **2,019,914 tokens** at **2,599 tok/s**
  - Pass 2: **324 Wikimedia civic chronicles** + **60 US SOTU speeches** in **245.8s**
  - Split-half stability (`n=50`): cosine **`0.8160 ± 0.0459`**, Spearman **`0.7577 ± 0.0484`**
  - Causal steering vs. random orthogonal null: **`5.214×` KL ratio** (top-variance), **`3.29×` KL ratio** on TWFE `ica_1631` (multilingual `effects/impact/эффект` tokens), **`3.49×` KL ratio** on `ica_236`
- [x] **Phase 4**: Verified discoveries, 3D UI toggle, and final report (`docs/RESEARCH_REPORT_2026.md`):
  - **Scalar kinetic speed** (`n=12,519, p=4.45×10⁻¹⁰³`) beats `0.12034` base rate & 225-feature model on frozen `n=5,761` (**`Brier 0.11408, AUC 0.71297`**), unseen countries, and unseen continents; `Regime support` & `Civil liberties` move FIRST, `Elections` LAST.
  - **Fixed-core TwoNN** reveals naive pooled `1.73` artifact; true dimension `~12–18`, compressing from `17.95 ± 0.88` (1970) to `12.18 ± 1.03` (2005).
  - **Kuznets residual**: WB peak `$3,752` PPP (`R²=0.202`); 10-D V-Dem PCA recovers `gini_kuznets_residual` (`CV R²=+0.350`).
  - **Unseen-country `Qwen3.5-9B` ICA recovery** (`GroupKFold(5)`): `vdem_pc1` `+0.6185`, `ti_cpi` `+0.6043`, `life_expectancy` `+0.5202`, `log_gdp_pcap` `+0.4607`.
  - **Universal TWFE ICA neurons** (country + year demeaned, `CHN` removed): `ica_3206` (`r=-0.343`), `ica_0897` (`r=+0.283`), `ica_1631` (`r=+0.261`), `ica_3015` (`r=-0.199`). Caught `ica_0194` as China entity artifact!
  - **Multi-channel chronological forecast** (`n=386, 31 events`): `V-Dem + Kinetic + ICA (15 PCs)` achieves **`Brier 0.07037, AUC 0.76502`**.
  - **US historical materialism (1972–2026)**: `UMCSENT` significant (`ρ=+0.401` all, `+0.653` presidential); SOTU ICA recovers `UMCSENT` (`R²=+0.480`); 2026 shows `unrate=4.21%` vs `25.55 wk` duration & `UMCSENT=51.78`.
  - **3D Trajectory Cone toggle**: `public/data/trajectory-cones.json` (182 countries, `cov90=0.887`) wired into Three.js atlas (`+122/-7` LOC).
  - **Report**: `docs/RESEARCH_REPORT_2026.md`.
