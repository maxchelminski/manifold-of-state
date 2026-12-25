# Progress Log — `research/ica-manifold-trajectories`

Started: 2026-12-25
Hardware: NVIDIA GeForce RTX 5070 (12,227 MiB VRAM, `sm_120`, `torch 2.11.0+cu128`) | 212 GB free on `E:\`
Branch: `research/ica-manifold-trajectories` (origin: `https://github.com/maxchelminski/manifold-of-state`)

## Milestones
- [x] **Phase 1**: Branch setup, non-interactive git auth (`GCM_INTERACTIVE=never`), strict `pyproject.toml` (Ruff + Pyright strict, 0 errors/warnings), RTX 5070 CUDA 12.8 verified, core `manifold/` package (`types.py`, `panel.py`, `atlas.py`), CI updated, exact frozen V-Dem baseline reproduced (`n=5,761`, `Brier 0.12034 / 0.12536 / 0.12875`).
- [x] **Phase 2**: Multi-channel official data (`manifold/sources.py`):
  - World Bank WDI bulk CSV ZIP: **14,903 rows** (1970–2025, 268 economies, 8 indicators incl. Gini & long-term unemployment)
  - Official UMich Consumer Sentiment + BLS Public Data API v1: **57 rows (1970–2026)**
  - US Presidential/Midterm Incumbent Outcomes: **27 cycles (1972–2024)**
  - UN General Debate Corpus (`aflueckiger/ungdc`): **7,897 speeches (1970–2017, 202 countries)**
- [x] **Phase 2.5 — Verified Novel Scientific Discoveries (Pre-ICA)**:
  - **Scalar Manifold Speed ("Kinetic Energy")**: Static same-year k-NN basin density does *not* predict transitions (`ρ = -0.012, p = 0.19`), but trailing 1-yr scalar speed `‖x(t) - x(t-1)‖₂` predicts 3-yr regime transitions at **`ρ = +0.1909, p = 4.45×10⁻¹⁰³`** (`3.45×` rate in top vs. bottom quartile). On the exact frozen `n=5,761` benchmark (1,000× country-clustered bootstrap):
    - `state_C005`: `Brier 0.11656, AUC 0.69040` (vs. RR CI `[-0.00148, +0.00866]`)
    - `state_speed_C005`: **`Brier 0.11408, AP 0.28532, AUC 0.71297`** (beats RR `[+0.00099, +0.01111]` AND beats `state_C005` `[+0.00120, +0.00393]`!)
    - `speed_only_regime` (6 params): **`Brier 0.11581, AUC 0.66439`** (beats RR `[+0.00255, +0.00646]`)
  - **Kuznets Curve & Institutional Residual**: World Bank inverted-U (`n=2,241`) peaks at **`$3,752` PPP** (`R²=0.2018`). Unsupervised 10-D V-Dem PCA recovers `log_gdp` (`CV R²=0.776`), `gini` (`0.479`), and **`gini_kuznets_residual` (`0.350`)**.
  - **Intrinsic Dimension Artifact & Compression**: Pooled TwoNN = `1.73` (1D time-autocorrelation artifact!). Fixed-core (122 ≥98%-observed features, `n=130 × 10` bootstraps): true dimension is **`~12–18`**, compressing from **`17.95 ± 0.88` (1970)** to **`12.18 ± 1.03` (2005)**.
  - **US Historical Materialism (1972–2026)**: Headline `unrate`/`cpi_yoy`/`gas_yoy`/`prod_vs_wage_gap` fail significance vs. incumbent vote margin; **consumer attitude (`UMCSENT`)** is significant for both all (`ρ=+0.401, p=0.038`) and presidential cycles (`ρ=+0.653, p=0.011`). In **2026**, `unrate=4.21%` while mean job-search duration is `25.55 wks` (`+2.04 σ`), `prod_vs_wage_gap=1.79` (all-time high), `gas_yoy=+23.25%`, and `UMCSENT=51.78` (below 2008's `63.75`).
  - **Cone of Possible Paths (10-D PCA, `n=7,179`)**: Ridge local vector field beats Random Walk & VAR(1) on 1–2 yr RMSE `(0.3718, 0.5799, 0.7485)` with `88.2%` conformal 90% coverage.
- [ ] **Phase 3**: `ICA Lens Engineer` extracting `Qwen/Qwen3.5-9B` + `neuronpedia/icalens-qwen3.5-9b-pt` on RTX 5070 + causal steering validation.
- [ ] **Phase 4**: Combined V-Dem + Material + ICA Lens ablation, `public/data/trajectory-cones.json`, Three.js cone toggle, `docs/RESEARCH_REPORT_2026.md`.
