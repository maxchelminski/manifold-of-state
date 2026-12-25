"""Generate 4 publication-ready figures (300 DPI) in docs/figures/ from real cached data.

Figures produced:
  1. docs/figures/fig1_kinetic_brier_ci.png
  2. docs/figures/fig2_domain_first_movers.png
  3. docs/figures/fig3_twonn_compression.png
  4. docs/figures/fig4_kuznets_institutional_residual.png

Usage:
  .venv\\Scripts\\python.exe scripts/generate_paper_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manifold.dynamics import estimate_twonn_dimension  # noqa: E402

RESULTS_DIR = ROOT / ".cache" / "results"
SOURCES_DIR = ROOT / ".cache" / "sources"
PANEL_PATH = ROOT / ".cache" / "panel.parquet"
OUT_DIR = ROOT / "docs" / "figures"

# Colorblind-safe Okabe-Ito palette
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_TEAL = "#009E73"
OI_AMBER = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_SKY = "#56B4E9"
OI_BLACK = "#1A1A1A"
OI_SLATE = "#6C757D"
OI_LIGHT = "#D9DEE3"

MODEL_LABELS: dict[str, str] = {
    "state_speed_dir_norm_C005": "State + Speed + DirNorm (C=0.05)",
    "state_speed_C005": "State + Speed (C=0.05)",
    "speed_only_regime": "Speed Only + Regime (6 params)",
    "state_C005": "State Only (C=0.05)",
    "regime_rate": "Regime Base Rate (baseline)",
    "state_speed_C1": "State + Speed (C=1.0)",
    "state_C1": "State Only (C=1.0, orig.)",
    "state_signed3_C1": "State + Signed Δ3yr (C=1.0, orig.)",
}


def apply_journal_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": "#3A3A3A",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.45,
            "grid.color": "#B0B7C0",
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 11.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.8,
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "legend.fontsize": 9.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#D0D5DD",
            "legend.framealpha": 0.95,
        }
    )


def fig1_kinetic_brier_ci() -> None:
    disc = json.loads((RESULTS_DIR / "kinetic_discovery.json").read_text(encoding="utf-8"))
    deep = json.loads((RESULTS_DIR / "kinetic_deep_dive.json").read_text(encoding="utf-8"))

    models = disc["models"]
    # Order from best (lowest Brier) to worst (highest Brier)
    order = sorted(models.keys(), key=lambda k: models[k]["brier"])
    briers = [models[k]["brier"] for k in order]
    aucs = [models[k]["roc_auc"] for k in order]
    labels = [MODEL_LABELS.get(k, k) for k in order]
    rr_brier = models["regime_rate"]["brier"]

    colors = []
    for k in order:
        if k in ("state_speed_dir_norm_C005", "state_speed_C005"):
            colors.append(OI_BLUE)
        elif k == "speed_only_regime":
            colors.append(OI_TEAL)
        elif k == "regime_rate":
            colors.append(OI_SLATE)
        elif k == "state_signed3_C1":
            colors.append(OI_VERMILION)
        else:
            colors.append("#8EA7BE")

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(14.4, 5.9), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.subplots_adjust(wspace=0.46, left=0.22, right=0.97, top=0.84, bottom=0.14)

    # Panel (a): Brier score horizontal lollipop/bar + ROC AUC right annotation
    y_pos = np.arange(len(order))[::-1]
    ax_a.barh(y_pos, briers, height=0.60, color=colors, edgecolor="white", linewidth=0.6, zorder=3)
    ax_a.axvline(rr_brier, color=OI_SLATE, linestyle="--", linewidth=1.2, zorder=4, label=f"Regime base rate ({rr_brier:.5f})")
    ax_a.set_xlim(0.1095, 0.1355)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(labels)
    ax_a.set_xlabel("Chronological Brier Score (lower is better)")
    ax_a.set_title("(a) Frozen Benchmark (n = 5,761; 805 events)", loc="left", pad=10)
    ax_a.grid(axis="y", visible=False)

    for yp, b, auc in zip(y_pos, briers, aucs):
        ax_a.text(
            b + 0.00035,
            yp,
            f"{b:.5f}  (AUC {auc:.3f})",
            va="center",
            ha="left",
            fontsize=8.4,
            color=OI_BLACK,
            fontweight="bold" if b < 0.116 else "normal",
        )
    ax_a.legend(loc="upper right", fontsize=8.4)

    # Panel (b): Paired 1,000x country-clustered bootstrap 95% CIs for ΔBrier improvement
    # Positive = BETTER (lower Brier than reference)
    ci_rows: list[tuple[str, float, float, float, str, bool]] = []
    # Frozen benchmark key comparisons
    frozen_comps = [
        ("Frozen: State+Speed+DirNorm\nvs. Regime Rate", "state_speed_dir_norm_C005", "regime_rate", "ci_vs_rr", OI_BLUE),
        ("Frozen: State+Speed\nvs. Regime Rate", "state_speed_C005", "regime_rate", "ci_vs_rr", OI_BLUE),
        ("Frozen: Speed Only (6 params)\nvs. Regime Rate", "speed_only_regime", "regime_rate", "ci_vs_rr", OI_TEAL),
        ("Frozen: State+Speed\nvs. State Only (C=0.05)", "state_speed_C005", "state_C005", "ci_vs_state_C005", OI_BLUE),
        ("Frozen: State+Signed Δ3yr\nvs. State Only (C=0.05)", "state_signed3_C1", "state_C005", "ci_vs_state_C005", OI_VERMILION),
    ]
    for lbl, m_key, ref_key, ci_key, col in frozen_comps:
        lo, hi = models[m_key][ci_key]
        pt = models[ref_key]["brier"] - models[m_key]["brier"]
        ci_rows.append((lbl, pt, lo, hi, col, False))

    # OOD Transfer: Leave-Country-Out & Leave-Region-Out
    for block_key, tag in [("leave_country_out", "LCO (unseen country)"), ("leave_region_out", "LRO (unseen continent)")]:
        b_models = deep[block_key]["models"]
        for m_key, ref_key, ci_key, short, col in [
            ("speed_only_regime", "regime_rate", "ci_vs_rr", "Speed Only vs. Regime", OI_TEAL),
            ("state_speed_C005", "state_C005", "ci_vs_state_C005", "State+Speed vs. State", OI_AMBER),
        ]:
            lo, hi = b_models[m_key][ci_key]
            pt = b_models[ref_key]["brier"] - b_models[m_key]["brier"]
            ci_rows.append((f"{tag}:\n{short}", pt, lo, hi, col, True))

    y_ci = np.arange(len(ci_rows))[::-1]
    ax_b.axvline(0.0, color=OI_BLACK, linestyle="-", linewidth=1.0, alpha=0.85, zorder=2)
    # Subtle horizontal divider between frozen and OOD transfer
    divider_y = y_ci[4] - 0.5
    ax_b.axhline(divider_y, color=OI_SLATE, linestyle=":", linewidth=1.0, alpha=0.8)
    ax_b.text(0.0122, divider_y + 0.12, "Frozen chronological ↑", ha="right", va="bottom", fontsize=7.6, color=OI_SLATE, style="italic")
    ax_b.text(0.0122, divider_y - 0.12, "OOD transfer (future yrs) ↓", ha="right", va="top", fontsize=7.6, color=OI_SLATE, style="italic")

    for yp, (lbl, pt, lo, hi, col, is_ood) in zip(y_ci, ci_rows):
        ax_b.plot([lo, hi], [yp, yp], color=col, linewidth=2.4, solid_capstyle="round", zorder=3)
        marker = "D" if is_ood else "o"
        ax_b.scatter([pt], [yp], color=col, s=52, marker=marker, edgecolor="white", linewidth=0.8, zorder=4)
        ax_b.text(
            hi + 0.00045 if pt >= 0 else lo - 0.00045,
            yp,
            f"{pt:+.4f}",
            va="center",
            ha="left" if pt >= 0 else "right",
            fontsize=8.0,
            color=col if lo > 0 or hi < 0 else OI_SLATE,
            fontweight="bold" if lo > 0 or hi < 0 else "normal",
        )

    ax_b.set_yticks(y_ci)
    ax_b.set_yticklabels([r[0] for r in ci_rows], fontsize=8.3)
    ax_b.set_xlim(-0.0250, 0.0170)
    ax_b.set_ylim(-0.95, len(ci_rows) - 0.15)
    ax_b.set_xlabel("ΔBrier Improvement (positive = better, 95% clustered CI)")
    ax_b.set_title("(b) Paired 1,000× Country-Clustered Bootstrap", loc="left", pad=10)
    ax_b.grid(axis="y", visible=False)

    # Subtle shade for improvement region
    ax_b.axvspan(0.0, 0.0170, color=OI_TEAL, alpha=0.04, zorder=0)
    ax_b.text(0.0, -0.78, "← worse     |     better →", ha="center", va="center", fontsize=8.1, color=OI_SLATE)

    fig.suptitle(
        "Scalar Manifold Speed Breaks the 0.12034 Brier Barrier and Transfers Out-of-Distribution",
        fontsize=13.5,
        fontweight="bold",
        y=0.95,
    )
    out = OUT_DIR / "fig1_kinetic_brier_ci.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size / 1024:.1f} KB)")


def fig2_domain_first_movers() -> None:
    deep = json.loads((RESULTS_DIR / "kinetic_deep_dive.json").read_text(encoding="utf-8"))
    ranking = deep["domain_kinetic_ranking"]
    # Already sorted by auc_any descending; verify
    ranking = sorted(ranking, key=lambda d: d["auc_any"], reverse=True)

    fig, ax = plt.subplots(figsize=(10.8, 6.9))
    fig.subplots_adjust(left=0.29, right=0.86, top=0.81, bottom=0.11)

    y_pos = np.arange(len(ranking))[::-1]
    highlight_asym = {"Executive institutions", "Judiciary", "Legislature"}
    highlight_last = {"Elections"}

    for yp, row in zip(y_pos, ranking):
        dom = row["domain"]
        p = row["n_features"]
        d_auc = row["auc_democ"]
        b_auc = row["auc_backslide"]
        a_auc = row["auc_any"]
        diff = b_auc - d_auc

        # Soft background highlight bands
        if dom in highlight_asym:
            ax.axhspan(yp - 0.38, yp + 0.38, color=OI_VERMILION, alpha=0.075, zorder=0)
        elif dom in highlight_last:
            ax.axhspan(yp - 0.38, yp + 0.38, color=OI_SLATE, alpha=0.08, zorder=0)

        seg_col = OI_VERMILION if diff >= 0.04 else "#8B95A1"
        ax.plot([d_auc, b_auc], [yp, yp], color=seg_col, linewidth=2.4, alpha=0.85, zorder=2)
        ax.scatter(
            [d_auc],
            [yp],
            s=72,
            color=OI_BLUE,
            edgecolor="white",
            linewidth=0.9,
            zorder=4,
            label="Democratization (n=1,004)" if yp == y_pos[0] else None,
        )
        ax.scatter(
            [b_auc],
            [yp],
            s=78,
            marker="D",
            color=OI_VERMILION,
            edgecolor="white",
            linewidth=0.9,
            zorder=4,
            label="Backsliding (n=689)" if yp == y_pos[0] else None,
        )
        ax.scatter(
            [a_auc],
            [yp],
            s=42,
            marker="|",
            linewidths=2.2,
            color=OI_BLACK,
            zorder=5,
            label="Any transition AUC" if yp == y_pos[0] else None,
        )

        # Right-hand asymmetry label
        asym_note = f"Δ = {diff:+.3f}"
        if dom in highlight_asym:
            asym_note += "  ★"
        elif dom in highlight_last:
            asym_note += "  (moves last)"
        ax.text(
            0.650,
            yp,
            asym_note,
            va="center",
            ha="left",
            fontsize=8.6,
            color=OI_VERMILION if dom in highlight_asym else OI_SLATE,
            fontweight="bold" if (dom in highlight_asym or dom in highlight_last) else "normal",
        )

    ax.axvline(0.50, color=OI_SLATE, linestyle=":", linewidth=1.0, zorder=1)
    ax.set_xlim(0.525, 0.648)
    ax.set_yticks(y_pos)
    y_labels = [
        f"{r['domain']}  (p={r['n_features']})"
        for r in ranking
    ]
    ax.set_yticklabels(y_labels)
    for tick_label, r in zip(ax.get_yticklabels(), ranking):
        if r["domain"] in highlight_asym:
            tick_label.set_fontweight("bold")
            tick_label.set_color("#8C2D04")
        elif r["domain"] in highlight_last:
            tick_label.set_fontweight("bold")
            tick_label.set_color("#495057")

    ax.set_xlabel("Raw Trailing 1-Year Domain Kinetic Speed ROC AUC (zero fitting)")
    fig.suptitle(
        "Which Institutional Domain Moves FIRST Before Regime Transitions?",
        x=0.29,
        y=0.945,
        ha="left",
        fontsize=13.0,
        fontweight="bold",
    )
    fig.text(
        0.29,
        0.895,
        "Ranked by overall AUC_any across all 14 V-Dem domains (n = 12,077).  ★ = Backsliding-first capture asymmetry (Δ ≥ +0.047).",
        fontsize=9.1,
        color=OI_SLATE,
        ha="left",
    )
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", frameon=True)

    # Column header for right annotations
    ax.text(0.650, y_pos[0] + 0.65, "Back − Dem", fontsize=8.3, fontweight="bold", color=OI_BLACK, ha="left")

    out = OUT_DIR / "fig2_domain_first_movers.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size / 1024:.1f} KB)")


def fig3_twonn_compression() -> None:
    panel = pd.read_parquet(PANEL_PATH)
    sub = panel[(panel["year"] >= 1955) & (panel["year"] <= 2025)].copy()
    vcols = sorted(c for c in panel.columns if c.startswith("v2") and sub[c].notna().mean() >= 0.98)

    # Global imputation + scaling for pooled autocorrelation artifact check
    med_all = sub[vcols].median()
    mat_all = sub[vcols].fillna(med_all).to_numpy(dtype=np.float64)
    scaler_all = StandardScaler()
    mat_all_z = scaler_all.fit_transform(mat_all)
    pooled_dim = estimate_twonn_dimension(mat_all_z)

    # Fixed-core cross-sectional TwoNN: 122 features, n=130 x 10 bootstraps per year
    # Use global z-scaling (consistent metric across years)
    years = sorted(int(y) for y in sub["year"].unique())
    means: list[float] = []
    stds: list[float] = []
    rng = np.random.default_rng(42)
    n_sample = 130
    n_boot = 10

    for yr in years:
        mask = sub["year"].to_numpy() == yr
        arr = mat_all_z[mask]
        ds: list[float] = []
        for _ in range(n_boot):
            idx = rng.choice(len(arr), size=min(n_sample, len(arr)), replace=False)
            ds.append(estimate_twonn_dimension(arr[idx]))
        means.append(float(np.mean(ds)))
        stds.append(float(np.std(ds, ddof=1)))

    yr_arr = np.asarray(years, dtype=int)
    mu_arr = np.asarray(means, dtype=np.float64)
    sd_arr = np.asarray(stds, dtype=np.float64)

    by_yr = {int(y): (float(m), float(s)) for y, m, s in zip(yr_arr, mu_arr, sd_arr)}
    print(
        f"TwoNN summary: n_features={len(vcols)}, pooled={pooled_dim:.3f}, "
        f"1970={by_yr[1970][0]:.2f}±{by_yr[1970][1]:.2f}, "
        f"2005={by_yr[2005][0]:.2f}±{by_yr[2005][1]:.2f}, "
        f"2025={by_yr[2025][0]:.2f}±{by_yr[2025][1]:.2f}"
    )

    fig, ax = plt.subplots(figsize=(10.8, 5.7))
    fig.subplots_adjust(left=0.085, right=0.965, top=0.81, bottom=0.13)

    # Era shading
    y_top = max(float(np.max(mu_arr + sd_arr)) + 2.4, 26.5)
    ax.axvspan(1989, 2005, color=OI_SKY, alpha=0.09, zorder=0, label="Post-Cold-War convergence era")
    ax.axvline(1991, color=OI_SLATE, linestyle=":", linewidth=1.1, zorder=1)
    ax.text(1991.6, y_top - 1.0, "1991\nCold War end", fontsize=8.3, color=OI_SLATE, va="top")

    # Ribbon + line
    ax.fill_between(
        yr_arr,
        mu_arr - sd_arr,
        mu_arr + sd_arr,
        color=OI_BLUE,
        alpha=0.22,
        linewidth=0,
        label="±1σ bootstrap ribbon (n = 130 × 10/yr)",
        zorder=2,
    )
    ax.plot(yr_arr, mu_arr, color=OI_BLUE, linewidth=2.3, zorder=3, label=f"Cross-sectional TwoNN ({len(vcols)} fixed V-Dem indicators)")

    # Pooled autocorrelation artifact
    ax.axhline(
        pooled_dim,
        color=OI_VERMILION,
        linestyle="--",
        linewidth=1.8,
        zorder=3,
        label=f"Naive pooled panel artifact (d = {pooled_dim:.2f})",
    )
    ax.text(
        1956.0,
        pooled_dim + 0.65,
        f"Pooled panel temporal-autocorrelation artifact: d = {pooled_dim:.2f} (1D country tracks dominate k-NN)",
        fontsize=8.6,
        color=OI_VERMILION,
        fontweight="bold",
        va="bottom",
    )

    # Key year annotations (using exact computed values!)
    pts = [
        (1970, (0, 24), "center"),
        (2005, (0, -28), "center"),
        (2025, (-14, 20), "right"),
    ]
    for yr, offset, ha in pts:
        m, s = by_yr[yr]
        ax.scatter([yr], [m], color=OI_BLUE, s=62, edgecolor="white", linewidth=1.1, zorder=5)
        ax.annotate(
            f"{yr}: {m:.2f} ± {s:.2f}",
            xy=(yr, m),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=9.0,
            fontweight="bold",
            color=OI_BLACK,
            bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor=OI_BLUE, linewidth=0.9, alpha=0.95),
            arrowprops=dict(arrowstyle="-", color=OI_BLUE, linewidth=1.0),
            zorder=6,
        )

    ax.set_xlim(1954, 2027)
    ax.set_ylim(0, y_top)
    ax.set_xlabel("Year")
    ax.set_ylabel("Estimated Intrinsic Dimensionality (TwoNN)")
    fig.suptitle(
        "True Institutional Dimensionality & Post-Cold-War Compression",
        x=0.085,
        y=0.94,
        ha="left",
        fontsize=13.0,
        fontweight="bold",
    )
    fig.text(
        0.085,
        0.875,
        f"Fixed {len(vcols)} indicators (global z-score) eliminate the pooled d = {pooled_dim:.2f} autocorrelation trap (~6–8× compression from {len(vcols)}D).",
        fontsize=9.1,
        color=OI_SLATE,
        ha="left",
    )
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.30), fontsize=8.8)

    out = OUT_DIR / "fig3_twonn_compression.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size / 1024:.1f} KB)")


def fig4_kuznets_institutional_residual() -> None:
    panel = pd.read_parquet(PANEL_PATH)
    wb = pd.read_parquet(SOURCES_DIR / "worldbank.parquet")

    # Build 10-D V-Dem PCA on panel
    vcols = sorted(c for c in panel.columns if c.startswith("v2") and panel[c].notna().mean() >= 0.90)
    v_mat = panel[vcols].copy()
    v_mat = v_mat.fillna(v_mat.median())
    v_z = StandardScaler().fit_transform(v_mat.to_numpy(dtype=np.float64))
    pca10 = PCA(n_components=10, random_state=42)
    pcs = pca10.fit_transform(v_z)
    # Orient PC1 positively with regime code
    reg = panel["regime"].to_numpy(dtype=np.float64)
    ok_r = np.isfinite(reg)
    if np.corrcoef(pcs[ok_r, 0], reg[ok_r])[0, 1] < 0:
        pcs[:, 0] = -pcs[:, 0]

    pc_cols = [f"vdem_pc{i + 1}" for i in range(10)]
    p_meta = panel[["source_code", "year"]].copy().rename(columns={"source_code": "iso3"})
    for i, c in enumerate(pc_cols):
        p_meta[c] = pcs[:, i]
    p_meta = p_meta.drop_duplicates(subset=["iso3", "year"])

    wb_sub = wb[(wb["year"] >= 1990) & (wb["year"] <= 2024)].copy()
    merged = wb_sub.merge(p_meta, on=["iso3", "year"], how="inner")
    merged = merged.dropna(subset=["gdp_pcap_ppp", "gini"]).copy()
    merged = merged[merged["gdp_pcap_ppp"] > 0].reset_index(drop=True)

    gdp = merged["gdp_pcap_ppp"].to_numpy(dtype=np.float64)
    log_gdp = np.log(gdp)
    gini = merged["gini"].to_numpy(dtype=np.float64)
    pc1 = merged["vdem_pc1"].to_numpy(dtype=np.float64)
    X_pcs = merged[pc_cols].to_numpy(dtype=np.float64)

    # Full-sample quadratic Kuznets curve for panel (a)
    coeffs = np.polyfit(log_gdp, gini, deg=2)
    a, b, c = coeffs
    gini_hat = np.polyval(coeffs, log_gdp)
    ss_tot = float(np.sum((gini - gini.mean()) ** 2))
    r2_kuz = 1.0 - float(np.sum((gini - gini_hat) ** 2)) / ss_tot
    peak_gdp = float(np.exp(-b / (2.0 * a)))

    # Strict inside-fold Kuznets residual prediction (matches manifold.dynamics._cv_kuznets_residual_score)
    alphas = np.logspace(-2, 4, 25)
    y_true = np.empty(len(merged), dtype=np.float64)
    y_pred = np.empty(len(merged), dtype=np.float64)
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=42).split(X_pcs):
        cf = np.polyfit(log_gdp[tr], gini[tr], deg=2)
        res_tr = gini[tr] - np.polyval(cf, log_gdp[tr])
        res_te = gini[te] - np.polyval(cf, log_gdp[te])
        pipe = Pipeline([("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=alphas))])
        pipe.fit(X_pcs[tr], res_tr)
        y_true[te] = res_te
        y_pred[te] = pipe.predict(X_pcs[te])
    r2_res = 1.0 - float(np.sum((y_true - y_pred) ** 2)) / float(np.sum((y_true - y_true.mean()) ** 2))
    rho_res = float(spearmanr(y_true, y_pred).statistic)

    print(
        f"Kuznets summary: n={len(merged)}, a={a:.3f}, peak=${peak_gdp:,.0f}, "
        f"R2_kuz={r2_kuz:.4f}, R2_res_cv={r2_res:.4f}, rho_res={rho_res:.4f}"
    )

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.4, 5.5))
    fig.subplots_adjust(wspace=0.28, left=0.07, right=0.97, top=0.83, bottom=0.14)

    # Panel (a): GDP PPP vs Gini colored by V-Dem PC1
    sc = ax_a.scatter(
        gdp,
        gini,
        c=pc1,
        cmap="coolwarm_r",
        s=19,
        alpha=0.68,
        edgecolors="none",
        zorder=2,
    )
    cbar = fig.colorbar(sc, ax=ax_a, pad=0.02, fraction=0.045)
    cbar.set_label("V-Dem PC1 (← Autocracy  |  Democracy →)", fontsize=9.0)
    cbar.ax.tick_params(labelsize=8.5)

    x_grid = np.geomspace(gdp.min() * 0.9, gdp.max() * 1.05, 300)
    y_grid = np.polyval(coeffs, np.log(x_grid))
    ax_a.plot(x_grid, y_grid, color=OI_BLACK, linewidth=2.4, zorder=4, label=f"Quadratic Kuznets fit (R² = {r2_kuz:.3f})")
    ax_a.axvline(peak_gdp, color=OI_VERMILION, linestyle="--", linewidth=1.4, zorder=3)
    peak_y = float(np.polyval(coeffs, np.log(peak_gdp)))
    ax_a.scatter([peak_gdp], [peak_y], color=OI_VERMILION, s=68, edgecolor="white", linewidth=1.0, zorder=5)
    ax_a.annotate(
        f"Peak: ${peak_gdp:,.0f}",
        xy=(peak_gdp, peak_y),
        xytext=(peak_gdp * 1.45, 62.5),
        fontsize=9.0,
        fontweight="bold",
        color=OI_VERMILION,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=OI_VERMILION, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color=OI_VERMILION, linewidth=1.1),
    )

    ax_a.set_xscale("log")
    ax_a.set_xticks([1000, 3000, 10000, 30000, 100000])
    ax_a.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${int(x / 1000)}k"))
    ax_a.xaxis.set_minor_locator(mticker.NullLocator())
    ax_a.set_xlabel("Real GDP per Capita, PPP (log scale)")
    ax_a.set_ylabel("Gini Inequality Index")
    ax_a.set_title(f"(a) Kuznets Curve Leaves {(1 - r2_kuz) * 100:.0f}% Unexplained (n = {len(merged):,})", loc="left", pad=10)
    ax_a.legend(loc="lower left", fontsize=8.8)

    # Panel (b): Predicted vs Actual Kuznets residual from 10-D V-Dem PCA
    ax_b.scatter(
        y_true,
        y_pred,
        color=OI_BLUE,
        s=18,
        alpha=0.45,
        edgecolors="none",
        zorder=2,
    )
    lim_lo = min(float(np.percentile(y_true, 0.5)), float(np.percentile(y_pred, 0.5))) - 2.0
    lim_hi = max(float(np.percentile(y_true, 99.5)), float(np.percentile(y_pred, 99.5))) + 2.0
    ax_b.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color=OI_VERMILION, linestyle="--", linewidth=1.7, zorder=3, label="1:1 identity")
    ax_b.axhline(0, color=OI_SLATE, linestyle=":", linewidth=0.9, zorder=1)
    ax_b.axvline(0, color=OI_SLATE, linestyle=":", linewidth=0.9, zorder=1)

    ax_b.text(
        0.04,
        0.95,
        f"5-fold CV R² = {r2_res:+.3f}\nSpearman ρ = {rho_res:+.3f}\n10-D V-Dem PCA → RidgeCV\nn = {len(merged):,} (1990–2024)",
        transform=ax_b.transAxes,
        va="top",
        ha="left",
        fontsize=9.1,
        color=OI_BLACK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=OI_BLUE, linewidth=1.0, alpha=0.95),
    )
    ax_b.set_xlim(lim_lo, lim_hi)
    ax_b.set_ylim(lim_lo * 0.72, lim_hi * 0.72)
    ax_b.set_xlabel("Actual Gini − Kuznets Fit (Residual)")
    ax_b.set_ylabel("Predicted Residual (from 10-D V-Dem PCA)")
    ax_b.set_title(f"(b) Institutions Explain {r2_res * 100:.0f}% of the Residual", loc="left", pad=10)
    ax_b.legend(loc="lower right", fontsize=8.8)

    fig.suptitle(
        "Inequality Beyond Income: The Kuznets Curve and Its Institutional Residual",
        fontsize=13.5,
        fontweight="bold",
        y=0.95,
    )
    out = OUT_DIR / "fig4_kuznets_institutional_residual.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    apply_journal_style()
    fig1_kinetic_brier_ci()
    fig2_domain_first_movers()
    fig3_twonn_compression()
    fig4_kuznets_institutional_residual()
    print("All 4 figures generated successfully.")


if __name__ == "__main__":
    main()
