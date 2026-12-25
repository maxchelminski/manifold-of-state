"""Generate Figure 9: The 2019-21 to 2025 Post-GenAI Phase Transition & Pre-AI ICA Prediction.

Outputs:
  docs/figures/fig9_ai_attitudes_manifold.png (300 DPI)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P13B_PATH = ROOT / ".cache" / "results" / "ai_attitudes_2025_2026.json"
OUT_PATH = ROOT / "docs" / "figures" / "fig9_ai_attitudes_manifold.png"

OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_TEAL = "#009E73"
OI_SLATE = "#6C757D"
OI_BLACK = "#1A1A1A"

VAR_LABELS: dict[str, str] = {
    "idv": "Individualism (IDV)",
    "vdem_pc1": "Democracy (V-Dem)",
    "ti_cpi": "Integrity (CPI)",
    "pdi": "Power Distance (PDI)",
    "log_gdp_pcap": "log GDP / capita",
    "life_expectancy": "Life Expectancy",
    "interpersonal_trust": "WVS Social Trust",
    "ivr": "Indulgence (IVR)",
    "uai": "Uncert. Avoid. (UAI)",
    "ltowvs": "Long-Term (LTO)",
    "wellcome_vaccines_safe": "Vaccine Trust",
}

OFFSETS: dict[str, tuple[float, float, str]] = {
    "CHN": (6, 2, "left"),
    "KOR": (6, 4, "left"),
    "THA": (6, 3, "left"),
    "MYS": (6, -5, "left"),
    "IDN": (6, -3, "left"),
    "PER": (6, 3, "left"),
    "MEX": (6, -4, "left"),
    "IND": (6, -4, "left"),
    "BRA": (-6, -4, "right"),
    "USA": (-6, -4, "right"),
    "GBR": (-6, 5, "right"),
    "CAN": (-6, -4, "right"),
    "AUS": (-6, 2, "right"),
    "NZL": (-6, -6, "right"),
    "FRA": (6, -3, "left"),
    "DEU": (6, 4, "left"),
    "NLD": (6, 3, "left"),
}


def apply_style() -> None:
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
            "grid.linewidth": 0.55,
            "grid.alpha": 0.42,
            "grid.color": "#B8C0C8",
            "font.family": "DejaVu Sans",
            "font.size": 8.9,
            "axes.titlesize": 10.1,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#D0D7DE",
            "legend.framealpha": 0.95,
        }
    )


def _plot_panel_a(ax: plt.Axes, rows: list[dict[str, object]]) -> None:
    x = np.array([float(r["vdem_pc1"]) for r in rows])  # type: ignore[arg-type]
    y = np.array([float(r["ai_net_excited_2025"]) for r in rows])  # type: ignore[arg-type]
    c = np.array([float(r["log_gdp_pcap"]) for r in rows])  # type: ignore[arg-type]
    sc = ax.scatter(x, y, c=c, cmap="viridis", s=58, alpha=0.90, edgecolors="white", linewidths=0.6)
    cbar = plt.colorbar(sc, ax=ax, pad=0.02, fraction=0.046)
    cbar.set_label("log GDP / capita (PPP)", fontsize=8.0)

    # Trend line
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min() - 0.3, x.max() + 0.3, 50)
    ax.plot(xs, slope * xs + intercept, color=OI_VERMILION, linestyle="--", linewidth=1.35, alpha=0.8)

    for r in rows:
        iso = str(r["iso3"])
        if iso in OFFSETS:
            dx, dy, ha = OFFSETS[iso]
            ax.annotate(
                iso,
                xy=(float(r["vdem_pc1"]), float(r["ai_net_excited_2025"])),  # type: ignore[arg-type]
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.3,
                fontweight="bold",
                ha=ha,
                color=OI_BLACK,
            )

    ax.axhline(0.0, color="#222222", linestyle=":", linewidth=0.9)
    ax.text(
        0.97,
        0.96,
        "2025: ρ = −0.753 (p < 0.0001)\n2019–21: ρ = +0.296 (n=30)\nPre→Post r = +0.259",
        transform=ax.transAxes,
        fontsize=7.3,
        va="top",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor=OI_VERMILION, linewidth=0.85),
    )
    ax.set_xlabel("Democratic Quality (V-Dem PC1)")
    ax.set_ylabel("2025 AI Net Sentiment (% Excited − % Nervous)")
    ax.set_ylim(-48, 58)
    ax.set_title("(a) 2025 Core–Periphery Divide (Stanford AI Index)", loc="left", pad=8)


def _plot_panel_b(ax: plt.Axes, corrs: list[dict[str, object]]) -> None:
    order = [
        "interpersonal_trust",
        "idv",
        "vdem_pc1",
        "ti_cpi",
        "log_gdp_pcap",
        "life_expectancy",
        "pdi",
        "uai",
        "ivr",
        "ltowvs",
        "wellcome_vaccines_safe",
    ]
    by_v = {str(r["variable"]): r for r in corrs}
    rows = [by_v[k] for k in order if k in by_v]
    y = np.arange(len(rows))[::-1].astype(np.float64)
    bh = 0.35
    r_pre = np.array([float(r["rho_2019_2021"]) for r in rows])  # type: ignore[arg-type]
    r_25 = np.array([float(r["rho_2025_net"]) for r in rows])  # type: ignore[arg-type]

    ax.barh(y + bh / 2, r_pre, height=bh, color=OI_SLATE, alpha=0.82, label="2019–21 (WRP pre-ChatGPT)")
    ax.barh(y - bh / 2, r_25, height=bh, color=OI_VERMILION, alpha=0.90, label="2025 (Ipsos / Stanford 2026)")
    ax.axvline(0.0, color="#222222", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([VAR_LABELS.get(str(r["variable"]), str(r["variable"])) for r in rows], fontsize=7.8)
    ax.set_xlim(-0.96, 0.96)
    ax.set_xlabel("Spearman ρ (Exact Matched n=29–30 Countries)")
    ax.set_title("(b) Total Correlate Reversal After GenAI", loc="left", pad=8)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.15),
        ncol=2,
        fontsize=7.3,
    )


def _plot_panel_c(ax: plt.Axes, ica_rows: list[dict[str, object]]) -> None:
    label_map = {
        "ai_nervous_2025": "AI Nervous %\n(2025)",
        "ai_net_excited_2025": "AI Net\nExc. − Nerv. (2025)",
        "ai_excited_2025": "AI Excited %\n(2025)",
        "delta_ai_shift_z": "Post-GenAI Shift\n(z₂₀₂₅ − z₂₀₁₉₋₂₁)",
    }
    order = ["ai_nervous_2025", "ai_net_excited_2025", "ai_excited_2025", "delta_ai_shift_z"]
    by_d = {str(r["dimension"]): r for r in ica_rows}
    rows = [by_d[k] for k in order if k in by_d]
    y = np.arange(len(rows))[::-1].astype(np.float64)
    bh = 0.34
    q_v = np.array([float(r["r2_quant"]) for r in rows])  # type: ignore[arg-type]
    qi_v = np.array([float(r["r2_quant_plus_ica_full"]) for r in rows])  # type: ignore[arg-type]

    ax.barh(y - bh / 2, q_v, height=bh, color=OI_SLATE, alpha=0.80, label="Quant only (15 vars)")
    ax.barh(y + bh / 2, qi_v, height=bh, color=OI_BLUE, alpha=0.92, label="Quant + Pre-AI ICA")
    for yi, r, qv, qiv in zip(y, rows, q_v, qi_v):
        lo = float(r["ci_low"])  # type: ignore[arg-type]
        dr = float(r["delta_r2_full"])  # type: ignore[arg-type]
        sig = " *" if lo > 0 else ""
        x_txt = max(qv, qiv, 0.0) + 0.02
        ax.text(
            x_txt,
            yi + 0.06,
            f"ΔR²={dr:+.2f}{sig}",
            va="center",
            ha="left",
            fontsize=7.6,
            fontweight="bold" if lo > 0 else "normal",
            color=OI_BLUE if lo > 0 else OI_SLATE,
        )
    ax.axvline(0.0, color="#222222", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([label_map.get(str(r["dimension"]), str(r["dimension"])) for r in rows], fontsize=8.0)
    ax.set_xlim(-0.18, 1.05)
    ax.set_xlabel("Out-of-Fold R² (1 row/country, n=30)")
    ax.set_title("(c) Pre-AI (1970–2017) ICA Predicts 2025 AI Mood", loc="left", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=2, fontsize=7.4)
    ax.text(
        0.97,
        0.95,
        "* 95% bootstrap CI > 0\n(8 yrs before survey!)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=OI_BLUE, linewidth=0.8),
    )


def main() -> None:
    apply_style()
    data = json.loads(P13B_PATH.read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(16.4, 5.9))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.16, 1.04, 1.00], wspace=0.72)
    _plot_panel_a(fig.add_subplot(gs[0]), data["matched_countries"])
    _plot_panel_b(fig.add_subplot(gs[1]), data["transition_correlations"])
    _plot_panel_c(fig.add_subplot(gs[2]), data["pre_ai_ica_predicts_2025"])
    fig.suptitle(
        "The Post-GenAI Phase Transition (2019–2021 → 2025): Total Reversal & Pre-AI ICA Prediction",
        fontsize=12.8,
        fontweight="bold",
        y=1.01,
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight", pad_inches=0.20)
    plt.close(fig)
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
