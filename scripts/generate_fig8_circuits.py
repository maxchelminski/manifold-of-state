"""Generate Figure 8: 16-dimension cultural atlas, sparse multi-neuron circuits & steering.

Outputs:
  docs/figures/fig8_cultural_circuits.png (300 DPI)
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
P11_PATH = ROOT / ".cache" / "results" / "cultural_circuits_phase11.json"
STEER_PATH = ROOT / ".cache" / "ica" / "cultural_circuits_steering.json"
OUT_PATH = ROOT / "docs" / "figures" / "fig8_cultural_circuits.png"

OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_TEAL = "#009E73"
OI_AMBER = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_BLACK = "#1A1A1A"
OI_SLATE = "#6C757D"

SHORT_LABELS: dict[str, str] = {
    "uai": "UAI",
    "mas": "MAS",
    "ltowvs": "LTO",
    "idv": "IDV",
    "ivr": "IVR",
    "interpersonal_trust": "Trust",
    "wellcome_vaccines_safe": "Science",
    "wvs_happy": "Happy",
    "ti_cpi": "CPI",
    "cantril_ladder": "Cantril",
    "gender_inequality": "GII",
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
            "axes.titlesize": 10.3,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#D0D7DE",
            "legend.framealpha": 0.95,
        }
    )


def _plot_panel_a(ax: plt.Axes, dims: list[dict[str, object]]) -> None:
    rows = dims  # already sorted descending by delta_r2_full
    y = np.arange(len(rows))[::-1].astype(np.float64)
    bh = 0.36
    q_v = np.array([float(r["r2_quant"]) for r in rows])  # type: ignore[arg-type]
    qi_v = np.array([float(r["r2_quant_plus_ica_full"]) for r in rows])  # type: ignore[arg-type]
    qt_v = np.array([float(r["r2_quant_plus_tfidf"]) for r in rows])  # type: ignore[arg-type]

    ax.barh(y - bh / 2, q_v, height=bh, color=OI_SLATE, alpha=0.76, label="Quant only (15 vars)")
    ax.barh(y + bh / 2, qi_v, height=bh, color=OI_BLUE, alpha=0.92, label="Quant + ICA (3,477 yd)")
    ax.scatter(
        qt_v,
        y + bh / 2,
        marker="D",
        s=24,
        facecolor="white",
        edgecolor=OI_VERMILION,
        linewidth=1.15,
        zorder=5,
        label="Quant + TF-IDF",
    )
    for yi, r, qv, qiv, qtv in zip(y, rows, q_v, qi_v, qt_v):
        lo = float(r["ci_low"])  # type: ignore[arg-type]
        dr = float(r["delta_r2_full"])  # type: ignore[arg-type]
        sig = " *" if lo > 0 else ""
        x_txt = max(qv, qiv, qtv, 0.0) + 0.018
        ax.text(
            x_txt,
            yi + 0.04,
            f"{dr:+.2f}{sig}",
            va="center",
            ha="left",
            fontsize=7.4,
            fontweight="bold" if lo > 0 else "normal",
            color=OI_BLUE if lo > 0 else OI_SLATE,
        )

    labels = [f"{r['label']} (n={r['n_countries']})" for r in rows]
    ax.axvline(0.0, color="#222222", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.6)
    ax.set_xlim(-0.80, 1.07)
    ax.set_xlabel("Out-of-Fold R² (1 row/country, year-demeaned)")
    n_sig = sum(float(r["ci_low"]) > 0.0 for r in rows)
    ax.set_title(f"(a) 16-Dimension Cultural Atlas (* 95% CI > 0: {n_sig}/{len(rows)})", loc="left", pad=8)
    ax.legend(loc="lower left", fontsize=7.4)


def _plot_panel_b_top(ax: plt.Axes, dims: list[dict[str, object]]) -> None:
    by_name = {str(r["dimension"]): r for r in dims}
    xs = np.arange(6)
    x_labels = ["K=1", "K=5", "K=15", "K=30", "K=50", "All\n(3,477)"]
    specs = [
        ("uai", "UAI", OI_BLUE, "o", "-"),
        ("idv", "IDV", OI_TEAL, "s", "--"),
        ("ltowvs", "LTO", OI_AMBER, "^", "-."),
        ("interpersonal_trust", "WVS Trust", OI_VERMILION, "D", "-"),
        ("ivr", "IVR", OI_PURPLE, "v", ":"),
        ("wellcome_vaccines_safe", "Science Trust", OI_BLACK, "P", "-"),
    ]
    for key, lbl, col, mk, ls in specs:
        r = by_name[key]
        rk = r["r2_resid_by_k"]  # type: ignore[index]
        ys = [
            float(rk["1"]),  # type: ignore[index]
            float(rk["5"]),  # type: ignore[index]
            float(rk["15"]),  # type: ignore[index]
            float(rk["30"]),  # type: ignore[index]
            float(rk["50"]),  # type: ignore[index]
            float(r["r2_ica_on_resid_full"]),  # type: ignore[arg-type]
        ]
        ax.plot(xs, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=1.6, markersize=5.0)
    ax.axhline(0.0, color="#222222", linewidth=0.85)
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels, fontsize=8.0)
    ax.set_ylim(-0.32, 0.50)
    ax.set_ylabel("OOF R² on Quant Residual")
    ax.set_title("(b) Neuron Sets (K=15–50) Unlock Culture vs. K=1", loc="left", pad=8)
    ax.legend(loc="lower right", ncol=2, fontsize=7.2)


def _plot_panel_b_bot(ax: plt.Axes, steer_rows: list[dict[str, object]]) -> None:
    y = np.arange(len(steer_rows))[::-1].astype(np.float64)
    bh = 0.35
    k1 = np.array([float(r["steer_k1"]["kl_ratio"]) for r in steer_rows])  # type: ignore[index]
    k15 = np.array([float(r["steer_k15"]["kl_ratio"]) for r in steer_rows])  # type: ignore[index]
    ax.barh(y - bh / 2, k1, height=bh, color=OI_SLATE, alpha=0.80, label="Single neuron (K=1)")
    ax.barh(y + bh / 2, k15, height=bh, color=OI_VERMILION, alpha=0.90, label="Weighted set (K=15)")
    ax.axvline(1.0, color=OI_BLACK, linestyle="--", linewidth=0.9, label="Random null (1.0×)")
    for yi, v15 in zip(y, k15):
        ax.text(v15 + 0.04, yi + bh / 2, f"{v15:.2f}×", va="center", ha="left", fontsize=7.2)
    labels = [SHORT_LABELS.get(str(r["dimension"]), str(r["dimension"])) for r in steer_rows]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.9)
    ax.set_xlim(0.0, 2.22)
    ax.set_xlabel("Steering KL Ratio (Real / Matched Random Null)")
    ax.set_title("(c) K=15 vs. K=1: 7/8 Win (p=0.035, 1-sided)", loc="left", pad=8)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.24),
        ncol=3,
        fontsize=6.8,
        columnspacing=0.7,
        handletextpad=0.35,
    )


def _plot_panel_c(ax: plt.Axes, overlap: dict[str, object]) -> None:
    dims = [str(d) for d in overlap["dimensions"]]  # type: ignore[union-attr]
    slabels = [SHORT_LABELS.get(d, d) for d in dims]
    corr = np.asarray(overlap["circuit_score_corr"], dtype=np.float64)
    im = ax.imshow(corr, vmin=-0.8, vmax=0.8, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(np.arange(len(dims)))
    ax.set_xticklabels(slabels, rotation=40, ha="right", fontsize=7.8)
    ax.set_yticks(np.arange(len(dims)))
    ax.set_yticklabels(slabels, fontsize=7.8)
    ax.set_title("(d) Circuit Score Correlation\n(Top-25 Jaccard mean = 0.008)", loc="left", pad=8)
    cbar = plt.colorbar(im, ax=ax, fraction=0.048, pad=0.03)
    cbar.set_label("Pearson r", fontsize=8.0)
    ax.grid(False)
    for i in range(len(dims)):
        for j in range(len(dims)):
            if i != j and abs(corr[i, j]) >= 0.44:
                ax.text(
                    j,
                    i,
                    f"{corr[i, j]:+.2f}",
                    ha="center",
                    va="center",
                    fontsize=5.4,
                    color="white" if abs(corr[i, j]) > 0.55 else OI_BLACK,
                    fontweight="bold",
                )


def main() -> None:
    apply_style()
    p11 = json.loads(P11_PATH.read_text(encoding="utf-8"))
    steer = json.loads(STEER_PATH.read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(15.4, 8.6))
    gs = gridspec.GridSpec(2, 3, width_ratios=[1.25, 1.05, 1.02], wspace=0.33, hspace=0.40)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_bt = fig.add_subplot(gs[0, 1])
    ax_bb = fig.add_subplot(gs[1, 1])
    ax_c = fig.add_subplot(gs[:, 2])

    _plot_panel_a(ax_a, p11["dimensions"])
    _plot_panel_b_top(ax_bt, p11["dimensions"])
    _plot_panel_b_bot(ax_bb, steer["circuits"])
    _plot_panel_c(ax_c, p11["overlap"])

    fig.suptitle(
        "Multi-Neuron Cultural Circuits Across a 16-Dimension Social-Formation Atlas (Qwen3.5-9B ICA Lens)",
        fontsize=13.0,
        fontweight="bold",
        y=0.97,
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
