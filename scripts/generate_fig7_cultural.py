"""Generate Figure 7: Orthogonal cultural recovery, lead-lag asymmetry, and historical cases.

Outputs:
  docs/figures/fig7_orthogonal_cultural_manifold.png (300 DPI)

Usage:
  .venv\\Scripts\\python.exe scripts/generate_fig7_cultural.py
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
DATA_PATH = ROOT / ".cache" / "results" / "cultural_manifold.json"
OUT_PATH = ROOT / "docs" / "figures" / "fig7_orthogonal_cultural_manifold.png"

# Colorblind-safe Okabe-Ito palette (matching fig1-fig6)
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_TEAL = "#009E73"
OI_AMBER = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_BLACK = "#1A1A1A"
OI_SLATE = "#6C757D"
OI_LIGHT = "#D9DEE3"

DIM_LABELS: dict[str, str] = {
    "mas": "Competition / MAS\n(UNGD, n=66)",
    "uai": "Uncertainty Avoid. / UAI\n(UNGD, n=66)",
    "ltowvs": "Long-Term Orient. / LTO\n(UNGD, n=88)",
    "ivr": "Indulgence / IVR\n(UNGD, n=88)",
    "idv": "Individualism / IDV\n(UNGD, n=66)",
    "interpersonal_trust": "Social Trust / WVS\n(UNGD, n=290)",
    "pdi": "Power Distance / PDI\n(UNGD, n=66)",
    "cantril_ladder": "Life Eval. / Cantril\n(UNGD, n=886)",
}

CASE_META: tuple[tuple[str, str, int, str], ...] = (
    ("IRN", "Iran (1979 Revolution)", 1979, "1979"),
    ("VEN", "Venezuela (1999 Chávez)", 1999, "1999"),
    ("TUR", "Turkey (2013–17 Shift)", 2013, "2013"),
    ("RUS", "USSR / Russia (1991 Collapse)", 1991, "1991"),
)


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
            "grid.alpha": 0.45,
            "grid.color": "#B8C0C8",
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#D0D7DE",
            "legend.framealpha": 0.94,
        }
    )


def _zscore(vals: list[float | None]) -> np.ndarray:
    arr = np.array([np.nan if v is None else float(v) for v in vals], dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if len(fin) < 3 or float(np.std(fin)) < 1e-12:
        return np.zeros_like(arr)
    return (arr - float(np.mean(fin))) / float(np.std(fin))


def _plot_panel_a(ax: plt.Axes, recovery: list[dict[str, object]]) -> None:
    ungd_rows = {
        str(r["dimension"]): r for r in recovery if str(r["corpus"]) == "ungd"
    }
    cb_idv = next(
        (r for r in recovery if r["corpus"] == "central_bank" and r["dimension"] == "idv"),
        None,
    )
    order = [
        "mas",
        "uai",
        "ltowvs",
        "ivr",
        "idv",
        "interpersonal_trust",
        "pdi",
        "cantril_ladder",
    ]
    rows = [ungd_rows[k] for k in order if k in ungd_rows]
    labels = [DIM_LABELS[str(r["dimension"])] for r in rows]
    if cb_idv is not None:
        rows.append(cb_idv)
        labels.append("Individualism / IDV\n(Central Bank, n=22)")

    y = np.arange(len(rows))[::-1].astype(np.float64)
    bh = 0.34
    q_vals = np.array([float(r["r2_quant"]) for r in rows])  # type: ignore[arg-type]
    qi_vals = np.array([float(r["r2_quant_plus_ica"]) for r in rows])  # type: ignore[arg-type]
    qt_vals = np.array([float(r["r2_quant_plus_tfidf"]) for r in rows])  # type: ignore[arg-type]

    ax.barh(y - bh / 2, q_vals, height=bh, color=OI_SLATE, alpha=0.80, label="Quant only (15 V-Dem + WB)")
    ax.barh(y + bh / 2, qi_vals, height=bh, color=OI_BLUE, alpha=0.92, label="Quant + Qwen3.5 ICA Lens")
    ax.scatter(
        qt_vals,
        y + bh / 2,
        marker="D",
        s=34,
        facecolor="white",
        edgecolor=OI_VERMILION,
        linewidth=1.35,
        zorder=5,
        label="Quant + TF-IDF baseline",
    )

    for yi, r, q_v, qi_v, qt_v in zip(y, rows, q_vals, qi_vals, qt_vals):
        lo = float(r["ci_low"])  # type: ignore[arg-type]
        delta = float(r["delta_r2_ica_over_quant"])  # type: ignore[arg-type]
        sig = " *" if lo > 0 else ""
        x_txt = max(q_v, qi_v, qt_v) + 0.024
        ax.text(
            x_txt,
            yi + 0.06,
            f"ΔR²={delta:+.2f}{sig}",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold" if lo > 0 else "normal",
            color=OI_BLUE if lo > 0 else OI_SLATE,
        )

    if cb_idv is not None:
        ax.axhline(0.5, color="#8A94A0", linestyle=":", linewidth=1.0)
    ax.axvline(0.0, color="#333333", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.3)
    ax.set_xlim(-0.08, 0.96)
    ax.set_xlabel("Out-of-Fold R² (1 row/country Hofstede; GroupKFold for WVS/Gallup)")
    ax.set_title("(a) Cultural Values Beyond GDP & V-Dem  (* 95% CI > 0)", loc="left", pad=8)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, -0.16),
        ncol=3,
        fontsize=7.3,
        columnspacing=0.9,
        handletextpad=0.4,
    )


def _plot_panel_b(ax: plt.Axes, lead_lag: list[dict[str, object]]) -> None:
    def fetch(series: str, direction: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sub = sorted(
            [e for e in lead_lag if e["series"] == series and e["direction"] == direction],
            key=lambda e: int(e["horizon"]),  # type: ignore[arg-type]
        )
        ks = np.array([float(e["horizon"]) for e in sub])  # type: ignore[arg-type]
        bs = np.array([float(e["beta_std"]) for e in sub])  # type: ignore[arg-type]
        los = np.array([float(e["ci_low"]) for e in sub])  # type: ignore[arg-type]
        his = np.array([float(e["ci_high"]) for e in sub])  # type: ignore[arg-type]
        return ks, bs, bs - los, his - bs

    specs = [
        ("rhet_690", "inst_to_culture", "Institutions → IC #690 (conspiratorial)", OI_VERMILION, "o", "-", -0.14),
        ("rhet_comp", "inst_to_culture", "Institutions → Rhet. composite", OI_AMBER, "s", "--", -0.05),
        ("orth_pc2", "inst_to_culture", "Institutions → Orth. Culture PC2", OI_PURPLE, "^", "-.", 0.04),
        ("rhet_comp", "culture_to_inst", "Rhet. composite → Institutions", OI_BLUE, "D", "-", 0.13),
        ("orth_pc1", "culture_to_inst", "Orth. Culture PC1 → Institutions", OI_TEAL, "v", ":", 0.21),
    ]
    for s, d, lbl, col, mk, ls, off in specs:
        ks, bs, el, eh = fetch(s, d)
        ax.errorbar(
            ks + off,
            bs,
            yerr=[el, eh],
            label=lbl,
            color=col,
            marker=mk,
            linestyle=ls,
            linewidth=1.55,
            markersize=5.4,
            capsize=2.6,
            alpha=0.95,
        )

    ax.axhline(0.0, color="#222222", linewidth=0.95)
    ax.set_xticks([1, 2, 3, 5])
    ax.set_xticklabels(["1 yr", "2 yr", "3 yr", "5 yr"])
    ax.set_ylim(-0.11, 0.055)
    ax.set_xlabel("Forecast Horizon k (Two-Way FE, Country-Clustered 95% CI)")
    ax.set_ylabel("Standardized β")
    ax.set_title("(b) Bidirectional Lead–Lag: Institutions Precede UN Rhetoric", loc="left", pad=8)
    ax.legend(loc="lower left", fontsize=7.6)
    ax.text(
        0.98,
        0.96,
        "Base → Diplomatic Rhetoric:\np < 0.001 at k=3, 5 yr\n(Reverse null on rhetoric)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=OI_VERMILION, linewidth=0.85),
    )


def _plot_case_grid(
    fig: plt.Figure,
    sub_gs: gridspec.GridSpecFromSubplotSpec,
    cases: dict[str, list[dict[str, object]]],
) -> None:
    for idx, (iso, title, event_yr, event_lbl) in enumerate(CASE_META):
        ax = fig.add_subplot(sub_gs[idx // 2, idx % 2])
        rows = cases.get(iso, [])
        yrs = np.array([int(r["year"]) for r in rows])  # type: ignore[arg-type]
        v_z = _zscore([r["vdem_pc1"] for r in rows])  # type: ignore[arg-type]
        r_z = _zscore([r["ica_0690"] for r in rows])  # type: ignore[arg-type]
        ax.plot(yrs, v_z, color=OI_BLUE, linewidth=1.7, label="V-Dem PC1 (z)")
        ax.plot(yrs, r_z, color=OI_VERMILION, linewidth=1.55, linestyle="-", alpha=0.90, label="IC #690 (z)")
        ax.axvline(event_yr, color=OI_BLACK, linestyle="--", linewidth=0.95, alpha=0.75)
        ax.text(
            event_yr + 0.5,
            0.94,
            event_lbl,
            transform=ax.get_xaxis_transform(),
            fontsize=7.8,
            fontweight="bold",
            color=OI_BLACK,
            va="top",
        )
        ax.axhline(0.0, color="#9AA4AE", linewidth=0.6, alpha=0.6)
        ax.set_title(title, loc="left", fontsize=9.5, pad=4)
        ax.set_xlim(1970, 2018)
        ax.set_ylim(-2.7, 3.70)
        if idx % 2 == 0:
            ax.set_ylabel("Within-country z")
        if idx == 0:
            ax.legend(loc="lower right", fontsize=7.2, ncol=2)


def main() -> None:
    apply_style()
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(15.0, 10.1))
    outer = gridspec.GridSpec(
        2, 2, height_ratios=[1.15, 0.96], width_ratios=[1.12, 1.0], hspace=0.56, wspace=0.25
    )
    ax_a = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[0, 1])
    _plot_panel_a(ax_a, data["cultural_recovery"])
    _plot_panel_b(ax_b, data["lead_lag"])

    sub_gs = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=outer[1, :], hspace=0.42, wspace=0.16
    )
    _plot_case_grid(fig, sub_gs, data["case_studies"])
    fig.text(
        0.5,
        0.426,
        "(c) Particular Historical Turning Points: Institutions (V-Dem PC1) vs. Rhetorical Posture (IC #690, 1970–2017)",
        ha="center",
        va="center",
        fontsize=10.6,
        fontweight="bold",
        color=OI_BLACK,
    )
    fig.suptitle(
        "Quantifying Unmeasured Cultural Values & Historical Dynamics with Qwen3.5-9B ICA Lens",
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
