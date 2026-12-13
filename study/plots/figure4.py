"""Ranking agreement and regret of screening one candidate."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from ..analyse import label
from ..metrics import MAIN


def draw(out):
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": 6.5,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
        }
    )
    ORDER = [
        "COFs",
        "FreeSolv",
        "Polarizability",
        "HOPV15",
        "Matbench-gap",
        "ExptGap-PBE",
        "Elastic-CHGNet",
        "Elastic-SevenNet",
        "Elastic-MatterSim",
    ]
    REGIME_A, REGIME_B = "#9fb8ad", "#5b6770"
    PALETTE = {
        "COFs": "#e69f00",
        "FreeSolv": "#009e73",
        "Polarizability": "#56b4e9",
        "HOPV15": "#d55e00",
        "Matbench-gap": "#8a6d00",
        "ExptGap-PBE": "#6e6e6e",
        "Elastic-CHGNet": "#f0a6d2",
        "Elastic-SevenNet": "#c9559e",
        "Elastic-MatterSim": "#7d1f5f",
    }
    STYLE = {
        "COFs": "-",
        "FreeSolv": (0, (4, 2)),
        "Polarizability": (0, (5, 1.5, 1, 1.5)),
        "HOPV15": "-",
        "Matbench-gap": (0, (1, 1.2)),
        "ExptGap-PBE": (0, (2, 1.5)),
        "Elastic-CHGNet": (0, (4, 2)),
        "Elastic-SevenNet": (0, (4, 2)),
        "Elastic-MatterSim": (0, (4, 2)),
    }
    TITLE_SIZE, LABEL_SIZE, TICK_SIZE, LEGEND_SIZE, NOTE_SIZE = 7.5, 7, 6.5, 6.2, 5.6
    LETTER_PT = 9.1  # prints at 8 pt after the 0.88 scaling to 0.92 x \textwidth
    SCREENING_TOL = 0.3

    def panel_letter(ax, letter, x, y, size):
        ax.text(
            x,
            y,
            letter,
            transform=ax.transAxes,
            fontsize=size,
            fontweight="bold",
            fontfamily="sans-serif",
            ha="left",
            va="bottom",
        )

    summary = pd.read_csv(out / "table_01.csv").set_index("pool")
    curve = pd.read_csv(out / "shortlists.csv")
    data = []
    for p in MAIN:
        part = curve[curve.pool == p]
        data.append(
            dict(
                benchmark=label(p),
                n=summary.loc[p, "count"],
                k=part.k.tolist(),
                overlap=part.overlap.tolist(),
                screening_regret=summary.loc[p, "screening_regret"],
            )
        )
    assert len(data) == 9 and set(d["benchmark"] for d in data) == set(ORDER)
    by_name = {d["benchmark"]: d for d in data}
    curves = {b: np.array(by_name[b]["overlap"]) for b in ORDER}
    k_fractions = np.linspace(0.005, 0.30, 60)
    assert all([max(1, int(f * d["n"])) for f in k_fractions] == d["k"] for d in data)
    met = pd.DataFrame(data)
    met["top1_hit"] = (met.screening_regret == 0).astype(int)
    assert met.top1_hit.sum() == 0
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.0), gridspec_kw={"width_ratios": [1.15, 1]})
    ax_curve, ax_bar = axes
    for bench in ORDER:
        n = by_name[bench]["n"]
        ax_curve.plot(
            k_fractions * 100,
            curves[bench],
            color=PALETTE[bench],
            lw=1.1,
            ls=STYLE[bench],
            label=f"{bench} (n={n:,})",
        )
    ax_curve.plot(
        k_fractions * 100,
        k_fractions,
        color="black",
        ls=(0, (1, 3)),
        alpha=0.6,
        lw=0.8,
        label="Random (E[overlap]=k/n)",
    )
    ax_curve.set_xlabel("Top-k fraction (%)", fontsize=LABEL_SIZE, labelpad=2)
    ax_curve.set_ylabel("Overlap (|LF top-k ∩ HF top-k|)/k", fontsize=LABEL_SIZE, labelpad=2)
    ax_curve.set_title("Fidelity ranking alignment", fontsize=TITLE_SIZE, pad=6)
    panel_letter(ax_curve, "a", x=-0.12, y=1.02, size=LETTER_PT)
    ax_curve.set_xlim(0.5, 30)
    ax_curve.set_ylim(0, 1.05)
    ax_curve.grid(True, alpha=0.3, lw=0.4)
    ax_curve.set_axisbelow(True)
    ax_curve.tick_params(axis="both", labelsize=TICK_SIZE, pad=1.5)
    for sp in ("top", "right"):
        ax_curve.spines[sp].set_visible(False)
    # Preserve the legend below the two axes.
    fig.legend(
        *ax_curve.get_legend_handles_labels(),
        fontsize=LEGEND_SIZE,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        frameon=True,
        edgecolor="gray",
        ncol=4,
        columnspacing=1.2,
        handlelength=2.4,
        labelspacing=0.45,
        borderpad=0.6,
    )

    sr_full = met.set_index("benchmark")["screening_regret"]
    regime_a = [b for b in ORDER if sr_full[b] <= SCREENING_TOL]
    regime_b = [b for b in ORDER if sr_full[b] > SCREENING_TOL]
    order = sorted(regime_a, key=lambda b: float(sr_full[b])) + sorted(
        regime_b, key=lambda b: float(sr_full[b])
    )
    sr = sr_full.loc[order]
    top1 = met.set_index("benchmark").loc[order, "top1_hit"]
    colors = [REGIME_A if b in regime_a else REGIME_B for b in order]
    y_pos = np.arange(len(order))
    xmax = float(np.abs(sr.values).max())
    # Same symmetric logarithmic axis, linear below 0.1.
    ax_bar.set_xscale("symlog", linthresh=0.1, linscale=0.5)
    ax_bar.barh(y_pos, sr.values, color=colors, edgecolor="none", height=0.7, alpha=0.9)
    ax_bar.axvline(SCREENING_TOL, color="0.35", ls=(0, (4, 3)), lw=0.8, zorder=0)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([b for b in order], fontsize=TICK_SIZE)
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel(
        r"Screening regret $f_\mathrm{HF}[\arg\min f_\mathrm{LF}] - f^*_\mathrm{HF}$ (HF units)",
        fontsize=LABEL_SIZE,
        labelpad=2,
    )
    ax_bar.set_title("LF-only screening regret", fontsize=TITLE_SIZE, pad=6)
    panel_letter(ax_bar, "b", x=-0.30, y=1.02, size=LETTER_PT)
    ax_bar.grid(axis="x", alpha=0.3, lw=0.4)
    ax_bar.set_axisbelow(True)
    ax_bar.tick_params(axis="both", labelsize=TICK_SIZE, pad=1.5)
    ax_bar.tick_params(axis="y", length=0)
    for sp in ("top", "right"):
        ax_bar.spines[sp].set_visible(False)
    for i, (b, val) in enumerate(zip(order, sr.values)):
        marker = ("✓ top-1 hit" if int(top1[b]) == 1 else "✗ top-1 miss") + f"  ({val:.3g})"
        ax_bar.text(
            val * 1.25 + 0.02,
            i,
            marker,
            va="center",
            fontsize=NOTE_SIZE,
            color="#333",
            bbox=dict(fc="white", ec="none", pad=0.15) if i == 0 else None,
        )
    ax_bar.set_xlim(0, xmax * 30)
    ax_bar.set_xticks([0, 0.1, 1, 10, 100, 1000])
    ax_bar.set_xticklabels(["0", "0.1", "1", "10", "100", "1000"], fontsize=TICK_SIZE)
    handles = [
        Patch(facecolor=REGIME_A, label="Regime A (regret ≤ 0.3)"),
        Patch(facecolor=REGIME_B, label="Regime B (regret > 0.3)"),
    ]
    ax_bar.legend(
        handles=handles,
        fontsize=LEGEND_SIZE,
        loc="upper right",
        bbox_to_anchor=(1.058, 1),
        frameon=True,
        edgecolor="gray",
        borderpad=0.5,
        handlelength=1.65,
    )
    plt.tight_layout(w_pad=2.0, rect=(0, 0.163, 1, 1))
    fig.savefig(out / "figure4.pdf", bbox_inches="tight")
    plt.close(fig)
