"""Mean nAUC profiles for four surrogates, with unbinned Spearman correlations."""

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from discovery_style import MARKERS, MF, NAMES, SF, key, line_style
from matplotlib.ticker import FormatStrFormatter
from scipy.stats import spearmanr

D = Path(sys.argv[1])
PANELS = (
    ("a", "Agreement near the optimum", "top10", "Top-10 overlap"),
    ("b", "Global agreement", "r2", r"Global LF–HF $R^2$"),
)


def draw():
    scores = pd.read_csv(D / "grid_nauc_scores.csv", float_precision="round_trip")
    # These two strategies have no LF input. The ten paired searches
    # per strategy share their HF pool and initial pairs with every ranking.
    control = pd.read_csv(D / "grid_single_fidelity.csv", float_precision="round_trip")
    assert control.seed.tolist() == list(range(42, 52))
    assert np.isfinite(control[[NAMES[m] for m in SF]].to_numpy()).all()
    levels = {m: control[NAMES[m]].mean() for m in SF}
    assert len(scores) == 126 and scores.cell_id.is_unique
    assert np.isfinite(scores[["top10", "r2", *MF]].to_numpy()).all()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.55,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.2,
            "ytick.major.size": 2.2,
        }
    )
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.2, 3.44))
    fig.subplots_adjust(left=0.073, right=0.983, top=0.895, bottom=0.369, wspace=0.135)
    for ax, (letter, title, x, xlabel) in zip(axes, PANELS):
        # Only the curves use binned means. The statistics use the 126 ranking means.
        corr = {m: spearmanr(scores[m], scores[x]).statistic for m in MF}
        level = np.rint(scores[x] * 10).astype(int)
        for j, model in enumerate(MF):
            q = scores[model].groupby(level).mean()
            value = f"{corr[model]:+.2f}".replace("-", "−")
            ax.plot(
                q.index / 10,
                q.values,
                **line_style(model),
                marker=MARKERS[model],
                ms=3.6 if model == "NN-base" else 3.35,
                mec="white",
                mew=0.36,
                zorder=6 - j,
                label=rf"{model}  ($r_s$ = {value})",
            )
        for model in SF:
            ax.axhline(levels[model], zorder=2, **line_style(model))
        ax.set_xlim(-0.025, 1.025)
        ax.set_ylim(0, 0.70)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_yticks(np.linspace(0, 0.70, 8))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.set_xlabel(xlabel, fontsize=7.9, labelpad=3)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.4, color="#d9dfe5")
        ax.tick_params(labelsize=7, pad=2.3)
        ax.text(
            -0.009,
            1.079,
            letter,
            transform=ax.transAxes,
            fontsize=8.4,
            weight="bold",
            va="baseline",
        )
        ax.text(0.039, 1.079, title, transform=ax.transAxes, fontsize=7.5, va="baseline")
        h, labels = ax.get_legend_handles_labels()
        order = (0, 2, 1, 3)
        ax.legend(
            [h[i] for i in order],
            [labels[i] for i in order],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.301),
            ncol=2,
            frameon=False,
            borderaxespad=0,
            borderpad=0,
            handletextpad=0.60,
            columnspacing=1.45,
            labelspacing=0.55,
            handlelength=2.35,
            fontsize=7.35,
        )
    controls = [key(m, text=f"{NAMES[m]}  ({levels[m]:.3f})") for m in SF]
    fig.legend(
        handles=controls,
        loc="lower center",
        bbox_to_anchor=(0.64, 0.036),
        frameon=False,
        ncol=2,
        fontsize=7.45,
        handlelength=2.85,
        handletextpad=0.66,
        columnspacing=1.9,
        borderaxespad=0,
        borderpad=0,
    )
    fig.text(
        0.435,
        0.038,
        "Single-fidelity baselines",
        ha="right",
        va="bottom",
        fontsize=7.45,
        weight="bold",
        color="#34383C",
    )
    fig.add_artist(
        mpl.lines.Line2D(
            (0.065, 0.984), (0.105, 0.105), color="#c8d1db", lw=0.48, transform=fig.transFigure
        )
    )
    axes[0].set_ylabel("Mean nAUC (← better)", fontsize=7.9, labelpad=3.3)
    fig.savefig(D / "figures/fig4.pdf", facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    draw()
