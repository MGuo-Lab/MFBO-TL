"""Regret over the evaluation budget on the nine experimental benchmarks."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from ..analyse import label
from ..metrics import MAIN, SURROGATES


def draw(out):
    df = pd.read_csv(out / "regret_curves.csv")
    grid = np.arange(0, 30.01, 0.25)
    pools = {
        label(p): {
            m: df[(df.pool == p) & (df.model == m)][["mean", "se"]].to_dict("list")
            for m in SURROGATES
        }
        for p in MAIN
    }
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    TITLE, TICK, LAB, SUB, LEG, FOOT = 7.5, 6.5, 7, 6.5, 6.75, 6.5
    style = {
        "GP-base": ("#b5532e", "-", 1.35),
        "GP-SV": ("#f2aa84", (0, (1.2, 1.2)), 1.0),
        "GP-DKL": ("#e07b4f", (0, (4, 1.5)), 1.0),
        "NN-base": ("#0b3d7a", "-", 1.35),
        "NN-PtJ": ("#2467b3", (0, (4, 1.5)), 1.0),
        "NN-E2E": ("#4e95d9", (0, (4, 1.5)), 1.0),
        "NN-SPS": ("#8fc0ec", (0, (1.2, 1.2)), 1.0),
        "NN-MMD": ("#8fc0ec", (0, (4, 1.5)), 1.0),
    }

    def panel_title(ax, letter, label):
        t = ax.text(
            0,
            1.15,
            letter,
            transform=ax.transAxes,
            ha="left",
            va="baseline",
            fontsize=8.4,
            fontweight="bold",
        )
        width = (
            t.get_window_extent(renderer=ax.figure.canvas.get_renderer()).width * 72 / ax.figure.dpi
        )
        ax.annotate(
            label,
            xy=(0, 1.15),
            xycoords="axes fraction",
            xytext=(width + 0.5 * TITLE, 0),
            textcoords="offset points",
            ha="left",
            va="baseline",
            fontsize=TITLE,
            annotation_clip=False,
        )

    fig, axes = plt.subplots(2, 5, figsize=(7.2, 4.00))
    for i, (p, series) in enumerate(pools.items()):
        a = axes.flat[i]
        assert set(series) == set(style)
        end_means = []
        for m, (col, ls, lw) in style.items():
            mean, se = (np.asarray(series[m][k]) for k in ("mean", "se"))
            assert len(mean) == len(se) == len(grid) and np.all(se >= 0)
            a.plot(grid, mean, color=col, ls=ls, lw=lw, label=m, solid_capstyle="butt")
            a.fill_between(grid, np.maximum(mean - se, 0), mean + se, color=col, alpha=0.07, lw=0)
            end_means.append(mean[-1])
        if p in ("FreeSolv", "Polarizability", "COFs"):
            a.set_yscale("symlog", linthresh=1e-3, linscale=0.35)
            a.set_ylim(bottom=0)
        elif p == "Matbench-gap":
            a.set_yscale("log")
            a.set_ylim(0.03, 1.5)
        else:
            ymin = min(end_means)
            ymax = a.get_ylim()[1]
            a.set_ylim(ymin - 0.12 * (ymax - ymin), ymax)
        a.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        a.set_xlim(0, 30)
        panel_title(a, "abcdefghi"[i], p)
        a.text(
            0,
            1.02,
            "B = 30",
            transform=a.transAxes,
            ha="left",
            va="bottom",
            fontsize=SUB,
            color="#555555",
        )
        a.grid(lw=0.4, alpha=0.3)
        a.set_axisbelow(True)
        a.tick_params(labelsize=TICK, pad=1.5)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        if i >= 4:
            a.set_xlabel("Budget", fontsize=LAB, labelpad=1.5)
        if i % 5 == 0:
            a.set_ylabel("Simple regret", fontsize=LAB, labelpad=1.5)
    key = axes.flat[9]
    key.axis("off")

    def handles(prefix):
        return [
            Line2D([0], [0], color=col, ls=ls, lw=lw, label=m)
            for m, (col, ls, lw) in style.items()
            if m.startswith(prefix)
        ]

    args = dict(
        fontsize=LEG,
        frameon=False,
        title_fontsize=LEG,
        labelspacing=0.57,
        borderaxespad=0,
        handlelength=1.70,
        handletextpad=0.39,
        borderpad=0,
    )
    lg1 = key.legend(
        handles=handles("GP"), loc="upper left", bbox_to_anchor=(-0.373, 1.0), title="MFGPs", **args
    )
    key.add_artist(lg1)
    lg2 = key.legend(
        handles=handles("NN"), loc="upper right", bbox_to_anchor=(1.06, 1.0), title="MFNNs", **args
    )
    notes = [
        "Mean ± s.e. over seeds; budget in HF-equivalent cost. Solid lines: GP-base and NN-base; dashed or dotted: the other surrogates.",
        "MFNNs · NN-base = base MFNN · NN-PtJ = pretrain-then-joint · NN-E2E = end-to-end joint",
        "NN-SPS = soft parameter sharing · NN-MMD = maximum mean discrepancy",
        "MFGPs · GP-base = base MFGP · GP-SV = sparse variational MFGP · GP-DKL = deep kernel MFGP",
    ]
    for k, line in enumerate(notes):
        fig.text(
            0.5, 0.098 - 0.0277 * k, line, ha="center", va="bottom", fontsize=FOOT, color="#333333"
        )
    fig.subplots_adjust(left=0.065, right=0.982, top=0.909, bottom=0.21, wspace=0.55, hspace=0.55)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    one, two = [legend.get_window_extent(renderer) for legend in (lg1, lg2)]
    assert (two.x0 - one.x1) * 72 / fig.dpi > 5 and two.x1 < fig.bbox.x1
    fig.savefig(out / "figure2.pdf")
    plt.close(fig)
