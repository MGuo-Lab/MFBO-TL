"""Regret trajectories for all thirteen benchmarks."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from ..analyse import label
from ..metrics import GP, NEURAL, ORDER, SURROGATES


def draw(out):
    LABEL = {p: label(p) for p in ORDER}
    POOLS = ORDER

    df = pd.read_csv(out / "regret_curves.csv")
    TL = NEURAL
    ABBR = {m: m for m in SURROGATES}

    def _panel_title(a, letter, label, x, y, fs, letter_fs=None, **kw):
        lfs = letter_fs if letter_fs is not None else fs + 0.9
        t = a.text(
            x,
            y,
            letter,
            transform=a.transAxes,
            ha="left",
            va="baseline",
            fontsize=lfs,
            fontweight="bold",
            **kw,
        )
        fig = a.figure
        bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
        w_pt = bb.width * 72.0 / fig.dpi
        if label:
            a.annotate(
                label,
                xy=(x, y),
                xycoords="axes fraction",
                xytext=(w_pt + 0.5 * fs, 0),
                textcoords="offset points",
                ha="left",
                va="baseline",
                fontsize=fs,
                annotation_clip=False,
                **kw,
            )
        return t

    LARGE = POOLS[9:]
    LINEAR = LARGE + ["HOPV15"]
    YLOG = {"Matbench-Gap": (0.03, 1.5)}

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
    TITLE, TICK, LAB, SUB, LEG = 7.5, 6.5, 7, 6.5, 7.5
    STYLE = {
        "GP-base": ("#b5532e", "-", 1.35),
        "GP-SV": ("#f2aa84", (0, (1.2, 1.2)), 1.0),
        "GP-DKL": ("#e07b4f", (0, (4, 1.5)), 1.0),
        "NN-base": ("#0b3d7a", "-", 1.35),
        "NN-PtJ": ("#2467b3", (0, (4, 1.5)), 1.0),
        "NN-E2E": ("#4e95d9", (0, (4, 1.5)), 1.0),
        "NN-SPS": ("#8fc0ec", (0, (1.2, 1.2)), 1.0),
        "NN-MMD": ("#8fc0ec", (0, (4, 1.5)), 1.0),
    }
    fig, axes = plt.subplots(3, 5, figsize=(7.2, 5.6))
    ax = axes.ravel()
    letters = "abcdefghijklm"
    for i, p in enumerate(ORDER):
        a = ax[i]
        end_means = []
        xmax = 50 if i < 4 else 30
        for m in GP + NEURAL:
            s = df[(df.pool == p) & (df.model == m)]
            grid, mean, se = s[["budget", "mean", "se"]].to_numpy().T
            col, ls, lw = STYLE[m]
            a.plot(grid, mean, color=col, ls=ls, lw=lw, label=ABBR[m], solid_capstyle="butt")
            a.fill_between(grid, np.maximum(mean - se, 0), mean + se, color=col, alpha=0.07, lw=0)
            em = float(mean[~np.isnan(mean)][-1])
            end_means.append(em)
            end_means.append(em)

        if p in LINEAR:
            ymin = min(end_means)
            ymax = a.get_ylim()[1]
            a.set_ylim(ymin - 0.12 * (ymax - ymin), ymax)
        elif p in YLOG:
            a.set_yscale("log")
            a.set_ylim(*YLOG[p])
        elif p.startswith("Park"):
            a.set_yscale("symlog", linthresh=1e-9, linscale=0.35)
            a.set_ylim(bottom=0)
            a.set_yticks([0, 1e-8, 1e-6, 1e-4, 1e-2, 1e0])
        else:
            a.set_yscale("symlog", linthresh=1e-3, linscale=0.35)
            a.set_ylim(bottom=0)
        a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_xlim(0, xmax)
        _panel_title(a, letters[i], LABEL.get(p, p), 0.0, 1.15, TITLE, letter_fs=8.4)
        a.text(
            0.0,
            1.02,
            f"B = {xmax}",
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
        if i >= 10 or i == 8 or i == 9:
            a.set_xlabel("Budget", fontsize=LAB, labelpad=1.5)
        if i % 5 == 0:
            a.set_ylabel("Simple regret", fontsize=LAB, labelpad=1.5)

    for k in (13, 14):
        ax[k].axis("off")
    hg = [
        Line2D([0], [0], color=STYLE[m][0], ls=STYLE[m][1], lw=STYLE[m][2], label=ABBR[m])
        for m in GP
    ]
    ht = [
        Line2D([0], [0], color=STYLE[m][0], ls=STYLE[m][1], lw=STYLE[m][2], label=ABBR[m])
        for m in TL
    ]
    LEGKW = dict(
        fontsize=LEG,
        frameon=False,
        title_fontsize=LEG,
        labelspacing=0.4,
        borderaxespad=0,
        handlelength=2.2,
        handletextpad=0.6,
    )
    ax[13].legend(handles=hg, loc="upper left", title="GP family", **LEGKW)
    ax[13].add_artist(ax[13].get_legend())
    ax[13].legend(
        handles=ht,
        loc="upper left",
        bbox_to_anchor=(0.98, 1.0),
        title="MFNNs",
        ncol=1,
        columnspacing=1.2,
        **LEGKW,
    )
    fig.text(
        0.5,
        0.045,
        "NN-base = frozen LF features   ·   NN-PtJ = pretrain then joint   ·   NN-E2E = end-to-end joint training",
        fontsize=6.5,
        ha="center",
    )
    fig.text(
        0.5,
        0.023,
        "NN-SPS = soft parameter sharing   ·   NN-MMD = maximum mean discrepancy   ·   GP-SV = sparse variational   ·   GP-DKL = deep kernel",
        fontsize=6.5,
        ha="center",
    )
    fig.subplots_adjust(left=0.065, right=0.982, top=0.935, bottom=0.15, wspace=0.55, hspace=0.55)
    fig.savefig(out / "supp_figure4.pdf")
    plt.close(fig)
