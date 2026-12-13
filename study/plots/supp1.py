"""LF acquisition sensitivity within GP-base and NN-base."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

from ..analyse import label
from ..metrics import ORDER


def draw(out):
    LABEL = {p: label(p) for p in ORDER}
    POOLS = ORDER

    a1 = pd.read_csv(out / "supp_fig_01.csv")
    acq = {
        p: {
            m: {
                q.lower(): a1[(a1.pool == p) & (a1.model == m) & (a1.policy == q)][
                    ["mean", "se"]
                ].to_numpy()[0]
                for q in ["EI", "greedy"]
            }
            for m in ("GP-base", "NN-base")
        }
        for p in ORDER
    }
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.5, "pdf.fonttype": 42}
    )
    fig, axes = plt.subplots(3, 5, figsize=(7.2, 4.3))
    TLc, GPc = "#4e95d9", "#f2aa84"
    for i, p in enumerate(POOLS):
        a = axes.ravel()[i]
        vals = [
            acq[p]["GP-base"]["ei"],
            acq[p]["GP-base"]["greedy"],
            acq[p]["NN-base"]["ei"],
            acq[p]["NN-base"]["greedy"],
        ]
        for x, (m_, se_), col, hatch in zip(
            (0, 1, 2.4, 3.4), vals, (GPc, GPc, TLc, TLc), (None, "////", None, "////")
        ):
            a.bar(
                x,
                m_,
                yerr=se_,
                color=col,
                width=0.8,
                hatch=hatch,
                edgecolor="white" if hatch else "none",
                linewidth=0,
                error_kw=dict(lw=0.5, capsize=1.2, capthick=0.5, ecolor="#333333"),
            )
        a.set_xticks([0.5, 2.9])
        a.set_xticklabels(["GP-base", "NN-base"], fontsize=6.5)
        a.set_title(
            f"$\\mathbf{{{'abcdefghijklm'[i]}}}$  {LABEL.get(p, p)}",
            fontsize=7.2,
            loc="left",
            pad=3,
        )
        a.tick_params(axis="y", labelsize=6, pad=1.5, length=2)
        a.tick_params(axis="x", length=0, pad=2)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        if i % 5 == 0:
            a.set_ylabel("nAUC (↓ better)", fontsize=6.8)
    for a in axes.ravel()[13:]:
        a.axis("off")
    fig.legend(
        handles=[
            Patch(facecolor="#888888", label="EI for LF queries"),
            Patch(
                facecolor="#888888",
                hatch="////",
                edgecolor="white",
                label="greedy acquisition for LF queries",
            ),
        ],
        loc="lower right",
        bbox_to_anchor=(0.97, 0.12),
        fontsize=7,
        frameon=False,
    )
    fig.subplots_adjust(left=0.07, right=0.99, top=0.94, bottom=0.06, wspace=0.55, hspace=0.55)
    fig.savefig(out / "supp_figure1.pdf")
    plt.close(fig)
