"""Cost of the full search, interpolated over the five measured sizes."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from ..analyse import label
from ..metrics import ORDER


def draw(out):
    LABEL = {p: label(p) for p in ORDER}

    SCHED = ORDER[:9]
    TLc, GPc = "#4e95d9", "#f2aa84"
    LC = pd.read_csv(out / "supp_fig_03.csv").rename(
        columns={"pool": "benchmark", "model": "arm", "total": "flops"}
    )
    avg_rank = LC.groupby("arm")["rank"].mean().sort_values()
    fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.7))
    for i, b in enumerate(SCHED):
        a = axes.ravel()[i]
        g = LC[LC.benchmark == b].sort_values("flops")
        y = np.arange(len(g))
        a.barh(
            y,
            g.flops / 1e12,
            color=[GPc if x.startswith("GP") else TLc for x in g.arm],
            height=0.72,
        )
        for yi, v in zip(y, g.flops / 1e12):
            a.text(v, yi, f" {v:.2f}", va="center", ha="left", fontsize=5.3, color="#333333")
        a.set_yticks(y)
        a.set_yticklabels(g.arm, fontsize=6)
        a.set_xlim(0, g.flops.max() / 1e12 * 1.5)
        a.set_title(
            f"$\\mathbf{{{'abcdefghi'[i]}}}$  {LABEL.get(b, b)}", fontsize=7.2, loc="left", pad=3
        )
        a.set_xlabel("Total compute (TFLOPs)", fontsize=6.3)
    a = axes.ravel()[9]
    y = np.arange(len(avg_rank))
    a.barh(
        y,
        avg_rank.values,
        color=[GPc if x.startswith("GP") else TLc for x in avg_rank.index],
        height=0.72,
    )
    for yi, v in zip(y, avg_rank.values):
        a.text(v, yi, f" {v:.1f}", va="center", ha="left", fontsize=5.3, color="#333333")
    a.set_yticks(y)
    a.set_yticklabels(avg_rank.index, fontsize=6)
    a.set_xlim(0, avg_rank.max() * 1.4)
    a.set_title(r"$\mathbf{j}$  Compute rank", fontsize=7.2, loc="left", pad=3)
    a.set_xlabel("Average rank", fontsize=6.3)
    for a in axes.ravel():
        a.tick_params(axis="x", labelsize=5.8, length=2, pad=1.5)
        a.tick_params(axis="y", length=0, pad=2)
        a.invert_yaxis()
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.legend(
        handles=[Patch(facecolor=TLc, label="MFNNs"), Patch(facecolor=GPc, label="MFGPs")],
        loc="lower center",
        ncol=2,
        fontsize=7,
        frameon=False,
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.tight_layout(w_pad=0.8, h_pad=1.0, rect=(0, 0.06, 1, 1))
    fig.savefig(out / "supp_figure3.pdf")
    plt.close(fig)
