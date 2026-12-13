"""Changes from greedy LF acquisition across the five neural networks."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..analyse import label
from ..metrics import ORDER


def draw(out):
    LABEL = {p: label(p) for p in ORDER}

    OLD9 = ORDER[:9]
    policies = ["EI", "PI", "LCB", "MES", "TS"]
    ACQ = [(a, a) for a in policies]
    df = pd.read_csv(out / "supp_fig_02.csv")
    M = df.groupby(["pool", "policy"]).difference.mean().unstack().loc[OLD9, policies].to_numpy()
    SH = (
        df.assign(better=df.difference < -1e-6)
        .groupby(["pool", "policy"])
        .better.mean()
        .unstack()
        .loc[OLD9, policies]
        .to_numpy()
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.25, 1.25, 1.0])
    )
    vmax = float(np.abs(M).max())
    for a, mat, cmap, lim, ttl, fmt in (
        (
            axes[0],
            M,
            "RdBu_r",
            (-vmax, vmax),
            "Mean nAUC difference\n(acquisition − greedy)",
            "{:+.3f}",
        ),
        (
            axes[1],
            SH,
            "Blues",
            (0, 1),
            "Share of five MFNNs\nwith lower nAUC than greedy",
            "{:.1f}",
        ),
    ):
        a.imshow(mat, cmap=cmap, vmin=lim[0], vmax=lim[1], aspect="auto")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                dark = abs(mat[i, j]) > 0.6 * max(abs(lim[0]), abs(lim[1]))
                a.text(
                    j,
                    i,
                    (
                        "0.000"
                        if (fmt.startswith("{:+") and abs(mat[i, j]) < 5e-4)
                        else fmt.format(mat[i, j]).replace("-", "−")
                    ),
                    ha="center",
                    va="center",
                    fontsize=5.4,
                    color="white" if dark else "#222222",
                )
        a.set_xticks(range(len(ACQ)))
        a.set_xticklabels([n_ for _, n_ in ACQ], fontsize=6.5)
        a.set_yticks(range(len(OLD9)))
        a.set_yticklabels(
            [LABEL.get(p, p) + (" (B = 20)" if p == "Matbench-Gap" else "") for p in OLD9]
            if a is axes[0]
            else [],
            fontsize=6.5,
        )
        a.tick_params(length=0)
        a.set_title(ttl, fontsize=6.8, pad=4)
        for sp in a.spines.values():
            sp.set_visible(False)
    axes[0].text(-0.62, 1.09, "a", transform=axes[0].transAxes, fontsize=8.4, fontweight="bold")
    axes[1].text(-0.06, 1.09, "b", transform=axes[1].transAxes, fontsize=8.4, fontweight="bold")
    a = axes[2]
    df = pd.read_csv(out / "portfolio_pooled.csv").query("group=='figure'")
    pooled9 = (
        df.set_index("policy")
        .loc[policies]
        .rename(columns={"difference": "mean_diff", "lower": "lo", "upper": "hi"})
        .to_dict("index")
    )
    for i, (n_, r) in enumerate(pooled9.items()):
        a.errorbar(
            r["mean_diff"],
            i,
            xerr=[[r["mean_diff"] - r["lo"]], [r["hi"] - r["mean_diff"]]],
            fmt="o",
            ms=3.2,
            color="#222222",
            lw=0.8,
            capsize=2,
        )
    a.axvline(0, color="#888888", lw=0.6, ls=(0, (3, 2)))
    a.set_yticks(range(len(ACQ)))
    a.set_yticklabels([n_ for _, n_ in ACQ], fontsize=6.5)
    a.invert_yaxis()
    a.tick_params(axis="x", labelsize=6, length=2)
    a.tick_params(axis="y", length=0)
    a.set_xlabel("Pooled nAUC difference\n(← acquisition better)", fontsize=6.5)
    a.set_title("Nine benchmarks × five\nMFNNs, 95% CI", fontsize=6.8, pad=4)
    a.text(-0.2, 1.09, "c", transform=a.transAxes, fontsize=8.4, fontweight="bold")
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    fig.subplots_adjust(left=0.17, right=0.985, top=0.84, bottom=0.17, wspace=0.12)
    pos = axes[2].get_position()
    axes[2].set_position([pos.x0 + 0.06, pos.y0, pos.width - 0.06, pos.height])
    fig.savefig(out / "supp_figure2.pdf")
    plt.close(fig)
