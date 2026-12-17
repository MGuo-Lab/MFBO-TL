"""Estimated operation counts for nine benchmarks, 5 measured stages per path."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

D = Path(sys.argv[1])
main = [
    "FreeSolv",
    "Polarizability",
    "HOPV15",
    "COFs",
    "Matbench-Gap",
    "ExptGap-PBE",
    "Elastic-CHGNet",
    "Elastic-SevenNet",
    "Elastic-MatterSim",
]
models = ["NN-base", "GP-base", "GP-SV", "GP-DKL"]
order = main


def draw():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.52,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    df = pd.read_csv(D / "si_fit_counts.csv")
    x = df.pivot(index="pool", columns="model", values="total").loc[order, models] / 1e12
    assert x.shape == (9, 4) and (x > 0).all().all()
    f, ax = plt.subplots(2, 5, figsize=(7.2, 3.88))
    color = ["#3C6EB4"] + ["#C76D3F"] * 3
    for i, p in enumerate(order + ["Mean rank"]):
        a = ax.flat[i]
        v = x.loc[p] if p != "Mean rank" else x.loc[main].rank(axis=1).mean()
        a.barh(range(4), v, height=0.7, color=color, edgecolor="none")
        a.set_yticks(range(4), models, fontsize=6.5)
        a.invert_yaxis()
        a.set_axisbelow(True)
        a.grid(axis="x", lw=0.37, alpha=0.4)
        a.tick_params(axis="y", length=0, pad=1.5)
        a.tick_params(axis="x", labelsize=6.6, pad=1.5)
        a.set_title(
            r"$\mathbf{" + chr(97 + i) + "}$  " + p.replace("Matbench-Gap", "Matbench-gap"),
            loc="left",
            pad=5,
            fontsize=7.4,
        )
        step = next(
            k
            for k in [
                0.025,
                0.05,
                0.075,
                0.1,
                0.15,
                0.2,
                0.25,
                0.3,
                0.4,
                0.5,
                0.75,
                1,
                1.25,
                1.5,
                2,
                2.5,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                12,
                15,
                20,
            ]
            if 2 * k >= 1.025 * v.max()
        )
        if p != "Mean rank":
            a.set_xlim(0, step * 2)
            a.set_xticks([0, step, 2 * step], ["0", f"{step:g}", f"{2 * step:g}"])
        else:
            a.set_xlim(0, 4.05)
            a.set_xticks(range(5))
        for j, t in enumerate(v):
            span = a.get_xlim()[1]
            inside = t > 0.61 * span
            a.text(
                t + (-0.031 if inside else 0.031) * span,
                j,
                f"{t:.4f}" if i == 7 and j < 2 else (f"{t:.3g}" if i != 9 else f"{t:.2f}"),
                color=(("#FFFFFF" if j == 0 else "#140C08") if inside else "#1b2734"),
                va="center",
                ha="right" if inside else "left",
                fontsize=5.7,
            )
        a.set_xlabel("Total TFLOPs" if i != 9 else "Mean rank", fontsize=6.8, labelpad=2)
    f.subplots_adjust(left=0.08, right=0.976, top=0.92, bottom=0.132, wspace=0.85, hspace=0.83)
    f.savefig(D / "figures/figS3.pdf", facecolor="white", metadata={"CreationDate": None})
    plt.close(f)


if __name__ == "__main__":
    draw()
