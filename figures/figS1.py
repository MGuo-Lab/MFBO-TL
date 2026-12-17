"""Supplementary plot of shortlist agreement and the cost-free diagnostic using the LF leader."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(sys.argv[1])
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.3,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.1,
        "ytick.major.size": 2.1,
        "text.color": "#19222a",
        "axes.labelcolor": "#19222a",
    }
)


def draw():
    data = json.loads((HERE / "screen_supplement.json").read_text())
    names = [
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
    assert [d["benchmark"] for d in data] == names
    colours = [
        "#506181",
        "#0B3D7A",
        "#2467B3",
        "#4E95D9",
        "#363843",
        "#8D94A1",
        "#ED9D6C",
        "#DC6E40",
        "#AE4E26",
    ]
    styles = [
        "-",
        (0, (4, 2)),
        (0, (5, 1.5, 1, 1.5)),
        "-",
        (0, (1, 1.2)),
        (0, (3, 1.25)),
        (0, (5, 2)),
        (0, (4, 2, 1, 2)),
        (0, (3, 1)),
    ]
    units = ["", "kcal/mol", "scaled", "pp", "eV", "eV", "GPa", "GPa", "GPa"]
    fig = plt.figure(figsize=(7.55, 3.23))
    ax = fig.add_axes([0.072, 0.157, 0.381, 0.695])
    tab = fig.add_axes([0.496, 0.106, 0.493, 0.775])
    tab.axis("off")
    tab.set_xlim(0, 1)
    tab.set_ylim(0, 1)
    fig.text(0.014, 0.934, "a", weight="bold", size=10)
    fig.text(0.072, 0.934, "Top-$k$ overlap by shortlist size", weight="bold", size=8)
    fig.text(0.477, 0.934, "b", weight="bold", size=10)
    fig.text(0.511, 0.934, "HF shortfall of the top LF candidate", weight="bold", size=8)
    ax.set_xlabel("Fraction of the pool selected (%)", labelpad=3)
    ax.set_ylabel("Fraction shared by both lists", labelpad=4)
    ax.set_xlim(0, 30)
    ax.set_xticks(np.arange(0, 31, 5))
    ax.set_ylim(0, 1.025)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1"])
    ax.grid(which="major", axis="y", linewidth=0.4, color="#d9dfe5")
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.plot([0, 30], [0, 0.30], color="#27303a", ls=(0, (1, 2)), lw=0.8, zorder=3)
    for x, cap, align in [
        (0.091, "Benchmark", "left"),
        (0.495, "Pool size", "right"),
        (0.763, "Top-10 overlap", "right"),
        (0.99, "Shortfall", "right"),
    ]:
        tab.text(x, 0.944, cap, ha=align, va="center", size=7.1, weight="bold")
    tab.plot([0, 1], [0.891, 0.891], lw=0.72, c="#5f6d7c")
    for j, (r, c, ls, u) in enumerate(zip(data, colours, styles, units)):
        x = 100 * np.asarray(r["k"]) / r["n"]
        assert np.all((0 < x) & (x <= 30))
        ax.plot(x, r["overlap"], color=c, ls=ls, lw=1.08, solid_capstyle="round")
        y = 0.841 - 0.092 * j
        tab.plot([0.008, 0.076], [y, y], c=c, lw=1.45, ls=ls)
        tab.text(0.091, y, r["benchmark"], va="center", size=7.0)
        fmt = ".3f" if j == 2 else ".2f" if j < 6 else ".0f"
        v = format(r["screening_regret"], fmt)
        for right, s in [
            (0.495, f"{r['n']:,}"),
            (0.763, str(r["top10_count"]) + "/10"),
            (0.99, (v + " " + u).strip()),
        ]:
            tab.text(right, y, s, ha="right", va="center", size=7.0)
        tab.plot(
            [0, 1], [y - 0.046] * 2, c="#dde2e5" if j < 8 else "#5f6d7c", lw=0.4 if j < 8 else 0.72
        )
    tab.plot([0.008, 0.076], [0.014] * 2, ls=(0, (1, 2)), lw=0.8, c="#27303a")
    tab.text(
        0.091,
        0.014,
        "Expected top-$k$ overlap for independent rankings",
        size=6.7,
        va="center",
        c="#414f5b",
    )
    fig.savefig(
        HERE / "figures/figS1.pdf",
        facecolor="white",
        metadata={"CreationDate": None},
        bbox_inches="tight",
        pad_inches=0.06,
    )
    plt.close(fig)


if __name__ == "__main__":
    draw()
