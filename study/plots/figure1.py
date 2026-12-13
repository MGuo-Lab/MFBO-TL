"""Benchmark comparisons and a vector schematic from overview.tex."""

from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from pypdf import PdfReader, PdfWriter, Transformation

from ..analyse import label
from ..metrics import MAIN, SURROGATES


def draw(out):
    summary = pd.read_csv(out / "supp_table_06.csv")
    pools = {
        label(p): summary.loc[summary.pool == p].set_index("model").to_dict("index") for p in MAIN
    }
    ranks = pd.read_csv(out / "supp_table_08.csv")
    ranks = ranks[(ranks.group == "nine") & ranks.model.isin(SURROGATES)]
    deficits = (
        ranks.rename(columns={"deficit": "mean_deficit"})
        .set_index("model")[["mean_deficit", "se"]]
        .rename(columns={"mean_deficit": "mean"})
        .to_dict("index")
    )
    models = list(deficits)
    assert (len(models), len(pools)) == (8, 9)
    assert list(pools) == [
        "FreeSolv",
        "Polarizability",
        "HOPV15",
        "COFs",
        "Matbench-gap",
        "ExptGap-PBE",
        "Elastic-CHGNet",
        "Elastic-SevenNet",
        "Elastic-MatterSim",
    ]
    X = np.array([[t[m]["mean"] for m in models] for t in pools.values()])
    gaps = X - X.min(axis=1, keepdims=True)
    for j, m in enumerate(models):
        assert np.allclose(
            [deficits[m]["mean"], deficits[m]["se"]],
            [gaps[:, j].mean(), gaps[:, j].std(ddof=1) / 3],
            rtol=1e-10,
        )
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
    NN, GP, BL = "#4e95d9", "#f2aa84", "#222222"
    baselines = [("SFGP", (0, (3.2, 1.6))), ("Random HF", (0, (0.9, 1.3)))]
    TITLE, TICK, LAB, SUB, LEG, SUMTICK = 7.5, 6.5, 7, 6.5, 7.5, 6.8

    def color(m):
        return NN if m.startswith("NN-") else GP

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

    err = dict(lw=0.5, capsize=1.2, capthick=0.5, ecolor="#333333")
    # Preserve the physical width, colours, line styles, scales and type sizes of the five-column plot.
    fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.745))
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    for i, (p, d) in enumerate(pools.items()):
        a = axes.flat[i]
        order = sorted(models, key=lambda m: d[m]["mean"], reverse=True)
        v = np.array([d[m]["mean"] for m in order])
        se = np.array([d[m]["se"] for m in order])
        assert all(d[m]["n"] == 40 for m in order)
        y = np.arange(len(order))
        a.barh(
            y,
            v,
            xerr=se,
            color=[color(m) for m in order],
            height=0.72,
            edgecolor="none",
            error_kw=err,
        )
        a.set_yticks(y, labels=order, fontsize=TICK)
        hi_bar = max(v + se)
        hi_bl = max(d[m]["mean"] for m, _ in baselines)
        need = max(hi_bar * 1.02, hi_bl - 0.001)
        step = next(
            s
            for s in (0.01, 0.02, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)
            if 2 * s >= need
        )
        a.set_xlim(0, max(2 * step, hi_bar * 1.02, hi_bl * 1.015))
        a.set_xticks(
            [0, step, 2 * step], labels=[f"{v:g}" for v in (0, step, 2 * step)], fontsize=TICK
        )
        for m, ls in baselines:
            a.axvline(d[m]["mean"], color=BL, lw=0.85, ls=ls, zorder=4, clip_on=False)
        a.set_ylim(-0.6, len(order) - 0.4)
        panel_title(a, "bcdefghij"[i], p)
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
        a.tick_params(axis="y", length=0, pad=1.5)
        a.tick_params(axis="x", labelsize=TICK, pad=1.5)
        if i >= 5:
            a.set_xlabel("nAUC (← better)", fontsize=LAB, labelpad=1.5)
    a = axes.flat[9]
    x = np.arange(8)
    order = sorted(models, key=lambda m: deficits[m]["mean"])
    a.bar(
        x,
        [deficits[m]["mean"] for m in order],
        yerr=[deficits[m]["se"] for m in order],
        color=[color(m) for m in order],
        width=0.72,
        edgecolor="none",
        error_kw=err,
    )
    a.set_xticks(x, labels=order, fontsize=SUMTICK, rotation=90)
    # Compare both baselines with the same benchmark-specific reference as the bars.
    reference = X.min(axis=1)
    for name, ls in baselines:
        values = np.asarray([summary[name]["mean"] for summary in pools.values()])
        deficit = (values - reference).mean()
        a.axhline(deficit, color=BL, lw=0.85, ls=ls, zorder=4, clip_on=False)
    a.set_ylim(0, 0.30)
    a.set_yticks([0, 0.10, 0.20, 0.30], labels=["0", "0.1", "0.2", "0.3"], fontsize=TICK)
    # The label rotates 90 degrees counterclockwise. A left arrow therefore points down on the page.
    a.set_ylabel("Deficit (← better)", rotation=90, fontsize=LAB, labelpad=1.5)
    panel_title(a, "k", "Mol & Mat")
    a.tick_params(axis="x", length=0, pad=1.5)
    a.tick_params(axis="y", pad=1.5)
    keys = [Patch(facecolor=NN, label="MFNNs"), Patch(facecolor=GP, label="MFGPs")]
    keys.extend(
        Line2D([0], [0], color=BL, lw=0.85, ls=ls, label=label)
        for (_, ls), label in zip(baselines, ("SFGP", "Random HF sampling"))
    )
    fig.legend(
        handles=keys,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.014),
        fontsize=LEG,
        frameon=False,
        handlelength=1.6,
        handleheight=0.8,
        borderaxespad=0,
        ncol=4,
        columnspacing=1.5,
    )
    fig.subplots_adjust(left=0.065, right=0.982, top=0.905, bottom=0.185, wspace=0.50, hspace=0.46)
    # Keep the same panel a spanning the available width, with a single letter above the diagram.

    # The static top panel has a checked-in TikZ source and a rendered PDF,
    # so re-plotting the data does not need a TeX installation.
    def render(figure):
        buf = BytesIO()
        figure.savefig(buf, format="pdf")
        plt.close(figure)
        return PdfReader(buf).pages[0]

    bars = render(fig)
    letter = plt.figure(figsize=(7.2, 0.24))
    letter.text(0.004, 0.24, "a", weight="bold", fontsize=10.6)
    a = render(letter)
    scheme = PdfReader(Path(__file__).with_name("overview.pdf")).pages[0]
    width = float(bars.mediabox.width)
    height = float(bars.mediabox.height)
    scale = width / float(scheme.mediabox.width)
    h = float(scheme.mediabox.height) * scale
    writer = PdfWriter()
    page = writer.add_blank_page(width=width, height=height + 4 + h + float(a.mediabox.height))
    page.merge_page(bars)
    page.merge_transformed_page(scheme, Transformation().scale(scale).translate(0, height + 4))
    page.merge_transformed_page(a, Transformation().translate(0, height + 4 + h))
    writer.write(out / "figure1.pdf")
