"""Draw simple regret against cost for the nine benchmarks. The values change only at HF observations."""

import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from discovery_style import MF, SF, STYLE, key

D = Path(sys.argv[1])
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
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
    }
)
# Draw single-fidelity controls first, with unchanged trajectory data.
style = {m: STYLE[m] for m in (*SF, *reversed(MF))}
keys = MF + SF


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
    w = t.get_window_extent(renderer=ax.figure.canvas.get_renderer()).width * 72 / ax.figure.dpi
    ax.annotate(
        label,
        xy=(0, 1.15),
        xycoords="axes fraction",
        xytext=(w + 3.75, 0),
        textcoords="offset points",
        ha="left",
        va="baseline",
        fontsize=7.5,
        annotation_clip=False,
    )


def handles(names):
    return [key(m) for m in names]


def figure(series):
    nr = 2
    f, axes = plt.subplots(nr, 5, figsize=(7.2, 4.00))
    for i, (p, runs) in enumerate(series.items()):
        ax = axes.flat[i]
        B = 30
        assert set(style) == set(runs)
        for j, (m, (col, line, lw)) in enumerate(style.items()):
            t, y, e = [np.array(runs[m][k]) for k in ("cost", "mean", "se")]
            assert np.all(np.diff(t) > 0) and t[-1] == B and np.all(np.diff(y) < 1e-9)
            assert (e >= 0).all() and len(e) == len(y) == len(t)
            ax.step(
                t,
                y,
                where="post",
                color=col,
                ls=line,
                lw=lw,
                solid_capstyle="butt",
                zorder=3 + j * 0.1,
            )
            ax.fill_between(
                t,
                np.maximum(y - e, 0),
                y + e,
                step="post",
                color=col,
                alpha=0.054 if j < 2 else 0.07,
                lw=0,
                zorder=1,
            )
            if y[-1] != y[-2]:
                ax.plot(
                    B, y[-1], "o", ms=1.95, markeredgewidth=0, color=col, clip_on=False, zorder=4
                )
        if p in ("FreeSolv", "Polarizability", "COFs"):
            ax.set_yscale("symlog", linthresh=1e-3, linscale=0.35)
            ax.set_ylim(bottom=-0.00009)
        elif p == "Matbench-gap":
            ax.set_yscale("log")
            ax.set_ylim(0.045, 1.55)
        else:
            ax.set_ylim(bottom=0 if p != "HOPV15" else 0.65)
        ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax.set_xlim(0, B)
        ax.set_xticks([0, 10, 20, 30])
        panel_title(ax, "abcdefghi"[i], p)
        ax.text(
            0,
            1.02,
            f"B = {B}",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=6.5,
            color="#555555",
        )
        ax.grid(lw=0.4, alpha=0.28)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=6.5, pad=1.5)
        if i >= len(series) - 5:
            ax.set_xlabel("Budget", fontsize=7, labelpad=1.5)
        if i % 5 == 0:
            ax.set_ylabel("Simple regret", fontsize=7, labelpad=1.5)
    for a in list(axes.flat)[len(series) :]:
        a.axis("off")
    a = axes.flat[len(series)]
    args = dict(
        frameon=False,
        loc="upper left",
        fontsize=6.95,
        handlelength=2.15,
        handletextpad=0.58,
        borderpad=0,
        borderaxespad=0,
        labelspacing=0.4,
        title_fontsize=7,
    )
    x = -0.12
    l1 = a.legend(
        handles=handles(keys[:4]), bbox_to_anchor=(x, 1.145), title="Multi-fidelity", **args
    )
    l1._legend_box.align = "left"
    l1.get_title().set_weight("bold")
    a.add_artist(l1)
    l2 = a.legend(
        handles=handles(keys[4:]), bbox_to_anchor=(x, 0.385), title="Single-fidelity", **args
    )
    l2._legend_box.align = "left"
    l2.get_title().set_weight("bold")
    f.subplots_adjust(left=0.066, right=0.980, top=0.916, bottom=0.155, wspace=0.575, hspace=0.58)
    f.text(
        0.5,
        0.032,
        "Mean ± s.e. over 40 paired seeds. Cost is measured in HF-equivalent units.",
        ha="center",
        va="bottom",
        fontsize=6.7,
        color="#333333",
    )
    f.canvas.draw()
    boxes = [l.get_window_extent(f.canvas.get_renderer()) for l in [l1, l2]]
    assert (
        not boxes[0].overlaps(boxes[1])
        and boxes[1].x1 < f.bbox.x1
        and boxes[1].y0 > 0.07 * f.bbox.y1
    )
    f.savefig(D / "figures/fig3.pdf", facecolor="white", metadata={"CreationDate": None})
    plt.close(f)


def main():
    main = json.loads((D / "regret_discovery.json").read_text())["trajectories"]
    assert len(main) == 9
    figure(main)


if __name__ == "__main__":
    main()
