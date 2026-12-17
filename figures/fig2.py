"""Plot nine benchmark means and pooled deficits for Fig. 2."""

import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from discovery_style import MF, SF, STYLE, key, line_style
from matplotlib import patheffects

ROOT = Path(sys.argv[1])
data = json.loads((ROOT / "nauc_discovery.json").read_text())
pools = data["outcomes"]
deficits = data["deficits"]
models = list(deficits)
assert (len(models), len(pools)) == (4, 9)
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
assert set(models) == set(MF)
TITLE, TICK, LAB, SUB, LEG, SUMTICK = 7.5, 6.5, 7, 6.5, 7.5, 6.8


def color(m):
    return STYLE[m][0]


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
    width = t.get_window_extent(renderer=ax.figure.canvas.get_renderer()).width * 72 / ax.figure.dpi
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


err = dict(lw=0.52, capsize=1.2, capthick=0.52, ecolor="#202020")


def readable_errors(bars):
    # A fine white edge keeps uncertainty visible on the darker series.
    _, caps, spans = bars.errorbar.lines
    for artist in (*caps, *spans):
        artist.set_path_effects([patheffects.withStroke(linewidth=1.1, foreground="white")])


# Preserve the physical width, colours, line styles, scales and type sizes of the five-column plot.
fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.38))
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
    bars = a.barh(
        y, v, xerr=se, color=[color(m) for m in order], height=0.72, edgecolor="none", error_kw=err
    )
    readable_errors(bars)
    a.set_yticks(y, labels=order, fontsize=TICK)
    hi_bar = max(v + se)
    hi_bl = max(d[m]["mean"] for m in SF)
    need = max(hi_bar * 1.02, hi_bl - 0.001)
    step = next(
        s
        for s in (0.01, 0.02, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)
        if 2 * s >= need
    )
    a.set_xlim(0, max(2 * step, hi_bar * 1.02, hi_bl * 1.015))
    a.set_xticks([0, step, 2 * step], labels=[f"{v:g}" for v in (0, step, 2 * step)], fontsize=TICK)
    for m in SF:
        a.axvline(d[m]["mean"], **line_style(m), zorder=4, clip_on=False)
    a.set_ylim(-0.6, len(order) - 0.4)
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
    a.tick_params(axis="y", length=0, pad=1.5)
    a.tick_params(axis="x", labelsize=TICK, pad=1.5)
    if i >= 5:
        a.set_xlabel("nAUC (← better)", fontsize=LAB, labelpad=1.5)
a = axes.flat[9]
x = np.arange(len(models))
order = sorted(models, key=lambda m: deficits[m]["mean"])
bars = a.bar(
    x,
    [deficits[m]["mean"] for m in order],
    yerr=[deficits[m]["se"] for m in order],
    color=[color(m) for m in order],
    width=0.72,
    edgecolor="none",
    error_kw=err,
)
readable_errors(bars)
a.set_xticks(x, labels=order, fontsize=SUMTICK, rotation=90)
# Compare both baselines with the same benchmark-specific reference as the bars.
reference = X.min(axis=1)
levels = []
for name in SF:
    values = np.asarray([summary[name]["mean"] for summary in pools.values()])
    deficit = (values - reference).mean()
    assert np.isclose(deficit, values.mean() - reference.mean(), atol=1e-12, rtol=0)
    levels.append(deficit)
    a.axhline(deficit, **line_style(name), zorder=4, clip_on=False)
top = np.ceil((max(levels) + 0.012) * 10) / 10
a.set_ylim(0, top)
ticks = np.arange(0, top + 0.001, 0.1)
a.set_yticks(ticks, labels=[f"{v:g}" for v in ticks], fontsize=TICK)
# The label rotates 90 degrees counterclockwise. A left arrow therefore points down on the page.
a.set_ylabel("Deficit (← better)", rotation=90, fontsize=LAB, labelpad=1.5)
panel_title(a, "j", "Mol & Mat")
a.tick_params(axis="x", length=0, pad=1.5)
a.tick_params(axis="y", pad=1.5)
keys = [key(m, bar=True) for m in MF] + [key(m) for m in SF]
fig.legend(
    handles=keys,
    loc="lower center",
    bbox_to_anchor=(0.50, 0.014),
    fontsize=LEG,
    frameon=False,
    handlelength=1.6,
    handleheight=0.8,
    borderaxespad=0,
    ncol=6,
    columnspacing=1.40,
    handletextpad=0.55,
)
fig.subplots_adjust(left=0.065, right=0.982, top=0.900, bottom=0.207, wspace=0.50, hspace=0.51)
fig.savefig(ROOT / "figures/fig2.pdf", metadata={"CreationDate": None})
plt.close(fig)
