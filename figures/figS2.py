"""Supplementary Fig. 2. Per-condition nAUC and the original Polarizability LF source.

grid_polar_ranks.csv records the squared Pearson correlation and the one-based
LF rank of the HF optimum, computed on each complete 1,134-molecule pool.
The right and lower means average conditions directly, never bin averages.
"""

import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

ROOT = Path(sys.argv[1])
M = ["NN-base", "GP-base", "GP-SV", "GP-DKL"]


def read(name):
    return pd.read_csv(ROOT / name, float_precision="round_trip")


d = read("grid_nauc_scores.csv").merge(
    read("grid_polar_ranks.csv"), on="cell_id", how="left", validate="one_to_one"
)
assert len(d) == 126 and np.isfinite(d[["r2_exact", "top10", "hf_best_lf_rank", *M]]).all().all()
assert np.array_equal(d.r2_exact.round(4), d.r2)
d["k"] = np.rint(d.top10 * 10).astype(int)
d["r"] = np.rint(d.r2 * 10) / 10
bins = d.groupby(["k", "r"])
assert (bins.ngroups, bins.size().max(), (bins.size() > 1).sum()) == (97, 3, 23)
# Post hoc example: the largest within-bin spread for NN-base.
spans = bins["NN-base"].max() - bins["NN-base"].min()
assert spans.idxmax() == (5, 0.5)
example = bins.get_group(spans.idxmax()).sort_values("r2_exact")
assert list(example.cell_id) == ["cell_113", "cell_10"]
assert list(example.hf_best_lf_rank) == [57, 3]
control = read("grid_single_fidelity.csv")
orig = read("grid_polar_original.csv")
assert control.seed.tolist() == list(range(42, 52))
assert orig.rho.eq(0.1).all() and orig.B.eq(50).all()
assert orig.top10.eq(1).all() and orig.r2.nunique() == 1 and orig.r2.min() > d.r2_exact.max()
runs = orig.pivot(index="seed", columns="model", values="nAUC")[M]
assert runs.index.tolist() == control.seed.tolist() and np.isfinite(runs).all().all()
actual = runs.mean()
s = control.SFGP.mean()
assert round(s, 3) == 0.129 and np.allclose(actual.round(3), [0.031, 0.050, 0.031, 0.065])
assert min(d[M].min()) >= 0 and max(d[M].max()) < 0.65
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.1,
        "pdf.fonttype": 42,
        "hatch.linewidth": 0.4,
        "svg.fonttype": "none",
        "axes.unicode_minus": True,
        "mathtext.default": "regular",
    }
)
ink = "#122b3e"
mid = "#425969"
soft = "#758996"
rule = "#bfccd3"
shade = "#f1f5f6"
blue = "#0B3D7A"
orange = "#AE4E26"
none = "#ecf0f2"
colors = ["#0B3D7A", "#2467B3", "#A6CDEE", "#FCE0D0", "#F2AA84", "#DC6E40", "#AE4E26", "#832E15"]
bounds = [0, 0.05, 0.10, s, 0.20, 0.30, 0.40, 0.50, 0.65]


def get(v):
    return colors[np.searchsorted(bounds[1:-1], v, side="right")]


def fg(v):
    r, g, b = to_rgb(get(v))
    lum = sum(
        [0.2126, 0.7152, 0.0722][i] * (a / 12.92 if a < 0.04045 else ((a + 0.055) / 1.055) ** 2.4)
        for i, a in enumerate([r, g, b])
    )
    return "#ffffff" if lum < 0.24 else "#132530"


w = 520
h = 426
marks = ("o", "s", "^", "D")
fig = plt.figure(figsize=(w / 72, h / 72), dpi=120, facecolor="white")
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0), frameon=False)
ax.axis("off")


def text(x, y, t, sz=7.2, c=ink, b=False, align="center", **kw):
    return ax.text(
        x,
        y,
        t,
        fontsize=sz,
        color=c,
        fontweight="bold" if b else "normal",
        va="center",
        ha=align,
        **kw,
    )


def rect(x, y, ww, hh, color, **kw):
    return ax.add_patch(Rectangle((x, y), ww, hh, facecolor=color, **kw))


def line(x, y, x2, y2, col=rule, lw=0.58, **kw):
    return ax.plot([x, x2], [y, y2], c=col, lw=lw, solid_capstyle="butt", **kw)


def dot(x, y, i, sz=3.05, c=mid):
    return ax.plot(
        [x],
        [y],
        ls="none",
        marker=marks[i],
        markersize=sz * (0.88 if i == 3 else 1),
        mec="none",
        mfc=c,
        clip_on=False,
    )


L = 44
DX = 45.6
DW = DX - 2.8
gpx = 7.6
R = L + DX * 9 + gpx
E = R + DW
Y = 61.8
DY = 16.5
DH = DY - 1.96
Z = Y + DY * 11 + 5.4


def strip(x, y, h, v):
    for i, val in enumerate(v):
        rect(x + i * DW / 4, y, DW / 4 - 0.30, h, get(val), lw=0)


def highlight(x, y):
    rect(x - 1.4, y - 1.14, DW + 2.5, DH + 2.28, "none", edgecolor=ink, lw=1.05, zorder=9)


def overview():
    text(6, 10.6, "a", 9.5, b=True, align="left")
    text(19, 10.6, "Search performance across 126 conditions", 9, b=True, align="left")
    text(
        510,
        10.6,
        "Polarizability     ·     B = 50     ·     10 paired seeds",
        7.2,
        mid,
        align="right",
    )
    for idx, m in enumerate(M):
        x = (73, 154, 235, 310)[idx]
        dot(x, 25, idx, 4, ink)
        text(x + 6, 25, m, 7.2, ink, False, "left")
    rect(394, 21, 12, 7.85, none, edgecolor=soft, hatch="//////", lw=0)
    text(411, 25, "No data", 7.2, mid, False, "left")
    text((L + R - gpx - 2.8) / 2, 37.3, r"Global LF–HF $R^2$ (bin centre)", 7.7, ink, True)
    text(10.5, Y + 5 * DY + DH / 2, "Top-10 overlap", 7.7, ink, True, rotation=90)
    for j in range(10):
        x = L + j * DX if j < 9 else R
        text(x + DW / 2, 46.9, f"{0.1 * (j + 1):.1f}" if j != 9 else "Mean", 7.2, ink, True)
        for k in range(4):
            dot(x + (k + 0.5) * DW / 4, 55.6, k)
    for row in range(11):
        k = 10 - row
        y = Y + row * DY
        text(L - 6, y + DH / 2, f"{k / 10:.1f}", 7.4, ink, True, "right")
        for j in range(9):
            x = L + j * DX
            q = d[(d.k == k) & (d.r == (j + 1) / 10)].sort_values("r2_exact")
            if len(q) == 0:
                rect(x, y, DW - 0.3, DH, none, edgecolor="#95a5b1", hatch="//////", lw=0)
            else:
                dy = (DH + 0.77) / len(q)
                for t, vals in enumerate(q[M].to_numpy()):
                    strip(x, y + t * dy, dy - 0.77, vals)
            if k == 5 and j == 4:
                highlight(x, y)
        strip(R, y, DH, d[d.k == k][M].mean())
    for j in range(9):
        strip(L + DX * j, Z, DH, d[d.r == (j + 1) / 10][M].mean())
    text(L - 6, Z + DH / 2, "Mean", 7.5, ink, True, "right")
    line(R - 5.1, 42, R - 5.1, Z - 5, soft, 0.6)
    line(22, Z - 3.9, E, Z - 3.9, soft, 0.6)
    text(
        16,
        275.2,
        "Each strip shows one condition. The 126 conditions yield 124 distinct LF rankings. Each condition has equal weight.",
        7.0,
        mid,
        False,
        "left",
    )


def legend():
    left = 92
    dx = 49.0
    H = 10
    y = 296
    text(12, y + H / 2, "Mean nAUC", 7.7, ink, True, "left")
    for i, col in enumerate(colors):
        rect(left + i * dx, y, dx - 0.4, H, col, linewidth=0)
    for i, lab in enumerate(["0", "0.05", "0.10", "0.129", "0.20", "0.30", "0.40", "0.50", "0.65"]):
        text(left + i * dx, y + H + 6.3, lab, 7.2, ink if i == 3 else mid, i == 3)
    x = left + 3 * dx
    text(left + (x - left) * 0.40, y - 6.7, "Lower than SFGP", 7.1, blue, True)
    text(x, y - 6.7, "SFGP", 7, ink, True)
    text((left + 8 * dx + x) * 0.5, y - 6.7, "Higher than SFGP", 7.1, orange, True)
    line(x - 0.2, y - 2, x - 0.2, y + H + 2, ink, 0.9)


def detail():
    text(6, 331, "b", 9.5, b=True, align="left")
    text(
        19,
        331,
        "Two rankings in the outlined bin and the original LF source",
        8.65,
        b=True,
        align="left",
    )
    text(510, 331, "SFGP   0.129", 7.5, ink, True, "right")
    yh = 347
    yt = 355
    dy = 19
    xs = [11, 100, 157, 216]
    start = 258
    dx = 63
    text(xs[0], yh, "LF source", 7.3, ink, True, "left")
    text(xs[1], yh, "Global R²", 7.2, ink, True)
    text(xs[2], yh, "Overlap", 7.1, ink, True)
    text(xs[3], yh, "LF rank¹", 7.1, ink, True)
    for i, m in enumerate(M):
        dot(start + dx * (i + 0.5) - 19, yh, i, 3.2, ink)
        text(start + dx * (i + 0.5) + 3.5, yh, m, 7.2, ink, True)
    for i, row in enumerate([example.iloc[0], example.iloc[1], actual]):
        yy = yt + i * dy
        if i < 2:
            text(xs[0], yy + dy / 2, ["Upper strip", "Lower strip"][i], 7.4, mid, False, "left")
            text(xs[1], yy + dy / 2, f"{row.r2_exact:.3f}", 7.6)
            text(xs[2], yy + dy / 2, f"{row.top10:.1f}", 7.6)
            text(xs[3], yy + dy / 2, str(int(row.hf_best_lf_rank)), 7.65, ink, True)
        else:
            rect(7, yy, start - 7, dy - 0.5, shade, lw=0)
            ax.plot([14], [yy + dy / 2], marker="*", color=ink, markersize=7)
            text(21, yy + dy / 2, "Original LF", 7.45, ink, True, "left")
            for j, v in enumerate([f"{orig.r2.iloc[0]:.3f}", "1.0", "2"]):
                text(xs[j + 1], yy + dy / 2, v, 7.65, ink, True)
        for j, m in enumerate(M):
            v = row[m]
            rect(start + j * dx, yy, dx - 0.8, dy - 0.6, get(v), lw=0)
            text(start + dx * (j + 0.5), yy + dy / 2, f"{v:.3f}", 7.7, fg(v), True)
        line(7, yy, start - 1, yy)
    text(
        10,
        419,
        "¹ LF rank of the HF optimum. The original Polarizability data are shown separately and do not enter the means in panel a.",
        6.7,
        mid,
        False,
        "left",
    )


if __name__ == "__main__":
    overview()
    legend()
    detail()
    fig.savefig(ROOT / "figures/figS2.pdf", facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)
