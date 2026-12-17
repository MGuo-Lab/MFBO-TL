"""Shared series encodings for Figs. 2–4."""

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Preserve keys in saved histories. Short names live only in the legends.
MF = ("NN-base", "GP-base", "GP-SV", "GP-DKL")
SF = ("SFGP", "Random HF")
NAMES = {m: ("Random" if m == "Random HF" else m) for m in MF + SF}
# Colour, dashes, point width. Baselines use neutral colours and distinct dash patterns.
STYLE = {
    "NN-base": ("#0B3D7A", "-", 1.30),
    "GP-base": ("#AE4E26", "-", 1.20),
    "GP-SV": ("#ED9D6C", (0, (1.15, 1.15)), 1.15),
    "GP-DKL": ("#DC6E40", (0, (4.0, 1.55)), 1.10),
    "SFGP": ("#222222", (0, (4.4, 2.4)), 1.10),
    "Random HF": ("#636363", (0, (1.0, 1.6)), 1.10),
}
MARKERS = dict(zip(MF, ("o", "s", "^", "D")))


def line_style(name):
    color, ls, width = STYLE[name]
    return dict(color=color, linestyle=ls, linewidth=width)


def key(name, bar=False, text=None):
    label = text or NAMES[name]
    if bar:
        return Patch(facecolor=STYLE[name][0], label=label)
    return Line2D([], [], label=label, **line_style(name))
