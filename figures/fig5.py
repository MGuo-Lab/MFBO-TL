"""Fitting cost of the four surrogates on the nine matched benchmarks."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(sys.argv[1])


def main():
    med = pd.read_csv(HERE / "fit_discovery.csv").rename(
        columns={"n_train": "N", "fit_flops": "fit"}
    )
    med["family"] = med.arm.str.split("-").str[0]
    assert (len(med), med.benchmark.nunique(), med.arm.nunique()) == (180, 9, 4)
    assert med.groupby(["benchmark", "arm"]).size().eq(5).all()

    def family_slopes(df):
        ly = np.log10(df.fit.values)
        dummies = pd.get_dummies(df.arm).values.astype(float)
        A = np.column_stack([dummies, np.log10(df.N.values)])
        coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
        pred = A @ coef
        ss_res = float(np.sum((ly - pred) ** 2))
        ss_tot = float(np.sum((ly - ly.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        return float(coef[-1]), r2

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    SALMON, BLUE = "#d8764e", "#2467b3"
    LABEL_FS, TICK_FS, LEG_FS = 13, 11, 11
    FAM = {"GP": (SALMON, "MFGPs"), "NN": (BLUE, "NN-base")}
    IDEAL = {"GP": (3, r"reference $\mathcal{O}(N^3)$"), "NN": (1, r"reference $\mathcal{O}(N)$")}
    THEORY = {"GP": "", "NN": ""}

    fig, ax = plt.subplots(1, 1, figsize=(9.2, 5.6))
    laws = {}
    R2 = {}
    nlo, nhi = float(med.N.min()), float(med.N.max())
    xline = np.array([nlo, nhi])

    for fam, (col, lab) in FAM.items():
        g = med[med.family == fam]
        for m, sub in g.groupby("arm"):
            mk, cc = {
                "NN-base": ("o", "#0b3d7a"),
                "GP-base": ("s", "#ae4e26"),
                "GP-SV": ("^", "#ed9d6c"),
                "GP-DKL": ("D", "#dc6e40"),
            }[m]
            ax.scatter(
                sub.N,
                sub.fit,
                s=22,
                marker=mk,
                c=cc,
                label=m,
                alpha=0.73,
                edgecolors="white",
                linewidths=0.32,
                zorder=5,
            )
        kN, r2N = family_slopes(g)
        xc = 10 ** float(np.mean(np.log10(g.N.values)))
        yc = 10 ** float(np.mean(np.log10(g.fit.values)))
        laws[fam] = (kN, xc, yc)
        R2[fam] = r2N
        extra = rf"  (${THEORY[fam]}$)" if THEORY[fam] else ""
        ax.plot(
            xline,
            yc * (xline / xc) ** kN,
            color=col,
            lw=2.8,
            zorder=4,
            label=rf"{lab}   $k_N={kN:.2f}$" + extra,
        )
        p_exp, txt = IDEAL[fam]
        xref = np.array([xc, nhi])
        ax.plot(xref, yc * (xref / xc) ** p_exp, color="0.45", lw=1.2, ls=(0, (4, 3)), zorder=5)
        ax.text(nhi, yc * (nhi / xc) ** p_exp, "  " + txt, color="0.4", fontsize=10, va="center")

    (kG, xcG, ycG), (kT, xcT, ycT) = laws["GP"], laws["NN"]
    logNx = ((np.log10(ycT) - kT * np.log10(xcT)) - (np.log10(ycG) - kG * np.log10(xcG))) / (
        kG - kT
    )
    Nx = 10**logNx
    yx = ycG * (Nx / xcG) ** kG
    ratio100 = (ycG * (100.0 / xcG) ** kG) / (ycT * (100.0 / xcT) ** kT)
    ratio200 = (ycG * (200.0 / xcG) ** kG) / (ycT * (200.0 / xcT) ** kT)

    trans = ax.get_xaxis_transform()
    ax.axvline(Nx, color="0.4", ls=(0, (5, 4)), lw=1.4, zorder=3)
    ax.scatter([Nx], [yx], s=72, c="white", edgecolors="0.15", linewidths=1.6, zorder=6)
    ax.text(
        Nx,
        0.135,
        rf"crossover  $N\approx{Nx:.0f}$",
        transform=trans,
        ha="center",
        va="bottom",
        fontsize=10.5,
        color="0.15",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6", alpha=0.95),
    )
    ax.text(
        Nx / 1.14,
        0.045,
        "Lower MFGP curve",
        transform=trans,
        ha="right",
        va="bottom",
        fontsize=9.5,
        color=SALMON,
    )
    ax.text(
        Nx * 1.14,
        0.045,
        "Lower NN-base curve",
        transform=trans,
        ha="left",
        va="bottom",
        fontsize=9.5,
        color=BLUE,
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(nlo * 0.82, nhi * 2.2)
    ax.set_xlabel(r"Training-set size  $N$  (HF and LF observations)", fontsize=LABEL_FS)
    ax.set_ylabel("Operations per fit (FLOPs)", fontsize=LABEL_FS)
    ax.set_ylim(bottom=med.fit.min() * 0.066)
    keys, labels = ax.get_legend_handles_labels()

    def legend(ids, where, ncol):
        return ax.legend(
            [keys[i] for i in ids],
            [labels[i] for i in ids],
            fontsize=LEG_FS - 1,
            loc=where,
            ncol=ncol,
            handlelength=1.9,
            columnspacing=0.7,
            handletextpad=0.4,
            framealpha=0.97,
            edgecolor="0.86",
        )

    first = legend([3, 5], "upper left", 1)
    ax.add_artist(first)
    legend([4, 0, 2, 1], "lower right", 2)
    ax.grid(True, which="both", alpha=0.14, lw=0.45)
    ax.tick_params(labelsize=TICK_FS)
    plt.tight_layout()

    assert 0 < Nx and ratio200 > 0 and ratio100 > 0
    fig.savefig(HERE / "figures/fig5.pdf", facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
