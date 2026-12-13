"""Scaling of the cost of fitting on the five matched benchmarks."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def draw(out):
    med = pd.read_csv(out / "fit_discovery.csv").rename(
        columns={"n_train": "N", "fit_flops": "fit"}
    )
    med["family"] = med.arm.str.split("-").str[0]
    assert (len(med), med.benchmark.nunique(), med.arm.nunique()) == (200, 5, 8)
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
    SALMON, BLUE = "#f2aa84", "#4e95d9"
    LABEL_FS, TICK_FS, LEG_FS = 13, 11, 11
    FAM = {"GP": (SALMON, "MFGPs"), "NN": (BLUE, "MFNNs")}
    IDEAL = {"GP": (3, r"ideal $\mathcal{O}(N^3)$"), "NN": (1, r"ideal $\mathcal{O}(N)$")}
    THEORY = {"GP": "", "NN": r"=\mathcal{O}(N)"}

    fig, ax = plt.subplots(1, 1, figsize=(9.2, 5.6))
    laws = {}
    R2 = {}
    nlo, nhi = float(med.N.min()), float(med.N.max())
    xline = np.array([nlo, nhi])

    for fam, (col, lab) in FAM.items():
        g = med[med.family == fam]
        ax.scatter(g.N, g.fit, s=18, c=col, alpha=0.28, edgecolors="none", zorder=2)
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
            label=rf"{lab}:  $k_N={kN:.2f}$" + extra,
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

    trans = ax.get_xaxis_transform()
    ax.axvline(Nx, color="0.4", ls=(0, (5, 4)), lw=1.4, zorder=3)
    ax.scatter([Nx], [yx], s=72, c="white", edgecolors="0.15", linewidths=1.6, zorder=6)
    ax.text(
        Nx,
        0.135,
        rf"break-even  $N\approx{Nx:.0f}$",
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
        "MFGPs cheaper",
        transform=trans,
        ha="right",
        va="bottom",
        fontsize=9.5,
        color=SALMON,
    )
    ax.text(
        Nx * 1.14,
        0.045,
        "MFNNs cheaper",
        transform=trans,
        ha="left",
        va="bottom",
        fontsize=9.5,
        color=BLUE,
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(nlo * 0.82, nhi * 2.2)
    ax.set_xlabel(r"Training-set size  $N$  (high- + low-fidelity points)", fontsize=LABEL_FS)
    ax.set_ylabel("Surrogate-fit compute  (FLOPs)", fontsize=LABEL_FS)
    ax.set_ylim(bottom=med.fit.min() * 0.066)
    ax.legend(fontsize=LEG_FS, loc="upper left", frameon=True, framealpha=1.0, edgecolor="0.8")
    ax.grid(True, which="both", alpha=0.22, lw=0.5)
    ax.tick_params(labelsize=TICK_FS)
    plt.tight_layout()

    fig.savefig(out / "figure5.pdf")
    plt.close(fig)
