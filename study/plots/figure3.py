"""Search progress on the controlled Polarizability grid."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle
from scipy.stats import spearmanr

from ..metrics import GP, SURROGATES

names = SURROGATES
comparators = GP


def draw(out):

    man = pd.read_csv(out / "grid_nauc_scores.csv", float_precision="round_trip")
    assert man.cell_id.is_unique and len(man) == 126
    a = man[names].to_numpy()
    u = a[:, 5:] - a[:, 0:1]
    assert np.isfinite(a).all()

    def wt(d):
        return [int((d > 1e-12).sum()), int((abs(d) <= 1e-12).sum()), int((d < -1e-12).sum())]

    def rho(d):
        return [float(spearmanr(d, z).statistic) for z in (man.top10, man.r2)]

    # First correlate the 126 condition means of each surrogate with each axis.
    # Average the eight coefficients with equal weights before rounding for display.
    mean_rho = np.mean([rho(scores) for scores in a.T], axis=0)
    print("Fig. 3a mean Spearman correlations (top-10, R²)", mean_rho)
    axis_labels = ("top-10", "$R^2$")
    ARMS8 = names
    R2B = np.round(np.arange(0.1, 0.91, 0.1), 2)
    T10 = np.round(np.arange(0.0, 1.01, 0.1), 2)
    G = man[["r2", "top10"]].copy()
    G["ri"] = np.clip(np.round((G.r2 - 0.1) / 0.1).astype(int), 0, 8)
    G["ti"] = np.round(G.top10 * 10).astype(int)
    for j, m in enumerate(ARMS8):
        G["score_" + m] = a[:, j]
    grid_stats = {}
    COMPS = []
    mats = []
    for k, letter in enumerate("cde"):
        title = "NN-base vs " + comparators[k]
        COMPS.append((letter, title))
        G[letter] = u[:, k]
        M = np.full((11, 9), np.nan)
        for (ti, ri), part in G.groupby(["ti", "ri"]):
            M[ti, ri] = part[letter].mean()
        assert np.isfinite(M).sum() == 97
        mats.append(M)
        grid_stats[title] = dict(
            zip(["wins", "ties", "losses", "rho_top10", "rho_r2"], wt(u[:, k]) + rho(u[:, k]))
        )
    vmax = np.nanmax(np.abs(mats))

    def prof(col_k, grp_col, vals):
        out = []
        for idx_v, v in enumerate(vals):
            sub = G[G[grp_col] == idx_v][col_k]
            out.append(
                (v, sub.mean(), sub.std(ddof=1) / np.sqrt(len(sub)) if len(sub) > 1 else 0.0)
            )
        return pd.DataFrame(out, columns=["x", "m", "se"])

    # Match the type, line styles, colours and hatching of the final-regret figure.
    C_AGR, C_R2 = "#2a9d8f", "#4b5563"
    CMAP = LinearSegmentedColormap.from_list("gp_tl", ["#b5532e", "#f7f7f5", "#0b3d7a"])
    NODATA = dict(facecolor="#e4e4e1", edgecolor="#8c8c8c", hatch="////", linewidth=0)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.0,
            "axes.linewidth": 0.55,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.2,
            "ytick.major.size": 2.2,
            "hatch.linewidth": 0.45,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    TICK, LAB, TITLE, LETTER, LEG, NOTE = 7.2, 8.0, 8.4, 10.0, 7.2, 7.0

    # All positions are in mm at double-column print width. Match columns in rows b and c–e.
    width, height = 171.0, 145.0
    fig = plt.figure(figsize=(width / 25.4, height / 25.4))
    left, right = 19.0, 148.0

    def axes_row(n, y, h, gap):
        w = (right - left - (n - 1) * gap) / n
        return [
            fig.add_axes([(left + k * (w + gap)) / width, y / height, w / width, h / height])
            for k in range(n)
        ]

    def letter(x, y, txt):
        fig.text(
            x / width, y / height, txt, fontsize=LETTER, fontweight="bold", va="center", ha="left"
        )

    ax_arm = axes_row(2, 115, 26, 9.5)
    ax_mid = axes_row(3, 64, 27.5, 6.5)
    ax_map = axes_row(3, 10, 34.5, 6.5)
    letter(2.0, 141.5, "a")
    letter(2.0, 101.0, "b")

    # Panel a: nAUC of each surrogate against each axis
    ARM_STYLE = {
        "NN-base": ("#0b3d7a", 1.5, "-"),
        "NN-PtJ": ("#7fa6d6", 0.8, "-"),
        "NN-E2E": ("#7fa6d6", 0.8, "--"),
        "NN-SPS": ("#7fa6d6", 0.8, ":"),
        "NN-MMD": ("#7fa6d6", 0.8, "-."),
        "GP-base": ("#b5532e", 1.5, "-"),
        "GP-SV": ("#e3a587", 0.8, "-"),
        "GP-DKL": ("#e3a587", 0.8, "--"),
    }
    arm_hi = 0.0
    for c, (grp_col, vals, xlab) in enumerate(
        [
            ("ti", T10, "top-10 overlap"),
            ("ri", R2B, "global LF–HF $R^2$"),
        ]
    ):
        axa = ax_arm[c]
        for arm in ARMS8:
            colr, lw, ls = ARM_STYLE[arm]
            P = prof("score_" + arm, grp_col, vals)
            axa.plot(P.x, P.m, ls, color=colr, lw=lw, label=arm, zorder=3 if lw > 1 else 2)
            arm_hi = max(arm_hi, float(P.m.max()))
        axa.text(
            0.98,
            0.88,
            f"mean ρ({axis_labels[c]}) {mean_rho[c]:+.2f}",
            transform=axa.transAxes,
            ha="right",
            va="baseline",
            fontsize=NOTE,
            color="#444444",
        )
        axa.set_xlim(-0.04, 1.04)
        axa.set_xticks([0.0, 0.5, 1.0])
        axa.set_xticklabels(["0.0", "0.5", "1.0"], fontsize=TICK)
        axa.set_xlabel(xlab, fontsize=LAB, labelpad=2.5)
        axa.tick_params(labelsize=TICK, pad=1.8)
        for sp in ("top", "right"):
            axa.spines[sp].set_visible(False)
        if c == 0:
            axa.set_ylabel("nAUC", fontsize=LAB, labelpad=2.5)
        else:
            axa.set_yticklabels([])
    for axa in ax_arm:
        axa.set_ylim(-0.006, arm_hi * 1.08)
    ha_, la_ = ax_arm[0].get_legend_handles_labels()
    arm_pos = ax_arm[1].get_position()
    fig.legend(
        ha_,
        la_,
        fontsize=7.0,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.882, arm_pos.y1 + 0.004),
        handlelength=1.8,
        labelspacing=0.28,
        borderaxespad=0,
    )

    # Panel b: positive margins indicate lower nAUC for NN-base.
    prof_ylim = (-0.13, 0.212)
    for c, (let, title) in enumerate(COMPS):
        st = grid_stats[title]
        ax2 = ax_mid[c]
        ax2.set_title(comparators[c], fontsize=TITLE, pad=3)
        for grp_col, vals, colr, lab in [
            ("ti", T10, C_AGR, "vs top-10 overlap (mean over $R^2$)"),
            ("ri", R2B, C_R2, "vs global $R^2$ (mean over top-10 overlap)"),
        ]:
            P = prof(let, grp_col, vals)
            assert (P.m - P.se).min() >= prof_ylim[0] and (P.m + P.se).max() <= prof_ylim[1]
            ax2.fill_between(P.x, P.m - P.se, P.m + P.se, color=colr, alpha=0.18, lw=0)
            ax2.plot(P.x, P.m, "-o", color=colr, lw=1.1, ms=2.3, label=lab)
        ax2.axhline(0, color="#888888", lw=0.65)
        ax2.set_xlim(-0.04, 1.04)
        ax2.set_ylim(*prof_ylim)
        ax2.set_yticks([-0.10, -0.05, 0.00, 0.05, 0.10, 0.15, 0.20])
        ax2.set_xticks([0.0, 0.5, 1.0])
        ax2.set_xticklabels(["0.0", "0.5", "1.0"], fontsize=TICK)
        ax2.set_xlabel("top-10 overlap or $R^2$", fontsize=LAB, labelpad=2.5)
        if c == 0:
            ax2.set_ylabel("nAUC advantage\nof NN-base", fontsize=LAB, labelpad=2.5)
        else:
            ax2.set_yticklabels([])
        ax2.tick_params(labelsize=TICK, pad=1.8)
        for sp in ("top", "right"):
            ax2.spines[sp].set_visible(False)
        ax2.text(
            0.98,
            0.96,
            f"ρ(top-10) {st['rho_top10']:+.2f}\nρ($R^2$) {st['rho_r2']:+.2f}",
            transform=ax2.transAxes,
            ha="right",
            va="top",
            fontsize=NOTE,
            color="#444444",
        )

    hl, ll = ax_mid[0].get_legend_handles_labels()
    fig.legend(
        hl,
        ll,
        fontsize=LEG,
        frameon=False,
        loc="center",
        bbox_to_anchor=(0.49, 101.0 / height),
        ncol=2,
        handlelength=1.8,
        columnspacing=1.2,
        borderaxespad=0,
    )

    # Panels c–e: the same three signed margins, binned along both axes.
    ims = []
    for c, ((let, title), M) in enumerate(zip(COMPS, mats)):
        ax = ax_map[c]
        im = ax.imshow(
            M,
            origin="lower",
            cmap=CMAP,
            vmin=-vmax,
            vmax=vmax,
            aspect="auto",
            extent=(0.05, 0.95, -0.05, 1.05),
            interpolation="nearest",
        )
        ims.append(im)
        for ti, ri in zip(*np.where(np.isnan(M))):
            ax.add_patch(Rectangle((0.05 + 0.1 * ri, -0.05 + 0.1 * ti), 0.1, 0.1, **NODATA))
        ax.set_xticks(R2B)
        ax.set_xticklabels(
            [f"{v:.1f}" if i % 2 == 0 else "" for i, v in enumerate(R2B)], fontsize=TICK
        )
        ax.set_yticks(T10)
        ax.set_yticklabels([f"{v:.1f}" for v in T10] if c == 0 else [], fontsize=TICK)
        ax.tick_params(pad=1.8)
        ax.set_xlabel("global LF–HF $R^2$", fontsize=LAB, labelpad=2.5)
        if c == 0:
            ax.set_ylabel("top-10 overlap", fontsize=LAB, labelpad=3)
        ax.set_title(title, fontsize=TITLE, pad=13)
        letter(2.0 if c == 0 else ax.get_position().x0 * width - 3.4, 50.0, let)
        st = grid_stats[title]
        ax.text(
            0.5,
            1.018,
            f"W {st['wins']} · T {st['ties']} · L {st['losses']}",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=NOTE,
            color="#444444",
        )

    # Shared colorbar on the right + 'no data' hatched key cleanly below it
    top_pos = ax_map[-1].get_position()
    cax = fig.add_axes([0.888, top_pos.y0, 0.017, top_pos.height])
    cb = fig.colorbar(ims[0], cax=cax)
    cb.ax.tick_params(labelsize=TICK, length=2.2, width=0.55, pad=1.8)
    cb.outline.set_linewidth(0.55)
    cb.set_label("nAUC advantage", fontsize=LAB, labelpad=2.2)

    fig.legend(
        handles=[Patch(label="no data", **NODATA)],
        loc="upper left",
        bbox_to_anchor=(0.883, top_pos.y0 - 0.031),
        fontsize=7.0,
        frameon=False,
        handlelength=1.25,
        handleheight=0.95,
        handletextpad=0.45,
        borderaxespad=0,
    )

    fig.savefig(out / "figure3.pdf")
    plt.close(fig)
