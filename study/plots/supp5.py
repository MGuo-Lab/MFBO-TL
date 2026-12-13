"""Sensitivity to replacing nAUC with final simple regret."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle

from ..metrics import SURROGATES


def draw(out):
    man = pd.read_csv(out / "grid_final_scores.csv", float_precision="round_trip").set_index(
        "cell_id"
    )
    gm = man[SURROGATES]
    COMPS = [
        ("b", "NN-base vs GP-base", ["NN-base"], ["GP-base"]),
        ("c", "NN-base vs GP variants", ["NN-base"], ["GP-DKL", "GP-SV"]),
    ]

    R2B = np.round(np.arange(0.1, 0.91, 0.1), 2)
    T10 = np.round(np.arange(0.0, 1.01, 0.1), 2)
    G = man[["r2", "top10"]].copy()
    G["ri"] = np.clip(np.round((G.r2 - 0.1) / 0.1).astype(int), 0, 8)
    G["ti"] = np.round(G.top10 * 10).astype(int)

    mats = []
    grid_stats = {}
    for let, title, f1, f2 in COMPS:
        adv = (gm[f2].min(axis=1) - gm[f1].min(axis=1)).reindex(G.index)
        G[let] = adv
        M = np.full((11, 9), np.nan)
        for (ti, ri), sub in G.groupby(["ti", "ri"]):
            M[ti, ri] = sub[let].mean()
        mats.append(M)
        pos = int((adv > 1e-12).sum())
        tie = int((adv.abs() <= 1e-12).sum())
        neg = int((adv < -1e-12).sum())
        grid_stats[title] = dict(
            wins=pos,
            ties=tie,
            losses=neg,
            mean=float(adv.mean()),
            rho_top10=float(adv.corr(G.top10, method="spearman")),
            rho_r2=float(adv.corr(G.r2, method="spearman")),
        )

    ARMS8 = SURROGATES
    for arm in ARMS8:
        G["fr_" + arm] = gm[arm]
    # Same scale for the two panels and the original final-regret comparison.
    vmax = max(0.2593, max(float(np.nanmax(np.abs(m))) for m in mats))

    def prof(col_k, grp_col, vals):
        out = []
        for idx_v, v in enumerate(vals):
            sub = G[G[grp_col] == idx_v][col_k]
            out.append(
                (v, sub.mean(), sub.std(ddof=1) / np.sqrt(len(sub)) if len(sub) > 1 else 0.0)
            )
        return pd.DataFrame(out, columns=["x", "m", "se"])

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

    # Physical dimensions let the web and print versions use the full two-column measure.
    fig = plt.figure(figsize=(171 / 25.4, 138 / 25.4))
    gs = fig.add_gridspec(
        3,
        2,
        height_ratios=[24, 38, 24],
        hspace=0.65,
        wspace=0.16,
        left=20 / 171,
        right=145 / 171,
        top=132 / 138,
        bottom=10 / 138,
    )
    ax_arm = [fig.add_subplot(gs[0, c]) for c in range(2)]
    ax_top = [fig.add_subplot(gs[1, c]) for c in range(2)]
    ax_bot = [fig.add_subplot(gs[2, c]) for c in range(2)]

    # Panel a: final regret of each surrogate against each axis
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
            P = prof("fr_" + arm, grp_col, vals)
            axa.plot(P.x, P.m, ls, color=colr, lw=lw, label=arm, zorder=3 if lw > 1 else 2)
            arm_hi = max(arm_hi, float(P.m.max()))
        axa.set_xlim(-0.04, 1.04)
        axa.set_xticks([0.0, 0.5, 1.0])
        axa.set_xticklabels(["0.0", "0.5", "1.0"], fontsize=TICK)
        axa.set_xlabel(xlab, fontsize=LAB, labelpad=2.5)
        axa.tick_params(labelsize=TICK, pad=1.8)
        for sp in ("top", "right"):
            axa.spines[sp].set_visible(False)
        if c == 0:
            axa.set_ylabel("final regret", fontsize=LAB, labelpad=2.5)
            axa.text(
                -0.19,
                1.04,
                "a",
                transform=axa.transAxes,
                fontsize=LETTER,
                fontweight="bold",
                va="bottom",
                ha="left",
            )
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
        bbox_to_anchor=(0.866, arm_pos.y1 + 0.004),
        handlelength=1.8,
        labelspacing=0.20,
        borderaxespad=0,
    )

    # Compute common y-range for profile row (spans both positive panel a and negative panel b)
    p_lo, p_hi = 0.0, 0.0
    for let, *_ in COMPS:
        for grp_col, vals in [("ti", T10), ("ri", R2B)]:
            P = prof(let, grp_col, vals)
            p_lo = min(p_lo, float((P.m - P.se).min()))
            p_hi = max(p_hi, float((P.m + P.se).max()))
    pad_y = 0.12 * (p_hi - p_lo)
    prof_ylim = (min(-0.068, p_lo - pad_y * 0.75), max(0.165, p_hi + pad_y * 1.0))

    ims = []
    for c, ((let, title, f1, f2), M) in enumerate(zip(COMPS, mats)):
        ax = ax_top[c]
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
        ax.text(
            -0.19 if c == 0 else -0.10,
            1.105,
            let,
            transform=ax.transAxes,
            fontsize=LETTER,
            fontweight="bold",
            va="bottom",
            ha="left",
        )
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

        ax2 = ax_bot[c]
        if c == 0:
            ax2.text(
                -0.19,
                1.03,
                "d",
                transform=ax2.transAxes,
                fontsize=LETTER,
                fontweight="bold",
                va="bottom",
                ha="left",
            )
        for grp_col, vals, colr, lab in [
            ("ti", T10, C_AGR, "vs top-10 overlap (mean over $R^2$)"),
            ("ri", R2B, C_R2, "vs global $R^2$ (mean over top-10 overlap)"),
        ]:
            P = prof(let, grp_col, vals)
            ax2.fill_between(P.x, P.m - P.se, P.m + P.se, color=colr, alpha=0.18, lw=0)
            ax2.plot(P.x, P.m, "-o", color=colr, lw=1.1, ms=2.3, label=lab)
        ax2.axhline(0, color="#888888", lw=0.65)
        ax2.set_xlim(-0.04, 1.04)
        ax2.set_ylim(*prof_ylim)
        ax2.set_yticks([-0.05, 0.00, 0.05, 0.10, 0.15])
        ax2.set_xticks([0.0, 0.5, 1.0])
        ax2.set_xticklabels(["0.0", "0.5", "1.0"], fontsize=TICK)
        ax2.set_xlabel("top-10 overlap or $R^2$", fontsize=LAB, labelpad=2.5)
        if c == 0:
            ax2.set_ylabel("advantage\n(mean ± s.e.)", fontsize=LAB, labelpad=2.5)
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

    # Shared colorbar on the right + 'no data' hatched key cleanly below it
    top_pos = ax_top[1].get_position()
    cax = fig.add_axes([0.870, top_pos.y0, 0.017, top_pos.height])
    cb = fig.colorbar(ims[0], cax=cax)
    cb.ax.tick_params(labelsize=TICK, length=2.2, width=0.55, pad=1.8)
    cb.outline.set_linewidth(0.55)
    cb.set_label("final-regret advantage", fontsize=LAB, labelpad=3.5)

    fig.legend(
        handles=[Patch(label="no data", **NODATA)],
        loc="upper left",
        bbox_to_anchor=(0.865, top_pos.y0 - 0.031),
        fontsize=7.0,
        frameon=False,
        handlelength=1.25,
        handleheight=0.95,
        handletextpad=0.45,
        borderaxespad=0,
    )

    hl, ll = ax_bot[0].get_legend_handles_labels()
    bot_pos = ax_bot[0].get_position()
    fig.legend(
        hl,
        ll,
        fontsize=LEG,
        frameon=False,
        loc="center",
        bbox_to_anchor=(0.48, bot_pos.y1 + 0.045),
        ncol=2,
        handlelength=1.8,
        columnspacing=1.2,
        borderaxespad=0,
    )
    fig.savefig(out / "supp_figure5.pdf")
    plt.close(fig)
