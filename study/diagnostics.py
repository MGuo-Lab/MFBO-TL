"""Controlled LF experiments, frozen predictions and operation counts."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .analysis import NN, ci, fmt, interval, wide, write
from .records import (
    ARCHIVE,
    BASELINES,
    DATA,
    GP,
    MAIN,
    OTHER,
    PRIMARY,
    history,
    label,
    targets,
)


def ranking(data, out):
    man = pd.read_csv(DATA / "grid_manifest.csv").set_index("cell_id")
    h, l = targets("Polarizability")
    top = np.argsort(h, kind="stable")[:10]
    ranks = []
    first = {}
    for p in man.index:
        hf, lf = targets(p)
        np.testing.assert_allclose(hf, h, atol=1e-12, rtol=0)
        order = np.argsort(lf, kind="stable")
        rank = np.argsort(order)[top[0]] + 1
        overlap = np.intersect1d(top, order[:10]).size / 10
        r2 = np.corrcoef(hf, lf)[0, 1] ** 2
        if np.round(r2, 4) != man.at[p, "r2"] or overlap != man.at[p, "top10"]:
            raise ValueError("Invalid LF condition " + p)
        ranks.append([p, r2, rank, first.setdefault(order.tobytes(), p)])
    if len(first) != 124:
        raise ValueError("Expected 124 distinct rankings")
    q = pd.DataFrame(ranks, columns=["cell_id", "r2_exact", "hf_best_lf_rank", "first_case"])
    q.to_csv(out / "grid_polar_ranks.csv", index=False)
    names = [NN, *OTHER, *GP]
    scores = wide(data, "grid")[names]
    final = wide(data, "grid", "final")[names] / np.ptp(h)
    means = scores.groupby("pool").mean().loc[man.index]
    raw = scores.groupby("seed").mean()
    # The manuscript uses four-decimal manifest R² for the rank statistics.
    x = man[["top10", "r2"]].join(means)
    x.to_csv(out / "grid_nauc_scores.csv")
    rows = []
    detail = []
    for m in names:
        gap = means[m] - means[NN]
        rho = lambda y, z: spearmanr(y, z).statistic
        res = [
            m,
            fmt(means[m].mean(), 4),
            fmt(final[m].mean(), 4),
            fmt(rho(means[m], x.top10), 2),
            fmt(rho(means[m], x.r2), 2),
        ]
        if m in GP:
            res += [fmt(rho(gap, x.top10), 2), interval(ci(raw[m] - raw[NN]), 4)]
        else:
            res += ["--", "--"]
        rows.append(res)
        for group, idx in [("All", x.index), ("Unique", list(first.values()))]:
            detail.append(
                [
                    group,
                    m,
                    rho(means.loc[idx, m], x.loc[idx, "top10"]),
                    rho(means.loc[idx, m], x.loc[idx, "r2"]),
                    sum(gap.loc[idx] > 1e-12),
                    sum((means.loc[idx, PRIMARY].idxmin(axis=1) == m) & (x.loc[idx, "top10"] == 1)),
                ]
            )
    write(
        out,
        "table_s6",
        rows,
        [
            "Surrogate",
            "nAUC",
            "Final regret",
            "r_s (top 10)",
            "r_s (R2)",
            "r_s (delta, top 10)",
            "delta [95% CI]",
        ],
    )
    write(
        out,
        "ranking",
        detail,
        ["Group", "model", "r_overlap", "r_R2", "NN ahead", "leader at full overlap"],
    )
    for col in ["r2", "top10"]:
        grouped = means.groupby(x[col].round(1))
        grouped.mean().assign(conditions=grouped.size()).to_csv(out / ("by_" + col + ".csv"))
    ref = wide(data, "reference").droplevel("pool")
    ref[BASELINES].rename(columns={"Random HF": "Random"}).to_csv(out / "grid_single_fidelity.csv")
    # Source quality at fixed rounded R2 and performance relative to SFGP.
    bins = x.assign(bin=x.r2.round(1), faster=x[NN] < ref.SFGP.mean())
    bins.groupby(["bin", "faster"]).agg(
        conditions=(NN, "size"), nAUC=(NN, "mean"), overlap=("top10", "mean")
    ).to_csv(out / "grid_vs_sfgp.csv")
    orig = ref[PRIMARY].reset_index().melt(id_vars="seed", value_name="nAUC")
    orig["B"] = 50
    orig["rho"] = 0.1
    orig["top10"] = len(set(top) & set(np.argsort(l)[:10])) / 10
    orig["r2"] = np.corrcoef(h, l)[0, 1] ** 2
    orig.to_csv(out / "grid_polar_original.csv", index=False)
    print(
        "Polarizability:",
        len(x),
        "conditions,",
        len(first),
        "rankings. NN-base ahead of GP-base, GP-SV, GP-DKL:",
        [int(sum(means[m] > means[NN])) for m in GP],
    )


def shear(out):
    from benchmarks.elastic_modulus import SOURCES, read_shared

    shared = read_shared()
    chem = pd.read_csv(DATA / "elastic_index.csv")
    agg = shared.groupby("formula", sort=True)
    vals = agg.mean()
    if len(shared) != 10710 or len(chem) != 9495 or not np.array_equal(vals.index, chem.formula):
        raise ValueError("Composition mismatch")
    np.testing.assert_array_equal(agg.size(), chem.n_structures)
    members = agg["dft_G"].apply(lambda x: "|".join(map(str, x.index)))
    np.testing.assert_array_equal(members, chem.structure_ids)
    sources = MAIN[6:]
    for p, s in zip(sources, SOURCES):
        np.testing.assert_allclose(-targets(p), [vals.dft_G, vals[s]], rtol=1e-12)
    vals.to_csv(out / "composition_means.csv")
    x = np.load(DATA / "features.npz")[sources[0]]
    top = np.argsort(-vals.dft_G.to_numpy())[:2]
    np.testing.assert_array_equal(chem.formula.iloc[top], ["BeCN2", "WC"])
    rows = []
    for j in top:
        order = np.argsort(np.linalg.norm(x - x[j], axis=1))[1:]
        for k in (5, 10, 20):
            for p in sources:
                rows.append([chem.formula[j], k, p, -targets(p)[1, order[:k]].mean()])
    write(out, "neighbours", rows, ["formula", "k", "source", "mean GPa"])
    # State by state, verify the recorded HF decisions and unseen mask before swapping LF.
    frozen = pd.read_csv(ARCHIVE / "frozen.csv")
    actual = frozen[frozen.design == frozen.LF]
    np.testing.assert_array_equal(actual.observed, actual.predicted)
    check = []
    hits = []
    for r, ids, hi in history():
        if r.suite != "benchmark" or r.pool not in sources or r.model not in [NN, "GP-SV"]:
            continue
        hits.append([r.pool, r.seed, r.model, *[int(j in ids[hi]) for j in top]])
        if r.model != NN:
            continue
        for i, j in enumerate(np.flatnonzero(hi)[2:], 1):
            check.append([r.pool[8:], r.seed, i, ids[j], int(not np.isin(top, ids[:j]).any())])
    ref = pd.DataFrame(check, columns=["design", "seed", "decision", "observed", "target_unseen"])
    match = frozen.merge(ref, validate="many_to_one")
    if len(match) != 4680 or len(check) != 1560:
        raise ValueError("Frozen decision mismatch")
    pd.DataFrame(hits, columns=["pool", "seed", "model", "BeCN2", "WC"]).groupby(["pool", "model"])[
        ["BeCN2", "WC"]
    ].sum().to_csv(out / "elastic_hits.csv")
    z = frozen.loc[frozen.target_unseen == 1].copy()
    z["wc_higher"] = (z.WC_mu > z.BeCN2_mu).astype(int)
    rates = z.groupby(["seed", "LF"]).wc_higher.mean().unstack()
    rates.to_csv(out / "frozen_comparison.csv")
    delta = ci(rates.MatterSim - rates.CHGNet)
    write(
        out,
        "frozen_summary",
        [[len(z) // 3, *rates[["CHGNet", "SevenNet", "MatterSim"]].mean(), *delta]],
        ["states", "CHGNet", "SevenNet", "MatterSim", "MatterSim minus CHGNet", "lower", "upper"],
    )
    print(
        f"Shear: {len(shared):,} structures, {len(chem):,} compositions, {len(check):,} paired decisions, {len(z) // 3} unseen."
    )


def profiles(out):
    d = pd.read_csv(ARCHIVE / "profiles.csv")
    key = ["pool", "model", "stage"]
    if (
        len(d) != 7200
        or d.duplicated(key + ["seed"]).any()
        or not d.groupby(key).size().eq(40).all()
        or not d.observations.eq(d.n_lf + d.n_hf).all()
    ):
        raise ValueError("Incomplete FLOP profiles")
    a = (
        d.groupby(key)[["initial", "last", "observations", "fit_flops", "predict_flops"]]
        .median()
        .reset_index()
    )
    rows = []
    for (p, m), g in a.groupby(["pool", "model"]):
        sizes = g.observations
        lo, hi = g.iloc[0].initial, g.iloc[-1]["last"]
        if sizes.min() != lo or sizes.max() != hi or not np.all(np.diff(sizes) > 0):
            raise ValueError("Profile stages")
        fit, predict = [
            np.interp(np.arange(lo, hi + 1), sizes, g[c]).sum()
            for c in ("fit_flops", "predict_flops")
        ]
        rows.append([p, m, lo, hi, hi - lo + 1, fit, predict, fit + predict])
    write(
        out,
        "si_fit_counts",
        rows,
        ["pool", "model", "first", "last", "updates", "fit", "predict", "total"],
    )
    a["pool"] = a.pool.map(label)
    a.rename(columns=dict(pool="benchmark", model="arm", observations="n_train")).to_csv(
        out / "fit_discovery.csv", index=False
    )
    params = []
    for names in (GP, [NN]):
        g = a[a.model.isin(names)]
        x = np.log10(g.observations)
        y = np.log10(g.fit_flops)
        design = np.c_[pd.get_dummies(g.model, dtype=float), x]
        slope = np.linalg.lstsq(design, y, rcond=None)[0][-1]
        params.append([slope, np.mean(y - slope * x)])
    delta, b = np.subtract(*params)
    cross = 10 ** (-b / delta)
    write(
        out,
        "scaling",
        [[*params[0], *params[1], cross, 10**b * 100**delta, 10**b * 200**delta]],
        [
            "GP slope",
            "GP intercept",
            "NN slope",
            "NN intercept",
            "crossing",
            "ratio100",
            "ratio200",
        ],
    )
    print(f"Fitting: {len(d):,} profiles, {len(a)} medians. Crossover at {cross:.2f} observations.")
