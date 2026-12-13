"""Rebuild the numerical results from the evaluation histories and the pool CSVs."""

from functools import lru_cache
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from .metrics import (
    BASELINES,
    DATA,
    GP,
    GROUPS,
    MAIN,
    MATERIALS,
    MODELS,
    MOLECULES,
    NEURAL,
    ORDER,
    ROOT,
    SURROGATES,
    SYNTHETIC,
    load,
    median_regret,
    nauc,
    objectives,
    pools,
)
from .records import expand


def label(p):
    return "Matbench-gap" if p == "Matbench-Gap" else p


def sampled(t, r, grid):
    # Before t0 plots show the initial incumbent. This interval is never scored.
    return r[np.maximum(0, np.searchsorted(t, grid, side="right") - 1)]


@lru_cache(None)
def start(p):
    cfg = pools.config(p)
    return 2 + cfg["cost_ratio"] * max(2, int(0.05 * cfg["init_budget"] / cfg["cost_ratio"]))


def collect(out):
    rows = []
    paths = {}
    picks = []
    for group in GROUPS:
        for row, t, r, ids in load(group):
            p = row.pool
            hf, lf = objectives(p).T
            med = median_regret(hf)
            b = row.budget
            a = nauc(t, r, b, med)
            if not np.isclose(a, row.nAUC, atol=1e-10, rtol=0):
                raise ValueError(f"Unexpected score: {row}")
            item = dict(
                group=group,
                pool=p,
                model=row.model,
                variant=row.variant,
                seed=row.seed,
                budget=b,
                nAUC=a,
                final_regret=r[-1],
                initial_cost=t[0],
            )
            if group == "grid":
                item["first_half"] = nauc(t, r, 26.25, med)
                item["second_half"] = nauc(t, r, 50, med, 26.25)
                item["end_fraction"] = r[-1] / np.ptp(hf)
            if row.variant == "primary" or row.variant == "HF-only":
                item["common_window"] = nauc(t, r, b, med, start(p))
            if row.variant == "primary":
                x = sampled(t, r, start(p) + (b - start(p)) * np.array([0.25, 0.5, 1.0]))
                item.update(zip(["regret_25", "regret_50", "regret_100"], x))
                item.update(
                    zip(["log_25", "log_50", "log_100"], np.log1p(x / (0.01 * med)) / np.log(101))
                )
                paths.setdefault((p, row.model), []).append(
                    sampled(t, r, np.arange(0, b + 0.01, 0.25))
                )
                if p == "HOPV15" and row.model in SURROGATES:
                    if not row.has_indices:
                        raise ValueError("Missing HOPV15 pick log")
                    steps, high, _, _ = expand(row, t, r, ids)
                    low = set()
                    late = promoted = 0
                    for i, h, j in zip(ids, high, steps):
                        if not h:
                            low.add(i)
                        elif t[j] > 15 + 1e-9:
                            late += 1
                            promoted += int(i in low)
                    picks.append(
                        dict(
                            model=row.model,
                            seed=row.seed,
                            same_as_screen=int(abs(r[-1] - (hf[lf.argmin()] - hf.min())) < 1e-9),
                            improved=int(r[-1] < sampled(t, r, 15.0) - 1e-12),
                            optimum=int(r[-1] <= 1e-12),
                            promoted=promoted,
                            late_hf=late,
                            final_regret=r[-1],
                        )
                    )
            rows.append(item)
    pd.DataFrame(picks).groupby("model").agg(
        {
            **dict.fromkeys(
                ["same_as_screen", "improved", "optimum", "promoted", "late_hf"], "sum"
            ),
            "final_regret": "mean",
        }
    ).reindex(SURROGATES).to_csv(out / "supp_table_09.csv")
    curves = []
    for (pool, model), values in paths.items():
        mean = np.mean(values, axis=0)
        se = np.std(values, axis=0, ddof=1) / np.sqrt(len(values))
        curves.extend((pool, model, i / 4, m, s) for i, (m, s) in enumerate(zip(mean, se)))
    curves = pd.DataFrame(curves, columns=["pool", "model", "budget", "mean", "se"])
    curves.to_csv(out / "regret_curves.csv", index=False)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "scores.csv", index=False)
    return frame


def ci(x, rng=None, batches=1):
    """Seed-block percentile bootstrap. Callers select which contrasts share draws."""
    rng = np.random.default_rng(1) if rng is None else rng
    x = np.asarray(x, dtype=float)
    means = [x[rng.integers(0, len(x), (20000, len(x)))].mean(axis=1) for _ in range(batches)]
    lo, hi = np.quantile(np.concatenate(means), [0.025, 0.975])
    return dict(n=len(x), difference=x.mean(), lower=lo, upper=hi)


def paired(wide, out):
    # Supplementary Table 7 reports GP minus NN. The same 40 paired seeds
    # are resampled across benchmarks for each pooled contrast.
    gen = np.random.default_rng(20261211)
    rows = []
    for gp in GP:
        d = (wide[gp] - wide["NN-base"]).unstack("pool")[ORDER]
        for group, ps in [
            ("nine", MAIN),
            ("without_HOPV15", [p for p in MAIN if p != "HOPV15"]),
            ("thirteen", ORDER),
        ]:
            rows.append(dict(pool=group, model=gp, **ci(d[ps].mean(axis=1), gen)))
        for group, ps in [
            ("molecular", MOLECULES),
            ("molecular_without_HOPV15", MOLECULES[:2]),
            ("materials", MATERIALS),
        ]:
            rows.append(dict(pool=group, model=gp, **ci(d[ps].mean(axis=1))))
        tests = []
        for p in ORDER:
            diff = d[p].to_numpy()
            # Keep the test input order used by SciPy 1.13.1 in the study.
            # Swapping signs can affect the handling of tied fractional ranks.
            nz = np.round(-diff, 12)
            nz = nz[nz != 0]
            prob = wilcoxon(nz).pvalue if len(nz) else 1.0
            part = wide.loc[p]
            tests.append(
                dict(
                    pool=p,
                    model=gp,
                    **ci(diff, gen),
                    p=prob,
                    nn_mean=part["NN-base"].mean(),
                    nn_se=part["NN-base"].sem(),
                    gp_mean=part[gp].mean(),
                    gp_se=part[gp].sem(),
                )
            )
        prev = 0.0
        for i, test in enumerate(sorted(tests, key=lambda x: x["p"])):
            prev = min(1.0, max(prev, test["p"] * (len(tests) - i)))
            test["p_holm"] = prev
        rows.extend(tests)
    pd.DataFrame(rows).to_csv(out / "supp_table_07.csv", index=False)


def by_group(wide, out):
    rows = []
    for p, nn, other in product(MAIN, NEURAL, GP + BASELINES):
        d = wide.loc[p, other] - wide.loc[p, nn]
        rows.append(
            dict(
                group="Molecular" if p in MOLECULES else "Materials",
                pool=p,
                nn=nn,
                comparator=other,
                **ci(d),
            )
        )
    pairs = pd.DataFrame(rows)
    pairs.to_csv(out / "group_contrasts.csv", index=False)
    stats = []
    for group, c in product(["Molecular", "Materials"], GP + ["All MFGPs"] + BASELINES):
        f = pairs[
            (pairs.group == group)
            & (pairs.comparator.isin(GP) if c == "All MFGPs" else pairs.comparator.eq(c))
        ]
        stats.append(
            [
                group,
                c,
                len(f),
                (f.difference > 0).sum(),
                (f.lower > 0).sum(),
                ((f.lower <= 0) & (f.upper >= 0)).sum(),
                (f.upper < 0).sum(),
            ]
        )
    pd.DataFrame(
        stats,
        columns="group comparator pairs lower_NN_mean favours_NN unresolved favours_comparator".split(),
    ).to_csv(out / "supp_table_10.csv", index=False)


def controls(frame, wide, out):
    ab = frame.query("group=='ablation'").pivot(
        index=["pool", "seed"], columns="variant", values="nAUC"
    )
    for i, variants in [
        (4, ["random", "scalar", "HF-only"]),
        (5, ["offset-only", "input-only", "random"]),
    ]:
        rows = []
        for p, v in product(MAIN, variants):
            base = wide.loc[p, "NN-base"]
            alt = ab.loc[p, v]
            rows.append(
                dict(pool=p, variant=v, nn_base=base.mean(), mean=alt.mean(), **ci(alt - base))
            )
        pd.DataFrame(rows).to_csv(out / f"supp_table_{i:02d}.csv", index=False)
    portfolio = frame.query("group=='portfolio'").pivot(
        index=["pool", "model", "seed"], columns="variant", values="nAUC"
    )
    policies = ["EI", "PI", "LCB", "MES", "TS"]
    changes = portfolio[policies].sub(portfolio.greedy, axis=0)
    rows = []
    for p, m, a in product(ORDER, NEURAL, policies):
        d = changes.loc[(p, m), a]
        rows.append(dict(pool=p, model=m, policy=a, **ci(d)))
    pd.DataFrame(rows).to_csv(out / "supp_fig_02.csv", index=False)
    rows = []
    gen = np.random.default_rng(1)
    for pol in policies:
        for names, ps in [("figure", ORDER[:9]), ("all", ORDER), ("main", MAIN)]:
            block = changes.loc[ps].groupby("seed").mean()
            rows.append(dict(group=names, policy=pol, **ci(block[pol], gen)))
    pd.DataFrame(rows).to_csv(out / "portfolio_pooled.csv", index=False)
    other = frame.query("group=='matched'").pivot(
        index=["pool", "seed"], columns="model", values="nAUC"
    )
    matched = []
    bars = []
    within = []
    for p in ORDER:
        raw = pd.DataFrame(
            {
                "GP_EI": wide.loc[p, "GP-base"],
                "NN_greedy": wide.loc[p, "NN-base"],
                "NN_EI": other.loc[p, "NN-base"],
                "GP_greedy": other.loc[p, "GP-base"],
            }
        )
        common = raw.dropna()
        for a in ["EI", "greedy"]:
            matched.append(dict(pool=p, policy=a, **ci(common["GP_" + a] - common["NN_" + a])))
        for m in ["GP", "NN"]:
            subset = raw[[m + "_EI", m + "_greedy"]].dropna()
            within.append(
                dict(
                    pool=p,
                    model=m + "-base",
                    **ci(
                        subset[m + "_EI"] - subset[m + "_greedy"],
                        np.random.default_rng(20261211),
                        batches=10,
                    ),
                )
            )
            for a in ["EI", "greedy"]:
                vals = subset[m + "_" + a]
                bars.append(
                    dict(
                        pool=p,
                        model=m + "-base",
                        policy=a,
                        n=len(vals),
                        mean=vals.mean(),
                        se=vals.sem(),
                    )
                )
    pd.DataFrame(bars).to_csv(out / "supp_fig_01.csv", index=False)
    pd.DataFrame(within).to_csv(out / "ei_minus_greedy.csv", index=False)
    pd.DataFrame(matched).to_csv(out / "matched_acquisition.csv", index=False)


def performance(frame, out):
    runs = frame[frame.variant.eq("primary")]
    wide = runs.pivot(index=["pool", "seed"], columns="model", values="nAUC")[MODELS]
    if wide.shape != (520, 10) or wide.isna().any().any():
        raise ValueError("Missing benchmark scores")
    summaries = (
        runs.groupby(["pool", "model"])
        .agg(
            n=("seed", "size"),
            mean=("nAUC", "mean"),
            se=("nAUC", "sem"),
            common=("common_window", "mean"),
            budget=("budget", "first"),
            raw_25=("regret_25", "mean"),
            raw_50=("regret_50", "mean"),
            raw_100=("regret_100", "mean"),
            log_25=("log_25", "mean"),
            log_50=("log_50", "mean"),
            log_100=("log_100", "mean"),
        )
        .reset_index()
    )
    means = wide.groupby("pool").mean()
    summaries["at_least_best_baseline"] = summaries.model.isin(SURROGATES) & (
        summaries["mean"] >= summaries.pool.map(means[BASELINES].min(axis=1))
    )
    summaries.to_csv(out / "supp_table_06.csv", index=False)
    gaps = means.sub(means[SURROGATES].min(axis=1), axis=0)
    ranks = []
    for group, ps in [("nine", MAIN), ("thirteen", ORDER)]:
        for model in MODELS:
            d = gaps.loc[ps, model]
            ranks.append(
                dict(
                    group=group,
                    model=model,
                    mean=means.loc[ps, model].mean(),
                    deficit=d.mean(),
                    se=d.sem(),
                )
            )
    pd.DataFrame(ranks).sort_values(["group", "deficit"]).to_csv(
        out / "supp_table_08.csv", index=False
    )
    pd.DataFrame(
        {p: gaps.loc[[q for q in MAIN if q != p], SURROGATES].mean() for p in MAIN}
    ).rename_axis("model").to_csv(out / "leave_one_out.csv")
    # Additional comparisons described in Supplementary Notes 5 and 8.
    sensitivity = []
    for group, ps in [("with_Branin", MAIN + SYNTHETIC[:2]), ("with_Park", MAIN + SYNTHETIC[2:])]:
        for model in SURROGATES:
            sensitivity.append(dict(group=group, model=model, mean=means.loc[ps, model].mean()))
    pd.DataFrame(sensitivity).sort_values(["group", "mean"]).to_csv(
        out / "benchmark_sets.csv", index=False
    )
    baseline = []
    checkpoints = []
    hfo = frame[frame.variant.eq("HF-only")].set_index(["pool", "seed"])
    for score in ["nAUC", "common_window"]:
        cols = runs.pivot(index=["pool", "seed"], columns="model", values=score)
        for p in MAIN:
            data = cols.loc[p]
            for m, b in product(SURROGATES, BASELINES):
                baseline.append(
                    dict(
                        window=score,
                        pool=p,
                        model=m,
                        reference=b,
                        mean=data[m].mean(),
                        **ci(data[m] - data[b]),
                    )
                )
            alt = hfo.loc[p, score]
            baseline.append(
                dict(
                    window=score,
                    pool=p,
                    model="HF-only",
                    reference="NN-base",
                    mean=alt.mean(),
                    **ci(alt - data["NN-base"]),
                )
            )
    pd.DataFrame(baseline).to_csv(out / "baseline_comparisons.csv", index=False)
    for point in ("log_25", "log_50", "log_100"):
        data = summaries.pivot(index="pool", columns="model", values=point).loc[MAIN]
        for gp in GP:
            checkpoints.append(
                dict(checkpoint=point, model=gp, difference=(data[gp] - data["NN-base"]).mean())
            )
    pd.DataFrame(checkpoints).to_csv(out / "checkpoints.csv", index=False)
    paired(wide, out)
    by_group(wide, out)
    controls(frame, wide, out)


def ranking(out):
    levels = []
    summaries = []
    for p in ORDER:
        h, l = objectives(p).T
        hi, lo = (np.argsort(a, kind="stable") for a in (h, l))

        def overlap(k, hi=hi, lo=lo):
            return len(set(hi[:k]) & set(lo[:k])) / k

        d = 14 if p == "COFs" else 210 if p in MOLECULES else 132
        if p in SYNTHETIC:
            d = 2 if p.startswith("Branin") else 4
        cfg = pools.config(p)
        summaries.append(
            dict(
                pool=p,
                count=len(h),
                d=d,
                d_in=10 if d > 14 else d,
                rho=cfg["cost_ratio"],
                budget=cfg["budget"],
                R2=np.corrcoef(h, l)[0, 1] ** 2,
                spearman=spearmanr(h, l).statistic,
                top10=overlap(10),
                screening_regret=h[lo[0]] - h.min(),
            )
        )
        for frac in np.linspace(0.005, 0.30, 60):
            k = max(1, int(frac * len(h)))
            levels.append((p, frac, k, overlap(k)))
    table = pd.DataFrame(summaries).set_index("pool")
    main = table.loc[ORDER[4:]].copy()
    main["objective"] = (
        ["max Xe/Kr selectivity", "max hydration free energy", "max polarisability", "max PCE"]
        + ["min abs(Eg - 1.4 eV)"] * 2
        + ["max VRH shear modulus"] * 3
    )
    main["unit"] = ["dimensionless", "kcal/mol", "normalised", "%"] + ["eV"] * 2 + ["GPa"] * 3
    main["assumed_cost"] = ~main.index.isin(["COFs", "FreeSolv", "Polarizability"])
    main.to_csv(out / "table_01.csv")
    syn = table.loc[SYNTHETIC].copy()
    syn["alpha"] = [0.8, 0.1, 0.6, 0]
    # Synthetic R² uses independent uniform points, while shortlists use the lattice.
    from synthetic_functions import branin_hf, branin_lf, park_hf, park_lf

    syn["lattice_R2"] = syn.R2
    for p, row in syn.iterrows():
        high, low = (branin_hf, branin_lf) if p.startswith("Branin") else (park_hf, park_lf)
        x = np.random.RandomState(42).uniform(size=(1000, int(row.d)))
        syn.loc[p, "R2"] = np.corrcoef(high(x).ravel(), low(x, row.alpha).ravel())[0, 1] ** 2
    syn.to_csv(out / "supp_table_11.csv")
    pd.DataFrame(levels, columns=["pool", "fraction", "k", "overlap"]).to_csv(
        out / "shortlists.csv", index=False
    )
    means = (
        pd.read_csv(out / "supp_table_06.csv")
        .pivot(index="pool", columns="model", values="mean")
        .loc[MAIN]
    )
    margins = means[GP].sub(means["NN-base"], axis=0)
    margins["lowest_GP_mean"] = margins.min(axis=1)
    margins["top10"] = table.top10
    margins["R2"] = table.R2
    margins.to_csv(out / "ranking_margins.csv")
    margins.corr(method="spearman").to_csv(out / "rank_correlations.csv")


def grid(frame, out):
    runs = frame[frame.group.eq("grid")]
    man = pd.read_csv(ROOT / "results/grid/grid_manifest.csv").set_index("cell_id")
    if not np.allclose(runs.first_half + runs.second_half, 2 * runs.nAUC, rtol=0, atol=1e-12):
        raise ValueError("Inconsistent grid scoring windows")
    for cell, rec in man.iterrows():
        hf, lf = objectives(cell).T
        if not np.allclose(hf, objectives("Polarizability")[:, 0], rtol=0, atol=1e-12):
            raise ValueError(f"{cell}: different HF objectives")
        rank = [set(np.argsort(v, kind="stable")[:10]) for v in (hf, lf)]
        if (
            len(rank[0] & rank[1]) / 10 != rec.top10
            or abs(np.corrcoef(hf, lf)[0, 1] ** 2 - rec.r2) > 0.00005
        ):
            raise ValueError(f"{cell}: manifest differs from data")
    # As in the experiment, use manifest R² (four decimal places) for correlations and bins.
    summary = (
        runs.groupby("model")[["first_half", "second_half", "nAUC", "end_fraction"]]
        .mean()
        .loc[SURROGATES]
    )
    stats = []
    for metric, file in [("nAUC", "grid_nauc_scores"), ("end_fraction", "grid_final_scores")]:
        by_seed = runs.pivot(index=["pool", "seed"], columns="model", values=metric)[SURROGATES]
        # Average the ten values in seed order. Do not round before ranking.
        means = pd.DataFrame(
            {
                m: by_seed[m].unstack("seed").loc[man.index].to_numpy().copy(order="C").mean(axis=1)
                for m in SURROGATES
            },
            index=man.index,
        )
        joined = man[["r2", "top10"]].join(means)
        joined.to_csv(out / (file + ".csv"))
        rho = joined.corr(method="spearman").loc[SURROGATES, ["top10", "r2"]]
        if metric == "nAUC":
            summary[["rho_top10", "rho_R2"]] = rho
        for comparator in GP + ["lower variant mean"]:
            v = means[comparator] if comparator in GP else means[["GP-SV", "GP-DKL"]].min(axis=1)
            d = v - means["NN-base"]
            record = dict(
                metric=metric,
                comparator=comparator,
                mean=v.mean(),
                margin=d.mean(),
                nn_lower=(d > 1e-12).sum(),
                tie=(abs(d) <= 1e-12).sum(),
                gp_lower=(d < -1e-12).sum(),
                rho_top10=d.corr(man.top10, method="spearman"),
                rho_R2=d.corr(man.r2, method="spearman"),
            )
            if comparator in GP:
                delta = (by_seed[comparator] - by_seed["NN-base"]).groupby("seed").mean()
                interval = ci(delta)
                record.update(lower=interval["lower"], upper=interval["upper"])
            stats.append(record)
    summary.to_csv(out / "supp_table_12.csv")
    pd.DataFrame(stats).to_csv(out / "grid_comparisons.csv", index=False)


def profiles(out):
    # Inclusive training sizes at the first and last fits, not the scoring budgets.
    sizes = dict(
        zip(
            ORDER[:9],
            [
                (27, 283),
                (7, 76),
                (27, 280),
                (7, 76),
                (25, 245),
                (27, 283),
                (10, 99),
                (17, 164),
                (22, 209),
            ],
        )
    )
    raw = pd.read_csv(DATA / "profiles.csv")
    med = (
        raw.groupby(["benchmark", "model", "fraction"])[["n_train", "fit_flops", "predict_flops"]]
        .median()
        .reset_index()
    )
    costs = []
    for (p, m), df in med.groupby(["benchmark", "model"]):
        a, b = sizes[p]
        est = [
            np.interp(np.arange(a, b + 1), df.n_train, df[col]).sum()
            for col in ("fit_flops", "predict_flops")
        ]
        costs.append(
            dict(
                pool=p, model=m, first_fit=a, last_fit=b, fit=est[0], predict=est[1], total=sum(est)
            )
        )
    costs = pd.DataFrame(costs)
    costs["rank"] = costs.groupby("pool").total.rank()
    costs.to_csv(out / "supp_fig_03.csv", index=False)
    five = med[med.benchmark.isin(ORDER[4:9])].copy()
    five["benchmark"] = five.benchmark.map(label)
    five.rename(columns={"model": "arm"}).to_csv(out / "fit_discovery.csv", index=False)
    fits = []
    for scope, df in [("five", five), ("nine", med)]:
        for group, models in [("MFGP", GP), ("MFNN", NEURAL)]:
            sample = df[df.model.isin(models)]
            x = np.log10(sample.n_train)
            y = np.log10(sample.fit_flops)
            coefs = np.linalg.lstsq(
                np.column_stack([pd.get_dummies(sample.model, dtype=float), x]), y, rcond=None
            )[0]
            fits.append(
                dict(
                    benchmarks=scope,
                    family=group,
                    exponent=coefs[-1],
                    intercept=y.mean() - coefs[-1] * x.mean(),
                )
            )
    scaling = pd.DataFrame(fits)
    scaling.to_csv(out / "fit_scaling.csv", index=False)
    ratios = []
    for scope, vals in scaling.groupby("benchmarks"):
        by_family = vals.set_index("family")
        delta = (
            by_family.loc["MFGP", ["intercept", "exponent"]]
            - by_family.loc["MFNN", ["intercept", "exponent"]]
        )
        ratios.append(
            dict(
                benchmarks=scope,
                crossover=10 ** (-delta.intercept / delta.exponent),
                ratio_100=10**delta.intercept * 100**delta.exponent,
                ratio_200=10**delta.intercept * 200**delta.exponent,
            )
        )
    pd.DataFrame(ratios).to_csv(out / "fit_ratios.csv", index=False)


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    frame = collect(out)
    performance(frame, out)
    ranking(out)
    grid(frame, out)
    profiles(out)
    print(f"Analysed {len(frame):,} search records. Results in {out}")
