"""Table 1, Supplementary Tables 1–5 and paired sensitivity analyses."""

import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from .records import BASELINES, DATA, GP, MAIN, OTHER, POOLS, PRIMARY, label, targets

NN = "NN-base"
ARMS = [NN, *GP, *BASELINES]


def ci(difference, rng=None, alpha=0.05):
    """Resample a vector with one paired difference per seed."""
    values = np.asarray(difference, float)
    if not np.isfinite(values).all():
        raise ValueError("Incomplete seed pairs")
    if rng is None:
        rng = np.random.default_rng(1)
    draws = rng.integers(0, len(values), (20000, len(values)))
    return [values.mean(), *np.quantile(values[draws].mean(axis=1), [alpha / 2, 1 - alpha / 2])]


def fmt(x, d=3):
    return f"{round(float(x), d) or 0.0:.{d}f}"


def interval(triple, d=3, stars=False):
    mean, low, high = triple
    return f"{fmt(mean, d)} [{fmt(low, d)}, {fmt(high, d)}]" + (
        "*" if stars and low * high > 0 else ""
    )


def write(out, name, rows, columns):
    pd.DataFrame(rows, columns=columns).to_csv(out / (name + ".csv"), index=False)


def pool_table(out):
    rows = []
    ranks = []
    pools = [MAIN[3], *MAIN[:3], *MAIN[4:]]
    objectives = [
        "max Xe/Kr selectivity",
        "max hydration free energy (kcal/mol)",
        "max normalised polarisability",
        "max PCE (%)",
        "min |Eg - 1.4| (eV)",
        "min |Eg - 1.4| (eV)",
    ] + ["max mean G (GPa)"] * 3
    for i, p in enumerate(pools):
        h, l = targets(p)
        n = len(h)
        r = np.corrcoef(h, l)[0, 1] ** 2
        high = np.argsort(h, kind="stable")
        low = np.argsort(l, kind="stable")

        def shared(k):
            return int(np.intersect1d(high[:k], low[:k]).size)

        ks = [n * j // 200 for j in range(1, 61)]
        ranks.append(
            dict(
                benchmark=label(p),
                n=n,
                k=ks,
                overlap=[shared(k) / k for k in ks],
                screening_regret=h[low[0]] - h.min(),
                top10_count=shared(10),
                r2=r,
            )
        )
        rows.append(
            [
                label(p),
                objectives[i],
                14 if i == 0 else 210 if i < 4 else 132,
                14 if i == 0 else 10,
                n,
                POOLS[p][1],
                fmt(r, 2),
                30,
                i >= 3,
            ]
        )
    write(
        out,
        "table_1",
        rows,
        ["Benchmark", "Objective", "d", "d_in", "Candidates", "rho", "R2", "B", "Assumed cost"],
    )
    (out / "screen_supplement.json").write_text(json.dumps(ranks, indent=2))
    df = pd.read_csv(DATA / "freesolv.csv")
    small = pd.read_csv(DATA / "alkanes.csv").set_index("row_index")
    np.testing.assert_array_equal(df.loc[small.index, "smiles"], small.smiles)
    write(
        out,
        "freesolv",
        [
            [name, len(a), a.HF.corr(a.LF) ** 2]
            for name, a in [("FreeSolv", df), ("Acyclic alkanes", df.loc[small.index])]
        ],
        ["group", "n", "R2"],
    )
    return ranks


def wide(data, suite, field="nAUC"):
    return data[data.suite == suite].pivot(index=["pool", "seed"], columns="model", values=field)


def seven(x):
    """Collapse the three shear sources within each seed before averaging."""
    return pd.concat(
        [
            x.loc[MAIN[:6]],
            pd.concat({"Shear": x.loc[MAIN[6:]].groupby("seed").mean()}, names=["pool"]),
        ]
    )


def table3(x, out):
    # Preserve the random-stream positions of the reported bootstrap. Blocks
    # 0,1 are pooled, 7–15 are individual pools in the order below. Unused
    # blocks need only the RNG stream, never data from other experiments.
    gen = np.random.default_rng(20261211)
    cases = ["All nine", "Without HOPV15", "Molecules", "FreeSolv and Polarizability", "Materials"]
    contrasts = {}
    tests = []
    full = []
    order = [MAIN[3], *MAIN[:3], *MAIN[4:]]
    for m in GP:
        d = (x[m] - x[NN]).unstack("pool")[MAIN]
        contrasts[m] = {}
        for title, cols in zip(cases, [MAIN, MAIN[:2] + MAIN[3:], MAIN[:3], MAIN[:2], MAIN[3:]]):
            contrasts[m][title] = ci(d[cols].mean(axis=1), gen if title in cases[:2] else None)
        for _ in range(5):
            gen.integers(0, 40, (20000, 40))
        raw = []
        counts = []
        for p in order:
            contrasts[m][p] = ci(d[p], gen)
            v = np.round(-d[p].to_numpy(), 12)
            v = v[v != 0]
            counts.append(len(v))
            raw.append(wilcoxon(v, alternative="two-sided").pvalue if len(v) else 1.0)
        idx = np.argsort(raw)
        adjusted = np.minimum(1, np.maximum.accumulate(np.array(raw)[idx] * np.arange(9, 0, -1)))[
            np.argsort(idx)
        ]
        tests.extend(zip(order, [m] * 9, counts, raw, adjusted))
        for name, v in contrasts[m].items():
            full.append([name, m, *v])
    write(out, "paired", full, ["pool", "GP", "GP minus NN", "lower", "upper"])
    write(out, "wilcoxon", tests, ["pool", "GP", "nonzero", "P", "Holm P"])
    rows = [
        [label(p), *[interval(contrasts[m][p], 3 if p in MAIN else 4) for m in PRIMARY[1:]]]
        for p in MAIN + cases
    ]
    write(out, "table_s3", rows, ["Benchmark", *PRIMARY[1:]])


def sensitivity(data, x, out):
    rows = []
    for weight, matrix in [("Benchmarks", x), ("Objectives", seven(x))]:
        for pool in [None, *matrix.index.unique("pool")]:
            v = matrix if pool is None else matrix.drop(index=pool, level="pool")
            rows.append([weight, pool or "None", *v[PRIMARY].mean()])
    write(out, "leave_one_out", rows, ["Weight", "Omitted", *PRIMARY])
    rows = []
    for name, v in [
        ("Six benchmarks", x.loc[MAIN[3:]]),
        ("Four objectives", seven(x).drop(MAIN[:3], level="pool")),
        ("No shear", x.loc[MAIN[3:6]]),
    ]:
        a = v.groupby("seed").mean()
        for m in PRIMARY[1:]:
            rows.append([name, m, *ci(a[m] - a[NN], np.random.default_rng(20261216))])
    write(out, "materials", rows, ["Weight", "GP", "GP minus NN", "lower", "upper"])
    rows = []
    for a, b in combinations(MAIN[6:], 2):
        d = x["GP-SV"] - x[NN]
        rows.append([a, b, *ci(d.loc[a] - d.loc[b], alpha=0.05 / 3)])
    write(out, "shear_differences", rows, ["LF", "minus", "difference", "lower", "upper"])
    rows = []
    for name in ["nAUC", "rescore", "final"]:
        v = wide(data, "benchmark", name)
        for p in MAIN:
            for m in BASELINES:
                rows.append([p, m, name, *ci(v.loc[p, NN] - v.loc[p, m])])
    write(
        out,
        "hf_baselines",
        rows,
        ["pool", "strategy", "metric", "NN minus baseline", "lower", "upper"],
    )
    f = data[data.suite.isin(["benchmark", "control"]) & (data.pool == "HOPV15")].groupby("model")
    f[["hit", "late", "followed"]].sum().to_csv(out / "hopv15.csv")
    # The first-index EI sensitivity replaces only histories with archived replays.
    rows = []
    for suite, alt in [("benchmark", "tie"), ("grid", "tie-grid")]:
        a = wide(data, suite)
        a.update(wide(data, alt))
        raw = a.groupby("seed").mean()
        avg = a.groupby("pool").mean()
        for m in PRIMARY:
            rows.append(
                [suite, m, raw[m].mean(), int((avg[NN] < avg[m]).sum()), *ci(raw[m] - raw[NN])]
            )
    write(out, "ties", rows, ["suite", "model", "mean", "NN ahead", "gap", "lower", "upper"])
    x = wide(data, "price").droplevel("pool")
    v = wide(data, "price", "rescore").droplevel("pool")
    gaps = {}
    rows = []
    for m in [NN, "GP-base"]:
        low, high = x[m + "@0.17"], x[m + "@0.5"]
        gaps[m] = high - v[m + "@0.5"]
        rows.append([m, low.mean(), high.mean(), *ci(gaps[m])])
    rows.append(["GP-base minus NN-base", None, None, *ci(gaps["GP-base"] - gaps[NN])])
    write(out, "price", rows, ["model", "0.17", "0.50", "fixed path difference", "lower", "upper"])


def benchmarks(data, curves, out):
    x = wide(data, "benchmark")
    base = x[PRIMARY + BASELINES]
    avg = base.groupby("pool").mean().loc[MAIN]
    overlap = [
        len(np.intersect1d(*[np.argsort(z, kind="stable")[:10] for z in targets(p)])) / 10
        for p in MAIN
    ]
    gaps = avg[GP].sub(avg[NN], axis=0)
    gaps["Lowest GP"] = gaps.min(axis=1)
    write(
        out,
        "overlap_correlations",
        [[name, spearmanr(overlap, gaps[name]).statistic] for name in gaps],
        ["comparator", "r_overlap_gap"],
    )
    deficits = avg.sub(avg[PRIMARY].min(axis=1), axis=0)
    pooled = seven(base).groupby("pool").mean()
    rows = [[label(p), *map(fmt, avg.loc[p])] for p in MAIN]
    for name, line in [
        ("Mean nAUC", avg.mean()),
        ("Mean deficit", deficits.mean()),
        ("Max. deficit", deficits.max()),
        ("Seven objectives", pooled.mean()),
        ("Materials, 6 benchmarks", avg.iloc[3:].mean()),
        ("Materials, 4 objectives", pooled.drop(MAIN[:3]).mean()),
        ("Materials, no shear", avg.iloc[3:6].mean()),
    ]:
        rows.append(
            [
                name,
                *[
                    fmt(line[m])
                    + (" ± " + fmt(deficits[m].sem()) if name == "Mean deficit" else "")
                    for m in PRIMARY
                ],
                "--",
                "--",
            ]
        )
    write(out, "table_s2", rows, ["Benchmark", *PRIMARY, "SFGP", "Random"])
    table3(base, out)
    sensitivity(data, x, out)
    info = {}
    lines = {}
    for p in MAIN:
        info[label(p)] = {}
        lines[label(p)] = {}
        for m in ARMS:
            a = base.loc[p, m]
            info[label(p)][m] = dict(mean=a.mean(), se=a.sem(), n=len(a))
            t, y = map(np.stack, zip(*curves[p, m]))
            if not np.all(t == t[0]):
                raise ValueError("Mismatched cost axis")
            lines[label(p)][m] = dict(
                cost=t[0].tolist(),
                mean=y.mean(0).tolist(),
                se=(y.std(0, ddof=1) / np.sqrt(len(y))).tolist(),
            )
    d = {m: dict(mean=deficits[m].mean(), se=deficits[m].sem()) for m in [NN, *GP]}
    (out / "nauc_discovery.json").write_text(json.dumps(dict(outcomes=info, deficits=d), indent=2))
    (out / "regret_discovery.json").write_text(json.dumps(dict(trajectories=lines), indent=2))
    c = x.join(wide(data, "control"))
    for table, cols, titles in [
        ("s1", OTHER, OTHER),
        (
            "s4",
            ["input only", "offset only", "random", "NN+BLR"],
            ["No offset", "No LF input", "Random features", "Scalar BLR"],
        ),
    ]:
        rows = []
        delta = c[cols].sub(c[NN], axis=0)
        delta = delta.mask(delta.abs() < 1e-12, 0.0)
        for p in MAIN + ["Nine benchmarks"]:
            z = delta.loc[p] if p in MAIN else delta.groupby("seed").mean()
            rows.append(
                [label(p), *[interval(ci(z[m]), 4 if m == "input only" else 3, True) for m in cols]]
            )
        write(out, "table_" + table, rows, ["Benchmark", *titles])
    rows = []
    checks = []
    for name, block in [("Nine benchmarks", c), ("Seven objectives", seven(c))]:
        a = block.groupby("seed").mean()
        for k in ["BLR", "GP"]:
            u, v = a["NN+" + k], a["GP+" + k]
            rows.append(
                [
                    name,
                    "Scalar BLR" if k == "BLR" else k,
                    fmt(u.mean(), 4),
                    fmt(v.mean(), 4),
                    interval(ci(v - u), 4),
                ]
            )
        for m in [NN, "offset refit", *GP]:
            checks.append([name, m, *ci(a["input only"] - a[m])])
    for p in MAIN:
        checks.append([p, "offset refit", *ci(c.loc[p, "input only"] - c.loc[p, "offset refit"])])
    write(out, "offset", checks, ["scope", "model", "without offset minus model", "lower", "upper"])
    write(
        out,
        "table_s5",
        rows,
        ["Weighting", "HF correction", "NN at LF", "GP at LF", "GP minus NN [95% CI]"],
    )
    c.groupby("pool").mean().loc[MAIN].to_csv(out / "benchmark_means.csv")
    print("Nine benchmarks:", ", ".join(f"{m} {c[m].mean():.6f}" for m in PRIMARY + ["input only"]))
