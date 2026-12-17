"""Authoritative inputs and replay of each search on the minimisation scale."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARCHIVE = ROOT / "archive"
POOLS = {
    "FreeSolv": ("freesolv", 0.10, 25, 1),
    "Polarizability": ("polarizability", 0.167, 8, -1),
    "HOPV15": ("hopv15", 0.10, 15, -1),
    "COFs": ("cofs", 0.065, 23, -1),
    "Matbench-Gap": ("matbench_gap", 0.05, 20, 1),
    "ExptGap-PBE": ("expt_gap_pbe", 0.05, 20, 1),
    "Elastic-CHGNet": ("elastic_chgnet_shear", 0.05, 20, 1),
    "Elastic-SevenNet": ("elastic_sevennet_shear", 0.05, 20, 1),
    "Elastic-MatterSim": ("elastic_mattersim_shear", 0.05, 20, 1),
}
MAIN = list(POOLS)
GP = ["GP-base", "GP-SV", "GP-DKL"]
PRIMARY = ["NN-base", "GP-SV", "GP-base", "GP-DKL"]
OTHER = ["NN-PtJ", "NN-E2E", "NN-SPS", "NN-MMD"]
BASELINES = ["SFGP", "Random HF"]
KEY = ["suite", "pool", "model", "seed"]


def label(name):
    return name.replace("Matbench-Gap", "Matbench-gap")


@lru_cache(None)
def targets(pool):
    """Each candidate ID indexes the original, unsorted rows in both arrays."""
    if pool.startswith("cell_"):
        path, sign = DATA / "grid_cells" / (pool + ".csv"), 1
    else:
        name, _, _, sign = POOLS[pool]
        path = DATA / (name + ".csv")
    d = pd.read_csv(path, usecols=["HF", "LF"])
    return sign * d[["HF", "LF"]].to_numpy(float).T


def history():
    """Split the flat numeric arrays in CSV row order. Never load pickled objects."""
    runs = pd.read_csv(ARCHIVE / "runs.csv", float_precision="round_trip")
    with np.load(ARCHIVE / "queries.npz", allow_pickle=False) as z:
        ids, hi = z["candidate"], z["high"]
    if runs.duplicated(KEY).any() or len(ids) != len(hi) or runs.length.sum() != len(ids):
        raise ValueError("Invalid query offsets or duplicate search IDs")
    i = 0
    for r in runs.itertuples(index=False):
        j = i + r.length
        yield r, ids[i:j], hi[i:j]
        i = j


def integral(cost, regret, median, budget, start=None):
    """Left-step integral. An observation takes effect only upon completion."""
    cost, regret = np.asarray(cost, float), np.asarray(regret, float)
    if (
        not len(cost)
        or len(cost) != len(regret)
        or np.any(np.diff(cost) < 0)
        or not np.isfinite(cost).all()
        or not np.isfinite(regret).all()
        or np.any(regret < 0)
    ):
        raise ValueError("Malformed cost or regret history")
    start = cost[0] if start is None else start
    if not (0 < cost[0] <= start + 1e-8 and start < budget and median > 0):
        raise ValueError("Invalid normalisation or time window")
    edges = np.clip(np.append(cost, budget), start, budget)
    v = np.log1p(regret / (0.01 * median)) / np.log(101.0)
    return np.dot(v, np.diff(edges)) / (budget - start)


@lru_cache(None)
def median(pool):
    h = targets(pool)[0]
    return np.median(h - h.min())


def trajectory(r, ids, high):
    h, _ = targets(r.pool)
    if (
        r.initial < 2
        or len(ids) < r.initial
        or len(high) != len(ids)
        or min(ids) < 0
        or max(ids) >= len(h)
    ):
        raise ValueError(f"Invalid candidate history for {r}")
    for mask in (high, ~high):
        if np.unique(ids[mask]).size != mask.sum():
            raise ValueError(f"Repeated candidate at same fidelity for {r}")
    n = r.initial
    if high[: n - 2].any() or not high[n - 2 : n].all() or np.unique(ids[:n]).size != n:
        raise ValueError(f"Invalid initialisation for {r}")
    if r.rho:
        steps = np.arange(1, len(ids) - n + 1)
        expected = steps % (1 + int(1 / r.rho)) == 0
        # A final unaffordable HF step can leave enough for more LF queries.
        if expected.any():
            costs = 2 + (n - 2) * r.rho + np.cumsum(np.where(expected, 1.0, r.rho))
            expected[costs > r.budget + 1e-8] = False
        if not np.array_equal(high[n:], expected):
            raise ValueError(f"Wrong fidelity order for {r}")
    elif not high.all():
        raise ValueError(f"LF in single-fidelity search for {r}")
    times = np.cumsum(np.where(high, 1.0, r.rho)).round(8)
    # Integrate only at HF events. LF events cannot change the incumbent.
    cost = times[high][1:]
    regret = np.minimum.accumulate(h[ids[high]])[1:] - h.min()
    remaining_lf = (int(1 / r.rho) - (len(ids) - n) % (1 + int(1 / r.rho))) if r.rho else 0
    if times[-1] > r.budget + 1e-8 or (
        regret[-1] > 0 and times[-1] + remaining_lf * r.rho + 1 <= r.budget + 1e-8
    ):
        raise ValueError(f"Incomplete or over-budget search for {r}")
    return cost, regret


def replay(out):
    rows = []
    curves = {}
    starts = {}
    high_starts = {}
    seen = {}
    replay_equal = 0
    for r, ids, hi in history():
        cost, y = trajectory(r, ids, hi)
        p, m, s = r.pool, r.model, r.seed
        key = ("price" if r.suite == "price" else "ranking" if r.budget == 50 else p, s)
        if not np.array_equal(high_starts.setdefault(key, ids[hi][:2]), ids[hi][:2]):
            raise ValueError(f"Different initial HF candidates for {r}")
        if r.rho and not np.array_equal(
            starts.setdefault((*key, r.initial), ids[: r.initial]), ids[: r.initial]
        ):
            raise ValueError(f"Different paired starts for {r}")
        start = 3.5 if r.suite == "price" else None
        q = integral(cost, y, median(p), r.budget, start)
        x = np.nan
        if r.suite == "price":
            cheaper = np.cumsum(np.where(hi, 1.0, 0.17))[hi][1:].round(8)
            x = integral(cheaper, y, median(p), 30, 3.5)
        if r.suite == "benchmark" and m in PRIMARY + BASELINES:
            common = 2 + POOLS[p][1] * POOLS[p][2]
            x = integral(cost, y, median(p), 30, common)
            times = np.append(cost, 30.0) if cost[-1] < 30 else cost
            values = np.append(y, y[-1]) if cost[-1] < 30 else y
            curves.setdefault((p, m), []).append((times, values))
            if m == "NN-base":
                seen[p, s] = ids
        if r.suite == "control" and m == "offset refit":
            replay_equal += int(np.array_equal(ids, seen[p, s][: len(ids)]))
        observed = ids[hi]
        late = followed = 0
        if p == "HOPV15" and r.suite == "benchmark":
            for j in np.flatnonzero(hi)[2:]:
                if np.where(hi[: j + 1], 1.0, r.rho).sum() > 15 + 1e-8:
                    late += 1
                    followed += int(ids[j] in ids[:j][~hi[:j]])
        rows.append(
            [
                r.suite,
                p,
                m,
                s,
                q,
                r.nAUC,
                y[-1],
                x,
                observed[0],
                observed[1],
                len(observed),
                len(ids) - len(observed),
                y[0] == 0,
                y[-1] == 0,
                late,
                followed,
            ]
        )
    scores = pd.DataFrame(
        rows,
        columns=KEY
        + [
            "nAUC",
            "saved",
            "final",
            "rescore",
            "start1",
            "start2",
            "hf",
            "lf",
            "initial_hit",
            "hit",
            "late",
            "followed",
        ],
    )
    errors = abs(scores.saved - scores.nAUC)
    if errors.max() > 1.0e-9:
        raise ValueError(f"Score mismatch\n{scores.loc[errors.idxmax()]}")
    scores.drop(columns="saved").to_csv(out / "scores.csv", index=False)
    print(
        f"Verified {len(rows):,} histories. Maximum saved-score error {errors.max():.2g}. Offset refit matches {replay_equal}/360."
    )
    return scores, curves, replay_equal
