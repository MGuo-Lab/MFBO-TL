"""Verify the archive or export its individual evaluations as a tidy CSV."""

import argparse
import csv
import gzip
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import (
    GROUPS,
    load,
    median_regret,
    nauc,
    objectives,
)
from .schedule import costs_for_design


def expand(row, t, y, ids):
    """The first recorded state follows a *batch* of initial observations."""
    n0 = row.initial_lf + row.initial_hf
    step = np.r_[np.zeros(n0, dtype=int), np.arange(1, len(t))]
    high = np.r_[
        np.zeros(row.initial_lf, bool),
        np.ones(row.initial_hf, bool),
        np.isclose(np.diff(t), 1.0, rtol=0, atol=1e-8),
    ]
    costs = np.where(high, 1.0, row.rho)
    if not np.allclose(t[step], np.maximum(costs.cumsum(), t[0]), rtol=0, atol=1e-8):
        raise ValueError(f"Costs do not match the design: {row}")
    obs = None
    if row.has_indices:
        values = objectives(row.pool)
        if ids.min() < 0 or ids.max() >= len(values):
            raise ValueError("Invalid row index")
        if any(len(np.unique(a)) != len(a) for a in (ids[high], ids[~high])):
            raise ValueError(f"Repeated evaluation at the same fidelity: {row}")
        obs = values[ids, (~high).astype(int)]
        incumbent = np.minimum.accumulate(np.where(high, obs, np.inf))[n0 - 1 :]
        if not np.allclose(incumbent - values[:, 0].min(), y, rtol=0, atol=1e-8):
            raise ValueError(f"Candidate replay differs: {row}")
    elif np.any(ids != -1):
        raise ValueError("Expected missing identifiers")
    return step, high, costs, obs


def export(group, destination, pool=None, model=None, seed=None, variant=None):
    opener = gzip.open if destination.suffix == ".gz" else open
    destination.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with opener(destination, "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            "pool model seed variant step fidelity candidate objective cost cumulative_cost regret nAUC".split()
        )
        for row, t, y, ids in load(group):
            if any(
                x is not None and x != v
                for x, v in [
                    (pool, row.pool),
                    (model, row.model),
                    (seed, row.seed),
                    (variant, row.variant),
                ]
            ):
                continue
            n += 1
            steps, high, costs, obs = expand(row, t, y, ids)
            for i, step in enumerate(steps):
                writer.writerow(
                    [
                        row.pool,
                        row.model,
                        row.seed,
                        row.variant,
                        step,
                        "HF" if high[i] else "LF",
                        ids[i] if row.has_indices else "",
                        obs[i] if obs is not None else "",
                        costs[i],
                        t[step],
                        y[step],
                        row.nAUC,
                    ]
                )
    if not n:
        raise ValueError("No matching runs")
    print(f"Wrote {n:,} runs to {destination}")


def compare(group, folder):
    """Audit a refit against the complete recorded cost and regret path."""
    run = pd.read_csv(folder / "summary.csv", float_precision="round_trip").iloc[0]
    q = pd.read_csv(folder / "queries.csv", float_precision="round_trip")
    variant = {
        "networks": "primary",
        "gp": "primary",
        "grid": "grid",
        "ablation": run["head"],
        "matched": run.policy,
        "portfolio": run.policy,
    }[group]
    for row, t, y, ids in load(group):
        if (row.pool, row.model, row.seed, row.variant, row.budget) != (
            run.pool,
            run.model,
            run.seed,
            variant,
            run.budget,
        ):
            continue
        step, high, _, _ = expand(row, t, y, ids)
        if (
            not np.array_equal(q.step, step)
            or not np.array_equal(q.fid.str.startswith("H"), high)
            or not np.allclose(q.budget, t[step], rtol=0, atol=1e-8)
            or not np.allclose(q.regret, y[step], rtol=0, atol=1e-8)
            or not np.isclose(row.nAUC, run.nAUC, rtol=0, atol=1e-10)
        ):
            raise ValueError(f"Cost, regret or nAUC differs from the archive: {folder}")
        if row.has_indices and not np.array_equal(q.idx, ids):
            raise ValueError(f"Candidate IDs differ from the archive: {folder}")
        info = "including candidate IDs" if row.has_indices else "without archived candidate IDs"
        print(f"{group}: trajectory and nAUC match ({info})")
        return
    raise ValueError(f"No corresponding run in {group}: {folder}")


def verify():
    counts = {
        "networks": 2600,
        "gp": 2600,
        "grid": 10080,
        "portfolio": 7800,
        "ablation": 1800,
        "matched": 1039,
    }
    expected = lru_cache(None)(costs_for_design)
    for group in GROUPS:
        n = exact = repeat = 0
        max_err = 0
        for row, t, y, ids in load(group):
            n += 1
            exact += row.has_indices
            repeat += row.log_ei_replay
            hf = objectives(row.pool)[:, 0]
            _, high, _, _ = expand(row, t, y, ids)
            times = expected(row.pool, row.model, group, row.variant, row.budget)
            if len(t) != len(times) or not np.allclose(t, times, rtol=0, atol=1e-8):
                raise ValueError(f"Unexpected fidelity schedule: {row}")
            if np.any((np.diff(y) < -1e-10) & ~high[-(len(y) - 1) :]):
                raise ValueError(f"Regret changed after an LF observation: {row}")
            if not np.isfinite([row.nAUC, row.final_regret]).all():
                raise ValueError(f"Nonfinite score: {row}")
            val = nauc(t, y, row.budget, median_regret(hf))
            if t[-1] > row.budget + 1e-8 or t[-1] < row.budget - 1.0 - 1e-8:
                raise ValueError(f"Invalid horizon: {row}")
            max_err = max(max_err, abs(row.nAUC - val), abs(row.final_regret - y[-1]))
        if n != counts[group] or max_err > 1e-10 or repeat != {"gp": 71, "grid": 5}.get(group, 0):
            raise ValueError(f"Check failed: {group} ({n}, {repeat}, {max_err})")
        print(
            f"{group}: {n:,} scores checked, {exact:,} complete index logs, maximum error {max_err:.3g}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS + ("verify",))
    parser.add_argument("--pool")
    parser.add_argument("--model")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--variant")
    parser.add_argument("--out", type=Path, default=Path("outputs/queries.csv.gz"))
    a = parser.parse_args()
    if a.group == "verify":
        verify()
    else:
        export(a.group, a.out, a.pool, a.model, a.seed, a.variant)
