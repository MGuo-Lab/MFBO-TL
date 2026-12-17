"""Run a fresh CPU search, or refit a published diagnostic at fixed observations."""

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
import torch

from models import controls, correction, gp, networks
from study.records import (
    BASELINES,
    DATA,
    GP,
    POOLS,
    PRIMARY,
    ROOT,
    history,
    integral,
    median,
    targets,
    trajectory,
)

NEURAL = {
    "NN-base": networks.DNGOJoint,
    "NN-PtJ": networks.TwoStageJoint,
    "NN-E2E": networks.DNGOGradient,
    "NN-SPS": networks.SoftParameterSharing,
    "NN-MMD": networks.DomainAdaptationMMD,
}
ARMS = [
    "offset refit",
    "offset only",
    "input only",
    "NN+BLR",
    "random",
    "learned-only",
    "random-only",
    "HF-only",
    "GP+GP",
    "GP+BLR",
    "NN+GP",
]
CROSSED = ["GP+GP", "GP+BLR", "NN+GP"]
CPU = torch.device("cpu")


def design(suite, pool, model, seed):
    """Construct a paired design without inspecting the recorded observations."""
    grid = suite in ("reference", "grid", "tie-grid")
    if suite in ("grid", "tie-grid"):
        if pool not in set(pd.read_csv(DATA / "grid_manifest.csv").cell_id):
            raise ValueError("Use a controlled pool such as cell_00")
    elif suite in ("reference", "price"):
        if pool != "Polarizability":
            raise ValueError("Use --pool Polarizability")
    elif pool not in POOLS:
        raise ValueError(f"Unknown pool {pool}")
    options = {
        "benchmark": [*NEURAL, *GP, *BASELINES],
        "grid": [*NEURAL, *GP],
        "control": ARMS,
        "tie": GP,
        "tie-grid": GP,
        "reference": [*PRIMARY, *BASELINES],
        "price": ["SFGP", *[m + "@" + q for m in ("NN-base", "GP-base") for q in ("0.17", "0.5")]],
    }
    if model not in options[suite]:
        raise ValueError(f"{suite} models are {options[suite]}")
    with np.load(DATA / "features.npz") as z:
        X = z["grid" if grid else pool]
    h, l = targets(pool)
    rho, n = (0.1, 5) if grid else POOLS[pool][1:3]
    idx = correction.fps(X, n + 2, seed)
    if model in (*BASELINES, "HF-only"):
        rho, n = 0, 0
    elif suite == "price":
        rho = float(model.split("@")[1])
        n = int(1.5 / rho)
    r = SimpleNamespace(
        suite=suite,
        pool=pool,
        model=model,
        seed=seed,
        rho=rho,
        budget=50 if grid else 30,
        initial=n + 2,
    )
    return r, X, h, l, idx[:n].tolist(), idx[-2:].tolist()


def fit(arm, X, h, l, L, H, phi=None):
    """Fit a new model on the observations available at each fidelity."""
    d = X.shape[1]
    bounds = X.min(axis=0), X.max(axis=0)
    if arm in gp.MODELS:
        model = gp.MODELS[arm](d, device=CPU, bounds=bounds)
    elif arm == "NN+GP":
        model = controls.ResidualGP(d, bounds=bounds, pool_X=X)
    elif arm in ("GP+BLR", "GP+GP"):
        model = controls.GPLF(
            d, bounds=bounds, pool_X=X, corr="scalar" if arm == "GP+BLR" else "rg"
        )
    elif arm == "HF-only":
        model = correction.HFOnlyNet(d)
    else:
        model = NEURAL.get(arm, networks.DNGOJoint)(d, device=CPU)
    if arm in ("SFGP", "HF-only"):
        model.fit(X[H], h[H])
    else:
        model.fit(X[L], l[L], X[H], h[H])
    if arm in gp.MODELS or arm in CROSSED:
        return model
    return correction.Head(model, X[H], h[H], phi, arm)


def choose(arm, X, h, l, L, H, high, phi, ties):
    pred = fit(arm, X, h, l, L, H, phi)
    mu, sd = pred.predict(X)
    if not np.isfinite(mu).all() or not np.isfinite(sd).all():
        raise ArithmeticError("Nonfinite predictions")
    if high and arm != "SFGP":
        mu[H] = np.inf
        return int(mu.argmin())
    excluded = H if high else L
    best = float(h[H].min())
    if not ties and (arm in gp.MODELS or arm in CROSSED):
        return gp.pick_ei(
            mu, sd, best, excluded, SimpleNamespace(X=X, candidate_ids=np.arange(len(X)))
        )
    ei = networks.expected_improvement(mu, sd, best)
    ei[excluded] = -np.inf
    return int(ei.argmax())


def reset(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def search(r, X, h, l, low, high, steps=None):
    reset(r.seed)
    rng = np.random.RandomState(1000 + r.seed)
    arm = r.model.split("@")[0]
    phi = None
    if arm in ("random", "random-only"):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(10000 + r.seed)
            phi = networks.LFNetwork(X.shape[1], 64).eval()
    low, high = low.copy(), high.copy()
    ids = low + high
    fidelity = [False] * len(low) + [True] * len(high)
    spent = 2 + r.rho * len(low)
    block = int(1 / r.rho) if r.rho else 0
    count = 0
    short = (
        r.suite == "price"
        or (r.suite == "reference" and r.rho)
        or arm in ("input only", "offset refit")
    )
    while steps is None or len(ids) - r.initial < steps:
        remaining = r.budget - spent
        if short and (h[high].min() == h.min() or remaining + (count - block) * r.rho < 1 - 1e-8):
            break
        hf = count >= block
        if r.budget == 50 and r.rho and remaining < 1:
            # The original controlled experiment spends fractional remainders on LF.
            hf = False
        cost = 1 if hf else r.rho
        if remaining + (0 if r.budget == 50 else 1e-8) < cost:
            break
        L, H = sorted(low), sorted(high)
        if arm == "Random HF":
            selected = int(rng.choice(np.setdiff1d(np.arange(len(X)), H)))
        else:
            selected = choose(arm, X, h, l, L, H, hf, phi, r.suite.startswith("tie"))
        (high if hf else low).append(selected)
        ids.append(selected)
        fidelity.append(hf)
        count = 0 if hf else count + 1
        spent += cost
    return np.asarray(ids), np.asarray(fidelity)


def saved(r):
    for a, ids, hi in history():
        if (a.suite, a.pool, a.model, a.seed) == (r.suite, r.pool, r.model, r.seed):
            return ids, hi
    raise ValueError("No archived run for this combination")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--suite",
        default="benchmark",
        choices=["benchmark", "grid", "price", "control", "reference", "tie", "tie-grid"],
    )
    p.add_argument("--pool", default="FreeSolv")
    p.add_argument("--model", default="NN-base")
    p.add_argument("--seed", default=42, type=int)
    p.add_argument(
        "--steps", type=int, help="Limit the number of adaptive queries for a smoke test"
    )
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "refits")
    p.add_argument(
        "--compare",
        action="store_true",
        help="After searching, compare every candidate with the recorded sequence",
    )
    p.add_argument(
        "--diagnostic",
        choices=["profile", "swap"],
        help="Refit at fixed observations on a recorded benchmark path",
    )
    a = p.parse_args()
    if a.steps is not None and a.steps < 0:
        p.error("Use a non-negative step limit")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args = design(a.suite, a.pool, a.model, a.seed)
    r, X, h, l = args[:4]
    suffix = a.diagnostic or ("full" if a.steps is None else f"steps{a.steps}")
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"{r.suite}_{r.pool}_{r.model.replace(' ', '-')}_{r.seed}_{suffix}.csv"
    if a.diagnostic:
        if a.steps is not None or r.suite != "benchmark":
            p.error("Use a complete benchmark design for diagnostics")
        from models.diagnostics import run

        return run(a.diagnostic, r, X, h, l, *saved(r), fit, reset, path, a.compare)
    ids, hi = search(*args, a.steps)
    costs = np.cumsum(np.where(hi, 1.0, r.rho)).round(8)
    regret = np.minimum.accumulate(np.where(hi, h[ids], np.inf)) - h.min()
    regret[: r.initial - 1] = np.nan
    pd.DataFrame(
        dict(
            candidate=ids,
            fidelity=np.where(hi, "HF", "LF"),
            initial=np.arange(len(ids)) < r.initial,
            spent=costs,
            value=np.where(hi, h[ids], l[ids]),
            regret=regret,
        )
    ).to_csv(path, index=False)
    print(path)
    if a.steps is None:
        cost, y = trajectory(r, ids, hi)
        score = integral(cost, y, median(r.pool), r.budget, 3.5 if a.suite == "price" else None)
        print(f"nAUC {score:.10f}")
    if a.compare:
        ref, high = saved(r)
        n = min(len(ids), len(ref))
        different = np.flatnonzero((ids[:n] != ref[:n]) | (hi[:n] != high[:n]))
        if len(different):
            i = different[0]
            raise SystemExit(
                f"First difference at row {i} (zero-based). Computed candidate {ids[i]}, recorded {ref[i]}."
            )
        if (a.steps is None and len(ids) != len(ref)) or (
            a.steps is not None and len(ids) != min(len(ref), a.steps + r.initial)
        ):
            raise SystemExit(f"Sequence lengths differ. Computed {len(ids)}, recorded {len(ref)}.")
        print(f"Matched all {n} candidate IDs and fidelity labels.")


if __name__ == "__main__":
    main()
