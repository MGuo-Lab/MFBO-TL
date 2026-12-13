"""Cost-weighted scores for piecewise-constant, best-so-far HF regret."""

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pools

DATA = ROOT / "results" / "nauc"
MOLECULES = ["FreeSolv", "Polarizability", "HOPV15"]
MATERIALS = [
    "COFs",
    "Matbench-Gap",
    "ExptGap-PBE",
    "Elastic-CHGNet",
    "Elastic-SevenNet",
    "Elastic-MatterSim",
]
MAIN = MOLECULES + MATERIALS
SYNTHETIC = ["Branin-Fav", "Branin-Unfav", "Park-Fav", "Park-Unfav"]
ORDER = SYNTHETIC + ["COFs"] + MOLECULES + MATERIALS[1:]
NEURAL = ["NN-base", "NN-PtJ", "NN-E2E", "NN-SPS", "NN-MMD"]
GP = ["GP-base", "GP-SV", "GP-DKL"]
SURROGATES = NEURAL + GP
BASELINES = ["SFGP", "Random HF"]
MODELS = SURROGATES + BASELINES
GROUPS = ("networks", "gp", "grid", "matched", "ablation", "portfolio")


@lru_cache(None)
def objectives(name):
    cfg = pools.config(name)
    df = pd.read_csv(ROOT / "data" / cfg["csv"], usecols=["HF", "LF"])
    return df[["HF", "LF"]].to_numpy(dtype=float) * (-1 if cfg["negate"] else 1)


def median_regret(hf):
    return float(np.median(hf - hf.min()))


def nauc(cost, regret, budget, median, start=None):
    """Integrate from the initial design or a later common starting cost.

    A new HF result affects only subsequent spending. Carry the last level
    to the budget, even if the remaining balance cannot pay for another query.
    """
    t = np.asarray(cost, dtype=float)
    y = np.asarray(regret, dtype=float)
    if t.ndim != 1 or not len(t) or t.shape != y.shape or not np.isfinite(t + y).all():
        raise ValueError("Expected matching finite trajectories")
    if (np.diff(t) <= 0).any() or (np.diff(y) > 1e-10).any() or y.min() < 0:
        raise ValueError("Expected increasing costs and non-increasing simple regret")
    start = t[0] if start is None else float(start)
    if (
        not np.isfinite([start, budget, median]).all()
        or start < t[0] - 1e-9
        or not start < budget
        or median <= 0
    ):
        raise ValueError("Invalid scoring window or median regret")
    eps = 0.01 * median
    edges = np.clip(np.r_[t, budget], start, budget)
    scaled = np.log1p(y / eps) / np.log1p(median / eps)
    return float((scaled * np.diff(edges)).sum() / (budget - start))


def load(group):
    """Yield metadata, cumulative cost, regret and candidate IDs for each run."""
    if group not in GROUPS:
        raise KeyError(group)
    meta = pd.read_csv(DATA / f"{group}.csv", float_precision="round_trip")
    if meta.duplicated(["pool", "model", "seed", "variant"]).any():
        raise ValueError(f"Duplicate run in {group}")
    with np.load(DATA / f"{group}.npz", allow_pickle=False) as z:
        t, y, ids = z["cost"], z["regret"], z["candidate"]
    if (
        len(t) != len(y)
        or len(t) != meta.length.sum()
        or len(ids) != len(t) + (meta.initial_lf + meta.initial_hf - 1).sum()
    ):
        raise ValueError(f"Invalid offsets in {group}")
    i = j = 0
    for row in meta.itertuples(index=False):
        end = i + row.length
        stop = j + row.length + row.initial_hf + row.initial_lf - 1
        yield row, t[i:end], y[i:end], ids[j:stop]
        i, j = end, stop
