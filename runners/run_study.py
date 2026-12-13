"""Refit the models for a search using the nAUC study settings."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from study.metrics import GP, GROUPS, MODELS, NEURAL, median_regret, nauc, pools
from study.schedule import choose_fidelity, scored_prefix

NETWORK = dict(
    zip(
        NEURAL,
        [
            "DNGOJoint",
            "TwoStageJoint",
            "DNGOGradient",
            "SoftParameterSharing",
            "DomainAdaptationMMD",
        ],
    )
)
POLICIES = {
    "greedy": "hf_argmin",
    "EI": "hf_ei",
    "PI": "hf_pi",
    "LCB": "hf_ucb",
    "MES": "hf_mes",
    "TS": "hf_ts",
}
HEADS = {
    "full": {},
    "scalar": {"HEAD_PHI": "none"},
    "random": {"HEAD_PHI": "random"},
    "offset-only": {"HEAD_SCALAR": "0"},
    "input-only": {"HEAD_OFFSET": "0"},
    "HF-only": {"HF_ONLY": "1"},
}


def gaussian(bench, cfg, name, policy, seed, device):
    import run_tl
    import torch

    import study_gp

    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed + 1000)
    X, hf, lf = bench.X, bench.y_hf, bench.y_lf
    rho = bench.cost_ratio
    init = cfg["init_budget"]
    nl = max(2, int(0.05 * init / rho))
    nh = max(2, int(0.05 * init))
    idx = run_tl.fps(X, nl + nh, seed)
    single = name in ("SFGP", "Random HF")
    low = [] if single else list(idx[:nl])
    high = list(idx[nl:])
    cur = len(low) * rho + len(high)
    log = [
        dict(step=0, fid=f, idx=i, budget=cur)
        for f, seq in [("L0", low), ("H0", high)]
        for i in seq
    ]
    time = [cur]
    regret = [hf[high].min() - bench.f_star]
    bounds = (X.min(axis=0), X.max(axis=0))
    count = 0
    budget = cfg["budget"]
    while True:
        rem = budget - cur
        if single:
            if rem < 1:
                break
            query_h = True
        else:
            fidelity = choose_fidelity(rem, count, rho, cfg["prefix"])
            if fidelity is None:
                break
            query_h = fidelity == "H"
        H, L = np.sort(high), np.sort(low)
        exclude = H if query_h else L
        if len(exclude) == len(X):
            break
        if name == "Random HF":
            nxt = int(rng.choice(np.setdiff1d(np.arange(len(X)), H)))
        else:
            model = study_gp.MODELS[name](X.shape[1], device=device, bounds=bounds)
            if single:
                model.fit(X[H], hf[H])
            else:
                model.fit(X[L], lf[L], X[H], hf[H])
            mu, sd = model.predict(X)
            if not np.isfinite(mu + sd).all():
                raise ValueError("Nonfinite prediction")
            if single or (not query_h and policy == "EI"):
                nxt = study_gp.pick_ei(mu, sd, float(hf[H].min()), exclude, bench)
            else:
                mu[exclude] = np.inf
                nxt = int(np.argmin(mu))
        if query_h:
            high.append(nxt)
            cur += 1
            count = 0
        else:
            low.append(nxt)
            cur += rho
            count += 1
        log.append(dict(step=len(time), fid="H" if query_h else "L", idx=nxt, budget=cur))
        time.append(cur)
        regret.append(hf[high].min() - bench.f_star)
    return dict(budgets=time, regrets=regret, plog=log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", default="COFs")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=["NN-base"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument(
        "--lf",
        choices=POLICIES,
        help="Default is greedy for neural networks, EI for GPs",
    )
    parser.add_argument("--head", choices=HEADS, default="full")
    parser.add_argument(
        "--budget",
        type=float,
        help="Override scoring budget for a diagnostic or portfolio run",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "searches")
    parser.add_argument(
        "--check", choices=GROUPS, help="Compare each refit with this archive after saving"
    )
    args = parser.parse_args()
    if args.head != "full" and args.models != ["NN-base"]:
        parser.error("Head ablations use NN-base")
    if args.lf and any(
        m not in NEURAL and (m not in GP or args.lf not in ("greedy", "EI")) for m in args.models
    ):
        parser.error("Invalid LF acquisition for a requested model")
    # Use command line settings, independent of environment variables in older experiments.
    os.environ.update(
        {
            "HF_HEAD": "blr_replace",
            "HEAD_PHI": "learned",
            "HF_ONLY": "0",
            "HEAD_OFFSET": "1",
            "HEAD_SCALAR": "1",
            "HEAD_REMOVE_GL": "0",
            "RESUME_DIRS": "",
            "CKPT_DIR": "",
            "EXT_BUDGETS": "",
            "LF_TARGET": POLICIES[args.lf or "greedy"],
            **HEADS[args.head],
        }
    )
    import run_tl
    import torch

    torch.set_num_threads(1)
    device = torch.device("cpu")
    bench, cfg = pools.make_bench(args.pool, ROOT / "data")
    bench.candidate_ids = np.arange(len(bench.X))
    cfg["_name"] = args.pool
    cfg["study_schedule"] = choose_fidelity
    if args.check == "portfolio" and args.pool == "Matbench-Gap":
        cfg["budget"] = 20
    if args.budget is not None:
        cfg["budget"] = args.budget
    for name in args.models:
        policy = args.lf or ("greedy" if name in NEURAL else "EI")
        label = policy if name in NEURAL + GP and args.head != "HF-only" else "HF"
        group = args.check
        if group is None:
            if args.head != "full":
                group = "ablation"
            elif name == "NN-base" and policy == "EI":
                group = "matched"
            elif name in NEURAL and policy != "greedy":
                group = "portfolio"
            else:
                group = "primary"
        variant = args.head if group == "ablation" else policy
        cfg["prefix"] = scored_prefix(args.pool, name, group, variant)
        for seed in args.seeds:
            if name in NEURAL:
                r = run_tl.run_one(bench, cfg, NETWORK[name], seed, device)
                if np.isfinite(r["fit_failed_at"]):
                    raise RuntimeError("Fit failed before budget")
            else:
                r = gaussian(bench, cfg, name, policy, seed, device)
            t, rgt = np.asarray(r["budgets"]), np.asarray(r["regrets"])
            score = nauc(t, rgt, cfg["budget"], median_regret(bench.y_hf))
            folder = (
                args.out
                / group
                / args.pool
                / name.replace(" ", "-")
                / f"{args.head}-{label}-B{cfg['budget']:g}"
                / str(seed)
            )
            folder.mkdir(parents=True, exist_ok=True)
            df = pd.DataFrame(r["plog"])
            df["cost"] = np.where(df.fid.str.startswith("H"), 1.0, bench.cost_ratio)
            df["regret"] = rgt[df.step]
            df["observed"] = np.where(
                df.fid.str.startswith("H"), bench.y_hf[df.idx], bench.y_lf[df.idx]
            )
            df.to_csv(folder / "queries.csv", index=False)
            pd.DataFrame(
                [
                    dict(
                        pool=args.pool,
                        model=name,
                        seed=seed,
                        head=args.head,
                        policy=label,
                        budget=cfg["budget"],
                        nAUC=score,
                        final_regret=rgt[-1],
                    )
                ]
            ).to_csv(folder / "summary.csv", index=False)
            print(f"{args.pool} {name}, seed {seed}, nAUC {score:.9f}", flush=True)

            if args.check:
                from study.records import compare

                compare(args.check, folder)


if __name__ == "__main__":
    main()
