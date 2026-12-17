"""Optional refits on fixed observation sets for the shear and cost analyses."""

import numpy as np
import pandas as pd
import torch

from study.records import ARCHIVE, DATA, MAIN, PRIMARY, targets

from . import flops, networks


def profiles(r, X, h, l, ids, hi, fit, reset):
    from torch.utils.flop_counter import FlopCounterMode

    if r.model not in PRIMARY:
        raise ValueError("Select one of the four primary models")
    rows = []
    for stage, n in enumerate(np.rint(np.linspace(r.initial, len(ids) - 1, 5)).astype(int)):
        reset(r.seed)
        H = np.sort(ids[:n][hi[:n]])
        L = np.sort(ids[:n][~hi[:n]])
        custom = flops._linalg_formulas()
        with FlopCounterMode(display=False, custom_mapping=custom) as train:
            pred = fit(r.model, X, h, l, L, H)
        with FlopCounterMode(display=False, custom_mapping=custom) as evaluate:
            mu, _ = pred.predict(X)
        if not np.isfinite(mu).all():
            raise ArithmeticError("Nonfinite predictions")
        a, b = train.get_total_flops(), evaluate.get_total_flops()
        if r.model == "NN-base":
            a += flops.blr_fit_flops(len(H), len(pred.m))
            b += flops.blr_predict_flops(len(X), len(pred.m))
        rows.append([r.pool, r.model, r.seed, stage, n, len(L), len(H), a, b])
    return pd.DataFrame(
        rows,
        columns=[
            "pool",
            "model",
            "seed",
            "stage",
            "observations",
            "n_lf",
            "n_hf",
            "fit_flops",
            "predict_flops",
        ],
    )


def swap(r, X, h, ids, hi, fit, reset):
    if r.pool not in MAIN[6:] or r.model != "NN-base":
        raise ValueError("Select an Elastic pool with NN-base")
    reset(r.seed)
    chem = pd.read_csv(DATA / "elastic_index.csv")
    index = {name: chem.index[chem.formula == name].item() for name in ("BeCN2", "WC")}
    rows = []
    for step in range(r.initial, len(ids)):
        if not hi[step]:
            # Only these two constructors consume random weights at an LF step.
            networks.LFNetwork(X.shape[1], 64)
            networks.HFNetwork(X.shape[1], 64)
            continue
        H = np.sort(ids[:step][hi[:step]])
        L = np.sort(ids[:step][~hi[:step]])
        state = torch.get_rng_state()
        for p in MAIN[6:]:
            torch.set_rng_state(state)
            pred = fit(r.model, X, h, targets(p)[1], L, H)
            mu, sd = pred.predict(X)
            eligible = mu.copy()
            eligible[H] = np.inf
            row = dict(
                seed=r.seed,
                design=r.pool[8:],
                LF=p[8:],
                decision=len(H) - 1,
                nlf=len(L),
                nhf=len(H),
                cost=round(len(H) + r.rho * len(L) + 1, 8),
                observed=ids[step],
                predicted=eligible.argmin(),
                target_unseen=int(not np.isin(list(index.values()), ids[:step]).any()),
            )
            for name, i in index.items():
                row.update(
                    {
                        name + "_L": int(i in L),
                        name + "_H": int(i in H),
                        name + "_mu": -mu[i],
                        name + "_rank": 1 + np.count_nonzero(mu < mu[i]),
                        name + "_sd": sd[i],
                    }
                )
            row["gap_WC_minus_BeCN2"] = row["WC_mu"] - row["BeCN2_mu"]
            row["WC_first"] = int(row["gap_WC_minus_BeCN2"] > 0)
            rows.append(row)
    return pd.DataFrame(rows)


def run(kind, r, X, h, l, ids, hi, fit, reset, path, compare):
    if kind == "profile":
        df = profiles(r, X, h, l, ids, hi, fit, reset)
        src = "profiles.csv"
        key = ["pool", "model", "seed", "stage"]
    else:
        df = swap(r, X, h, ids, hi, fit, reset)
        src = "frozen.csv"
        key = ["seed", "design", "LF", "decision"]
    df.to_csv(path, index=False)
    print(path)
    if compare:
        new = df.set_index(key)
        ref = pd.read_csv(ARCHIVE / src).set_index(key).loc[new.index, new.columns]
        # Enforce exact choices, ranks and counters. The LF network uses float32.
        continuous = [c for c in new if c.endswith(("_mu", "_sd")) or c.startswith("gap_")]
        pd.testing.assert_frame_equal(
            new.drop(columns=continuous),
            ref.drop(columns=continuous),
            check_dtype=False,
            check_exact=True,
        )
        if continuous:
            err = (new[continuous] - ref[continuous]).abs().max().max()
            print(f"Maximum prediction difference {err:.2g} GPa")
            np.testing.assert_allclose(new[continuous], ref[continuous], rtol=0, atol=1.0e-4)
        print(f"Matched {len(df)} recorded {kind} rows.")
