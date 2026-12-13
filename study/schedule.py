"""End-of-window rules for the fixed LF/HF schedule."""

from .metrics import GP, MAIN, MATERIALS, NEURAL


def scored_prefix(pool, model, group, variant):
    """Some 30-unit windows were extracted from longer searches.

    For these runs, if the next scheduled HF query would exceed the
    scoring window, its cost and any subsequent LF calls are outside it.
    Runs that stopped at the budget could use the remaining balance for LF.
    """
    if pool not in MAIN or model not in NEURAL + GP or variant == "HF-only":
        return False
    if pool == "FreeSolv" or model in GP or group == "matched":
        return True
    if group == "portfolio":
        return pool in MATERIALS[2:] and variant == "greedy"
    return pool in MATERIALS[2:] or (pool in ("HOPV15", "Matbench-Gap") and model != "NN-base")


def choose_fidelity(remaining, low_count, rho, prefix):
    """Return H, L or None for the next affordable evaluation."""
    # Only prefix runs accepted a completed evaluation within rounding
    # tolerance of the cut. Keep native stopping decisions for other runs.
    balance = remaining + (1e-9 if prefix else 0.0)
    if low_count >= int(1 / rho):
        if balance >= 1:
            return "H"
        if prefix:
            return None
    return "L" if balance >= rho else None


def costs_for_design(pool, model, group, variant, budget):
    """Independently reconstruct the expenditure for an archived design."""
    from .metrics import objectives, pools

    cfg = pools.config(pool)
    rho = cfg["cost_ratio"]
    single = variant == "HF-only" or model not in NEURAL + GP
    low = 0 if single else max(2, int(0.05 * cfg["init_budget"] / rho))
    cost = [2 + low * rho]
    count = 0
    prefix = scored_prefix(pool, model, group, variant)
    n = len(objectives(pool))
    while True:
        rem = budget - cost[-1]
        if single:
            if rem < 1:
                break
            choice = "H"
        else:
            choice = choose_fidelity(rem, count, rho, prefix)
        if choice is None or (choice == "L" and low == n):
            break
        if choice == "H":
            count = 0
            cost.append(cost[-1] + 1)
        else:
            low += 1
            count += 1
            cost.append(cost[-1] + rho)
    return cost
