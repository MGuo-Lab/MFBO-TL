"""Gaussian processes for the nAUC experiments (Supplementary Note 1)."""

import gpytorch
import numpy as np
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood

import baselines as XB
import benchmark as B
from benchmark import expected_improvement

F64 = torch.float64


def unit(X, bounds):
    lo, hi = bounds
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    return (np.asarray(X, float) - lo) / span


def post(model, Xt):
    model.eval()
    with torch.no_grad():
        p = model.posterior(Xt)
        return p.mean.cpu().numpy().ravel(), np.maximum(
            p.variance.sqrt().cpu().numpy().ravel(), 1e-9
        )


# ----------------------------------------------------------------------------- GP-base variants
class UnitCubeGP:
    """Paper GP-base with unit-cube inputs; nothing else changes."""

    def __init__(self, input_dim, device=None, bounds=None, **kw):
        self.inner = B.MFGP(input_dim, device=device)
        self.bounds = bounds

    def fit(self, Xl, yl, Xh, yh):
        self.inner.fit(unit(Xl, self.bounds), yl, unit(Xh, self.bounds), yh)

    def predict(self, X):
        return self.inner.predict(unit(X, self.bounds))


def _adam_to_convergence(params, loss_fn, max_steps=2000, min_steps=300, win=50, tol=1e-3):
    """Full-batch Adam; stop when the mean loss of the last `win` steps improves on the previous window by < tol."""
    opt = torch.optim.Adam(params)
    hist = []
    for t in range(1, max_steps + 1):
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        opt.step()
        hist.append(float(loss))
        if t >= min_steps and t % win == 0:
            if np.mean(hist[-2 * win : -win]) - np.mean(hist[-win:]) < tol:
                break
    return t


class _StdTargets:
    def _prep(self, Xl, yl, Xh, yh):
        Xa = np.vstack(
            [
                np.hstack([Xl, np.zeros((len(Xl), 1))]),
                np.hstack([Xh, np.ones((len(Xh), 1))]),
            ]
        )
        ya = np.concatenate([np.ravel(yl), np.ravel(yh)]).astype(float)
        self.ym = float(ya.mean())
        self.ys = float(ya.std()) or 1.0
        return (
            torch.tensor(Xa, dtype=F64, device=self.device),
            torch.tensor((ya - self.ym) / self.ys, dtype=F64, device=self.device),
        )

    def _latent(self, X, fid):
        Xt = torch.tensor(
            np.hstack([X, np.full((len(X), 1), float(fid))]),
            dtype=F64,
            device=self.device,
        )
        self.model.eval()
        self.likelihood.eval()
        with torch.no_grad(), gpytorch.settings.cholesky_max_tries(6):
            p = self.model(Xt)  # latent posterior: no likelihood noise
            m = p.mean.cpu().numpy().ravel()
            s = p.variance.clamp_min(0).sqrt().cpu().numpy().ravel()
        return m * self.ys + self.ym, np.maximum(s * self.ys, 1e-9)

    def predict(self, X):
        return self._latent(X, 1)

    def predict_lf(self, X):
        return self._latent(X, 0)

    def diag(self):
        return dict(steps=getattr(self, "n_steps", np.nan))


class VariationalGP(_StdTargets):
    def __init__(self, input_dim, device=None, n_inducing=100, lr=0.01, **kw):
        self.input_dim = int(input_dim)
        self.device = device or torch.device("cpu")
        self.n_inducing = n_inducing
        self.lr = lr

    def fit(self, Xl, yl, Xh, yh):
        Xt, yt = self._prep(Xl, yl, Xh, yh)
        idx = torch.randperm(Xt.shape[0])[: min(self.n_inducing, Xt.shape[0])]
        self.model = XB._SparseMFGPModel(Xt[idx].clone(), self.input_dim).to(Xt)
        self.likelihood = GaussianLikelihood().to(Xt)
        self.model.train()
        self.likelihood.train()
        mll = gpytorch.mlls.VariationalELBO(self.likelihood, self.model, num_data=Xt.shape[0])
        params = [
            {"params": self.model.parameters(), "lr": self.lr},
            {"params": self.likelihood.parameters(), "lr": self.lr},
        ]
        with gpytorch.settings.cholesky_max_tries(6):
            self.n_steps = _adam_to_convergence(params, lambda: -mll(self.model(Xt), yt))


class DeepKernelGP(_StdTargets):
    def __init__(self, input_dim, device=None, bottleneck_dim=16, **kw):
        self.input_dim = int(input_dim)
        self.device = device or torch.device("cpu")
        self.bottleneck_dim = bottleneck_dim

    def fit(self, Xl, yl, Xh, yh):
        Xt, yt = self._prep(Xl, yl, Xh, yh)
        self.likelihood = GaussianLikelihood().to(Xt)
        self.model = XB._DKLMultiFidelityGP(
            Xt, yt, self.likelihood, self.input_dim, self.bottleneck_dim
        ).to(Xt)
        self.model.train()
        self.likelihood.train()
        mll = ExactMarginalLogLikelihood(self.likelihood, self.model)
        m = self.model
        params = [
            {"params": m.feature_extractor.parameters(), "lr": 1e-3},
            {"params": m.covar_module.parameters(), "lr": 1e-2},
            {"params": m.mean_module.parameters(), "lr": 1e-2},
            {"params": m.fidelity_kernel.parameters(), "lr": 1e-2},
            {"params": self.likelihood.parameters(), "lr": 1e-2},
        ]
        with gpytorch.settings.cholesky_max_tries(6):
            self.n_steps = _adam_to_convergence(params, lambda: -mll(self.model(Xt), yt))


class SFGP:
    """HF-only SingleTaskGP with unit-cube inputs and standardised targets."""

    def __init__(self, input_dim, device=None, bounds=None, unit_cube=True, **kw):
        self.device = device or torch.device("cpu")
        self.bounds = bounds
        self.unit_cube = unit_cube

    def _x(self, X):
        return unit(X, self.bounds) if self.unit_cube else np.asarray(X, float)

    def fit(self, Xh, yh):
        tx = torch.tensor(self._x(Xh), dtype=F64, device=self.device)
        ty = torch.tensor(np.ravel(yh).astype(float), dtype=F64, device=self.device).unsqueeze(-1)
        self.model = SingleTaskGP(tx, ty, outcome_transform=Standardize(m=1)).to(tx)
        fit_gpytorch_mll(ExactMarginalLogLikelihood(self.model.likelihood, self.model))

    def predict(self, X):
        return post(self.model, torch.tensor(self._x(X), dtype=F64, device=self.device))


def pick_ei(mean, std, best, excluded, pool, xi=0.01, scores=None):
    """Preserve a distinguishable raw EI winner. Resolve floating ties in log space.

    Remaining ties use lexicographic descriptor order then immutable source row ID.
    Source IDs travel with candidates when an in-memory pool is permuted.
    """
    from botorch.acquisition.analytic import _log_ei_helper

    if scores is None:
        scores = expected_improvement(mean, std, best, xi)
    available = np.ones(len(mean), dtype=bool)
    available[list(excluded)] = False
    ids = np.flatnonzero(available)
    if not len(ids):
        raise ValueError("No eligible EI candidate")
    if not np.isfinite(scores[ids]).all():
        raise ValueError("Nonfinite expected improvement")
    highest = np.max(scores[ids])
    if highest > 0:
        ids = ids[scores[ids] == highest]
    if len(ids) > 1:
        # Preserve the legacy small-standard-deviation cutoff exactly.
        sd = np.asarray(std, dtype=float)[ids]
        valid = sd >= 1e-10
        log_score = np.full(len(ids), -np.inf)
        z = (best - np.asarray(mean)[ids[valid]] - xi) / sd[valid]
        log_score[valid] = np.log(sd[valid]) + _log_ei_helper(torch.from_numpy(z)).numpy()
        ids = ids[log_score == log_score.max()]
    if len(ids) == 1:
        return int(ids[0])
    source_ids = getattr(pool, "candidate_ids", None)

    def key(i):
        return tuple(pool.X[i]), None if source_ids is None else source_ids[i]

    ordered = sorted(ids, key=key)
    if key(ordered[0]) == key(ordered[1]):
        raise ValueError("Indistinguishable descriptors require persistent candidate IDs")
    return int(ordered[0])


MODELS = {
    "GP-base": UnitCubeGP,
    "GP-SV": VariationalGP,
    "GP-DKL": DeepKernelGP,
    "SFGP": SFGP,
}
