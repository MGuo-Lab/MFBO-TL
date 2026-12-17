"""Crossed GP/neural LF predictors and GP/linear residual corrections."""

import math

import numpy as np
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.constraints import GreaterThan
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.priors import LogNormalPrior
from sklearn.preprocessing import StandardScaler

from . import correction as RT
from . import networks as B

F64 = torch.float64


SQRT2, SQRT3 = math.sqrt(2), math.sqrt(3)


def dim_scaled_lognormal(d):
    """Hvarfner et al. (2024) lengthscale prior for d input dimensions; returns (prior, mode)."""
    loc, scale = SQRT2 + 0.5 * math.log(d), SQRT3
    return LogNormalPrior(loc, scale), math.exp(loc - scale**2)


def unit(X, bounds):
    lo, hi = bounds
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    return (np.asarray(X, float) - lo) / span


def matern(d, active=None):
    prior, mode = dim_scaled_lognormal(d)
    return MaternKernel(
        nu=2.5,
        ard_num_dims=d,
        active_dims=active,
        lengthscale_prior=prior,
        lengthscale_constraint=GreaterThan(2.5e-2, transform=None, initial_value=mode),
    )


def ln_lik():
    return GaussianLikelihood(
        noise_prior=LogNormalPrior(-4.0, 1.0),
        noise_constraint=GreaterThan(1e-4, transform=None, initial_value=math.exp(-5.0)),
    )


def fit_exact(build):
    """MAP fit by L-BFGS-B with one fresh restart on failure."""
    err = None
    for _ in range(2):
        model = build()
        try:
            fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
            return model
        except Exception as e:
            err = e
    raise err


def post(model, Xt):
    model.eval()
    with torch.no_grad():
        p = model.posterior(Xt)
        return p.mean.cpu().numpy().ravel(), np.maximum(
            p.variance.sqrt().cpu().numpy().ravel(), 1e-9
        )


class ResidualGP:
    """Fit a GP to HF residuals on descriptors and the neural LF prediction."""

    def __init__(self, input_dim, device=None, bounds=None, pool_X=None, **kw):
        self.input_dim = int(input_dim)
        self.device = device or torch.device("cpu")
        self.bounds = bounds
        self.pool_X = pool_X

    def _raw(self, X):
        tl = self.tl
        Xt = torch.FloatTensor(tl.scaler_x.transform(X)).to(tl.device)
        lo, _ = RT._lf_out_and_phi(tl, Xt)
        return lo.ravel()

    def _feats(self, X, lo):
        return np.hstack([unit(X, self.bounds), ((lo - self.glo) / self.gspan).reshape(-1, 1)])

    def fit(self, Xl, yl, Xh, yh):
        self.tl = B.DNGOJoint(self.input_dim, device=self.device)
        self.tl.fit(Xl, yl, Xh, yh)
        lo_pool = self._raw(self.pool_X)
        self._pool = lo_pool
        self.glo = float(lo_pool.min())
        self.gspan = float(max(lo_pool.max() - lo_pool.min(), 1e-12))
        ys = self.tl.scaler_y.transform(np.asarray(yh).reshape(-1, 1)).ravel()
        lo = self._raw(Xh)
        Fh = self._feats(Xh, lo)
        D = Fh.shape[1]
        tx = torch.tensor(Fh, dtype=F64, device=self.device)
        ty = torch.tensor(ys - lo, dtype=F64, device=self.device).unsqueeze(-1)
        self.gp = fit_exact(
            lambda: SingleTaskGP(
                tx,
                ty,
                likelihood=ln_lik(),
                covar_module=ScaleKernel(matern(D)),
                outcome_transform=Standardize(m=1),
            ).to(tx)
        )

    def predict(self, X):
        if X is self.pool_X:
            lo = self._pool
        else:
            lo = self._raw(X)
        m, s = post(self.gp, torch.tensor(self._feats(X, lo), dtype=F64, device=self.device))
        sc = float(self.tl.scaler_y.scale_[0])
        return self.tl.scaler_y.inverse_transform((lo + m).reshape(-1, 1)).ravel(), np.maximum(
            s * sc, 1e-9
        )


class GPLF:
    """GP prediction at LF followed by a scalar BLR or a residual GP at HF."""

    def __init__(self, input_dim, device=None, bounds=None, corr="scalar", pool_X=None, **kw):
        self.d = int(input_dim)
        self.device = device or torch.device("cpu")
        self.bounds = bounds
        self.corr = corr
        self.pool_X = pool_X

    def _mL(self, X):
        m, _ = post(self.gp_lf, torch.tensor(unit(X, self.bounds), dtype=F64, device=self.device))
        return (m - self.sc.mean_[0]) / self.sc.scale_[0]

    def fit(self, Xl, yl, Xh, yh):
        yl = np.ravel(yl).astype(float)
        yh = np.ravel(yh).astype(float)
        self.sc = StandardScaler().fit(np.concatenate([yl, yh]).reshape(-1, 1))
        txl = torch.tensor(unit(Xl, self.bounds), dtype=F64, device=self.device)
        tyl = torch.tensor(yl, dtype=F64, device=self.device).unsqueeze(-1)
        self.gp_lf = fit_exact(
            lambda: SingleTaskGP(
                txl,
                tyl,
                likelihood=ln_lik(),
                covar_module=ScaleKernel(matern(self.d)),
                outcome_transform=Standardize(m=1),
            ).to(txl)
        )
        ys = self.sc.transform(yh.reshape(-1, 1)).ravel()
        lo = self._mL(Xh)
        if self.corr == "scalar":
            Z = np.column_stack([lo, np.ones(len(lo))])
            self.m, self.S, _, self.beta = RT.blr_fit(
                Z, ys - lo, np.array([10.0, 1.0]), 10.0, ev_dims=np.arange(1, 1)
            )
        else:
            lp = self._mL(self.pool_X)
            self.glo = float(lp.min())
            self.gspan = float(max(lp.max() - lp.min(), 1e-12))
            self._lp = lp
            F_ = np.hstack([unit(Xh, self.bounds), ((lo - self.glo) / self.gspan).reshape(-1, 1)])
            tx = torch.tensor(F_, dtype=F64, device=self.device)
            ty = torch.tensor(ys - lo, dtype=F64, device=self.device).unsqueeze(-1)
            self.gp = fit_exact(
                lambda: SingleTaskGP(
                    tx,
                    ty,
                    likelihood=ln_lik(),
                    covar_module=ScaleKernel(matern(F_.shape[1])),
                    outcome_transform=Standardize(m=1),
                ).to(tx)
            )

    def predict(self, X):
        lo = self._lp if (self.corr == "rg" and X is self.pool_X) else self._mL(X)
        if self.corr == "scalar":
            Z = np.column_stack([lo, np.ones(len(lo))])
            d_s, sd_s = RT.blr_predict(Z, self.m, self.S, self.beta)
        else:
            F_ = np.hstack([unit(X, self.bounds), ((lo - self.glo) / self.gspan).reshape(-1, 1)])
            d_s, sd_s = post(self.gp, torch.tensor(F_, dtype=F64, device=self.device))
        sc = float(self.sc.scale_[0])
        return self.sc.inverse_transform((lo + d_s).reshape(-1, 1)).ravel(), np.maximum(
            sd_s * sc, 1e-9
        )
