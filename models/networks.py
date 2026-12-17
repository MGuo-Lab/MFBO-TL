"Training implementations for the five neural surrogates and GP-base."

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from botorch.fit import fit_gpytorch_mll
from botorch.models.gp_regression_fidelity import SingleTaskMultiFidelityGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.mlls import ExactMarginalLogLikelihood
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler


class LFNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2):
        super().__init__()
        layers = []
        in_dim = input_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.Tanh())
            in_dim = hidden_dim
        self.feature_net = nn.Sequential(*layers)
        self.out_layer = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        return self.out_layer(self.feature_net(x))

    def extract_features(self, x):
        return self.feature_net(x)


class HFNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2):
        super().__init__()
        layers = []
        in_dim = input_dim + 1
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.Tanh())
            in_dim = hidden_dim
        self.feature_net = nn.Sequential(*layers)
        self.out_layer = nn.Linear(hidden_dim, 1)

    def forward(self, x, y_lf):
        combined = torch.cat([x, y_lf], dim=-1)
        delta = self.out_layer(self.feature_net(combined))
        return y_lf + delta

    def extract_features(self, x, y_lf):
        combined = torch.cat([x, y_lf], dim=-1)
        return self.feature_net(combined)


class BayesianLinearRegression:
    def __init__(self, alpha: float = 1.0, beta: float = 1.0):
        self.alpha = alpha
        self.beta = beta
        self.m_N = None
        self.S_N = None
        self.fitted = False

    def fit(self, Phi: np.ndarray, y: np.ndarray):
        Phi = np.asarray(Phi)
        y = np.asarray(y).flatten()
        (N, D) = Phi.shape
        Phi_bias = np.hstack([Phi, np.ones((N, 1))])
        D_bias = D + 1
        S_0_inv = self.alpha * np.eye(D_bias)
        S_N_inv = S_0_inv + self.beta * (Phi_bias.T @ Phi_bias)
        S_N_inv += 1e-06 * np.eye(D_bias)
        try:
            self.S_N = np.linalg.inv(S_N_inv)
        except np.linalg.LinAlgError:
            self.S_N = np.linalg.pinv(S_N_inv)
        self.m_N = self.beta * (self.S_N @ Phi_bias.T @ y)
        self.fitted = True


class BaseModel:
    def __init__(self, input_dim: int, hidden_dim: int = 64, device=None):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.scaler_x = StandardScaler()
        self.scaler_y = StandardScaler()
        self.is_fitted = False
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lf_blr = None
        self.has_lf_blr = False

    def fit(self, X_lf, y_lf, X_hf, y_hf):
        raise NotImplementedError

    def predict(self, X) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def _fit_lf_blr(self, X_lf_t, y_lf):
        if not hasattr(self, "lf_net"):
            return
        self.lf_net.eval()
        with torch.no_grad():
            features = self.lf_net.extract_features(X_lf_t).cpu().numpy()
        self.lf_blr = BayesianLinearRegression(alpha=1.0, beta=1.0)
        self.lf_blr.fit(features, y_lf)
        self.has_lf_blr = True


class MFGP(BaseModel):
    def fit(self, X_lf, y_lf, X_hf, y_hf):
        (n_lf, n_hf) = (len(X_lf), len(X_hf))
        X_lf_fid = np.hstack([X_lf, np.zeros((n_lf, 1))])
        X_hf_fid = np.hstack([X_hf, np.ones((n_hf, 1))])
        X_all = np.vstack([X_lf_fid, X_hf_fid])
        y_all = np.concatenate([y_lf.flatten(), y_hf.flatten()])
        train_X = torch.tensor(X_all, dtype=torch.float64).to(self.device)
        train_Y = torch.tensor(y_all, dtype=torch.float64).unsqueeze(-1).to(self.device)
        self.model = SingleTaskMultiFidelityGP(
            train_X, train_Y, data_fidelities=[self.input_dim], outcome_transform=Standardize(m=1)
        ).to(self.device)
        mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        fit_gpytorch_mll(mll)
        self.is_fitted = True

    def predict(self, X) -> Tuple[np.ndarray, np.ndarray]:
        X_fid = np.hstack([X, np.ones((len(X), 1))])
        X_tensor = torch.tensor(X_fid, dtype=torch.float64).to(self.device)
        self.model.eval()
        with torch.no_grad():
            posterior = self.model.posterior(X_tensor)
            mean = posterior.mean.cpu().numpy().flatten()
            std = posterior.variance.sqrt().cpu().numpy().flatten()
        return (mean, np.maximum(std, 1e-06))


class TwoStageJoint(BaseModel):
    def __init__(self, input_dim, hidden_dim=64, stage1_epochs=100, stage2_epochs=100, device=None):
        super().__init__(input_dim, hidden_dim, device)
        self.stage1_epochs = stage1_epochs
        self.stage2_epochs = stage2_epochs

    def fit(self, X_lf, y_lf, X_hf, y_hf):
        X_all = np.vstack([X_lf, X_hf])
        y_all = np.concatenate([y_lf.flatten(), y_hf.flatten()])
        X_scaled = self.scaler_x.fit_transform(X_all)
        y_scaled = self.scaler_y.fit_transform(y_all.reshape(-1, 1)).flatten()
        (X_lf_s, X_hf_s) = (X_scaled[: len(X_lf)], X_scaled[len(X_lf) :])
        (y_lf_s, y_hf_s) = (y_scaled[: len(y_lf)], y_scaled[len(y_lf) :])
        X_lf_t = torch.FloatTensor(X_lf_s).to(self.device)
        y_lf_t = torch.FloatTensor(y_lf_s).view(-1, 1).to(self.device)
        X_hf_t = torch.FloatTensor(X_hf_s).to(self.device)
        y_hf_t = torch.FloatTensor(y_hf_s).view(-1, 1).to(self.device)
        self.lf_net = LFNetwork(self.input_dim, self.hidden_dim).to(self.device)
        self.hf_net = HFNetwork(self.input_dim, self.hidden_dim).to(self.device)
        opt = torch.optim.Adam(self.lf_net.parameters(), lr=0.001)
        for _ in range(self.stage1_epochs):
            opt.zero_grad()
            F.mse_loss(self.lf_net(X_lf_t), y_lf_t).backward()
            opt.step()
        # Keep the auxiliary LF fit in the profiled training workload.
        self._fit_lf_blr(X_lf_t, y_lf_s)
        opt = torch.optim.Adam(
            list(self.lf_net.parameters()) + list(self.hf_net.parameters()), lr=0.0001
        )
        for _ in range(self.stage2_epochs):
            opt.zero_grad()
            lf_loss = F.mse_loss(self.lf_net(X_lf_t), y_lf_t)
            y_lf_pred = self.lf_net(X_hf_t)
            hf_loss = F.mse_loss(self.hf_net(X_hf_t, y_lf_pred), y_hf_t)
            (0.3 * lf_loss + 0.7 * hf_loss).backward()
            opt.step()
        self._fit_lf_blr(X_lf_t, y_lf_s)
        self.is_fitted = True


class DNGOJoint(BaseModel):
    def __init__(self, input_dim, hidden_dim=64, epochs=300, alpha=0.5, device=None):
        super().__init__(input_dim, hidden_dim, device)
        self.epochs = epochs
        self.alpha = alpha

    def fit(self, X_lf, y_lf, X_hf, y_hf):
        X_all = np.vstack([X_lf, X_hf])
        y_all = np.concatenate([y_lf.flatten(), y_hf.flatten()])
        X_scaled = self.scaler_x.fit_transform(X_all)
        y_scaled = self.scaler_y.fit_transform(y_all.reshape(-1, 1)).flatten()
        (X_lf_s, X_hf_s) = (X_scaled[: len(X_lf)], X_scaled[len(X_lf) :])
        (y_lf_s, y_hf_s) = (y_scaled[: len(y_lf)], y_scaled[len(y_lf) :])
        X_lf_t = torch.FloatTensor(X_lf_s).to(self.device)
        y_lf_t = torch.FloatTensor(y_lf_s).view(-1, 1).to(self.device)
        X_hf_t = torch.FloatTensor(X_hf_s).to(self.device)
        y_hf_t = torch.FloatTensor(y_hf_s).view(-1, 1).to(self.device)
        self.lf_net = LFNetwork(self.input_dim, self.hidden_dim).to(self.device)
        self.hf_net = HFNetwork(self.input_dim, self.hidden_dim).to(self.device)
        opt = torch.optim.Adam(
            list(self.lf_net.parameters()) + list(self.hf_net.parameters()),
            lr=0.001,
            weight_decay=0.0001,
        )
        for _ in range(self.epochs):
            opt.zero_grad()
            lf_loss = F.mse_loss(self.lf_net(X_lf_t), y_lf_t)
            with torch.no_grad():
                y_lf_pred = self.lf_net(X_hf_t)
            hf_loss = F.mse_loss(self.hf_net(X_hf_t, y_lf_pred), y_hf_t)
            ((1 - self.alpha) * lf_loss + self.alpha * hf_loss).backward()
            opt.step()
        self._fit_lf_blr(X_lf_t, y_lf_s)
        self.is_fitted = True


class DNGOGradient(BaseModel):
    def __init__(self, input_dim, hidden_dim=64, epochs=300, device=None):
        super().__init__(input_dim, hidden_dim, device)
        self.epochs = epochs

    def fit(self, X_lf, y_lf, X_hf, y_hf):
        X_all = np.vstack([X_lf, X_hf])
        y_all = np.concatenate([y_lf.flatten(), y_hf.flatten()])
        X_scaled = self.scaler_x.fit_transform(X_all)
        y_scaled = self.scaler_y.fit_transform(y_all.reshape(-1, 1)).flatten()
        (X_lf_s, X_hf_s) = (X_scaled[: len(X_lf)], X_scaled[len(X_lf) :])
        (y_lf_s, y_hf_s) = (y_scaled[: len(y_lf)], y_scaled[len(y_lf) :])
        X_lf_t = torch.FloatTensor(X_lf_s).to(self.device)
        y_lf_t = torch.FloatTensor(y_lf_s).view(-1, 1).to(self.device)
        X_hf_t = torch.FloatTensor(X_hf_s).to(self.device)
        y_hf_t = torch.FloatTensor(y_hf_s).view(-1, 1).to(self.device)
        self.lf_net = LFNetwork(self.input_dim, self.hidden_dim).to(self.device)
        self.hf_net = HFNetwork(self.input_dim, self.hidden_dim).to(self.device)
        opt = torch.optim.Adam(
            [
                {"params": self.lf_net.parameters(), "lr": 0.001},
                {"params": self.hf_net.parameters(), "lr": 0.0005},
            ],
            weight_decay=0.0001,
        )
        for _ in range(self.epochs):
            opt.zero_grad()
            lf_loss = F.mse_loss(self.lf_net(X_lf_t), y_lf_t)
            y_lf_pred = self.lf_net(X_hf_t)
            hf_loss = F.mse_loss(self.hf_net(X_hf_t, y_lf_pred), y_hf_t)
            (lf_loss + hf_loss).backward()
            opt.step()
        self._fit_lf_blr(X_lf_t, y_lf_s)
        self.is_fitted = True


class DomainAdaptationMMD(BaseModel):
    def __init__(
        self, input_dim, hidden_dim=64, lf_epochs=200, hf_epochs=100, lambda_mmd=0.1, device=None
    ):
        super().__init__(input_dim, hidden_dim, device)
        self.lf_epochs = lf_epochs
        self.hf_epochs = hf_epochs
        self.lambda_mmd = lambda_mmd

    def _mmd_loss(self, source, target, bandwidth=1.0):

        def rbf_kernel(x, y):
            diff = x.unsqueeze(1) - y.unsqueeze(0)
            dist_sq = torch.sum(diff**2, dim=-1)
            return torch.exp(-dist_sq / (2 * bandwidth**2))

        k_ss = rbf_kernel(source, source)
        k_tt = rbf_kernel(target, target)
        k_st = rbf_kernel(source, target)
        return k_ss.mean() + k_tt.mean() - 2 * k_st.mean()

    def fit(self, X_lf, y_lf, X_hf, y_hf):
        X_all = np.vstack([X_lf, X_hf])
        y_all = np.concatenate([y_lf.flatten(), y_hf.flatten()])
        X_scaled = self.scaler_x.fit_transform(X_all)
        y_scaled = self.scaler_y.fit_transform(y_all.reshape(-1, 1)).flatten()
        (X_lf_s, X_hf_s) = (X_scaled[: len(X_lf)], X_scaled[len(X_lf) :])
        (y_lf_s, y_hf_s) = (y_scaled[: len(y_lf)], y_scaled[len(y_lf) :])
        X_lf_t = torch.FloatTensor(X_lf_s).to(self.device)
        y_lf_t = torch.FloatTensor(y_lf_s).view(-1, 1).to(self.device)
        X_hf_t = torch.FloatTensor(X_hf_s).to(self.device)
        y_hf_t = torch.FloatTensor(y_hf_s).view(-1, 1).to(self.device)
        self.lf_net = LFNetwork(self.input_dim, self.hidden_dim).to(self.device)
        self.hf_net = HFNetwork(self.input_dim, self.hidden_dim).to(self.device)
        opt = torch.optim.Adam(self.lf_net.parameters(), lr=0.001)
        for _ in range(self.lf_epochs):
            opt.zero_grad()
            F.mse_loss(self.lf_net(X_lf_t), y_lf_t).backward()
            opt.step()
        self._fit_lf_blr(X_lf_t, y_lf_s)
        opt = torch.optim.Adam(
            [
                {"params": self.lf_net.parameters(), "lr": 0.0001},
                {"params": self.hf_net.parameters(), "lr": 0.0001},
            ]
        )
        for _ in range(self.hf_epochs):
            opt.zero_grad()
            lf_features = self.lf_net.extract_features(X_lf_t)
            with torch.no_grad():
                y_lf_pred = self.lf_net(X_hf_t)
            hf_features = self.hf_net.extract_features(X_hf_t, y_lf_pred)
            task_loss = F.mse_loss(self.hf_net(X_hf_t, y_lf_pred), y_hf_t)
            min_n = min(len(lf_features), len(hf_features))
            mmd = self._mmd_loss(lf_features[:min_n], hf_features[:min_n])
            (task_loss + self.lambda_mmd * mmd).backward()
            opt.step()
        self._fit_lf_blr(X_lf_t, y_lf_s)
        self.is_fitted = True


class SoftParameterSharing(BaseModel):
    def __init__(self, input_dim, hidden_dim=64, epochs=200, lambda_soft=0.01, device=None):
        super().__init__(input_dim, hidden_dim, device)
        self.epochs = epochs
        self.lambda_soft = lambda_soft

    def fit(self, X_lf, y_lf, X_hf, y_hf):
        X_all = np.vstack([X_lf, X_hf])
        y_all = np.concatenate([y_lf.flatten(), y_hf.flatten()])
        X_scaled = self.scaler_x.fit_transform(X_all)
        y_scaled = self.scaler_y.fit_transform(y_all.reshape(-1, 1)).flatten()
        (X_lf_s, X_hf_s) = (X_scaled[: len(X_lf)], X_scaled[len(X_lf) :])
        (y_lf_s, y_hf_s) = (y_scaled[: len(y_lf)], y_scaled[len(y_lf) :])
        X_lf_t = torch.FloatTensor(X_lf_s).to(self.device)
        y_lf_t = torch.FloatTensor(y_lf_s).view(-1, 1).to(self.device)
        X_hf_t = torch.FloatTensor(X_hf_s).to(self.device)
        y_hf_t = torch.FloatTensor(y_hf_s).view(-1, 1).to(self.device)
        self.lf_net = LFNetwork(self.input_dim, self.hidden_dim).to(self.device)
        self.hf_net = HFNetwork(self.input_dim, self.hidden_dim).to(self.device)
        opt = torch.optim.Adam(
            list(self.lf_net.parameters()) + list(self.hf_net.parameters()), lr=0.001
        )
        for _ in range(self.epochs):
            opt.zero_grad()
            lf_loss = F.mse_loss(self.lf_net(X_lf_t), y_lf_t)
            y_lf_pred = self.lf_net(X_hf_t)
            hf_loss = F.mse_loss(self.hf_net(X_hf_t, y_lf_pred), y_hf_t)
            lf_params = list(self.lf_net.feature_net.parameters())
            hf_params = list(self.hf_net.feature_net.parameters())
            param_diff = 0.0
            if len(lf_params) > 0 and len(hf_params) > 0:
                lf_w = lf_params[0]
                hf_w = hf_params[0]
                min_in = min(lf_w.shape[1], hf_w.shape[1])
                param_diff = torch.sum((lf_w[:, :min_in] - hf_w[:, :min_in]) ** 2)
            (0.5 * lf_loss + 0.5 * hf_loss + self.lambda_soft * param_diff).backward()
            opt.step()
        self._fit_lf_blr(X_lf_t, y_lf_s)
        self.is_fitted = True


def expected_improvement(mean, std, y_best, xi=0.01):
    with np.errstate(divide="ignore", invalid="ignore"):
        imp = y_best - mean - xi
        Z = imp / std
        ei = imp * norm.cdf(Z) + std * norm.pdf(Z)
        ei[std < 1e-10] = 0.0
    return ei
