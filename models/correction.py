"""Bayesian linear correction, feature controls and initial designs."""

import numpy as np


def blr_fit(Z, y, alpha_vec, beta, ev_dims=None, grid=(10.0, 30.0, 100.0, 300.0, 1000.0)):
    Z = np.asarray(Z, float)
    y = np.asarray(y, float).ravel()
    (N, D) = Z.shape
    alpha = np.asarray(alpha_vec, float).copy()
    ZtZ = Z.T @ Z
    Zty = Z.T @ y

    def solve(alpha, beta):
        A = np.diag(alpha) + beta * ZtZ + 1e-09 * np.eye(D)
        S = np.linalg.pinv(A)
        m = beta * S @ Zty
        return (m, S)

    if ev_dims is not None and N >= 4:
        ev = np.asarray(ev_dims)
        best = None
        for lam in grid:
            a = alpha.copy()
            a[ev] = lam
            (m, S) = solve(a, 1.0)
            Hm = Z @ S @ Z.T
            loo = (y - Z @ m) / np.maximum(1.0 - np.diag(Hm), 0.001)
            mse = float(np.mean(loo**2))
            if best is None or mse < best[0]:
                best = (mse, lam)
        (mse, lam) = best
        beta = float(np.clip(1.0 / max(mse, 1e-06), 1.0, 100.0))
        alpha[ev] = lam * beta
        alpha[[i for i in range(D) if i not in set(ev.tolist())]] *= beta
    (m, S) = solve(alpha, beta)
    return (m, S, alpha, beta)


def blr_predict(Z, m, S, beta):
    mu = Z @ m
    var = 1.0 / beta + np.einsum("ij,jk,ik->i", Z, S, Z)
    return (mu, np.sqrt(np.maximum(var, 1e-12)))


def _lf_out_and_phi(model, Xt):
    import torch

    model.lf_net.eval()
    with torch.no_grad():
        return (model.lf_net(Xt).cpu().numpy(), model.lf_net.extract_features(Xt).cpu().numpy())


def _head_feats(model, Xt, phi_net, arm):
    import torch

    (lo, phi) = _lf_out_and_phi(model, Xt)
    if phi_net is not None:
        phi_net.eval()
        with torch.no_grad():
            phi = phi_net.extract_features(Xt).cpu().numpy()
    if arm in ("learned-only", "random-only"):
        lo = np.zeros_like(lo)
    return (lo, phi)


class Head:
    def __init__(self, model, X_hf, y_hf, phi_net=None, arm="NN-base"):
        import torch

        self.model = model
        self.arm = arm
        self.phi_net = phi_net
        Xs = model.scaler_x.transform(X_hf)
        ys = model.scaler_y.transform(np.asarray(y_hf).reshape(-1, 1)).ravel()
        Xt = torch.FloatTensor(Xs).to(model.device)
        (lo, phi) = _head_feats(model, Xt, phi_net, arm)
        lo_z = lo if self.arm != "offset only" else np.zeros_like(lo)
        lo_o = lo if self.arm != "input only" else np.zeros_like(lo)
        lo = lo_z
        if self.arm == "NN+BLR":
            Z = np.hstack([lo, np.ones((len(Xs), 1))])
            D = Z.shape[1]
            alpha = np.array([10.0, 1.0])
        else:
            Z = np.hstack([lo, phi, np.ones((len(Xs), 1))])
            D = Z.shape[1]
            alpha = np.full(D, 100.0)
            alpha[0] = 10.0
            alpha[-1] = 1.0
        (self.m, self.S, self.alpha, self.beta) = blr_fit(
            Z, ys - lo_o.ravel(), alpha, 10.0, ev_dims=np.arange(1, D - 1)
        )

    def predict(self, X):
        import torch

        model = self.model
        Xs = model.scaler_x.transform(X)
        Xt = torch.FloatTensor(Xs).to(model.device)
        (lo, phi) = _head_feats(model, Xt, self.phi_net, self.arm)
        lo_z = lo if self.arm != "offset only" else np.zeros_like(lo)
        lo_o = lo if self.arm != "input only" else np.zeros_like(lo)
        lo = lo_z
        if self.arm == "NN+BLR":
            Z = np.hstack([lo, np.ones((len(Xs), 1))])
        else:
            Z = np.hstack([lo, phi, np.ones((len(Xs), 1))])
        (d_s, sd_s) = blr_predict(Z, self.m, self.S, self.beta)
        mu_s = lo_o.ravel() + d_s
        scale = float(model.scaler_y.scale_[0])
        mu = model.scaler_y.inverse_transform(mu_s.reshape(-1, 1)).ravel()
        return (mu, np.maximum(sd_s * scale, 1e-09))


class HFOnlyNet:
    def __init__(self, input_dim, hidden_dim=64, epochs=300, device=None):
        import torch
        from sklearn.preprocessing import StandardScaler

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.scaler_x = StandardScaler()
        self.scaler_y = StandardScaler()
        self.device = device or torch.device("cpu")
        self.is_fitted = False

    def fit(self, X_hf, y_hf):
        import torch
        import torch.nn.functional as F

        from . import networks as B

        Xs = self.scaler_x.fit_transform(np.asarray(X_hf, float))
        ys = self.scaler_y.fit_transform(np.asarray(y_hf, float).reshape(-1, 1)).flatten()
        Xt = torch.FloatTensor(Xs).to(self.device)
        yt = torch.FloatTensor(ys).view(-1, 1).to(self.device)
        self.lf_net = B.LFNetwork(self.input_dim, self.hidden_dim).to(self.device)
        opt = torch.optim.Adam(self.lf_net.parameters(), lr=0.001, weight_decay=0.0001)
        for _ in range(self.epochs):
            opt.zero_grad()
            F.mse_loss(self.lf_net(Xt), yt).backward()
            opt.step()
        self.is_fitted = True


def fps(X, n, seed):
    from scipy.spatial.distance import cdist

    rng = np.random.RandomState(seed)
    sel = [int(rng.randint(len(X)))]
    mind = cdist(X, X[sel]).min(axis=1)
    mind[sel] = -np.inf
    for _ in range(n - 1):
        nx = int(np.argmax(mind))
        sel.append(nx)
        mind = np.minimum(mind, np.linalg.norm(X - X[nx], axis=1))
        mind[nx] = -np.inf
    return np.array(sel)
