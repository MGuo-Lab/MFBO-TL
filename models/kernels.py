"Sparse variational and deep-kernel multi-fidelity Gaussian processes."

import gpytorch
import torch.nn as nn
from gpytorch.models import ApproximateGP
from gpytorch.variational import CholeskyVariationalDistribution, VariationalStrategy


class _SparseMFGPModel(ApproximateGP):
    def __init__(self, inducing_points, input_dim):
        variational_distribution = CholeskyVariationalDistribution(inducing_points.size(0))
        variational_strategy = VariationalStrategy(
            self, inducing_points, variational_distribution, learn_inducing_locations=True
        )
        super().__init__(variational_strategy)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(ard_num_dims=input_dim, active_dims=list(range(input_dim)))
        )
        self.fidelity_kernel = gpytorch.kernels.IndexKernel(num_tasks=2, rank=1)

    def forward(self, x):
        features = x[..., :-1]
        fidelity_idx = x[..., -1].long()
        mean = self.mean_module(features)
        covar = self.covar_module(features) * self.fidelity_kernel(fidelity_idx)
        return gpytorch.distributions.MultivariateNormal(mean, covar)


class _FeatureExtractor(nn.Module):
    def __init__(self, input_dim, bottleneck_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, bottleneck_dim),
        )

    def forward(self, x):
        return self.net(x)


class _DKLMultiFidelityGP(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood, input_dim, bottleneck_dim=16):
        super().__init__(train_x, train_y, likelihood)
        self.feature_extractor = _FeatureExtractor(input_dim, bottleneck_dim)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(ard_num_dims=bottleneck_dim)
        )
        self.fidelity_kernel = gpytorch.kernels.IndexKernel(num_tasks=2, rank=1)
        self.scale_to_bounds = gpytorch.utils.grid.ScaleToBounds(-1.0, 1.0)

    def forward(self, x):
        features = x[..., :-1]
        fidelity_idx = x[..., -1].long()
        projected = self.scale_to_bounds(self.feature_extractor(features))
        mean = self.mean_module(projected)
        covar = self.covar_module(projected) * self.fidelity_kernel(fidelity_idx)
        return gpytorch.distributions.MultivariateNormal(mean, covar)
