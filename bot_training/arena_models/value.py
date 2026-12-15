"""Online sufficient statistics for the original standardized ridge estimator."""

import random

import torch

from arena.legacy import LegacyPolicy
from bots.learned import FEATURES, features
from game import MAX_BID


class Model(LegacyPolicy):
    def __init__(self, config):
        super().__init__("estimate")
        n = len(FEATURES)
        # Only feature scaling is taken from the reference version. Random
        # corrections in currency units, no inherited fitted coefficients.
        self.weight = torch.nn.Parameter(torch.randn(n, dtype=torch.float64) * 25000)
        self.bias = torch.nn.Parameter(torch.randn((), dtype=torch.float64) * 25000)
        self.register_buffer("mean", torch.tensor(config["mean"], dtype=torch.float64))
        self.register_buffer("scale", torch.tensor(config["scale"], dtype=torch.float64))
        self.register_buffer("gram", torch.zeros(n + 2, n + 2, dtype=torch.float64))

    @torch.no_grad()
    def bid(self, result, views, seats):
        x = torch.tensor([features(v, self.strategy.estimate(v)) for v in views],
                         device=seats.device, dtype=torch.float64)
        estimates = x[:, 0] + (x - self.mean) / self.scale @ self.weight + self.bias
        estimates = torch.maximum(x[:, 1], estimates).long().tolist()
        actions = [self.strategy.bid_from_estimate(v, est, MAX_BID, random)
                   for v, est in zip(views, estimates)]
        result["action"][seats] = torch.tensor(actions, device=seats.device)
        if self.training:
            result["sample"] = seats, x

    @torch.no_grad()
    def accumulate_settled(self, steps, values, rivals):
        for rows, (seats, x) in steps:
            residual = values[rows[seats]] - x[:, 0]
            z = torch.cat((x, residual[:, None], torch.ones_like(x[:, :1])), dim=1)
            self.gram.add_(z.T @ z)

    @torch.no_grad()
    def update(self, optimizer):
        # Center and standardize over all samples seen, as in train_value.fit.
        # The checkpoint only needs the small cross-product matrix, not replay data.
        g = self.gram
        n = g[-1, -1]
        if n == 0:
            return
        avg = g[:-1, -1] / n
        centered = g[:-1, :-1] - n * torch.outer(avg, avg)
        scale = (centered.diagonal()[:-1] / n).clamp_min(0).sqrt()
        scale[scale == 0] = 1
        self.mean.copy_(avg[:-1])
        self.scale.copy_(scale)
        self.bias.copy_(avg[-1])
        lhs = centered[:-1, :-1] / torch.outer(scale, scale)
        lhs.diagonal().add_(10)
        self.weight.copy_(torch.linalg.solve(lhs, centered[:-1, -1] / scale))
