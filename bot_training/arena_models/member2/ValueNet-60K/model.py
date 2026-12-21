"""A frozen supervised warehouse estimator for the project's Arena interface."""

import random

import torch
from torch import nn

from arena.legacy import LegacyPolicy
from bots.learned import FEATURES, features
from game import MAX_BID


EXTRA_FEATURES = (
    "prior_value", "prior_area", "known_outlines", "known_identities",
    "lot_count", "lot_area", "lot_count_known", "lot_area_known",
)
N = len(FEATURES) + len(EXTRA_FEATURES)


def row_features(view, baseline):
    facts = view["facts"]
    count = view.get("lot_count")
    area = view.get("lot_area")
    return (*features(view, baseline), facts.prior_value, facts.prior_area,
            facts.known_outlines, facts.known_identities,
            0 if count is None else count, 0 if area is None else area,
            int(count is not None), int(area is not None))


def transform(x):
    return torch.sign(x) * torch.log1p(torch.abs(x))


class Model(LegacyPolicy):
    """Nonlinear correction of the existing estimate; no hidden-state inputs."""

    arena_trainable = False

    def __init__(self, config):
        super().__init__("estimate")
        width = int(config.get("width", 64))
        self.register_buffer("mean", torch.zeros(N))
        self.register_buffer("scale", torch.ones(N))
        self.network = nn.Sequential(nn.Linear(N, width), nn.SiLU(),
                                     nn.Linear(width, width // 2), nn.SiLU(),
                                     nn.Linear(width // 2, 1))

    def predict(self, x):
        z = (transform(x) - self.mean) / self.scale
        delta = self.network(z).squeeze(-1)
        return torch.maximum(x[:, 1] / 1e6, x[:, 0] / 1e6 + delta)

    @torch.no_grad()
    def bid(self, result, views, seats):
        rows = [row_features(view, self.strategy.estimate(view)) for view in views]
        x = torch.tensor(rows, dtype=torch.float32, device=seats.device)
        estimates = (self.predict(x) * 1e6).round().to(torch.int64).tolist()
        actions = [self.strategy.bid_from_estimate(view, value, MAX_BID, random)
                   for view, value in zip(views, estimates)]
        result["action"][seats] = torch.tensor(actions, dtype=torch.int64, device=seats.device)
