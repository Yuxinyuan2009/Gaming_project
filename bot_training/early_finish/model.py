"""Early-finishing bidder with trainable late-round decisions."""

import random

import torch
from torch import nn
from torch.distributions import Categorical

from arena.legacy import LegacyPolicy
from game import MAX_BID

UNIT = 1_000_000
RATIOS = ((2, 1), (8, 5), (13, 10), (11, 10), (1, 1), (1, 1))


def bid_candidates(view, estimate, early_caps, targets=(.70, .78, .85), protect_known=False):
    turn = view["round"]
    minimum = view["minimum"]
    high = max((int(b or 0) for b in view["history"][-1]["bids"][1:]), default=0) if view["history"] else 0
    n, d = RATIOS[turn - 1]
    # This is a forecast using last round's high, not a guaranteed sale.
    need = high * n // d + 1
    if turn <= 3:
        known = view["facts"].known_value if protect_known else 0
        uncertain = max(0, estimate - known)
        cap = max(1, known + int(uncertain * early_caps[turn - 1]))
        target = known + int(uncertain * targets[turn - 1])
        amount = min(cap, max(target, need))
        return [max(minimum, min(MAX_BID, amount))]
    cap = max(1, int(estimate * .95))
    proposals = [minimum, estimate * .55, estimate * .70, estimate * .85,
                 estimate * .95, min(cap, need)]
    return [max(minimum, min(MAX_BID, int(v))) for v in proposals]


class Model(LegacyPolicy):
    def __init__(self, config):
        super().__init__("learned-100k")
        if self.strategy.bid_estimator is None:
            raise ValueError("Missing trained 100k valuation checkpoint")
        self.early_caps = tuple(config.get("early_caps", [.15, .35, .85]))
        self.targets = tuple(config.get("early_targets", [.15, .25, .80]))
        self.protect_known = config.get("protect_known", False)
        for factors in (self.early_caps, self.targets):
            if len(factors) != 3 or any(not 0 < x <= 1 for x in factors):
                raise ValueError("Expected three early bid factors in (0, 1]")
        self.net = nn.Sequential(nn.Linear(10, 48), nn.Tanh(), nn.Linear(48, 32), nn.Tanh())
        self.actor = nn.Linear(32, 6)
        self.critic = nn.Linear(32, 1)

    def forward(self, obs, memory):
        batch = {k: obs[k].detach().cpu().numpy()
                 for k in ("dense", "minimum", "bids", "items", "owners")}
        device = obs["dense"].device
        features, bids, late, tools = [], [], [], []
        for view, kit, instrument in self.bot.views(batch):
            turn = view["round"]
            base = self.strategy.estimate(view)
            estimate = self.strategy.bid_estimator(view, base)
            rivals = sorted((int(b or 0) for b in view["history"][-1]["bids"][1:]), reverse=True) if view["history"] else []
            high, second = (rivals + [0, 0])[:2]
            facts = view["facts"]
            features.append([min(5., estimate / UNIT), min(3., high / UNIT),
                             min(3., second / UNIT), turn / 6.,
                             min(3., view["minimum"] / UNIT),
                             min(1., facts.known_value / max(1, estimate)),
                             min(1., facts.known_prices / max(1, self.strategy.mean_count)),
                             min(1., view["visible_count"] / max(1, self.strategy.mean_count)),
                             float(view["lot_count"] is not None), float(view["lot_area"] is not None)])
            prices = bid_candidates(view, estimate, self.early_caps, self.targets, self.protect_known)
            bids.append((prices * 6)[:6] if len(prices) == 1 else prices)
            late.append(not instrument and turn in (4, 5))
            slot = self.strategy.choose_instrument(view, kit, random) if instrument and turn in (1, 4) else None
            tools.append(0 if slot is None else slot + 1)
        state = self.net(torch.tensor(features, dtype=torch.float32, device=device))
        dist = Categorical(logits=self.actor(state))
        choice = dist.sample() if self.training else dist.logits.argmax(1)
        learn = torch.tensor(late, dtype=torch.bool, device=device)
        chosen = torch.where(learn, choice, torch.zeros_like(choice))
        amounts = torch.tensor(bids, dtype=torch.long, device=device).gather(1, chosen[:, None]).squeeze(1)
        instrument = obs["dense"][:, 1].bool()
        action = torch.where(instrument, torch.tensor(tools, device=device), amounts)
        # Only late-round bids train the actor. Critic learns terminal reward.
        return {"action": action, "log_prob": dist.log_prob(choice) * learn,
                "value": self.critic(state).squeeze(1), "entropy": dist.entropy() * learn}
