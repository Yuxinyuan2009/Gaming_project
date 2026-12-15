"""Fifth-round residual MLP. Learn from alternative prices after settlement."""

import random

import torch
from torch import nn

from arena.legacy import LegacyPolicy
from bots.round5 import FEATURES, MILLION, PRIORITY, features, offers
from game import MAX_BID


class Model(LegacyPolicy):
    def __init__(self, config):
        super().__init__("learned-100k")
        if not self.strategy.bid_policy or not self.strategy.bid_estimator:
            raise ValueError("缺少第五轮策略所需的 10 万局基准权重。")
        self.net = nn.Sequential(nn.Linear(len(FEATURES), 64), nn.ReLU(),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 7)).double()
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.zeros_(layer.bias)
        self.register_buffer("mean", torch.tensor(config["mean"], dtype=torch.float64))
        self.register_buffer("scale", torch.tensor(config["scale"], dtype=torch.float64))
        self.threshold = config["threshold"] / MILLION
        self.valid = 0

    def bid(self, result, views, seats):
        prices, rows, candidates, x = [], [], [], []
        bot = self.strategy
        for i, view in enumerate(views):
            est = bot.bid_estimator(view, bot.estimate(view))
            original = bot.bid_from_estimate(view, est, MAX_BID, random)
            price = bot.bid_policy(view, est, MAX_BID, original)
            prices.append(price)
            if view["round"] == 5 and price:
                rows.append(i)
                x.append(features(bot, view, est, price))
                candidates.append(offers(price, view["minimum"], MAX_BID))
        device = seats.device
        result["action"][seats] = torch.tensor(prices, device=device)
        if not rows:
            return
        active = seats[rows]
        amounts = torch.tensor(candidates, device=device)
        scores = self.net((torch.tensor(x, dtype=torch.float64, device=device) - self.mean) / self.scale)
        # Keep the original quote and then the nearest factor on ties.
        priority = torch.tensor(PRIORITY, device=device)
        ordered = amounts[:, priority]
        duplicate = (ordered[:, :, None] == ordered[:, None, :]).tril(-1).any(-1)
        mask = ~duplicate[:, priority.argsort()][:, 1:]
        gains = torch.cat((scores.new_full((len(rows), 1), self.threshold),
                           scores.detach().masked_fill(~mask, -torch.inf)), dim=1)
        choice = priority[gains[:, priority].argmax(1)]
        result["action"][active] = amounts.gather(1, choice[:, None]).flatten()
        if self.training:
            result["sample"] = active, amounts, scores, mask

    def accumulate_settled(self, steps, values, rivals):
        for rows, (seats, amounts, scores, distinct) in steps:
            indices = rows[seats]
            value = values[indices, None]
            opponents = rivals[indices]
            high = opponents.amax(1, keepdim=True)
            # Fees cancel in paired differences. A tie at a positive winning
            # bid would require a new tiebreaker. Exclude ambiguous labels.
            win = amounts > high
            tie = (high > 0) & ((amounts == high) |
                  (~win & ((opponents == high).sum(1, keepdim=True) > 1)))
            gross = torch.where(win, value - amounts, (high - value).clamp_min(0) // 10)
            valid = distinct & ~tie[:, :1] & ~tie[:, 1:]
            n = int(valid.sum())
            if n:
                target = (gross[:, 1:] - gross[:, :1]).double() / MILLION
                ((scores - target)[valid].square().sum()).backward()
                self.valid += n

    def update(self, optimizer):
        if not self.valid:
            return False
        for parameter in self.net.parameters():
            parameter.grad.div_(self.valid)
        nn.utils.clip_grad_norm_(self.net.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        self.valid = 0
