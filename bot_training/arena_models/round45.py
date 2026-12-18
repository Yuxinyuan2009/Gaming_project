"""Trainable version of round5/strengthen_train.py, with live candidate replays."""

import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from arena.legacy import LegacyPolicy
from bots import round5
from game import MAX_BID

# The same bid grid and action features as the locked Round45 export.
FINE = (.85, .925, .975, 1.025, 1.075, 1.15)


def candidates(turn, bid, reference, minimum, maximum, high):
    def clip(value):
        return max(minimum, min(maximum, round(value)))
    if turn == 5:
        return [reference, *round5.offers(bid, minimum, maximum),
                *(clip(bid*f) if bid else 0 for f in FINE)]
    return [reference, 0, minimum, *(clip(bid*f) if bid else 0 for f in (.85,.95,1.05,1.15)),
            clip((10*high+10)//11) if high else reference,
            clip(11*high//10+1) if high else reference]


def action_features(amounts, scale, high):
    reference = amounts[:, :1]
    low, upper = np.minimum(amounts, reference), np.maximum(amounts, reference)
    scale, high = scale[:,None], high[:,None]
    return np.stack((np.log1p(low/1e6), np.log1p(upper/1e6), low/scale, upper/scale,
                     (upper-low)/scale, low==0, (low-high)/scale, (upper-high)/scale,
                     np.broadcast_to(high==0, low.shape)), -1)


def events(turn, amounts, rivals):
    first, second = rivals.topk(2, dim=1).values.split(1, dim=1)
    if turn == 4:
        return torch.where(10 * amounts > 11 * first, 0,
                           torch.where(10 * first > 11 * torch.maximum(amounts, second), 1,
                                       torch.where(amounts > 0, 2, 3)))
    reference = amounts[:, :1]
    maximum = torch.maximum(amounts, first)
    ties = (rivals[:, None] == maximum[:, :, None]).sum(2) + (amounts == maximum) > 1
    special = ties | (maximum == 0)
    return torch.where(special | special[:, :1], 3,
                       torch.where(torch.minimum(amounts, reference) > first, 0,
                                   torch.where(torch.maximum(amounts, reference) > first, 1, 2)))


class Scorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.state = nn.Sequential(nn.Linear(48, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(41, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(),
                                  nn.Linear(16, 5))

    def forward(self, state, action):
        encoded = self.state(state)[:, None].expand(-1, action.size(1), -1)
        return self.head(torch.cat((encoded, action), dim=-1))


class Model(LegacyPolicy):
    def __init__(self, config):
        super().__init__("learned-100k")
        self.incumbent = round5.load_model()
        self.scale = config["scale"]
        self.nets = nn.ModuleDict()
        self.counts = {4: 0, 5: 0}
        # Same initialization as six independent calls to strengthen_train.fit.
        base = torch.initial_seed()
        with torch.random.fork_rng(devices=[]):
            for turn in (5, 4):
                stack = self.nets[str(turn)] = nn.ModuleList()
                for i in range(3):
                    torch.random.default_generator.manual_seed((base + (5-turn)*3 + i) % 2**64)
                    stack.append(Scorer())

    def score(self, turn, state, offers, high, scale):
        device = next(self.parameters()).device
        stats = self.scale[str(turn)]
        action = action_features(offers, scale, high)
        x = torch.as_tensor((state - stats["xm"]) / stats["xs"], device=device, dtype=torch.float32)
        a = torch.as_tensor((action - stats["am"]) / stats["as"], device=device, dtype=torch.float32)
        amounts = torch.as_tensor(offers, device=device, dtype=torch.long)
        out = torch.stack([net(x, a) for net in self.nets[str(turn)]])
        if turn == 5:
            p = out[..., :4].softmax(-1)
            gap = (amounts - amounts[:, :1]).float() / 1e6
            scores = -p[..., 0] * gap + p[..., 1] * out[..., 4] * gap.sign()
        else:
            scores = out[..., 0]
        # Sort first so equal scores favor a small change and then a low bid.
        order = torch.as_tensor(np.lexsort((offers, abs(offers-offers[:, :1])), axis=1),
                                device=device, dtype=torch.long)
        ordered = amounts.gather(1, order)
        unique = torch.zeros_like(ordered, dtype=torch.bool)
        unique[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
        valid = torch.zeros_like(unique).scatter_(1, order, unique)
        gains = scores.detach().mean(0).gather(1, order).masked_fill(~unique, -torch.inf)
        gain, best = gains.max(1, keepdim=True)
        choice = torch.where(gain > (.02 if turn == 5 else 0), order.gather(1, best), 0)
        return choice[:, 0], (turn, amounts, valid, scores, out)

    def bid(self, result, views, seats):
        bot = self.strategy
        turn = views[0]["round"]  # Arena decisions run in synchronized phases.
        prices, states, offers, highs, scales = [], [], [], [], []
        for view in views:
            estimate = bot.bid_estimator(view, bot.estimate(view))
            raw = bot.bid_from_estimate(view, estimate, MAX_BID, random)
            bid = bot.bid_policy(view, estimate, MAX_BID, raw)
            if turn not in (4, 5):
                prices.append(bid)
                continue
            row = round5.features(bot, view, estimate, bid)
            reference = bid
            if turn == 5 and bid:
                reference = round5.choose(round5.offers(bid, view["minimum"], MAX_BID),
                                          round5.predict(self.incumbent, row), self.incumbent["threshold"])
            prev = view["history"][-1]["bids"]
            high = max(prev[(view["you"] + j) % 4] or 0 for j in (1, 2, 3))
            states.append(row)
            offers.append(candidates(turn, bid, reference, view["minimum"], MAX_BID, high))
            highs.append(high)
            scales.append(max(1, estimate))
        if prices:
            result["action"][seats] = torch.tensor(prices, device=seats.device)
            return
        choice, sample = self.score(turn, np.asarray(states), np.asarray(offers, dtype=np.int64),
                                    np.asarray(highs), np.asarray(scales))
        amounts = sample[1]
        result["action"][seats] = amounts.gather(1, choice[:, None])[:, 0]
        if self.training:
            result.update(branch_bids=amounts, sample=sample)

    def accumulate_branches(self, steps):
        for (turn, amounts, valid, scores, out), net, rivals in steps:
            count = int(valid.any(1).sum())
            if not count:
                continue
            returns = torch.as_tensor(net, device=amounts.device)
            target = (returns - returns[:, :1]).float() / 1e6
            labels = events(turn, amounts, torch.as_tensor(rivals, device=amounts.device))
            logits = out[..., :4] if turn == 5 else out[..., 1:]
            ce = F.cross_entropy(logits.reshape(-1, 4), labels.expand_as(scores).reshape(-1),
                                 reduction="none").reshape_as(scores)
            error = (scores - target).square() + .1 * ce
            loss = ((error * valid).sum(-1) / valid.sum(1).clamp_min(1)).sum()
            if turn == 5:
                switch = valid & (labels == 1)
                conditional = (out[..., 4] - target * (amounts - amounts[:, :1]).sign()).square()
                loss = loss + .25 * ((conditional * switch).sum(-1) / switch.sum(1).clamp_min(1)).sum()
            loss.backward()
            self.counts[turn] += count

    def update(self, optimizer):
        if not any(self.counts.values()):
            return False
        for turn, count in self.counts.items():
            if count:
                for net in self.nets[str(turn)]:
                    for param in net.parameters():
                        param.grad.div_(count)
                    nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                self.counts[turn] = 0
        optimizer.step()
