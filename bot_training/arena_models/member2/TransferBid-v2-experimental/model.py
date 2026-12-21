"""Information-bid v3. All features are functions of one seat's public Arena input."""
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from arena_obs import CATEGORIES, KITS, QUALITY_IDS, ROLES_IDX
from effects import PACKS
from game import MAX_BID, RATIOS
from warehouse import WarehouseFactory

UNIT = 1_000_000
STEP = 50_000
BINS = 60
RATIOS6 = (*RATIOS, (1, 1), (1, 1))


def boundaries(high, n, d):
    """Minimum guard and clearing prices against the same rival high."""
    return (high * d + n - 1) // n, high * n // d + 1


@lru_cache(maxsize=1)
def catalog():
    """Prior moments for every combination of disclosed size, colour, category and scans."""
    f = WarehouseFactory()
    # Zero is the hidden attribute. Dimension indices are actual sizes, not catalogue IDs.
    shape = (1 + max(i.width for i in f.items), 1 + max(i.height for i in f.items),
             len(QUALITY_IDS) + 1, len(CATEGORIES) + 1, 1 << len(CATEGORIES))
    mass = np.zeros((*shape, 7))
    masks = np.arange(shape[-1])
    for item, weight in zip(f.items, f.weights):
        q, c = QUALITY_IDS.index(item.quality), CATEGORIES.index(item.category)
        v = item.value / UNIT
        # Separate the long tail: a rare, unconfirmed price is not a known price.
        base = min(v, 0.75)
        moments = weight * np.array([1, base, item.area, v - base, base * base, q == 5, q == 4])
        for w, h in ((0, 0), (item.width, item.height)):
            for quality in (0, q + 1):
                mass[w, h, quality, c + 1] += moments
                mass[w, h, quality, 0, (masks & (1 << c)) == 0] += moments
    means = mass[..., 1:] / np.maximum(mass[..., :1], 1e-20)
    means[..., 3] = np.maximum(0, means[..., 3] - means[..., 0] ** 2)
    return means.astype(np.float32)


def features(obs):
    """Vectorized visible inventory, public clues and completed bid trajectories."""
    dense = obs["dense"]
    size = len(dense)
    rows = np.arange(size)
    turn = dense[:, 2].astype(int)
    role = dense[:, 4].astype(int)
    count, area, top_count, scans = dense[:, 7:11].T
    visible = dense[:, 59]
    owners = obs["owners"]
    _, y, w, h, q, category, price = obs["items"][:, :7].T
    prior = catalog()
    base, cells, tail, variance, red, gold = prior[
        w.clip(min=0), h.clip(min=0), q + 1, category + 1, scans.astype(int)[owners]].T
    known = price >= 0
    base = np.where(known, np.minimum(price / UNIT, 0.75), base)
    tail = np.where(known, np.maximum(price / UNIT - 0.75, 0), tail)

    def total(values):
        return np.bincount(owners, weights=values, minlength=size)

    def maximum(values):
        out = np.zeros(size)
        np.maximum.at(out, owners, values)
        return out

    seen = total(base)
    used_cells = total(cells)
    deep = maximum(y + np.maximum(h, 1))
    floor = obs["floor"] / UNIT
    mean, typical_area = prior[0, 0, 0, 0, 0, :2]
    unknown = np.maximum(0, np.where(count > 0, count - visible,
                         (np.where(area > 0, area, 132) - used_cells) / typical_area))
    # The warehouse packs from top left. Bottom-most visible evidence helps when size is unknown.
    x = [turn, *(turn == t for t in range(1, 6)), *(role == r for r in range(len(ROLES_IDX))),
         floor.clip(max=3), seen, total(base * known), total(known), total(w > 0), total(q >= 0),
         total((w > 0) & (q >= 0)), maximum(base), total(variance * ~known),
         total(tail * ~known).clip(max=1), maximum(tail * ~known).clip(max=0.8),
         total(red), total(gold), total((q == 5) & (w > 0)), total((q == 4) & (w > 0)),
         seen - visible * mean, seen - used_cells * mean / typical_area, seen + unknown * mean,
         unknown, used_cells, deep, maximum(y), total(y) / np.maximum(visible, 1),
         visible, *dense[:, 60:67].T, count > 0, area > 0, (count > 0) * (count - 35),
         (area > 0) * (area - 132), (top_count >= 0) * (top_count - 20)]
    cards = obs["public"]
    for i, average in enumerate((2250, 6250, 55000, 9, 7, 35, 132, 47, 24, 19), 1):
        match = cards[:, :, 0] == i
        reading = np.where(match, cards[:, :, 2], -2).max(1)
        x.extend([match.any(1), np.where(reading >= -1, reading / average - 1, 0)])

    bids = obs["bids"] / UNIT
    index = np.maximum(0, turn - 2)
    latest = bids[rows, index]
    history = latest[:, 1:]
    order = np.argsort(-history, axis=1, kind="stable")
    highest, second, third = np.take_along_axis(history, order, 1).T
    x.extend([latest[:, 0].clip(max=3), highest.clip(max=3), second.clip(max=3), third.clip(max=3),
              (highest - second).clip(max=2), (highest - latest[:, 0]).clip(-2, 2),
              (history > 0).sum(1), (history > 0.1).sum(1)])
    for lag in (1, 2, 3):
        older = bids[rows, np.maximum(index - lag, 0), 1:]
        x.extend(np.take_along_axis(older, order, 1).clip(max=3).T)
    opponents = obs["players"][:, 1:, 0]
    x.extend((opponents == r).sum(1) for r in range(len(ROLES_IDX)))
    x.extend(np.take_along_axis((obs["tools"][:, :, 1:] > 0).sum(1), order, 1).T)
    return np.stack(x, axis=1).astype(np.float32)


def tool_table(plan):
    """F, Q and S target random items. P is a premium full identification."""
    if len(plan) != 5 or set(plan) - set("FQSP-"):
        raise ValueError("Expected one F, Q, S, P or - per regular round")
    result = np.zeros((6, len(KITS)), dtype=np.int64)
    for kit, name in enumerate(KITS):
        for i, (_, kind, _, target, _) in enumerate(PACKS[name][1]):
            letter = {"quality": "Q", "shape": "S", "full": "F"}.get(kind) if target == "all" else None
            if target in ("largest", "top") and kind == "full":
                letter = "P"
            if letter:
                for r, c in enumerate(plan):
                    if c == letter:
                        result[r, kit] = i + 1
    return result


FEATURES = 96
VISIBLE_TAIL, UNSEEN_COUNT = 22, 31


class Forecast(nn.Module):
    """Estimate the rival maximum distribution and value conditional on that maximum."""

    def __init__(self, late=False):
        super().__init__()
        self.register_buffer("center", torch.zeros(FEATURES))
        self.register_buffer("spread", torch.ones(FEATURES))
        self.trunk = nn.Sequential(nn.Linear(FEATURES, 128), nn.SiLU(),
                                   nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU())
        self.rival = nn.Linear(64, BINS)
        # Marginal value, value at 1.2M, slope below and above, rival clearance, and continuation.
        self.terms = nn.Linear(64, 10 if late else 8)
        self.register_buffer("high", (torch.arange(BINS) + 0.5) * STEP / UNIT, persistent=False)

    def forward(self, x):
        state = self.trunk(((x - self.center) / self.spread).clamp(-6, 6))
        return self.rival(state), self.terms(state)

    @staticmethod
    def conditional(terms, high):
        """Conditional mean and logit of a rival already clearing the ratio."""
        delta = high - 1.2
        value = 1.25 + terms[:, 1:2] + terms[:, 2:3] * delta + terms[:, 3:4] * delta.relu()
        clear = terms[:, 4:5] + terms[:, 5:6] * delta
        continued = terms[:, 6:7] + terms[:, 7:8] * delta
        return value, clear, continued

    @staticmethod
    def tail(x, terms, high):
        # Expected excess above a capped catalogue price. The late rounds learn
        # a multiplier conditional on both visible evidence and the rival high.
        prior = x[:, VISIBLE_TAIL] + 0.0065 * x[:, UNSEEN_COUNT]
        multiplier = 1.8 * torch.sigmoid(terms[:, 8:9] + (high - 1.2) * terms[:, 9:10])
        return prior[:, None].clamp(0.01, 0.95) * multiplier


class Model(nn.Module):
    """Portable Arena model. The early predictor is shared through round three."""

    early_tail = 1.0

    def __init__(self, config):
        super().__init__()
        plan = tool_table(config.get("tool_plan", "F--QS"))
        self.register_buffer("plan", torch.from_numpy(plan), persistent=False)
        self.budget = config.get("extra_fee_cap", 12000)
        self.caps = config.get("early_caps", [650013, 750013, 850013])
        if len(self.caps) != 3 or any(not 1 <= price <= MAX_BID for price in self.caps):
            raise ValueError("early_caps must contain three positive prices")
        self.tail_scale = float(config.get("tail_scale", 0.8))
        self.keep_mix = float(config.get("keep_mix", 0.2))
        self.sensitivity = float(config.get("third_sensitivity", 0.25))
        # Defaults retain the published model exactly. These parameters are
        # selected only on a separate calibration split.
        self.floor_break = int(config.get("floor_break", 2600000))
        self.floor_fraction = int(config.get("floor_fraction", 93))
        self.cap_floor = float(config.get("cap_floor", 1.8))
        self.high_targets = config.get("high_targets", [3200000, 3000000, 3200000, 3500000, 3900000, 0])
        self.register_buffer("ratios", torch.tensor(RATIOS6), persistent=False)
        if self.tail_scale < 0 or not 0 <= self.keep_mix <= 1 or self.budget < 0:
            raise ValueError("Invalid tail scale, continuation weight or fee cap")
        self.early = Forecast()
        self.fourth = Forecast(late=True)
        self.fifth = Forecast(late=True)
        self._samples = 0

    def forecast(self, turn):
        return self.fifth if turn == 5 else self.fourth if turn == 4 else self.early

    def round_scores(self, x, turn, floor):
        """Expected gain from clearing or blocking, relative to the lowest bid."""
        net = self.forecast(turn)
        logits, terms = net(x)
        value, clear, future = net.conditional(terms, net.high)
        if net is self.early:
            tail = 0.5 * x[:, VISIBLE_TAIL] + 0.35 * 0.0065 * x[:, UNSEEN_COUNT]
            value = value + self.early_tail * tail[:, None]
        else:
            value = value + self.tail_scale * net.tail(x, terms, net.high)
        value = torch.maximum(value, floor[:, None])
        n, d = RATIOS6[turn - 1]
        # Losing to an overpaying rival yields 10% of the excess. Smooth
        # the kink because the conditional mean is still uncertain.
        bonus = 0.1 * F.softplus(net.high - value, beta=5)
        keep = bonus
        if turn < 5:
            keep = 0.035 + 0.42 * (value - net.high - 0.10).relu() + 0.65 * bonus
            if net is self.fourth:
                keep = keep.lerp(future.clamp(0, 0.8), self.keep_mix)
        scores = integrate(logits.softmax(-1), value, keep, clear.sigmoid() * (keep - bonus), n / d)
        if turn <= 3:
            # A high guaranteed floor overrides the cap even during the opening.
            cap = self.caps[turn - 1]
            if turn == 3:
                cap = cap + self.sensitivity * UNIT * terms[:, :1].clamp(-0.45, 0.55)
            grid = torch.arange(BINS + 1, device=x.device) * STEP + 13
            over = (grid > cap) & (floor[:, None] < self.cap_floor) & (grid > 13)
            scores = scores.masked_fill(over, -1e6)
        return scores, terms[:, 0] + 1.25

    def scores(self, x, turn, floor):
        # Runtime batches share a phase. Also accept arbitrary mixed room batches.
        if (turn == turn[0]).all():
            return self.round_scores(x, int(turn[0]), floor)
        scores, predicted = x.new_empty((len(x), BINS + 1)), x.new_empty(len(x))
        for number in turn.unique().tolist():
            active = turn == number
            scores[active], predicted[active] = self.round_scores(x[active], number, floor[active])
        return scores, predicted

    def offer(self, scores, predicted, bids, turn, floor):
        """Price grid plus an explicit guard and a bounded high-value exception."""
        tick = scores.argmax(1) * STEP
        amount = torch.where(tick == 0, 1, tick + 13)
        previous = bids[torch.arange(len(bids), device=bids.device), (turn - 2).clamp(min=0), 1:]
        high = previous.amax(1)
        n, d = self.ratios[turn - 1].T
        guard, clear = boundaries(high, n, d)
        defend = (turn == 3) & (predicted * UNIT > high + STEP)
        amount = torch.where(defend, torch.maximum(amount, guard), amount)
        # Only visible, guaranteed value permits bidding beyond the histogram.
        targets = floor.new_tensor(self.high_targets)
        target = torch.maximum(clear, targets[turn - 1])
        return torch.where(floor > self.floor_break, torch.minimum(target, floor * self.floor_fraction // 100), amount)

    def forward(self, obs, memory=None):
        device = self.early.center.device
        dense = torch.as_tensor(obs["dense"], device=device)
        turn = dense[:, 2].long()
        choosing = dense[:, 1].bool()
        slots = self.plan[turn - 1, dense[:, 5].long()]
        available = dense.gather(1, (slots + 14)[:, None])[:, 0] > 0
        fee = dense.gather(1, (slots + 30)[:, None])[:, 0]
        action = torch.where(choosing & available & ((turn == 1) | (fee <= self.budget)), slots, 0)
        minimum = torch.as_tensor(obs["minimum"], dtype=torch.long, device=device)
        action = torch.where(~choosing & (turn == 6), minimum, action)
        bidding = ~choosing & (turn <= 5)
        if not bidding.any():
            return {"action": action}
        batch = {key: torch.as_tensor(obs[key]).detach().cpu().numpy()
                 for key in ("dense", "owners", "items", "bids", "tools", "public", "floor", "players")}
        x = torch.as_tensor(features(batch), device=device)
        floor = torch.as_tensor(obs["floor"], device=device).long()
        with torch.no_grad():
            scores, predicted = self.scores(x, turn, floor.float() / UNIT)
        amount = self.offer(scores, predicted, torch.as_tensor(obs["bids"], device=device), turn, floor)
        action = torch.where(bidding, torch.maximum(minimum, amount.clamp(max=MAX_BID)), action)
        out = {"action": action, "estimate": predicted, "scores": scores, "decision_features": x}
        if self.training:
            out["sample"] = (x, bidding)
        return out

    def accumulate_settled(self, steps, values, rivals):
        """Arena supplies all warehouse values but sealed rival bids only in round five."""
        for rows, (x, bidding) in steps:
            x, rows = x[bidding], rows[bidding]
            value = values[rows].float() / UNIT
            net = self.forecast(int(x[0, 0]))
            logits, terms = net(x)
            typical = value < 4
            loss = (1.25 + terms[:, 0] - value).square()[typical].sum()
            final = x[:, 0] == 5
            if final.any():
                high = rivals[rows[final]].amax(1)
                index = (high // STEP).clamp(max=BINS - 1)
                conditional, _, _ = net.conditional(terms[final], (high.float() / UNIT).clamp(max=3)[:, None])
                error = (conditional[:, 0] - value[final]).square()
                loss = loss + 4 * error[typical[final]].sum()
                loss = loss + 0.35 * F.cross_entropy(logits[final], index, reduction="sum")
            loss.backward()
            self._samples += len(rows)

    def update(self, optimizer):
        if not self._samples:
            return False
        for param in self.parameters():
            if param.grad is not None:
                param.grad.div_(self._samples)
        self._samples = 0
        nn.utils.clip_grad_norm_(self.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        return True


def integrate(prob, value, keep, guard, ratio):
    """Integrate conditional gains over the histogram of the rival high H.

    Bid b wins at H < b / ratio. At H <= b * ratio it also stops an
    otherwise winning rival. At ratio 1 there is no continuation value.
    """
    grid = torch.arange(prob.shape[1] + 1, device=prob.device, dtype=prob.dtype)

    def prefix(effect, end):
        cdf = F.pad((prob * effect).cumsum(1), (1, 0))
        left = end.long().clamp(max=prob.shape[1] - 1)
        return torch.lerp(cdf[:, left], cdf[:, left + 1], (end - left).clamp(max=1))

    threshold = grid / ratio
    win = prefix(value - keep, threshold) - grid * (STEP / UNIT) * prefix(1, threshold)
    return win + prefix(guard, grid * ratio)


# TransferBid v2 adds a counterfactual action-value network to the
# pretrained, independently evaluated TransferBid v1 policy.
BaseModel = Model


class ActionValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(FEATURES + 5, 96), nn.LayerNorm(96),
                                    nn.SiLU(), nn.Linear(96, 64), nn.SiLU(),
                                    nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, net, x, prices, prior, floor):
        state = ((x - net.center) / net.spread).clamp(-6, 6)
        price = prices.float() / UNIT
        starting = price[:, :1].expand_as(price)
        detail = torch.stack((price.clamp(max=12), (price-starting).clamp(-4,4),
                              starting.clamp(max=12), prior.clamp(-4,0),
                              (floor[:,None]/UNIT).expand_as(price).clamp(max=12)), dim=-1)
        merged = torch.cat((state[:,None,:].expand(-1,price.shape[1],-1), detail), -1)
        raw = self.layers(merged).squeeze(-1)
        return raw - raw[:, :1]


class Model(BaseModel):
    """Counterfactual residual value heads trained on exact virtual outcomes."""
    def __init__(self, config):
        super().__init__(config)
        self.q4 = ActionValue()
        self.q5 = ActionValue()
        self.q_mix = (float(config.get("q4_mix", 1.)), float(config.get("q5_mix", 1.)))
        self.q_margin = float(config.get("q_margin", .02))
        for predictor in (self.early, self.fourth, self.fifth):
            predictor.requires_grad_(False)

    def candidates(self, action, floor, minimum, bids, scores, stage):
        previous = bids[:, stage-2, 1:].amax(1)
        n,d = RATIOS6[stage-1]
        guard, clearing = boundaries(previous, n, d)
        offsets = action.new_tensor([0,-50000,50000,-150000,150000,-300000,300000])
        alternatives = torch.cat((action[:,None] + offsets[None], guard[:,None],
                                   clearing[:,None], (previous+1)[:,None]), 1)
        alternatives = torch.maximum(minimum[:,None], alternatives.clamp(1, MAX_BID))
        # Linear interpolation of the old score grid; only the new head can
        # suggest switching away from the actual base action.
        pos = alternatives.float() / STEP
        i = pos.long().clamp(0,BINS)
        j = (i+1).clamp(max=BINS)
        interp = torch.lerp(scores.gather(1,i), scores.gather(1,j),
                            (pos-i).clamp(0,1))
        prior = (interp-interp[:, :1]).clamp(max=0)
        return alternatives, prior

    def q_values(self, x, prices, prior, floor, stage):
        net = self.fourth if stage==4 else self.fifth
        q = self.q4 if stage==4 else self.q5
        return prior + q(net, x, prices, prior, floor)

    def forward(self, obs, memory=None):
        out = super().forward(obs,memory)
        if "decision_features" not in out:
            return out
        x = out.pop("decision_features")
        dense = torch.as_tensor(obs["dense"],device=x.device)
        turn = dense[:,2].long()
        bidding = ~dense[:,1].bool()
        floor = torch.as_tensor(obs["floor"],device=x.device).long()
        minimum = torch.as_tensor(obs["minimum"],device=x.device).long()
        bids = torch.as_tensor(obs["bids"],device=x.device)
        base_action = out["action"].clone()
        for stage in (4,5):
            mask = (turn==stage)&bidding
            if not mask.any():
                continue
            prices,prior = self.candidates(base_action[mask],floor[mask],minimum[mask],
                                           bids[mask],out["scores"][mask],stage)
            with torch.no_grad():
                delta = self.q_values(x[mask],prices,prior,floor[mask],stage)
                combined = prior+self.q_mix[stage-4]*(delta-prior)
                combined[:,1:] -= self.q_margin
                choice = combined.argmax(1)
            out["action"][mask] = prices.gather(1,choice[:,None]).squeeze(1)
            if self.training and mask.all():
                out["branch_bids"] = prices
                out["sample"] = (x[mask],prices,prior,floor[mask],stage)
        return out

    def branch_loss(self, sample, outcomes):
        x,prices,prior,floor,stage=sample
        raw=torch.as_tensor(outcomes,dtype=x.dtype,device=x.device)
        target=((raw-raw[:,:1])/UNIT).clamp(-20,20)
        predicted=self.q_values(x,prices,prior,floor,stage)
        error=predicted[:,1:]-target[:,1:]
        loss=.7*error.square().mean(1)+.3*F.smooth_l1_loss(predicted[:,1:],
                      target[:,1:],reduction="none",beta=.2).mean(1)
        return loss+.003*(predicted-prior).square().mean(1)

    def accumulate_branches(self, steps):
        for sample, outcomes, _ in steps:
            loss=self.branch_loss(sample,outcomes)
            loss.sum().backward()
            self._samples+=len(loss)
