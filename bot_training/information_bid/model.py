"""Information-aware bidder over the frozen 100k valuation.

Every round offers the same ladder: the floor, fixed multiples of the estimate and
the smallest bid that clears the round ratio against last round's rival bids. The
bid head scores each rung with its expected net return and evaluation takes the
best rung. Instruments can be skipped in every round and are capped by a per-round
fee budget. The tiebreak round repeats the fifth-round bid instead of escalating.
"""
import torch
from torch import nn
from torch.distributions import Categorical

from arena.legacy import LegacyPolicy
from bots.learned import features as valuation_features
from bots.valuation import TOOL_SIGNALS
from effects import PACKS
from game import MAX_BID

UNIT = 1_000_000
RATIOS = (2.0, 1.6, 1.3, 1.1, 1.0, 1.0)
RATIO_FRACTIONS = ((2, 1), (8, 5), (13, 10), (11, 10), (1, 1), (1, 1))
MULTIPLES = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
RUNGS = len(MULTIPLES) + 2
SITUATION = 13
FEATURES = SITUATION + 8 + 3
DEFAULT_BUDGETS = (0.0, 12_000.0, 12_000.0, 12_000.0, 12_000.0, 0.0)
SHADING_PRIOR = (-3.0, -3.0, -2.0, -0.5, 0.5, -0.5, -2.0, -3.0, -2.0)


def situation(view, estimate, strategy):
    """Observable features and the bid ladder; no settlement data."""
    facts = view["facts"]
    count = view["lot_count"] or strategy.mean_count
    coverage = min(1.0, view["visible_count"] / count)
    price_coverage = min(1.0, facts.known_prices / count)
    value_coverage = min(1.0, facts.known_value / max(estimate, 1))
    bids = view["history"][-1]["bids"][1:] if view["history"] else []
    rivals = sorted((bid for bid in bids if bid and bid > 0), reverse=True)
    high = rivals[0] if rivals else 0
    second = rivals[1] if len(rivals) > 1 else 0
    turn = view["round"]
    floor = view["minimum"]
    numerator, denominator = RATIO_FRACTIONS[turn - 1]
    # Smallest bid that clears this round's ratio if rivals repeat last round's bids.
    snipe = max(high + 1, second * numerator // denominator + 1) if high else floor
    scale = max(estimate, 1)

    def clip(amount):
        return max(floor, min(MAX_BID, int(amount)))

    ladder = [floor, *(clip(multiple * estimate) for multiple in MULTIPLES), clip(min(snipe, estimate))]
    features = [
        min(5.0, estimate / UNIT), coverage, price_coverage, value_coverage,
        min(3.0, high / scale), min(3.0, second / scale), second / high if high else 0.0,
        len(rivals) / 3.0, turn / 6.0, min(3.0, floor / scale), min(3.0, facts.known_value / UNIT),
        (view["lot_count"] or strategy.mean_count) / strategy.mean_count,
        (view["lot_area"] or strategy.mean_area) / max(1.0, strategy.mean_area),
    ]
    return features, ladder


def instrument_pick(view, kit, fees, budget, strategy):
    """Legacy gap-filling rule under a fee budget; -1 when nothing is worth buying."""
    best, score = -1, 0.0
    if budget <= 0:
        return best
    facts = view["facts"]
    coverage = {"full": facts.known_identities, "shape": facts.known_outlines,
                "quality": sum(facts.quality_counts)}
    for slot in view["tool_slots"]:
        _, kind, size, target, _ = PACKS[kit][1][slot]
        fee = fees[slot]
        if target != "all" or fee > budget or kind not in TOOL_SIGNALS:
            continue
        remaining = max(0.0, 1 - coverage[kind] / max(strategy.mean_count, view["visible_count"]))
        value = size * TOOL_SIGNALS[kind] * remaining / max(1, fee)
        if value > score:
            best, score = slot, value
    return best


class Model(LegacyPolicy):
    def __init__(self, config):
        super().__init__("learned-100k")
        if self.strategy.bid_estimator is None:
            raise ValueError("Missing trained 100k valuation checkpoint")
        budgets = config.get("instrument_budget", DEFAULT_BUDGETS)
        if len(budgets) != 6:
            raise ValueError("instrument_budget needs one fee cap per round")
        self.budgets = tuple(float(amount) for amount in budgets)
        self.temperature = float(config.get("bid_temperature", 0.05))
        if self.temperature <= 0:
            raise ValueError("bid_temperature must be positive")
        # Features are standardized by buffers so uploaded weights carry their own scaling.
        self.register_buffer("center", torch.zeros(FEATURES))
        self.register_buffer("spread", torch.ones(FEATURES))
        self.hidden = nn.Sequential(nn.Linear(FEATURES, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh())
        self.bid_head = nn.Linear(32, RUNGS)
        self.tool_head = nn.Linear(32, 2)
        self.value_head = nn.Linear(32, 1)
        with torch.no_grad():
            # Shading prior around 0.7 of the estimate; buy only within the budget.
            self.bid_head.weight.zero_()
            self.bid_head.bias.copy_(torch.tensor(SHADING_PRIOR))
            self.tool_head.weight.zero_()
            self.tool_head.bias.copy_(torch.tensor([-2.0, 2.0]))

    def describe(self, obs):
        """Per-seat inputs computed from this seat's revealed data only."""
        batch = {key: torch.as_tensor(obs[key]).detach().cpu().numpy()
                 for key in ("dense", "minimum", "bids", "items", "owners")}
        seats = []
        for i, (view, kit, instrument) in enumerate(self.bot.views(batch)):
            baseline = self.strategy.estimate(view)
            estimate = self.strategy.bid_estimator(view, baseline)
            fees = batch["dense"][i, 31:39].tolist()
            pick = instrument_pick(view, kit, fees, self.budgets[view["round"] - 1], self.strategy)
            row, ladder = situation(view, estimate, self.strategy)
            row += [min(1.0, max(0.0, fee) / UNIT) for fee in fees]
            row += [float(instrument), len(view["tool_slots"]) / 8.0, fees[pick] / UNIT if pick >= 0 else 0.0]
            seats.append(dict(features=row, ladder=ladder, pick=pick, turn=view["round"], instrument=bool(instrument),
                              estimate=estimate, valuation=valuation_features(view, baseline)))
        return seats

    def forward(self, obs, memory=None):
        device = obs["dense"].device if torch.is_tensor(obs["dense"]) else "cpu"
        seats = self.describe(obs)
        turns = torch.as_tensor([seat["turn"] for seat in seats], dtype=torch.long, device=device)
        tool_phase = torch.as_tensor([seat["instrument"] for seat in seats], dtype=torch.bool, device=device)
        features = torch.tensor([seat["features"] for seat in seats], dtype=torch.float32, device=device)
        state = self.hidden((features - self.center) / self.spread)
        usable = torch.tensor([seat["pick"] >= 0 for seat in seats], dtype=torch.bool, device=device)
        # Skip is always legal; the legacy pick is legal only within the round's budget.
        tool_mask = torch.stack((torch.ones_like(usable), usable), 1)
        tool_logits = self.tool_head(state).masked_fill(~tool_mask, -1e9)
        tool_dist = Categorical(logits=tool_logits)
        tool = tool_dist.sample() if self.training else tool_logits.argmax(1)
        # Rung order: floor, 0.4 … 1.0 of the estimate, ratio-clearing bid.
        allowed = torch.ones((len(seats), RUNGS), dtype=torch.bool, device=device)
        allowed[turns == 6, 1:] = False
        scores = self.bid_head(state).masked_fill(~allowed, -1e9)
        bid_dist = Categorical(logits=scores / self.temperature)
        rung = bid_dist.sample() if self.training else scores.argmax(1)
        prices = torch.tensor([seat["ladder"] for seat in seats], dtype=torch.int64, device=device)
        slots = torch.tensor([seat["pick"] + 1 for seat in seats], dtype=torch.int64, device=device)
        action = torch.where(tool_phase, torch.where(usable & (tool == 1), slots, 0),
                             prices.gather(1, rung[:, None]).squeeze(1))
        log_prob = torch.where(tool_phase, tool_dist.log_prob(tool), bid_dist.log_prob(rung))
        entropy = torch.where(tool_phase, tool_dist.entropy(), bid_dist.entropy())
        return {"action": action, "log_prob": log_prob, "entropy": entropy,
                "value": self.value_head(state).squeeze(1), "rung": rung, "scores": scores}
