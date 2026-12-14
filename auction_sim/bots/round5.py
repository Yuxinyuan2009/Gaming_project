"""Round-five residual policy. No training dependencies in the web server."""

from functools import lru_cache
import json
from math import log1p
from pathlib import Path
from statistics import median

from bots.base import visible_count
from bots.bid_policy import valuation_fingerprint
from effects import QUALITY

HERE = Path(__file__).resolve().parent
CHECKPOINT = HERE / "round5.json"
BASE_FILES = ("learned_value_100k.json", "learned_bid_100k.json")
# Column 0 is the baseline, followed by the seven network heads.
FACTORS = (1., 0., .8, .9, .95, 1.05, 1.1, 1.2)
PRIORITY = tuple(sorted(range(8), key=lambda i: abs(round(100 * FACTORS[i]) - 100)))
MILLION = 1_000_000
FEATURES = (
    "log_estimate", "log_bid", "bid_ratio", "known_ratio",
    "visible", "prices", "outlines", "cells", *(f"quality_{q}" for q in QUALITY),
    "lot_count", "count_missing", "lot_area", "area_missing",
    *(f"r{r}_{s}" for r in range(2, 5) for s in ("high", "median", "low", "active")),
    *(f"rank{k}_r{r}_{s}" for k in range(1, 4) for r in range(2, 5) for s in ("ratio", "valid")),
)


def fingerprints():
    return {name: valuation_fingerprint(HERE / name) for name in BASE_FILES}


def features(strategy, view, estimate, bid):
    facts = view.get("facts")
    if facts is None:
        facts = strategy.summarize_clues(map(strategy.measure_clue, view["visible"]))
    count, area = strategy.lot_size(view)
    scale = max(1, estimate)
    row = [log1p(estimate / MILLION), log1p(bid / MILLION), bid / scale,
           facts.known_value / scale, visible_count(view), facts.known_prices,
           facts.known_outlines, facts.known_cells, *facts.quality_counts,
           count or 0, count is None, area or 0, area is None]
    # Use the same relative seat order as the sparse engine even in absolute room views.
    history = []
    for turn in view["history"][-3:]:
        bids = [turn["bids"][(view["you"] + j) % 4] or 0 for j in (1, 2, 3)]
        history.append(bids)
        positive = [b for b in bids if b > 0]
        row.extend((max(positive) / scale, median(positive) / scale,
                    min(positive) / scale, len(positive)) if positive else (0,) * 4)
    rivals = sorted((r for r in zip(*history) if r[-1] > 0), key=lambda r: -r[-1])
    for rival in rivals + [(0, 0, 0)] * (3 - len(rivals)):
        for amount in rival:
            row.extend((amount / scale, amount > 0))
    return row


def offers(bid, minimum, maximum):
    return [bid] + [max(minimum, min(maximum, round(bid * f))) if f and bid else 0
                    for f in FACTORS[1:]]


def choose(amounts, scores, threshold):
    best, gain, seen = amounts[0], threshold / MILLION, set()
    for i in PRIORITY:
        if amounts[i] not in seen and i and scores[i - 1] > gain:
            best, gain = amounts[i], scores[i - 1]
        seen.add(amounts[i])
    return best


def predict(model, row):
    x = [(v - m) / s for v, m, s in zip(row, model["mean"], model["scale"], strict=True)]
    for i, layer in enumerate(model["layers"]):
        x = [bias + sum(a * w for a, w in zip(x, weights, strict=True))
             for weights, bias in zip(layer["weight"], layer["bias"], strict=True)]
        if i < 2:
            x = [max(0., v) for v in x]
    return x


@lru_cache(maxsize=1)
def load_model():
    model = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    if (model["base_sha256"] != fingerprints() or tuple(model["features"]) != FEATURES
            or tuple(model["factors"]) != FACTORS):
        raise ValueError("Round-five model and frozen baseline or feature schema differ")
    return model


def attach(strategy):
    base = strategy.bid_policy
    model = load_model()
    if base is None or strategy.bid_estimator is None:
        raise ValueError("Round-five policy requires both learned-100k checkpoints")

    def adjusted(view, estimate, maximum, original):
        bid = base(view, estimate, maximum, original)
        if view["round"] != 5 or not bid:
            return bid
        scores = predict(model, features(strategy, view, estimate, bid))
        return choose(offers(bid, view["minimum"], maximum), scores, model["threshold"])

    strategy.bid_policy = adjusted
