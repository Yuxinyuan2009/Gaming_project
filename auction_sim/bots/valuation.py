"""Baseline auction policy using the catalog prior and one seat's observations."""

from functools import lru_cache
import re
from statistics import median
from typing import NamedTuple

from effects import CATEGORY, PACKS, QUALITY


QUALITY_INDEX = {quality: index for index, quality in enumerate(QUALITY)}
TOOL_SIGNALS = {"full": 1.0, "quality": 0.65, "shape": 0.30}


class VisibleFacts(NamedTuple):
    prior_value: float
    prior_area: float
    known_value: int
    known_prices: int
    known_cells: int
    quality_counts: tuple
    known_outlines: int
    known_identities: int


@lru_cache(maxsize=4)
def weighted_catalog(factory):
    return tuple((item, weight) for item, weight in zip(factory.items, factory.weights) if weight > 0)


class BotStrategy:
    def __init__(self, factory, *, bid_estimator=None, bid_policy=None):
        self.factory = factory
        self.bid_estimator = bid_estimator
        self.bid_policy = bid_policy
        self.catalog = weighted_catalog(factory)
        self.mean_value, self.mean_area, self.mean_count, self.value_per_cell = self.catalog_prior(factory)

    @classmethod
    @lru_cache(maxsize=4)
    def catalog_prior(cls, factory):
        mean_value, mean_item_area = cls.item_means(weighted_catalog(factory))
        target_area = sum(k * w for k, w in zip(factory.thresholds, factory.threshold_weights))
        target_area /= sum(factory.threshold_weights)
        # The last item may take the warehouse past its target area.
        mean_lot_area = target_area + (mean_item_area - 1) / 2
        return mean_value, mean_lot_area, mean_lot_area / mean_item_area, mean_value / mean_item_area

    @staticmethod
    def item_means(candidates):
        weight_sum = sum(weight for _, weight in candidates)
        return (
            sum(item.value * weight for item, weight in candidates) / weight_sum,
            sum(item.area * weight for item, weight in candidates) / weight_sum,
        )

    @staticmethod
    @lru_cache(maxsize=4096)
    def clue_means(factory, code, quality, category, value, width, height):
        catalog = weighted_catalog(factory)
        candidates = [
            (item, weight) for item, weight in catalog
            if (code is None or item.code == code)
            and (quality is None or item.quality == quality)
            and (category is None or CATEGORY[item.category] == category)
            and (value is None or item.value == value)
            and (width is None or item.width == width)
            and (height is None or item.height == height)
        ]
        return BotStrategy.item_means(candidates or catalog)

    def measure_clue(self, clue):
        price, width, code = clue.get("value"), clue.get("w"), clue.get("id")
        cells = width * clue["h"] if width is not None else 0
        quality = clue.get("quality")
        if code is not None and price is not None and cells:
            value, area = price, cells
        else:
            value, area = self.clue_means(
                self.factory, code, quality, clue.get("category"), price, width, clue.get("h"),
            )
            if price is not None:
                value = price
            if width is not None:
                area = cells
        return value, area, price, cells, QUALITY_INDEX.get(quality, -1), code is not None

    @staticmethod
    def summarize_clues(measurements):
        prior_value = prior_area = known_value = known_prices = known_cells = outlines = identities = 0
        quality_counts = [0] * len(QUALITY_INDEX)
        for value, area, price, cells, quality, identified in measurements:
            prior_value += value
            prior_area += area
            if price is not None:
                known_value += price
                known_prices += 1
            known_cells += cells
            outlines += bool(cells)
            identities += identified
            if quality >= 0:
                quality_counts[quality] += 1
        return VisibleFacts(prior_value, prior_area, known_value, known_prices, known_cells,
                            tuple(quality_counts), outlines, identities)

    def estimate(self, observation):
        visible = observation["visible"]
        facts = observation.get("facts")
        if facts is None:
            facts = self.summarize_clues(map(self.measure_clue, visible))
        known_value, known_area = facts.prior_value, facts.prior_area

        count = observation.get("lot_count")
        area = observation.get("lot_area")
        for clue in observation.get("clues", ()):
            reading = re.search(r"全仓(?:件数 |共 )(\d[\d,]*)", clue["text"])
            if reading:
                count = int(reading[1].replace(",", ""))
            reading = re.fullmatch(r"全仓占格 (\d[\d,]*)。", clue["text"])
            if reading:
                area = int(reading[1].replace(",", ""))
            if clue["text"] == "上膛 · 揭示全仓藏品的品质。":
                count = len(visible)

        if count is not None:
            unseen_value = max(0, count - len(visible)) * self.mean_value
        elif area is not None:
            unseen_value = max(0, area - known_area) * self.value_per_cell
        else:
            unseen_value = max(0, self.mean_count - len(visible)) * self.mean_value
        return int(known_value + unseen_value)

    def choose_instrument(self, observation, kit, rng, *, baseline=None):
        """Favor inexpensive tools that fill gaps in the current estimate."""
        if not observation["ready"]:
            return None
        visible = observation["visible"]
        slots = observation.get("tool_slots")
        if slots is None:
            slots = [tool["slot"] for tool in observation["tools"] if tool["enabled"]]
        if not slots:
            return None
        baseline = self.estimate(observation) if baseline is None else baseline
        budget = min(12_000, baseline * 0.035)
        facts = observation.get("facts")
        coverage = ({"full": facts.known_identities, "shape": facts.known_outlines,
                     "quality": sum(facts.quality_counts)} if facts is not None else {})
        scores = {}
        for slot in slots:
            _, kind, size, target, fee = PACKS[kit][1][slot]
            if target != "all" or fee > budget or kind not in TOOL_SIGNALS:
                continue
            if kind not in coverage:
                field = "id" if kind == "full" else "w" if kind == "shape" else "quality"
                coverage[kind] = sum(field in clue for clue in visible)
            covered = coverage[kind]
            remaining = max(0, 1 - covered / max(self.mean_count, len(visible)))
            score = size * TOOL_SIGNALS[kind] * remaining / max(1, fee)
            if score > 0:
                scores[slot] = score
        return max(scores, key=scores.get) if scores else None

    def choose_bid(self, observation, max_bid, rng, *, baseline=None):
        """Return a legal bid, with zero denoting withdrawal."""
        if not observation["ready"]:
            return 0
        baseline = self.estimate(observation) if baseline is None else baseline
        estimate = self.bid_estimator(observation, baseline) if self.bid_estimator else baseline
        bid = self.bid_from_estimate(observation, estimate, max_bid, rng)
        return self.bid_policy(observation, estimate, max_bid, bid) if self.bid_policy else bid

    def bid_from_estimate(self, observation, estimate, max_bid, rng):
        round_number = observation["round"]
        ceiling = min(max_bid, int(estimate * (0.84 if round_number < 5 else 0.90)))
        minimum = observation["minimum"]
        if ceiling < minimum:
            return 0
        if round_number == 6:
            return min(ceiling, minimum + max(1, int((ceiling - minimum) * rng.uniform(0.15, 0.35))))

        fraction = (0.58, 0.63, 0.69, 0.75, 0.82)[round_number - 1]
        bid = int(estimate * (fraction + rng.uniform(-0.035, 0.035)))
        if observation["history"]:
            opponents = [
                amount for i, amount in enumerate(observation["history"][-1]["bids"])
                if i != observation["you"] and amount
            ]
            if opponents:
                # React to revealed bids without chasing a single high bidder above our ceiling.
                bid = max(bid, int(median(opponents) * rng.uniform(1.01, 1.06)))
        return max(minimum, min(ceiling, bid))
