"""Baseline auction policy using the catalog prior and one seat's observations."""

from functools import lru_cache
import re
from statistics import median

from effects import CATEGORY, PACKS


BOT_MODES = {
    "estimate": ("估值竞价", "根据掉率、自己的线索和已公开报价估值。按预算选用仪器。"),
    "fixed": ("固定轮转", "报价在 666、667、668、669 之间循环。每个常规轮随机用一件未用过的仪器。"),
}


def default_bot_modes(count):
    return ["estimate" if offset == 0 else "fixed" for offset in range(count)]


@lru_cache(maxsize=4)
def weighted_catalog(factory):
    return tuple((item, weight) for item, weight in zip(factory.items, factory.weights) if weight > 0)


class BotStrategy:
    def __init__(self, factory):
        self.factory = factory
        self.catalog = weighted_catalog(factory)
        self.mean_value, mean_area = self.item_means(self.catalog)
        target_area = sum(k * w for k, w in zip(factory.thresholds, factory.threshold_weights))
        target_area /= sum(factory.threshold_weights)
        # The last item may take the warehouse past its target area.
        self.mean_area = target_area + (mean_area - 1) / 2
        self.mean_count = self.mean_area / mean_area
        self.value_per_cell = self.mean_value / mean_area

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

    def estimate(self, observation):
        visible = observation["visible"]
        known_value = known_area = 0
        for clue in visible:
            value, area = self.clue_means(
                self.factory, clue.get("id"), clue.get("quality"), clue.get("category"),
                clue.get("value"), clue.get("w"), clue.get("h"),
            )
            known_value += clue.get("value", value)
            known_area += clue["w"] * clue["h"] if "w" in clue else area

        count = None
        area = None
        for clue in observation["clues"]:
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

    def choose_instrument(self, observation, kit, rng):
        """Favor inexpensive tools that fill gaps in the current estimate."""
        if not observation["ready"]:
            return None
        visible = observation["visible"]
        signals = {
            "full": 1.0,
            "quality": 0.65,
            "shape": 0.30,
        }
        budget = min(12_000, self.estimate(observation) * 0.035)
        scores = {}
        for tool in observation["tools"]:
            slot = tool["slot"]
            _, kind, size, target, fee = PACKS[kit][1][slot]
            if not tool["enabled"] or target != "all" or fee > budget or kind not in signals:
                continue
            field = "id" if kind == "full" else "w" if kind == "shape" else "quality"
            covered = sum(field in clue for clue in visible)
            remaining = max(0, 1 - covered / max(self.mean_count, len(visible)))
            score = size * signals[kind] * remaining / max(1, fee)
            if score > 0:
                scores[slot] = score
        return max(scores, key=scores.get) if scores else None

    def choose_bid(self, observation, max_bid, rng):
        """Return a legal bid, with zero denoting withdrawal."""
        if not observation["ready"]:
            return 0
        round_number = observation["round"]
        estimate = self.estimate(observation)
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


class FixedBidStrategy:
    """Original practice opponent with a seat-specific offset."""

    BIDS = (666, 667, 668, 669)

    def __init__(self, offset):
        self.offset = offset

    def choose_instrument(self, observation, kit, rng):
        slots = [tool["slot"] for tool in observation["tools"] if tool["enabled"]]
        return rng.choice(slots) if slots else None

    def choose_bid(self, observation, max_bid, rng):
        offset = observation["round"] - 1 + self.offset
        return max(observation["minimum"], self.BIDS[offset % len(self.BIDS)])
