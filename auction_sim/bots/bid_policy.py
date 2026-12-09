"""Bid adjustment learned on top of a frozen valuation model."""

from functools import lru_cache
from hashlib import sha256
import json
from math import exp
from pathlib import Path
from statistics import fmean, median

from bots.learned import CHECKPOINT as VALUATION_CHECKPOINT


BASE_PARAMETERS = (
    *(f"round_{number}" for number in range(1, 7)),
    "last_high_ratio", "known_price_ratio", "minimum_ratio",
)
AGGREGATE_PARAMETERS = (*BASE_PARAMETERS, "opponent_median_ratio", "opponent_spread_ratio", "opponent_change_ratio")
PARAMETERS = (*AGGREGATE_PARAMETERS, "leading_rival_pressure", "leading_rival_growth", "runner_up_pressure")

CHECKPOINT = Path(__file__).with_name("learned_bid.json")


def policy(weights):
    def bid(observation, estimate, max_bid, original_bid):
        if not original_bid:
            return 0
        scale = max(1, estimate)
        history = observation["history"]
        opponents = ([amount for index, amount in enumerate(history[-1]["bids"])
                      if index != observation["you"] and amount] if history else [])
        previous = max(opponents, default=0)
        known = sum(item.get("value", 0) for item in observation["visible"])
        minimum = observation["minimum"]
        ratio = weights[observation["round"] - 1]
        ratio += sum(weight * min(2, amount / scale)
                     for weight, amount in zip(weights[6:9], (previous, known, minimum)))
        if opponents and any(weights[9:12]):
            mid = median(opponents)
            earlier = ([amount for index, amount in enumerate(history[-2]["bids"])
                        if index != observation["you"] and amount] if len(history) > 1 else [])
            change = mid - median(earlier) if earlier else 0
            evidence = (mid, previous - min(opponents), change)
            ratio += sum(weight * max(-2, min(2, amount / scale))
                         for weight, amount in zip(weights[9:12], evidence))
        if history and any(weights[12:]):
            # Rank each rival by their own trailing revealed bids, then keep
            # the leading rival's level and trend linked to that same seat.
            rivals = []
            for index, latest in enumerate(history[-1]["bids"]):
                if index == observation["you"] or not latest:
                    continue
                recent = [turn["bids"][index] for turn in history[-3:] if turn["bids"][index]]
                growth = latest - recent[-2] if len(recent) > 1 else 0
                rivals.append((fmean(recent), growth))
            if rivals:
                rivals.sort(reverse=True)
                level, growth = rivals[0]
                runner_up = rivals[1][0] if len(rivals) > 1 else 0
                evidence = (level, growth, runner_up)
                ratio += sum(weight * max(-2, min(2, amount / scale))
                             for weight, amount in zip(weights[12:], evidence))
        # Explore up to roughly 15% either side of the existing bid.
        if ratio == 0:
            return original_bid
        amount = round(original_bid * exp(max(-0.15, min(0.15, ratio))))
        return max(minimum, min(max_bid, amount))

    return bid


@lru_cache(maxsize=1)
def default_bid_policy():
    data = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    if data.get("type") != "original_bid_adjustment":
        raise ValueError("出价策略文件格式不正确。")
    expected = sha256(VALUATION_CHECKPOINT.read_bytes()).hexdigest()
    if data.get("valuation_sha256") != expected:
        raise ValueError("出价策略与当前估值模型不匹配，请重新训练或更新 learned_bid.json。")
    parameters = data.get("parameters")
    if not isinstance(parameters, dict):
        raise ValueError("出价策略缺少参数。")
    missing = [name for name in BASE_PARAMETERS if name not in parameters]
    if missing:
        raise ValueError(f"出价策略缺少参数：{', '.join(missing)}")
    return policy(tuple(float(parameters.get(name, 0.0)) for name in PARAMETERS))
