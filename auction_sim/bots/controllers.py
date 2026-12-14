"""Assemble the Python room controllers without loading models for custom seats."""

from bots import BOT_MODES, LEARNED_VERSIONS, default_bot_modes
from bots.base import StrategyAdapter
from bots.bid_policy import safe_bid_policy
from bots.fixed_bid import FixedBidStrategy
from bots.learned import safe_estimator
from bots.valuation import BotStrategy
from warehouse import WarehouseFactory


def build_controllers(bot_seats, bot_modes, factory, rng, bid_estimators, bid_policies, custom):
    if not set(custom).issubset(bot_seats):
        raise ValueError("只有 Bot 席位可以设置控制器。")
    modes = default_bot_modes(len(bot_seats)) if bot_modes is None else bot_modes
    if len(modes) != len(bot_seats) or any(mode not in BOT_MODES for mode in modes):
        raise ValueError("Bot 策略与席位不匹配。")
    valuing_modes = ("estimate", *LEARNED_VERSIONS)
    if any(mode in valuing_modes for index, mode in zip(bot_seats, modes) if index not in custom) and factory is None:
        factory = WarehouseFactory()
    bid_estimators = {} if bid_estimators is None else dict(bid_estimators)
    bid_policies = {} if bid_policies is None else dict(bid_policies)
    learned = [(index, mode) for index, mode in zip(bot_seats, modes) if index not in custom and mode in LEARNED_VERSIONS]
    for index, mode in learned:
        version = LEARNED_VERSIONS[mode]
        predict = bid_estimators.get(index)
        if predict is None:
            predict = safe_estimator(version.value)
            bid_estimators[index] = predict
        if predict is not None and version.bid:
            bid_policies.setdefault(index, safe_bid_policy(version.bid, version.value))
    strategies = {
        index: BotStrategy(factory, bid_estimator=bid_estimators.get(index), bid_policy=bid_policies.get(index))
        if mode in valuing_modes else FixedBidStrategy(offset)
        for offset, (index, mode) in enumerate(zip(bot_seats, modes)) if index not in custom
    }
    for index, mode in learned:
        if mode == "learned-round5":
            from bots.round5 import attach
            attach(strategies[index])
    return {
        index: custom[index] if index in custom else StrategyAdapter(strategies[index], rng)
        for index in bot_seats
    }
