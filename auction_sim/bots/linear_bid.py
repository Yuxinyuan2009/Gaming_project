"""Instrument-free bidding with a configurable return from minimum bids."""

from dataclasses import dataclass

from bots.base import Bid, SkipInstrument

OPENING_BID = 888_888
SCALE = 10_000


def linear_bid(previous_high, factor):
    return (previous_high * factor + SCALE // 2) // SCALE


@dataclass(frozen=True)
class LinearBidBot:
    # One multiplier for each of rounds 2–6, in units of 1/10,000.
    factors: tuple[int, int, int, int, int] = (8500, 9000, 9500, 10_000, 10_100)
    threshold: int = OPENING_BID
    include_self: bool = False  # Reproduce historical checkpoints when explicitly requested.

    recovery_threshold: int | None = None

    def __post_init__(self):
        factors = tuple(self.factors)
        if len(factors) != 5:
            raise ValueError("Linear bidding needs one factor for each of rounds 2–6.")
        if self.recovery_threshold is not None and not self.threshold < self.recovery_threshold:
            raise ValueError("Recovery threshold must exceed the give-up threshold.")
        object.__setattr__(self, "factors", factors)

    def act(self, observation, memory):
        if observation["phase"] == "instrument":
            return SkipInstrument(), memory

        round_number = observation["round"]
        if round_number == 1:
            return Bid(OPENING_BID), False

        bids = observation["history"][-1]["bids"]
        own = observation["you"] if not self.include_self else -1
        previous_high = max((amount or 0 for i, amount in enumerate(bids) if i != own), default=0)
        if memory:
            giving_up = self.recovery_threshold is None or previous_high < self.recovery_threshold
        else:
            giving_up = previous_high <= self.threshold
        amount = 1 if giving_up else linear_bid(previous_high, self.factors[round_number - 2])
        return Bid(max(observation["minimum"], min(amount, observation["max_bid"]))), giving_up
