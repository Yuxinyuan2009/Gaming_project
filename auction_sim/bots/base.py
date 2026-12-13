"""Per-seat decisions. Memory belongs to a single seat in a single auction."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class UseInstrument:
    slot: int


@dataclass(frozen=True)
class SkipInstrument:
    pass


@dataclass(frozen=True)
class Bid:
    amount: int


@dataclass(frozen=True)
class Pass:
    pass


class Bot(Protocol):
    def act(self, observation: dict, memory: object) -> tuple[UseInstrument | SkipInstrument | Bid | Pass, object]:
        ...


def visible_count(observation):
    if "visible_count" in observation:
        return observation["visible_count"]
    return len(observation["visible"])


class StrategyAdapter:
    """Expose existing Python strategies through the same interface as custom bots."""

    def __init__(self, strategy, rng):
        self.strategy = strategy
        self.rng = rng
        self.measure_clue = getattr(strategy, "measure_clue", None)
        self.summarize_clues = getattr(strategy, "summarize_clues", None)
        self.values_items = self.measure_clue is not None

    def act(self, observation, memory):
        instrument = observation["phase"] == "instrument"
        kwargs = {}
        if self.values_items:
            # Reuse the estimate only when the instrument yielded no new valuation data.
            visible = observation.get("facts") if "visible_count" in observation else observation["visible"]
            size = observation.get("lot_count"), observation.get("lot_area")
            if memory and memory[0] is visible and memory[1] == size:
                baseline = memory[2]
            else:
                baseline = self.strategy.estimate(observation)
            kwargs["baseline"] = baseline
            memory = (visible, size, baseline) if instrument else None
        if instrument:
            slot = self.strategy.choose_instrument(observation, observation["kit"], self.rng, **kwargs)
            return (SkipInstrument() if slot is None else UseInstrument(slot)), memory
        amount = self.strategy.choose_bid(observation, observation["max_bid"], self.rng, **kwargs)
        return (Bid(amount) if amount else Pass()), memory
