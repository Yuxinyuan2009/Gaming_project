"""Report aggregation and serialization shared by both engines."""

from collections import defaultdict
from dataclasses import asdict, dataclass

from effects import ROLES

from .config import KIT_PRESET


@dataclass
class Totals:
    games: int = 0
    wins: int = 0
    net: int = 0
    profitable: int = 0
    fees: int = 0

    def record(self, won, net, fees):
        self.games += 1
        self.wins += won
        self.net += net
        self.profitable += net > 0
        self.fees += fees


class BotStats:
    def __init__(self):
        self.overall = Totals()
        self.by_role = defaultdict(Totals)
        self.by_kit = defaultdict(Totals)
        self.by_combo = defaultdict(Totals)

    def record(self, seat, won, net):
        for group in (self.overall, self.by_role[seat.role], self.by_kit[seat.kit],
                      self.by_combo[seat.role, seat.kit]):
            group.record(won, net, seat.cost)

    def report(self, strategy):
        return {
            "strategy": strategy,
            "overall": asdict(self.overall),
            "by_role": [{"role": role, **asdict(self.by_role[role])} for role in ROLES if role in self.by_role],
            "by_kit": [{"kit": kit, **asdict(self.by_kit[kit])} for kit in KIT_PRESET if kit in self.by_kit],
            "by_combo": [{"role": role, "kit": kit, **asdict(self.by_combo[role, kit])}
                         for role in ROLES for kit in KIT_PRESET if (role, kit) in self.by_combo],
        }
