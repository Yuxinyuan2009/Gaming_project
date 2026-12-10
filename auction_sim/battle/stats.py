"""Batch report aggregation and serialization."""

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

    def merge(self, other):
        self.games += other.games
        self.wins += other.wins
        self.net += other.net
        self.profitable += other.profitable
        self.fees += other.fees


class BotStats:
    def __init__(self):
        self.by_combo = defaultdict(Totals)

    def record(self, seat, won, net):
        self.by_combo[seat.role, seat.kit].record(won, net, seat.cost)

    def merge(self, other):
        for key, totals in other.by_combo.items():
            self.by_combo[key].merge(totals)

    def report(self, strategy):
        overall = Totals()
        by_role = defaultdict(Totals)
        by_kit = defaultdict(Totals)
        for (role, kit), totals in self.by_combo.items():
            overall.merge(totals)
            by_role[role].merge(totals)
            by_kit[kit].merge(totals)
        return {
            "strategy": strategy,
            "overall": asdict(overall),
            "by_role": [{"role": role, **asdict(by_role[role])} for role in ROLES if role in by_role],
            "by_kit": [{"kit": kit, **asdict(by_kit[kit])} for kit in KIT_PRESET if kit in by_kit],
            "by_combo": [{"role": role, "kit": kit, **asdict(self.by_combo[role, kit])}
                         for role in ROLES for kit in KIT_PRESET if (role, kit) in self.by_combo],
        }
