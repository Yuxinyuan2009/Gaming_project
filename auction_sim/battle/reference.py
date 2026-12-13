"""Run Bot controllers against the same C++ rules as live rooms."""

from random import Random

from arena.store import controllers
from game import Seat
from native_game import Auction, draw_native

from .stats import BotStats


class BattleTotals:
    def __init__(self, config):
        self.completed = self.sold = self.rounds = 0
        self.modes = [bot.strategy for bot in config.bots]
        self.bots = [BotStats() for _ in self.modes]

    def record(self, auction):
        result = auction.result
        self.completed += 1
        self.sold += result["winner"] is not None
        self.rounds += len(auction.history)
        for index, seat in enumerate(auction.players):
            self.bots[index].record(seat, result["winner"] == index, result["net"][index])

    def merge(self, other):
        self.completed += other.completed
        self.sold += other.sold
        self.rounds += other.rounds
        for bot, part in zip(self.bots, other.bots):
            bot.merge(part)

    def report(self):
        return {
            "completed": self.completed, "sold": self.sold, "rounds": self.rounds,
            "bots": [bot.report(mode) for bot, mode in zip(self.bots, self.modes)],
        }


def match_seeds(config):
    rng = Random(config.seed)
    for _ in range(config.matches):
        yield rng.getrandbits(64), rng.getrandbits(64)


def play_matches(factory, config, seeds, totals, *, stopped=None, progress=None):
    names = [f"Bot {index}" for index in range(1, len(config.bots) + 1)]
    policy_rng = Random(0)
    custom = controllers(config.arena_specs, 0, policy_rng)
    for auction_seed, loadout_seed in seeds:
        if stopped is not None and stopped():
            break
        # Keep future warehouses independent of these strategies' decisions and match lengths.
        auction_rng = Random(auction_seed)
        loadout_rng = Random(loadout_seed)
        _, lot = draw_native(factory, auction_rng)
        seats = [Seat(name, bot.role.draw(loadout_rng), bot.kit.draw(loadout_rng), bot=True)
                 for name, bot in zip(names, config.bots)]
        if custom:
            policy_rng.seed(auction_seed ^ 0xC08A3F59)
        auction = Auction(lot, seats, auction_rng, factory=factory, bot_modes=config.resolved_modes,
                          record_clues=False, controllers=custom)
        auction.advance()
        totals.record(auction)
        if progress is not None:
            progress(totals.completed)


def simulate_battle(factory, config, *, stopped, progress):
    totals = BattleTotals(config)
    play_matches(factory, config, match_seeds(config), totals, stopped=stopped, progress=progress)
    return totals.report()
