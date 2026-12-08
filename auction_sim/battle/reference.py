"""Python batch engine using the same auction as live rooms."""

import json
from random import Random

from bots.learned import CHECKPOINT, estimator
from game import Auction, Seat

from .config import LEARNED_MODE
from .stats import BotStats


def simulate_battle(factory, config, *, stopped, progress):
    seeds = Random(config.seed)
    modes = [bot.strategy for bot in config.bots]
    learned_seats = [index for index, mode in enumerate(modes) if mode == LEARNED_MODE]
    checkpoint = CHECKPOINT.read_bytes() if learned_seats else b""
    predict = estimator(json.loads(checkpoint)) if learned_seats else None
    bid_estimators = dict.fromkeys(learned_seats, predict)
    auction_modes = ["estimate" if mode == LEARNED_MODE else mode for mode in modes]
    stats = [BotStats() for _ in modes]
    completed = sold = rounds = 0
    for _ in range(config.matches):
        if stopped():
            break
        # Keep future warehouses independent of these strategies' decisions and match lengths.
        auction_rng = Random(seeds.getrandbits(64))
        loadout_rng = Random(seeds.getrandbits(64))
        _, lot = factory.draw(auction_rng)
        seats = [Seat(f"Bot {i}", bot.role.draw(loadout_rng), bot.kit.draw(loadout_rng), bot=True)
                 for i, bot in enumerate(config.bots, start=1)]
        auction = Auction(lot, seats, auction_rng, factory=factory,
                          bot_modes=auction_modes, bid_estimators=bid_estimators)
        auction.advance()
        result = auction.result
        sold += result["winner"] is not None
        rounds += len(auction.history)
        for index, seat in enumerate(seats):
            stats[index].record(seat, result["winner"] == index, result["net"][index])
        completed += 1
        progress(completed)
    return {
        "completed": completed, "sold": sold, "rounds": rounds,
        "bots": [bot.report(mode) for bot, mode in zip(stats, modes)],
    }
