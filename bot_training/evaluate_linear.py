"""Evaluate a saved linear bidder against three copies of learned-100k."""

import argparse
import json
from functools import lru_cache
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "auction_sim")]

from battle.config import KIT_PRESET, ROLE_PRESET
from bots.linear_bid import LinearBidBot
from game import Seat
from native_game import Auction, draw_native, load_clue_prior
from warehouse import WarehouseFactory
from bots import LEARNED_VERSIONS
from bots.bid_policy import PARAMETERS, safe_bid_policy
from bots.learned import HERE, safe_estimator
from bots.valuation import BotStrategy
from auction_engine import native
from bot_training.workers import TrainingPool


MODE = "learned-100k"
ROLES, KITS = tuple(ROLE_PRESET), tuple(KIT_PRESET)
ROLE_WEIGHTS, KIT_WEIGHTS = tuple(ROLE_PRESET.values()), tuple(KIT_PRESET.values())


class EvaluationAuction(Auction):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, compact=True, **kwargs)

    def controller_observation(self, index):
        # Rebuild the dictionaries while sharing immutable bid tuples.
        return {"round": self.round, "you": index, "minimum": self.minimum(index) if self.round == 6 else 1,
                "history": tuple({"bids": entry["bids"]} for entry in self.recent_bot_bids), "tools": ()}


def python_rooms(factory, cases, bot):
    version = LEARNED_VERSIONS[MODE]
    if safe_estimator(version.value) is None or safe_bid_policy(version.bid, version.value) is None:
        raise RuntimeError("The learned-100k valuation and bidding models must both load.")
    for index, auction_seed, loadout_seed in cases:
        target = index % 4
        rng, loadout = Random(auction_seed), Random(loadout_seed)
        _, lot = draw_native(factory, rng)
        seats = [
            Seat(str(i), loadout.choices(ROLES, ROLE_WEIGHTS)[0],
                 loadout.choices(KITS, KIT_WEIGHTS)[0], bot=True)
            for i in range(4)
        ]
        game = EvaluationAuction(lot, seats, rng, factory, [MODE] * 4,
                                 controllers={target: bot}, record_clues=False)
        game.advance()
        yield game


@lru_cache(maxsize=8)
def compiled_evaluator(factory, factors, threshold, include_self=False, recovery_threshold=None):
    version = LEARNED_VERSIONS[MODE]
    if safe_estimator(version.value) is None or safe_bid_policy(version.bid, version.value) is None:
        raise RuntimeError("The learned-100k valuation and bidding models must both load.")
    valuation = json.loads((HERE / version.value).read_text(encoding="utf-8"))
    bidding = json.loads((HERE / version.bid).read_text(encoding="utf-8"))["parameters"]
    prior = BotStrategy(factory)
    return native().LearnedEvaluation(
        load_clue_prior(factory), (prior.mean_value, prior.mean_count, prior.value_per_cell),
        valuation["intercept"], valuation["mean"], valuation["scale"], valuation["weights"],
        tuple(float(bidding.get(name, 0.0)) for name in PARAMETERS), factors, threshold, include_self, recovery_threshold,
    )


def play(factory, cases, bot, python_bots=False):
    if python_bots:
        rows = ((g.result["net"], g.result["winner"], len(g.history)) for g in python_rooms(factory, cases, bot))
    else:
        rows = compiled_evaluator(factory, tuple(bot.factors), bot.threshold, bot.include_self, bot.recovery_threshold).play(cases)
    nets = [0] * 4
    wins = [0] * 4
    rounds = squares = 0
    for (index, _, _), (net, winner, turns) in zip(cases, rows, strict=True):
        target = index % 4
        rounds += turns
        squares += net[target] ** 2
        for j in range(4):
            seat = (target + j) % 4
            nets[j] += net[seat]
            wins[j] += winner == seat
    return len(cases), nets, wins, rounds, squares


def evaluate(args):
    params = json.loads(args.model.read_text(encoding="utf-8"))["parameters"]
    params.setdefault("include_self", True)  # Checkpoints before the opponent-only change.
    bot = LinearBidBot(**params)
    rng = Random(args.seed)
    cases = ((i, rng.getrandbits(64), rng.getrandbits(64)) for i in range(args.matches))
    completed = rounds = squares = 0
    nets = [0] * 4
    wins = [0] * 4
    with TrainingPool(WarehouseFactory(), args.workers, args.matches) as pool:
        for count, net, win, turns, squared in pool.blocks(play, cases, bot, args.python_bots, size=1000):
            completed += count
            rounds += turns
            squares += squared
            nets = [a + b for a, b in zip(nets, net)]
            wins = [a + b for a, b in zip(wins, win)]
            if completed % 10_000 == 0 or completed == args.matches:
                print(f"{completed:,}/{args.matches:,}  linear mean {nets[0] / completed:,.2f}", flush=True)
    mean = nets[0] / completed
    se = ((squares - nets[0] * mean) / (completed * (completed - 1))) ** 0.5
    report = {
        "matches": completed, "seed": args.seed, "engine": "cpp", "bot_runtime": "python" if args.python_bots else "cpp", "parameters": params,
        "mean_rounds": rounds / completed, "linear_mean_ci95": [mean - 1.96 * se, mean + 1.96 * se],
        "bots": [{"strategy": "linear" if i == 0 else MODE, "net_total": nets[i],
                  "net_mean": nets[i] / completed, "win_rate": wins[i] / completed} for i in range(4)],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=501213)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--python-bots", action="store_true", help="Use the Python policies for comparison.")
    parser.add_argument("--model", type=Path, default=ROOT / "bot_training/reports/linear_bid_joint_500k.json")
    parser.add_argument("--output", type=Path, default=ROOT / "auction_sim/build/linear-bid/learned-100k.json")
    args = parser.parse_args()
    if args.matches < 2 or (args.workers is not None and args.workers < 1):
        parser.error("matches must be at least 2 and workers must be positive")
    evaluate(args)
