"""Train and evaluate a lot value estimator with the Python auction engine."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random
import sys

import numpy as np

# The simulator also supports launching its modules directly from auction_sim/.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "auction_sim"))

from battle.config import BattleConfig
from bots.learned import FEATURES, estimator, features
from game import Auction, Seat
from warehouse import WarehouseFactory


PRESET = {"mode": "preset"}


def fit(rows):
    inputs = np.asarray([row["features"] for row in rows], dtype=float)
    residuals = np.asarray([row["lot_value"] for row in rows]) - inputs[:, 0]
    mean = inputs.mean(axis=0)
    scale = inputs.std(axis=0)
    scale[scale == 0] = 1
    normalized = (inputs - mean) / scale
    penalty = np.eye(len(FEATURES)) * 10
    intercept = residuals.mean()
    weights = np.linalg.solve(normalized.T @ normalized + penalty, normalized.T @ (residuals - intercept))
    return {
        "features": FEATURES,
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "weights": weights.tolist(),
        "intercept": float(intercept),
    }


def scenarios(seeds, count):
    for _ in range(count):
        yield seeds.getrandbits(64), seeds.getrandbits(64)


def play(factory, config, scenario, estimate, *, bid_policy=None, seat=0, include_rounds=False):
    auction_seed, loadout_seed = scenario
    auction_rng, loadout_rng = Random(auction_seed), Random(loadout_seed)
    _, lot = factory.draw(auction_rng)
    seats = [
        Seat(f"Bot {index}", bot.role.draw(loadout_rng), bot.kit.draw(loadout_rng), bot=True)
        for index, bot in enumerate(config.bots, start=1)
    ]
    value = sum(placed.item.value for placed in lot)
    auction = Auction(
        lot, seats, auction_rng, factory=factory,
        bot_modes=[bot.strategy for bot in config.bots],
        bid_estimators={seat: lambda observation, baseline: estimate(observation, baseline, value)},
        bid_policies={seat: bid_policy},
    )
    auction.advance()
    result = dict(auction.result)
    if seat:
        # Metrics read the experimental seat as index zero even when it played second.
        result["net"] = result["net"][:]
        result["net"][0], result["net"][seat] = result["net"][seat], result["net"][0]
        if result["winner"] in (0, seat):
            result["winner"] = 0 if result["winner"] == seat else seat
    if include_rounds:
        result["rounds"] = len(auction.history)
    return result


def collect(factory, config, train_scenarios, output):
    rows = []
    with output.open("w", encoding="utf-8") as data:
        for match, scenario in enumerate(train_scenarios):
            def record(observation, baseline, value):
                row = {
                    "match": match, "round": observation["round"],
                    "features": features(observation, baseline), "lot_value": value,
                }
                rows.append(row)
                data.write(json.dumps(row) + "\n")
                return baseline

            play(factory, config, scenario, record)
    return rows


def evaluate(factory, config, test_scenarios, predict):
    errors = defaultdict(list)
    results = {"baseline": [], "learned": []}

    def compare(observation, baseline, value):
        learned = predict(observation, baseline)
        errors[observation["round"]].append((abs(baseline - value), abs(learned - value)))
        return baseline

    differences = []
    for scenario in test_scenarios:
        baseline = play(factory, config, scenario, compare)
        learned = play(factory, config, scenario, lambda obs, prior, value: predict(obs, prior))
        results["baseline"].append(baseline)
        results["learned"].append(learned)
        differences.append(learned["net"][0] - baseline["net"][0])

    return {
        "test_matches": len(differences),
        "mean_paired_net_gain": sum(differences) / len(differences),
        "bidding_results": {name: summarize(matches) for name, matches in results.items()},
        "valuation_on_baseline_observations": {
            number: {
                "samples": len(round_errors),
                "baseline_mae": sum(base for base, _ in round_errors) / len(round_errors),
                "learned_mae": sum(learned for _, learned in round_errors) / len(round_errors),
            }
            for number, round_errors in sorted(errors.items())
        },
    }


def summarize(matches):
    wins = [result for result in matches if result["winner"] == 0]
    overpriced = sum(result["price"] > result["value"] for result in wins)
    return {
        "mean_net": sum(result["net"][0] for result in matches) / len(matches),
        "win_rate": len(wins) / len(matches),
        "overpriced_win_rate": overpriced / len(wins) if wins else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-matches", type=int, default=2000)
    parser.add_argument("--test-matches", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "auction_sim" / "build" / "training")
    args = parser.parse_args()
    if min(args.train_matches, args.test_matches) < 1 or not 0 <= args.seed < 2**32:
        parser.error("match counts must be positive and the seed must be between 0 and 4294967295")

    modes = ["estimate", "estimate", "estimate", "fixed"]
    config = BattleConfig.parse({
        "matches": 1, "seed": args.seed,
        "bots": [{"strategy": mode, "role": PRESET, "kit": PRESET} for mode in modes],
    })
    factory = WarehouseFactory()
    seeds = Random(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = collect(factory, config, scenarios(seeds, args.train_matches), args.output / "train.jsonl")
    model = fit(rows)
    report = evaluate(factory, config, scenarios(seeds, args.test_matches), estimator(model))
    report.update(seed=args.seed, train_matches=args.train_matches, train_rows=len(rows), strategies=modes)
    for name, artifact in (("model.json", model), ("report.json", report)):
        (args.output / name).write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
