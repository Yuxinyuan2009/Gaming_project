"""Train and evaluate a lot value estimator with the Python auction engine."""

import argparse
from array import array
from collections import defaultdict
import json
from pathlib import Path
from random import Random
import sys
from typing import NamedTuple

# The simulator also supports launching its modules directly from auction_sim/.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "auction_sim"))

from battle.config import BattleConfig
from bots.learned import FEATURES, estimator, features
from game import Auction, Seat
from warehouse import WarehouseFactory
from workers import TrainingPool


PRESET = {"mode": "preset"}
ROW_WIDTH = len(FEATURES) + 1


class PreparedCase(NamedTuple):
    lot: tuple
    rng: Random
    loadout: tuple
    value: int


def fit(samples):
    import numpy as np

    data = np.frombuffer(samples, dtype=np.float64).reshape(-1, ROW_WIDTH)
    inputs = np.ascontiguousarray(data[:, :-1])
    residuals = data[:, -1] - inputs[:, 0]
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


def draw_case(factory, config, scenario):
    auction_seed, loadout_seed = scenario
    auction_rng, loadout_rng = Random(auction_seed), Random(loadout_seed)
    _, lot = factory.draw(auction_rng)
    loadout = tuple(
        (f"Bot {index}", bot.role.draw(loadout_rng), bot.kit.draw(loadout_rng))
        for index, bot in enumerate(config.bots, start=1)
    )
    return PreparedCase(lot, auction_rng, loadout, sum(placed.item.value for placed in lot))


def play_case(factory, config, case, estimate, *, bid_policy=None, seat=0, include_rounds=False):
    lot, auction_rng, loadout, value = case
    seats = [Seat(*setup, bot=True) for setup in loadout]
    auction = Auction(
        lot, seats, auction_rng, factory=factory,
        bot_modes=[bot.strategy for bot in config.bots],
        bid_estimators={seat: lambda observation, baseline: estimate(observation, baseline, value)},
        bid_policies={seat: bid_policy},
        record_clues=False,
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


def play(factory, config, scenario, estimate, **options):
    return play_case(factory, config, draw_case(factory, config, scenario), estimate, **options)


def collect_block(factory, cases, config):
    samples = array("d")
    lines = []
    for match, scenario in cases:
        def record(observation, baseline, value):
            row_features = features(observation, baseline)
            samples.extend(row_features)
            samples.append(value)
            lines.append(json.dumps({
                "match": match, "round": observation["round"],
                "features": row_features, "lot_value": value,
            }) + "\n")
            return baseline

        play(factory, config, scenario, record)
    return samples, "".join(lines)


def collect(pool, config, train_scenarios, output):
    samples = array("d")
    with output.open("w", encoding="utf-8") as data:
        for group, text in pool.blocks(collect_block, enumerate(train_scenarios), config):
            data.write(text)
            samples.extend(group)
    return samples


def evaluate_block(factory, cases, config, model):
    predict = estimator(model)
    errors = defaultdict(list)
    results = {"baseline": [], "learned": []}

    def compare(observation, baseline, value):
        learned = predict(observation, baseline)
        errors[observation["round"]].append((abs(baseline - value), abs(learned - value)))
        return baseline

    for scenario in cases:
        case = draw_case(factory, config, scenario)
        state = case.rng.getstate()
        baseline = play_case(factory, config, case, compare)
        case.rng.setstate(state)
        learned = play_case(factory, config, case, lambda obs, prior, value: predict(obs, prior))
        results["baseline"].append(baseline)
        results["learned"].append(learned)
    return dict(errors), results


def evaluate(pool, config, test_scenarios, model):
    errors = defaultdict(list)
    results = {"baseline": [], "learned": []}
    for block_errors, block_results in pool.blocks(evaluate_block, test_scenarios, config, model):
        for number, values in block_errors.items():
            errors[number].extend(values)
        for name, values in block_results.items():
            results[name].extend(values)
    differences = [new["net"][0] - old["net"][0] for old, new in zip(results["baseline"], results["learned"])]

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
    parser.add_argument("--train-matches", type=int, default=100_000)
    parser.add_argument("--test-matches", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, help="Python processes (default: auto, 1: serial)")
    parser.add_argument("--output", type=Path, default=ROOT / "auction_sim" / "build" / "training")
    args = parser.parse_args()
    if min(args.train_matches, args.test_matches) < 1 or not 0 <= args.seed < 2**32:
        parser.error("match counts must be positive and the seed must be between 0 and 4294967295")
    if args.workers is not None and not 1 <= args.workers <= 60:
        parser.error("--workers must be between 1 and 60")

    modes = ["estimate", "estimate", "estimate", "fixed"]
    config = BattleConfig.parse({
        "matches": 1, "seed": args.seed,
        "bots": [{"strategy": mode, "role": PRESET, "kit": PRESET} for mode in modes],
    })
    factory = WarehouseFactory()
    seeds = Random(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    with TrainingPool(factory, args.workers, max(args.train_matches, args.test_matches * 2)) as pool:
        samples = collect(pool, config, scenarios(seeds, args.train_matches), args.output / "train.jsonl")
        model = fit(samples)
        report = evaluate(pool, config, scenarios(seeds, args.test_matches), model)
    report.update(seed=args.seed, train_matches=args.train_matches, train_rows=len(samples) // ROW_WIDTH, strategies=modes)
    for name, artifact in (("model.json", model), ("report.json", report)):
        (args.output / name).write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
