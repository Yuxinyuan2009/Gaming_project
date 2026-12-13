"""Tune the opponent-only linear bidder against three learned-100k Bots."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from random import Random

from evaluate_linear import ROOT, LinearBidBot, WarehouseFactory, compiled_evaluator
from game import ENTRY_FEE

CANDIDATES = 50
MATCHES_PER_CANDIDATE = 10_000
HOLDOUT_MATCHES = 100_000


def scenarios(count, seed):
    rng = Random(seed)
    return [(i, rng.getrandbits(64), rng.getrandbits(64)) for i in range(count)]


def play(factory, cases, bot):
    evaluator = compiled_evaluator(factory, bot.factors, bot.threshold, bot.include_self)
    return [(net[index % 4], winner == index % 4)
            for (index, _, _), (net, winner, _) in zip(cases, evaluator.play(cases), strict=True)]


def summarize(rows):
    wins = sum(won for _, won in rows)
    return {
        "net_mean": sum(net for net, _ in rows) / len(rows),
        "win_rate": wins / len(rows),
        "overpay_rate_when_won": sum(won and net < -ENTRY_FEE for net, won in rows) / wins if wins else None,
    }


def compare(baseline, improved):
    from statistics import mean, stdev
    delta = [b[0] - a[0] for a, b in zip(baseline, improved, strict=True)]
    gap = mean(delta)
    radius = 1.96 * stdev(delta) / len(delta) ** 0.5
    return {"net_mean_difference": gap, "paired_ci95": [gap - radius, gap + radius]}


def train(seed, output):
    factory = WarehouseFactory()
    rng = Random(seed)
    cases = scenarios(MATCHES_PER_CANDIDATE, seed)
    initial = LinearBidBot()
    previous_file = ROOT / "bot_training/reports/linear_bid_200k.json"
    previous = LinearBidBot(**json.loads(previous_file.read_text(encoding="utf-8"))["parameters"], include_self=True)
    migrated = replace(previous, include_self=False)
    trials = {}

    def evaluate(bot):
        trials[bot] = summarize(play(factory, cases, bot))["net_mean"]

    for bot in (initial, migrated, LinearBidBot((0, 0, 0, 0, 0), 2_000_000)):
        evaluate(bot)
    while len(trials) < CANDIDATES:
        if len(trials) < 25:
            factors = tuple(rng.randrange(0, 15_001, 250) for _ in range(5))
            threshold = rng.randrange(0, 2_000_001, 50_000)
        else:
            top = sorted(trials, key=trials.get, reverse=True)[:5]
            parent = rng.choice(top)
            factors = tuple(max(0, min(18_000, value + rng.randrange(-3000, 3001, 250)))
                            for value in parent.factors)
            threshold = max(0, parent.threshold + rng.randrange(-250_000, 250_001, 25_000))
        candidate = LinearBidBot(factors, threshold)
        if candidate not in trials:
            evaluate(candidate)
    trained = max(trials, key=trials.get)
    count = CANDIDATES * MATCHES_PER_CANDIDATE
    print(f"Completed {count:,} training games. Starting held-out evaluation.", flush=True)
    holdout = scenarios(HOLDOUT_MATCHES, seed + 1)
    models = {"previous": previous, "reference_change_only": migrated, "initial": initial, "trained": trained}
    scores = {name: play(factory, holdout, bot) for name, bot in models.items()}
    report = {
        "seed": seed, "training_matches": count, "candidates": len(trials),
        "matches_per_candidate": MATCHES_PER_CANDIDATE,
        "opponents": ["learned-100k"] * 3,
        "parameters": asdict(trained), "training_net_mean": trials[trained],
        "initial_training_net_mean": trials[initial],
        "holdout": {
            "seed": seed + 1, "matches_per_version": HOLDOUT_MATCHES,
            "results": {name: summarize(rows) for name, rows in scores.items()},
            "trained_vs_previous": compare(scores["previous"], scores["trained"]),
            "trained_vs_reference_change_only": compare(scores["reference_change_only"], scores["trained"]),
        },
    }
    text = json.dumps(report, indent=2) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=501214)
    parser.add_argument("--output", type=Path, default=ROOT / "auction_sim/build/linear-bid/opponents-500k.json")
    args = parser.parse_args()
    train(args.seed, args.output)
