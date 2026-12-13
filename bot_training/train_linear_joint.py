"""Jointly tune both mode thresholds and five bid coefficients."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from random import Random

from evaluate_linear import ROOT, LinearBidBot, WarehouseFactory
from train_linear import compare, scenarios
from train_linear_recovery import play, scores, summarize_recovery

CANDIDATES = 50
MATCHES_PER_CANDIDATE = 10_000
HOLDOUT_MATCHES = 100_000


def propose(rng, parent, broad):
    step, offset = (500, 6) if broad else (250, 5)
    factors = tuple(max(0, min(15_000, factor + step * rng.randint(-offset, offset)))
                    for factor in parent.factors)
    shift = 300_000 if broad else 125_000
    threshold = max(0, parent.threshold + rng.randrange(-shift, shift + 1, 25_000))
    recovery = max(threshold + 25_000, parent.recovery_threshold + rng.randrange(-shift, shift + 1, 25_000))
    return replace(parent, factors=factors, threshold=threshold, recovery_threshold=recovery)


def train(seed, output):
    previous = ROOT / "bot_training/reports/linear_bid_recovery_500k.json"
    baseline = LinearBidBot(**json.loads(previous.read_text(encoding="utf-8"))["parameters"])
    factory, rng = WarehouseFactory(), Random(seed)
    cases = scenarios(MATCHES_PER_CANDIDATE, seed)
    trials = {}

    def evaluate(bot):
        trials[bot] = summarize_recovery(play(factory, cases, bot))

    evaluate(baseline)
    while len(trials) < CANDIDATES:
        broad = len(trials) < 24
        leaders = sorted(trials, key=lambda bot: trials[bot]["net_mean"], reverse=True)[:5]
        parent = baseline if broad else rng.choice(leaders)
        candidate = propose(rng, parent, broad)
        if candidate not in trials:
            evaluate(candidate)
    winner = max(trials, key=lambda bot: trials[bot]["net_mean"])
    matches = len(trials) * MATCHES_PER_CANDIDATE
    print(f"Completed {matches:,} training games. Starting held-out evaluation.", flush=True)

    holdout = scenarios(HOLDOUT_MATCHES, seed + 1)
    reference = play(factory, holdout, baseline)
    challenger = play(factory, holdout, winner)
    report = {
        "seed": seed,
        "training_matches": matches,
        "matches_per_candidate": MATCHES_PER_CANDIDATE,
        "opponents": ["learned-100k"] * 3,
        "parameters": asdict(winner),
        "baseline_parameters": asdict(baseline),
        "training_baseline": trials[baseline],
        "training_best": trials[winner],
        "training_candidates": [{"parameters": asdict(bot), **stats} for bot, stats in trials.items()],
        "holdout": {
            "seed": seed + 1,
            "matches_per_version": HOLDOUT_MATCHES,
            "baseline": summarize_recovery(reference),
            "trained": summarize_recovery(challenger),
            "trained_vs_baseline": compare(scores(reference), scores(challenger)),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "training_candidates"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=501218)
    parser.add_argument("--output", type=Path, default=ROOT / "auction_sim/build/linear-bid/joint-500k.json")
    args = parser.parse_args()
    train(args.seed, args.output)
