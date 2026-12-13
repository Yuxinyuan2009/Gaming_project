"""Tune the optional recovery threshold without changing the linear quote coefficients."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

from evaluate_linear import ROOT, LinearBidBot, WarehouseFactory, compiled_evaluator
from train_linear import compare, scenarios, summarize

MATCHES_PER_CANDIDATE = 25_000
HOLDOUT_MATCHES = 100_000


def play(factory, cases, bot):
    engine = compiled_evaluator(factory, bot.factors, bot.threshold, bot.include_self, bot.recovery_threshold)
    rows = engine.play(cases, include_recovery=True)
    return [(net[index % 4], winner == index % 4, recovered)
            for (index, _, _), (net, winner, _, recovered) in zip(cases, rows, strict=True)]


def scores(rows):
    return [(net, won) for net, won, _ in rows]


def summarize_recovery(rows):
    summary = summarize(scores(rows))
    recovered = [(net, won) for net, won, did_recover in rows if did_recover]
    recovered_wins = [net for net, won in recovered if won]
    summary.update(
        recovered_games=len(recovered),
        recovered_wins=len(recovered_wins),
        net_mean_when_recovered=sum(net for net, _ in recovered) / len(recovered) if recovered else None,
        net_mean_when_recovered_and_won=sum(recovered_wins) / len(recovered_wins) if recovered_wins else None,
    )
    return summary


def train(seed, output):
    path = ROOT / "bot_training/reports/linear_bid_opponents_500k.json"
    baseline = LinearBidBot(**json.loads(path.read_text(encoding="utf-8"))["parameters"])
    factory = WarehouseFactory()
    training = scenarios(MATCHES_PER_CANDIDATE, seed)
    candidates = [None, 950_000, *range(1_000_000, 2_800_000, 100_000)]
    trials = []
    for threshold in candidates:
        bot = replace(baseline, recovery_threshold=threshold)
        stats = summarize_recovery(play(factory, training, bot))
        trials.append({"threshold": threshold, **stats})

    best_enabled = max(trials[1:], key=lambda row: row["net_mean"])
    best = max(trials, key=lambda row: row["net_mean"])
    trained = replace(baseline, recovery_threshold=best["threshold"])
    enabled = replace(baseline, recovery_threshold=best_enabled["threshold"])
    matches = len(candidates) * MATCHES_PER_CANDIDATE
    print(f"Completed {matches:,} training games. Starting held-out evaluation.", flush=True)
    holdout = scenarios(HOLDOUT_MATCHES, seed + 1)
    reference = play(factory, holdout, baseline)
    challenger = play(factory, holdout, enabled)
    report = {
        "seed": seed, "training_matches": matches, "matches_per_candidate": MATCHES_PER_CANDIDATE,
        "opponents": ["learned-100k"] * 3, "parameters": asdict(trained),
        "best_enabled_parameters": asdict(enabled), "training_candidates": trials,
        "holdout": {
            "seed": seed + 1, "matches_per_version": HOLDOUT_MATCHES,
            "no_recovery": summarize_recovery(reference),
            "best_enabled": summarize_recovery(challenger),
            "best_enabled_vs_no_recovery": compare(scores(reference), scores(challenger)),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: val for key, val in report.items() if key != "training_candidates"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=501216)
    parser.add_argument("--output", type=Path, default=ROOT / "auction_sim/build/linear-bid/recovery-500k.json")
    args = parser.parse_args()
    train(args.seed, args.output)
