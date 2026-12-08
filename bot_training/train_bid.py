"""Search for a bidding policy with a frozen value estimator."""

import argparse
from hashlib import sha256
import json
from math import exp, sqrt
from pathlib import Path
from random import Random
from statistics import fmean, median, stdev

from train_value import PRESET, ROOT, BattleConfig, WarehouseFactory, play, scenarios, summarize
from bots.learned import CHECKPOINT, estimator


BASE_PARAMETERS = (
    *(f"round_{number}" for number in range(1, 7)),
    "last_high_ratio", "known_price_ratio", "minimum_ratio",
)
AGGREGATE_PARAMETERS = (*BASE_PARAMETERS, "opponent_median_ratio", "opponent_spread_ratio", "opponent_change_ratio")
PARAMETERS = (*AGGREGATE_PARAMETERS, "leading_rival_pressure", "leading_rival_growth", "runner_up_pressure")


def policy(weights):
    def bid(observation, estimate, max_bid, original_bid):
        if not original_bid:
            return 0
        scale = max(1, estimate)
        history = observation["history"]
        opponents = ([amount for index, amount in enumerate(history[-1]["bids"])
                      if index != observation["you"] and amount] if history else [])
        previous = max(opponents, default=0)
        known = sum(item.get("value", 0) for item in observation["visible"])
        minimum = observation["minimum"]
        ratio = weights[observation["round"] - 1]
        ratio += sum(weight * min(2, amount / scale)
                     for weight, amount in zip(weights[6:9], (previous, known, minimum)))
        if opponents and any(weights[9:12]):
            mid = median(opponents)
            earlier = ([amount for index, amount in enumerate(history[-2]["bids"])
                        if index != observation["you"] and amount] if len(history) > 1 else [])
            change = mid - median(earlier) if earlier else 0
            evidence = (mid, previous - min(opponents), change)
            ratio += sum(weight * max(-2, min(2, amount / scale))
                         for weight, amount in zip(weights[9:12], evidence))
        if history and any(weights[12:]):
            # Rank each rival by their own trailing revealed bids, then keep
            # the leading rival's level and trend linked to that same seat.
            rivals = []
            for index, latest in enumerate(history[-1]["bids"]):
                if index == observation["you"] or not latest:
                    continue
                recent = [turn["bids"][index] for turn in history[-3:] if turn["bids"][index]]
                growth = latest - recent[-2] if len(recent) > 1 else 0
                rivals.append((fmean(recent), growth))
            if rivals:
                rivals.sort(reverse=True)
                level, growth = rivals[0]
                runner_up = rivals[1][0] if len(rivals) > 1 else 0
                evidence = (level, growth, runner_up)
                ratio += sum(weight * max(-2, min(2, amount / scale))
                             for weight, amount in zip(weights[12:], evidence))
        # Explore up to roughly 15% either side of the existing bid.
        if ratio == 0:
            return original_bid
        amount = round(original_bid * exp(max(-0.15, min(0.15, ratio))))
        return max(minimum, min(max_bid, amount))

    return bid


def trials(factory, cases, predict, weights=None):
    bid_policy = policy(weights) if weights is not None else None

    def value(observation, baseline, _actual):
        return predict(observation, baseline)

    return [play(factory, config, scenario, value, bid_policy=bid_policy, seat=seat)
            for config, scenario, seat in cases]


def score(results):
    return fmean(result["net"][0] for result in results)


def search(factory, lineups, predict, train_rng, search_rng, validation_cases, args, start):
    original = (0.0,) * len(PARAMETERS)
    validation_baseline = score(trials(factory, validation_cases, predict))
    validation_scores = {original: validation_baseline}
    if start != original:
        validation_scores[start] = score(trials(factory, validation_cases, predict, start))
    anchors = list(dict.fromkeys((original, start)))
    parents = anchors[:]
    selected = max(anchors, key=validation_scores.__getitem__)
    selected_generation = 0
    history = []

    for generation in range(args.generations):
        cases = list(make_cases(lineups, train_rng, args.train_matches, swap=args.trajectory_only))
        population = parents[:]
        noise = (0.02 if start != original else 0.035) / sqrt(generation + 1)
        while len(population) < args.population:
            if args.opponent_only or args.trajectory_only:
                parent = selected if selected != original else start
            else:
                parent = start if generation == 0 and start != original else search_rng.choice(parents)
            if args.trajectory_only or args.opponent_only:
                start_mutation, end_mutation = (12, 15) if args.trajectory_only else (9, 12)
                population.append((*parent[:start_mutation],
                                   *(weight + search_rng.gauss(0, noise)
                                     for weight in parent[start_mutation:end_mutation]),
                                   *parent[end_mutation:]))
            elif len(population) % 2:
                coordinate = search_rng.randrange(len(parent))
                child = list(parent)
                child[coordinate] += search_rng.gauss(0, noise)
                population.append(tuple(child))
            else:
                population.append(tuple(weight + search_rng.gauss(0, noise) for weight in parent))
        ranked = sorted(
            ((score(trials(factory, cases, predict, weights)), weights) for weights in population),
            key=lambda candidate: candidate[0], reverse=True,
        )
        shortlisted = [weights for _, weights in ranked if weights not in anchors][:max(1, args.population // 4)]
        for weights in shortlisted:
            if weights not in validation_scores:
                validation_scores[weights] = score(trials(factory, validation_cases, predict, weights))
        champion = max([selected, *shortlisted], key=validation_scores.__getitem__)
        if validation_scores[champion] > validation_scores[selected]:
            selected = champion
            selected_generation = generation + 1
        parents = list(dict.fromkeys((*anchors, selected)))[:args.population - 1]
        history.append({
            "generation": generation + 1, "best_training_mean_net": ranked[0][0],
            "best_validation_mean_net": validation_scores[champion],
            "selected_original": champion == original,
        })
        print(f"Generation {generation + 1}/{args.generations}: "
              f"best validation gain {validation_scores[champion] - validation_baseline:+,.0f}", flush=True)

    return selected, selected_generation, validation_scores, history


def make_cases(lineups, rng, count, *, swap=False):
    for index, scenario in enumerate(scenarios(rng, count)):
        yield lineups[index % len(lineups)], scenario, (index // len(lineups)) % 2 if swap else 0


def load_policy(path, fingerprint):
    saved = json.loads(path.read_bytes())
    parameters = saved.get("parameters", {})
    if (saved.get("type") != "original_bid_adjustment" or saved.get("valuation_sha256") != fingerprint
            or set(parameters) not in (set(BASE_PARAMETERS), set(AGGREGATE_PARAMETERS), set(PARAMETERS))):
        raise ValueError("policy format or frozen valuation model does not match")
    return tuple(parameters.get(name, 0) for name in PARAMETERS)


def paired_report(baseline, learned):
    gains = [new["net"][0] - old["net"][0] for old, new in zip(baseline, learned, strict=True)]
    gain = fmean(gains)
    margin = 1.96 * stdev(gains) / sqrt(len(gains)) if len(gains) > 1 else None
    return {
        "matches": len(gains), "baseline": summarize(baseline), "learned_bid": summarize(learned),
        "mean_paired_net_gain": gain,
        "approx_95pct_ci": [gain - margin, gain + margin] if margin is not None else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=CHECKPOINT)
    parser.add_argument("--start-policy", type=Path, help="continue searching around a saved bid policy")
    parser.add_argument("--opponent-only", action="store_true",
                        help="keep the starting policy and search only the three added opponent coefficients")
    parser.add_argument("--trajectory-only", action="store_true",
                        help="learn per-rival bid traces against one estimator and two fixed bots, swapping seats")
    parser.add_argument("--benchmark-policy", type=Path, help="compare a saved policy on the same held-out cases")
    parser.add_argument("--output", type=Path, default=ROOT / "auction_sim" / "build" / "bid-training")
    parser.add_argument("--seed", type=int, default=8128)
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--population", type=int, default=10)
    parser.add_argument("--train-matches", type=int, default=160, help="matches per candidate per generation")
    parser.add_argument("--validation-matches", type=int, default=400)
    parser.add_argument("--test-matches", type=int, default=2000)
    args = parser.parse_args()
    if (args.generations < 1 or min(args.train_matches, args.validation_matches, args.test_matches) < 3
            or args.population < 3 or not 0 <= args.seed < 2**32):
        parser.error("use positive generations, at least three candidates and matches per split, and a 32-bit seed")
    if args.opponent_only and not args.start_policy:
        parser.error("--opponent-only requires --start-policy")
    if args.trajectory_only and (args.start_policy or args.opponent_only):
        parser.error("--trajectory-only starts from the hand-written bid rule; use --benchmark-policy for comparisons")

    checkpoint = args.model.read_bytes()
    fingerprint = sha256(checkpoint).hexdigest()
    original = (0.0,) * len(PARAMETERS)
    start = original
    try:
        if args.start_policy:
            start = load_policy(args.start_policy, fingerprint)
        benchmark = load_policy(args.benchmark_policy, fingerprint) if args.benchmark_policy else None
    except ValueError as error:
        parser.error(str(error))
    predict = estimator(json.loads(checkpoint))
    factory = WarehouseFactory()
    modes = [
        ("estimate", "estimate", "fixed", "fixed"),
        ("estimate", "estimate", "estimate", "fixed"),
        ("estimate",) * 4,
    ]
    if args.trajectory_only:
        modes = modes[:1]
    lineups = [BattleConfig.parse({
        "matches": 1, "seed": args.seed,
        "bots": [{"strategy": mode, "role": PRESET, "kit": PRESET} for mode in lineup],
    }) for lineup in modes]
    seeds = Random(args.seed)
    training, validation, testing, search_rng = (Random(seeds.getrandbits(64)) for _ in range(4))

    validation_cases = list(make_cases(lineups, validation, args.validation_matches, swap=args.trajectory_only))
    weights, selected, validation_scores, history = search(
        factory, lineups, predict, training, search_rng, validation_cases, args, start
    )

    test_cases = list(make_cases(lineups, testing, args.test_matches, swap=args.trajectory_only))
    baseline = trials(factory, test_cases, predict)
    incumbent = trials(factory, test_cases, predict, start) if start != original else baseline
    learned = baseline if weights == original else (
        incumbent if weights == start else trials(factory, test_cases, predict, weights)
    )
    test = paired_report(baseline, learned)
    def by_lineup(before, after):
        return [
            {"opponents": lineup[1:], **paired_report(before[index::len(modes)], after[index::len(modes)])}
            for index, lineup in enumerate(modes)
        ]

    test["by_lineup"] = by_lineup(baseline, learned)
    if args.trajectory_only:
        test["by_seat"] = [
            {"seat": index + 1, **paired_report(baseline[index::2], learned[index::2])}
            for index in range(2)
        ]
    ci = test["approx_95pct_ci"]
    conclusion = ("kept_original_after_validation" if weights == original else
                  "higher_test_profit" if ci[0] > 0 else
                  "lower_test_profit" if ci[1] < 0 else "inconclusive")
    report = {
        "seed": args.seed, "population": args.population, "train_matches_per_candidate": args.train_matches,
        "opponent_only": args.opponent_only, "trajectory_only": args.trajectory_only,
        "validation_matches": args.validation_matches,
        "validation_baseline_mean_net": validation_scores[original],
        "generations": history,
        "selected_generation": selected or None, "held_out_test": test, "conclusion": conclusion,
    }
    if args.start_policy:
        against_start = paired_report(incumbent, learned)
        against_start["by_lineup"] = by_lineup(incumbent, learned)
        report["start_policy"] = {
            "path": str(args.start_policy), "validation_mean_net": validation_scores[start],
            "against_original": paired_report(baseline, incumbent),
            "held_out_candidate_comparison": against_start,
            "promote_candidate": weights != start and ci[0] > 0 and against_start["approx_95pct_ci"][0] > 0,
        }
    if benchmark is not None:
        benchmark_results = trials(factory, test_cases, predict, benchmark)
        report["benchmark_policy"] = {
            "path": str(args.benchmark_policy),
            "against_original": paired_report(baseline, benchmark_results),
            "held_out_candidate_comparison": paired_report(benchmark_results, learned),
        }
    args.output.mkdir(parents=True, exist_ok=True)
    artifact = {"type": "original_bid_adjustment", "valuation_sha256": fingerprint,
                "parameters": dict(zip(PARAMETERS, weights))}
    for name, data in (("policy.json", artifact), ("report.json", report)):
        (args.output / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"held_out_test": test, "conclusion": conclusion}, indent=2))


if __name__ == "__main__":
    main()
