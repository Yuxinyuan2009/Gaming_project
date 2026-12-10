"""Search for a bidding policy with a frozen value estimator."""

import argparse
import json
from math import sqrt
from pathlib import Path
from random import Random
from statistics import fmean, stdev

from train_value import PRESET, ROOT, BattleConfig, WarehouseFactory, draw_case, play_case, scenarios, summarize
from bots.bid_policy import (AGGREGATE_PARAMETERS, BASE_PARAMETERS, PARAMETERS, policy,
                             valuation_fingerprint)
from bots.learned import CHECKPOINT, estimator
from workers import TrainingPool


def trial_block(factory, cases, model, candidates, scores_only):
    predict = estimator(model)
    policies = [policy(weights) if any(weights) else None for weights in candidates]
    totals = [0] * len(candidates)
    results = [[] for _ in candidates]

    def value(observation, baseline, _actual):
        return predict(observation, baseline)

    for config, scenario, seat in cases:
        case = draw_case(factory, config, scenario)
        state = case.rng.getstate()
        for index, bid_policy in enumerate(policies):
            if index:
                case.rng.setstate(state)
            result = play_case(factory, config, case, value, bid_policy=bid_policy, seat=seat)
            if scores_only:
                totals[index] += result["net"][0]
            else:
                results[index].append(result)
    return totals if scores_only else results


def run_trials(pool, cases, model, candidates, *, scores_only=False):
    candidates = tuple(dict.fromkeys(candidates))
    size = min(128, max(8, (len(cases) + pool.workers - 1) // (2 * pool.workers)))
    results = [0] * len(candidates) if scores_only else [[] for _ in candidates]
    for part in pool.blocks(trial_block, cases, model, candidates, scores_only, size=size):
        for index, values in enumerate(part):
            if scores_only:
                results[index] += values
            else:
                results[index].extend(values)
    if scores_only:
        return {weights: float(total) / len(cases) for weights, total in zip(candidates, results)}
    return dict(zip(candidates, results))


def search(pool, lineups, model, train_rng, search_rng, validation_cases, args, start):
    original = (0.0,) * len(PARAMETERS)
    anchors = list(dict.fromkeys((original, start)))
    validation_scores = run_trials(pool, validation_cases, model, anchors, scores_only=True)
    validation_baseline = validation_scores[original]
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
        scores = run_trials(pool, cases, model, population, scores_only=True)
        ranked = sorted(((scores[weights], weights) for weights in population),
                        key=lambda candidate: candidate[0], reverse=True)
        shortlisted = [weights for _, weights in ranked if weights not in anchors][:max(1, args.population // 4)]
        unseen = [weights for weights in shortlisted if weights not in validation_scores]
        if unseen:
            validation_scores.update(run_trials(pool, validation_cases, model, unseen, scores_only=True))
        champion = max([selected, *shortlisted], key=validation_scores.__getitem__)
        if validation_scores[champion] > validation_scores[selected]:
            selected = champion
            selected_generation = generation + 1
        parents = list(dict.fromkeys((*anchors, selected)))[:args.population - 1]
        history.append({
            "generation": generation + 1, "best_training_mean_net": ranked[0][0],
            "train_matches": len(cases) * len(scores),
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
    if (saved.get("type") not in (None, "original_bid_adjustment") or saved.get("valuation_sha256") != fingerprint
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
    parser.add_argument("--train-matches", type=int, default=1250,
                        help="matches per candidate per generation (default: 100,000 total search matches)")
    parser.add_argument("--validation-matches", type=int, default=400)
    parser.add_argument("--test-matches", type=int, default=2000)
    parser.add_argument("--workers", type=int, help="Python processes (default: auto, 1: serial)")
    args = parser.parse_args()
    if (args.generations < 1 or min(args.train_matches, args.validation_matches, args.test_matches) < 3
            or args.population < 3 or not 0 <= args.seed < 2**32):
        parser.error("use positive generations, at least three candidates and matches per split, and a 32-bit seed")
    if args.opponent_only and not args.start_policy:
        parser.error("--opponent-only requires --start-policy")
    if args.trajectory_only and (args.start_policy or args.opponent_only):
        parser.error("--trajectory-only starts from the hand-written bid rule; use --benchmark-policy for comparisons")
    if args.workers is not None and not 1 <= args.workers <= 60:
        parser.error("--workers must be between 1 and 60")

    checkpoint = args.model.read_bytes()
    fingerprint = valuation_fingerprint(args.model)
    original = (0.0,) * len(PARAMETERS)
    start = original
    try:
        if args.start_policy:
            start = load_policy(args.start_policy, fingerprint)
        benchmark = load_policy(args.benchmark_policy, fingerprint) if args.benchmark_policy else None
    except ValueError as error:
        parser.error(str(error))
    model = json.loads(checkpoint)
    estimator(model)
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
    workload = max(args.train_matches * args.population, args.validation_matches, args.test_matches)
    with TrainingPool(factory, args.workers, workload) as pool:
        weights, selected, validation_scores, history = search(
            pool, lineups, model, training, search_rng, validation_cases, args, start
        )
        test_cases = list(make_cases(lineups, testing, args.test_matches, swap=args.trajectory_only))
        candidates = [original, start, weights]
        if benchmark is not None:
            candidates.append(benchmark)
        tested = run_trials(pool, test_cases, model, candidates)
    baseline, incumbent, learned = tested[original], tested[start], tested[weights]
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
        "train_matches_total": sum(generation["train_matches"] for generation in history),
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
        benchmark_results = tested[benchmark]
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
