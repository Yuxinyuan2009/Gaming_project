"""Search for a bidding policy with a frozen value estimator.

Type conventions:
    WarehouseFactory: warehouse.WarehouseFactory, providing weighted catalog
        draws and warehouse lots.
    BattleConfig: battle.config.BattleConfig, describing four bot seats.
    Scenario: tuple[int, int], the (auction seed, loadout seed) pair for one
        match.
    Case: tuple[BattleConfig, Scenario, int], a match plus the experimental
        seat index.
    Weights: tuple[float, ...], one bid-policy coefficient per PARAMETERS
        entry.
    TrainingPool: bot_training.workers.TrainingPool, the process pool.
    Observation: a dict with "visible", "clues", "tools", "round",
        "minimum", "history", "you", and "ready" keys.
    Result: dict with "winner", "price", "value", "area", "count", and "net".
    RNG: random.Random.
"""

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
    """Play one block of cases with every candidate policy.

    Each candidate reuses the same pre-drawn lot by restoring the rng state, so
    candidates are compared on identical auctions.

    Args:
        factory (WarehouseFactory): warehouse drawer.
        cases (Iterable[Case]): matches in this block.
        model (dict): frozen valuation model.
        candidates (tuple[Weights, ...]): policies to compare.
        scores_only (bool): return per-candidate totals instead of results.

    Returns:
        list[float] | list[list[Result]]: either net-profit totals or the match
        results for each candidate.
    """
    # predict: Callable[[Observation, int], int]
    predict = estimator(model)
    # policies: list[Callable[[Observation, int, int, int], int] | None]
    policies = [policy(weights) if any(weights) else None for weights in candidates]
    # totals: list[float], running net profit per candidate (scores_only)
    totals = [0] * len(candidates)
    # results: list[list[Result]], collected matches per candidate
    results = [[] for _ in candidates]

    def value(observation, baseline, _actual):
        """Expose the frozen estimator through the training play() signature.

        Args:
            observation (Observation): the seat's current observation.
            baseline (int): hand-written estimate for this round.
            _actual (int): true lot value, ignored by the frozen model.

        Returns:
            int: the frozen model's valued estimate.
        """
        return predict(observation, baseline)

    # config: BattleConfig; scenario: Scenario; seat: int
    for config, scenario, seat in cases:
        # case: PreparedCase; state: tuple (rng state restored per candidate)
        case = draw_case(factory, config, scenario)
        state = case.rng.getstate()
        # index: int; bid_policy: Callable | None
        for index, bid_policy in enumerate(policies):
            if index:
                case.rng.setstate(state)
            # result: Result
            result = play_case(factory, config, case, value, bid_policy=bid_policy, seat=seat)
            if scores_only:
                totals[index] += result["net"][0]
            else:
                results[index].append(result)
    return totals if scores_only else results


def run_trials(pool, cases, model, candidates, *, scores_only=False):
    """Run trial_block across the process pool.

    Args:
        pool (TrainingPool): process pool used to run blocks.
        cases (Iterable[Case]): matches to play.
        model (dict): frozen valuation model.
        candidates (Iterable[Weights]): policies to compare; duplicates are
            removed while preserving order.
        scores_only (bool): return mean net profit instead of match results.

    Returns:
        dict[Weights, float] | dict[Weights, list[Result]]: per-candidate mean
        net profit, or per-candidate match results.
    """
    # candidates: tuple[Weights, ...], de-duplicated in first-seen order
    candidates = tuple(dict.fromkeys(candidates))
    # size: int, cases per parallel block
    size = min(128, max(8, (len(cases) + pool.workers - 1) // (2 * pool.workers)))
    # results: list[float] | list[list[Result]], accumulated block output
    results = [0] * len(candidates) if scores_only else [[] for _ in candidates]
    # part: list[float] | list[list[Result]]
    for part in pool.blocks(trial_block, cases, model, candidates, scores_only, size=size):
        # index: int; values: float | list[Result]
        for index, values in enumerate(part):
            if scores_only:
                results[index] += values
            else:
                results[index].extend(values)
    if scores_only:
        return {weights: float(total) / len(cases) for weights, total in zip(candidates, results)}
    return dict(zip(candidates, results))


def search(pool, lineups, model, train_rng, search_rng, validation_cases, args, start):
    """Run an evolutionary search for bid-policy coefficients.

    Args:
        pool (TrainingPool): process pool used to run blocks.
        lineups (list[BattleConfig]): opponent lineups used for training.
        model (dict): frozen valuation model.
        train_rng (RNG): draws training scenarios.
        search_rng (RNG): draws mutations and parent choices.
        validation_cases (list[Case]): fixed held-out cases for selection.
        args (argparse.Namespace): parsed search settings.
        start (Weights): policy to continue from, or all zeros for the
            hand-written rule.

    Returns:
        tuple[Weights, int, dict[Weights, float], list[dict]]: the selected
        policy, its generation (0 means no improvement), every evaluated
        policy's validation score, and per-generation history.
    """
    # original: Weights, the hand-written rule
    original = (0.0,) * len(PARAMETERS)
    # anchors: list[Weights], policies that are always kept in the population
    anchors = list(dict.fromkeys((original, start)))
    # validation_scores: dict[Weights, float], cached validation scores
    validation_scores = run_trials(pool, validation_cases, model, anchors, scores_only=True)
    # validation_baseline: float, the hand-written rule's validation score
    validation_baseline = validation_scores[original]
    # parents: list[Weights], policies available for mutation
    parents = anchors[:]
    # selected: Weights, best policy found so far
    selected = max(anchors, key=validation_scores.__getitem__)
    # selected_generation: int, generation that produced the selected policy
    selected_generation = 0
    # history: list[dict], one summary per generation
    history = []

    # generation: int
    for generation in range(args.generations):
        # cases: list[Case], freshly drawn training matches for this generation
        cases = list(make_cases(lineups, train_rng, args.train_matches, swap=args.trajectory_only))
        # population: list[Weights], current candidate policies
        population = parents[:]
        # noise: float, mutation scale shrinking with generation
        noise = (0.02 if start != original else 0.035) / sqrt(generation + 1)
        while len(population) < args.population:
            if args.opponent_only or args.trajectory_only:
                # parent: Weights
                parent = selected if selected != original else start
            else:
                parent = start if generation == 0 and start != original else search_rng.choice(parents)
            if args.trajectory_only or args.opponent_only:
                # start_mutation: int; end_mutation: int
                start_mutation, end_mutation = (12, 15) if args.trajectory_only else (9, 12)
                population.append((*parent[:start_mutation],
                                   *(weight + search_rng.gauss(0, noise)
                                     for weight in parent[start_mutation:end_mutation]),
                                   *parent[end_mutation:]))
            elif len(population) % 2:
                # coordinate: int; child: list[float]
                coordinate = search_rng.randrange(len(parent))
                child = list(parent)
                child[coordinate] += search_rng.gauss(0, noise)
                population.append(tuple(child))
            else:
                population.append(tuple(weight + search_rng.gauss(0, noise) for weight in parent))
        # scores: dict[Weights, float], mean training net profit per candidate
        scores = run_trials(pool, cases, model, population, scores_only=True)
        # ranked: list[tuple[float, Weights]], population sorted by training score
        ranked = sorted(((scores[weights], weights) for weights in population),
                        key=lambda candidate: candidate[0], reverse=True)
        # shortlisted: list[Weights], top quarter not yet validated
        shortlisted = [weights for _, weights in ranked if weights not in anchors][:max(1, args.population // 4)]
        # unseen: list[Weights], shortlisted policies without a validation score
        unseen = [weights for weights in shortlisted if weights not in validation_scores]
        if unseen:
            validation_scores.update(run_trials(pool, validation_cases, model, unseen, scores_only=True))
        # champion: Weights, best of the incumbent and the shortlist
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
    """Yield training cases, cycling through lineups and optionally seats.

    Args:
        lineups (list[BattleConfig]): opponent lineups to cycle through.
        rng (RNG): draws the auction and loadout seeds.
        count (int): number of cases to generate.
        swap (bool): whether to alternate the experimental seat between 0 and
            1 for trajectory training.

    Yields:
        Case: a lineup, a scenario, and the experimental seat index.
    """
    # index: int; scenario: Scenario
    for index, scenario in enumerate(scenarios(rng, count)):
        yield lineups[index % len(lineups)], scenario, (index // len(lineups)) % 2 if swap else 0


def load_policy(path, fingerprint):
    """Read saved policy weights and verify they match a frozen estimator.

    Args:
        path (Path): saved policy JSON file.
        fingerprint (str): SHA-256 of the frozen valuation checkpoint.

    Returns:
        Weights: coefficients ordered by PARAMETERS, with missing optional
        fields defaulting to 0.
    """
    # saved: dict; parameters: dict
    saved = json.loads(path.read_bytes())
    parameters = saved.get("parameters", {})
    if (saved.get("type") not in (None, "original_bid_adjustment") or saved.get("valuation_sha256") != fingerprint
            or set(parameters) not in (set(BASE_PARAMETERS), set(AGGREGATE_PARAMETERS), set(PARAMETERS))):
        raise ValueError("policy format or frozen valuation model does not match")
    return tuple(parameters.get(name, 0) for name in PARAMETERS)


def paired_report(baseline, learned):
    """Compare two result sets on the same matches.

    Args:
        baseline (list[Result]): results under the hand-written bid rule.
        learned (list[Result]): results under the candidate policy.

    Returns:
        dict: match count, both summaries, mean paired net gain, and an
        approximate 95% confidence interval.
    """
    # gains: list[int], per-match net gain of the candidate
    gains = [new["net"][0] - old["net"][0] for old, new in zip(baseline, learned, strict=True)]
    # gain: float, mean paired net gain
    gain = fmean(gains)
    # margin: float | None, half-width of the 95% confidence interval
    margin = 1.96 * stdev(gains) / sqrt(len(gains)) if len(gains) > 1 else None
    return {
        "matches": len(gains), "baseline": summarize(baseline), "learned_bid": summarize(learned),
        "mean_paired_net_gain": gain,
        "approx_95pct_ci": [gain - margin, gain + margin] if margin is not None else None,
    }


def main():
    """Parse arguments, search for a bid policy, and save policy/report JSON."""
    # parser: argparse.ArgumentParser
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
    # args: argparse.Namespace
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

    # checkpoint: bytes; fingerprint: str
    checkpoint = args.model.read_bytes()
    fingerprint = valuation_fingerprint(args.model)
    # original: Weights
    original = (0.0,) * len(PARAMETERS)
    # start: Weights; benchmark: Weights | None
    start = original
    try:
        if args.start_policy:
            start = load_policy(args.start_policy, fingerprint)
        benchmark = load_policy(args.benchmark_policy, fingerprint) if args.benchmark_policy else None
    except ValueError as error:
        parser.error(str(error))
    # model: dict; factory: WarehouseFactory
    model = json.loads(checkpoint)
    estimator(model)
    factory = WarehouseFactory()
    # modes: list[tuple[str, ...]], the opponent lineups used for training
    modes = [
        ("estimate", "estimate", "fixed", "fixed"),
        ("estimate", "estimate", "estimate", "fixed"),
        ("estimate",) * 4,
    ]
    if args.trajectory_only:
        modes = modes[:1]
    # lineups: list[BattleConfig]
    lineups = [BattleConfig.parse({
        "matches": 1, "seed": args.seed,
        "bots": [{"strategy": mode, "role": PRESET, "kit": PRESET} for mode in lineup],
    }) for lineup in modes]
    # seeds: RNG
    seeds = Random(args.seed)
    # training, validation, testing, search_rng: RNG
    training, validation, testing, search_rng = (Random(seeds.getrandbits(64)) for _ in range(4))

    # validation_cases: list[Case]
    validation_cases = list(make_cases(lineups, validation, args.validation_matches, swap=args.trajectory_only))
    # workload: int, largest match count handled by the pool
    workload = max(args.train_matches * args.population, args.validation_matches, args.test_matches)
    # pool: TrainingPool
    with TrainingPool(factory, args.workers, workload) as pool:
        # weights: Weights; selected: int; validation_scores: dict; history: list[dict]
        weights, selected, validation_scores, history = search(
            pool, lineups, model, training, search_rng, validation_cases, args, start
        )
        # test_cases: list[Case]
        test_cases = list(make_cases(lineups, testing, args.test_matches, swap=args.trajectory_only))
        # candidates: list[Weights]
        candidates = [original, start, weights]
        if benchmark is not None:
            candidates.append(benchmark)
        # tested: dict[Weights, list[Result]]
        tested = run_trials(pool, test_cases, model, candidates)
    # baseline, incumbent, learned: list[Result]
    baseline, incumbent, learned = tested[original], tested[start], tested[weights]
    # test: dict
    test = paired_report(baseline, learned)

    def by_lineup(before, after):
        """Split a paired report by opponent lineup.

        Args:
            before (list[Result]): results under the hand-written rule.
            after (list[Result]): results under the candidate policy.

        Returns:
            list[dict]: one paired report per lineup, keyed by "opponents".
        """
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
    # ci: list[float], the 95% confidence interval of the paired gain
    ci = test["approx_95pct_ci"]
    # conclusion: str
    conclusion = ("kept_original_after_validation" if weights == original else
                  "higher_test_profit" if ci[0] > 0 else
                  "lower_test_profit" if ci[1] < 0 else "inconclusive")
    # report: dict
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
        # against_start: dict
        against_start = paired_report(incumbent, learned)
        against_start["by_lineup"] = by_lineup(incumbent, learned)
        report["start_policy"] = {
            "path": str(args.start_policy), "validation_mean_net": validation_scores[start],
            "against_original": paired_report(baseline, incumbent),
            "held_out_candidate_comparison": against_start,
            "promote_candidate": weights != start and ci[0] > 0 and against_start["approx_95pct_ci"][0] > 0,
        }
    if benchmark is not None:
        # benchmark_results: list[Result]
        benchmark_results = tested[benchmark]
        report["benchmark_policy"] = {
            "path": str(args.benchmark_policy),
            "against_original": paired_report(baseline, benchmark_results),
            "held_out_candidate_comparison": paired_report(benchmark_results, learned),
        }
    args.output.mkdir(parents=True, exist_ok=True)
    # artifact: dict
    artifact = {"type": "original_bid_adjustment", "valuation_sha256": fingerprint,
                "parameters": dict(zip(PARAMETERS, weights))}
    # name: str; data: dict
    for name, data in (("policy.json", artifact), ("report.json", report)):
        (args.output / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"held_out_test": test, "conclusion": conclusion}, indent=2))


if __name__ == "__main__":
    main()
