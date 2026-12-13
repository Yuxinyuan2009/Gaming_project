"""Train and evaluate a lot value estimator with the C++ auction engine.

Type conventions:
    WarehouseFactory: warehouse.WarehouseFactory, providing weighted catalog
        draws and warehouse lots.
    BattleConfig: battle.config.BattleConfig, describing four bot seats.
    Scenario: tuple[int, int], the (auction seed, loadout seed) pair for one
        match.
    PreparedCase: a pre-drawn lot plus its rng and seat loadout, reusable for
        two identical matches.
    Observation: a dict with "visible", "clues", "tools", "round",
        "minimum", "history", "you", and "ready" keys.
    Result: dict with "winner", "price", "value", "area", "count", and "net".
    RNG: random.Random.
"""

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
from game import Seat
from native_game import Auction, draw_native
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
    """Fit a ridge regression that corrects the hand-written valuation.

    The first feature is the baseline estimate, so the model learns only the
    residual between the true lot value and that baseline.

    Args:
        samples (array): flat float64 samples, each row holding the features
            followed by the true lot value.

    Returns:
        dict: a model with "features", "mean", "scale", "weights", and
        "intercept" fields that can be passed to bots.learned.estimator.
    """
    import numpy as np

    # data: np.ndarray, shape (samples, ROW_WIDTH)
    data = np.frombuffer(samples, dtype=np.float64).reshape(-1, ROW_WIDTH)
    # inputs: np.ndarray, feature columns
    inputs = np.ascontiguousarray(data[:, :-1])
    # residuals: np.ndarray, true lot value minus the baseline feature
    residuals = data[:, -1] - inputs[:, 0]
    # mean: np.ndarray, per-feature mean used for normalization
    mean = inputs.mean(axis=0)
    # scale: np.ndarray, per-feature standard deviation (zero replaced by 1)
    scale = inputs.std(axis=0)
    scale[scale == 0] = 1
    # normalized: np.ndarray, standardized feature matrix
    normalized = (inputs - mean) / scale
    # penalty: np.ndarray, ridge regularization matrix
    penalty = np.eye(len(FEATURES)) * 10
    # intercept: np.floating, mean residual captured by the intercept term
    intercept = residuals.mean()
    # weights: np.ndarray, ridge regression coefficients for the residuals
    weights = np.linalg.solve(normalized.T @ normalized + penalty, normalized.T @ (residuals - intercept))
    return {
        "features": FEATURES,
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "weights": weights.tolist(),
        "intercept": float(intercept),
    }


def scenarios(seeds, count):
    """Yield independent (auction seed, loadout seed) pairs for matches.

    Args:
        seeds (RNG): source of random 64-bit seeds.
        count (int): number of scenarios to generate.

    Yields:
        Scenario: one (auction seed, loadout seed) pair per match.
    """
    for _ in range(count):
        # seeds.getrandbits(64): int
        yield seeds.getrandbits(64), seeds.getrandbits(64)


def draw_case(factory, config, scenario):
    """Draw a lot and its seat loadout without playing the auction.

    Args:
        factory (WarehouseFactory): warehouse drawer.
        config (BattleConfig): four-bot seat configuration.
        scenario (Scenario): seeds for the auction and loadout draws.

    Returns:
        PreparedCase: the drawn lot, rng, seat loadout, and true lot value.
    """
    # auction_seed: int; loadout_seed: int
    auction_seed, loadout_seed = scenario
    # auction_rng: RNG; loadout_rng: RNG
    auction_rng, loadout_rng = Random(auction_seed), Random(loadout_seed)
    # _: list[Placed] (unused draw metadata); lot: list[Placed]
    _, lot = draw_native(factory, auction_rng)
    # loadout: tuple[tuple[str, str, str], ...], (name, role, kit) per seat
    loadout = tuple(
        (f"Bot {index}", bot.role.draw(loadout_rng), bot.kit.draw(loadout_rng))
        for index, bot in enumerate(config.bots, start=1)
    )
    return PreparedCase(lot, auction_rng, loadout, sum(placed.item.value for placed in lot))


def play_case(factory, config, case, estimate, *, bid_policy=None, seat=0, include_rounds=False):
    """Play one prepared auction and return its settlement result.

    Args:
        factory (WarehouseFactory): warehouse drawer.
        config (BattleConfig): four-bot seat configuration.
        case (PreparedCase): pre-drawn lot, rng, and seat loadout.
        estimate (Callable[[Observation, int, int], int]): experimental
            valuation function taking (observation, baseline, true value).
        bid_policy (Callable[[Observation, int, int, int], int] | None):
            optional (observation, estimate, max_bid, original_bid) bid
            adjustment.
        seat (int): index of the experimental seat, whose metrics are moved to
            index zero in the result.
        include_rounds (bool): whether to append the number of rounds played.

    Returns:
        Result: the auction settlement, optionally with "rounds" and with the
        experimental seat's values swapped to index zero.
    """
    # lot: list[Placed]; auction_rng: RNG; loadout: tuple; value: int
    lot, auction_rng, loadout, value = case
    # seats: list[Seat]
    seats = [Seat(*setup, bot=True) for setup in loadout]
    # auction: Auction
    auction = Auction(
        lot, seats, auction_rng, factory=factory,
        bot_modes=[bot.strategy for bot in config.bots],
        bid_estimators={seat: lambda observation, baseline: estimate(observation, baseline, value)},
        bid_policies={seat: bid_policy},
        record_clues=False,
    )
    auction.advance()
    # result: Result
    result = dict(auction.result)
    if seat:
        # Metrics read the experimental seat as index zero even when it played second.
        result["net"] = result["net"][:]
        result["net"][0], result["net"][seat] = result["net"][seat], result["net"][0]
        if result["winner"] in (0, seat):
            result["winner"] = 0 if result["winner"] == seat else seat
    if include_rounds:
        # len(auction.history): int
        result["rounds"] = len(auction.history)
    return result


def play(factory, config, scenario, estimate, **options):
    """Draw a scenario and immediately play it.

    Args:
        factory (WarehouseFactory): warehouse drawer.
        config (BattleConfig): four-bot seat configuration.
        scenario (Scenario): seeds for the auction and loadout draws.
        estimate (Callable[[Observation, int, int], int]): experimental
            valuation function.
        **options: passed through to play_case().

    Returns:
        Result: the auction settlement.
    """
    return play_case(factory, config, draw_case(factory, config, scenario), estimate, **options)


def collect_block(factory, cases, config):
    """Play a block of training cases and collect their samples.

    Args:
        factory (WarehouseFactory): warehouse drawer.
        cases (Iterable[tuple[int, Scenario]]): (match index, scenario) pairs.
        config (BattleConfig): four-bot seat configuration.

    Returns:
        tuple[array, str]: flat float64 samples and the JSONL text for the
        block.
    """
    # samples: array, flat float64 feature/lot-value rows
    samples = array("d")
    # lines: list[str], JSONL text for this block
    lines = []
    # match: int; scenario: Scenario
    for match, scenario in cases:
        def record(observation, baseline, value):
            """Record one observation before returning the baseline unchanged.

            Args:
                observation (Observation): the seat's current observation.
                baseline (int): hand-written estimate for this round.
                value (int): true total lot value for the match.

            Returns:
                int: the unchanged baseline, so play() keeps normal bidding.
            """
            # row_features: tuple[float, ...]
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
    """Play training matches in parallel, record samples, and write JSONL.

    Args:
        pool (TrainingPool): process pool used to run blocks.
        config (BattleConfig): four-bot seat configuration.
        train_scenarios (Iterable[Scenario]): scenarios for training matches.
        output (Path): destination of the JSONL training rows.

    Returns:
        array: flat float64 samples collected from every block.
    """
    # samples: array, flat float64 feature/lot-value rows
    samples = array("d")
    # data: TextIOWrapper, the JSONL training file
    with output.open("w", encoding="utf-8") as data:
        # group: array (block samples); text: str (block JSONL)
        for group, text in pool.blocks(collect_block, enumerate(train_scenarios), config):
            data.write(text)
            samples.extend(group)
    return samples


def evaluate_block(factory, cases, config, model):
    """Evaluate baseline and learned valuation on one block of test cases.

    Args:
        factory (WarehouseFactory): warehouse drawer.
        cases (Iterable[Scenario]): scenarios for this block.
        config (BattleConfig): four-bot seat configuration.
        model (dict): trained valuation model.

    Returns:
        tuple[dict[int, list], dict[str, list[Result]]]: per-round valuation
        errors and baseline/learned match results.
    """
    # predict: Callable[[Observation, int], int]
    predict = estimator(model)
    # errors: defaultdict[int, list[tuple[int, int]]], (baseline MAE, learned MAE)
    errors = defaultdict(list)
    # results: dict[str, list[Result]], "baseline" and "learned" match results
    results = {"baseline": [], "learned": []}

    def compare(observation, baseline, value):
        """Record baseline and learned valuation errors, returning the baseline.

        Args:
            observation (Observation): the seat's current observation.
            baseline (int): hand-written estimate for this round.
            value (int): true total lot value for the match.

        Returns:
            int: the unchanged baseline, so play() keeps bidding normally.
        """
        # learned: int, the model-corrected valuation
        learned = predict(observation, baseline)
        errors[observation["round"]].append((abs(baseline - value), abs(learned - value)))
        return baseline

    # scenario: Scenario
    for scenario in cases:
        # case: PreparedCase; state: tuple (rng state restored for the replay)
        case = draw_case(factory, config, scenario)
        state = case.rng.getstate()
        # baseline: Result; learned: Result
        baseline = play_case(factory, config, case, compare)
        case.rng.setstate(state)
        learned = play_case(factory, config, case, lambda obs, prior, value: predict(obs, prior))
        results["baseline"].append(baseline)
        results["learned"].append(learned)
    return dict(errors), results


def evaluate(pool, config, test_scenarios, model):
    """Compare baseline and learned valuation on parallel test blocks.

    Args:
        pool (TrainingPool): process pool used to run blocks.
        config (BattleConfig): four-bot seat configuration.
        test_scenarios (Iterable[Scenario]): scenarios for test matches.
        model (dict): trained valuation model.

    Returns:
        dict: test match count, mean paired net gain, bidding summaries, and
        per-round valuation errors.
    """
    # errors: defaultdict[int, list[tuple[int, int]]]
    errors = defaultdict(list)
    # results: dict[str, list[Result]]
    results = {"baseline": [], "learned": []}
    # block_errors: dict[int, list]; block_results: dict[str, list[Result]]
    for block_errors, block_results in pool.blocks(evaluate_block, test_scenarios, config, model):
        # number: int; values: list
        for number, values in block_errors.items():
            errors[number].extend(values)
        # name: str; values: list[Result]
        for name, values in block_results.items():
            results[name].extend(values)
    # differences: list[int], per-match net gain of the learned seat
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
    """Summarize net profit and win rate for one group of match results.

    Args:
        matches (list[Result]): match results, read from the point of view of
            seat zero.

    Returns:
        dict: "mean_net", "win_rate", and "overpriced_win_rate" (the share of
        wins whose price exceeded the true lot value).
    """
    # wins: list[Result]
    wins = [result for result in matches if result["winner"] == 0]
    # overpriced: int, number of wins bought above the lot's true value
    overpriced = sum(result["price"] > result["value"] for result in wins)
    return {
        "mean_net": sum(result["net"][0] for result in matches) / len(matches),
        "win_rate": len(wins) / len(matches),
        "overpriced_win_rate": overpriced / len(wins) if wins else None,
    }


def main():
    """Parse arguments, train the valuation model, and save model/report JSON."""
    # parser: argparse.ArgumentParser
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-matches", type=int, default=100_000)
    parser.add_argument("--test-matches", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, help="Python processes (default: auto, 1: serial)")
    parser.add_argument("--output", type=Path, default=ROOT / "auction_sim" / "build" / "training")
    # args: argparse.Namespace
    args = parser.parse_args()
    if min(args.train_matches, args.test_matches) < 1 or not 0 <= args.seed < 2**32:
        parser.error("match counts must be positive and the seed must be between 0 and 4294967295")
    if args.workers is not None and not 1 <= args.workers <= 60:
        parser.error("--workers must be between 1 and 60")

    # modes: list[str], the fixed four-seat lineup used for training
    modes = ["estimate", "estimate", "estimate", "fixed"]
    # config: BattleConfig
    config = BattleConfig.parse({
        "matches": 1, "seed": args.seed,
        "bots": [{"strategy": mode, "role": PRESET, "kit": PRESET} for mode in modes],
    })
    # factory: WarehouseFactory
    factory = WarehouseFactory()
    # seeds: RNG
    seeds = Random(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    # pool: TrainingPool; samples: array; model: dict; report: dict
    with TrainingPool(factory, args.workers, max(args.train_matches, args.test_matches * 2)) as pool:
        samples = collect(pool, config, scenarios(seeds, args.train_matches), args.output / "train.jsonl")
        model = fit(samples)
        report = evaluate(pool, config, scenarios(seeds, args.test_matches), model)
    report.update(seed=args.seed, train_matches=args.train_matches, train_rows=len(samples) // ROW_WIDTH, strategies=modes)
    # name: str; artifact: dict
    for name, artifact in (("model.json", model), ("report.json", report)):
        (args.output / name).write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
