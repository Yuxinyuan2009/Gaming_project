"""Paired 2×2 test of frozen valuation and bid corrections. Run as a script."""

import argparse
import json
from math import sqrt
from pathlib import Path
from random import Random

import numpy as np

from train_value import (PRESET, ROOT, BattleConfig, TrainingPool, WarehouseFactory,
                         draw_case, play_case)
from bots.bid_policy import load_policy, valuation_fingerprint
from bots.learned import HERE, estimator_for

VALUE = HERE / "learned_value_100k.json"
BID = HERE / "learned_bid_100k.json"
RIVALS = {
    "manual": ["estimate"] * 3,
    "mixed": ["estimate", "learned-100k-value", "learned-100k"],
    "trained": ["learned-100k"] * 3,
}
ARMS = {"A": "manual/manual", "B": "manual/adjusted",
        "C": "corrected/manual", "D": "corrected/adjusted"}
CONTRASTS = {
    "valuation": [-.5, -.5, .5, .5], "bidding": [-.5, .5, -.5, .5],
    "interaction": [1, -1, -1, 1], "C-A": [-1, 0, 1, 0],
    "D-B": [0, -1, 0, 1], "B-A": [-1, 1, 0, 0],
    "D-C": [0, 0, -1, 1], "D-A": [-1, 0, 0, 1],
    "valuation_minus_bidding": [0, -1, 1, 0],
}


def cases(seed, count):
    rng = Random(seed)
    for group in range(len(RIVALS)):
        for _ in range(count):
            yield group, rng.randrange(4), (rng.getrandbits(64), rng.getrandbits(64))


def block(factory, batch):
    predict = estimator_for(VALUE.name)
    adjust = load_policy(BID, VALUE)
    configs = {}
    # Rows are independent scenarios. Columns are always A, B, C, D.
    net = np.empty((len(batch), 4), dtype=np.int64)
    wins = np.zeros_like(net, dtype=bool)
    over = np.zeros_like(wins)
    # Compare both estimators on the same observations from A, before bidding.
    errors = np.zeros((6, 3), dtype=np.int64)

    def manual(obs, base, actual):
        corrected = predict(obs, base)
        errors[obs["round"] - 1] += (1, abs(base - actual), abs(corrected - actual))
        return base

    def learned(obs, base, _actual):
        return predict(obs, base)

    arms = [(manual, None), (lambda obs, base, actual: base, adjust),
            (learned, None), (learned, adjust)]
    for i, (group, seat, seeds) in enumerate(batch):
        key = group, seat
        if key not in configs:
            modes = list(tuple(RIVALS.values())[group])
            modes.insert(seat, "estimate")
            configs[key] = BattleConfig.parse({
                "matches": 1, "seed": 0,
                "bots": [dict(strategy=m, role=PRESET, kit=PRESET) for m in modes]})
        config = configs[key]
        case = draw_case(factory, config, seeds)
        state = case.rng.getstate()
        for j, (value, bid) in enumerate(arms):
            case.rng.setstate(state)
            result = play_case(factory, config, case, value, bid_policy=bid, seat=seat)
            net[i, j] = result["net"][0]
            wins[i, j] = result["winner"] == 0
            over[i, j] = wins[i, j] and result["price"] > result["value"]
    return net, wins, over, errors


def summary(net, wins, over, groups):
    def estimate(values):
        # Equal-sized strata; apply the contrast within each scenario first.
        means = values.reshape(groups, -1)
        se = sqrt(means.var(axis=1, ddof=1).sum()) / (groups * sqrt(means.shape[1]))
        mean = float(means.mean())
        return dict(mean=mean, se=se, ci95=[mean - 1.96 * se, mean + 1.96 * se])

    arms = {}
    for j, name in enumerate(ARMS):
        n = int(wins[:, j].sum())
        arms[name] = dict(**estimate(net[:, j]), wins=n, win_rate=n / len(net),
                          overpaid_given_win=int(over[:, j].sum()) / n if n else None)
    effects = {name: estimate((net * coeff).sum(axis=1))
               for name, coeff in CONTRASTS.items()}
    return dict(scenarios=len(net), arms=arms, effects=effects)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026122301)
    parser.add_argument("--per-group", type=int, default=40000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "bot_training/reports/factorial.json")
    parser.add_argument("--raw", type=Path, help="Optional compressed paired observations")
    args = parser.parse_args()
    if args.per_group < 2 or args.workers < 1:
        parser.error("need at least two observations per group and one worker")
    count = args.per_group * len(RIVALS)
    with TrainingPool(WarehouseFactory(), args.workers, count) as pool:
        chunks = list(pool.blocks(block, cases(args.seed, args.per_group)))
    arrays = list(zip(*chunks))
    net, wins, over = map(np.concatenate, arrays[:3])
    errors = np.sum(arrays[3], axis=0)
    assert errors[0, 0] == count
    if args.raw:
        np.savez_compressed(args.raw, net=net, wins=wins, over=over,
                            seed=args.seed, per_group=args.per_group)
    report = dict(seed=args.seed, per_group=args.per_group, opponents=RIVALS,
                  checkpoints={p.name: valuation_fingerprint(p) for p in (VALUE, BID)},
                  arms=ARMS, contrasts=CONTRASTS, games=4 * count,
                  overall=summary(net, wins, over, len(RIVALS)), strata={},
                  mae_on_A={i: dict(n=int(n), manual=float(a/n), corrected=float(c/n))
                            for i, (n, a, c) in enumerate(errors, 1) if n})
    for i, name in enumerate(RIVALS):
        rows = slice(i * args.per_group, (i + 1) * args.per_group)
        report["strata"][name] = summary(net[rows], wins[rows], over[rows], 1)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report["overall"])


if __name__ == "__main__":
    main()
