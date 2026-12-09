"""Explain paired bidding returns by who bought the lot and at what price."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from train_bid import BASE_PARAMETERS, policy
from train_value import BattleConfig, PRESET, ROOT, WarehouseFactory, play, scenarios
from bots.bid_policy import valuation_fingerprint
from bots.learned import estimator
from random import Random


def summarize_groups(pairs):
    groups = defaultdict(lambda: {"matches": 0, "original_net": 0, "adjusted_net": 0})
    for original, adjusted in pairs:
        won_original, won_adjusted = original["winner"] == 0, adjusted["winner"] == 0
        if won_original and won_adjusted:
            label = "both_bought"
        elif won_original:
            label = "only_original_bought_at_profit" if original["net"][0] > 0 else "only_original_bought_without_profit"
        elif won_adjusted:
            label = "only_adjusted_bought_at_profit" if adjusted["net"][0] > 0 else "only_adjusted_bought_without_profit"
        else:
            label = "neither_bought"
        round_number = original["rounds"] if won_original else adjusted["rounds"]
        for key in (label, f"{label}/round_{round_number}"):
            row = groups[key]
            row["matches"] += 1
            row["original_net"] += original["net"][0]
            row["adjusted_net"] += adjusted["net"][0]
    for row in groups.values():
        row["total_net_difference"] = row["adjusted_net"] - row["original_net"]
    return dict(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--matches", type=int, default=10000)
    parser.add_argument("--output", type=Path, default=ROOT / "auction_sim/build/bid-diagnosis.json")
    args = parser.parse_args()
    model = args.model.read_bytes()
    saved = json.loads(args.policy.read_bytes())
    if saved["valuation_sha256"] != valuation_fingerprint(args.model):
        parser.error("policy and valuation model do not match")
    predict = estimator(json.loads(model))
    adjust = policy(tuple(saved["parameters"][name] for name in BASE_PARAMETERS))
    config = BattleConfig.parse({"matches": args.matches, "seed": args.seed, "bots": [
        {"strategy": mode, "role": PRESET, "kit": PRESET}
        for mode in ("estimate", "estimate", "fixed", "fixed")
    ]})
    factory = WarehouseFactory()

    def value(observation, baseline, _actual):
        return predict(observation, baseline)

    def paired_results():
        for scenario in scenarios(Random(config.seed), config.matches):
            yield (
                play(factory, config, scenario, value, seat=1, include_rounds=True),
                play(factory, config, scenario, value, seat=1, include_rounds=True, bid_policy=adjust),
            )

    report = {"matches": config.matches, "seed": config.seed, "groups": summarize_groups(paired_results())}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: row for key, row in report["groups"].items() if "/" not in key}, indent=2))


if __name__ == "__main__":
    main()
