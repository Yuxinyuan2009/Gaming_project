"""Utilities for paired simulations through the Arena runtime, without updating the store."""
from hashlib import sha256
from pathlib import Path
from random import Random
from time import monotonic

import numpy as np

from arena.runner import Runtime
from arena.store import Store
from arena_obs import METRICS

HERE = Path(__file__).resolve().parent
BUILD = HERE.parent / "build" / "v3"
FOCAL = "information-bid"
V2 = {"folder": HERE.parent, "weights": HERE.parent / "iter1.pt", "seed": 0}


def pool(root=None, exclude=(), rivals=None):
    store = Store(root) if root else Store()
    bots = {key: bot for key, bot in store.load()["bots"].items()
            if bot["pool"] in ("active", "lab") and key not in exclude}
    if rivals is not None:
        missing = set(rivals) - bots.keys()
        if missing:
            raise ValueError(f"Unavailable rivals: {sorted(missing)}")
        bots = {name: bots[name] for name in rivals}
    if len(bots) < 3:
        raise ValueError("Four-seat comparison needs at least three other bots")
    return store.specs(bots)


def schedule(games, names, seed):
    """Keep the same games, seats and rivals for each candidate."""
    rng = Random(seed)
    names = list(names)
    lineups = []
    for _ in range(games):
        seats = [FOCAL, *rng.sample(names, 3)]
        rng.shuffle(seats)
        lineups.append(tuple(seats))
    return lineups


def run_candidate(specs, lineups, seed, parallel, candidate):
    runtime = Runtime({**specs, FOCAL: candidate}, "cpu", threads=1)
    blocks = []
    for batch, net, result in runtime.batches(lineups, seed, set(), parallel):
        seat = np.array([row.index(FOCAL) for row in batch])
        index = np.arange(len(batch))
        blocks.append(np.column_stack((net[index, seat], result[:, METRICS.index("value")],
                      result[:, METRICS.index("winner")] == seat, result[:, METRICS.index("price")],
                      result[:, METRICS.index("rounds")], result[index, len(METRICS) + seat],
                      result[index, len(METRICS) + 4 + seat], result[index, len(METRICS) + 8 + seat])))
    return np.concatenate(blocks)


def paired_stats(ref, test):
    if not np.array_equal(ref[:, [1, 6, 7]], test[:, [1, 6, 7]]):
        raise ValueError("Mismatched warehouse values, roles or kits")

    def summary(a):
        net, value, won, price, rounds, fees = a[:, :6].T
        return dict(n=len(a), mean=float(net.mean()), se=float(net.std(ddof=1) / len(net) ** 0.5),
                    fees=float(fees.mean()), rounds=float(rounds.mean()), winRate=float(won.mean()),
                    profitRate=float((net > 0).mean()),
                    overRate=float(((price > value) & (won > 0)).sum() / max(1, won.sum())))

    def group(mask):
        before, after = ref[mask], test[mask]
        diff = after[:, 0] - before[:, 0]
        mean = float(diff.mean())
        se = float(diff.std(ddof=1) / len(diff) ** 0.5)
        return dict(v2=summary(before), v3=summary(after), difference=mean, pairedSE=se,
                    ci95=[mean - 1.96 * se, mean + 1.96 * se])

    groups = {"all": np.ones(len(ref), bool), "below4m": ref[:, 1] < 4e6, "atLeast4m": ref[:, 1] >= 4e6}
    return {name: group(mask) for name, mask in groups.items() if mask.sum() > 1}


def compare(args):
    specs = pool(args.store, args.exclude, args.rivals)
    v3 = dict(folder=HERE, weights=args.weights, seed=0)
    report = dict(games=args.games, seed=args.seed, parallel=args.parallel, rivals=list(specs),
                  sha256={p.name: sha256(p.read_bytes()).hexdigest()
                          for p in (V2["weights"], args.weights, HERE / "model.py", HERE / "config.json")})
    lineups = schedule(args.games, specs, args.seed)
    runs = []
    for label, policy in (("v2", V2), ("v3", v3)):
        start = monotonic()
        runs.append(run_candidate(specs, lineups, args.seed, args.parallel, policy))
        print(f"{label} {args.games} games, mean {runs[-1][:, 0].mean():,.1f}, "
              f"{args.games / (monotonic() - start):.0f} games/s", flush=True)
    report["paired"] = paired_stats(*runs)
    return report


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path)
    parser.add_argument("--weights", type=Path, default=HERE / "weights.pt")
    parser.add_argument("--games", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=310001)
    parser.add_argument("--parallel", type=int, default=1024)
    parser.add_argument("--exclude", nargs="*", default=["1-19-1"])
    parser.add_argument("--rivals", nargs="+", help="Sample only from these Arena IDs")
    parser.add_argument("--out", type=Path, default=BUILD / "paired.json")
    args = parser.parse_args()
    if args.games < 2 or args.parallel < 1:
        parser.error("Need at least two games and a positive batch size")
    result = compare(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["paired"]["all"])
