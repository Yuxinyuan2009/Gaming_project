"""Paired Arena evaluation against a frozen training snapshot."""
import argparse
import random
from pathlib import Path

import numpy as np
from arena.runner import Runtime
from arena.store import Store

HERE = Path(__file__).resolve().parent
TARGET = "1-22-1"
RULES = {
    "old": ((.70, .78, .85), (.88, .93, .98), False),
    "balanced": ((.70, .65, .70), (.70, .78, .82), True),
    "low": ((.65, .55, .60), (.65, .68, .72), True),
    "opening": ((.85, .55, .60), (.85, .68, .72), True),
    "flat": ((.70, .65, .70), (.70, .78, .82), False),
    "push": ((.95, .70, .75), (.95, .80, .85), False),
    "rush": ((1., .65, .70), (1., .78, .82), False),
    "steady": ((.85, .75, .80), (.85, .83, .88), False),
    "fixed": ((.90, .78, .82), (.90, .78, .82), False),
    "bait": ((.30, .65, .70), (.30, .78, .82), False),
    "jump": ((.40, .78, .80), (.40, .82, .85), False),
    "third": ((.35, .40, .78), (.35, .55, .83), False),
    "second": ((.30, .75, .70), (.30, .78, .82), False),
    "sprint": ((.15, .25, .80), (.15, .35, .85), False),
    "delay": ((.15, .25, .75), (.15, .35, .80), False),
    "burst": ((.15, .70, .75), (.15, .80, .85), False),
}


def play(specs, seed, games, rule):
    rng = random.Random(seed)
    pool = sorted(set(specs) - {TARGET})
    lineups = []
    for _ in range(games):
        row = rng.sample(pool, 3)
        row.insert(rng.randrange(4), TARGET)
        lineups.append(row)
    runtime = Runtime(specs)
    model = runtime.policies[TARGET].model
    if rule != "current":
        model.targets, model.early_caps, model.protect_known = RULES[rule]
    rows = []
    for r in runtime.run(lineups, rng.getrandbits(64), set(), 256):
        seat = r["players"].index(TARGET)
        win = seat == r["winner"]
        rows.append((r["net"][seat], win, win and r["rounds"] <= 3,
                     win and r["price"] > r["value"], r["value"], r["rounds"]))
    return np.array(rows, dtype=np.int64)


def report(name, rows, base):
    net, wins, early, over, values, turns = rows.T
    assert np.array_equal(values, base[:, 4])
    diff = net - base[:, 0]
    radius = 1.96 * diff.std(ddof=1) / len(diff)**.5
    change = early - base[:, 2]
    early_error = 1.96 * change.std(ddof=1) / len(change)**.5
    print(name, len(rows), f"net={net.mean():.1f} delta={diff.mean():.1f} ±{radius:.1f}",
          f"win={wins.mean():.2%} early={early.mean():.2%} over={over.sum()/max(1,wins.sum()):.2%}",
          f"earlyNet/game={(net*early).mean():.1f} p05={np.percentile(net,5):.0f}",
          f"earlyDelta={change.mean():.3%} ±{early_error:.3%}",
          "wins", np.bincount(turns[wins.astype(bool)], minlength=7)[1:], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("auction_sim/build/early-finish/run-xw345a0n"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[20261230])
    parser.add_argument("--games", type=int, default=4000)
    parser.add_argument("--variants", nargs="+", default=list(RULES)[1:])
    args = parser.parse_args()
    store = Store(args.root)
    specs = store.specs({k: b for k, b in store.load()["bots"].items()
                         if b["pool"] in ("lab", "active") and "gru" not in b["name"].lower()})
    specs[TARGET].update(folder=HERE, weights=args.root / "trained.pt")
    results = {}
    for seed in args.seeds:
        print("seed", seed, "opponents", len(specs)-1, flush=True)
        for name in ["old", *args.variants]:
            rows = play(specs, seed, args.games, name)
            results.setdefault(name, []).append(rows)
            report(name, rows, results["old"][-1])
    if len(args.seeds) > 1:
        for name, runs in results.items():
            report(name, np.concatenate(runs), np.concatenate(results["old"]))
