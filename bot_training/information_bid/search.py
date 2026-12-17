"""Paired comparison of seat policies on identical lineups and seeds.

Run policies in separate processes with ``--save NAME`` and compare the saved
net returns with ``compare``; differences are then paired on identical games.
"""
import argparse
from pathlib import Path
import re
import time

import numpy as np

from arena.store import Store
from harness import ARENA, ROOT, evaluate, rivals, schedule, seat

OUT = ROOT / "bot_training/information_bid/build/search"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("specs", nargs="+", help="seat policies (see harness.seat), or ``compare`` plus saved .npy files")
    parser.add_argument("--store", default=str(ARENA), help="arena store that supplies the rivals")
    parser.add_argument("--games", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--parallel", type=int, default=256)
    parser.add_argument("--exclude", default="", help="rival ids to leave out")
    parser.add_argument("--save", default="", help="directory name for the net returns of each policy")
    args = parser.parse_args()
    if args.specs[0] == "compare":
        saved = [(Path(path).stem, np.load(path)) for path in args.specs[1:]]
        reference = saved[0][1]
        print(f"{'policy':>46} {'mean':>8} {'se':>6} {'diff':>8} {'paired se':>9}")
        for name, nets in saved:
            diff = nets - reference
            print(f"{name[-46:]:>46} {nets.mean():>8.0f} {nets.std() / len(nets) ** .5:>6.0f} "
                  f"{diff.mean():>8.0f} {diff.std() / len(nets) ** .5:>9.0f}")
        return
    store = Store(args.store)
    names, specs = rivals(store, tuple(filter(None, args.exclude.split(","))))
    lineups = schedule(args.games, names, args.seed)
    for spec in args.specs:
        started = time.monotonic()
        result = evaluate(specs, seat(spec, store), lineups, args.seed, args.parallel)
        print(f"{spec:>60} games {result['games']} mean {result['mean']:>8.0f} se {result['se']:>6.0f} "
              f"fees {result['fees']:>7.0f} win {result['win']:.3f} profit {result['profit']:.3f} "
              f"rounds {result['rounds']:.2f} {result['games'] / (time.monotonic() - started):.0f}/s", flush=True)
        if args.save:
            (OUT / args.save).mkdir(parents=True, exist_ok=True)
            np.save(OUT / args.save / (re.sub(r"[^A-Za-z0-9._-]+", "_", spec) + ".npy"), result["nets"])


if __name__ == "__main__":
    main()
