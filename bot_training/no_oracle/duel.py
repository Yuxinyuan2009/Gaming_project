"""Evaluate an exported self-play Bot through the arena's public runtime."""
import argparse
import json
from pathlib import Path

import numpy as np
from train import ROOT  # Initializes the repository import paths.
from arena.policy import import_checkpoint
from arena.runner import Runtime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("export_path", type=Path)
    parser.add_argument("--games", type=int, default=12000)
    args = parser.parse_args()
    if args.games % 4:
        parser.error("--games must include all four seat rotations")
    folder = args.export_path.resolve()
    weights = folder / "arena.pt"
    weights.write_bytes(import_checkpoint(folder, 477110, folder / "weights.pt", resume=False))
    ids = ["self", "rival", "anchor1", "anchor2"]
    schedules = [(ids[-i:] + ids[:-i]) for i in range(4)] * (args.games//4)
    seed = 43380108
    result = {}
    for opponent in ("estimate", "learned-100k", "learned-round5"):
        specs = {"self": dict(folder=folder, seed=477110, weights=weights),
                 "rival": dict(builtin=opponent), "anchor1": dict(builtin="learned-100k"),
                 "anchor2": dict(builtin="estimate")}
        runtime = Runtime(specs)
        records = runtime.run(schedules, seed, set(), 128)
        values = np.array([[row["net"][row["players"].index(key)] for key in ids[:2]]
                           for row in records])
        diff = values[:,0] - values[:,1]
        delta = float(diff.mean())
        halfwidth = float(1.96 * diff.std(ddof=1) / np.sqrt(len(diff)))
        result[opponent] = dict(games=len(diff), self_net=float(values[:,0].mean()),
                                rival_net=float(values[:,1].mean()), delta=delta,
                                ci95=[delta-halfwidth, delta+halfwidth])
        print(opponent, result[opponent], flush=True)
    (folder / "duel.json").write_text(json.dumps(dict(seed=seed,duels=result),indent=2)+"\n")


if __name__ == "__main__":
    main()
