"""Collect labelled bid decisions of an observed seat and verify them in the engine.

Labels come from harness.label: the rivals' sealed bids of the round are replayed
from the action tape, so every rung that would end the auction has an exact net.
A sample of those is re-run in the engine to confirm the labels.
"""
import argparse
from pathlib import Path
import time

import numpy as np

from arena.store import Store
from harness import ARENA, DEFAULT_BUDGETS, ROOT, play, replay, rivals, schedule, seat, settle, summarize
from bot_training.information_bid.model import RUNGS

OUT = ROOT / "bot_training/information_bid/build"
FIELDS = ("game", "turn", "x", "ladder", "y", "estimate", "amount", "value", "net", "dense", "valuation", "continued")


def terminal(row, amount):
    """True when this bid ends the auction in the current round."""
    if settle(amount, row["others"], row["turn"]) is not None:
        return True
    top = max(row["others"], default=0)
    return row["turn"] == 6 or (row["turn"] == 5 and not row["continued"] and amount != top)


def verify(chunk, rows, draws):
    """Re-run sampled bids through the engine and compare the settled net."""
    checked = 0
    for position in draws:
        row = rows[int(position)]
        exact = [int(rung) for rung in range(RUNGS)
                 if np.isfinite(row["y"][rung]) and terminal(row, int(row["ladder"][rung]))]
        if exact:
            rung = exact[int(position * 1000) % len(exact)]
            finished, net, rounds = replay(chunk, row, int(row["ladder"][rung]))
            ok = finished and net == row["y"][rung] and rounds == row["turn"]
            expected = row["y"][rung]
        else:
            # The recorded bid: the auction may end in a later round, never in this one.
            rung = -1
            finished, net, rounds = replay(chunk, row, row["amount"])
            ok = finished == (not row["continued"]) and (not finished or net == row["net"])
            expected = row["net"]
        if not ok:
            raise AssertionError(f"label mismatch: turn {row['turn']} rung {rung} amount {row['ladder'][rung]} "
                                 f"label {expected} replay {net} rounds {rounds} finished {finished}")
        checked += 1
    return checked


def stack(rows):
    return {name: np.array([row[name] for row in rows]) for name in FIELDS}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("games", type=int)
    parser.add_argument("--policy", default="patient:0.7:" + ",".join(str(int(a)) for a in DEFAULT_BUDGETS),
                        help="observed seat, see harness.seat")
    parser.add_argument("--store", default=str(ARENA), help="arena store that supplies the rivals")
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--parallel", type=int, default=256)
    parser.add_argument("--exclude", default="", help="rival ids to leave out")
    parser.add_argument("--out", default="", help="save the labelled rows to this .npz")
    parser.add_argument("--verify-every", type=int, default=1, help="verify chunks divisible by this")
    args = parser.parse_args()
    names, specs = rivals(Store(args.store), tuple(filter(None, args.exclude.split(","))))
    me = seat(args.policy, Store(args.store))
    lineups = schedule(args.games, names, args.seed)
    parts, nets, results, checked, rows_total = [], [], [], 0, 0
    draws, started = np.random.default_rng(args.seed), time.monotonic()
    for index, chunk in enumerate(play(specs, me, lineups, args.seed, args.parallel)):
        rows = chunk["rows"]
        if rows:
            parts.append(stack(rows))
        nets.append(chunk["net"])
        results.append(chunk["results"])
        rows_total += len(rows)
        if rows and index % args.verify_every == 0:
            checked += verify(chunk, rows, draws.integers(0, len(rows), 3))
        if index % 200 == 0:
            done = chunk["offset"] + len(chunk["batch"])
            print(f"games {done}/{len(lineups)} rows {rows_total} speed {done / (time.monotonic() - started):.0f}/s",
                  flush=True)
    summary = summarize(np.concatenate(nets), np.concatenate(results), lineups)
    print(f"policy {args.policy}\ngames {summary['games']} mean net {summary['mean']:.0f} se {summary['se']:.0f} "
          f"fees {summary['fees']:.0f} win {summary['win']:.3f} rounds {summary['rounds']:.2f}")
    data = {name: np.concatenate([part[name] for part in parts]) for name in FIELDS}
    finite = np.isfinite(data["y"])
    print(f"rows {len(data['turn'])} verified {checked}")
    for turn in range(1, 7):
        rows = data["turn"] == turn
        if rows.any():
            print(f"round {turn}: rows {rows.sum():>7} labelled rungs per row {finite[rows].mean():.2f} "
                  f"ended here {(~data['continued'][rows]).mean():.3f} estimate {data['estimate'][rows].mean():.0f} "
                  f"mean labels(k) {np.round(np.nanmean(data['y'][rows], axis=0) / 1000).astype(int).tolist()}")
    if args.out:
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out, **data)
        print("saved", args.out)


if __name__ == "__main__":
    main()
