"""Collect observations of one seat and *delayed* supervision in an isolated Arena runtime."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
import torch

from arena.runner import Runtime
from arena_obs import METRICS
from game import ENTRY_FEE
from bot_training.information_bid.v3.model import Model, RATIOS6, UNIT, features, tool_table
from bot_training.information_bid.v3.simulate import BUILD, FOCAL, HERE, pool, schedule

VALUE = METRICS.index("value")
ROUNDS = METRICS.index("rounds")


class Explore:
    """Collect varied, affordable histories as well as low-bid continuations."""

    def __init__(self, seed, plans):
        self.rng = np.random.default_rng(seed)
        self.tools = np.array([tool_table(plan) for plan in plans])

    def decide(self, obs, memory=None, keep=None):
        d = obs["dense"]
        turn = int(d[0, 2])
        if memory is None:
            memory = (self.rng.integers(len(self.tools), size=len(d)),
                      self.rng.integers(4, size=len(d)))
        if keep is not None:
            memory = tuple(array[keep] for array in memory)
        plan, level = memory
        if d[0, 1]:
            action = self.tools[plan, turn - 1, d[:, 5].astype(int)]
            enabled = d[np.arange(len(d)), action + 14]
            action = np.where(enabled, action, 0)
        elif turn == 6:
            action = obs["minimum"]
        else:
            amounts = np.array([[1, 1, 1, 1, 950000], [510000, 680000, 780000, 910000, 1120000],
                                [820000, 940000, 1030000, 1120000, 1260000],
                                [1000000, 1140000, 1230000, 1300000, 1450000]])
            fixed = amounts[level, turn - 1]
            # A confirmed very valuable lot should not sell to another player for the floor.
            action = np.maximum(fixed, np.minimum(obs["floor"] * 4 // 5, 2650000))
        return obs, {"action": torch.as_tensor(action), "memory": memory}


class WarmStart(Model):
    """Use the initial predictor in every round before the late models are fitted."""

    def forecast(self, turn):
        return self.early

    def offer(self, scores, predicted, bids, turn, floor):
        amount = scores.argmax(1) * 50000 + 1
        large = floor.new_tensor([3200000, 2900000, 2750000, 2600000, 2500000, 0])[turn - 1]
        return torch.where(floor > 2600000, torch.minimum(large, floor * 9 // 10), amount)

    def decide(self, obs, memory=None, keep=None):
        return obs, self(obs)


def warm_start(weights, pilot):
    config = {"tool_plan": "F--QS", "extra_fee_cap": 12000, "keep_mix": 0,
              "early_caps": [3000013] * 3 if pilot else [750013, 800013, 850013],
              "third_sensitivity": 0}
    model = WarmStart(config).eval()
    model.early_tail = 0.0 if pilot else 1.0
    model.early.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["model"])
    return model


class Recorder:
    """Capture the focal seat's own inputs. No settlement or other seat enters decide()."""

    def __init__(self, policy):
        self.policy = policy
        self.rows = []

    def begin(self, train):
        if hasattr(self.policy, "begin"):
            self.policy.begin(False)

    def decide(self, obs, memory=None, keep=None):
        if not obs["dense"][0, 1] and obs["dense"][0, 2] <= 5:
            self.rows.append(obs)
        return self.policy.decide(obs, memory, keep)


class Tape:
    """Keep sealed bids for labelling only, once the whole batch has finished."""

    def __init__(self, env):
        self.env = env

    def reset_sparse(self, seed_pairs):
        self.bids = []
        self.step = 0
        return self.env.reset_sparse(seed_pairs=seed_pairs)

    def step_arena(self, actions):
        if self.step % 2:
            self.bids.append(actions.copy())
        self.step += 1
        return self.env.step_arena(actions)


def samples(rows, bids, seats, results, net, start):
    """Align active rows, including rooms in which the focal seat passed early."""
    rooms = np.arange(len(seats))
    for turn, (obs, offers) in enumerate(zip(rows, bids), 1):
        if len(rooms) != len(obs["dense"]) or not (obs["dense"][:, 2] == turn).all():
            raise ValueError("Lost seat-to-room alignment")
        own = seats[rooms]
        rivals = (own[:, None] + np.arange(1, 4)) % 4
        high, second, _ = np.sort(offers[rooms[:, None], rivals], axis=1)[:, ::-1].T
        n, d = RATIOS6[turn - 1]
        clear = high * d > second * n
        continued = results[rooms, ROUNDS] > turn
        remaining = (net[rooms, own] + ENTRY_FEE + obs["dense"][:, 6]) / UNIT
        # The last column routes *every* step of the same game to a single split.
        labels = np.column_stack((results[rooms, VALUE] / UNIT, high / UNIT, clear, continued, remaining,
                                  obs["dense"][:, 2], obs["floor"] / UNIT, (rooms + start) % 10 == 0))
        yield np.column_stack((features(obs), labels.astype(np.float32)))
        rooms = rooms[(offers[rooms, own] > 0) & continued & (turn < 5)]
    if len(rooms):
        raise ValueError("Missing bid decisions before the end of the game")


def collect(args):
    specs = pool(args.store, args.exclude)
    # Only unrestricted opponents contribute to these training datasets.
    specs = {k: v for k, v in specs.items() if not k.startswith("2-0-")}
    if len(specs) < 3:
        raise ValueError("At least three training rivals are required")
    lineups = schedule(args.games, specs, args.seed)
    if args.policy == "trained":
        specs[FOCAL] = dict(folder=HERE, weights=args.weights, seed=0)
    runtime = Runtime(specs, "cpu", threads=1)
    env = runtime.environment
    runtime.environment = lru_cache(maxsize=2)(lambda size: Tape(env(size)))
    if args.policy == "explore":
        focus = Explore(args.seed, args.plans.split(","))
    elif args.policy == "trained":
        focus = runtime.policies[FOCAL]
    else:
        focus = warm_start(args.weights, args.policy == "pilot")
    recorder = runtime.policies[FOCAL] = Recorder(focus)
    start, count, decisions = time.monotonic(), 0, 0
    parts = []
    for batch, net, results in runtime.batches(lineups, args.seed, set(), args.parallel):
        seats = np.array([line.index(FOCAL) for line in batch])
        tape = runtime.environment(len(seats))
        for part in samples(recorder.rows, tape.bids, seats, results, net, count):
            parts.append(part)
            decisions += len(part)
        recorder.rows.clear()
        count += len(batch)
        if count % (args.parallel * 32) == 0 or count == args.games:
            print(f"{count}/{args.games} games, {decisions} decisions, "
                  f"{count / (time.monotonic() - start):.0f}/s", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(games=count, decisions=decisions, seed=args.seed, parallel=args.parallel,
                    rivals=[name for name in specs if name != FOCAL], policy=args.policy,
                    settings=args.plans if args.policy == "explore" else args.weights.name)
    np.save(args.out, np.concatenate(parts), allow_pickle=False)
    args.out.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=313001)
    parser.add_argument("--parallel", type=int, default=1024)
    parser.add_argument("--policy", choices=("explore", "pilot", "capped", "trained"), default="explore")
    parser.add_argument("--plans", default="F-SQ-,--FSQ,-F-QS,---FQ,-QSF-,FSQ--,FP-SQ,-----")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--store", type=Path)
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--out", type=Path, default=BUILD / "explore.npy")
    args = parser.parse_args()
    if args.games < 1 or args.parallel < 1 or args.out.suffix != ".npy":
        parser.error("Expected positive games and parallel counts and a .npy destination")
    if (args.policy != "explore") != bool(args.weights):
        parser.error("Specify --weights exactly when using a trained policy")
    collect(args)
