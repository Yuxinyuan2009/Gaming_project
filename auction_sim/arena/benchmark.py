"""CPU measurements on shared five-round inputs. Never persist a training update."""

import argparse
import json
from pathlib import Path
import platform
from random import Random
from statistics import median
from time import perf_counter

from . import metrics
from .runner import Runtime, _select
from .schedule import Schedule
from .store import Store


def observations(size):
    """All models see the same revealed items and public bids, independent of their actions."""
    from auction_engine import AuctionEnvironment
    import numpy as np

    env = AuctionEnvironment(size)
    obs = env.reset_sparse(8172)
    seats = np.arange(0, size * 4, 4)
    frames = []
    for phase in range(10):
        offsets = np.searchsorted(obs["owners"], np.arange(size * 4 + 1))
        assert obs["dense"][:, 0, 0].all()
        frames.append((obs, seats, offsets))
        if phase == 9:
            break
        if phase % 2 == 0:
            available = obs["dense"][:, :, 15:23]
            actions = np.where(available.any(2), available.argmax(2) + 1, 0)
        else:
            # Close bids guarantee every room reaches round five.
            actions = np.tile([701000, 705000, 702000, 706000], (size, 1)) + phase * 30000
        obs, _, _, _ = env.step_sparse(actions.astype(np.int64))
    return frames


def timing(runtime, key, frames, repeats):
    import torch
    from .policy import seeded

    builtin = runtime.builtins.get(key)
    policy = runtime.policies.get(key)
    samples = []
    size = len(frames[0][1])
    rng = Random(23)
    with seeded(42), torch.inference_mode():
        for _ in range(repeats + 1):
            memory = None
            start = perf_counter()
            for obs, seats, offsets in frames:
                view = _select(obs, seats, offsets, builtin)
                if builtin:
                    builtin.actions(view, seats, rng)
                else:
                    _, output = policy.decide(view, memory)
                    memory = output.get("memory")
                    output["action"].numpy()
            samples.append((perf_counter() - start) * 1e6 / (size * len(frames)))
    return median(samples[1:])


def parameters(runtime, key, mode):
    from bots import LEARNED_VERSIONS
    from bots.learned import HERE

    def read(name):
        return json.loads((HERE / name).read_bytes())

    policy = runtime.policies.get(key)
    if policy:
        if "factors" in policy.config:
            return 6 + int(policy.config["recovery_threshold"] is not None)
        return sum(p.numel() for p in policy.model.parameters())
    if mode not in LEARNED_VERSIONS:
        return 0
    version = LEARNED_VERSIONS[mode]
    return len(read(version.value)["weights"]) + 1 + len(read(version.bid)["parameters"])


def throughput(store, bots, games, training):
    specs = store.specs(bots)
    runtime = Runtime(specs, threads=1)
    keys = list(bots)
    train = {k for k in bots if not bots[k]["frozen"]} if training else set()
    schedule = Schedule(keys, dict(kind="train", mode="random", c=games, seed=123, k=4))
    times = []
    for i in range(4):
        stats = {key: metrics.empty() for key in keys}
        start = perf_counter()
        metrics.collect(stats, runtime.batches(schedule.batch(i), 123 + i, train, 256))
        times.append(games / (perf_counter() - start))
    return round(median(times[1:]), 1)


def mirror(spec, training):
    # Four independent in-memory seats. Discard each trial's optimizer step.
    # Identical seeds keep the starting policies and actions fixed across trials.
    seats = tuple("abcd")
    times = []
    rounds = []
    for i in range(4):
        runtime = Runtime(dict.fromkeys(seats, spec), threads=1)
        runtime.environment(256)
        stats = {key: metrics.empty() for key in seats}
        start = perf_counter()
        metrics.collect(stats, runtime.batches([seats] * 256, 398, set(seats) if training else set(), 256))
        times.append(256 / (perf_counter() - start))
        rounds.append(metrics.summary(stats["a"])["rounds"])
        del runtime
    return round(median(times[1:]), 1), round(median(rounds[1:]), 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=1024)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--mirror", action="store_true", help="also time four seats of each policy")
    args = parser.parse_args()
    import torch

    store = Store()
    world = store.load()
    if not world.get("teamRoster"):
        parser.error("Install the team roster first.")
    bots = {k: b for k, b in world["bots"].items() if b["pool"] == "active"}
    runtime = Runtime(store.specs(bots), threads=1)
    small, large = observations(1), observations(256)
    rows = []
    for k, b in bots.items():
        row = dict(bot=k, model=b["model"], name=b["name"], parameters=parameters(runtime, k, b["builtin"]),
                   one_us=round(timing(runtime, k, small, 13), 3),
                   batch_us=round(timing(runtime, k, large, 5), 3))
        print(k, row["parameters"], row["one_us"], row["batch_us"], flush=True)
        rows.append(row)
    result = dict(python=platform.python_version(), torch=str(torch.__version__), threads=1, rows=rows,
                  games=args.games, evaluate=throughput(store, bots, args.games, False),
                  train=throughput(store, bots, args.games, True))
    print("games/s", result["evaluate"], result["train"])
    if args.mirror:
        result["mirrors"] = {}
        for k, spec in store.specs(bots).items():
            model = k if bots[k].get("original") else bots[k]["model"]
            if model in result["mirrors"]:
                continue
            speed, rounds = mirror(spec, False)
            training = None if bots[k]["frozen"] else mirror(spec, True)[0]
            print(model, speed, training, rounds, flush=True)
            result["mirrors"][model] = dict(evaluate=speed, train=training, rounds=rounds)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
