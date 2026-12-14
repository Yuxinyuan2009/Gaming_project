"""Generate paired counterfactuals using the arena's sparse batch observations."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
from random import Random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from auction_engine import AuctionEnvironment, native
from arena.runner import Builtin, _select, _warehouse_factory
from bots.linear_bid import LinearBidBot
from bots.round5 import FEATURES, features, offers
from game import ENTRY_FEE, MAX_BID

OUT = ROOT / "build/round5"
BASE = "learned-100k"
GROUPS = {
    "hand": ("estimate", "estimate", "fixed"),
    "mixed": ("estimate", "learned-100k-value", BASE),
    "trained": (BASE,) * 3,
    "linear": ("linear", BASE, BASE),
}
SIZES = {"pilot": 1000, "train": 40000, "val": 5000, "test": 20000, "novel": 10000}
LINEAR = LinearBidBot(**json.loads(
    (ROOT / "bot_training/reports/linear_bid_joint_500k.json").read_text(encoding="utf8"))["parameters"])
BATCH = 128


def groups(split):
    return ["linear"] if split == "novel" else list(GROUPS)[:3]


def manifest(split, group):
    # The manifest is independent of batch boundaries, workers and episode length.
    rng = Random(2026121400 + 10 * list(SIZES).index(split) + list(GROUPS).index(group))
    return np.array([[rng.getrandbits(64) for _ in range(3)] for _ in range(SIZES[split])],
                    dtype=np.uint64)


@lru_cache(maxsize=4)
def environment(size):
    return AuctionEnvironment(size, _warehouse_factory())


@lru_cache(maxsize=None)
def builtin(name):
    bot = Builtin(BASE if name == "target" else name, _warehouse_factory())
    strategy = bot.strategy
    if name in (BASE, "target"):
        assert strategy.bid_policy and strategy.bid_estimator
    if name == "target":
        base = strategy.bid_policy
        bot.rows = []

        def capture(view, estimate, maximum, original):
            bid = base(view, estimate, maximum, original)
            if view["round"] == 5:
                bot.rows.append((features(strategy, view, estimate, bid),
                                 offers(bid, view["minimum"], maximum)))
            return bid

        strategy.bid_policy = capture
    return bot


def positions(group, seats):
    # Stable RNG draw order even when a replay starts on another seat.
    result = {name: [] for name in ("target", *GROUPS[group])}
    for i, seat in enumerate(seats):
        lineup = list(GROUPS[group])
        lineup.insert(seat, "target")
        for j, mode in enumerate(lineup):
            result[mode].append(i * 4 + j)
    return {k: np.asarray(v) for k, v in result.items()}


def decide(obs, by_mode, rngs, memory):
    dense = obs["dense"]
    active = dense[:, :, 0].astype(bool).ravel()
    offsets = np.searchsorted(obs["owners"], np.arange(len(active) + 1))
    actions = np.zeros(len(active), dtype=np.int64)
    for mode, indices in by_mode.items():
        selected = indices[active[indices]]
        if not len(selected):
            continue
        if mode == "linear":
            for k in selected:
                i, j = divmod(k, 4)
                row = dense[i, j]
                if row[1]:
                    continue
                turn = int(row[2])
                view = dict(phase="bid", round=turn, you=0, minimum=int(obs["minimum"][i, j]),
                            max_bid=MAX_BID, history=[dict(bids=obs["bids"][i, j, turn-2].tolist())])
                action, memory[i] = LINEAR.act(view, memory[i])
                actions[k] = action.amount
        else:
            bot = builtin(mode)
            batch = _select(obs, selected, offsets, bot)
            actions[selected] = bot.actions(batch, selected, None, room_rngs=rngs)
    return actions.reshape(-1, 4)


def play(group, seeds, seats, *, deployed=False):
    n = len(seats)
    env = environment(n)
    obs = env.reset_sparse(seed_pairs=seeds[:, :2].tolist())
    by_mode = positions(group, seats)
    if deployed:
        by_mode = {("learned-round5" if k == "target" else k): v for k, v in by_mode.items()}
    memory = np.zeros(n, dtype=bool)
    rngs = [Random(int(s)) for s in seeds[:, 2]]
    done = np.zeros(n, dtype=bool)
    data = dict(seeds=seeds, seat=seats, tape=np.zeros((n, 10, 4), dtype=np.int64),
                x=np.zeros((n, len(FEATURES))), amounts=np.zeros((n, 8), dtype=np.int64),
                net=np.zeros((n, 8), dtype=np.int64), won=np.zeros((n, 8), dtype=bool),
                expensive=np.zeros((n, 8), dtype=bool), reached=np.zeros(n, dtype=bool),
                value=np.zeros(n, dtype=np.int64), cost=np.zeros(n, dtype=np.int64))
    target = builtin("target")
    target.rows.clear()
    for step in range(11):
        if step == 10:
            rngs = [Random(int(s) ^ 0xE17A) for s in seeds[:, 2]]
        actions = decide(obs, by_mode, rngs, memory)
        if step == 9 and not deployed:
            data["reached"] = ~done
            active = np.flatnonzero(obs["dense"][np.arange(n), seats, 0])
            for i, (row, amounts) in zip(active, target.rows, strict=True):
                data["x"][i] = row
                data["amounts"][i] = amounts
            np.testing.assert_array_equal(actions[np.arange(n), seats], data["amounts"][:, 0])
        if step < 10:
            data["tape"][:, step] = actions
        obs, reward, finished, metrics = env.step_sparse(actions)
        idx = np.flatnonzero(finished & ~done)
        won = metrics["winner"][idx] == seats[idx]
        data["net"][idx] = reward[idx, seats[idx], None]
        data["won"][idx] = won[:, None]
        data["expensive"][idx] = (won & (metrics["price"][idx] > metrics["value"][idx]))[:, None]
        data["value"][idx] = metrics["value"][idx]
        data["cost"][idx] = ENTRY_FEE + metrics["fees"][idx, seats[idx]]
        done |= finished
        if done.all():
            break
    assert done.all()
    data["memory"] = memory
    return data


def replay(group, data, indices, columns):
    """Replay the unchanged prefix, then run each selected bid through settlement."""
    n = len(indices)
    env = environment(n)
    seeds, seats = data["seeds"][indices], data["seat"][indices]
    env.reset_sparse(seed_pairs=seeds[:, :2].tolist())
    tape = data["tape"][indices]
    tape[np.arange(n), 9, seats] = data["amounts"][indices, columns]
    for step in range(10):
        obs, reward, done, metrics = env.step_sparse(tape[:, step].copy())
        if step < 9:
            assert not done.any()
    net = reward[np.arange(n), seats]
    won = metrics["winner"] == seats
    expensive = won & (metrics["price"] > metrics["value"])
    if not done.all():
        rngs = [Random(int(s) ^ 0xE17A) for s in seeds[:, 2]]
        actions = decide(obs, positions(group, seats), rngs, data["memory"][indices].copy())
        _, extra, finished, m = env.step_sparse(actions)
        assert finished.all()
        k = np.flatnonzero(~done)
        net[k] = extra[k, seats[k]]
        won[k] = m["winner"][k] == seats[k]
        expensive[k] = won[k] & (m["price"][k] > m["value"][k])
    return net, won, expensive


def label(group, data):
    rows = np.flatnonzero(data["reached"])
    bids = data["tape"][rows, 9].copy()
    bids[np.arange(len(rows)), data["seat"][rows]] = 0
    high = bids.max(axis=1, keepdims=True)
    amounts = data["amounts"][rows]
    value = data["value"][rows, None]
    win = amounts > high
    expensive = win & (amounts > value)
    net = np.where(win, value - amounts, np.maximum(0, high - value) // 10) - data["cost"][rows, None]
    tie = (high > 0) & ((amounts == high) |
                        ((amounts < high) & ((bids == high).sum(axis=1, keepdims=True) > 1)))
    i, j = np.nonzero(tie)
    if len(i):
        net[i, j], win[i, j], expensive[i, j] = replay(group, data, rows[i], j)
    for name, result in zip(("net", "won", "expensive"), (net, win, expensive)):
        np.testing.assert_array_equal(data[name][rows, 0], result[:, 0])
        data[name][rows] = result
    data["ties"] = tie.sum(axis=1).sum()
    return data


def chunk(task):
    group, seeds, start = task
    seats = np.arange(start, start + len(seeds)) % 4
    return label(group, play(group, seeds, seats))


def verify(group, data, indices, columns):
    for start in range(0, len(indices), BATCH):
        i = indices[start:start+BATCH]
        j = columns[start:start+BATCH]
        actual = replay(group, data, i, j)
        for key, result in zip(("net", "won", "expensive"), actual):
            np.testing.assert_array_equal(data[key][i, j], result)


def edge_cases():
    env = environment(4)
    env.reset_sparse(seed_pairs=[(42, 77)] * 4)
    for step in range(9):
        action = np.full((4, 4), step % 2, dtype=np.int64)
        _, _, done, _ = env.step_sparse(action)
        assert not done.any()
    _, reward, done, _ = env.step_sparse(np.array([[0]*4, [7,7,1,1], [1,7,7,1], [7,7,1,1]], dtype=np.int64))
    assert done.tolist() == [True, False, False, False] and reward[0, 0] == -ENTRY_FEE
    _, reward, done, m = env.step_sparse(np.array([[0]*4, [8,7,0,0], [0,8,7,0], [7,7,0,0]], dtype=np.int64))
    assert done.all() and m["winner"][1:].tolist() == [0, 1, -1]
    assert reward[3, 0] == -ENTRY_FEE and reward[1, 0] == m["value"][1] - 8 - ENTRY_FEE
    assert reward[2, 0] == -ENTRY_FEE


def main(splits, workers=3):
    OUT.mkdir(parents=True, exist_ok=True)
    native()
    edge_cases()
    all_seeds = np.concatenate([manifest(s, g) for s in SIZES for g in groups(s)])
    assert len(np.unique(all_seeds)) == all_seeds.size
    explored = set()
    for seed in (73100, 73101, 73102):
        rng = Random(seed)
        explored.update(rng.getrandbits(64) for _ in range(4000))
    assert explored.isdisjoint(all_seeds[:, 0].tolist())
    with ProcessPoolExecutor(workers) as pool:
        for split in splits:
            for g, group in enumerate(groups(split)):
                start = time.monotonic()
                seeds = manifest(split, group)
                jobs = [(group, seeds[i:i+BATCH], i) for i in range(0, len(seeds), BATCH)]
                parts = list(pool.map(chunk, jobs))
                ties = sum(int(p.pop("ties")) for p in parts)
                data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
                if split == "pilot":
                    cases = np.flatnonzero(data["amounts"][:, 0])
                    sample = np.random.default_rng(589 + g).choice(cases, [167, 167, 166][g], replace=False)
                    verify(group, data, np.repeat(sample, 8), np.tile(np.arange(8), len(sample)))
                np.savez_compressed(OUT / f"{split}_{group}.npz", **data, ties=ties)
                print(split, group, len(seeds), "reached", data["reached"].sum(),
                      "ties", ties, "seconds", round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["pilot", "train", "val"])
