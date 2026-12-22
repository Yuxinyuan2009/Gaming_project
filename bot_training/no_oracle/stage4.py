"""Shared stage-four checkpoint loading, evaluations and reporting helpers."""
from functools import lru_cache
import json
from pathlib import Path
from random import Random

import numpy as np
import torch

import stage2
from model import Model
from train import ROOT

OUT = ROOT / "runs" / "stage4"
LEARNERS = (6121801, 6121802, 6121803)
SPARRING = 6121821
DEVELOPMENT = (6121841, 6121842)
REVIEW = (6121861, 6121862)
BASE_SEEDS = (*LEARNERS, SPARRING, *DEVELOPMENT, *REVIEW)
MILESTONES = (50176, 163840, 245760, 327680)
BASELINE_GAMES = 327680
CONTINUATION_GAMES = 163840
FINAL_GAMES = 491520
MODES = ("sample", "median")
WEIGHTS = ("A0", "A1", "B")
ENTRY_FEE = 20000
MAXIMUM = 10 ** 9

SPLITS = dict(dev=70, review=80, test=90, novel=95)
GROUPS = dict(main=("hand", "mixed", "trained"), novel=("linear",))
EXTERNAL_LINEUPS = {
    "hand": ("estimate", "estimate", "fixed"),
    "mixed": ("estimate", "learned-100k-value", "learned-100k"),
    "trained": ("learned-100k", "learned-100k", "learned-100k"),
    "linear": ("linear", "learned-100k", "learned-100k"),
}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def scene_seeds(split, group, count):
    source = Random(2026121801 + 1000 * SPLITS[split] + group)
    return np.array([[source.getrandbits(64) for _ in range(3)] for _ in range(count)],
                    dtype=np.uint64)


def agent_name(seed, weight):
    if weight == "A0":
        return f"C-{seed}-{BASELINE_GAMES}"
    if weight == "A1":
        return f"C-{seed}-a1"
    if weight == "B":
        return f"C-{seed}-b"
    if weight == "Beq":
        return f"C-{seed}-b-equalcpu"
    raise ValueError(weight)


def combo_name(weight, mode):
    return f"{weight}:{mode}"


@lru_cache(maxsize=None)
def load_agent(agent):
    path = OUT / f"{agent}.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    result = Model(checkpoint["variant"], checkpoint["components"], checkpoint["auxiliary"])
    result.load_state_dict(checkpoint["model"])
    return result.eval().requires_grad_(False)


def install_loader():
    # stage2.play resolves model(agent) from its module namespace.
    stage2.model = load_agent


def init_worker():
    torch.set_num_threads(1)
    install_loader()


def internal_lineup(phase, group, game_index):
    x, y = DEVELOPMENT if phase == "dev" else REVIEW
    xm, xh = f"C-{x}-327680", f"C-{x}-163840"
    ym, yh = f"C-{y}-327680", f"C-{y}-163840"
    if group == 0:
        return (xm, xm, xm)
    if group == 1:
        return (ym, ym, ym)
    if group == 2:
        position = game_index % 3
        lineup = [xm, xm, xm]
        lineup[position] = yh
        return tuple(lineup)
    if group == 3:
        position = game_index % 3
        lineup = [ym, ym, ym]
        lineup[position] = xh
        return tuple(lineup)
    raise ValueError(group)


def lineups_for(spec, offset, count):
    if spec["kind"] == "internal":
        return [internal_lineup(spec["phase"], spec["group"], offset + i) for i in range(count)]
    if spec["kind"] == "external":
        lineup = tuple(spec["lineup"])
        return [lineup] * count
    raise ValueError(spec)


def run_chunk(task):
    scene, seats, spec, offset, requests = task
    install_loader()
    lineups = lineups_for(spec, offset, len(scene))
    results = []
    for agent, config in requests:
        net, _, _, _, detail = stage2.play(
            scene, seats, lineups, agent, config or {}, diagnostic=True)
        results.append(np.column_stack((net, detail)).astype(np.int64))
    return results


def evaluate_spec(pool, split, group, scenes, spec, requests, chunk=128):
    base = scene_seeds(split, group, scenes)
    games = np.repeat(base, 4, axis=0)
    seats = np.arange(len(games), dtype=np.int64) % 4
    tasks = []
    for offset in range(0, len(games), chunk):
        tasks.append((games[offset:offset + chunk], seats[offset:offset + chunk],
                      spec, offset, requests))
    pieces = list(pool.map(run_chunk, tasks, chunksize=1))
    return [np.concatenate([piece[k] for piece in pieces], axis=0)
            for k in range(len(requests))]


def game_arrays(columns):
    columns = np.asarray(columns, dtype=np.int64)
    net = columns[:, 0]
    won = columns[:, 1].astype(bool)
    overpaid = columns[:, 2].astype(bool)
    fees = columns[:, 3]
    final_round = columns[:, 4]
    bids = columns[:, 5:11]
    role = columns[:, 11]
    trade = columns[:, 12]
    reward = net + ENTRY_FEE + fees - trade
    return dict(net=net, won=won, overpaid=overpaid, fees=fees, final_round=final_round,
                bids=bids, role=role, trade=trade, reward=reward)


def summary_metrics(columns):
    a = game_arrays(columns)
    n = len(a["net"])
    net, fees, trade, reward = a["net"], a["fees"], a["trade"], a["reward"]
    won, overpaid, final_round, bids = a["won"], a["overpaid"], a["final_round"], a["bids"]
    accounting_error = int(np.abs(net - (trade + reward - ENTRY_FEE - fees)).max()) if n else 0
    result = dict(
        games=int(n),
        net=float(net.sum() / n),
        win_rate=float(won.mean()),
        overpaid_given_win=float(overpaid.sum() / won.sum()) if won.any() else None,
        fees=float(fees.sum() / n),
        trade_contribution=float(trade.sum() / n),
        reward_contribution=float(reward.sum() / n),
        entry_fee=ENTRY_FEE,
        accounting_error=accounting_error,
        min_reward=int(reward.min()) if n else 0,
        final_round=float(final_round.mean()),
        final_round_counts={str(r): int((final_round == r).sum()) for r in range(1, 7)},
        bids={},
        by_round={},
        worst1pct={},
    )
    for r in range(1, 7):
        reached = bids[:, r - 1] >= 0
        values = bids[reached, r - 1]
        if r <= 5:
            minimum = np.ones(len(values), dtype=np.int64)
        else:
            minimum = bids[reached, 4]
        passed = int((values == 0).sum())
        lowest = int((values == minimum).sum()) if len(values) else 0
        active = (values > minimum) if len(values) else np.zeros(0, dtype=bool)
        active_values = values[active]
        result["bids"][str(r)] = dict(
            reach_rate=float(reached.mean()),
            reached=int(reached.sum()),
            pass_rate_all=float(passed / n),
            minimum_rate_all=float(lowest / n),
            active_rate_all=float(active.sum() / n),
            pass_rate_reached=float(passed / len(values)) if len(values) else None,
            minimum_rate_reached=float(lowest / len(values)) if len(values) else None,
            active_rate_reached=float(active.sum() / len(values)) if len(values) else None,
            active_count=int(active.sum()),
            quantiles=np.quantile(active_values, [.1, .5, .9]).tolist() if len(active_values) else None,
        )
    for label, low, high in (("early", 1, 3), ("four", 4, 4), ("late", 5, 6)):
        mask = (final_round >= low) & (final_round <= high)
        result["by_round"][label] = dict(
            games=int(mask.sum()),
            share=float(mask.mean()),
            net_contribution=float(net[mask].sum() / n),
            trade_contribution=float(trade[mask].sum() / n),
            reward_contribution=float(reward[mask].sum() / n),
            fees_contribution=float(fees[mask].sum() / n),
            conditional_net=float(net[mask].mean()) if mask.any() else None,
        )
    k = max(1, int(np.ceil(.01 * n)))
    order = np.argsort(net, kind="stable")[:k]
    result["worst1pct"] = dict(
        games=int(k),
        contribution_to_mean=float(net[order].sum() / n),
        conditional_mean=float(net[order].mean()),
        cutoff=int(net[order[-1]]),
    )
    return result


def scene_net(columns, n_scenes):
    net = np.asarray(columns)[:, 0].reshape(n_scenes, 4)
    return net.mean(1)


def bootstrap_scene_means(scene_means, seed=2026121801, n_boot=5000):
    """Stratified bootstrap over scenes, synchronized across seeds and strategies.

    scene_means: list per stratum of arrays shaped (n_scenes, n_seeds, n_strategies).
    Returns boot shaped (n_boot, n_seeds + 1, n_strategies); last seed axis is the mean.
    """
    rng = np.random.default_rng(seed)
    n_seeds, n_strategies = scene_means[0].shape[1:]
    boot = np.zeros((n_boot, n_seeds + 1, n_strategies))
    for b in range(n_boot):
        total = np.zeros((n_seeds, n_strategies))
        for arr in scene_means:
            index = rng.integers(len(arr), size=len(arr))
            total += arr[index].mean(0)
        total /= len(scene_means)
        boot[b, :n_seeds] = total
        boot[b, n_seeds] = total.mean(0)
    return boot


def interval(values, alpha=.05):
    return [float(x) for x in np.quantile(values, [alpha / 2, 1 - alpha / 2])]


def compare_from_scene_means(scene_means, treatment_index, baseline_index, seed=2026121801,
                             n_boot=5000):
    boot = bootstrap_scene_means(scene_means, seed, n_boot)
    point = np.mean([arr.mean(0) for arr in scene_means], axis=0)
    diff_seed = boot[:, :, treatment_index] - boot[:, :, baseline_index]
    diff_pooled = diff_seed[:, -1]
    return dict(
        seeds={str(LEARNERS[i]): dict(gain=float(point[i, treatment_index] - point[i, baseline_index]),
                                      ci95=interval(diff_seed[:, i]))
               for i in range(point.shape[0])},
        pooled=dict(gain=float(point[:, treatment_index].mean() - point[:, baseline_index].mean()),
                    ci95=interval(diff_pooled)),
    )


def summarize_columns_bundle(columns, n_scenes):
    return summary_metrics(columns)
