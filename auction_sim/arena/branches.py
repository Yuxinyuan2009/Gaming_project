"""Counterfactual auction continuations used only for training labels."""

from collections import defaultdict
from random import Random

import numpy as np
import torch

from .policy import seeded
from .runner import _select


def _finish(runtime, env, lineups, positions, memories, rooms, bids, rng):
    """Continue each branch from just after the simultaneous bid decision."""
    branch = env.fork(rooms.tolist())
    obs, net, done, _ = branch.step_arena(bids)
    if done.all():
        return net
    slots = defaultdict(list)
    for index, room in enumerate(rooms):
        for seat, name in enumerate(lineups[room]):
            slots[name].append(4 * index + seat)
    slots = {key: np.asarray(ids) for key, ids in slots.items()}
    state = {}
    while not done.all():
        actions = np.zeros_like(bids)
        active = obs["dense"][:, :, 0].ravel().astype(bool)
        offsets = np.searchsorted(obs["owners"], np.arange(active.size + 1))
        for name, ids in slots.items():
            seats = ids[active[ids]]
            if not len(seats):
                continue
            builtin = runtime.builtins.get(name)
            view = _select(obs, seats, offsets, builtin)
            if builtin:
                actions.ravel()[seats] = builtin.actions(view, seats, rng)
                continue
            # Clone the memory of the correct seat even if a room was forked
            # many times. On subsequent steps indices refer to the fork.
            if name in state:
                previous, memory = state[name]
                lookup = seats
            else:
                rows, memory = memories[name]
                previous = positions[name][rows]
                lookup = rooms[seats // 4] * 4 + seats % 4
            keep = previous.searchsorted(lookup) if memory is not None else None
            _, output = runtime.policies[name].decide(view, memory, keep)
            state[name] = seats, output.get("memory")
            actions.ravel()[seats] = output["action"].cpu().numpy()
        obs, net, done, _ = branch.step_arena(actions)
    return net


def replay(runtime, env, lineups, positions, memories, actions, requests, seed):
    """Vary one bid at a time. No fork can alter the main game or its RNG."""
    targets, prices, layouts = [], [], {}
    for name, (seats, offers) in requests.items():
        if offers.ndim != 2 or len(offers) != len(seats) or offers.shape[1] == 0:
            raise ValueError("每个参与分支训练的席位都需要一组候选报价。")
        amounts = offers.detach().cpu().numpy()
        if amounts.dtype != np.int64:
            raise ValueError("候选报价应为 int64。")
        # Deduplicate clipped bids within each seat. Tie outcomes must also
        # match when a candidate occurs more than once.
        first = (amounts[:, :, None] == amounts[:, None, :]).argmax(2)
        row, col = np.nonzero(first == np.arange(amounts.shape[1]))
        index = np.zeros_like(amounts)
        index[row, col] = np.arange(len(row))
        layouts[name] = np.take_along_axis(index, first, axis=1), len(row)
        targets.append(seats[row])
        prices.append(amounts[row, col])
    targets, prices = np.concatenate(targets), np.concatenate(prices)
    returns = np.empty(len(targets), dtype=np.int64)
    training = [p.model for p in runtime.policies.values() if p.model.training]
    rng = Random(seed)
    with seeded(seed, runtime.device), torch.no_grad():
        try:
            for model in training:
                model.eval()
            for start in range(0, len(targets), 1024):
                part = slice(start, start + 1024)
                rooms, own = divmod(targets[part], 4)
                rows = np.arange(len(rooms))
                bids = actions[rooms]
                bids[rows, own] = prices[part]
                net = _finish(runtime, env, lineups, positions, memories, rooms, bids, rng)
                returns[part] = net[rows, own]
        finally:
            for model in training:
                model.train()
    offset = 0
    labels = {}
    for name, (indices, count) in layouts.items():
        rooms, own = divmod(requests[name][0], 4)
        rivals = actions[rooms[:, None], (own[:, None] + np.arange(1, 4)) % 4]
        labels[name] = (returns[offset + indices], rivals)
        offset += count
    return labels
