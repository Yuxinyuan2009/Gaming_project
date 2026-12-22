"""Finite-batch play used by every stage-five evaluation, with room copies for paired interventions.

Reproduces stage2.play (same seat layout, same scene-indexed random stream, same diagnostic
columns) and adds what the stage-five plan needs: live single-action interventions on the
experiment seat, and fork-based counterfactual branches that never touch the parent game.
"""
import numpy as np
import torch

import stage2
from model import Model
from stage2 import uniforms
from stage5 import external_actions, load_agent
from train import observe, subset, update_memory
from auction_engine import AuctionEnvironment

INTERVENTION_STEPS = {f"I{k}": 2 * (k - 1) for k in range(1, 6)}
INTERVENTION_STEPS["P3"] = 5
TABLE = ("I1", "I2", "I3", "I4", "I5", "P3")


def encode(action, step):
    """The seat's previous-action memory written after a decision (stage2.play convention)."""
    return action / 8 if step % 2 == 0 and step < 10 else np.log1p(action / 1e6)


def layout(seats, lineups):
    assignments = {}
    for i, (seat, rivals) in enumerate(zip(seats, lineups, strict=True)):
        names = list(rivals)
        names.insert(int(seat), "target")
        for j, code in enumerate(names):
            assignments.setdefault(code, []).append(4 * i + j)
    return {k: np.array(v) for k, v in assignments.items()}


@torch.no_grad()
def decide(obs, memory, scene, step, assigned, agent, config, linear, hook=None):
    """All live seats act. The hook may rewrite the experiment seat's chosen actions in place."""
    size = obs["dense"].shape[0]
    active_mask = obs["dense"][:, :, 0].astype(bool).ravel()
    actions = np.zeros(size * 4, np.int64)
    target = None
    for name, ids in assigned.items():
        active = ids[active_mask[ids]]
        if not len(active):
            continue
        rows, cols = divmod(active, 4)
        key = agent if name == "target" else name
        if key == "exit":
            continue
        if not key.startswith(("C-", "E-")):
            actions[active] = external_actions(obs, active, key, rows, cols, scene, step, linear)
            continue
        view = observe(obs, active)
        draw = uniforms(scene[rows, 2], cols, step)
        inference = config.get("inference", "sample") if name == "target" else "sample"
        action, state, *_ = load_agent(key)(view, subset(memory, active), uniforms=torch.from_numpy(draw),
                                            inference=inference, describe=True)
        chosen = action.numpy().copy()
        if name == "target":
            target = dict(step=step, rows=rows, cols=cols, view=view, state=state, chosen=chosen)
            if hook is not None:
                hook(target)
            chosen = target["chosen"]
            state[2][:, 0] = torch.as_tensor(encode(chosen, step), dtype=torch.float32)
        actions[active] = chosen
        memory = update_memory(memory, torch.from_numpy(active), state)
    return actions.reshape(size, 4), memory, target, active_mask


def trigger(info, kind):
    """Positions (within the active experiment seats) where the original policy is about to take
    the action the intervention replaces, plus the replacement for every active seat."""
    step, chosen, view = info["step"], info["chosen"], info["view"]
    if kind in INTERVENTION_STEPS and step == INTERVENTION_STEPS[kind] and step % 2 == 0 and step < 10:
        fees = view["dense"][:, 31:39].numpy()
        slot = chosen
        fee = np.where(slot > 0, fees[np.arange(len(slot)), np.maximum(slot - 1, 0)], 0)
        return np.flatnonzero((slot > 0) & (fee > 0)), np.zeros(len(slot), np.int64)
    if kind == "P3" and step == 5:
        minimum = view["minimum"].numpy()
        return np.flatnonzero(chosen > minimum), minimum
    return np.zeros(0, np.int64), np.zeros(len(chosen), np.int64)


def money(value):
    return np.log1p(np.maximum(value, 0) / 1e6)


def features(kind, info, index):
    """Own-seat inputs at the decision. No post-purchase reading and no undisclosed action.

    index: positions within the active experiment seats. Returns the matrix and its binary mask.
    """
    dense = info["view"]["dense"].numpy()[index]
    state = info["state"][0].numpy()[index]
    turn = dense[:, 2].astype(int)
    history = info["view"]["bids"].numpy()[index]
    players = info["view"]["players"].numpy()[index]
    rows_at = np.arange(len(index))
    if turn.min() >= 2:
        high = history[rows_at, turn - 2, 1:].max(1)
    else:
        high = np.zeros(len(index), np.int64)
    common = np.column_stack((state, dense[:, 6], dense[:, 59], money(dense[:, 67]), dense[:, 60:66],
                              players[:, :, 1].sum(1), money(high), high == 0))
    binary = np.zeros(common.shape[1], bool)
    binary[-1] = True
    if kind != "P3":
        slot = info["chosen"][index]
        fee = dense[:, 31:39][rows_at, np.maximum(slot - 1, 0)]
        used = info["view"]["used"].numpy()[index]
        extra = np.column_stack((slot / 8, money(fee), dense[:, 5] / 12, used))
        extra_binary = np.ones(extra.shape[1], bool)
        extra_binary[:3] = False
    else:
        chosen = info["chosen"][index]
        minimum = info["view"]["minimum"].numpy()[index]
        extra = np.column_stack((money(chosen), money(minimum), (chosen - high) / 1e6))
        extra_binary = np.zeros(extra.shape[1], bool)
    return np.column_stack((common, extra)), np.concatenate((binary, extra_binary))


def predict(model, x):
    """Ridge gain model: standardized continuous columns, raw binary columns, unpenalized intercept."""
    z = (x - model["mean"]) / model["scale"]
    z = np.where(model["binary"], x, z)
    return z @ model["weight"] + model["intercept"]


def binary_mask(kind):
    """Which feature columns are indicators and stay unstandardized."""
    probe = dict(step=0 if kind != "P3" else 5, chosen=np.zeros(1, np.int64), state=(torch.zeros(1, 64),),
                 view=dict(dense=torch.zeros(1, 100), bids=torch.zeros(1, 5, 4, dtype=torch.int64),
                           players=torch.zeros(1, 3, 2, dtype=torch.int64),
                           minimum=torch.ones(1, 1, dtype=torch.int64), used=torch.zeros(1, 8, dtype=torch.int64)))
    return features(kind, probe, np.zeros(1, np.int64))[1]


def intervene(info, intervention, record=None):
    """Rewrite the experiment seat's chosen actions in place under one intervention, once per game."""
    index, replacement = trigger(info, intervention["kind"])
    if not len(index):
        return
    if intervention.get("mode", "always") == "always":
        take = np.ones(len(index), bool)
    else:
        x, _ = features(intervention["kind"], info, index)
        take = predict(intervention["model"], x) > 0
    pick = index[take]
    info["chosen"][pick] = replacement[pick]
    if record is not None:
        record["replaced"][info["rows"][pick]] = True


def continue_branch(env, memory, actions, scene, step, rooms, seats, replacement, agent, config, lineups):
    """Copy the live rooms, replace one seat's action and play both paths to the end."""
    count = len(rooms)
    branch = env.fork(rooms.tolist())
    piece = (np.asarray(rooms)[:, None] * 4 + np.arange(4)).ravel()
    cloned = tuple(m[piece].clone() for m in memory)
    positions = torch.arange(count) * 4 + torch.from_numpy(np.asarray(seats).astype(np.int64))
    cloned[2][positions, 0] = torch.as_tensor(encode(replacement, step), dtype=torch.float32)
    assigned = layout(seats, lineups)
    linear = np.zeros(count, bool)
    first = actions[rooms].copy()
    first[np.arange(count), seats] = replacement
    net = np.zeros((count, 4), np.int64)
    ended = np.zeros(count, bool)
    obs, reward, done, _ = branch.step_sparse(first)
    fresh = done & ~ended
    net[fresh] = reward[fresh]
    ended |= done
    for following in range(step + 1, 11):
        if ended.all():
            break
        acts, cloned, _, _ = decide(obs, cloned, scene[rooms], following, assigned, agent, config, linear)
        obs, reward, done, _ = branch.step_sparse(acts)
        fresh = done & ~ended
        net[fresh] = reward[fresh]
        ended |= done
    assert ended.all(), "copied rooms must settle within the remaining steps"
    return net[np.arange(count), seats]


@torch.inference_mode()
def play(scene, seats, lineups, agent, config, intervention=None, forks=()):
    """One finite batch on the experiment seat against per-game lineups.

    intervention: dict(kind=..., mode="always"|"regression", model=ridge or None) applied live,
        at most once per game. forks: intervention kinds whose counterfactual return is recorded
        from a room copy for every triggered game.
    Returns net (n,), details (n, 12) as in stage2.play, and per-kind branch records.
    """
    n = len(seats)
    seats = np.asarray(seats)
    env = AuctionEnvironment(n)
    obs = env.reset_sparse(seed_pairs=scene[:, :2].tolist())
    assigned = layout(seats, lineups)
    memory = Model.memory(n * 4)
    net = np.zeros(n, np.int64)
    ended = np.zeros(n, bool)
    details = np.zeros((n, 12), np.int64)
    details[:, 4:10] = -1
    details[:, 10] = obs["dense"][np.arange(n), seats, 4]
    linear = np.zeros(n, bool)
    kinds = (*forks, *([intervention["kind"]] if intervention else []))
    branch = {kind: dict(triggered=np.zeros(n, bool), replaced=np.zeros(n, bool), net1=np.zeros(n, np.int64),
                         replacement=np.zeros(n, np.int64), features=np.zeros((n, binary_mask(kind).shape[0])))
              for kind in kinds}
    pending = []

    def hook(info):
        for kind in forks:
            index, replacement = trigger(info, kind)
            if not len(index):
                continue
            rows = info["rows"][index]
            x, _ = features(kind, info, index)
            pending.append((kind, rows, replacement[index], x))
            branch[kind]["triggered"][rows] = True
            branch[kind]["replacement"][rows] = replacement[index]
            branch[kind]["features"][rows] = x
        if intervention is not None:
            kind = intervention["kind"]
            if kind in forks:
                intervene(info, intervention, branch[kind])
            else:
                # Intervention-only runs (no counterfactual copies) still record what was triggered.
                index, replacement = trigger(info, kind)
                if len(index):
                    rows = info["rows"][index]
                    x, _ = features(kind, info, index)
                    branch[kind]["triggered"][rows] = True
                    branch[kind]["replacement"][rows] = replacement[index]
                    branch[kind]["features"][rows] = x
                intervene(info, intervention, branch[kind])

    steps = 0
    for step in range(11):
        if ended.all():
            break
        steps += int((~ended).sum())
        actions, memory, _, active_mask = decide(obs, memory, scene, step, assigned, agent, config, linear, hook)
        for kind, rows, replacement, x in pending:
            rooms = rows
            branch[kind]["net1"][rooms] = continue_branch(
                env, memory, actions, scene, step, rooms, seats[rooms], replacement, agent, config,
                [lineups[r] for r in rooms])
        pending.clear()
        if step in (1, 3, 5, 7, 9, 10):
            bids = actions[np.arange(n), seats]
            alive = active_mask[4 * np.arange(n) + seats]
            details[:, 4 + (step // 2 if step < 10 else 5)] = np.where(alive, bids, -1)
        obs, reward, done, metrics = env.step_sparse(actions)
        fresh = np.flatnonzero(done & ~ended)
        net[fresh] = reward[fresh, seats[fresh]]
        won = metrics["winner"][fresh] == seats[fresh]
        details[fresh, :4] = np.column_stack((won, won & (metrics["price"][fresh] > metrics["value"][fresh]),
                                              metrics["fees"][fresh, seats[fresh]], metrics["rounds"][fresh]))
        details[fresh, 11] = np.where(won, metrics["value"][fresh] - metrics["price"][fresh], 0)
        ended |= done
    assert ended.all()
    return dict(net=net, details=details, steps=steps, branch=branch)
