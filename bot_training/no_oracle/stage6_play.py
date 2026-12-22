"""Stage-six finite-batch play for frozen stage-five policies with one round-four bid change.

- Every seat controlled by a C checkpoint draws from the scene/seat/step-indexed uniform stream
  (stage2.uniforms) and uses the median or sampling inference mode fixed by its token.
- The experiment seat runs the frozen stage-five enhanced policy B: A1 median inference plus the
  round-five paid-instrument skip. At the round-four bid decision (step 7) its proposed bid b may
  be changed once: raise = min(M, floor(11b/10)+1) or lower = max(m, ceil(10b/11)).
- No hidden value, opponent dark bid or future outcome enters any decision. Settlement columns
  (including the new tool_choices) are only recorded after the engine settles the room.
"""
import numpy as np
import torch

from model import Model
from stage2 import uniforms
from stage5 import external_actions
from stage6 import MAX_BID, lineups_for, load_agent, parse_agent
from stage6_features import conditional_choice, gain_features, raw_from_view, raise_lower
from train import observe, subset, update_memory
from auction_engine import AuctionEnvironment

R4_STEP = 7
R5_INSTRUMENT_STEP = 8
EXTRA_COLUMNS = ("r4_reached", "r4_active", "r4_bid", "r4_high", "r4_action", "r5_reached",
                 "r5_proposed_paid", "r5_skipped", "r5_final_fee", "tool_choices", "tool_mismatch",
                 "price", "r4_min")
EXTRA_INDEX = {name: i for i, name in enumerate(EXTRA_COLUMNS)}
KINDS = ("B", "raise", "lower", "raise_all", "lower_all", "P", "exit")


class Target:
    """Experiment-seat policy description for one version and one weight."""

    def __init__(self, kind, base=None, q=None, folds=None):
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        self.base = base
        self.q = q
        self.folds = folds


def encode(action, step):
    """Previous-action memory encoding written after a decision (model.py convention)."""
    return action / 8 if step % 2 == 0 and step < 10 else np.log1p(action / 1e6)


def layout(seats, lineups):
    assignments = {}
    for i, (seat, rivals) in enumerate(zip(seats, lineups, strict=True)):
        names = list(rivals)
        names.insert(int(seat), "target")
        for j, code in enumerate(names):
            assignments.setdefault(code, []).append(4 * i + j)
    return {k: np.array(v) for k, v in assignments.items()}


def modify_r4(sub, target):
    """Return the bid after the round-four rule and the action code (0 keep, 1 raise, 2 lower)."""
    b, m = sub["b"], sub["m"]
    raise_bid, lower_bid = raise_lower(b, m)
    new = b.copy()
    code = np.zeros(len(b), np.int64)
    kind = target.kind
    if kind == "B":
        return new, code
    if kind in ("raise", "lower"):
        high = b >= target.q
        if kind == "raise":
            ok = high & (raise_bid != b)
            new[ok] = raise_bid[ok]
            code[ok] = 1
        else:
            ok = high & (lower_bid != b)
            new[ok] = lower_bid[ok]
            code[ok] = 2
        return new, code
    if kind in ("raise_all", "lower_all"):
        if kind == "raise_all":
            ok = raise_bid != b
            new[ok] = raise_bid[ok]
            code[ok] = 1
        else:
            ok = lower_bid != b
            new[ok] = lower_bid[ok]
            code[ok] = 2
        return new, code
    if kind == "P":
        idx = np.flatnonzero(b >= target.q)
        if len(idx):
            sub_i = {k: v[idx] for k, v in sub.items()}
            x = gain_features(sub_i, target.q)
            choice, rb, lb = conditional_choice(target.folds, x, b[idx], m[idx])
            new[idx] = np.where(choice == 1, rb, np.where(choice == 2, lb, b[idx]))
            code[idx] = choice
        return new, code
    raise ValueError(kind)


@torch.inference_mode()
def decide(obs, memory, scene, step, assigned, target, linear):
    """All live seats act for one engine step. Returns actions, updated memory and target info."""
    size = obs["dense"].shape[0]
    active_mask = obs["dense"][:, :, 0].astype(bool).ravel()
    actions = np.zeros(size * 4, np.int64)
    info = {}
    for name, ids in assigned.items():
        active = ids[active_mask[ids]]
        if not len(active):
            continue
        rows, cols = divmod(active, 4)
        if name == "target":
            if target.kind == "exit":
                continue
            view = observe(obs, active)
            draw = uniforms(scene[rows, 2], cols, step)
            action, state, *_ = load_agent(target.base)(
                view, subset(memory, active), uniforms=torch.from_numpy(draw), inference="median",
                describe=True)
            proposed = action.numpy().copy()
            chosen = proposed.copy()
            if step == R4_STEP:
                raw_all = raw_from_view(view, proposed)
                m = raw_all["m"]
                active_bid = proposed > m
                code = np.full(len(rows), -1, np.int64)
                code[active_bid] = 0
                if active_bid.any() and target.kind != "B":
                    idx = np.flatnonzero(active_bid)
                    sub = {k: v[idx] for k, v in raw_all.items()}
                    new, cc = modify_r4(sub, target)
                    chosen[idx] = new
                    code[idx] = cc
                info["r4"] = dict(rows=rows, cols=cols, b=proposed, m=m, active_bid=active_bid, code=code,
                                  raw_active={k: v[active_bid] for k, v in raw_all.items()})
            elif step == R5_INSTRUMENT_STEP:
                d = view["dense"].numpy()
                fees = d[:, 31:39]
                slot = proposed
                fee = np.where(slot > 0, fees[np.arange(len(rows)), np.maximum(slot - 1, 0)], 0)
                proposed_paid = (slot > 0) & (fee > 0)
                final = np.where(proposed_paid, 0, slot)
                info["r5"] = dict(rows=rows, cols=cols, proposed_paid=proposed_paid, skipped=proposed_paid,
                                  final_fee=np.where(proposed_paid, 0, fee), slot=slot)
                chosen = final
            state[2][:, 0] = torch.as_tensor(encode(chosen, step), dtype=torch.float32)
            actions[active] = chosen
            memory = update_memory(memory, torch.from_numpy(active), state)
        else:
            spec = parse_agent(name)
            if spec[0] == "ckpt":
                view = observe(obs, active)
                draw = uniforms(scene[rows, 2], cols, step)
                action, state, *_ = load_agent(spec[1])(
                    view, subset(memory, active), uniforms=torch.from_numpy(draw), inference=spec[2],
                    describe=True)
                actions[active] = action.numpy()
                memory = update_memory(memory, torch.from_numpy(active), state)
            else:
                actions[active] = external_actions(obs, active, name, rows, cols, scene, step, linear)
    return actions.reshape(size, 4), memory, info


@torch.inference_mode()
def continue_branch(env, memory, parent_actions, scene, step, rooms, seats_room, replacement, target,
                    lineups_room):
    """Fork the live rooms, replace one seat's step action and play the copy to settlement."""
    count = len(rooms)
    branch = env.fork(rooms.tolist())
    piece = (rooms[:, None] * 4 + np.arange(4)).ravel()
    cloned = tuple(m[piece].clone() for m in memory)
    positions = torch.arange(count) * 4 + torch.from_numpy(np.asarray(seats_room, dtype=np.int64))
    cloned[2][positions, 0] = torch.as_tensor(encode(replacement, step), dtype=torch.float32)
    assigned = layout(seats_room, lineups_room)
    first = parent_actions[rooms].copy()
    first[np.arange(count), seats_room] = replacement
    obs, reward, done, _ = branch.step_sparse(first)
    net = np.zeros(count, np.int64)
    ended = done.copy()
    net[ended] = reward[ended, np.asarray(seats_room)[ended]]
    linear = np.zeros(count, bool)
    for following in range(step + 1, 11):
        if ended.all():
            break
        acts, cloned, _ = decide(obs, cloned, scene[rooms], following, assigned, target, linear)
        obs, reward, done, _ = branch.step_sparse(acts)
        fresh = done & ~ended
        net[fresh] = reward[fresh, np.asarray(seats_room)[fresh]]
        ended |= done
    assert ended.all(), "copied rooms must settle within the remaining steps"
    return net


@torch.inference_mode()
def play(scene, seats, lineups, target, forks=False):
    """Play one finite batch; return per-game net, details (12 cols), extras (13 cols) and fit data."""
    n = len(seats)
    seats = np.asarray(seats, dtype=np.int64)
    env = AuctionEnvironment(n)
    obs = env.reset_sparse(seed_pairs=scene[:, :2].tolist())
    memory = Model.memory(n * 4)
    assigned = layout(seats, lineups)
    linear = np.zeros(n, bool)
    net = np.zeros(n, np.int64)
    ended = np.zeros(n, bool)
    details = np.zeros((n, 12), np.int64)
    details[:, 4:10] = -1
    details[:, 10] = obs["dense"][np.arange(n), seats, 4]
    own = np.arange(n) * 4 + seats
    tool_expected = np.zeros((n, 5), np.int64)
    tool_choices = np.zeros(n, np.int64)
    extra = np.full((n, len(EXTRA_COLUMNS)), -1, np.int64)
    extra[:, EXTRA_INDEX["r4_reached"]] = 0
    extra[:, EXTRA_INDEX["r4_active"]] = 0
    extra[:, EXTRA_INDEX["r4_high"]] = 0
    extra[:, EXTRA_INDEX["r4_action"]] = -1
    extra[:, EXTRA_INDEX["r5_reached"]] = 0
    extra[:, EXTRA_INDEX["r5_proposed_paid"]] = 0
    extra[:, EXTRA_INDEX["r5_skipped"]] = 0
    extra[:, EXTRA_INDEX["r5_final_fee"]] = -1
    extra[:, EXTRA_INDEX["tool_mismatch"]] = 1
    fit = None
    if forks:
        fit = dict(rows=np.full(n, -1, np.int64), raw_active=None, gplus=np.full(n, -1, np.int64),
                   gminus=np.full(n, -1, np.int64), raise_valid=np.zeros(n, bool),
                   lower_valid=np.zeros(n, bool), net0=np.full(n, -1, np.int64))
    steps = 0
    for step in range(11):
        if ended.all():
            break
        steps += 1
        active_mask = obs["dense"][:, :, 0].astype(bool).ravel()
        actions, memory, info = decide(obs, memory, scene, step, assigned, target, linear)
        if step % 2 == 0 and step < 10:
            active_t = active_mask[own]
            tool_expected[active_t, step // 2] = actions.ravel()[own[active_t]] + 1
        if step == R4_STEP and "r4" in info:
            r4 = info["r4"]
            rows = r4["rows"]
            active_bid = r4["active_bid"]
            extra[rows, EXTRA_INDEX["r4_reached"]] = 1
            extra[rows, EXTRA_INDEX["r4_bid"]] = r4["b"]
            extra[rows, EXTRA_INDEX["r4_min"]] = r4["m"]
            extra[rows, EXTRA_INDEX["r4_active"]] = active_bid.astype(np.int64)
            extra[rows, EXTRA_INDEX["r4_action"]] = r4["code"]
            if target.q is not None:
                extra[rows, EXTRA_INDEX["r4_high"]] = (active_bid & (r4["b"] >= target.q)).astype(np.int64)
            if forks:
                sub = r4["raw_active"]
                rows_a = rows[active_bid]
                cols_a = r4["cols"][active_bid]
                raise_bid, lower_bid = raise_lower(sub["b"], sub["m"])
                raise_valid = raise_bid != sub["b"]
                lower_valid = lower_bid != sub["b"]
                fit["rows"][rows_a] = rows_a
                fit["raw_active"] = sub
                for i, room in enumerate(rows_a):
                    if raise_valid[i]:
                        fit["raise_valid"][room] = True
                    if lower_valid[i]:
                        fit["lower_valid"][room] = True
                for valid, bid, dest in ((raise_valid, raise_bid, "gplus"), (lower_valid, lower_bid, "gminus")):
                    if valid.any():
                        rooms = rows_a[valid]
                        cols = cols_a[valid]
                        g = continue_branch(env, memory, actions, scene, step, rooms, cols, bid[valid],
                                            Target("B", target.base), [lineups[r] for r in rooms])
                        fit[dest][rooms] = g
        if step == R5_INSTRUMENT_STEP and "r5" in info:
            r5 = info["r5"]
            rows = r5["rows"]
            extra[rows, EXTRA_INDEX["r5_reached"]] = 1
            extra[rows, EXTRA_INDEX["r5_proposed_paid"]] = r5["proposed_paid"].astype(np.int64)
            extra[rows, EXTRA_INDEX["r5_skipped"]] = r5["skipped"].astype(np.int64)
            extra[rows, EXTRA_INDEX["r5_final_fee"]] = r5["final_fee"]
        if step in (1, 3, 5, 7, 9, 10):
            bids = actions[np.arange(n), seats]
            alive = active_mask[own]
            details[:, 4 + (step // 2 if step < 10 else 5)] = np.where(alive, bids, -1)
        obs, reward, done, metrics = env.step_sparse(actions)
        fresh = np.flatnonzero(done & ~ended)
        if len(fresh):
            net[fresh] = reward[fresh, seats[fresh]]
            won = metrics["winner"][fresh] == seats[fresh]
            details[fresh, :4] = np.column_stack((
                won, won & (metrics["price"][fresh] > metrics["value"][fresh]),
                metrics["fees"][fresh, seats[fresh]], metrics["rounds"][fresh]))
            details[fresh, 11] = np.where(won, metrics["value"][fresh] - metrics["price"][fresh], 0)
            tc = metrics["tool_choices"][fresh, seats[fresh]]
            tool_choices[fresh] = tc
            expected = tool_expected[fresh]
            mismatch = np.zeros(len(fresh), bool)
            for r in range(5):
                mismatch |= ((tc >> (4 * r)) & 15) != expected[:, r]
            extra[fresh, EXTRA_INDEX["tool_choices"]] = tc
            extra[fresh, EXTRA_INDEX["tool_mismatch"]] = mismatch.astype(np.int64)
            extra[fresh, EXTRA_INDEX["price"]] = metrics["price"][fresh]
        ended |= done
    assert ended.all(), "all rooms must settle"
    result = dict(net=net, details=details, extras=extra, steps=steps,
                  target_instrument_actions=tool_expected)
    if forks:
        fit["net0"] = np.where(fit["rows"] >= 0, result["net"], -1)
        result["fit"] = fit
    return result


# ------------------------------------------------------------------ batch execution helpers

def execute_chunk(task):
    """Worker entry: (scene, seats, spec, offset, target, forks) -> per-game records."""
    scene, seats, spec, offset, target, forks = task
    lineups = lineups_for(spec, offset, len(scene))
    return play(scene, seats, lineups, target, forks=forks)
