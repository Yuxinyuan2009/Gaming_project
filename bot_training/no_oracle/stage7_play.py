"""Stage-seven batch play: frozen first four rounds; round-five instrument and bid experiments.

Kinds (Target.kind):
  B  stage-five enhanced logic: median active bid, sampled instrument/pass branches; in round five
     skip if the proposal is a paid slot (other proposals kept).
  R  remove only the round-five skip (original purchase restored).
  I  use the two frozen instrument trees (class A: paid proposal; class B: proposed skip with an
     unused regular full appraisal tool) to skip or buy; other states follow B.
  Q  B's instrument logic; at the round-five active bid use the frozen bid tree (keep/lower/raise).
  all_lower / all_raise / all_pass  development diagnostics on every round-five active bid.
  exit  first-round exit baseline.

collect=("inst", ...) additionally copies the live rooms at step 8 for class A/B rows and runs
the paired T (buy) and H (same readings/fee/opponent draws, own bid replaced by B's b0) paths.
collect=("q", ...) copies live rooms before step-9 submission and runs lower / raise / pass.
All model random streams come from (scene policy seed, seat, step) only; branches never
change the parent game. Settlement columns (including tool_choices) are recorded after settle.
"""
import numpy as np
import torch

from model import Model
from stage2 import uniforms
from stage5 import external_actions
from stage7 import (MAX_BID, load_agent, parse_agent, regular_appraisal_slot, tool_at)
from stage7_features import common_raw, ifeatures, qfeatures
from train import observe, subset, update_memory
from auction_engine import AuctionEnvironment

R5_INST = 8
R5_BID = 9
R6_STEP = 10

EXTRA_COLUMNS = ("r5_reached", "proposed_slot", "proposed_fee", "class_code", "regular_slot", "t_slot",
                 "t_fee", "step8_action", "r5_bid_reached", "b_active", "b0", "bid_action_code",
                 "final_bid", "r6_reached", "tool_choices", "tool_mismatch", "price", "own4")
EI = {name: i for i, name in enumerate(EXTRA_COLUMNS)}
KINDS = ("B", "R", "I", "Q", "all_lower", "all_raise", "all_pass", "exit")


class Target:
    def __init__(self, kind, base=None, trees=None):
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        self.base = base
        self.trees = trees or {}


def encode(action, step):
    return action / 8 if step % 2 == 0 and step < 10 else np.log1p(action / 1e6)


def layout(seats, lineups):
    assignments = {}
    for i, (seat, rivals) in enumerate(zip(seats, lineups, strict=True)):
        names = list(rivals)
        names.insert(int(seat), "target")
        for j, code in enumerate(names):
            assignments.setdefault(code, []).append(4 * i + j)
    return {k: np.array(v) for k, v in assignments.items()}


def _tree_actions(model, x):
    if model is None or len(x) == 0:
        return np.array([], dtype=object)
    return model.actions(x)


@torch.inference_mode()
def decide(obs, memory, scene, step, assigned, target, linear):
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
            if step == R5_INST:
                d = view["dense"].numpy()
                bids = view["bids"].numpy()
                players = view["players"].numpy()
                fees = d[:, 31:39]
                used = view["used"].numpy()
                n = len(rows)
                ar = np.arange(n)
                slot = proposed
                fee0 = np.where(slot > 0, fees[ar, np.maximum(slot - 1, 0)], 0).astype(np.int64)
                paid = (slot > 0) & (fee0 > 0)
                kit = d[:, 5].astype(np.int64)
                reg_slot = np.zeros(n, np.int64)
                reg_ok = np.zeros(n, bool)
                for k, kk in enumerate(kit.tolist()):
                    rs = regular_appraisal_slot(int(kk))
                    reg_slot[k] = rs
                    if rs > 0:
                        tool = tool_at(int(kk), rs)
                        avail = bool(d[k, 15 + rs - 1])
                        reg_ok[k] = (fees[k, rs - 1] == tool["fee"]) and avail and (not bool(used[k, rs - 1]))
                class_a = paid
                class_b = (slot == 0) & reg_ok
                class_code = np.where(class_a, 1, np.where(class_b, 2, 0)).astype(np.int64)
                t_slot = np.where(class_a, slot, np.where(class_b, reg_slot, 0)).astype(np.int64)
                t_fee = np.where(t_slot > 0, fees[ar, np.maximum(t_slot - 1, 0)], 0).astype(np.int64)
                raw = common_raw(view)
                if target.kind == "R":
                    chosen = proposed.copy()
                elif target.kind == "I":
                    chosen = np.where(class_a, 0, proposed).astype(np.int64)
                    for c, key in ((1, "A"), (2, "B")):
                        idx = np.flatnonzero(class_code == c)
                        if not len(idx) or key not in target.trees:
                            continue
                        sub = {kk: vv[idx] for kk, vv in raw.items()}
                        types = np.zeros(len(idx), np.int64)
                        ns = np.zeros(len(idx), np.int64)
                        for j, i in enumerate(idx):
                            tool = tool_at(int(kit[i]), int(t_slot[i]))
                            if tool is not None:
                                types[j] = tool["kind_id"]
                                ns[j] = tool["n"]
                        x = ifeatures(sub, t_fee[idx], types, ns, used[idx].sum(1))
                        acts = _tree_actions(target.trees[key], x)
                        buy = acts == "buy"
                        chosen[idx] = np.where(buy, t_slot[idx], 0)
                else:
                    chosen = np.where(paid, 0, proposed).astype(np.int64)
                info["inst"] = dict(rows=rows, cols=cols, proposed=proposed.copy(), fee0=fee0, paid=paid,
                                    class_code=class_code, reg_slot=np.where(reg_ok, reg_slot, 0),
                                    t_slot=t_slot, t_fee=t_fee, chosen=chosen.copy(), raw=raw, used=used,
                                    kit=kit, own4=raw["own4"])
            elif step == R5_BID:
                d = view["dense"].numpy()
                minimum = view["minimum"].numpy()
                b0 = proposed
                active_bid = (b0 > minimum) & (b0 > 0)
                low = np.maximum(minimum, (20 * b0 + 20) // 21)
                high = np.minimum(MAX_BID, (21 * b0) // 20)
                code = np.full(len(rows), -1, np.int64)
                raw = common_raw(view)
                if target.kind == "Q":
                    chosen = b0.copy()
                    idx = np.flatnonzero(active_bid)
                    code[idx] = 0
                    if len(idx) and "Q" in target.trees:
                        sub = {kk: vv[idx] for kk, vv in raw.items()}
                        x = qfeatures(sub, b0[idx])
                        acts = _tree_actions(target.trees["Q"], x)
                        for j, i in enumerate(idx):
                            a = acts[j]
                            if a == "lower" and low[i] != b0[i]:
                                chosen[i] = low[i]
                                code[i] = 1
                            elif a == "raise" and high[i] != b0[i]:
                                chosen[i] = high[i]
                                code[i] = 2
                elif target.kind in ("all_lower", "all_raise", "all_pass"):
                    chosen = b0.copy()
                    idx = np.flatnonzero(active_bid)
                    code[idx] = 0
                    for i in idx:
                        if target.kind == "all_lower" and low[i] != b0[i]:
                            chosen[i] = low[i]
                            code[i] = 1
                        elif target.kind == "all_raise" and high[i] != b0[i]:
                            chosen[i] = high[i]
                            code[i] = 2
                        elif target.kind == "all_pass":
                            chosen[i] = 0
                            code[i] = 3
                else:
                    chosen = b0.copy()
                    code[active_bid] = 0
                info["bid"] = dict(rows=rows, cols=cols, proposed=b0.copy(), minimum=minimum, active=active_bid,
                                   low=low, high=high, code=code, chosen=chosen.copy(), raw=raw)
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
def play(scene, seats, lineups, target, collect=()):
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
    extra = np.full((n, len(EXTRA_COLUMNS)), -1, np.int64)
    extra[:, EI["r5_reached"]] = 0
    extra[:, EI["class_code"]] = -1
    extra[:, EI["step8_action"]] = -1
    extra[:, EI["r5_bid_reached"]] = 0
    extra[:, EI["b_active"]] = 0
    extra[:, EI["bid_action_code"]] = -1
    extra[:, EI["final_bid"]] = -1
    extra[:, EI["r6_reached"]] = 0
    extra[:, EI["tool_mismatch"]] = 1
    extra[:, EI["t_slot"]] = 0
    extra[:, EI["t_fee"]] = 0
    extra[:, EI["regular_slot"]] = 0
    extra[:, EI["proposed_fee"]] = 0
    collect = set(collect)
    branches = None
    faces = None
    if collect:
        branches = dict(t_mask=np.zeros(n, bool), gT=np.zeros(n, np.int64), gH=np.zeros(n, np.int64),
                        t_bid=np.zeros(n, np.int64), b0_for_t=np.zeros(n, np.int64),
                        ql_mask=np.zeros(n, bool), gLower=np.zeros(n, np.int64), lower_bid=np.zeros(n, np.int64),
                        qr_mask=np.zeros(n, bool), gRaise=np.zeros(n, np.int64), raise_bid=np.zeros(n, np.int64),
                        qp_mask=np.zeros(n, bool), gPass=np.zeros(n, np.int64))
        faces = dict()
    pending_t = None
    for step in range(11):
        if ended.all():
            break
        active_mask = obs["dense"][:, :, 0].astype(bool).ravel()
        actions, memory, info = decide(obs, memory, scene, step, assigned, target, linear)
        if step % 2 == 0 and step < 10:
            active_t = active_mask[own]
            tool_expected[active_t, step // 2] = actions.ravel()[own[active_t]] + 1
        if step == R5_INST and "inst" in info:
            ins = info["inst"]
            rows = ins["rows"]
            extra[rows, EI["r5_reached"]] = 1
            extra[rows, EI["proposed_slot"]] = ins["proposed"]
            extra[rows, EI["proposed_fee"]] = ins["fee0"]
            extra[rows, EI["class_code"]] = ins["class_code"]
            extra[rows, EI["regular_slot"]] = ins["reg_slot"]
            extra[rows, EI["t_slot"]] = ins["t_slot"]
            extra[rows, EI["t_fee"]] = ins["t_fee"]
            extra[rows, EI["step8_action"]] = ins["chosen"]
            extra[rows, EI["own4"]] = ins["own4"]
            if collect:
                class_code = ins["class_code"]
                for c, key in ((1, "A"), (2, "B")):
                    idx = np.flatnonzero(class_code == c)
                    if not len(idx):
                        faces[key] = dict(rows=np.zeros(0, np.int64), x=np.zeros((0, 28)))
                        continue
                    sub = {kk: vv[idx] for kk, vv in ins["raw"].items()}
                    types = np.zeros(len(idx), np.int64)
                    ns = np.zeros(len(idx), np.int64)
                    for j, i in enumerate(idx):
                        tool = tool_at(int(ins["kit"][i]), int(ins["t_slot"][i]))
                        if tool is not None:
                            types[j] = tool["kind_id"]
                            ns[j] = tool["n"]
                    x = ifeatures(sub, ins["t_fee"][idx], types, ns, ins["used"][idx].sum(1))
                    faces[key] = dict(rows=rows[idx].copy(), x=x)
                if "inst" in collect:
                    mask = (class_code == 1) | (class_code == 2)
                    if mask.any():
                        rooms = rows[mask]
                        cols = ins["cols"][mask]
                        t_slot = ins["t_slot"][mask]
                        t_env = env.fork(rooms.tolist())
                        piece = (rooms[:, None] * 4 + np.arange(4)).ravel()
                        t_mem = tuple(mm[piece].clone() for mm in memory)
                        pos = torch.arange(len(rooms)) * 4 + torch.from_numpy(cols.astype(np.int64))
                        t_mem[2][pos, 0] = torch.as_tensor(t_slot / 8.0, dtype=torch.float32)
                        t_act = actions[rooms].copy()
                        t_act[np.arange(len(rooms)), cols] = t_slot
                        pending_t = dict(env=t_env, rooms=rooms, cols=cols, slots=t_slot, fee=ins["t_fee"][mask],
                                         mem=t_mem, act8=t_act, lineups=[lineups[r] for r in rooms])
        if step == R5_BID:
            if "bid" in info:
                bid = info["bid"]
                rows = bid["rows"]
                extra[rows, EI["r5_bid_reached"]] = 1
                extra[rows, EI["b_active"]] = bid["active"].astype(np.int64)
                extra[rows, EI["b0"]] = bid["proposed"]
                extra[rows, EI["bid_action_code"]] = bid["code"]
                extra[rows, EI["final_bid"]] = bid["chosen"]
                if collect:
                    idx = np.flatnonzero(bid["active"])
                    if len(idx):
                        sub = {kk: vv[idx] for kk, vv in bid["raw"].items()}
                        faces["Q"] = dict(rows=rows[idx].copy(), x=qfeatures(sub, bid["proposed"][idx]))
                    else:
                        faces["Q"] = dict(rows=np.zeros(0, np.int64), x=np.zeros((0, 27)))
            if collect and pending_t is not None:
                b0_all = np.full(n, -1, np.int64)
                if "bid" in info:
                    b0_all[info["bid"]["rows"]] = info["bid"]["proposed"]
                t = pending_t
                rooms, cols, m = t["rooms"], t["cols"], len(t["rooms"])
                t_scene = scene[rooms]
                t_assigned = layout(cols, t["lineups"])
                b_policy = Target("B", base=target.base)
                obs_t, rew_t, done_t, _ = t["env"].step_sparse(t["act8"])
                assert not done_t.any(), "instrument phase cannot settle a room"
                t_actions9, t_mem9, _ = decide(obs_t, t["mem"], t_scene, R5_BID, t_assigned, b_policy,
                                               np.zeros(m, bool))
                t_bid = t_actions9[np.arange(m), cols].copy()
                h_env = t["env"].fork(list(range(m)))
                obs_t2, rew_t2, done_t2, _ = t["env"].step_sparse(t_actions9)
                t_net = np.zeros(m, np.int64)
                t_end = done_t2.copy()
                t_net[t_end] = rew_t2[t_end, cols[t_end]]
                if not t_end.all():
                    t_act10, t_mem10, _ = decide(obs_t2, t_mem9, t_scene, R6_STEP, t_assigned, b_policy,
                                                 np.zeros(m, bool))
                    _, rew_t3, done_t3, _ = t["env"].step_sparse(t_act10)
                    fresh = done_t3 & ~t_end
                    t_net[fresh] = rew_t3[fresh, cols[fresh]]
                    t_end |= done_t3
                assert t_end.all()
                b0 = b0_all[rooms]
                assert (b0 >= 0).all(), "main B game must have a round-five bid for class A/B rooms"
                h_actions9 = t_actions9.copy()
                h_actions9[np.arange(m), cols] = b0
                h_mem9 = tuple(mm.clone() for mm in t_mem9)
                pos = torch.arange(m) * 4 + torch.from_numpy(cols.astype(np.int64))
                h_mem9[2][pos, 0] = torch.as_tensor(encode(b0, R5_BID), dtype=torch.float32)
                obs_h2, rew_h2, done_h2, _ = h_env.step_sparse(h_actions9)
                h_net = np.zeros(m, np.int64)
                h_end = done_h2.copy()
                h_net[h_end] = rew_h2[h_end, cols[h_end]]
                if not h_end.all():
                    h_act10, _, _ = decide(obs_h2, h_mem9, t_scene, R6_STEP, t_assigned, b_policy,
                                           np.zeros(m, bool))
                    _, rew_h3, done_h3, _ = h_env.step_sparse(h_act10)
                    fresh = done_h3 & ~h_end
                    h_net[fresh] = rew_h3[fresh, cols[fresh]]
                    h_end |= done_h3
                assert h_end.all()
                h_net = np.where(b0 == t_bid, t_net, h_net)
                branches["t_mask"][rooms] = True
                branches["gT"][rooms] = t_net
                branches["gH"][rooms] = h_net
                branches["t_bid"][rooms] = t_bid
                branches["b0_for_t"][rooms] = b0
            if collect and "q" in collect and "bid" in info:
                bid = info["bid"]
                rows, cols, active = bid["rows"], bid["cols"], bid["active"]
                sel = np.flatnonzero(active)
                if len(sel):
                    rooms = rows[sel]
                    qcols = cols[sel]
                    b0 = bid["proposed"][sel]
                    low = bid["low"][sel]
                    high = bid["high"][sel]
                    q_mem_parent = memory
                    for key, bidval, mask_key, net_key, bid_key in (
                            ("lower", low, "ql_mask", "gLower", "lower_bid"),
                            ("raise", high, "qr_mask", "gRaise", "raise_bid"),
                            ("pass", np.zeros(len(sel), np.int64), "qp_mask", "gPass", None)):
                        valid = bidval != b0 if key != "pass" else np.ones(len(sel), bool)
                        if key == "raise":
                            valid = valid & (bidval != b0)
                        if not valid.any():
                            continue
                        rooms_v = rooms[valid]
                        cols_v = qcols[valid]
                        b_v = bidval[valid].astype(np.int64)
                        mv = len(rooms_v)
                        q_env = env.fork(rooms_v.tolist())
                        piece = (rooms_v[:, None] * 4 + np.arange(4)).ravel()
                        q_mem = tuple(mm[piece].clone() for mm in q_mem_parent)
                        pos = torch.arange(mv) * 4 + torch.from_numpy(cols_v.astype(np.int64))
                        q_mem[2][pos, 0] = torch.as_tensor(encode(b_v, R5_BID), dtype=torch.float32)
                        q_act9 = actions[rooms_v].copy()
                        q_act9[np.arange(mv), cols_v] = b_v
                        q_lineups = [lineups[r] for r in rooms_v]
                        q_assigned = layout(cols_v, q_lineups)
                        q_scene = scene[rooms_v]
                        b_policy = Target("B", base=target.base)
                        obs_q, rew_q, done_q, _ = q_env.step_sparse(q_act9)
                        q_net = np.zeros(mv, np.int64)
                        q_end = done_q.copy()
                        q_net[q_end] = rew_q[q_end, cols_v[q_end]]
                        if not q_end.all():
                            q_act10, _, _ = decide(obs_q, q_mem, q_scene, R6_STEP, q_assigned, b_policy,
                                                   np.zeros(mv, bool))
                            _, rew_q2, done_q2, _ = q_env.step_sparse(q_act10)
                            fresh = done_q2 & ~q_end
                            q_net[fresh] = rew_q2[fresh, cols_v[fresh]]
                            q_end |= done_q2
                        assert q_end.all(), "Q branch must settle"
                        branches[mask_key][rooms_v] = True
                        branches[net_key][rooms_v] = q_net
                        if bid_key is not None:
                            branches[bid_key][rooms_v] = b_v
        if step == R6_STEP:
            active_t = active_mask[own]
            extra[active_t, EI["r6_reached"]] = 1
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
            expected = tool_expected[fresh]
            mismatch = np.zeros(len(fresh), bool)
            for r in range(5):
                mismatch |= ((tc >> (4 * r)) & 15) != expected[:, r]
            extra[fresh, EI["tool_choices"]] = tc
            extra[fresh, EI["tool_mismatch"]] = mismatch.astype(np.int64)
            extra[fresh, EI["price"]] = metrics["price"][fresh]
        ended |= done
    assert ended.all(), "all rooms must settle"
    result = dict(net=net, details=details, extras=extra, branches=branches, faces=faces)
    return result


def execute_chunk(task):
    scene, seats, spec, offset, target, collect = task
    from stage7 import lineups_for
    return play(scene, seats, lineups_for(spec, offset, len(scene)), target, collect=collect)
