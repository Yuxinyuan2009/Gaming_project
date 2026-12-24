"""Stage-seven engine, tool table and branch consistency checks (plan 6.3.3 / 2.2).

1. build/test the 9f527c3 engine (unchanged from 34fe83a) and verify the public tool table
   against every kit's engine fees and availability; list the regular full appraisal slots.
2. verify both frozen stage-five enhanced exports equal the in-loop B policy decision by decision.
3. play checks on real scenes: branch copies never alter the parent; class-A/B T/H branches
   respect same-bid equality; R equals T on class A and B elsewhere; untriggered dummy I / Q
   policies reproduce B; forced replays from the start reproduce T, H and Q branch returns;
   T and H post-purchase observations and the other seats' round-five bids are identical.
4. a deliberately constructed round-five tie checks round-six minimum and memory/legal action.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

import stage7
import stage7_play
from stage5_export import arena_import
from stage7 import (FROZEN, OUT, TARGETS, load_agent, scene_seeds, script_fingerprints, tool_at,
                    tool_table, versions, weights_manifest, write_json)
from stage7_tree import TreePolicy
from train import observe, subset, update_memory
from auction_engine import AuctionEnvironment, native
from model import Model
from stage2 import uniforms

TEMP = OUT / "engine_check"


def run_tests():
    result = {}
    for label, command in (
            ("engine", [sys.executable, "-m", "unittest", "auction_engine.test_batch", "auction_engine.test_room",
                        "auction_engine.test_evaluate"]),
            ("simulator", [sys.executable, "-m", "unittest", "discover", "-s", "auction_sim"])):
        done = subprocess.run(command, cwd=stage7.ROOT, capture_output=True, text=True)
        result[label] = dict(returncode=done.returncode, tail=(done.stderr or "")[-800:])
    return result


def tool_table_check():
    """Every kit: public fee table equals engine fees; availability width equals tool count; reg slot unique."""
    table, kinds = tool_table()
    rows = []
    for kit in range(12):
        env = AuctionEnvironment(1)
        obs = env.reset_sparse(seed_pairs=[(11, 23)], loadouts=[[(0, kit)] * 4])
        fees = obs["dense"][0, :, 31:39].astype(np.int64)
        tools = table[kit]
        ok = True
        for j, tool in enumerate(tools):
            ok &= int(fees[0, j]) == tool["fee"]
        if len(tools) < 8:
            ok &= bool((fees[0, len(tools):] == 0).all())
        avail = obs["dense"][0, :, 15:23].astype(bool)
        ok &= int(avail[0].sum()) == len(tools)
        regs = [i + 1 for i, t in enumerate(tools) if t["kind"] == "full" and t["target"] == "all"
                and t["n"] in (3, 5, 6) and t["fee"] in (2000, 5000, 10000)]
        rows.append(dict(kit=kit, tools=len(tools), labels=[t["label"] for t in tools], table_matches_engine=bool(ok),
                         regular_slots=regs))
        assert ok, rows[-1]
        assert len(regs) <= 1
    return dict(kits=rows, regular_kits=[r["kit"] for r in rows if r["regular_slots"]])


@torch.inference_mode()
def b_export_check():
    reports = {}
    for weight in TARGETS:
        folder = FROZEN / f"C-{weight}-a1-enhanced-I5-always"
        policy = arena_import(folder)
        exported = policy.model
        base = load_agent(f"C-{weight}-a1")
        scenes = scene_seeds("dev", 0, 32)
        env = AuctionEnvironment(32)
        obs = env.reset_sparse(seed_pairs=scenes[:, :2].tolist())
        memory = Model.memory(32 * 4)
        states = []
        for step in range(11):
            active = np.flatnonzero(obs["dense"][:, :, 0].astype(bool).ravel())
            if not len(active):
                break
            rows, cols = divmod(active, 4)
            view = observe(obs, active)
            previous = subset(memory, torch.from_numpy(active))
            states.append((view, previous, step))
            draw = uniforms(scenes[rows, 2], cols, step)
            with torch.inference_mode():
                action, state, *_ = base(view, previous, uniforms=torch.from_numpy(draw), inference="median",
                                         describe=True)
            chosen = action.numpy().copy()
            if step == 8:
                fees = view["dense"].numpy()[:, 31:39]
                fee = np.where(chosen > 0, fees[np.arange(len(chosen)), np.maximum(chosen - 1, 0)], 0)
                chosen = np.where((view["dense"].numpy()[:, 2] == 5) & (chosen > 0) & (fee > 0), 0, chosen)
            last = state[2].clone()
            last[:, 0] = torch.as_tensor(stage7_play.encode(chosen, step), dtype=torch.float32)
            state = (state[0], state[1], last)
            memory = update_memory(memory, torch.from_numpy(active), state)
            acts = np.zeros(32 * 4, np.int64)
            acts[active] = chosen
            obs, _, done, _ = env.step_sparse(acts.reshape(32, 4))
            if done.all():
                break
        coverage = dict(skip_tool=False, use_tool=False, pass_bid=False, minimum_bid=False, active_bid=False,
                        round5_skipped_paid=False, round6=False)
        checked = 0
        for k, (view, previous, step) in enumerate(states):
            token = int(torch.randint(0, 2 ** 31 - 1, (1,), generator=torch.Generator().manual_seed(811 + k)).item())
            torch.manual_seed(token)
            with torch.inference_mode():
                out = exported(view, previous)
            torch.manual_seed(token)
            draws = torch.rand((len(view["dense"]), 4)).clamp(1e-7, 1 - 1e-7)
            with torch.inference_mode():
                action, state, *_ = base(view, previous, uniforms=draws, inference="median", describe=True)
            instrument = view["dense"][:, 1].bool().numpy()
            turn = view["dense"][:, 2].long().numpy()
            chosen = action.numpy().copy()
            if step == 8:
                fees = view["dense"].numpy()[:, 31:39]
                fee = np.where(chosen > 0, fees[np.arange(len(chosen)), np.maximum(chosen - 1, 0)], 0)
                paid = (turn == 5) & (chosen > 0) & (fee > 0)
                chosen = np.where(paid, 0, chosen)
                coverage["round5_skipped_paid"] |= bool(paid.any())
            last = state[2].clone()
            last[:, 0] = torch.as_tensor(np.where(instrument, chosen / 8, np.log1p(chosen / 1e6)),
                                         dtype=torch.float32)
            state = (state[0], state[1], last)
            assert np.array_equal(out["action"].numpy(), chosen), f"{weight} action differs at state {k}"
            for a, b in zip(out["memory"], state):
                assert torch.equal(a, b), f"{weight} memory differs at state {k}"
            for i in range(len(chosen)):
                if instrument[i]:
                    coverage["use_tool"] |= chosen[i] > 0
                    coverage["skip_tool"] |= chosen[i] == 0
                else:
                    minimum = int(view["minimum"][i])
                    coverage["round6"] |= int(turn[i]) == 6
                    coverage["pass_bid"] |= chosen[i] == 0
                    coverage["minimum_bid"] |= chosen[i] == minimum
                    coverage["active_bid"] |= chosen[i] > minimum
            checked += len(chosen)
        reports[str(weight)] = dict(checked_decisions=int(checked), coverage=coverage)
    return reports


def dummy_tree(default):
    return TreePolicy(dict(spec=[], nodes={"leaf": True, "rows": 0, "value": 0.0},
                           leaf_actions={"0": default}), default)


@torch.inference_mode()
def forced_run(scene_row, seat, lineup, base, overrides):
    """Fresh single game from the start with target actions forced at given steps."""
    env = AuctionEnvironment(1)
    obs = env.reset_sparse(seed_pairs=[[int(scene_row[0]), int(scene_row[1])]])
    memory = Model.memory(4)
    assigned = stage7_play.layout(np.array([seat]), [lineup])
    linear = np.zeros(1, bool)
    target = stage7_play.Target("B", base=base)
    log = []
    for step in range(11):
        actions, memory, _ = stage7_play.decide(obs, memory, scene_row[None], step, assigned, target, linear)
        if step in overrides:
            val = int(overrides[step])
            actions = actions.copy()
            actions[0, seat] = val
            memory = tuple(m.clone() for m in memory)
            memory[2][seat, 0] = torch.as_tensor(stage7_play.encode(np.array([val]), step)[0], dtype=torch.float32)
        log.append(dict(step=step, actions=actions[0].copy(), dense=obs["dense"][0].copy()))
        obs, reward, done, _ = env.step_sparse(actions)
        if done[0]:
            return int(reward[0, seat]), log
    raise AssertionError("forced run did not settle")


def play_checks():
    scene = scene_seeds("split", 0, 64)
    seats = np.arange(64) % 4
    lineups = stage7.lineups_for(dict(kind="fit", group=0), 0, 64)
    base = f"C-{TARGETS[0]}-a1"
    target_b = stage7_play.Target("B", base=base)
    plain = stage7_play.play(scene, seats, lineups, target_b)
    forked = stage7_play.play(scene, seats, lineups, target_b, collect=("inst", "q"))
    assert np.array_equal(plain["net"], forked["net"]), "branch copies changed the parent game"
    assert np.array_equal(plain["details"], forked["details"]), "branch copies changed parent details"
    extra = forked["extras"]
    br = forked["branches"]
    assert int(extra[:, stage7_play.EI["tool_mismatch"]].sum()) == 0, "tool_choices mismatch"
    class_a = (extra[:, stage7_play.EI["class_code"]] == 1).sum()
    class_b = (extra[:, stage7_play.EI["class_code"]] == 2).sum()
    tmask = br["t_mask"]
    assert tmask.sum() == class_a + class_b
    assert int((extra[tmask, stage7_play.EI["t_fee"]] <= 0).sum()) == 0
    same = tmask & (br["b0_for_t"] == br["t_bid"])
    assert np.array_equal(br["gH"][same], br["gT"][same]), "same bid must give same T/H payoff"
    # R identity: class A -> T, otherwise B
    target_r = stage7_play.Target("R", base=base)
    r_run = stage7_play.play(scene, seats, lineups, target_r)
    expect = np.where(tmask & (extra[:, stage7_play.EI["class_code"]] == 1), br["gT"], plain["net"])
    assert np.array_equal(r_run["net"], expect), "R != T(class A)/B(other)"
    # untriggered dummy candidates equal B
    dummy_i = stage7_play.Target("I", base=base, trees={"A": dummy_tree("skip"), "B": dummy_tree("skip")})
    dummy_q = stage7_play.Target("Q", base=base, trees={"Q": dummy_tree("keep")})
    for kind, target in (("I", dummy_i), ("Q", dummy_q)):
        out = stage7_play.play(scene, seats, lineups, target)
        assert np.array_equal(out["net"], plain["net"]) and np.array_equal(out["details"], plain["details"]), kind
    # replay from start for sampled T/H and Q branches
    rows = np.flatnonzero(tmask)[:4]
    checked = dict(T=0, H=0, Q_lower=0, Q_raise=0, Q_pass=0)
    for room in rows:
        seat = int(seats[room])
        slot = int(extra[room, stage7_play.EI["t_slot"]])
        b0 = int(br["b0_for_t"][room])
        t_bid = int(br["t_bid"][room])
        net_t, log_t = forced_run(scene[room], seat, lineups[room], base, {8: slot})
        assert net_t == int(br["gT"][room]), "T replay differs"
        net_h, log_h = forced_run(scene[room], seat, lineups[room], base, {8: slot, 9: b0})
        assert net_h == int(br["gH"][room]), "H replay differs"
        # post-purchase observations at step 9 identical; other seats' round-five bids identical
        lt9 = log_t[9]
        lh9 = log_h[9]
        assert np.array_equal(lt9["dense"], lh9["dense"]), "T/H post-purchase observation differs"
        other = [j for j in range(4) if j != seat]
        assert np.array_equal(lt9["actions"][other], lh9["actions"][other]), "T/H other seats fifth-round bids differ"
        assert int(lt9["actions"][seat]) == t_bid and int(lh9["actions"][seat]) == b0
        if t_bid == b0:
            assert np.array_equal(lt9["actions"], lh9["actions"]) and net_t == net_h
        checked["T"] += 1
        checked["H"] += 1
    qrows = np.flatnonzero(br["ql_mask"] & br["qr_mask"])[:4]
    for room in qrows:
        seat = int(seats[room])
        b = int(br["lower_bid"][room])
        if br["ql_mask"][room] and b != int(extra[room, stage7_play.EI["b0"]]):
            net, _ = forced_run(scene[room], seat, lineups[room], base, {9: b})
            assert net == int(br["gLower"][room]), "lower replay differs"
            checked["Q_lower"] += 1
        b = int(br["raise_bid"][room])
        if br["qr_mask"][room] and b != int(extra[room, stage7_play.EI["b0"]]):
            net, _ = forced_run(scene[room], seat, lineups[room], base, {9: b})
            assert net == int(br["gRaise"][room]), "raise replay differs"
            checked["Q_raise"] += 1
    prows = np.flatnonzero(br["qp_mask"])[:3]
    for room in prows:
        seat = int(seats[room])
        net, _ = forced_run(scene[room], seat, lineups[room], base, {9: 0})
        assert net == int(br["gPass"][room]), "pass replay differs"
        checked["Q_pass"] += 1
    counts = dict(rooms=64, class_a=int(class_a), class_b=int(class_b), active_bid_forks=int(br["qp_mask"].sum()),
                  same_bid_class=int(same.sum()), replay=checked, parent_unchanged=True,
                  dummy_i_equals_B=True, dummy_q_equals_B=True, r_identity=True)
    return counts


def tie_check():
    """Deliberate round-five tie: round-six minimum is the tied bid; a legal median action settles."""
    env = AuctionEnvironment(1)
    obs = env.reset_sparse(seed_pairs=[[11, 23]])
    for step in range(11):
        if step in (0, 2, 4, 6, 8):
            actions = np.zeros((1, 4), np.int64)
        elif step in (1, 3, 5, 7):
            actions = np.array([[100, 100, 0, 0]], np.int64)
        elif step == 9:
            actions = np.array([[200, 200, 0, 0]], np.int64)
        else:
            break
        obs, reward, done, metrics = env.step_sparse(actions)
        if step == 9:
            assert not done[0]
    assert int(obs["dense"][0, 0, 2]) == 6
    assert obs["dense"][0, :, 0].astype(int).tolist() == [1, 1, 0, 0]
    minimum = obs["minimum"][0].tolist()
    assert minimum[:2] == [200, 200], minimum
    # decide at step 10 for seat 0 using memory whose previous action encodes the 200 bid
    target = stage7_play.Target("B", base=f"C-{TARGETS[0]}-a1")
    assigned = {"target": np.array([0])}
    memory = Model.memory(4)
    memory[2][0, 0] = torch.as_tensor(stage7_play.encode(np.array([200]), 9)[0], dtype=torch.float32)
    with torch.inference_mode():
        actions, _, _ = stage7_play.decide(obs, memory, scene_seeds("dev", 0, 1), 10, assigned, target,
                                           np.zeros(1, bool))
        bid0 = int(actions[0, 0])
    assert bid0 == 0 or bid0 >= 200, bid0
    final = np.array([[bid0, 220 if bid0 < 220 else 200, 0, 0]], np.int64)
    obs2, reward, done, metrics = env.step_sparse(final)
    assert done[0]
    return dict(round=6, minimum=minimum, active=[1, 1, 0, 0], model_bid=bid0, legal=bool(bid0 == 0 or bid0 >= 200),
                settled=True, rounds=int(metrics["rounds"][0]), price=int(metrics["price"][0]))


def main():
    started = time.time()
    torch.set_num_threads(1)
    TEMP.mkdir(parents=True, exist_ok=True)
    build = native()
    folder = Path(build.__file__)
    report = dict(engine_commit=stage7.ENGINE_COMMIT, build_folder=folder.parent.name,
                  build_sha256=hashlib.sha256(folder.read_bytes()).hexdigest(), versions=versions(),
                  weights=weights_manifest(), scripts=script_fingerprints(), tests=run_tests())
    print("tests", {k: v["returncode"] for k, v in report["tests"].items()}, flush=True)
    report["tool_table"] = tool_table_check()
    print("tool table kits ok; regular kits", report["tool_table"]["regular_kits"], flush=True)
    report["frozen_b_exports"] = b_export_check()
    print("frozen exports", {k: v["checked_decisions"] for k, v in report["frozen_b_exports"].items()}, flush=True)
    report["play_checks"] = play_checks()
    print("play checks", report["play_checks"], flush=True)
    report["tie_check"] = tie_check()
    print("tie check", report["tie_check"], flush=True)
    report["elapsed_seconds"] = round(time.time() - started, 1)
    write_json(OUT / "engine_check.json", report)
    print("engine check complete", report["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
