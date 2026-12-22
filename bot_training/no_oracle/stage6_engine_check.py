"""Stage-six engine and branch consistency checks (plan section 5.1 and 2).

1. build the 34fe83a engine and run both test suites;
2. compare the old fec546b build against the new build on 128 fixed rooms fed the same actions:
   visible observations, net returns and the original 26 settlement columns must be identical;
3. check the appended tool_choices column against the actions our loop submitted;
4. fork consistency: a copy that resubmits the original actions replays the parent exactly, and
   fork-based raise/lower branch returns equal a fresh replay of the same scene from the start;
5. verify that every frozen stage-five enhanced export equals the in-loop B policy.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

import stage6
import stage6_play
from model import Model
from stage5_export import arena_import
from stage6 import (OUT, TARGETS, WEIGHTS, scene_seeds, script_fingerprints, versions, weights_manifest,
                    write_json, write_once)
from stage6_features import raw_from_view
from train import observe, subset, update_memory
from auction_engine import AuctionEnvironment, native, settings
from stage2 import uniforms
from warehouse import WarehouseFactory

TEMP = OUT / "engine_check"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def old_build_path():
    here = sorted((OUT / "engine_old").glob("_auction_batch*.so"))
    if here:
        return here[0]
    return None


def same(a, b):
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return torch.equal(a, b)
    return a == b


OLD_REPLAY = r'''
import importlib.util
from pathlib import Path
import sys
import numpy as np

root, actions_path, out_path, old_so = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
sys.path.insert(0, root)
# Load the old extension before anything can touch the new one; same extension name is cached per interpreter.
spec = importlib.util.spec_from_file_location("_auction_batch", old_so)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
from auction_engine import settings
from warehouse import WarehouseFactory

data = np.load(actions_path)
pairs = [tuple(map(int, p)) for p in data["pairs"]]
actions = data["actions"]
batch = mod.Batch(len(pairs), settings(WarehouseFactory()))
raw = batch.reset_sparse(0, pairs, [])
saved = {"module_file": np.array(mod.__file__)}
for step in range(len(actions)):
    out = batch.step(actions[step], True)
    saved[f"dense_{step}"] = out[0][0]
    saved[f"extra_{step}"] = out[0][1]
    saved[f"items_{step}"] = out[0][2]
    saved[f"owners_{step}"] = out[0][3]
    saved[f"reward_{step}"] = out[1]
    saved[f"done_{step}"] = out[2]
    saved[f"results_{step}"] = out[3]
saved["result_shape"] = np.array(out[3].shape)
np.savez_compressed(out_path, **saved)
'''


def ab_build_check(old_path):
    """New build drives 128 rooms; the old build replays the same actions in a separate process.

    A pybind extension with the same module name cannot be loaded twice in one interpreter (the
    second load returns the first module), so the old build must run in its own process.
    """
    helper = TEMP / "old_replay.py"
    helper.write_text(OLD_REPLAY, encoding="utf8")
    scene = scene_seeds("hand", 0, 128)
    seats = np.arange(128) % 4
    lineups = stage6.lineups_for(dict(kind="fit", group=0), 0, 128)
    pairs = [(int(a), int(b)) for a, b in scene[:, :2]]
    env = AuctionEnvironment(128)
    raw = env.batch.reset_sparse(0, pairs, [])
    layout = stage6_play.layout(seats, lineups)
    target = stage6_play.Target("B", base=f"C-{TARGETS[0]}-a1", q=10 ** 6)
    memory = Model.memory(512)
    linear = np.zeros(128, bool)
    actions_list = []
    new_outputs = []
    for step in range(11):
        obs_view = AuctionEnvironment._view(raw)
        actions, memory, _ = stage6_play.decide(obs_view, memory, scene, step, layout, target, linear)
        actions_list.append(actions)
        raw, reward, done, results = env.batch.step(actions, True)
        new_outputs.append(dict(obs=raw, reward=reward, done=done, results=results))
    actions_path = TEMP / "ab_actions.npz"
    old_path_out = TEMP / "ab_old_outputs.npz"
    np.savez_compressed(actions_path, pairs=np.array(pairs, dtype=np.uint64), actions=np.stack(actions_list))
    done = subprocess.run([sys.executable, str(helper), str(stage6.ROOT), str(actions_path), str(old_path_out),
                           str(old_path)], cwd=stage6.ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-1000:]
    old = np.load(old_path_out)
    assert str(old["module_file"]) == str(old_path), (str(old["module_file"]), str(old_path))
    old_shape = old["result_shape"].tolist()
    assert old_shape == [128, 26], old_shape
    for step in range(11):
        new = new_outputs[step]
        assert np.array_equal(old[f"dense_{step}"], new["obs"][0]), f"dense differs at step {step}"
        assert np.array_equal(old[f"extra_{step}"], new["obs"][1]), f"extra differs at step {step}"
        assert np.array_equal(old[f"items_{step}"], new["obs"][2]), f"items differ at step {step}"
        assert np.array_equal(old[f"owners_{step}"], new["obs"][3]), f"owners differ at step {step}"
        assert np.array_equal(old[f"reward_{step}"], new["reward"]), f"rewards differ at step {step}"
        assert np.array_equal(old[f"done_{step}"], new["done"]), f"done differs at step {step}"
        assert np.array_equal(old[f"results_{step}"], new["results"][:, :26]), f"first 26 results differ at step {step}"
    return dict(rooms=128, steps=11, separate_process_for_old_build=True,
                old_result_shape=old_shape, new_result_shape=list(new_outputs[-1]["results"].shape),
                visible_observations_identical=True, net_returns_identical=True, first26_results_identical=True,
                old_build_sha256=sha256(old_path), new_build_sha256=sha256(native().__file__))


def tool_choices_check():
    scene = scene_seeds("fit", 0, 64)
    seats = np.arange(64) % 4
    lineups = stage6.lineups_for(dict(kind="fit", group=0), 0, 64)
    target = stage6_play.Target("B", base=f"C-{TARGETS[0]}-a1", q=10 ** 6)
    outcome = stage6_play.play(scene, seats, lineups, target)
    extra = outcome["extras"]
    mismatch = int(extra[:, stage6_play.EXTRA_INDEX["tool_mismatch"]].sum())
    tc = extra[:, stage6_play.EXTRA_INDEX["tool_choices"]]
    assert mismatch == 0, f"tool_choices mismatch in {mismatch} rooms"
    # per-round code histogram for the experiment seat: 0 not entered, 1 skipped, 2..9 slot+1
    histogram = {}
    for r in range(5):
        nib = ((tc >> (4 * r)) & 15).tolist()
        histogram[str(r + 1)] = {str(code): int(nib.count(code)) for code in sorted(set(nib))}
    skip = extra[:, stage6_play.EXTRA_INDEX["r5_skipped"]].sum()
    proposed = extra[:, stage6_play.EXTRA_INDEX["r5_proposed_paid"]].sum()
    return dict(rooms=64, mismatches=mismatch, round_code_histogram=histogram,
                round5_proposed_paid=int(proposed), round5_skipped=int(skip))


def forced_replay(scene_row, seat, lineup, base, replacement=None, q=10 ** 6):
    """Fresh game from the start with one forced round-four replacement; returns seat net and actions."""
    env = AuctionEnvironment(1)
    obs = env.reset_sparse(seed_pairs=[[int(scene_row[0]), int(scene_row[1])]])
    memory = Model.memory(4)
    assigned = stage6_play.layout(np.array([seat]), [lineup])
    linear = np.zeros(1, bool)
    target = stage6_play.Target("B", base=base, q=q)
    trace = []
    for step in range(11):
        actions, memory, info = stage6_play.decide(obs, memory, scene_row[None], step, assigned, target, linear)
        if step == 7 and replacement is not None:
            actions = actions.copy()
            actions[0, seat] = replacement
            memory = tuple(m.clone() for m in memory)
            memory[2][seat, 0] = torch.as_tensor(stage6_play.encode(np.array([replacement]), 7)[0],
                                                 dtype=torch.float32)
        trace.append(actions.copy())
        obs, reward, done, _ = env.step_sparse(actions)
        if done[0]:
            return int(reward[0, seat]), np.stack(trace)
    raise AssertionError("forced replay did not settle")


def fork_twin_check():
    """A copy of the live rooms that resubmits the original actions replays observations, actions and memory."""
    scene = scene_seeds("fit", 1, 16)
    seats = np.arange(16) % 4
    lineups = stage6.lineups_for(dict(kind="fit", group=1), 0, 16)
    target = stage6_play.Target("B", base=f"C-{TARGETS[1]}-a1", q=10 ** 6)
    n = 16
    env = AuctionEnvironment(n)
    obs = env.reset_sparse(seed_pairs=scene[:, :2].tolist())
    memory = Model.memory(n * 4)
    assigned = stage6_play.layout(seats, lineups)
    linear = np.zeros(n, bool)
    for step in range(7):
        actions, memory, _ = stage6_play.decide(obs, memory, scene, step, assigned, target, linear)
        obs, _, _, _ = env.step_sparse(actions)
    actions, memory, _ = stage6_play.decide(obs, memory, scene, 7, assigned, target, linear)
    # Copy the live rooms before the original actions are submitted (settled rooms cannot be copied).
    live = np.flatnonzero(obs["dense"][:, :, 0].astype(bool).any(1))
    m = len(live)
    piece = (live[:, None] * 4 + np.arange(4)).ravel()
    twin_scene = scene[live]
    twin_seats = seats[live]
    twin_lineups = [lineups[r] for r in live]
    twin_assigned = stage6_play.layout(twin_seats, twin_lineups)
    twin_linear = np.zeros(m, bool)
    twin_env = env.fork(live.tolist())
    twin_memory = tuple(t[piece].clone() for t in memory)
    twin_obs, twin_reward, twin_done, _ = twin_env.step_sparse(actions[live].copy())
    parent_obs, parent_reward, parent_done, _ = env.step_sparse(actions)
    twin_net = np.zeros(m, np.int64)
    parent_net = np.zeros(n, np.int64)
    twin_net[twin_done] = twin_reward[twin_done, twin_seats[twin_done]]
    parent_net[parent_done] = parent_reward[parent_done, seats[parent_done]]
    steps_checked = 0
    for step in range(8, 11):
        if parent_done.all():
            break
        pa, memory, _ = stage6_play.decide(parent_obs, memory, scene, step, assigned, target, linear)
        ta, twin_memory, _ = stage6_play.decide(twin_obs, twin_memory, twin_scene, step, twin_assigned,
                                                target, twin_linear)
        assert np.array_equal(pa[live], ta), f"twin actions differ at step {step}"
        assert same(twin_memory, tuple(t[piece] for t in memory)), f"twin memory differs before step {step}"
        for key, data in parent_obs.items():
            if key in ("items", "owners"):
                continue
            assert np.array_equal(data[live], twin_obs[key]), f"{key} differs at step {step}"
        # item rows of the copied rooms must match too
        offsets_p = np.searchsorted(parent_obs["owners"], np.arange(n + 1))
        offsets_t = np.searchsorted(twin_obs["owners"], np.arange(m + 1))
        for i, room in enumerate(live):
            block_p = parent_obs["items"][offsets_p[room]:offsets_p[room + 1]]
            block_t = twin_obs["items"][offsets_t[i]:offsets_t[i + 1]]
            assert np.array_equal(block_p, block_t), f"items differ step {step}"
        parent_obs, parent_reward, parent_done, _ = env.step_sparse(pa)
        twin_obs, twin_reward, twin_done, _ = twin_env.step_sparse(ta)
        fresh = twin_done & (twin_net == 0)
        twin_net[fresh] = twin_reward[fresh, twin_seats[fresh]]
        fresh = parent_done & (parent_net == 0)
        parent_net[fresh] = parent_reward[fresh, seats[fresh]]
        assert same(twin_memory, tuple(t[piece] for t in memory)), f"twin memory differs after step {step}"
        assert np.array_equal(parent_reward[live], twin_reward) and np.array_equal(parent_done[live], twin_done)
        steps_checked += 1
    assert twin_done.all() and parent_done.all()
    assert np.array_equal(twin_net, parent_net[live]), "twin net differs"
    return dict(rooms=n, live_forked=int(m), steps_checked=steps_checked,
                twin_actions_memory_observations_rewards_identical=True)


def branch_replay_check():
    """Fork-based raise/lower returns equal a fresh replay from the opening of the same scene."""
    scene = scene_seeds("fit", 2, 64)
    seats = np.arange(64) % 4
    lineups = stage6.lineups_for(dict(kind="fit", group=2), 0, 64)
    base = f"C-{TARGETS[0]}-a1"
    target = stage6_play.Target("B", base=base, q=10 ** 6)
    forked = stage6_play.play(scene, seats, lineups, target, forks=True)
    plain = stage6_play.play(scene, seats, lineups, target, forks=False)
    assert np.array_equal(plain["net"], forked["net"]), "forks changed the main game"
    fit = forked["fit"]
    rows = np.flatnonzero(fit["rows"] >= 0)
    raw = fit["raw_active"]
    from stage6_features import raise_lower
    raise_bid, lower_bid = raise_lower(raw["b"], raw["m"])
    checked = {"raise": 0, "lower": 0, "original": 0}
    differences = {"raise": 0, "lower": 0}
    for direction, valid, bids, field in (("raise", raise_bid != raw["b"], raise_bid, "gplus"),
                                           ("lower", lower_bid != raw["b"], lower_bid, "gminus")):
        rooms = rows[valid][:8]
        for room in rooms:
            pos = int(np.flatnonzero(rows == room)[0])
            net, _ = forced_replay(scene[room], int(seats[room]), lineups[room], base, int(bids[pos]))
            assert net == int(fit[field][room]), f"fork {direction} net differs from replay at room {room}"
            checked[direction] += 1
            differences[direction] += int(net != int(forked["net"][room]))
    for room in rows[:4]:
        net, _ = forced_replay(scene[room], int(seats[room]), lineups[room], base, None)
        assert net == int(forked["net"][room]), f"original replay differs at room {room}"
        checked["original"] += 1
    return dict(rooms=64, active_bid=int(len(rows)), checked=checked, replay_differs_from_original=differences,
                parent_unchanged_by_forks=True)


def collect_states(base, scenes):
    """Drive all four seats with the B policy and record every decision state (view, memory, step)."""
    n = len(scenes)
    env = AuctionEnvironment(n)
    obs = env.reset_sparse(seed_pairs=scenes[:, :2].tolist())
    memory = Model.memory(n * 4)
    states = []
    for step in range(11):
        active = np.flatnonzero(obs["dense"][:, :, 0].astype(bool).ravel())
        if not len(active):
            break
        rows, cols = divmod(active, 4)
        view = observe(obs, active)
        previous = subset(memory, active)
        states.append((view, previous, step))
        draw = uniforms(scenes[rows, 2], cols, step)
        action, state, *_ = stage6.load_agent(base)(
            view, previous, uniforms=torch.from_numpy(draw), inference="median", describe=True)
        chosen = action.numpy().copy()
        instrument = view["dense"][:, 1].bool().numpy()
        turn = view["dense"][:, 2].long().numpy()
        if step == 8:
            fees = view["dense"].numpy()[:, 31:39]
            fee = np.where(chosen > 0, fees[np.arange(len(chosen)), np.maximum(chosen - 1, 0)], 0)
            chosen = np.where((turn == 5) & (chosen > 0) & (fee > 0), 0, chosen)
        state[2][:, 0] = torch.as_tensor(stage6_play.encode(chosen, step), dtype=torch.float32)
        memory = update_memory(memory, torch.from_numpy(active), state)
        actions = np.zeros(n * 4, np.int64)
        actions[active] = chosen
        obs, _, done, _ = env.step_sparse(actions.reshape(n, 4))
        if done.all():
            break
    # Forced tie through round five so the round-six decision path is exercised.
    env6 = AuctionEnvironment(16)
    obs = env6.reset_sparse(seed_pairs=[(11 + i, 23 + i) for i in range(16)])
    for step in range(10):
        acts = np.zeros((16, 4), np.int64) if step % 2 == 0 else np.ones((16, 4), np.int64)
        obs, _, _, _ = env6.step_sparse(acts)
    active = np.flatnonzero(obs["dense"][:, :, 0].astype(bool).ravel())
    if len(active):
        states.append((observe(obs, active), subset(Model.memory(16 * 4), torch.from_numpy(active)), 10))
    return states


def b_export_check():
    """Compare both frozen stage-five enhanced exports with the in-loop B policy decision by decision."""
    reports = {}
    for weight in TARGETS:
        folder = stage6.FROZEN / f"C-{weight}-a1-enhanced-I5-always"
        policy = arena_import(folder)
        exported = policy.model
        exported.debug = True
        scenes = scene_seeds("dev", 0, 64)
        states = collect_states(f"C-{weight}-a1", scenes)
        coverage = dict(skip_tool=False, use_tool=False, pass_bid=False, minimum_bid=False, active_bid=False,
                        round5_skipped_paid=False, round5_free_tool=False, round6=False)
        checked = 0
        global_reference = stage6.load_agent(f"C-{weight}-a1")
        for k, (view, memory, step) in enumerate(states):
            token = int(torch.randint(0, 2 ** 31 - 1, (1,), generator=torch.Generator().manual_seed(977 + k)).item())
            torch.manual_seed(token)
            with torch.inference_mode():
                out = exported(view, memory)
            torch.manual_seed(token)
            draws = torch.rand((len(view["dense"]), 4)).clamp(1e-7, 1 - 1e-7)
            with torch.inference_mode():
                action, state, *_ = global_reference(view, memory, uniforms=draws, inference="median", describe=True)
            instrument = view["dense"][:, 1].bool().numpy()
            turn = view["dense"][:, 2].long().numpy()
            chosen = action.numpy().copy()
            paid = np.zeros(len(chosen), bool)
            if step == 8:
                fees = view["dense"].numpy()[:, 31:39]
                fee = np.where(chosen > 0, fees[np.arange(len(chosen)), np.maximum(chosen - 1, 0)], 0)
                paid = (turn == 5) & (chosen > 0) & (fee > 0)
                chosen = np.where(paid, 0, chosen)
            last = state[2].clone()
            last[:, 0] = torch.as_tensor(np.where(instrument, chosen / 8, np.log1p(chosen / 1e6)), dtype=torch.float32)
            state = (state[0], state[1], last)
            assert np.array_equal(out["action"].numpy(), chosen), f"{weight} export action differs (state {k})"
            assert same(out["memory"], state), f"{weight} export memory differs (state {k})"
            for i in range(len(chosen)):
                if instrument[i]:
                    coverage["use_tool"] |= chosen[i] > 0 and not paid[i]
                    coverage["skip_tool"] |= chosen[i] == 0 and not paid[i]
                    coverage["round5_skipped_paid"] |= bool(paid[i])
                    coverage["round5_free_tool"] |= bool(turn[i] == 5 and chosen[i] > 0)
                else:
                    minimum = int(view["minimum"][i])
                    coverage["round6"] |= int(turn[i]) == 6
                    coverage["pass_bid"] |= chosen[i] == 0
                    coverage["minimum_bid"] |= chosen[i] == minimum
                    coverage["active_bid"] |= chosen[i] > minimum
            checked += len(chosen)
        reports[str(weight)] = dict(checked_decisions=int(checked), coverage=coverage,
                                    export_sha256={name: sha256(folder / name) for name in
                                                   ("model.py", "config.json", "weights.pt")})
    return reports


def main():
    started = time.time()
    torch.set_num_threads(1)
    TEMP.mkdir(parents=True, exist_ok=True)
    build = native()
    folder = Path(build.__file__)
    old = old_build_path()
    tests = {}
    for label, command in (
            ("engine", [sys.executable, "-m", "unittest", "auction_engine.test_batch", "auction_engine.test_room",
                        "auction_engine.test_evaluate"]),
            ("simulator", [sys.executable, "-m", "unittest", "discover", "-s", "auction_sim"])):
        done = subprocess.run(command, cwd=stage6.ROOT, capture_output=True, text=True)
        tests[label] = dict(returncode=done.returncode, tail=(done.stderr or "")[-1200:])
        print(label, "tests", done.returncode, flush=True)
        if done.returncode:
            print((done.stderr or "")[-1500:], flush=True)
    report = dict(engine_commit=stage6.ENGINE_COMMIT, previous_engine=stage6.PREVIOUS_ENGINE,
                  build_folder=folder.parent.name, build_sha256=sha256(folder),
                  engine_sources={name: sha256(stage6.ROOT / name) for name in (
                      "auction_engine/__init__.py", "auction_engine/bindings.cpp", "auction_engine/auction.h",
                      "auction_engine/arena_stats.h", "auction_engine/evaluate.h", "auction_engine/battle_rng.h")},
                  python=sys.version.split()[0], torch=torch.__version__, numpy=np.__version__,
                  tests=tests, versions=versions(), weights=weights_manifest(), scripts=script_fingerprints())
    if old is not None:
        report["ab_against_previous"] = ab_build_check(old)
        print("ab", report["ab_against_previous"], flush=True)
    else:
        report["ab_against_previous"] = dict(skipped=True, reason="old build not found")
    report["tool_choices"] = tool_choices_check()
    print("tool_choices", report["tool_choices"], flush=True)
    report["fork_twin"] = fork_twin_check()
    print("fork_twin", report["fork_twin"], flush=True)
    report["branch_replay"] = branch_replay_check()
    print("branch_replay", report["branch_replay"], flush=True)
    report["frozen_export_vs_loop"] = b_export_check()
    print("frozen exports", {k: v["checked_decisions"] for k, v in report["frozen_export_vs_loop"].items()}, flush=True)
    report["elapsed_seconds"] = round(time.time() - started, 1)
    write_json(OUT / "engine_check.json", report)
    print("engine check complete", report["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
