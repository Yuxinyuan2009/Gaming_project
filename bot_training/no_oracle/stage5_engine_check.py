"""Stage-five engine check: compile the fec546b fork build, compare it with db45a85 and test room copies.

Before any stage-five game is played this answers three questions:
1. do the fec546b engine sources build and pass the engine test suites;
2. is the new build bit-identical to the db45a85 build that trained stage four;
3. does AuctionEnvironment.fork replay the original trajectory when the original action is
   resubmitted, and leave the parent untouched when a different action is used.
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from auction_engine import AuctionEnvironment, native, settings  # noqa: E402
from model import Model  # noqa: E402
from train import observe, subset, update_memory  # noqa: E402
from stage2 import uniforms  # noqa: E402
from warehouse import WarehouseFactory  # noqa: E402

OUT = ROOT / "runs" / "stage5"
OLD = sorted((ROOT / "auction_sim" / "build").glob("af981deac4666459/_auction_batch*.so"))
SALT = np.uint64(0x9E3779B97F4A7C15)
MASK = np.uint64(2 ** 64 - 1)
ENGINE_FILES = ("auction_engine/__init__.py", "auction_engine/bindings.cpp", "auction_engine/test_batch.py",
                "auction_engine/auction.h", "auction_engine/evaluate.h", "auction_engine/battle_rng.h",
                "auction_engine/arena_stats.h")
BACKUP = ("auction_engine/__init__.py", "auction_engine/bindings.cpp", "auction_engine/test_batch.py")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scenes(seed, count):
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for _ in range(count):
        a = int(torch.randint(0, 2 ** 62, (1,), generator=generator))
        b = int(torch.randint(0, 2 ** 62, (1,), generator=generator))
        rows.append((a, b, (a * int(SALT) ^ b * 0xC2B2AE3D27D4EB4F) & int(MASK)))
    return np.array(rows, dtype=np.uint64)


def policy(path=ROOT / "runs/stage4/C-6121801-327680.pt"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    result = Model(checkpoint["variant"], checkpoint["components"], checkpoint["auxiliary"])
    result.load_state_dict(checkpoint["model"])
    return result.eval().requires_grad_(False)


def encode(action, step):
    """The seat's previous-action encoding used by model.py and stage2.play."""
    return action / 8 if step % 2 == 0 and step < 10 else np.log1p(action / 1e6)


@torch.no_grad()
def decide(obs, memory, scene, step, model, targets=None):
    """Every live seat acts from its own view on the scene-indexed random stream.

    targets: optional int64 array parallel to the rooms naming one seat per room whose
    previous-action memory is written from the chosen action (the stage2.play convention).
    """
    size = obs["dense"].shape[0]
    active = np.flatnonzero(obs["dense"][:, :, 0].astype(bool).ravel())
    actions = np.zeros(size * 4, np.int64)
    following = memory
    if len(active):
        rows, cols = divmod(active, 4)
        view = observe(obs, active)
        draw = uniforms(scene[rows, 2], cols, step)
        action, state, *_ = model(view, subset(memory, active), uniforms=torch.from_numpy(draw), describe=True)
        chosen = action.numpy().copy()
        if targets is not None:
            marked = cols == targets[rows]
            if marked.any():
                state[2][torch.from_numpy(np.flatnonzero(marked)), 0] = torch.as_tensor(
                    encode(chosen[marked], step), dtype=torch.float32)
        actions[active] = chosen
        following = update_memory(memory, torch.from_numpy(active), state)
    return actions.reshape(size, 4), following, active


def same(a, b):
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    return a == b


def seats_of(rooms):
    return (np.asarray(rooms)[:, None] * 4 + np.arange(4)).ravel()


def pack(obs, seats):
    """Gather the sparse item rows of the given seats in order (the runner._select indexing)."""
    offsets = np.searchsorted(obs["owners"], np.arange(obs["dense"].size // 4 + 1))
    seats = np.asarray(seats)
    starts, counts = offsets[seats], offsets[seats + 1] - offsets[seats]
    index = (starts - counts.cumsum() + counts)[np.repeat(np.arange(len(seats)), counts)] + np.arange(int(counts.sum()))
    return obs["items"][index]


class Live:
    """One sparse batch driven to the end; every step is recorded for later comparison."""

    def __init__(self, env, obs, memory, scene, targets=None):
        self.env, self.obs, self.memory, self.scene, self.targets = env, obs, memory, scene, targets
        self.size = scene.shape[0]
        self.net = np.zeros((self.size, 4), np.int64)
        self.ended = np.zeros(self.size, bool)
        self.log = []

    def live(self):
        return np.flatnonzero(~self.ended)

    def plan(self, model, step):
        self.actions, self.next_memory, _ = decide(self.obs, self.memory, self.scene, step, model, self.targets)

    def apply(self, actions=None, memory=None):
        actions = self.actions if actions is None else actions
        obs, reward, done, metrics = self.env.step_sparse(actions)
        fresh = done & ~self.ended
        self.net[fresh] = reward[fresh]
        self.ended |= done
        self.memory = self.next_memory if memory is None else memory
        self.log.append(dict(actions=np.array(actions), reward=reward.copy(), done=done.copy(),
                             metrics={key: value.copy() for key, value in metrics.items()}, memory=self.memory,
                             obs=obs))
        self.obs = obs

    def finish(self, model, step):
        while not self.ended.all():
            self.plan(model, step)
            self.apply()
            step += 1
        assert step <= 11, "sparse rooms must settle within eleven steps"
        return step


def start(count, scene, targets=None):
    env = AuctionEnvironment(count)
    obs = env.reset_sparse(seed_pairs=[(int(a), int(b)) for a, b in scene[:, :2]])
    return Live(env, obs, Model.memory(count * 4), scene, targets)


def ab_check(model, old):
    """Same seeds and same actions through the db45a85 build and the fec546b build."""
    scene = scenes(510001, 128)
    data = settings(WarehouseFactory())
    pairs = [(int(a), int(b)) for a, b in scene[:, :2]]
    legacy, current = old.Batch(128, data), AuctionEnvironment(128).batch
    raw_old, raw_new = legacy.reset_sparse(0, pairs, []), current.reset_sparse(0, pairs, [])
    assert same(raw_old, raw_new), "reset differs"
    for step in range(11):
        # reset returns the raw batch; step returns (batch, reward, done, results).
        actions, _, _ = decide(AuctionEnvironment._view(raw_new if step == 0 else raw_new[0]),
                               Model.memory(512), scene, step, model)
        raw_old, raw_new = legacy.step(actions, True), current.step(actions, True)
        assert same(raw_old, raw_new), f"divergence at step {step}"
    return dict(rooms=128, steps=11, identical=True)


def fork_step_check(model, scene, reference, fork_step):
    count = scene.shape[0]
    original = start(count, scene, np.arange(count) % 4)
    for step in range(fork_step):
        original.plan(model, step)
        original.apply()
    original.plan(model, fork_step)
    live = original.live()
    entry = dict(step=fork_step, live=int(len(live)))
    if not len(live):
        entry["skipped"] = True
        return entry
    targets = live % 4
    step_actions = original.actions.copy()  # the fork-step decisions, kept before the parent moves on
    chosen = step_actions.ravel()[live * 4 + targets].copy()
    opening = original.obs
    twin_env = original.env.fork(live.tolist())
    other_env = original.env.fork(live.tolist())
    original.apply()
    piece, twin_seats = seats_of(live), seats_of(np.arange(len(live)))

    def branch(env, replacement):
        memory = tuple(m[piece].clone() for m in original.memory)
        memory[2][torch.arange(len(live)) * 4 + torch.from_numpy(targets.astype(np.int64)), 0] = torch.as_tensor(
            encode(replacement, fork_step), dtype=torch.float32)
        run = Live(env, None, memory, scene[live], targets)
        forced = step_actions[live].copy()
        forced[np.arange(len(live)), targets] = replacement
        run.apply(forced, memory)
        run.finish(model, fork_step + 1)
        return run

    # (a) Resubmitting the original action must replay every later observation, action,
    #     memory and settlement of the copied rooms.
    twin = branch(twin_env, chosen)
    original.finish(model, fork_step + 1)
    for offset, record in enumerate(twin.log):
        ref = original.log[fork_step + offset]
        assert np.array_equal(record["actions"], ref["actions"][live]), f"actions after step {fork_step}"
        mine, theirs = observe(record["obs"], twin_seats), observe(ref["obs"], piece)
        for key in mine:
            assert torch.equal(mine[key], theirs[key]), f"view {key} after step {fork_step}"
        assert np.array_equal(pack(record["obs"], twin_seats), pack(ref["obs"], piece)), f"items after step {fork_step}"
        for key in ("reward", "done"):
            assert np.array_equal(record[key], ref[key][live]), f"{key} after step {fork_step}"
        for key in ("winner", "price", "value", "rounds"):
            assert np.array_equal(record["metrics"][key], ref["metrics"][key][live]), f"{key} after step {fork_step}"
        assert np.array_equal(record["metrics"]["fees"], ref["metrics"]["fees"][live]), f"fees after step {fork_step}"
        for mine_state, theirs_state in zip(record["memory"], (m[piece] for m in ref["memory"])):
            assert torch.equal(mine_state, theirs_state), f"memory after step {fork_step}"
    assert np.array_equal(twin.net, original.net[live]), f"settlement after step {fork_step}"
    # (b) A different action in the copy must not disturb the parent, which must now
    #     reproduce the standalone reference game exactly.
    if fork_step % 2 == 0 and fork_step < 10:
        available = opening["dense"][live, targets, 15:23].astype(bool)
        # Skip a paid instrument; when the original skipped, use the first legal slot if any.
        replacement = np.where(chosen > 0, 0, np.where(available.any(1), np.argmax(available, axis=1) + 1, 0))
    else:
        minimum = np.asarray(opening["minimum"])[live, targets]
        replacement = np.where(chosen > minimum, minimum, 0)
    changed = np.flatnonzero(replacement != chosen)
    other = branch(other_env, replacement)
    assert np.array_equal(original.net, reference.net), f"parent settlement altered at step {fork_step}"
    for offset, record in enumerate(original.log):
        assert np.array_equal(record["actions"], reference.log[offset]["actions"]), f"parent actions at step {fork_step}"
        assert np.array_equal(record["reward"], reference.log[offset]["reward"]), f"parent rewards at step {fork_step}"
    moved = other.net[changed, targets[changed]] - original.net[live][changed, targets[changed]]
    entry.update(changed=int(len(changed)), twin_identical=True, parent_identical=True,
                 net_changed=int((moved != 0).sum()), mean_gain=float(moved.mean()) if len(moved) else None)
    return entry


def fork_checks(model):
    scene = scenes(510101, 64)
    reference = start(scene.shape[0], scene, np.arange(scene.shape[0]) % 4)
    reference.finish(model, 0)
    report = []
    for fork_step in range(10):
        report.append(fork_step_check(model, scene, reference, fork_step))
        print("fork step", report[-1], flush=True)
    return dict(rooms=int(scene.shape[0]), seed=510101, steps=report)


def main():
    started = time.time()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    build = native()
    folder = Path(build.__file__)
    old_path = OLD[0] if OLD else None
    old = None
    if old_path:
        # Both builds export PyInit__auction_batch; each file yields its own module object.
        spec = importlib.util.spec_from_file_location("_auction_batch", old_path)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
    tests = {}
    for label, command in (
            ("engine", [sys.executable, "-m", "unittest", "auction_engine.test_batch", "auction_engine.test_room",
                        "auction_engine.test_evaluate"]),
            ("simulator", [sys.executable, "-m", "unittest", "discover", "-s", "auction_sim"])):
        done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        tests[label] = dict(returncode=done.returncode, tail=(done.stderr or "")[-1500:])
        print(label, "tests", done.returncode, flush=True)
        if done.returncode:
            print((done.stderr or "")[-1500:], flush=True)
    model = policy()
    ab = ab_check(model, old) if old is not None else dict(skipped=True, reason="db45a85 build not found")
    print("ab", ab, flush=True)
    forks = fork_checks(model)
    report = dict(
        engine_commit="fec546b", previous_engine="db45a85",
        build_folder=folder.parent.name, build=folder.name,
        build_sha256=digest(folder) if folder.exists() else None,
        old_build_sha256=digest(old_path) if old_path and old_path.exists() else None,
        engine_sources={name: digest(ROOT / name) for name in ENGINE_FILES},
        backup={name: digest(ROOT / "auction_engine/backup_db45a85" / Path(name).name) for name in BACKUP
                if (ROOT / "auction_engine/backup_db45a85" / Path(name).name).exists()},
        python=sys.version.split()[0], torch=torch.__version__, numpy=np.__version__,
        tests=tests, ab_against_db45a85=ab, fork=forks, elapsed_seconds=round(time.time() - started, 1))
    (OUT / "engine_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(dict(tests={k: v["returncode"] for k, v in tests.items()}, ab=ab,
                          fork_steps=[(s["step"], s.get("twin_identical"), s.get("parent_identical"), s.get("changed"))
                                      for s in forks["steps"]],
                          elapsed=report["elapsed_seconds"])), flush=True)


if __name__ == "__main__":
    main()
