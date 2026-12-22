"""Train stage-four C checkpoints and the A1 / B continuations without Oracle."""
import argparse
from collections import Counter
import json
import time
from pathlib import Path
from random import Random

import numpy as np
import torch

from train import (AuctionEnvironment, Model, money, observe, optimize, rollout,
                   subset, update_memory)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "stage4"
LEARNERS = (6121801, 6121802, 6121803)
SPARRING = 6121821
DEVELOPMENT = (6121841, 6121842)
REVIEW = (6121861, 6121862)
BASE_SEEDS = (*LEARNERS, SPARRING, *DEVELOPMENT, *REVIEW)
MILESTONES = (50176, 163840, 245760, 327680)
BASELINE_GAMES = 327680
CONTINUATION_GAMES = 163840
FINAL_GAMES = BASELINE_GAMES + CONTINUATION_GAMES
ROOMS = 128
BATCH = 512
THREADS = 1


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def save_checkpoint(path, model, optimizer, rng, games, seed, diagnostics, extra=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    state = dict(
        model=model.state_dict(),
        optimizer=optimizer.state_dict(),
        random=rng.getstate(),
        torch_rng=torch.get_rng_state(),
        snapshots=[],
        games=games,
        variant="C",
        value_loss="huber",
        auxiliary=False,
        components=1,
        seed=seed,
        diagnostics=dict(diagnostics),
        best=float("-inf"),
    )
    if extra:
        state.update(extra)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def restore(path, model, optimizer, rng):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    rng.setstate(checkpoint["random"])
    torch.set_rng_state(checkpoint["torch_rng"])
    return checkpoint


def count_steps(samples):
    return sum(stats[f"end_{turn}"] * min(2 * turn, 11)
               for _, _, stats in samples for turn in range(1, 7))


def train_base(seed, games=BASELINE_GAMES, resume=False):
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(THREADS)
    torch.manual_seed(seed)
    rng = Random(seed)
    env = AuctionEnvironment(ROOMS)
    model = Model("C", 1, False)
    with torch.no_grad():
        initial = env.reset_sparse(seed_pairs=[(i, i + ROOMS) for i in range(ROOMS)])
        model(observe(initial, np.arange(ROOMS * 4)), Model.memory(ROOMS * 4))
    optimizer = torch.optim.Adam(model.parameters(), lr=.0003)
    diagnostics = Counter()
    games_done = 0
    cpu, wall, steps, actions = 0., 0., 0, 0
    main_path = OUT / f"C-{seed}.pt"
    if resume and main_path.exists():
        checkpoint = restore(main_path, model, optimizer, rng)
        games_done = int(checkpoint["games"])
        diagnostics.update(checkpoint["diagnostics"])
        side = json.loads((OUT / f"C-{seed}.train.json").read_text()) if (OUT / f"C-{seed}.train.json").exists() else {}
        cpu, wall = side.get("cpu_seconds", 0.), side.get("wall_seconds", 0.)
        steps, actions = side.get("room_steps", 0), side.get("trainable_actions", 0)
        print("resume", seed, games_done, flush=True)
    if games_done >= games:
        return
    start_cpu, start_wall = time.process_time(), time.monotonic()
    for round_games in range(games_done + BATCH, games + 1, BATCH):
        blocks = [rollout(env, model, [], rng, ROOMS, False) for _ in range(BATCH // ROOMS)]
        optimize(model, optimizer, blocks, rng, ROOMS, "huber")
        for _, _, stats in blocks:
            diagnostics.update(stats)
        steps += count_steps(blocks)
        actions += sum(len(step[0]) for tape, _, _ in blocks for step in tape)
        games_done = round_games
        elapsed_cpu = cpu + time.process_time() - start_cpu
        elapsed_wall = wall + time.monotonic() - start_wall
        if round_games == 50176 or round_games % 5120 == 0 or round_games == games:
            save_checkpoint(main_path, model, optimizer, rng, games_done, seed, diagnostics)
            side = dict(seed=seed, games=games_done, cpu_seconds=elapsed_cpu, wall_seconds=elapsed_wall,
                        room_steps=steps, trainable_actions=actions, milestones=list(MILESTONES))
            write_json(OUT / f"C-{seed}.train.json", side)
            print("base", seed, games_done, "cpu", round(elapsed_cpu, 1),
                  "wall", round(elapsed_wall, 1), flush=True)
        if round_games in MILESTONES:
            save_checkpoint(OUT / f"C-{seed}-{round_games}.pt", model, optimizer, rng,
                            games_done, seed, diagnostics)
            print("milestone", seed, round_games, flush=True)


def train_a1(seed, target=FINAL_GAMES, resume=False):
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(THREADS)
    base_path = OUT / f"C-{seed}-{BASELINE_GAMES}.pt"
    if not base_path.exists():
        raise FileNotFoundError(base_path)
    model = Model("C", 1, False)
    optimizer = torch.optim.Adam(model.parameters(), lr=.0003)
    rng = Random()
    latest = OUT / f"A1-{seed}-latest.pt"
    side_path = OUT / f"A1-{seed}.json"
    games_done = BASELINE_GAMES
    cpu, wall, steps, actions = 0., 0., 0, 0
    diagnostics = Counter()
    checkpoint = None
    if resume and latest.exists():
        checkpoint = restore(latest, model, optimizer, rng)
        games_done = int(checkpoint["games"])
        diagnostics.update(checkpoint["diagnostics"])
        if side_path.exists():
            side = json.loads(side_path.read_text())
            cpu, wall = side.get("cpu_seconds", 0.), side.get("wall_seconds", 0.)
            steps, actions = side.get("room_steps", 0), side.get("trainable_actions", 0)
        print("resume a1", seed, games_done, flush=True)
    else:
        checkpoint = restore(base_path, model, optimizer, rng)
        print("a1 start", seed, checkpoint["games"], flush=True)
    env = AuctionEnvironment(ROOMS)
    start_cpu, start_wall = time.process_time(), time.monotonic()
    for round_games in range(games_done + BATCH, target + 1, BATCH):
        blocks = [rollout(env, model, [], rng, ROOMS, False) for _ in range(BATCH // ROOMS)]
        optimize(model, optimizer, blocks, rng, ROOMS, "huber")
        for _, _, stats in blocks:
            diagnostics.update(stats)
        steps += count_steps(blocks)
        actions += sum(len(step[0]) for tape, _, _ in blocks for step in tape)
        games_done = round_games
        elapsed_cpu = cpu + time.process_time() - start_cpu
        elapsed_wall = wall + time.monotonic() - start_wall
        if round_games % 5120 == 0 or round_games == target:
            extra = dict(kind="A1", base_games=BASELINE_GAMES)
            save_checkpoint(latest, model, optimizer, rng, games_done, seed, diagnostics, extra)
            save_checkpoint(OUT / f"C-{seed}-a1.pt", model, optimizer, rng, games_done, seed,
                            diagnostics, extra)
            side = dict(seed=seed, games=games_done, incremental_games=games_done - BASELINE_GAMES,
                        cpu_seconds=elapsed_cpu, wall_seconds=elapsed_wall,
                        room_steps=steps, trainable_actions=actions)
            write_json(side_path, side)
            print("a1", seed, games_done, "cpu", round(elapsed_cpu, 1),
                  "wall", round(elapsed_wall, 1), flush=True)


@torch.no_grad()
def mixed_rollout(env, model, frozen, sparring_rng, frozen_gen, rng, size=ROOMS):
    """One 128-room batch: 64 pure self-play rooms and 64 rooms with one frozen seat."""
    # Room seeds come only from the shared rng stream, so they match A1 exactly.
    obs = env.reset_sparse(seed_pairs=[(rng.getrandbits(64), rng.getrandbits(64))
                                       for _ in range(size)])
    seats_count = size * 4
    assignment = np.zeros(size, dtype=np.int64)
    frozen_seat = np.full(size, -1, dtype=np.int64)
    order = list(range(size))
    sparring_rng.shuffle(order)
    mixed = order[:size // 2]
    for rank, room in enumerate(mixed):
        assignment[room] = 1 if rank < size // 4 else 2
        frozen_seat[room] = sparring_rng.randrange(4)
    flat_assignment = np.empty(seats_count, dtype=np.int64)
    for room in range(size):
        base = room * 4
        flat_assignment[base:base + 4] = 0
        if assignment[room]:
            flat_assignment[base + frozen_seat[room]] = assignment[room]
    memory = Model.memory(seats_count)
    tape = []
    net = np.zeros((size, 4))
    stats = Counter()
    frozen_actions = 0
    frozen_cpu = 0.
    while True:
        active = obs["dense"][:, :, 0].astype(bool).ravel()
        actions = np.zeros(seats_count, np.int64)
        current = np.flatnonzero(active & (flat_assignment == 0))
        if len(current):
            view = observe(obs, current)
            seats = torch.from_numpy(current)
            action, state, latent, logp, _, value, _ = model(view, subset(memory, seats))
            actions[current] = action.numpy()
            memory = update_memory(memory, seats, state)
            turn = view["dense"][:, 2].long()
            instrument = view["dense"][:, 1].bool()
            labels = torch.zeros(len(seats), 3)
            mask = torch.zeros_like(labels, dtype=torch.bool)
            tape.append((seats, view, latent, logp, value, labels, mask))
            for r in range(1, 7):
                selected = (turn == r) & ~instrument
                stats[f"bids_{r}"] += int(selected.sum())
                stats[f"pass_{r}"] += int((selected & (action == 0)).sum())
                stats[f"minimum_{r}"] += int((selected & (action == view["minimum"])).sum())
                stats[f"cap_{r}"] += int((selected & (action == 10**9)).sum())
            stats["instruments"] += int((instrument & (action > 0)).sum())
        for policy_id, frozen_model in zip((1, 2), frozen):
            indices = np.flatnonzero(active & (flat_assignment == policy_id))
            if not len(indices):
                continue
            started = time.process_time()
            with torch.no_grad():
                view = observe(obs, indices)
                seats = torch.from_numpy(indices)
                draws = torch.rand((len(indices), 4), generator=frozen_gen).clamp(1e-7, 1 - 1e-7)
                action, state, _, _, _, _, _ = frozen_model(
                    view, subset(memory, seats), uniforms=draws, inference="sample")
                memory = update_memory(memory, seats, state)
                actions[indices] = action.numpy()
                frozen_actions += len(indices)
            frozen_cpu += time.process_time() - started
        obs, reward, done, metrics = env.step_sparse(actions.reshape(size, 4))
        net += reward
        settled = metrics["rounds"] > 0
        stats["no_sale"] += int((settled & (metrics["price"] == 0)).sum())
        stats["fees"] += int(metrics["fees"][settled].sum())
        for turn in range(1, 7):
            stats[f"end_{turn}"] += int((metrics["rounds"] == turn).sum())
        if done.all():
            break
    return (tape, torch.tensor(net.ravel() / 1e6, dtype=torch.float32),
            stats, frozen_actions, frozen_cpu)


def load_frozen(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = Model("C", 1, False)
    model.load_state_dict(checkpoint["model"])
    return model.eval().requires_grad_(False)


def train_b(seed, target=FINAL_GAMES, resume=False):
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(THREADS)
    base_path = OUT / f"C-{seed}-{BASELINE_GAMES}.pt"
    if not base_path.exists():
        raise FileNotFoundError(base_path)
    frozen_paths = [OUT / f"C-{SPARRING}-245760.pt", OUT / f"C-{SPARRING}-327680.pt"]
    for path in frozen_paths:
        if not path.exists():
            raise FileNotFoundError(path)
    frozen = tuple(load_frozen(path) for path in frozen_paths)
    model = Model("C", 1, False)
    optimizer = torch.optim.Adam(model.parameters(), lr=.0003)
    rng = Random()
    sparring_rng = Random(f"stage4-sparring-{seed}")
    frozen_gen = torch.Generator()
    frozen_gen.manual_seed((seed * 6364136223846793005 + 1442695040888963407) & ((1 << 63) - 1))
    latest = OUT / f"B-{seed}-latest.pt"
    side_path = OUT / f"B-{seed}.json"
    games_done = BASELINE_GAMES
    cpu, wall, steps, actions, frozen_actions, frozen_cpu = 0., 0., 0, 0, 0, 0.
    diagnostics = Counter()
    equal_saved = False
    equal_games = None
    if resume and latest.exists():
        checkpoint = restore(latest, model, optimizer, rng)
        games_done = int(checkpoint["games"])
        diagnostics.update(checkpoint["diagnostics"])
        sparring_rng.setstate(checkpoint["sparring_random"])
        frozen_gen.set_state(checkpoint["frozen_gen"])
        if side_path.exists():
            side = json.loads(side_path.read_text())
            cpu, wall = side.get("cpu_seconds", 0.), side.get("wall_seconds", 0.)
            steps, actions = side.get("room_steps", 0), side.get("trainable_actions", 0)
            frozen_actions = side.get("frozen_actions", 0)
            frozen_cpu = side.get("frozen_cpu_seconds", 0.)
        print("resume b", seed, games_done, flush=True)
    else:
        restore(base_path, model, optimizer, rng)
        print("b start", seed, BASELINE_GAMES, flush=True)
    a1_path = OUT / f"A1-{seed}.json"
    if not a1_path.exists():
        raise FileNotFoundError(f"A1 timing is required for the equal-CPU checkpoint: {a1_path}")
    a1_cpu = float(json.loads(a1_path.read_text())["cpu_seconds"])
    env = AuctionEnvironment(ROOMS)
    start_cpu, start_wall = time.process_time(), time.monotonic()

    def save_b(path, kind):
        extra = dict(kind=kind, base_games=BASELINE_GAMES,
                     sparring_random=sparring_rng.getstate(), frozen_gen=frozen_gen.get_state())
        save_checkpoint(path, model, optimizer, rng, games_done, seed, diagnostics, extra)

    def state_record(elapsed_cpu, elapsed_wall):
        return dict(seed=seed, games=games_done, incremental_games=games_done - BASELINE_GAMES,
                    cpu_seconds=elapsed_cpu, wall_seconds=elapsed_wall,
                    room_steps=steps, trainable_actions=actions,
                    frozen_actions=frozen_actions, frozen_cpu_seconds=frozen_cpu,
                    a1_incremental_cpu_seconds=a1_cpu)

    def maybe_equal(elapsed_cpu, elapsed_wall):
        nonlocal equal_saved, equal_games
        if not equal_saved and elapsed_cpu >= a1_cpu:
            save_b(OUT / f"C-{seed}-b-equalcpu.pt", "B-equalcpu")
            record = state_record(elapsed_cpu, elapsed_wall)
            record.update(games_at_cpu_budget=games_done, target_cpu_seconds=a1_cpu)
            write_json(OUT / f"B-{seed}-equalcpu.json", record)
            equal_saved = True
            equal_games = games_done
            print("equal-cpu", seed, games_done, round(elapsed_cpu, 1), "target", round(a1_cpu, 1),
                  flush=True)

    for round_games in range(games_done + BATCH, target + 1, BATCH):
        results = [mixed_rollout(env, model, frozen, sparring_rng, frozen_gen, rng, ROOMS)
                   for _ in range(BATCH // ROOMS)]
        blocks = [(tape, rewards, stats) for tape, rewards, stats, _, _ in results]
        optimize(model, optimizer, blocks, rng, ROOMS, "huber")
        for _, _, stats, f_actions, f_cpu in results:
            diagnostics.update(stats)
            frozen_actions += f_actions
            frozen_cpu += f_cpu
        steps += count_steps(blocks)
        actions += sum(len(step[0]) for tape, _, _, _, _ in results for step in tape)
        games_done = round_games
        elapsed_cpu = cpu + time.process_time() - start_cpu
        elapsed_wall = wall + time.monotonic() - start_wall
        maybe_equal(elapsed_cpu, elapsed_wall)
        if round_games % 5120 == 0 or round_games == target:
            save_b(latest, "B")
            save_b(OUT / f"C-{seed}-b.pt", "B")
            write_json(side_path, state_record(elapsed_cpu, elapsed_wall))
            print("b", seed, games_done, "cpu", round(elapsed_cpu, 1),
                  "wall", round(elapsed_wall, 1), flush=True)
    # If B finished the prescribed games before reaching A1's CPU budget, continue
    # to the equal-CPU target and report that checkpoint separately.
    if not equal_saved:
        while not equal_saved:
            results = [mixed_rollout(env, model, frozen, sparring_rng, frozen_gen, rng, ROOMS)
                       for _ in range(BATCH // ROOMS)]
            blocks = [(tape, rewards, stats) for tape, rewards, stats, _, _ in results]
            optimize(model, optimizer, blocks, rng, ROOMS, "huber")
            for _, _, stats, f_actions, f_cpu in results:
                diagnostics.update(stats)
                frozen_actions += f_actions
                frozen_cpu += f_cpu
            steps += count_steps(blocks)
            actions += sum(len(step[0]) for tape, _, _, _, _ in results for step in tape)
            games_done += BATCH
            elapsed_cpu = cpu + time.process_time() - start_cpu
            elapsed_wall = wall + time.monotonic() - start_wall
            save_b(OUT / f"B-{seed}-latest.pt", "B-extra")
            maybe_equal(elapsed_cpu, elapsed_wall)
        side = state_record(elapsed_cpu, elapsed_wall)
        side["main_games"] = target
        side["extra_games_after_main"] = games_done - target
        write_json(side_path, side)
    if equal_games is not None and not (OUT / f"B-{seed}-equalcpu.json").exists():
        # Defensive: normally written at the crossing update.
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("base", "a1", "b"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--games", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "base":
        target = args.games if args.games is not None else BASELINE_GAMES
        train_base(args.seed, target, args.resume)
    elif args.mode == "a1":
        target = args.games if args.games is not None else FINAL_GAMES
        train_a1(args.seed, target, args.resume)
    else:
        target = args.games if args.games is not None else FINAL_GAMES
        train_b(args.seed, target, args.resume)


if __name__ == "__main__":
    main()
