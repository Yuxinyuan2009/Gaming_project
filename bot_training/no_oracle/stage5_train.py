"""Train the stage-five C lines without Oracle: A0 bases for every seed, A1 continuations for candidates.

The configuration is the stage-four one (stage4_train.py): random initialisation, Deep Sets per
item, a 64-unit GRU, one Torch thread per process, 128 rooms, a PPO update every 512 games,
3 PPO epochs, Adam 0.0003, clip 0.8-1.2, Huber value loss, pure self-play with shared weights.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
import time

import numpy as np
import torch

from stage5 import BASELINE_GAMES, FINAL_GAMES, OUT, batch_of
from stage4_train import (BATCH, MILESTONES, ROOMS, THREADS, count_steps, restore, save_checkpoint,
                          write_json)
from train import AuctionEnvironment, Model, observe, optimize, rollout, subset, update_memory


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
    if resume and latest.exists():
        restore(latest, model, optimizer, rng)
        checkpoint = torch.load(latest, map_location="cpu", weights_only=False)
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
            extra = dict(kind="A1", base_games=BASELINE_GAMES, batch=batch_of(seed))
            save_checkpoint(latest, model, optimizer, rng, games_done, seed, diagnostics, extra)
            save_checkpoint(OUT / f"C-{seed}-a1.pt", model, optimizer, rng, games_done, seed,
                            diagnostics, extra)
            side = dict(seed=seed, games=games_done, incremental_games=games_done - BASELINE_GAMES,
                        cpu_seconds=elapsed_cpu, wall_seconds=elapsed_wall,
                        room_steps=steps, trainable_actions=actions)
            write_json(side_path, side)
            print("a1", seed, games_done, "cpu", round(elapsed_cpu, 1),
                  "wall", round(elapsed_wall, 1), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("base", "a1"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--games", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "base":
        train_base(args.seed, args.games or BASELINE_GAMES, args.resume)
    else:
        train_a1(args.seed, args.games or FINAL_GAMES, args.resume)


if __name__ == "__main__":
    main()
