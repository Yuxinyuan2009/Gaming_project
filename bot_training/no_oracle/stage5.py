"""Shared stage-five constants, checkpoint loading, evaluation and locking helpers.

Everything here is derived from the stage-five plan: two batches of three A1 candidates,
four new internal opponent lines (X, Y for development; U, V for review), 2,048 scenes per
opponent group with four seat rotations, and separate random seed spaces per purpose.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from random import Random
import time

import numpy as np
import torch

import stage2
import stage4
from stage4 import (ENTRY_FEE, MAXIMUM, bootstrap_scene_means, game_arrays, interval,  # noqa: F401
                    scene_net, summary_metrics, write_json)
from model import Model
from train import ROOT

OUT = ROOT / "runs" / "stage5"
STAGE4 = ROOT / "runs" / "stage4"
BATCHES = {1: (6122101, 6122102, 6122103), 2: (6122104, 6122105, 6122106)}
CANDIDATES = (*BATCHES[1], *BATCHES[2])
DEVELOPMENT = (6122141, 6122142)      # X, Y: development opponents
REVIEW = (6122161, 6122162)           # U, V: review opponents, evaluated after the lock
BASE_SEEDS = (*CANDIDATES, *DEVELOPMENT, *REVIEW)
COLLECTION = (6121801, 6121802, 6121803, 6121821)  # stage-four lines, used only to fit the gain model
MILESTONES = (50176, 163840, 245760, 327680)
BASELINE_GAMES = 327680
CONTINUATION_GAMES = 163840
FINAL_GAMES = 491520
SCENES_PER_GROUP = 2048
ENGINE_COMMIT = "fec546b"
PREVIOUS_ENGINE = "db45a85"

# Independent random seed spaces per purpose. Stage four used 2026121801 + 1000 * {70, 80, 90, 95}.
SPLIT_BASE = 2026122101
SPLITS = dict(dev=1, review=2, test=3, additional=4, fit=5, enhance_dev=6, enhance_review=7)
LINEUPS = dict(hand=0, mixed=1, trained=2)
ADDITIONAL = dict(linear=0, strong=1)
EXTERNAL_LINEUPS = {
    "hand": ("estimate", "estimate", "fixed"),
    "mixed": ("estimate", "learned-100k-value", "learned-100k"),
    "trained": ("learned-100k", "learned-100k", "learned-100k"),
    "linear": ("linear", "learned-100k", "learned-100k"),
    "strong": ("bundle:information-bid-v3", "learned-100k", "estimate"),
}
MAIN_SCENES = 12288
ADDITIONAL_SCENES = 3072
BUNDLES = {"information-bid-v3": ROOT / "bot_training" / "information_bid" / "v3"}
INTERVENTIONS = ("I1", "I2", "I3", "I4", "I5", "P3")
BUNDLE_SEED = 27


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_once(path, value):
    """Timestamped record that must never be replaced; a second write is refused."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} already exists; locked records are never overwritten")
    record = dict(written_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), **value)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False, default=str) + "\n", encoding="utf8")
    tmp.replace(path)


def scene_seeds(split, group, count):
    source = Random(SPLIT_BASE + 1000 * SPLITS[split] + group)
    return np.array([[source.getrandbits(64) for _ in range(3)] for _ in range(count)], dtype=np.uint64)


def agent_name(seed, weight):
    if weight == "A0":
        return f"C-{seed}-{BASELINE_GAMES}"
    if weight == "A1":
        return f"C-{seed}-a1"
    if weight == "H":
        return f"C-{seed}-163840"
    if weight == "M":
        return f"C-{seed}-327680"
    raise ValueError(weight)


def checkpoint_path(agent):
    for folder in (OUT, STAGE4):
        if (folder / f"{agent}.pt").exists():
            return folder / f"{agent}.pt"
    raise FileNotFoundError(agent)


@lru_cache(maxsize=None)
def load_agent(agent):
    checkpoint = torch.load(checkpoint_path(agent), map_location="cpu", weights_only=True)
    result = Model(checkpoint["variant"], checkpoint["components"], checkpoint["auxiliary"])
    result.load_state_dict(checkpoint["model"])
    return result.eval().requires_grad_(False)


@lru_cache(maxsize=None)
def bundle_policy(name):
    """Load a frozen arena export exactly as the arena does; without weights the model would stay random."""
    from arena.policy import Policy
    folder = BUNDLES[name]
    return Policy(folder, BUNDLE_SEED, weights=folder / "weights.pt", clone=True)


def bundle_actions(obs, active, name):
    """Frozen arena-export opponent. It is deterministic and keeps no memory across steps."""
    from arena.runner import _select
    offsets = np.searchsorted(obs["owners"], np.arange(obs["dense"].shape[0] * 4 + 1))
    view = _select(obs, active, offsets)
    with torch.no_grad():
        _, out = bundle_policy(name).decide(view)
    return out["action"].cpu().numpy().astype(np.int64)


_BUILTIN_ACTIONS = stage2.external_actions


def external_actions(obs, active, name, rows, cols, scene, step, linear):
    if name.startswith("bundle:"):
        return bundle_actions(obs, active, name.split(":", 1)[1])
    return _BUILTIN_ACTIONS(obs, active, name, rows, cols, scene, step, linear)


def install_loader():
    # stage2.play resolves model(agent) and external_actions from its module namespace.
    stage2.model = load_agent
    stage2.external_actions = external_actions


def init_worker():
    torch.set_num_threads(1)
    install_loader()


def internal_lineup(phase, group, game_index):
    x, y = DEVELOPMENT if phase == "dev" else REVIEW
    xm, xh = agent_name(x, "M"), agent_name(x, "H")
    ym, yh = agent_name(y, "M"), agent_name(y, "H")
    if group == 0:
        return (xm, xm, xm)
    if group == 1:
        return (ym, ym, ym)
    if group == 2:
        lineup = [xm, xm, xm]
        lineup[game_index % 3] = yh
        return tuple(lineup)
    if group == 3:
        lineup = [ym, ym, ym]
        lineup[game_index % 3] = xh
        return tuple(lineup)
    raise ValueError(group)


def collection_lineup(group, game_index):
    """Stage 3.4: one line's M snapshot in two seats, the next line's H snapshot in one seat."""
    lines = COLLECTION
    m = agent_name(lines[group % 4], "M")
    h = agent_name(lines[(group + 1) % 4], "H")
    lineup = [m, m, m]
    lineup[game_index % 3] = h
    return tuple(lineup)


def lineups_for(spec, offset, count):
    if spec["kind"] == "internal":
        return [internal_lineup(spec["phase"], spec["group"], offset + i) for i in range(count)]
    if spec["kind"] == "collection":
        return [collection_lineup(spec["group"], offset + i) for i in range(count)]
    if spec["kind"] == "external":
        return [tuple(spec["lineup"])] * count
    raise ValueError(spec)


def run_chunk(task):
    import stage5_play  # imported here: stage5_play depends on this module's loaders
    scene, seats, spec, offset, requests = task
    install_loader()
    lineups = lineups_for(spec, offset, len(scene))
    results = []
    for request in requests:
        agent, config = request[0], request[1]
        intervention = request[2] if len(request) > 2 else None
        outcome = stage5_play.play(scene, seats, lineups, agent, config or {}, intervention=intervention)
        results.append(np.column_stack((outcome["net"], outcome["details"])).astype(np.int64))
    return results


def evaluate_spec(pool, split, group, scenes, spec, requests, chunk=128):
    base = scene_seeds(split, group, scenes)
    games = np.repeat(base, 4, axis=0)
    seats = np.arange(len(games), dtype=np.int64) % 4
    tasks = [(games[offset:offset + chunk], seats[offset:offset + chunk], spec, offset, requests)
             for offset in range(0, len(games), chunk)]
    pieces = list(pool.map(run_chunk, tasks, chunksize=1))
    return [np.concatenate([piece[k] for piece in pieces], axis=0) for k in range(len(requests))]


def scene_manifest(split, group, scenes):
    return scene_seeds(split, group, scenes)


SCENES = OUT / "scenes"


def record_scenes(name, split, group, scenes):
    """Persist the scene list of one evaluation so cross-set overlaps can be audited before the lock."""
    base = scene_seeds(split, group, scenes)
    path = SCENES / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        np.testing.assert_array_equal(np.load(path)["seeds"], base)
    else:
        np.savez_compressed(path, seeds=base, split=np.array(split), group=np.array(group))
    return base


def scene_overlap_report():
    """Warehouse/role seed pairs must not repeat across evaluation sets."""
    entries = {p.stem: np.load(p) for p in sorted(SCENES.glob("*.npz"))}
    pairs = {k: set(map(tuple, v["seeds"][:, :2].tolist())) for k, v in entries.items()}
    names = sorted(pairs)
    overlaps = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = len(pairs[a] & pairs[b])
            if shared:
                overlaps.append(dict(a=a, b=b, shared=shared))
    return dict(records={k: len(v) for k, v in pairs.items()}, cross_overlaps=overlaps,
                within_duplicates={k: int(len(entries[k]["seeds"]) - len(v)) for k, v in pairs.items()
                                   if len(entries[k]["seeds"]) != len(v)})


def paired_bootstrap(blocks, seed, n_boot=5000, budget=20_000_000):
    """Stratified paired bootstrap over scenes, synchronized across every column.

    blocks: one array per stratum, each (n_scenes, K) of per-scene statistics.
    Returns (n_boot, K): every replicate resamples scenes inside each stratum and averages strata.
    Replicates are drawn in row chunks so the temporary (rows, n_scenes, K) gather stays small;
    the random integers are consumed in the same order as a single full draw, so the result is
    identical to the unchunked version.
    """
    rng = np.random.default_rng(seed)
    total = np.zeros((n_boot, blocks[0].shape[1]))
    for arr in blocks:
        step = max(1, int(budget // (len(arr) * arr.shape[1])))
        for start in range(0, n_boot, step):
            size = min(step, n_boot - start)
            index = rng.integers(len(arr), size=(size, len(arr)))
            total[start:start + size] += arr[index].mean(1)
    return total / len(blocks)


def overlap(pairs_a, pairs_b):
    """Number of warehouse/role seed pairs shared by two scene lists."""
    a = set(map(tuple, np.asarray(pairs_a)[:, :2].tolist()))
    b = set(map(tuple, np.asarray(pairs_b)[:, :2].tolist()))
    return len(a & b)


def batch_of(seed):
    for batch, seeds in BATCHES.items():
        if seed in seeds:
            return batch
    raise ValueError(seed)


def weight_fingerprint(agent):
    path = checkpoint_path(agent)
    return dict(agent=agent, path=str(path.relative_to(ROOT)), sha256=sha256(path), bytes=path.stat().st_size)


def script_fingerprints():
    names = ("stage5.py", "stage5_train.py", "stage5_select.py", "stage5_export.py", "stage5_external.py",
             "stage5_report.py", "stage5_gain.py", "stage4.py", "stage4_train.py", "stage4_eval.py",
             "stage4_external.py", "stage4_export.py", "stage2.py", "train.py", "model.py")
    here = Path(__file__).resolve().parent
    return {name: sha256(here / name) for name in names if (here / name).exists()}


def versions():
    import pybind11
    import sys
    from auction_engine import native
    build = Path(native().__file__)
    return dict(engine_commit=ENGINE_COMMIT, previous_engine=PREVIOUS_ENGINE,
                build_folder=build.parent.name, build_sha256=sha256(build),
                engine_sources={name: sha256(ROOT / name) for name in (
                    "auction_engine/__init__.py", "auction_engine/bindings.cpp", "auction_engine/auction.h",
                    "auction_engine/evaluate.h", "auction_engine/battle_rng.h", "auction_engine/arena_stats.h")},
                python=sys.version.split()[0], torch=torch.__version__, numpy=np.__version__,
                pybind11=pybind11.__version__)
