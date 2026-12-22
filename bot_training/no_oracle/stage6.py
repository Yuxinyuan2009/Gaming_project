"""Shared stage-six constants, checkpoints, seeds, lineups and statistics helpers.

Stage six freezes the two stage-five enhanced exports (A1 median policy with the round-five
paid-instrument skip) and changes only the round-four active bid: original, raise or lower.
Everything here is derived from the stage-six plan based on engine commit 34fe83a.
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
import stage5
from model import Model
from train import ROOT

OUT = ROOT / "runs" / "stage6"
WEIGHTS = OUT / "weights"
FROZEN = ROOT / "bot_training" / "arena_models" / "member4"
ENGINE_COMMIT = "34fe83a"
PREVIOUS_ENGINE = "fec546b"
TARGETS = (6122102, 6122105)          # frozen B: batch-1 and batch-2 stage-five enhanced exports
FIT_LINES = (6121801, 6121802, 6121803, 6121821)
DEV_OPPONENTS = (6122101, 6122103)    # X, Y not selected in stage five
REVIEW_OPPONENTS = (6122104, 6122106)
MAX_BID = 10 ** 9
ENTRY_FEE = 20000
SPLIT_BASE = 2026122201
SPLITS = dict(fit=1, dev=2, review=3, hand=4, mixed=5, trained=6, strong_extra=7, linear=8)
FIT_SCENES = 16384
DEV_SCENES = 2048
REVIEW_SCENES = 2048
MAIN_SCENES = 12288
STRONG_EXTRA_SCENES = 12288
LINEAR_SCENES = 3072
MAIN_LINEUPS = ("hand", "mixed", "trained")
ALL_LINEUPS = ("hand", "mixed", "trained", "strong", "linear")
EXTERNAL_LINEUPS = {
    "hand": ("estimate", "estimate", "fixed"),
    "mixed": ("estimate", "learned-100k-value", "learned-100k"),
    "trained": ("learned-100k", "learned-100k", "learned-100k"),
    "strong": ("estimate", "bundle:information-bid-v3", "learned-100k"),
    "linear": ("linear", "learned-100k", "learned-100k"),
}
SCENE_SPLIT = {"hand": "hand", "mixed": "mixed", "trained": "trained", "strong": "strong_extra",
               "linear": "linear"}
BOOT_SEED = 2026122241
BOOT_N = 5000
LAMBDA = 0.01
SAMPLES_MIN = 256
N_ROLES, N_KITS, N_QUALITIES = 7, 12, 6


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n", encoding="utf8")
    tmp.replace(path)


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


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- scenes and opponents

def scene_seeds(split, group, count):
    source = Random(SPLIT_BASE + 1000 * SPLITS[split] + group)
    return np.array([[source.getrandbits(64) for _ in range(3)] for _ in range(count)], dtype=np.uint64)


def fit_lineup(group, scene_index):
    """Group g: the line's M=327,680 snapshot in two seats and the next line's H=245,760 in one."""
    m = f"C-{FIT_LINES[group]}-327680@sample"
    h = f"C-{FIT_LINES[(group + 1) % 4]}-245760@sample"
    lineup = [m, m, m]
    lineup[scene_index % 3] = h
    return tuple(lineup)


def internal_lineup(phase, group, scene_index):
    """Dev/review opponents: X=6122101/Y=6122103 (dev), X=6122104/Y=6122106 (review)."""
    x, y = (DEV_OPPONENTS if phase == "dev" else REVIEW_OPPONENTS)
    if group == 0:
        return (f"C-{x}-a1@sample",) * 3
    if group == 1:
        return (f"C-{y}-a1@sample",) * 3
    if group == 2:
        lineup = [f"C-{x}-a1@median", f"C-{x}-a1@median"]
        lineup.insert(scene_index % 3, f"C-{y}-327680@sample")
        return tuple(lineup)
    if group == 3:
        lineup = [f"C-{y}-a1@median", f"C-{y}-a1@median"]
        lineup.insert(scene_index % 3, f"C-{x}-327680@sample")
        return tuple(lineup)
    raise ValueError(group)


def lineups_for(spec, offset, count):
    """Lineups for game indices [offset, offset + count). Internal games rotate four seats per scene."""
    kind = spec["kind"]
    if kind == "fit":
        return [fit_lineup(spec["group"], offset + i) for i in range(count)]
    if kind == "internal":
        return [internal_lineup(spec["phase"], spec["group"], (offset + i) // 4) for i in range(count)]
    if kind == "external":
        return [tuple(spec["lineup"])] * count
    raise ValueError(spec)


def parse_agent(token):
    if token.startswith("C-"):
        stem, mode = token.split("@")
        return ("ckpt", stem, mode)
    if token.startswith("bundle:"):
        return ("bundle", token)
    return ("builtin", token)


@lru_cache(maxsize=None)
def load_agent(stem):
    path = WEIGHTS / f"{stem}.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    result = Model(checkpoint["variant"], checkpoint["components"], checkpoint["auxiliary"])
    result.load_state_dict(checkpoint["model"])
    return result.eval().requires_grad_(False)


def external_actions(obs, active, token, rows, cols, scene, step, linear):
    """Builtin, linear or frozen v3 actions; all deterministic functions of the public view."""
    if token.startswith("bundle:"):
        return stage5.bundle_actions(obs, active, token.split(":", 1)[1])
    return stage5._BUILTIN_ACTIONS(obs, active, token, rows, cols, scene, step, linear)


def require_install():
    # stage2.play resolves model(agent) and external_actions from its module namespace; unused here
    # but kept for any diagnostic call that still goes through stage2.
    stage2.model = lambda agent: load_agent(agent)
    stage2.external_actions = external_actions


# ---------------------------------------------------------------- historical scene audit

def historical_seed_pairs():
    """Every stage-four and stage-five evaluation scene pair, regenerated from their seed rules."""
    pairs = {}
    s4_splits = dict(dev=70, review=80, test=90, novel=95)
    s4_counts = dict(dev=(512, 4), review=(2048, 4), test=(6144, 3), novel=(1500, 1))
    for split, (count, groups) in s4_counts.items():
        for group in range(groups):
            source = Random(2026121801 + 1000 * s4_splits[split] + group)
            rows = [(source.getrandbits(64), source.getrandbits(64)) for _ in range(count)]
            pairs[f"stage4-{split}-group{group}"] = rows
    s5_splits = dict(dev=1, review=2, test=3, additional=4, fit=5, enhance_dev=6, enhance_review=7)
    s5 = dict(dev=(2048, 4), review=(2048, 4), test=(12288, 3), additional=(3072, 2), fit=(4096, 4),
              enhance_dev=(1024, 4), enhance_review=(2048, 4))
    for split, (count, groups) in s5.items():
        for group in range(groups):
            source = Random(2026122101 + 1000 * s5_splits[split] + group)
            rows = [(source.getrandbits(64), source.getrandbits(64)) for _ in range(count)]
            pairs[f"stage5-{split}-group{group}"] = rows
    return pairs


def scene_manifest():
    """The five independent stage-six external blocks plus internal fit/dev/review groups."""
    blocks = {}
    blocks["fit"] = [scene_seeds("fit", g, FIT_SCENES) for g in range(4)]
    blocks["dev"] = [scene_seeds("dev", g, DEV_SCENES) for g in range(4)]
    blocks["review"] = [scene_seeds("review", g, REVIEW_SCENES) for g in range(4)]
    blocks["external"] = {
        "hand": scene_seeds("hand", 0, MAIN_SCENES),
        "mixed": scene_seeds("mixed", 0, MAIN_SCENES),
        "trained": scene_seeds("trained", 0, MAIN_SCENES),
        "strong_extra": scene_seeds("strong_extra", 0, STRONG_EXTRA_SCENES),
        "linear": scene_seeds("linear", 0, LINEAR_SCENES),
    }
    return blocks


def pair_set(rows):
    return set(map(tuple, np.asarray(rows, dtype=np.uint64)[:, :2].tolist()))


def scene_audit():
    """No stage-six scene may repeat another stage-six scene or any historical stage-four/five scene.

    The registered pair is structural: the strong lineup reuses the mixed block for its first
    12,288 scenes. It is stored once (as the mixed block) and never repeated in another block.
    """
    manifest = scene_manifest()
    named = {}
    for g, arr in enumerate(manifest["fit"]):
        named[f"fit-group{g}"] = arr
    for g, arr in enumerate(manifest["dev"]):
        named[f"dev-group{g}"] = arr
    for g, arr in enumerate(manifest["review"]):
        named[f"review-group{g}"] = arr
    for name, arr in manifest["external"].items():
        named[f"external-{name}"] = arr
    pairs = {k: pair_set(v) for k, v in named.items()}
    report = dict(stage6_sets={k: dict(scenes=len(v), unique=len(pairs[k])) for k, v in named.items()},
                  internal_overlap=[], historical_overlap=[], historical_sets={})
    keys = sorted(pairs)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            shared = len(pairs[a] & pairs[b])
            if shared:
                report["internal_overlap"].append(dict(a=a, b=b, shared=shared))
    historical = historical_seed_pairs()
    union_hist = set()
    for name, rows in historical.items():
        s = set(rows)
        union_hist |= s
        report["historical_sets"][name] = len(s)
    for k in keys:
        shared = len(pairs[k] & union_hist)
        if shared:
            report["historical_overlap"].append(dict(stage6=k, shared=shared))
    report["historical_total"] = len(union_hist)
    report["ok"] = (not report["internal_overlap"] and not report["historical_overlap"]
                    and all(v["scenes"] == v["unique"] for v in report["stage6_sets"].values()))
    return report


# ---------------------------------------------------------------- resampling and intervals

def interval(values, alpha=.05):
    return [float(x) for x in np.quantile(values, [alpha / 2, 1 - alpha / 2])]


def resample_means(blocks, seed, n_boot=BOOT_N, budget=20_000_000):
    """For each block (n_scenes, K) draw n_boot scene-resampled means; one stream shared across blocks.

    Rows of replicates are generated in chunks so the gathered (rows, n_scenes, K) array stays small.
    """
    rng = np.random.default_rng(seed)
    out = []
    for arr in blocks:
        k = arr.shape[1]
        step = max(1, int(budget // max(1, len(arr) * k)))
        means = np.zeros((n_boot, k))
        for start in range(0, n_boot, step):
            size = min(step, n_boot - start)
            index = rng.integers(len(arr), size=(size, len(arr)))
            means[start:start + size] = arr[index].mean(1)
        out.append(means)
    return out


# ---------------------------------------------------------------- fingerprints and versions

def script_fingerprints():
    here = Path(__file__).resolve().parent
    names = ("stage6.py", "stage6_features.py", "stage6_play.py", "stage6_engine_check.py", "stage6_fit.py",
             "stage6_select.py", "stage6_export.py", "stage6_external.py", "stage6_report.py")
    names += ("stage5.py", "stage5_play.py", "stage5_export.py", "stage4.py", "stage4_train.py", "stage2.py",
              "train.py", "model.py")
    result = {name: sha256(here / name) for name in names if (here / name).exists()}
    for name in ("auction_engine/__init__.py", "auction_engine/bindings.cpp", "auction_engine/auction.h",
                 "auction_engine/arena_stats.h", "auction_engine/evaluate.h", "auction_engine/battle_rng.h",
                 "auction_sim/arena_obs.py", "auction_sim/arena/policy.py", "auction_sim/arena/runner.py",
                 "auction_sim/game.py", "auction_sim/effects.py", "auction_sim/warehouse.py"):
        result[name] = sha256(ROOT / name)
    return result


def versions():
    import pybind11
    import sys
    from auction_engine import native
    build = Path(native().__file__)
    return dict(engine_commit=ENGINE_COMMIT, previous_engine=PREVIOUS_ENGINE, build_folder=build.parent.name,
                build_sha256=sha256(build),
                python=sys.version.split()[0], torch=torch.__version__, numpy=np.__version__,
                pybind11=pybind11.__version__)


def weights_manifest():
    """Hashes of all copied checkpoints and the two frozen stage-five exports (model, config, weights)."""
    entries = {}
    for path in sorted(WEIGHTS.glob("*.pt")):
        entries[f"weights/{path.name}"] = sha256(path)
    for folder in sorted(FROZEN.glob("C-*")):
        for name in ("model.py", "config.json", "weights.pt"):
            entries[f"frozen/{folder.name}/{name}"] = sha256(folder / name)
    return entries
