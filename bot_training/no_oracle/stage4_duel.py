"""Head-to-head duels of stage-four strategies against existing repository strategies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time

import numpy as np
import torch

from stage4 import OUT, LEARNERS, write_json, interval, bootstrap_scene_means
from stage4_export import export as export_model
from train import ROOT
from arena.policy import import_checkpoint
from arena.runner import Runtime

DUEL = OUT / "duel"
DUEL_SEED = 2026121901
BUILTINS = (
    "estimate", "fixed", "learned-100k", "learned-round5", "learned-100k-value",
    "learned", "learned-v1", "learned-v2", "learned-v2-bid-v1", "learned-v2-bid-v2",
    "learned-v2-bid-v3", "learned-v2-bid-v5", "learned-v2-opponent",
    "learned-v2-trajectory",
)
LEGACY = (
    "old-E", "stage2-6121601", "stage2-6121602", "stage2-6121603",
    "stage3-6121601", "stage3-6121602", "stage3-6121603",
)
RIVALS = (*BUILTINS, "round45", "linear", *LEGACY)
LABELS = {
    "estimate": "手写估值竞价",
    "fixed": "恒出 1",
    "learned-100k": "learned-100k（10 万局估值 + 出价）",
    "learned-round5": "learned-round5（第五轮神经网络竞价）",
    "learned-100k-value": "learned-100k-value（10 万局估值 + 手写竞价）",
    "learned": "learned（默认 v2 估值 + v4 出价）",
    "learned-v1": "learned-v1（v1 估值 + 手写竞价）",
    "learned-v2": "learned-v2（v2 估值 + 手写竞价）",
    "learned-v2-bid-v1": "learned-v2-bid-v1",
    "learned-v2-bid-v2": "learned-v2-bid-v2",
    "learned-v2-bid-v3": "learned-v2-bid-v3",
    "learned-v2-bid-v5": "learned-v2-bid-v5",
    "learned-v2-opponent": "learned-v2-opponent",
    "learned-v2-trajectory": "learned-v2-trajectory",
    "round45": "round45（强化第四五轮组合）",
    "linear": "linear（联合训练线性 Bot）",
    "old-E": "old-E（第一阶段 E 版导出）",
    "stage2-6121601": "stage2-6121601（第二阶段候选导出）",
    "stage2-6121602": "stage2-6121602（第二阶段候选导出）",
    "stage2-6121603": "stage2-6121603（第二阶段候选导出）",
    "stage3-6121601": "stage3-6121601（第三阶段候选导出）",
    "stage3-6121602": "stage3-6121602（第三阶段候选导出）",
    "stage3-6121603": "stage3-6121603（第三阶段候选导出）",
}
WEIGHT_FILES = {
    "A0": "C-{seed}-327680.pt",
    "A1": "C-{seed}-a1.pt",
    "B": "C-{seed}-b.pt",
    "Beq": "C-{seed}-b-equalcpu.pt",
}


def variant_tag(variant):
    return variant.replace(":", "_")


def ensure_snapshot(folder, seed):
    folder = folder.resolve()
    snapshot = folder / "snapshot.pt"
    if not snapshot.exists():
        weights = folder / "weights.pt"
        if not weights.exists():
            raise FileNotFoundError(weights)
        snapshot.write_bytes(import_checkpoint(folder, seed, weights, resume=False))
    return snapshot


def variant_folder(seed, variant):
    weight, mode = variant.split(":")
    folder = OUT / "duel_models" / f"{seed}-{weight}-{mode}"
    if not (folder / "snapshot.pt").exists():
        if weight not in WEIGHT_FILES:
            raise ValueError(variant)
        checkpoint = OUT / WEIGHT_FILES[weight].format(seed=seed)
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        export_model(checkpoint, folder, mode)
        ensure_snapshot(folder, seed)
    return folder


def rival_spec(name, seed):
    if name in BUILTINS:
        return dict(builtin=name)
    if name == "linear":
        return dict(folder=str((ROOT / "bot_training/linear_arena").resolve()), seed=seed, weights=None)
    if name == "round45":
        return dict(folder=str((ROOT / "bot_training/round5/strengthened/arena_export").resolve()),
                    seed=seed, weights=None)
    if name in LEGACY:
        folder = OUT / "legacy_models" / name
        if not folder.exists():
            raise FileNotFoundError(folder)
        snapshot = ensure_snapshot(folder, seed)
        return dict(folder=str(folder), seed=seed, weights=str(snapshot))
    raise ValueError(f"Unknown rival {name}")


def init_worker():
    torch.set_num_threads(1)


def run_task(job):
    variant, seed, rival, scenarios, parallel = job
    torch.set_num_threads(1)
    folder = variant_folder(seed, variant)
    specs = {
        "new": dict(folder=str(folder), seed=seed, weights=str(folder / "snapshot.pt")),
        "rival": rival_spec(rival, seed),
        "anchor_base": dict(builtin="learned-100k"),
        "anchor_hand": dict(builtin="estimate"),
    }
    ids = ["new", "rival", "anchor_base", "anchor_hand"]
    lineups = [ids[-i:] + ids[:-i] for i in range(4)] * scenarios
    runtime = Runtime(specs)
    started = time.time()
    records = list(runtime.run(lineups, DUEL_SEED, set(), parallel))
    n = scenarios * 4
    if len(records) != n:
        raise RuntimeError(f"expected {n} records, got {len(records)}")
    fields = ("new_net", "rival_net", "new_win", "rival_win", "new_fee", "rival_fee",
              "rounds", "price")
    out = {name: np.zeros(n, dtype=np.int64) for name in fields}
    for i, record in enumerate(records):
        players = record["players"]
        ni, ri = players.index("new"), players.index("rival")
        winner = record["winner"]
        out["new_net"][i] = int(record["net"][ni])
        out["rival_net"][i] = int(record["net"][ri])
        out["new_win"][i] = int(winner == ni)
        out["rival_win"][i] = int(winner == ri)
        out["new_fee"][i] = int(record["fees"][ni])
        out["rival_fee"][i] = int(record["fees"][ri])
        out["rounds"][i] = int(record["rounds"])
        out["price"][i] = int(record["price"])
    path = DUEL / "raw" / f"{variant_tag(variant)}-{seed}-{rival}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(path)
    elapsed = time.time() - started
    return dict(variant=variant, seed=seed, rival=rival, seconds=elapsed,
                new_net=float(out["new_net"].mean()), rival_net=float(out["rival_net"].mean()),
                delta=float((out["new_net"] - out["rival_net"]).mean()))


def summarize(variants, rivals, seeds, scenarios, n_boot=5000, bootstrap_seed=2026121901):
    report = dict(duel_seed=DUEL_SEED, scenarios_per_rival=int(scenarios), rotations=4,
                  games_per_seed_per_rival=int(scenarios * 4),
                  games_per_rival=int(scenarios * 4 * len(seeds)),
                  training_seeds=list(seeds), variants=list(variants), rivals=list(rivals),
                  labels=LABELS, methodology=(
                      "每场对局四席为 [待测策略, 对手, learned-100k 锚点, estimate 锚点]，"
                      "每个新场景旋转四次座位。每训练种子、每对手 1,500 场景 × 4 = 6,000 局；"
                      "同一场景、同一训练种子下直接配对相减。汇总区间按场景同步重采样 5,000 次，"
                      "先对四次座位轮换取场景均值，再合并三个训练种子。"), results={})
    for variant in variants:
        entry = {}
        for rival in rivals:
            delta_seed = []
            arrays = {}
            for seed in seeds:
                path = DUEL / "raw" / f"{variant_tag(variant)}-{seed}-{rival}.npz"
                with np.load(path) as f:
                    arrays[seed] = {k: f[k] for k in f.files}
                a = arrays[seed]
                new_scene = a["new_net"].reshape(scenarios, 4).mean(1)
                rival_scene = a["rival_net"].reshape(scenarios, 4).mean(1)
                delta_seed.append(new_scene - rival_scene)
            delta = np.stack(delta_seed, axis=1)  # scenarios x seeds
            boot = bootstrap_scene_means([delta[:, :, None]], seed=bootstrap_seed, n_boot=n_boot)
            per_seed = {}
            for k, seed in enumerate(seeds):
                a = arrays[seed]
                per_seed[str(seed)] = dict(
                    new_net=float(a["new_net"].mean()),
                    rival_net=float(a["rival_net"].mean()),
                    gain=float(delta[:, k].mean()),
                    ci95=interval(boot[:, k, 0]),
                    new_win_rate=float(a["new_win"].mean()),
                    rival_win_rate=float(a["rival_win"].mean()),
                    new_fee=float(a["new_fee"].mean()),
                    rival_fee=float(a["rival_fee"].mean()),
                    new_median_net=float(np.median(a["new_net"])),
                    rival_median_net=float(np.median(a["rival_net"])),
                )
            pooled = dict(
                new_net=float(np.mean([v["new_net"] for v in per_seed.values()])),
                rival_net=float(np.mean([v["rival_net"] for v in per_seed.values()])),
                gain=float(delta.mean()),
                ci95=interval(boot[:, -1, 0]),
                new_win_rate=float(np.mean([v["new_win_rate"] for v in per_seed.values()])),
                rival_win_rate=float(np.mean([v["rival_win_rate"] for v in per_seed.values()])),
                new_fee=float(np.mean([v["new_fee"] for v in per_seed.values()])),
                rival_fee=float(np.mean([v["rival_fee"] for v in per_seed.values()])),
                positive_seeds=int(sum(v["gain"] > 0 for v in per_seed.values())),
                bootstrap_draws=int(n_boot),
            )
            entry[rival] = dict(label=LABELS.get(rival, rival), pooled=pooled, seeds=per_seed)
        report["results"][variant] = entry
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", default="A0:sample")
    parser.add_argument("--rivals", default="all")
    parser.add_argument("--scenarios", type=int, default=1500)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--parallel", type=int, default=128)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    variants = [v for v in args.variants.split(",") if v]
    rivals = list(RIVALS) if args.rivals == "all" else [r for r in args.rivals.split(",") if r]
    for rival in rivals:
        if rival not in RIVALS:
            raise ValueError(f"unknown rival {rival}")
    for variant in variants:
        weight, mode = variant.split(":")
        if weight not in WEIGHT_FILES or mode not in ("sample", "median"):
            raise ValueError(variant)
    DUEL.mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        # Prepare exported new models and legacy snapshots before parallel workers touch them.
        for seed in LEARNERS:
            for variant in variants:
                variant_folder(seed, variant)
            for rival in rivals:
                if rival in LEGACY or rival not in BUILTINS:
                    try:
                        rival_spec(rival, seed)
                    except Exception:
                        if rival in ("linear", "round45"):
                            continue
                        raise
        jobs = []
        for variant in variants:
            for seed in LEARNERS:
                for rival in rivals:
                    path = DUEL / "raw" / f"{variant_tag(variant)}-{seed}-{rival}.npz"
                    if args.skip_existing and path.exists():
                        continue
                    jobs.append((variant, seed, rival, args.scenarios, args.parallel))
        print(f"duel jobs: {len(jobs)}", flush=True)
        started = time.time()
        with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
            for i, result in enumerate(pool.map(run_task, jobs, chunksize=1), 1):
                print(f"[{i}/{len(jobs)}] {result['variant']} seed={result['seed']} "
                      f"rival={result['rival']} new={result['new_net']:.0f} "
                      f"rival={result['rival_net']:.0f} delta={result['delta']:+.0f} "
                      f"({result['seconds']:.1f}s)", flush=True)
        print("duel training/eval tasks finished", round(time.time() - started, 1), flush=True)
    report = summarize(variants, rivals, LEARNERS, args.scenarios)
    write_json(DUEL / "summary.json", report)
    write_json(ROOT / "bot_training" / "reports" / "no_oracle_stage4_duel.json", report)
    print("summary written", flush=True)


if __name__ == "__main__":
    main()
