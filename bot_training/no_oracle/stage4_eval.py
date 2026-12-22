"""Stage-four internal development screening, independent review and lock."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import time

import numpy as np

from stage4 import (OUT, LEARNERS, MODES, WEIGHTS, agent_name, bootstrap_scene_means,
                    combo_name, compare_from_scene_means, evaluate_spec, init_worker,
                    install_loader, interval, scene_net, write_json)

BASE_COMBO = "A0:sample"
DEV_COMBOS = [combo_name(weight, mode) for weight in WEIGHTS for mode in MODES]
ATTRIBUTION_PAIRS = [
    ("A1:sample", "A0:sample"), ("A1:median", "A0:median"),
    ("B:sample", "A1:sample"), ("B:median", "A1:median"),
    ("A0:median", "A0:sample"), ("A1:median", "A1:sample"), ("B:median", "B:sample"),
    ("Beq:sample", "A1:sample"), ("Beq:median", "A1:median"),
    ("Beq:sample", "A0:sample"), ("Beq:median", "A0:median"),
]


def requests_for(combos):
    requests = []
    for seed in LEARNERS:
        for combo in combos:
            weight, mode = combo.split(":")
            requests.append((agent_name(seed, weight), {"inference": mode}))
    return requests


def evaluate_internal(pool, phase, scenes, combos, workers_requests):
    results = {}
    for group in range(4):
        spec = dict(kind="internal", phase=phase, group=group)
        arrays = evaluate_spec(pool, phase, group, scenes, spec, workers_requests)
        lookup = {}
        for (seed, combo), columns in zip([(seed, combo) for seed in LEARNERS for combo in combos],
                                          arrays, strict=True):
            lookup.setdefault(seed, {})[combo] = columns
        results[group] = lookup
        np.savez_compressed(OUT / phase / f"group{group}.npz",
                            **{f"{seed}_{combo.replace(':', '_')}": columns
                               for seed, values in lookup.items()
                               for combo, columns in values.items()})
        print(phase, "group", group,
              {seed: {c: round(float(v[c][:, 0].mean())) for c in combos}
               for seed, v in lookup.items()}, flush=True)
    return results


def selection_report(results, combos, scenes):
    candidates = [combo for combo in combos if combo != BASE_COMBO]
    report = dict(split="dev", scenes_per_group=scenes, combos=combos, baseline=BASE_COMBO,
                  stats={}, candidates={})
    for combo in combos:
        entries = {}
        for seed in LEARNERS:
            entries[str(seed)] = {}
            for group in range(4):
                entries[str(seed)][str(group)] = float(
                    results[group][seed][combo][:, 0].mean())
        report["stats"][combo] = entries
    for combo in candidates:
        delta = {str(seed): {} for seed in LEARNERS}
        for seed in LEARNERS:
            for group in range(4):
                difference = results[group][seed][combo][:, 0] - results[group][seed][BASE_COMBO][:, 0]
                delta[str(seed)][str(group)] = float(difference.mean())
        seed_delta = {str(seed): float(np.mean(list(delta[str(seed)].values()))) for seed in LEARNERS}
        group_delta = {str(group): float(np.mean([delta[str(seed)][str(group)] for seed in LEARNERS]))
                       for group in range(4)}
        total = float(np.mean([delta[str(seed)][str(group)]
                               for seed in LEARNERS for group in range(4)]))
        positive_seeds = sum(value > 0 for value in seed_delta.values())
        positive_groups = sum(value > 0 for value in group_delta.values())
        passed = positive_seeds >= 2 and positive_groups >= 3 and total > 0
        report["candidates"][combo] = dict(
            delta=delta, seed_delta=seed_delta, group_delta=group_delta, total_delta=total,
            positive_seeds=int(positive_seeds), positive_groups=int(positive_groups), passed=bool(passed))
    passing = [combo for combo in candidates if report["candidates"][combo]["passed"]]
    passing.sort(key=lambda combo: report["candidates"][combo]["total_delta"], reverse=True)
    report["challenger"] = passing[0] if passing else None
    report["selection_rule"] = "positive in >=2 training seeds, >=3 opponent groups and total > 0; highest total delta"
    return report


def attribution_report(results, combos, scenes, seed_offset=0):
    available = [combo for combo in combos if all(combo in results[g][seed] for g in range(4)
                                                  for seed in LEARNERS)]
    if not available:
        return {}
    indices = {combo: i for i, combo in enumerate(available)}
    scene_means = []
    for group in range(4):
        layers = []
        for seed in LEARNERS:
            layers.append(np.stack([scene_net(results[group][seed][combo], scenes)
                                    for combo in available], axis=1))
        scene_means.append(np.stack(layers, axis=1))
    output = {}
    for treatment, baseline in ATTRIBUTION_PAIRS:
        if treatment not in indices or baseline not in indices:
            continue
        output[f"{treatment}_minus_{baseline}"] = compare_from_scene_means(
            scene_means, indices[treatment], indices[baseline],
            seed=2026121801 + seed_offset)
    return output


def review_gate(pool, challenger, scenes, bootstrap_seed=2026121801, n_boot=5000):
    combos = [BASE_COMBO, challenger]
    requests = requests_for(combos)
    results = evaluate_internal(pool, "review", scenes, combos, requests)
    # Per-scene paired differences, synchronized across training seeds.
    diff_blocks = []
    for group in range(4):
        per_seed = []
        for seed in LEARNERS:
            treatment = scene_net(results[group][seed][challenger], scenes)
            baseline = scene_net(results[group][seed][BASE_COMBO], scenes)
            per_seed.append(treatment - baseline)
        diff = np.stack(per_seed, axis=1)  # scenes x seeds
        diff_blocks.append(diff[:, :, None])
    boot = bootstrap_scene_means(diff_blocks, seed=bootstrap_seed, n_boot=n_boot)
    pooled_boot = boot[:, -1, 0]
    point_seed = {str(LEARNERS[i]): float(np.mean([diff_blocks[g][:, i, 0].mean()
                                                   for g in range(4)]))
                  for i in range(len(LEARNERS))}
    point_group = {str(g): float(diff_blocks[g][:, :, 0].mean()) for g in range(4)}
    pooled = float(np.mean(list(point_seed.values())))
    ci = interval(pooled_boot)
    positive_seeds = sum(value > 0 for value in point_seed.values())
    positive_groups = sum(value > 0 for value in point_group.values())
    passed = ci[0] > 0 and positive_seeds >= 2 and positive_groups >= 3
    report = dict(
        split="review", scenes_per_group=scenes, challenger=challenger, baseline=BASE_COMBO,
        seed_gain=point_seed, group_gain=point_group, pooled_gain=pooled,
        pooled_ci95=ci, boot_per_seed={str(LEARNERS[i]): interval(boot[:, i, 0])
                                      for i in range(len(LEARNERS))},
        positive_seeds=int(positive_seeds), positive_groups=int(positive_groups),
        passed=bool(passed), rule="paired CI lower > 0, >=2 seeds positive and >=3 groups positive",
        stats={combo: {str(seed): {str(g): float(results[g][seed][combo][:, 0].mean())
                                   for g in range(4)} for seed in LEARNERS} for combo in combos},
    )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-scenes", type=int, default=512)
    parser.add_argument("--review-scenes", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--boot", type=int, default=5000)
    args = parser.parse_args()
    install_loader()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dev").mkdir(exist_ok=True)
    (OUT / "review").mkdir(exist_ok=True)
    started = time.time()
    combos = list(DEV_COMBOS)
    # Evaluate the equal-CPU attribution checkpoint if available; it is not a selection candidate.
    beq = [combo_name("Beq", mode) for mode in MODES
           if (OUT / f"{agent_name(LEARNERS[0], 'Beq')}.pt").exists()]
    if all((OUT / f"{agent_name(seed, 'Beq')}.pt").exists() for seed in LEARNERS):
        combos += beq
    requests = requests_for(combos)
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
        results = evaluate_internal(pool, "dev", args.dev_scenes, combos, requests)
        dev_report = selection_report(results, DEV_COMBOS, args.dev_scenes)
        dev_report["attribution"] = attribution_report(results, combos, args.dev_scenes, 0)
        write_json(OUT / "dev.json", dev_report)
        challenger = dev_report["challenger"]
        if challenger is None:
            review_report = dict(split="review", skipped=True,
                                 reason="no dev candidate passed; retain A0 sample")
            locked = BASE_COMBO
        else:
            print("dev challenger", challenger, flush=True)
            review_report = review_gate(pool, challenger, args.review_scenes,
                                        bootstrap_seed=2026121801, n_boot=args.boot)
            write_json(OUT / "review.json", review_report)
            locked = challenger if review_report["passed"] else BASE_COMBO
        lock = dict(locked=locked, baseline=BASE_COMBO, dev_challenger=challenger,
                    dev_report=dev_report, review=review_report)
        write_json(OUT / "lock.json", lock)
        print("locked", locked, "elapsed", round(time.time() - started, 1), flush=True)


if __name__ == "__main__":
    main()
