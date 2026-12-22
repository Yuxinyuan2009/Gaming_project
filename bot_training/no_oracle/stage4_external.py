"""Locked stage-four external evaluation with per-game records and synchronized bootstrap."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from stage4 import (OUT, EXTERNAL_LINEUPS, GROUPS, LEARNERS, MODES, WEIGHTS, agent_name,
                    bootstrap_scene_means, combo_name, evaluate_spec, game_arrays, init_worker,
                    install_loader, interval, scene_net, scene_seeds, summary_metrics,
                    write_json)

MAIN_GROUPS = ("hand", "mixed", "trained")
NOVEL_GROUP = "linear"


def combo_exists(combo):
    weight, mode = combo.split(":")
    if weight == "Beq":
        return all((OUT / f"{agent_name(seed, weight)}.pt").exists() for seed in LEARNERS)
    return all((OUT / f"{agent_name(seed, weight)}.pt").exists() for seed in LEARNERS)


def available_combos():
    combos = [combo_name(weight, mode) for weight in WEIGHTS for mode in MODES]
    combos += [combo_name("Beq", mode) for mode in MODES]
    return [combo for combo in combos if combo_exists(combo)]


def build_scene_means(results_group, exit_columns, combos, scenes, strategies):
    """Shape (scenes, seeds, strategies). Exit is shared across training seeds."""
    n_seeds = len(LEARNERS)
    arr = np.zeros((scenes, n_seeds, len(strategies)))
    exit_scene = scene_net(exit_columns, scenes)
    for j, strategy in enumerate(strategies):
        if strategy == "exit":
            arr[:, :, j] = exit_scene[:, None]
        else:
            for k, seed in enumerate(LEARNERS):
                arr[:, k, j] = scene_net(results_group[seed][strategy], scenes)
    return arr


def comparison(boot, point, strategies, treatment, baseline):
    ti, bi = strategies.index(treatment), strategies.index(baseline)
    # boot shape: replicates x (seeds + pooled) x strategies; point shape seeds x strategies
    return dict(
        seeds={str(seed): dict(
            gain=float(point[k, ti] - point[k, bi]),
            ci95=interval(boot[:, k, ti] - boot[:, k, bi]))
            for k, seed in enumerate(LEARNERS)},
        pooled=dict(
            gain=float(point[:, ti].mean() - point[:, bi].mean()),
            ci95=interval(boot[:, -1, ti] - boot[:, -1, bi])),
    )


def absolute(boot, point, strategies, strategy):
    si = strategies.index(strategy)
    return dict(
        seeds={str(seed): dict(mean=float(point[k, si]), ci95=interval(boot[:, k, si]))
               for k, seed in enumerate(LEARNERS)},
        pooled=dict(mean=float(point[:, si].mean()), ci95=interval(boot[:, -1, si])),
    )


def evaluate_group(pool, split, group_index, name, scenes, combos, locked, workers):
    spec = dict(kind="external", lineup=list(EXTERNAL_LINEUPS[name]))
    # Exit is a single fixed strategy on these scenes; evaluate once and share across seeds.
    exit_columns = evaluate_spec(pool, split, group_index, scenes, spec,
                                 [("exit", {})])[0]
    np.savez_compressed(OUT / "external" / f"{name}-exit.npz",
                        columns=exit_columns,
                        reward=game_arrays(exit_columns)["reward"],
                        group=np.array(name), weight=np.array("exit"), inference=np.array("none"),
                        scene=np.repeat(scene_seeds(split, group_index, scenes), 4, axis=0),
                        seat=(np.arange(scenes * 4) % 4).astype(np.int64))
    results = {seed: {} for seed in LEARNERS}
    for seed in LEARNERS:
        requests = [(agent_name(seed, combo.split(":")[0]), {"inference": combo.split(":")[1]})
                    for combo in combos]
        arrays = evaluate_spec(pool, split, group_index, scenes, spec, requests, chunk=128)
        for combo, columns in zip(combos, arrays, strict=True):
            results[seed][combo] = columns
        scene = np.repeat(scene_seeds(split, group_index, scenes), 4, axis=0)
        seat = (np.arange(scenes * 4) % 4).astype(np.int64)
        saved = {}
        for combo, columns in results[seed].items():
            key = combo.replace(":", "_")
            saved[key] = columns
            saved[key + "_reward"] = game_arrays(columns)["reward"]
        np.savez_compressed(
            OUT / "external" / f"{name}-seed{seed}.npz",
            scene=scene, seat=seat, train_seed=np.full(len(scene), seed, dtype=np.int64),
            group=np.array(name), combos=np.array(combos), **saved)
        print("external", name, seed,
              {combo: round(float(columns[:, 0].mean())) for combo, columns in results[seed].items()},
              flush=True)
    return exit_columns, results


def summarize_split(exit_by_group, results_by_group, names, scenes, combos, locked, seed_base):
    strategies = ["exit", *combos]
    # Point averages per seed and strategy, equal-weight over groups and scenes.
    point = np.zeros((len(LEARNERS), len(strategies)))
    point_pooled_seed_mean = np.zeros(len(strategies))
    group_scene_means = {}
    for name in names:
        group_scene_means[name] = build_scene_means(
            results_by_group[name], exit_by_group[name], combos, scenes, strategies)
        point += group_scene_means[name].mean(0)
    point /= len(names)
    point_pooled_seed_mean = point.mean(0)
    boot = bootstrap_scene_means([group_scene_means[name] for name in names],
                                 seed=seed_base, n_boot=5000)
    # Make a point array shaped seeds x strategies for helper functions.
    pooled_summary = {"exit": summary_metrics(np.concatenate(
        [exit_by_group[name] for name in names]))}
    for combo in combos:
        pooled_summary[combo] = summary_metrics(np.concatenate(
            [results_by_group[name][seed][combo] for name in names for seed in LEARNERS]))
    pooled_seed = {str(seed): {} for seed in LEARNERS}
    for seed in LEARNERS:
        for combo in combos:
            pooled_seed[str(seed)][combo] = summary_metrics(np.concatenate(
                [results_by_group[name][seed][combo] for name in names]))
    report = dict(
        groups=names, scenes_per_group=scenes, games_per_group=scenes * 4,
        locked=locked, strategies=strategies,
        absolute={strategy: absolute(boot, point, strategies, strategy) for strategy in strategies},
        comparisons={},
        pooled_summary=pooled_summary,
        pooled_summary_by_seed=pooled_seed,
        by_group={},
    )
    pairs = [
        (locked, "exit"), (locked, "A0:sample"),
        ("A1:sample", "A0:sample"), ("A1:median", "A0:median"),
        ("B:sample", "A1:sample"), ("B:median", "A1:median"),
        ("Beq:sample", "A1:sample"), ("Beq:median", "A1:median"),
        ("A0:median", "A0:sample"), ("A1:median", "A1:sample"),
        ("B:median", "B:sample"), ("Beq:median", "Beq:sample"),
        ("B:sample", "A0:sample"), ("B:median", "A0:median"),
    ]
    for treatment, baseline in pairs:
        if treatment in strategies and baseline in strategies:
            report["comparisons"][f"{treatment}_vs_{baseline}"] = comparison(
                boot, point, strategies, treatment, baseline)
    for strategy in strategies:
        if strategy == "exit":
            continue
        if strategy not in combos:
            continue
    # Per-group and per-seed summaries, with group-level paired intervals.
    for name in names:
        group_exit = exit_by_group[name]
        group_results = results_by_group[name]
        group_point = group_scene_means[name].mean(0)
        group_boot = bootstrap_scene_means([group_scene_means[name]],
                                           seed=seed_base + 100 + names.index(name),
                                           n_boot=5000)
        entry = dict(
            exit=summary_metrics(group_exit),
            seeds={},
            absolute={strategy: absolute(group_boot, group_point, strategies, strategy)
                      for strategy in strategies},
            comparisons={},
        )
        for treatment, baseline in ((locked, "exit"), (locked, "A0:sample")):
            if treatment in strategies and baseline in strategies:
                entry["comparisons"][f"{treatment}_vs_{baseline}"] = comparison(
                    group_boot, group_point, strategies, treatment, baseline)
        for seed in LEARNERS:
            entry["seeds"][str(seed)] = {
                combo: summary_metrics(group_results[seed][combo]) for combo in combos}
        report["by_group"][name] = entry
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-novel", action="store_true")
    args = parser.parse_args()
    install_loader()
    (OUT / "external").mkdir(parents=True, exist_ok=True)
    lock = json.loads((OUT / "lock.json").read_text())
    locked = lock["locked"]
    combos = available_combos()
    if locked not in combos:
        raise RuntimeError(f"Locked combo {locked} is not available among {combos}")
    started = time.time()
    exit_by_group = {}
    results_by_group = {}
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
        for index, name in enumerate(MAIN_GROUPS):
            exit_columns, results = evaluate_group(pool, "test", index, name, 6144,
                                                   combos, locked, args.workers)
            exit_by_group[name] = exit_columns
            results_by_group[name] = results
        write_json(OUT / "external" / "manifest.json", dict(
            locked=locked, combos=combos, main_groups=list(MAIN_GROUPS),
            scenes=dict(hand=6144, mixed=6144, trained=6144, linear=1500),
            lineups={name: list(EXTERNAL_LINEUPS[name]) for name in (*MAIN_GROUPS, NOVEL_GROUP)},
            training_seeds=list(LEARNERS),
            files="<group>-seed<seed>.npz contains scene, seat, train_seed and columns "
                  "[net, won, overpaid, fees, final_round, bid1..bid6, role, trade]; "
                  "<group>-exit.npz contains the shared exit columns"))
        main_report = summarize_split(exit_by_group, results_by_group, MAIN_GROUPS, 6144,
                                      combos, locked, seed_base=2026121801)
        write_json(OUT / "external" / "main.json", main_report)
        print("main report written", round(time.time() - started, 1), flush=True)
        novel_report = None
        if not args.no_novel:
            exit_cols, results = evaluate_group(pool, "novel", 0, NOVEL_GROUP, 1500,
                                                combos, locked, args.workers)
            novel_report = summarize_split({NOVEL_GROUP: exit_cols},
                                           {NOVEL_GROUP: results}, [NOVEL_GROUP], 1500,
                                           combos, locked, seed_base=2026122801)
            write_json(OUT / "external" / "novel.json", novel_report)
            print("novel report written", round(time.time() - started, 1), flush=True)
    def criterion(report, treatment, baseline):
        cmp = report["comparisons"].get(f"{treatment}_vs_{baseline}")
        if not cmp:
            return None
        return dict(ci_lower_positive=bool(cmp["pooled"]["ci95"][0] > 0),
                    positive_seeds=int(sum(v["gain"] > 0 for v in cmp["seeds"].values())),
                    passed=bool(cmp["pooled"]["ci95"][0] > 0 and
                                sum(v["gain"] > 0 for v in cmp["seeds"].values()) >= 2),
                    pooled=cmp["pooled"], seeds=cmp["seeds"])
    particip = criterion(main_report, locked, "exit")
    profit_abs = main_report["absolute"][locked]
    profit = dict(
        ci_lower_positive=bool(profit_abs["pooled"]["ci95"][0] > 0),
        positive_seeds=int(sum(v["mean"] > 0 for v in profit_abs["seeds"].values())),
        passed=bool(profit_abs["pooled"]["ci95"][0] > 0 and
                    sum(v["mean"] > 0 for v in profit_abs["seeds"].values()) >= 2),
        pooled=profit_abs["pooled"], seeds=profit_abs["seeds"])
    attribution = {}
    for label, treatment, baseline in (
            ("A1_minus_A0_sample", "A1:sample", "A0:sample"),
            ("A1_minus_A0_median", "A1:median", "A0:median"),
            ("B_minus_A1_sample", "B:sample", "A1:sample"),
            ("B_minus_A1_median", "B:median", "A1:median"),
            ("Beq_minus_A1_sample", "Beq:sample", "A1:sample"),
            ("Beq_minus_A1_median", "Beq:median", "A1:median"),
            ("A0_median_minus_sample", "A0:median", "A0:sample"),
            ("A1_median_minus_sample", "A1:median", "A1:sample"),
            ("B_median_minus_sample", "B:median", "B:sample")):
        key = f"{treatment}_vs_{baseline}"
        if key in main_report["comparisons"]:
            attribution[label] = main_report["comparisons"][key]
    report = dict(locked=locked, combos=combos, main=main_report, novel=novel_report,
                  participation=particip, absolute_profitability=profit,
                  attribution=attribution)
    write_json(OUT / "external" / "report.json", report)
    print("external complete", round(time.time() - started, 1),
          "participation", particip["passed"], "profit", profit["passed"], flush=True)


if __name__ == "__main__":
    main()
