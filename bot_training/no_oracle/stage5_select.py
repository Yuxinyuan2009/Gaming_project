"""Stage-five internal selection and review: one A1 per batch is chosen by autonomous opponents only.

Development: four equal-weight opponent groups (three X-M, three Y-M, two X-M plus one Y-H,
two Y-M plus one X-H), 2,048 scenes each with four seat rotations, 32,768 games per model.
The only ranking statistic is the all-game mean net return of the A1 median-bid policy.
Review: the same structure with U and V; all six weights are played, D_b is computed for the
development winner of each batch and nobody is re-ranked after the fact.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time

import numpy as np

from stage5 import (BATCHES, CANDIDATES, DEVELOPMENT, MAIN_SCENES, ADDITIONAL_SCENES, OUT, REVIEW,
                    SCENES_PER_GROUP, agent_name, evaluate_spec, init_worker, install_loader, interval,
                    paired_bootstrap, record_scenes, scene_overlap_report, script_fingerprints,
                    versions, weight_fingerprint, write_json, write_once)

RULE = ("per batch: equal-weight mean over the four development groups of the all-game net return "
        "of the A1 median-bid policy (three independently trained copies); highest wins; an exact "
        "tie takes the smaller seed number; opponents always sample from their original distribution")
DEV_BOOT, REVIEW_BOOT = 2026122111, 2026122121


def development(pool, batch, scenes):
    seeds = BATCHES[batch]
    requests = [(agent_name(seed, "A1"), {"inference": "median"}) for seed in seeds]
    results = {seed: {} for seed in seeds}
    (OUT / "dev" / f"batch{batch}").mkdir(parents=True, exist_ok=True)
    for group in range(4):
        base = record_scenes(f"dev-group{group}", "dev", group, scenes)
        arrays = evaluate_spec(pool, "dev", group, scenes, dict(kind="internal", phase="dev", group=group), requests)
        np.savez_compressed(OUT / "dev" / f"batch{batch}" / f"group{group}.npz",
                            scene=np.repeat(base, 4, axis=0), seat=np.arange(scenes * 4) % 4,
                            **{str(seed): columns for seed, columns in zip(seeds, arrays)})
        for seed, columns in zip(seeds, arrays):
            results[seed][group] = columns
        print("dev batch", batch, "group", group,
              {seed: round(float(columns[:, 0].mean())) for seed, columns in zip(seeds, arrays)}, flush=True)
    return results


def per_scene_blocks(results, seeds):
    return [np.stack([results[seed][group][:, 0].reshape(-1, 4).mean(1) for seed in seeds], axis=1)
            for group in range(4)]


def rank(blocks, seeds, boot_seed):
    """Scores, ranking and the paired first-minus-second gap with its interval."""
    point = np.mean([block.mean(0) for block in blocks], axis=0)
    order = sorted(range(len(seeds)), key=lambda i: (-point[i], seeds[i]))
    boot = paired_bootstrap(blocks, boot_seed)
    first, second = order[0], order[1]
    gap_boot = boot[:, first] - boot[:, second]
    return dict(
        scores={str(seeds[i]): float(point[i]) for i in range(len(seeds))},
        groups={str(seeds[i]): [float(block[:, i].mean()) for block in blocks] for i in range(len(seeds))},
        games_per_model=int(SCENES_PER_GROUP * 4 * 4),
        ranking=[seeds[i] for i in order], selected=seeds[first],
        first_second_gap=dict(pair=[seeds[first], seeds[second]], gain=float(point[first] - point[second]),
                              ci95=interval(gap_boot), ci90=interval(gap_boot, .10)),
        second_third_gap=float(point[second] - point[order[2]]))


def review(pool, scenes, selected):
    requests = [(agent_name(seed, "A1"), {"inference": "median"}) for seed in CANDIDATES]
    results = {seed: {} for seed in CANDIDATES}
    (OUT / "review").mkdir(parents=True, exist_ok=True)
    for group in range(4):
        base = record_scenes(f"review-group{group}", "review", group, scenes)
        arrays = evaluate_spec(pool, "review", group, scenes, dict(kind="internal", phase="review", group=group),
                               requests)
        np.savez_compressed(OUT / "review" / f"group{group}.npz", scene=np.repeat(base, 4, axis=0),
                            seat=np.arange(scenes * 4) % 4,
                            **{str(seed): columns for seed, columns in zip(CANDIDATES, arrays)})
        for seed, columns in zip(CANDIDATES, arrays):
            results[seed][group] = columns
        print("review group", group, {seed: round(float(columns[:, 0].mean())) for seed, columns in zip(CANDIDATES, arrays)},
              flush=True)
    # D_b(s) = G[b, w_b](s) - mean_i G[b, i](s), per scene and group; the three-copy mean includes the winner.
    gains = []
    for group in range(4):
        columns = []
        for batch in (1, 2):
            scene_net = {seed: results[seed][group][:, 0].reshape(-1, 4).mean(1) for seed in BATCHES[batch]}
            columns.append(scene_net[selected[batch]] - np.mean([scene_net[seed] for seed in BATCHES[batch]], axis=0))
        gains.append(np.stack(columns, axis=1))
    boot = paired_bootstrap(gains, REVIEW_BOOT)
    point = np.mean([block.mean(0) for block in gains], axis=0)
    report = dict(scenes_per_group=scenes, games_per_model=int(scenes * 4 * 4), batches={})
    for batch in (1, 2):
        column = batch - 1
        blocks = per_scene_blocks(results, BATCHES[batch])
        ranking = rank(blocks, BATCHES[batch], REVIEW_BOOT + batch)
        report["batches"][str(batch)] = dict(
            selected=selected[batch], gain=float(point[column]), ci95=interval(boot[:, column]),
            group_gain=[float(block[:, column].mean()) for block in gains],
            group_ci95=[interval(paired_bootstrap([block[:, column:column + 1]], REVIEW_BOOT + 100 + g)[:, 0])
                        for g, block in enumerate(gains)],
            review_scores=ranking["scores"], review_groups=ranking["groups"],
            review_ranking=ranking["ranking"], review_leader=ranking["selected"],
            first_second_gap=ranking["first_second_gap"],
            rank_flip=ranking["selected"] != selected[batch])
    report["pooled"] = dict(gain=float(point.mean()), ci95=interval(boot.mean(1)),
                            both_positive=bool((point > 0).all()))
    report["means"] = {str(seed): float(np.mean([results[seed][g][:, 0].mean() for g in range(4)])) for seed in CANDIDATES}
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("dev", "review", "all"), default="all")
    parser.add_argument("--batch", type=int, choices=(1, 2), default=None)
    parser.add_argument("--scenes", type=int, default=SCENES_PER_GROUP)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    install_loader()
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    selected = {}
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
        if args.phase in ("dev", "all"):
            batches = [args.batch] if args.batch else [1, 2]
            for batch in batches:
                if (OUT / f"selection_batch{batch}.json").exists():
                    record = json.loads((OUT / f"selection_batch{batch}.json").read_text())
                    selected[batch] = record["selected"]
                    print("dev batch", batch, "already recorded", selected[batch], flush=True)
                    continue
                results = development(pool, batch, args.scenes)
                blocks = per_scene_blocks(results, BATCHES[batch])
                entry = rank(blocks, BATCHES[batch], DEV_BOOT + batch)
                selected[batch] = entry["selected"]
                write_once(OUT / f"selection_batch{batch}.json", dict(
                    batch=batch, split="dev", opponents=dict(X=DEVELOPMENT[0], Y=DEVELOPMENT[1]),
                    rule=RULE, **entry,
                    weights=[weight_fingerprint(agent_name(seed, "A1")) for seed in BATCHES[batch]],
                    scripts=script_fingerprints(), versions=versions()))
                print("batch", batch, "selected", entry["selected"], "scores", entry["scores"],
                      "gap", entry["first_second_gap"], flush=True)
            if len(selected) == 2 and not (OUT / "selection.json").exists():
                records = {b: json.loads((OUT / f"selection_batch{b}.json").read_text()) for b in (1, 2)}
                write_once(OUT / "selection.json", dict(
                    rule=RULE, selected={str(b): selected[b] for b in (1, 2)},
                    weights=[weight_fingerprint(agent_name(seed, "A1")) for seed in CANDIDATES],
                    development={str(b): {k: records[b][k] for k in ("scores", "groups", "ranking", "selected",
                                                                     "first_second_gap", "second_third_gap")}
                                 for b in (1, 2)},
                    deliverable="batch-1 selected A1 median-bid policy; batch 2 replicates the procedure",
                    scenes=scene_overlap_report(), scripts=script_fingerprints(), versions=versions()))
        if args.phase in ("review", "all"):
            if not selected:
                selection = json.loads((OUT / "selection.json").read_text())
                selected = {int(b): s for b, s in selection["selected"].items()}
            report = review(pool, args.scenes, selected)
            write_json(OUT / "review.json", report)
            print("review", {b: dict(gain=v["gain"], ci95=v["ci95"], flip=v["rank_flip"])
                             for b, v in report["batches"].items()}, "pooled", report["pooled"], flush=True)
            if not (OUT / "lock.json").exists():
                selection = json.loads((OUT / "selection.json").read_text())
                write_once(OUT / "lock.json", dict(
                    rule=RULE, selected=selection["selected"], development=selection["development"],
                    weights=selection["weights"],
                    base_weights=[weight_fingerprint(agent_name(seed, "A0")) for seed in CANDIDATES],
                    opponents=[weight_fingerprint(agent_name(seed, kind))
                               for seed in (*DEVELOPMENT, *REVIEW) for kind in ("M", "H")],
                    review=report, deliverable=selection["deliverable"],
                    external_schedule=dict(main=dict(lineups=list(("hand", "mixed", "trained")),
                                                     scenes_per_lineup=MAIN_SCENES, seat_rotations=4),
                                           additional=dict(lineups=list(("linear", "strong")),
                                                           scenes_per_lineup=ADDITIONAL_SCENES, seat_rotations=4)),
                    scenes=scene_overlap_report(), scripts=script_fingerprints(), versions=versions()))
    print("elapsed", round(time.time() - started, 1), flush=True)


if __name__ == "__main__":
    main()
