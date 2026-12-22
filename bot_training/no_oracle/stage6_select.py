"""Stage-six development selection and independent review (plan sections 3.4 and 4.2).

Development: X=6122101, Y=6122103; review: X=6122104, Y=6122106; four opponent groups, 2,048
scenes x four seat rotations per group, both frozen weights paired on the same scenes and seats.
Simple candidates: high-zone raise / high-zone lower (b >= q). P: four-fold conditional rule.
Universal raise/lower are development diagnostics only. Review runs only the selected strategy
against B (and the locked simple control when P was selected) and passes or stops.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time

import numpy as np

import stage6_play
from stage6 import (BOOT_N, BOOT_SEED, DEV_OPPONENTS, DEV_SCENES, OUT, REVIEW_OPPONENTS, REVIEW_SCENES, TARGETS,
                    interval, resample_means, scene_audit, scene_seeds, script_fingerprints, sha256, versions,
                    weights_manifest, write_json, write_once)
from stage6_fit import FIT, load_fit

SIMPLE = ("raise", "lower")
DIAGNOSTIC = ("raise_all", "lower_all")
CHUNK = 128


def eval_chunk(task):
    scene, seats, spec, offset, target = task
    return stage6_play.execute_chunk((scene, seats, spec, offset, target, False))


def build_target(kind, weight, fitrec, folds):
    base = f"C-{weight}-a1"
    q = int(fitrec["thresholds"][str(weight)])
    if kind == "B":
        return stage6_play.Target("B", base=base, q=q)
    if kind in ("raise", "lower", "raise_all", "lower_all", "P"):
        return stage6_play.Target(kind, base=base, q=q, folds=folds if kind == "P" else None)
    raise ValueError(kind)


def evaluate(pool, phase, kinds, fitrec, folds):
    """Evaluate every (weight, kind) on the phase's four opponent groups; cache per item."""
    scenes = DEV_SCENES if phase == "dev" else REVIEW_SCENES
    data = {}
    for group in range(4):
        seeds = scene_seeds(phase, group, scenes)
        games = np.repeat(seeds, 4, axis=0)
        seats = np.arange(len(games)) % 4
        spec = dict(kind="internal", phase=phase, group=group)
        for weight in TARGETS:
            for kind in kinds:
                path = OUT / phase / f"w{weight}-{kind}-g{group}.npz"
                if path.exists():
                    data[(weight, kind, group)] = np.load(path)["columns"]
                    continue
                target = build_target(kind, weight, fitrec, folds)
                tasks = [(games[o:o + CHUNK], seats[o:o + CHUNK], spec, o, target)
                         for o in range(0, len(games), CHUNK)]
                pieces = list(pool.map(eval_chunk, tasks, chunksize=1))
                net = np.concatenate([p["net"] for p in pieces])
                columns = np.column_stack((net, np.concatenate([p["details"] for p in pieces]))).astype(np.int64)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, columns=columns)
                data[(weight, kind, group)] = columns
                print(phase, "group", group, weight, kind, round(float(net.mean())), flush=True)
    return data


def blocks_for(kinds, data, scenes):
    """Per-group scene matrices ordered kind-major, then weight: columns = [kind][weight]."""
    blocks = []
    for group in range(4):
        cols = []
        for kind in kinds:
            for weight in TARGETS:
                columns = data[(weight, kind, group)]
                cols.append(columns[:, 0].reshape(scenes, 4).mean(1))
        blocks.append(np.stack(cols, axis=1))
    return blocks


def internal_points(kinds, data, scenes, seed):
    """Point means and bootstrap means shaped (n_kinds, 2 weights); strata = four opponent groups."""
    blocks = blocks_for(kinds, data, scenes)
    n_kinds, weights = len(kinds), len(TARGETS)
    point = np.mean([b.reshape(len(b), n_kinds, weights).mean(0) for b in blocks], axis=0)
    sampled = resample_means(blocks, seed, BOOT_N)
    sampled = np.mean([s.reshape(len(s), n_kinds, weights) for s in sampled], axis=0)
    group_means = np.stack([b.reshape(len(b), n_kinds, weights).mean(0) for b in blocks], axis=0)
    return point, sampled, group_means


def candidate_stats(kinds, data, scenes, seed, base="B"):
    """Delta vs base for every kind: per-weight gain, group gains, pooled score and intervals."""
    point, sampled, group_means = internal_points(kinds, data, scenes, seed)
    bi = kinds.index(base)
    report = {}
    for i, kind in enumerate(kinds):
        if kind == base:
            continue
        delta = point[i] - point[bi]
        delta_boot = sampled[:, i, :] - sampled[:, bi, :]
        pooled_boot = delta_boot.mean(1)
        group_delta = group_means[:, i, :] - group_means[:, bi, :]
        seeds_positive = {str(w): int((group_delta[:, wi] > 0).sum()) for wi, w in enumerate(TARGETS)}
        passed = bool(all(delta > 0) and all(v >= 3 for v in seeds_positive.values()))
        report[kind] = dict(
            gain_by_weight={str(w): float(delta[wi]) for wi, w in enumerate(TARGETS)},
            ci_by_weight={str(w): interval(delta_boot[:, wi]) for wi, w in enumerate(TARGETS)},
            group_gain={str(w): [float(v) for v in group_delta[:, wi]] for wi, w in enumerate(TARGETS)},
            positive_groups=seeds_positive, pooled=float(delta.mean()), pooled_ci95=interval(pooled_boot),
            passed=passed)
    return report


def selection_rule(report, p_eligible):
    """Plan 3.4.1: best passing simple rule; P only if it passes and has a strictly higher mean."""
    simple = {k: v for k, v in report.items() if k in SIMPLE}
    best_simple_name = None
    if simple:
        # ties: lower (降价) preferred
        ranked = sorted(SIMPLE, key=lambda k: (-simple[k]["pooled"], 0 if k == "lower" else 1))
        best_simple_name = ranked[0]
    best_simple = simple.get(best_simple_name) if best_simple_name else None
    passing_simple = [k for k in SIMPLE if simple.get(k, {}).get("passed")]
    passing_simple.sort(key=lambda k: (-simple[k]["pooled"], 0 if k == "lower" else 1))
    choice = "B"
    if passing_simple:
        choice = passing_simple[0]
    p = report.get("P")
    if p_eligible and p is not None and p["passed"] and best_simple is not None and p["pooled"] > best_simple["pooled"]:
        choice = "P"
    return dict(selected_kind=choice, best_simple=best_simple_name, passing_simple=passing_simple,
                p_eligible=bool(p_eligible))


def review_stats(kinds, data, scenes, seed, selected_kind, control_kind):
    point, sampled, group_means = internal_points(kinds, data, scenes, seed)
    bi, si = kinds.index("B"), kinds.index(selected_kind)
    delta = point[si] - point[bi]
    delta_boot = sampled[:, si, :] - sampled[:, bi, :]
    pooled_boot = delta_boot.mean(1)
    ci = interval(pooled_boot)
    passed = bool(all(delta > 0) and ci[0] > 0)
    group_delta = group_means[:, si, :] - group_means[:, bi, :]
    report = dict(selected=selected_kind, base="B",
                  gain_by_weight={str(w): float(delta[wi]) for wi, w in enumerate(TARGETS)},
                  ci_by_weight={str(w): interval(delta_boot[:, wi]) for wi, w in enumerate(TARGETS)},
                  group_gain={str(w): [float(v) for v in group_delta[:, wi]] for wi, w in enumerate(TARGETS)},
                  pooled=float(delta.mean()), pooled_ci95=ci, passed=passed,
                  rule="both weights gain > 0 and pooled paired 95% interval lower bound > 0")
    if selected_kind == "P" and control_kind and control_kind != "P":
        ci_idx = kinds.index(control_kind)
        diff = point[si] - point[ci_idx]
        diff_boot = sampled[:, si, :] - sampled[:, ci_idx, :]
        report["conditional_vs_control"] = dict(
            control=control_kind,
            gain_by_weight={str(w): float(diff[wi]) for wi, w in enumerate(TARGETS)},
            ci_by_weight={str(w): interval(diff_boot[:, wi]) for wi, w in enumerate(TARGETS)},
            pooled=float(diff.mean()), pooled_ci95=interval(diff_boot.mean(1)),
            lower_positive=bool(interval(diff_boot.mean(1))[0] > 0))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("dev", "review", "all"), default="all")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fitrec, folds = load_fit()
    eligible_p = bool(fitrec["eligible"])
    started = time.time()
    if not (OUT / "scripts_manifest.json").exists():
        write_once(OUT / "scripts_manifest.json", dict(scripts=script_fingerprints(), versions=versions(),
                                                       weights=weights_manifest(),
                                                       fit_fingerprint=sha256(FIT / "fit.json")))
    if not (OUT / "scene_audit.json").exists():
        audit = scene_audit()
        assert audit["ok"], audit
        write_once(OUT / "scene_audit.json", audit)
    kinds_dev = ["B", "raise", "lower"] + (["P"] if eligible_p else []) + list(DIAGNOSTIC)
    with ProcessPoolExecutor(args.workers) as pool:
        if args.phase in ("dev", "all"):
            if (OUT / "selection.json").exists():
                print("dev already recorded", json.loads((OUT / "selection.json").read_text())["selected_kind"], flush=True)
            else:
                data = evaluate(pool, "dev", kinds_dev, fitrec, folds)
                report = candidate_stats(kinds_dev, data, DEV_SCENES, BOOT_SEED + 1)
                rule = selection_rule(report, eligible_p)
                record = dict(phase="dev", scenes_per_group=DEV_SCENES, weights=list(TARGETS),
                              opponents=dict(X=DEV_OPPONENTS[0], Y=DEV_OPPONENTS[1]),
                              kinds=kinds_dev, candidates=report, **rule,
                              note="simple candidates raise/lower are high-zone (b>=q); raise_all/lower_all are diagnostics only; "
                                   "P uses the four mutually exclusive opponent-group folds",
                              fit_fingerprint=sha256(FIT / "fit.json"),
                              scripts=script_fingerprints(), versions=versions())
                write_once(OUT / "selection.json", record)
                print("dev selected", rule["selected_kind"], "best simple", rule["best_simple"],
                      {k: round(v["pooled"], 1) for k, v in report.items()}, flush=True)
        if args.phase in ("review", "all"):
            if not (OUT / "selection.json").exists():
                raise FileNotFoundError("run the dev phase first")
            selection = json.loads((OUT / "selection.json").read_text())
            selected_kind, control_kind = selection["selected_kind"], selection["best_simple"]
            if selected_kind == "B":
                review = dict(phase="review", skipped=True,
                              reason="no candidate passed development; retain B (stage-five deliverable)",
                              selected_kind=selected_kind, passed=False)
                write_json(OUT / "review.json", review)
                locked = "B"
                external_mode = "B_only"
            else:
                kinds_review = ["B", selected_kind]
                if selected_kind == "P" and control_kind and control_kind != selected_kind:
                    kinds_review.append(control_kind)
                data = evaluate(pool, "review", kinds_review, fitrec, folds)
                review = review_stats(kinds_review, data, REVIEW_SCENES, BOOT_SEED + 2, selected_kind, control_kind)
                review.update(phase="review", scenes_per_group=REVIEW_SCENES, kinds=kinds_review,
                              opponents=dict(X=REVIEW_OPPONENTS[0], Y=REVIEW_OPPONENTS[1]),
                              selection_fingerprint=sha256(OUT / "selection.json"),
                              scripts=script_fingerprints(), versions=versions())
                if not (OUT / "review.json").exists():
                    write_once(OUT / "review.json", review)
                else:
                    write_json(OUT / "review.json", review)
                print("review", selected_kind, "passed", review["passed"], "pooled", review["pooled"],
                      review["pooled_ci95"], flush=True)
                locked = selected_kind if review["passed"] else "B"
                external_mode = "selected" if review["passed"] else "B_only"
            if not (OUT / "lock.json").exists():
                write_once(OUT / "lock.json", dict(
                    locked=locked, external_mode=external_mode, selected_kind=selected_kind,
                    control_kind=(control_kind if selected_kind == "P" else None),
                    thresholds=fitrec["thresholds"], weights=list(TARGETS),
                    selection_kind=selection["selected_kind"], review_passed=bool(
                        selected_kind != "B" and review.get("passed")),
                    fit_fingerprint=sha256(FIT / "fit.json"), selection_fingerprint=sha256(OUT / "selection.json"),
                    review_fingerprint=(sha256(OUT / "review.json") if (OUT / "review.json").exists() else None),
                    weights_manifest=weights_manifest(),
                    external_schedule=dict(
                        lineups=dict(hand=12288, mixed=12288, trained=12288, strong=24576, linear=3072),
                        strong_shared_with_mixed=12288, strong_extra=12288, seat_rotations=4,
                        games_per_version=258048, exit_shared=True,
                        versions=("B-6122102, B-6122105, selected-6122102, selected-6122105, exit"
                                  if external_mode == "selected" else "B-6122102, B-6122105, exit")),
                    criteria=dict(
                        strong_main="both weights' mean delta > 0 and pooled 95% CI lower > 0",
                        main_protection="both weights' main-test mean delta >= 0, pooled CI lower > -1000; "
                                        "both new versions' own main absolute and vs-exit CI lower > 0",
                        batch1_delivery="above pass, 6122102 strong delta CI lower > 0, export & arena verify pass",
                        strong_absolute="6122102 new version strong absolute and vs-exit CI lower > 0"),
                    boot=dict(seed=BOOT_SEED, replicates=BOOT_N),
                    scripts=script_fingerprints(), versions=versions()))
                print("lock written", locked, external_mode, flush=True)
    print("elapsed", round(time.time() - started, 1), flush=True)


if __name__ == "__main__":
    main()
