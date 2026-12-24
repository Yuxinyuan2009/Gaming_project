"""Stage-seven development selection and independent review (plan sections 5).

Development: X=6122101, Y=6122103, four groups x 4,096 scenes x four seat rotations, both frozen
weights paired.  I and Q each need both weights' all-game gains positive and >=3 positive groups
per weight; I additionally needs the amortised G_T-G_H-c mechanism (in all-game units) positive
for both weights.  At most one candidate is selected.  Review: X=6122104, Y=6122106, 8,192
scenes per group; only B and the selected candidate; both weights positive, pooled paired 95%
interval lower bound >0, every one of the top five influential scenes removed still positive,
and for I the same-game branch mechanism check with both weights positive.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time

import numpy as np

import stage7
import stage7_play
from stage7 import (BOOT_DEV, BOOT_N, BOOT_REVIEW, DEV_OPPONENTS, OUT, REVIEW_OPPONENTS, TARGETS,
                    interval, resample_means, scene_seeds, script_fingerprints, sha256, versions,
                    weights_manifest, write_json, write_once)
from stage7_tree import TreePolicy

CHUNK = 128
DEV_KINDS = ("B", "R", "I", "Q", "all_lower", "all_raise", "all_pass")
SCENES = dict(dev=4096, review=8192)


def load_trees():
    record = json.loads((stage7.OUT / "fit" / "fit.json").read_text())
    ins = {cls: TreePolicy(record["trees"]["I"][cls], "skip") for cls in ("A", "B")}
    q = TreePolicy(record["trees"]["Q"], "keep")
    return ins, q, record


def target_for(kind, weight, ins, q):
    base = f"C-{weight}-a1"
    if kind == "B":
        return stage7_play.Target("B", base=base)
    if kind == "R":
        return stage7_play.Target("R", base=base)
    if kind == "I":
        return stage7_play.Target("I", base=base, trees=ins)
    if kind == "Q":
        return stage7_play.Target("Q", base=base, trees={"Q": q})
    if kind in ("all_lower", "all_raise", "all_pass"):
        return stage7_play.Target(kind, base=base)
    if kind == "exit":
        return stage7_play.Target("exit")
    raise ValueError(kind)


def eval_task(task):
    return stage7_play.execute_chunk(task)


def run_inst_and_i(pool, phase, scenes, groups, ins, q, workers):
    """Run B with 'inst' branch collection and derive the I candidate from the same branches."""
    data = {}
    for group in range(groups):
        seeds = scene_seeds(phase, group, scenes)
        games = np.repeat(seeds, 4, axis=0)
        seats = np.arange(len(games)) % 4
        spec = dict(kind="internal", phase=phase, group=group)
        for weight in TARGETS:
            path = OUT / phase / f"w{weight}-B-g{group}.npz"
            ipath = OUT / phase / f"inst-w{weight}-g{group}.npz"
            if path.exists() and ipath.exists():
                saved = np.load(path)
                data[(weight, "B", group)] = saved["columns"]
                inst = np.load(ipath)
                data[(weight, "_inst", group)] = {k: inst[k] for k in inst.files}
                continue
            target = target_for("B", weight, ins, q)
            tasks = [(games[o:o + CHUNK], seats[o:o + CHUNK], spec, o, target, ("inst",)) for o in range(0, len(games), CHUNK)]
            pieces = list(pool.map(eval_task, tasks, chunksize=1))
            net = np.concatenate([p["net"] for p in pieces])
            columns = np.column_stack((net, np.concatenate([p["details"] for p in pieces]))).astype(np.int64)
            extras = np.concatenate([p["extras"] for p in pieces]).astype(np.int64)
            # per triggered class rows: global game index, features, branch nets, fee, tree action
            inst = {}
            for cls, key in (("A", "a"), ("B", "b")):
                rows_l, x_l, gt_l, gh_l, fee_l, buy_l = [], [], [], [], [], []
                for piece, offset in zip(pieces, range(0, len(games), CHUNK)):
                    face = piece["faces"].get(cls, dict(rows=np.zeros(0, np.int64), x=np.zeros((0, 28))))
                    rows = face["rows"]
                    if not len(rows):
                        continue
                    x = np.asarray(face["x"], dtype=np.float64)
                    acts = ins[cls].actions(x)
                    rows_l.append(offset + rows)
                    x_l.append(x)
                    gt_l.append(piece["branches"]["gT"][rows])
                    gh_l.append(piece["branches"]["gH"][rows])
                    fee_l.append(piece["extras"][rows, stage7_play.EI["t_fee"]])
                    buy_l.append(acts == "buy")
                inst[f"{key}_rows"] = np.concatenate(rows_l) if rows_l else np.zeros(0, np.int64)
                inst[f"{key}_x"] = np.concatenate(x_l) if x_l else np.zeros((0, 28))
                inst[f"{key}_gT"] = np.concatenate(gt_l) if gt_l else np.zeros(0, np.int64)
                inst[f"{key}_gH"] = np.concatenate(gh_l) if gh_l else np.zeros(0, np.int64)
                inst[f"{key}_fee"] = np.concatenate(fee_l) if fee_l else np.zeros(0, np.int64)
                inst[f"{key}_buy"] = np.concatenate(buy_l) if buy_l else np.zeros(0, bool)
                inst[f"{key}_class_code"] = np.full(len(inst[f"{key}_rows"]), 1 if key == "a" else 2, np.int64)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, columns=columns)
            np.savez_compressed(ipath, **{k: v for k, v in inst.items()})
            np.savez_compressed(OUT / phase / f"w{weight}-Bextra-g{group}.npz", extras=extras)
            data[(weight, "B", group)] = columns
            data[(weight, "_inst", group)] = inst
    return data


def run_kind(pool, phase, kind, scenes, groups, ins, q, workers):
    data = {}
    for group in range(groups):
        seeds = scene_seeds(phase, group, scenes)
        games = np.repeat(seeds, 4, axis=0)
        seats = np.arange(len(games)) % 4
        spec = dict(kind="internal", phase=phase, group=group)
        for weight in TARGETS:
            path = OUT / phase / f"w{weight}-{kind}-g{group}.npz"
            if path.exists():
                data[(weight, kind, group)] = np.load(path)["columns"]
                continue
            target = target_for(kind, weight, ins, q)
            tasks = [(games[o:o + CHUNK], seats[o:o + CHUNK], spec, o, target, ()) for o in range(0, len(games), CHUNK)]
            pieces = list(pool.map(eval_task, tasks, chunksize=1))
            columns = np.column_stack((np.concatenate([p["net"] for p in pieces]),
                                       np.concatenate([p["details"] for p in pieces]))).astype(np.int64)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, columns=columns)
            data[(weight, kind, group)] = columns
            print(phase, "group", group, weight, kind, "net", round(float(columns[:, 0].mean()), 1), flush=True)
    return data


def _scene_means(columns):
    return columns[:, 0].reshape(-1, 4).mean(1)


def overall_scene_arrays(data, kind, groups, scenes):
    """Per-group scene deltas (selected-like kind minus B) pooled over weights (mean of two)."""
    blocks = []
    for g in range(groups):
        w = []
        for weight in TARGETS:
            net = _scene_means(data[(weight, kind, g)]) - _scene_means(data[(weight, "B", g)])
            w.append(net)
        blocks.append(np.mean(w, axis=0))
    return blocks


def candidate_score(data, kind, groups, scenes):
    gains = {str(w): [] for w in TARGETS}
    for g in range(groups):
        for weight in TARGETS:
            diff = data[(weight, kind, g)][:, 0] - data[(weight, "B", g)][:, 0]
            gains[str(weight)].append(float(diff.mean()))
    mean_w = {w: float(np.mean(v)) for w, v in gains.items()}
    positive = {w: int(sum(x > 0 for x in v)) for w, v in gains.items()}
    pooled = float(np.mean(list(mean_w.values())))
    blocks = overall_scene_arrays(data, kind, groups, scenes)
    sampled = resample_means([b[:, None] for b in blocks], BOOT_DEV, BOOT_N)
    pooled_boot = np.mean([s[:, 0] for s in sampled], axis=0)
    common_pass = bool(all(v > 0 for v in mean_w.values()) and all(v >= 3 for v in positive.values()))
    return dict(gain_by_weight=mean_w, group_gain=gains, positive_groups=positive, pooled=pooled,
                pooled_ci95=interval(pooled_boot), common_pass=common_pass)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("dev", "review", "all"), default="all")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ins, q, fit_record = load_trees()
    started = time.time()
    if not (OUT / "scripts_manifest.json").exists():
        write_once(OUT / "scripts_manifest.json", dict(scripts=script_fingerprints(), versions=versions(),
                                                       weights=weights_manifest(),
                                                       fit_fingerprint=sha256(OUT / "fit" / "fit.json")))
    if not (OUT / "scene_audit.json").exists():
        audit = stage7.scene_audit()
        assert audit["ok"], audit
        write_once(OUT / "scene_audit.json", audit)
    with ProcessPoolExecutor(args.workers) as pool:
        if args.phase in ("dev", "all"):
            if (OUT / "selection.json").exists():
                selection = json.loads((OUT / "selection.json").read_text())
                print("dev already recorded; selected", selection["selected_kind"], flush=True)
            else:
                groups = 4
                scenes = SCENES["dev"]
                data = run_inst_and_i(pool, "dev", scenes, groups, ins, q, args.workers)
                for kind in DEV_KINDS:
                    if kind == "B":
                        continue
                    data.update(run_kind(pool, "dev", kind, scenes, groups, ins, q, args.workers))
                candidates, diagnostics = {}, {}
                n_per_weight = groups * scenes * 4
                for kind in ("I", "Q", "R"):
                    entry = candidate_score(data, kind, groups, scenes)
                    if kind == "I":
                        mech = {}
                        derived_mismatch = 0
                        for weight in TARGETS:
                            total = 0.0
                            for g in range(groups):
                                inst = data[(weight, "_inst", g)]
                                rows_buy = []
                                for key in ("a", "b"):
                                    buy = inst[f"{key}_buy"]
                                    contrib = (inst[f"{key}_gT"] - inst[f"{key}_gH"] - inst[f"{key}_fee"]).astype(np.float64)
                                    total += float(contrib[buy].sum()) / 1e6
                                    rows_buy.append((inst[f"{key}_rows"][buy], inst[f"{key}_gT"][buy]))
                                # derived I net for this group/weight from B + T branches
                                base = data[(weight, "B", g)][:, 0].copy()
                                full = data[(weight, "I", g)][:, 0]
                                for rows, gt in rows_buy:
                                    base[rows] = gt
                                derived_mismatch += int((base != full).sum())
                            mech[str(weight)] = total / n_per_weight
                        entry["mechanism_by_weight"] = mech
                        entry["derived_net_mismatch"] = int(derived_mismatch)
                        entry["passed"] = bool(entry["common_pass"] and all(v > 0 for v in mech.values())
                                               and derived_mismatch == 0)
                    else:
                        entry["passed"] = bool(entry["common_pass"])
                    if kind == "R":
                        diagnostics["R"] = entry
                    else:
                        candidates[kind] = entry
                for kind in ("all_lower", "all_raise", "all_pass"):
                    diagnostics[kind] = candidate_score(data, kind, groups, scenes)
                qualifying = [k for k, v in candidates.items() if v["passed"]]
                selected = None
                if qualifying:
                    qualifying.sort(key=lambda k: (-candidates[k]["pooled"], 0 if k == "I" else 1))
                    selected = qualifying[0]
                record = dict(phase="dev", scenes_per_group=scenes, groups=groups, weights=list(TARGETS),
                              opponents=dict(X=DEV_OPPONENTS[0], Y=DEV_OPPONENTS[1]),
                              candidates=candidates, diagnostics=diagnostics, selected_kind=selected,
                              rule="I/Q: both weights mean positive and >=3 positive groups each; I also needs "
                                   "amortised G_T-G_H-c positive for both weights; choose largest pooled gain, "
                                   "tie prefers I; none passing stops the candidate experiment",
                              fit_fingerprint=sha256(OUT / "fit" / "fit.json"),
                              scripts=script_fingerprints(), versions=versions())
                write_once(OUT / "selection.json", record)
                print("dev selected", selected, {k: (round(v["pooled"], 1), v["passed"]) for k, v in candidates.items()},
                      flush=True)
        if args.phase in ("review", "all"):
            if not (OUT / "selection.json").exists():
                raise FileNotFoundError("run dev first")
            selection = json.loads((OUT / "selection.json").read_text())
            selected = selection["selected_kind"]
            if selected is None:
                review = dict(phase="review", skipped=True, passed=False,
                              reason="no candidate passed development; external compares B, R and exit only")
                write_json(OUT / "review.json", review)
            elif (OUT / "review.json").exists() and json.loads((OUT / "review.json").read_text()).get("passed") is not None:
                print("review already recorded", flush=True)
            else:
                groups, scenes = 4, SCENES["review"]
                data = run_inst_and_i(pool, "review", scenes, groups, ins, q, args.workers)
                if selected != "B":
                    data.update(run_kind(pool, "review", selected, scenes, groups, ins, q, args.workers))
                n_per_weight = groups * scenes * 4
                deltas, gains = {}, {}
                diff_blocks = []
                for g in range(groups):
                    d = np.zeros((scenes, 2))
                    for wi, weight in enumerate(TARGETS):
                        dm = _scene_means(data[(weight, selected, g)]) - _scene_means(data[(weight, "B", g)])
                        d[:, wi] = dm
                        gains.setdefault(str(weight), []).append(float((data[(weight, selected, g)][:, 0]
                                                                        - data[(weight, "B", g)][:, 0]).mean()))
                    diff_blocks.append(d)
                sampled = resample_means(diff_blocks, BOOT_REVIEW, BOOT_N)
                sampled_pool = np.array([0.5 * (s[:, 0] + s[:, 1]) for s in sampled])
                pooled_boot = sampled_pool.mean(0)
                gain_by_weight = {w: float(np.mean(v)) for w, v in gains.items()}
                ci_by_weight = {str(w): interval(sampled[wi][:, wi]) for wi, w in enumerate(TARGETS)}
                pooled_gain = float(np.mean(list(gain_by_weight.values())))
                pooled_ci = interval(pooled_boot)
                # top-five influential scenes, each removed individually
                total_sum = 0.0
                entries = []
                for g, d in enumerate(diff_blocks):
                    pooled_scene = 0.5 * (d[:, 0] + d[:, 1])
                    total_sum += float(pooled_scene.sum())
                    for s, v in enumerate(pooled_scene):
                        entries.append((abs(v), g, s, float(v)))
                n_total = groups * scenes
                entries.sort(key=lambda e: -e[0])
                top5 = []
                for _, g, s, v in entries[:5]:
                    without = (total_sum - v) / (n_total - 1)
                    top5.append(dict(group=g, scene_index=s, scene_pooled_delta=v,
                                     contribution=v / n_total, pooled_without=float(without),
                                     positive=bool(without > 0)))
                mechanism = None
                derived_mismatch = 0
                if selected == "I":
                    mechanism = {}
                    for weight in TARGETS:
                        total = 0.0
                        for g in range(groups):
                            inst = data[(weight, "_inst", g)]
                            base = data[(weight, "B", g)][:, 0].copy()
                            full = data[(weight, "I", g)][:, 0]
                            for key in ("a", "b"):
                                buy = inst[f"{key}_buy"]
                                contrib = (inst[f"{key}_gT"] - inst[f"{key}_gH"] - inst[f"{key}_fee"]).astype(np.float64)
                                total += float(contrib[buy].sum()) / 1e6
                                base[inst[f"{key}_rows"][buy]] = inst[f"{key}_gT"][buy]
                            derived_mismatch += int((base != full).sum())
                        mechanism[str(weight)] = total / n_per_weight
                passed = bool(all(v > 0 for v in gain_by_weight.values()) and pooled_ci[0] > 0
                              and all(t["positive"] for t in top5))
                if selected == "I":
                    passed = bool(passed and all(v > 0 for v in mechanism.values()) and derived_mismatch == 0)
                review = dict(phase="review", scenes_per_group=scenes, groups=groups, selected=selected,
                              opponents=dict(X=REVIEW_OPPONENTS[0], Y=REVIEW_OPPONENTS[1]),
                              gain_by_weight=gain_by_weight, ci_by_weight=ci_by_weight, pooled_gain=pooled_gain,
                              pooled_ci95=pooled_ci, positive_weights=int(sum(v > 0 for v in gain_by_weight.values())),
                              top5_scenes=top5, mechanism_by_weight=mechanism,
                              derived_net_mismatch=int(derived_mismatch) if selected == "I" else None,
                              passed=passed,
                              rule="both weights gain > 0; pooled paired 95% CI lower > 0; removing any of the top "
                                   "five scenes keeps pooled gain > 0; I: branch mechanism both weights > 0",
                              selection_fingerprint=sha256(OUT / "selection.json"),
                              scripts=script_fingerprints(), versions=versions())
                write_once(OUT / "review.json", review)
                print("review", selected, "passed", passed, "pooled", round(pooled_gain, 1), pooled_ci, flush=True)
            if not (OUT / "lock.json").exists():
                review = json.loads((OUT / "review.json").read_text())
                passed = bool(selected is not None and review.get("passed"))
                write_once(OUT / "lock.json", dict(
                    selected_kind=selected, review_passed=passed,
                    locked=(selected if passed else None),
                    external_mode=("selected" if passed else "B_R_only"),
                    fit_fingerprint=sha256(OUT / "fit" / "fit.json"),
                    selection_fingerprint=sha256(OUT / "selection.json"),
                    review_fingerprint=sha256(OUT / "review.json"),
                    weights=weights_manifest(), scripts=script_fingerprints(), versions=versions(),
                    external_schedule=dict(lineups=dict(hand=12288, mixed=12288, trained=12288, strong=49152, linear=3072),
                                           strong_shared_with_mixed=12288, strong_extra=36864,
                                           games_per_version=356352, versions=("B,R,exit" if not passed else
                                                                               f"B,R,{selected},exit")),
                    criteria=dict(strong_main="both weights delta>0, pooled CI lower>0, 6122102 delta lower>0",
                                  main_protection="both weights main delta>=0, pooled CI lower>-1000; both new versions' "
                                                  "main absolute and vs-exit CI lower>0",
                                  replacement="review, strong improvement, main protection, export consistency and "
                                              "strong top-five scene sensitivity all pass; else keep 6122102 stage-five",
                                  r_baseline="report R-B main/strong CI, per-weight direction and scene sensitivity; explanatory only"),
                    boot=dict(dev=BOOT_DEV, review=BOOT_REVIEW, external=stage7.BOOT_EXTERNAL, replicates=BOOT_N)))
                print("lock written", selected, passed, flush=True)
    print("elapsed", round(time.time() - started, 1), flush=True)


if __name__ == "__main__":
    main()
