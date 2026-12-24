"""Stage-seven data collection and policy-tree fitting (split set -> action set).

Two independent datasets (codes 1 and 2): four fit opponent groups x 32,768 scenes x one balanced
experiment seat x two weights.  Every original game follows B; at step 8 class A/B games fork T/H
and at step 9 active bids fork lower/raise/pass.  Split structure is determined only on the split
set; leaf actions are locked on the action set."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import time

import numpy as np

import stage7
import stage7_play
from stage7 import (COUNTS, DEV_OPPONENTS, FIT_LINES, OUT, SCENE_CODES, TARGETS, scene_seeds,
                    script_fingerprints, sha256, versions, weights_manifest, write_json, write_once)
from stage7_features import I_SPEC, Q_SPEC, feature_spec
from stage7_tree import decide_leaf_actions, fit_tree

FIT = OUT / "fit"
CHUNK = 128


def collect_task(task):
    return stage7_play.execute_chunk(task)


def _empty_face(kind, width):
    return np.zeros((0, width))


def collect(pool, stage, workers):
    """Collect all four groups for both weights of one dataset (stage = split | action)."""
    (FIT / stage).mkdir(parents=True, exist_ok=True)
    started = time.time()
    for weight in TARGETS:
        target = stage7_play.Target("B", base=f"C-{weight}-a1")
        for group in range(4):
            path = FIT / stage / f"w{weight}-g{group}.npz"
            if path.exists():
                print("fit collect cached", stage, weight, group, flush=True)
                continue
            scenes = scene_seeds(stage, group, COUNTS[stage])
            seats = np.arange(COUNTS[stage]) % 4
            spec = dict(kind="fit", group=group)
            offsets = list(range(0, COUNTS[stage], CHUNK))
            tasks = [(scenes[o:o + CHUNK], seats[o:o + CHUNK], spec, o, target, ("inst", "q")) for o in offsets]
            pieces = list(pool.map(collect_task, tasks, chunksize=1))
            keys = ("a_scene", "a_x", "a_d", "a_mech", "b_scene", "b_x", "b_d", "b_mech",
                    "q_scene", "q_x", "q_dl", "q_dr", "q_dp", "q_b0", "q_low", "q_high")
            acc = {k: [] for k in keys}
            counts = Counter()
            for piece, offset in zip(pieces, offsets, strict=True):
                net = piece["net"]
                extras = piece["extras"]
                br = piece["branches"]
                faces = piece["faces"]
                counts["games"] += len(net)
                counts["r5_reached"] += int(extras[:, stage7_play.EI["r5_reached"]].sum())
                cc = extras[:, stage7_play.EI["class_code"]]
                counts["classA"] += int((cc == 1).sum())
                counts["classB"] += int((cc == 2).sum())
                counts["r5_bid_reached"] += int(extras[:, stage7_play.EI["r5_bid_reached"]].sum())
                counts["active_bids"] += int(extras[:, stage7_play.EI["b_active"]].sum())
                counts["tool_mismatch"] += int(extras[:, stage7_play.EI["tool_mismatch"]].sum())
                for key, cls in (("A", "a"), ("B", "b")):
                    face = faces.get(key, dict(rows=np.zeros(0, np.int64), x=_empty_face("I", 28)))
                    rows = face["rows"]
                    if len(rows):
                        assert br["t_mask"][rows].all()
                        g_t = br["gT"][rows]
                        g_h = br["gH"][rows]
                        fee = extras[rows, stage7_play.EI["t_fee"]]
                        acc[f"{cls}_scene"].append(offset + rows)
                        acc[f"{cls}_x"].append(np.asarray(face["x"], dtype=np.float64))
                        acc[f"{cls}_d"].append((g_t - net[rows]) / 1e6)
                        acc[f"{cls}_mech"].append((g_t - g_h - fee) / 1e6)
                qface = faces.get("Q", dict(rows=np.zeros(0, np.int64), x=np.zeros((0, 27))))
                rows = qface["rows"]
                if len(rows):
                    d_l = np.where(br["ql_mask"][rows], (br["gLower"][rows] - net[rows]) / 1e6, 0.0)
                    d_r = np.where(br["qr_mask"][rows], (br["gRaise"][rows] - net[rows]) / 1e6, 0.0)
                    d_p = np.where(br["qp_mask"][rows], (br["gPass"][rows] - net[rows]) / 1e6, 0.0)
                    acc["q_scene"].append(offset + rows)
                    acc["q_x"].append(np.asarray(qface["x"], dtype=np.float64))
                    acc["q_dl"].append(d_l)
                    acc["q_dr"].append(d_r)
                    acc["q_dp"].append(d_p)
                    acc["q_b0"].append(extras[rows, stage7_play.EI["b0"]])
                    acc["q_low"].append(br["lower_bid"][rows])
                    acc["q_high"].append(br["raise_bid"][rows])
            widths = dict(a_x=28, b_x=28, q_x=27)
            arrays = {}
            for k in keys:
                if acc[k]:
                    arrays[k] = np.concatenate(acc[k])
                elif k.endswith("_x"):
                    arrays[k] = np.zeros((0, widths[k]), np.float64)
                else:
                    arrays[k] = np.zeros(0, np.int64)
            arrays["counts"] = np.array(json.dumps(dict(counts)), dtype="U")
            np.savez_compressed(path, **arrays)
            print("fit collect", stage, weight, group, dict(counts),
                  "elapsed", round(time.time() - started, 1), flush=True)


def _load(stage, weight, group, kind):
    data = np.load(FIT / stage / f"w{weight}-g{group}.npz")
    if kind == "A":
        return data["a_x"], data["a_d"], data["a_mech"], data["a_scene"]
    if kind == "B":
        return data["b_x"], data["b_d"], data["b_mech"], data["b_scene"]
    return (data["q_x"], data["q_dl"], data["q_dr"], data["q_dp"], data["q_scene"], data["q_b0"],
            data["q_low"], data["q_high"])


def dataset(stage, kind):
    """Stack both weights and four groups with stratum metadata (weight index, group)."""
    xs, scene, weight, group = [], [], [], []
    if kind in ("A", "B"):
        ds, mechs = [], []
        for wi, w in enumerate(TARGETS):
            for g in range(4):
                x, d, mech, sc = _load(stage, w, g, kind)
                xs.append(x); ds.append(d); mechs.append(mech); scene.append(sc)
                weight.append(np.full(len(sc), wi, np.int64)); group.append(np.full(len(sc), g, np.int64))
        return dict(x=np.concatenate(xs), d=np.concatenate(ds), mech=np.concatenate(mechs),
                    scene=np.concatenate(scene), weight=np.concatenate(weight), group=np.concatenate(group))
    dl, dr, dp = [], [], []
    for wi, w in enumerate(TARGETS):
        for g in range(4):
            x, l, r, p, sc, b0, low, high = _load(stage, w, g, kind)
            xs.append(x); dl.append(l); dr.append(r); dp.append(p); scene.append(sc)
            weight.append(np.full(len(sc), wi, np.int64)); group.append(np.full(len(sc), g, np.int64))
    return dict(x=np.concatenate(xs), dl=np.concatenate(dl), dr=np.concatenate(dr), dp=np.concatenate(dp),
                scene=np.concatenate(scene), weight=np.concatenate(weight), group=np.concatenate(group))


def _counts_summary():
    out = {}
    for stage in ("split", "action"):
        for wi, w in enumerate(TARGETS):
            for g in range(4):
                data = np.load(FIT / stage / f"w{w}-g{g}.npz")
                out[f"{stage}-{w}-g{g}"] = json.loads(str(data["counts"]))
    return out


def fit_all():
    started = time.time()
    trees = {}
    specs = dict(I=feature_spec("I"), Q=feature_spec("Q"))
    # instrument trees (class A and class B)
    i_records = {}
    for kind, actions, default in (("A", ["skip", "buy"], "skip"), ("B", ["skip", "buy"], "skip")):
        split = dataset("split", kind)
        action = dataset("action", kind)
        d_split = np.column_stack([np.zeros(len(split["x"])), split["d"]])
        d_action = np.column_stack([np.zeros(len(action["x"])), action["d"]])
        tree = fit_tree(split["x"], d_split, specs["I"], split["weight"], split["group"], split["scene"])
        leaf_actions, diag = decide_leaf_actions(tree, specs["I"], action["x"], d_action, actions,
                                                 action["weight"], action["group"], action["scene"],
                                                 mech=action["mech"])
        i_records[kind] = dict(spec=specs["I"], nodes=tree, leaf_actions=leaf_actions, diagnostics=diag,
                               actions=actions, split_rows=int(len(split["x"])), action_rows=int(len(action["x"])),
                               split_mech_mean=float(split["mech"].mean()) if len(split["mech"]) else None,
                               action_mech_mean=float(action["mech"].mean()) if len(action["mech"]) else None)
        print("tree I", kind, "split rows", len(split["x"]), "action rows", len(action["x"]),
              "leaf actions", leaf_actions, flush=True)
    trees["I"] = i_records
    split = dataset("split", "Q")
    action = dataset("action", "Q")
    d_split = np.column_stack([np.zeros(len(split["x"])), split["dl"], split["dr"]])
    d_action = np.column_stack([np.zeros(len(action["x"])), action["dl"], action["dr"]])
    q_tree = fit_tree(split["x"], d_split, specs["Q"], split["weight"], split["group"], split["scene"])
    leaf_actions, diag = decide_leaf_actions(q_tree, specs["Q"], action["x"], d_action,
                                             ["keep", "lower", "raise"], action["weight"], action["group"],
                                             action["scene"], mech=None)
    trees["Q"] = dict(spec=specs["Q"], nodes=q_tree, leaf_actions=leaf_actions, diagnostics=diag,
                      actions=["keep", "lower", "raise"], split_rows=int(len(split["x"])),
                      action_rows=int(len(action["x"])),
                      pass_branch_mean=dict(split=float(split["dp"].mean()) if len(split["dp"]) else None,
                                            action=float(action["dp"].mean()) if len(action["dp"]) else None))
    print("tree Q", "split rows", len(split["x"]), "action rows", len(action["x"]),
          "leaf actions", leaf_actions, flush=True)
    record = dict(trees=trees, specs=specs, counts=_counts_summary(),
                  datasets=dict(scene_codes={"split": SCENE_CODES["split"], "action": SCENE_CODES["action"]},
                                seed_base=stage7.SEED_BASE, scenes_per_group=COUNTS["split"],
                                note="rows are triggered original games; weight=1/(8*32768) per original game "
                                     "with original-game denominators; leaf actions locked on action set"),
                  scripts=script_fingerprints(), versions=versions(), weights=weights_manifest())
    write_once(FIT / "fit.json", record)
    print("fit.json written; elapsed", round(time.time() - started, 1), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("collect", "fit", "all"), default="all")
    parser.add_argument("--stage", choices=("split", "action"), default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    FIT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    if args.phase in ("collect", "all"):
        stages = [args.stage] if args.stage else ["split", "action"]
        with ProcessPoolExecutor(args.workers) as pool:
            for stage in stages:
                collect(pool, stage, args.workers)
    if args.phase in ("fit", "all"):
        fit_all()
    print("done elapsed", round(time.time() - started, 1), flush=True)


if __name__ == "__main__":
    main()
