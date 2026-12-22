"""Stage-five single-action enhancement: paired room copies, a ridge gain model and its review.

Interventions (plan section 3.1): I1-I5 skip a paid instrument the policy was about to use in
round k; P3 replaces a round-three active bid by the seat's legal minimum. Each copy starts
from the unchanged original trajectory, replaces one action, and both paths are played to the
end. Target: y = (G1 - G0) / 1e6. Decision: replace when the prediction is strictly positive.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time

import numpy as np
import torch

import stage5_play
from stage5 import (COLLECTION, OUT, SCENES_PER_GROUP, agent_name, init_worker, install_loader, interval,
                    lineups_for, paired_bootstrap, record_scenes, scene_overlap_report, script_fingerprints,
                    versions, weight_fingerprint, write_json, write_once)
from stage5_play import TABLE, binary_mask, predict

GAIN = OUT / "gain"
FIT_SCENES, DEV_SCENES = 4096, 1024
CHUNK = 128
LAMBDA = 0.01
MIN_SAMPLES, MIN_GROUP = 1024, 128
GAIN_BOOT = 2026122131
SELECTED = {}


def gain_chunk(task):
    scene, seats, spec, offset, agent, config, kinds = task
    install_loader()
    return stage5_play.play(scene, seats, lineups_for(spec, offset, len(scene)), agent, config, forks=kinds)


def run_gain(pool, split, label, group, scenes, agent, kinds, rotations):
    base = record_scenes(f"{label}-group{group}", split, group, scenes)
    seats = np.arange(scenes * rotations) % 4
    games = np.repeat(base, rotations, axis=0)
    tasks = [(games[o:o + CHUNK], seats[o:o + CHUNK], dict(kind="collection", group=group), o, agent,
              {"inference": "median"}, kinds) for o in range(0, len(games), CHUNK)]
    pieces = list(pool.map(gain_chunk, tasks, chunksize=1))
    merged = dict(net0=np.concatenate([p["net"] for p in pieces]),
                  details=np.concatenate([p["details"] for p in pieces]), scene=games, seat=seats)
    for kind in kinds:
        for key in ("triggered", "replaced", "net1", "replacement", "features"):
            merged[f"{kind}_{key}"] = np.concatenate([p["branch"][kind][key] for p in pieces])
    return merged


def collect(pool, label, registry, split, scenes, rotations, kinds):
    """Collect paired data for both batches. The scene list is shared by design and registered once."""
    for batch in (1, 2):
        agent = agent_name(SELECTED[batch], "A1")
        for group in range(4):
            path = GAIN / label / f"batch{batch}" / f"group{group}.npz"
            if path.exists():
                continue
            merged = run_gain(pool, split, registry, group, scenes, agent, kinds, rotations)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **merged)
            print(label, "batch", batch, "group", group,
                  {kind: int(merged[f"{kind}_triggered"].sum()) for kind in kinds}, flush=True)


def load_records(label, batch):
    return [np.load(GAIN / label / f"batch{batch}" / f"group{group}.npz") for group in range(4)]


def samples(records, kind):
    """Triggered samples of one kind: features, paired target and opponent group."""
    x, y, g = [], [], []
    for group, record in enumerate(records):
        marked = record[f"{kind}_triggered"]
        if not marked.any():
            continue
        x.append(record[f"{kind}_features"][marked])
        y.append((record[f"{kind}_net1"][marked] - record["net0"][marked]) / 1e6)
        g.append(np.full(int(marked.sum()), group))
    if not x:
        return np.zeros((0, 0)), np.zeros(0), np.zeros(0, np.int64)
    return np.concatenate(x), np.concatenate(y), np.concatenate(g)


def fit_ridge(x, y, binary, lam=LAMBDA):
    """Mean squared error + lam * ||w||^2 on standardized continuous columns; free intercept."""
    mean, scale = x.mean(0), x.std(0)
    scale = np.where(scale < 1e-8, 1., scale)
    z = np.where(binary, x, (x - mean) / scale)
    center = y.mean()
    weight = np.linalg.solve(z.T @ z / len(y) + lam * np.eye(z.shape[1]), z.T @ (y - center) / len(y))
    model = dict(mean=mean, scale=scale, binary=binary, weight=weight, intercept=float(center))
    fitted = predict(model, x)
    return model, dict(
        samples=int(len(y)), features=int(x.shape[1]), mean_target=float(center),
        positive_share=float((y > 0).mean()), in_sample_mse=float(((fitted - y) ** 2).mean()),
        baseline_mse=float(((center - y) ** 2).mean()), replace_rate=float((fitted > 0).mean()),
        in_sample_gain=float(np.where(fitted > 0, y, 0).mean()), always_gain=float(y.mean()))


def fit_all(kinds):
    GAIN.mkdir(parents=True, exist_ok=True)
    models, diagnostics = {}, {}
    for batch in (1, 2):
        records = load_records("fit", batch)
        for kind in kinds:
            x, y, g = samples(records, kind)
            per_group = [int((g == group).sum()) for group in range(4)]
            entry = dict(samples=int(len(y)), per_group=per_group,
                         eligible=bool(len(y) >= MIN_SAMPLES and min(per_group) >= MIN_GROUP),
                         always_gain=float(y.mean()) if len(y) else None)
            if entry["eligible"]:
                binary = binary_mask(kind)
                assert binary.shape[0] == x.shape[1]
                model, info = fit_ridge(x, y, binary)
                models[f"b{batch}_{kind}"] = model
                entry.update(info)
            diagnostics[f"b{batch}_{kind}"] = entry
            print("fit", batch, kind, entry, flush=True)
    np.savez_compressed(GAIN / "models.npz", **{f"{name}_{k}": np.asarray(v) for name, m in models.items()
                                                 for k, v in m.items()})
    write_json(GAIN / "fit.json", dict(kinds=list(kinds), lambda_=LAMBDA, min_samples=MIN_SAMPLES,
                                       min_group=MIN_GROUP, diagnostics=diagnostics,
                                       opponents=dict(lines=list(COLLECTION), snapshots="M=327680 in two seats, H=163840 in one"),
                                       scripts=script_fingerprints(), versions=versions()))
    return models, diagnostics


def load_models():
    path = GAIN / "models.npz"
    if not path.exists():
        return {}
    data = np.load(path)
    names = sorted({key.rsplit("_", 1)[0] for key in data.files})
    return {name: dict(mean=data[f"{name}_mean"], scale=data[f"{name}_scale"], binary=data[f"{name}_binary"],
                       weight=data[f"{name}_weight"], intercept=float(data[f"{name}_intercept"]))
            for name in names}


def mode_net(record, kind, mode, model=None):
    """Per-game net of the policy that applies the intervention under one decision mode."""
    marked = record[f"{kind}_triggered"]
    take = marked.copy()
    if mode == "regression" and marked.any():
        take[marked] = predict(model, record[f"{kind}_features"][marked]) > 0
    return np.where(take, record[f"{kind}_net1"], record["net0"]), take


def dev_report(kinds, models):
    report, table, per_scene = {}, [], {}
    for batch in (1, 2):
        records = load_records("dev", batch)
        for kind in kinds:
            for mode in ("always", "regression"):
                model = models.get(f"b{batch}_{kind}")
                if mode == "regression" and model is None:
                    continue
                blocks, group_gain, trigger, replace = [], [], [], []
                for record in records:
                    net, take = mode_net(record, kind, mode, model)
                    gain = (net - record["net0"]).reshape(-1, 4).mean(1)
                    blocks.append(gain[:, None])
                    group_gain.append(float(gain.mean()))
                    trigger.append(float(record[f"{kind}_triggered"].mean()))
                    replace.append(float(take.mean()))
                per_scene[(batch, kind, mode)] = blocks
                report[f"b{batch}_{kind}_{mode}"] = dict(
                    batch=batch, kind=kind, mode=mode, gain=float(np.mean(group_gain)),
                    ci95=interval(paired_bootstrap(blocks, GAIN_BOOT + batch)[:, 0]), group_gain=group_gain,
                    trigger_rate=float(np.mean(trigger)), replace_rate=float(np.mean(replace)))
    for kind in kinds:
        for mode in ("always", "regression"):
            if (1, kind, mode) not in per_scene or (2, kind, mode) not in per_scene:
                continue
            one, two = report[f"b1_{kind}_{mode}"], report[f"b2_{kind}_{mode}"]
            groups = [(a + b) / 2 for a, b in zip(one["group_gain"], two["group_gain"])]
            combined = (one["gain"] + two["gain"]) / 2
            boot = (paired_bootstrap(per_scene[(1, kind, mode)], GAIN_BOOT + 1)[:, 0]
                    + paired_bootstrap(per_scene[(2, kind, mode)], GAIN_BOOT + 2)[:, 0]) / 2
            table.append(dict(kind=kind, mode=mode, gain_b1=one["gain"], gain_b2=two["gain"], combined=combined,
                              combined_ci95=interval(boot), group_gain=groups,
                              positive_groups=int(sum(g > 0 for g in groups)),
                              eligible=bool(one["gain"] > 0 and two["gain"] > 0 and sum(g > 0 for g in groups) >= 3),
                              trigger_rate=(one["trigger_rate"] + two["trigger_rate"]) / 2,
                              replace_rate=(one["replace_rate"] + two["replace_rate"]) / 2))
    passing = [row for row in table if row["eligible"]]
    passing.sort(key=lambda row: (-row["combined"], row["mode"] != "always", TABLE.index(row["kind"])))
    return dict(per_batch=report, table=table, finalist=passing[0] if passing else None,
                rule="both batch gains > 0 and at least three combined opponent groups > 0; largest combined "
                     "gain; exact ties prefer the simple rule, then the table order")


def review(pool, finalist, models):
    """Run the finalist live on new U/V scenes, paired with each batch's unmodified winner."""
    modes = ["always", "regression"] if finalist["mode"] == "regression" else ["always"]
    results = {}
    for batch in (1, 2):
        agent = agent_name(SELECTED[batch], "A1")
        for group in range(4):
            base = record_scenes(f"gain-review-group{group}", "enhance_review", group, SCENES_PER_GROUP)
            games = np.repeat(base, 4, axis=0)
            seats = np.arange(len(games)) % 4
            lineups = lineups_for(dict(kind="internal", phase="review", group=group), 0, len(games))
            nets = {}
            for offset in range(0, len(games), CHUNK):
                sl = slice(offset, offset + CHUNK)
                nets.setdefault("original", []).append(
                    stage5_play.play(games[sl], seats[sl], lineups[sl], agent, {"inference": "median"})["net"])
                for mode in modes:
                    intervention = dict(kind=finalist["kind"], mode=mode,
                                        model=models.get(f"b{batch}_{finalist['kind']}"))
                    nets.setdefault(mode, []).append(stage5_play.play(
                        games[sl], seats[sl], lineups[sl], agent, {"inference": "median"},
                        intervention=intervention)["net"])
            for mode, parts in nets.items():
                results.setdefault(mode, {}).setdefault(batch, {})[group] = np.concatenate(parts)
            print("gain review batch", batch, "group", group,
                  {m: round(float(np.concatenate(p).mean())) for m, p in nets.items()}, flush=True)
    report = dict(scenes_per_group=SCENES_PER_GROUP, finalist=finalist, modes=modes, batches={})
    boots = {}
    for mode in modes:
        blocks = [np.stack([(results[mode][batch][group] - results["original"][batch][group]).reshape(-1, 4).mean(1)
                            for batch in (1, 2)], 1) for group in range(4)]
        boot = paired_bootstrap(blocks, GAIN_BOOT + 40 + modes.index(mode))
        point = np.mean([block.mean(0) for block in blocks], 0)
        boots[mode] = boot, point
        report["batches"][mode] = dict(
            pooled=dict(gain=float(point.mean()), ci95=interval(boot.mean(1))),
            per_batch={str(batch): dict(gain=float(point[batch - 1]), ci95=interval(boot[:, batch - 1]),
                                        group_gain=[float(block[:, batch - 1].mean()) for block in blocks])
                       for batch in (1, 2)})
    final = report["batches"][finalist["mode"]]
    report["passed"] = bool(final["pooled"]["ci95"][0] > 0 and all(v["gain"] > 0 for v in final["per_batch"].values()))
    if finalist["mode"] == "regression":
        boot_r, point_r = boots["regression"]
        boot_a, point_a = boots["always"]
        report["regression_minus_always"] = dict(
            pooled=dict(gain=float((point_r - point_a).mean()), ci95=interval((boot_r - boot_a).mean(1))),
            per_batch={str(batch): dict(gain=float(point_r[batch - 1] - point_a[batch - 1]),
                                        ci95=interval(boot_r[:, batch - 1] - boot_a[:, batch - 1]))
                       for batch in (1, 2)})
    return report


def main():
    global SELECTED
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fit", "dev", "review", "all"), default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fit-scenes", type=int, default=FIT_SCENES)
    parser.add_argument("--dev-scenes", type=int, default=DEV_SCENES)
    args = parser.parse_args()
    install_loader()
    torch.set_num_threads(1)
    selection = json.loads((OUT / "selection.json").read_text())
    SELECTED = {int(b): s for b, s in selection["selected"].items()}
    kinds = TABLE
    started = time.time()
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
        if args.phase in ("fit", "all"):
            collect(pool, "fit", "fit", "fit", args.fit_scenes, 1, kinds)
            fit_all(kinds)
        models = load_models()
        if args.phase in ("dev", "all"):
            collect(pool, "dev", "gain-dev", "enhance_dev", args.dev_scenes, 4, kinds)
            report = dev_report(kinds, models)
            write_json(GAIN / "dev.json", report)
            print("finalist", report["finalist"], flush=True)
            if report["finalist"] is not None and not (GAIN / "finalist.json").exists():
                write_once(GAIN / "finalist.json", dict(
                    finalist=report["finalist"], rule=report["rule"], selected=selection["selected"],
                    weights=[weight_fingerprint(agent_name(s, "A1")) for s in SELECTED.values()],
                    scenes=scene_overlap_report(), scripts=script_fingerprints(), versions=versions()))
        if args.phase in ("review", "all"):
            path = GAIN / "finalist.json"
            if not path.exists():
                print("enhancement ended: no intervention passed development", flush=True)
                return
            outcome = review(pool, json.loads(path.read_text())["finalist"], models)
            write_json(GAIN / "review.json", outcome)
            if not (GAIN / "lock.json").exists():
                write_once(GAIN / "lock.json", dict(
                    finalist=outcome["finalist"], passed=outcome["passed"], review=outcome,
                    selected=selection["selected"], scenes=scene_overlap_report(),
                    scripts=script_fingerprints(), versions=versions()))
            print("gain review passed", outcome["passed"],
                  {m: v["pooled"] for m, v in outcome["batches"].items()}, flush=True)
    print("elapsed", round(time.time() - started, 1), flush=True)


if __name__ == "__main__":
    main()
