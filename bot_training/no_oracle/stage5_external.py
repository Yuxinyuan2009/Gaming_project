"""Locked stage-five external evaluation with per-game records and a synchronized scene bootstrap.

Fixed schedule (plan section 4): main lineups hand / mixed / trained with 12,288 scenes each and
four seat rotations; additional lineups linear / strong with 3,072 scenes. Versions on the main
schedule: six A1 median, six A0 sample, the two selected A1 sample, a shared exit, and the two
enhanced policies when the enhancement review passed. Every statistic pools the four seats of a
scene first, then resamples scenes within each lineup, synchronously for all versions and seeds.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time

import numpy as np

from stage5 import (ADDITIONAL, ADDITIONAL_SCENES, BATCHES, CANDIDATES, EXTERNAL_LINEUPS, LINEUPS, MAIN_SCENES,
                    OUT, agent_name, batch_of, evaluate_spec, game_arrays, init_worker, install_loader, interval,
                    paired_bootstrap, record_scenes, scene_overlap_report, script_fingerprints, summary_metrics,
                    versions, write_json, write_once)
from stage5_gain import GAIN, load_models

EXTERNAL = OUT / "external"
BOOT = 2026122141


def planned_versions():
    lock = json.loads((OUT / "lock.json").read_text())
    selected = {int(b): s for b, s in lock["selected"].items()}
    gain_path = GAIN / "lock.json"
    enhanced = bool(gain_path.exists() and json.loads(gain_path.read_text())["passed"])
    models = load_models() if enhanced else {}
    finalist = json.loads(gain_path.read_text())["finalist"] if enhanced else None
    main = []
    for seed in CANDIDATES:
        batch = batch_of(seed)
        chosen = seed in selected.values()
        main.append(dict(key=f"A1-median-{seed}", role="A1 median", agent=agent_name(seed, "A1"),
                         config={"inference": "median"}, batch=batch, seed=seed))
        main.append(dict(key=f"A0-sample-{seed}", role="A0 sample", agent=agent_name(seed, "A0"),
                         config={"inference": "sample"}, batch=batch, seed=seed))
        if chosen:
            main.append(dict(key=f"A1-sample-{seed}", role="A1 sample", agent=agent_name(seed, "A1"),
                             config={"inference": "sample"}, batch=batch, seed=seed))
        if enhanced and chosen:
            main.append(dict(key=f"enhanced-{seed}", role="enhanced", agent=agent_name(seed, "A1"),
                             config={"inference": "median"}, batch=batch, seed=seed,
                             intervention=dict(kind=finalist["kind"], mode=finalist["mode"],
                                               model=models.get(f"b{batch}_{finalist['kind']}"))))
    additional = [v for v in main if v["role"] in ("A1 median", "enhanced")]
    return dict(selected=selected, enhanced=enhanced, finalist=finalist, main=main, additional=additional)


def run_chunk_extra(task):
    scene, seats, spec, offset, variant = task
    import stage5_play
    from stage5 import lineups_for
    install_loader()
    lineups = lineups_for(spec, offset, len(scene))
    outcome = stage5_play.play(scene, seats, lineups, variant["agent"], variant["config"],
                               intervention=variant.get("intervention"))
    columns = np.column_stack((outcome["net"], outcome["details"])).astype(np.int64)
    extra = {}
    if variant.get("intervention"):
        record = outcome["branch"][variant["intervention"]["kind"]]
        extra = dict(triggered=record["triggered"], replaced=record["replaced"])
    return columns, extra


def evaluate_lineup(pool, split, index, name, scenes, variants):
    spec = dict(kind="external", lineup=list(EXTERNAL_LINEUPS[name]))
    base = record_scenes(f"external-{name}", split, index, scenes)
    games = np.repeat(base, 4, axis=0)
    seats = np.arange(len(games)) % 4
    path = EXTERNAL / f"{name}.npz"
    if path.exists():
        data = np.load(path)
        return {key: data[key] for key in data.files if key not in ("scene", "seat")}, data
    exit_columns = evaluate_spec(pool, split, index, scenes, spec, [("exit", {})])[0]
    saved = dict(exit=exit_columns, scene=games, seat=seats)
    for variant in variants:
        tasks = [(games[o:o + 128], seats[o:o + 128], spec, o, variant) for o in range(0, len(games), 128)]
        pieces = list(pool.map(run_chunk_extra, tasks, chunksize=1))
        saved[variant["key"]] = np.concatenate([piece[0] for piece in pieces])
        if pieces[0][1]:
            saved[variant["key"] + "_triggered"] = np.concatenate([p[1]["triggered"] for p in pieces])
            saved[variant["key"] + "_replaced"] = np.concatenate([p[1]["replaced"] for p in pieces])
        print("external", name, variant["key"], round(float(saved[variant["key"]][:, 0].mean())), flush=True)
    np.savez_compressed(path, **saved)
    return {key: value for key, value in saved.items() if key not in ("scene", "seat")}, saved


def scene_means(saved, keys, scenes):
    return np.stack([saved[key][:, 0].reshape(scenes, 4).mean(1) for key in keys], axis=1)


def summarize(lineups, data, variants, keys, scenes_of, selected, enhanced, label):
    """Absolute returns and the pre-determined paired comparisons for one schedule."""
    index = {key: i for i, key in enumerate(keys)}
    blocks = [scene_means(data[name], keys, scenes_of[name]) for name in lineups]
    boot = paired_bootstrap(blocks, BOOT)
    point = np.mean([block.mean(0) for block in blocks], 0)
    per_lineup = {name: dict(boot=paired_bootstrap([block], BOOT + 10 + i), point=block.mean(0))
                  for i, (name, block) in enumerate(zip(lineups, blocks))}

    def absolute(key):
        column = index[key]
        return dict(mean=float(point[column]), ci95=interval(boot[:, column]))

    a1 = {batch: [f"A1-median-{s}" for s in BATCHES[batch]] for batch in (1, 2)}
    a0 = {batch: [f"A0-sample-{s}" for s in BATCHES[batch]] for batch in (1, 2)}
    sel = {batch: f"A1-median-{selected[batch]}" for batch in (1, 2)}
    sel_sample = {batch: f"A1-sample-{selected[batch]}" for batch in (1, 2)}
    enhanced_key = {batch: f"enhanced-{selected[batch]}" for batch in (1, 2)}
    deliverable = {batch: enhanced_key[batch] if enhanced else sel[batch] for batch in (1, 2)}

    def columns_for(spec, batch):
        """Spec may be a callable returning keys, a dict batch->key(s), or a key list."""
        value = spec(batch) if callable(spec) else spec
        value = value[batch] if isinstance(value, dict) else value
        if isinstance(value, str):
            value = [value]
        return [index[k] for k in value if k in index]

    def paired_batch(treatment, baseline):
        """Per-batch paired comparisons and their equal-weight pooled interval."""
        out = {}
        columns_t, columns_b = {}, {}
        for batch in (1, 2):
            t = columns_for(treatment, batch)
            b = columns_for(baseline, batch)
            out[str(batch)] = dict(gain=float(point[t].mean() - point[b].mean()), ci95=interval(boot[:, t].mean(1) - boot[:, b].mean(1)))
            columns_t[batch], columns_b[batch] = t, b
        spread = np.mean([boot[:, columns_t[batch]].mean(1) - boot[:, columns_b[batch]].mean(1) for batch in (1, 2)], axis=0)
        out["pooled"] = dict(gain=float(np.mean([out[str(batch)]["gain"] for batch in (1, 2)])), ci95=interval(spread))
        return out

    def absolute_batch(spec):
        out = {}
        for batch in (1, 2):
            columns = columns_for(spec, batch)
            out[str(batch)] = dict(mean=float(point[columns].mean()), ci95=interval(boot[:, columns].mean(1)))
        spread = np.mean([boot[:, columns_for(spec, batch)].mean(1) for batch in (1, 2)], axis=0)
        out["pooled"] = dict(mean=float(np.mean([out[str(batch)]["mean"] for batch in (1, 2)])), ci95=interval(spread))
        return out

    report = dict(schedule=label, lineups=list(lineups), keys=keys, absolute={key: absolute(key) for key in keys},
                  absolute_by_seed={key: absolute_batch(key) for key in keys},
                  per_lineup={name: {key: dict(mean=float(per_lineup[name]["point"][index[key]]),
                                               ci95=interval(per_lineup[name]["boot"][:, index[key]])) for key in keys}
                              for name in lineups},
                  comparisons={})

    def add_comparison(name, treatment, baseline):
        # A comparison is reported only when both sides exist for both batches on this schedule.
        if all(columns_for(treatment, batch) and columns_for(baseline, batch) for batch in (1, 2)):
            report["comparisons"][name] = paired_batch(treatment, baseline)

    def add_absolute(name, spec):
        if all(columns_for(spec, batch) for batch in (1, 2)):
            report["comparisons"][name] = absolute_batch(spec)

    add_comparison("selection_value", sel, a1)
    add_comparison("selected_vs_exit", sel, ["exit"])
    add_comparison("deliverable_vs_exit", deliverable, ["exit"])
    add_absolute("selected_absolute", sel)
    add_absolute("deliverable_absolute", deliverable)
    add_comparison("A1_median_vs_A0_sample", a1, a0)
    add_comparison("A1_sample_vs_A0_sample", sel_sample, lambda batch: [f"A0-sample-{selected[batch]}"])
    add_comparison("A1_median_vs_A1_sample", sel, sel_sample)
    if enhanced:
        add_comparison("enhanced_vs_selected", enhanced_key, sel)
    verdicts = {}
    if "selection_value" in report["comparisons"]:
        verdicts["selection_value"] = bool(all(report["comparisons"]["selection_value"][str(b)]["gain"] > 0 for b in (1, 2))
                                           and report["comparisons"]["selection_value"]["pooled"]["ci95"][0] > 0)
    if "selected_vs_exit" in report["comparisons"]:
        verdicts["participation"] = bool(all(report["comparisons"]["selected_vs_exit"][str(b)]["gain"] > 0 for b in (1, 2))
                                         and report["comparisons"]["selected_vs_exit"]["pooled"]["ci95"][0] > 0)
    if "selected_absolute" in report["comparisons"]:
        verdicts["profitability"] = bool(all(report["comparisons"]["selected_absolute"][str(b)]["mean"] > 0 for b in (1, 2))
                                         and report["comparisons"]["selected_absolute"]["pooled"]["ci95"][0] > 0)
    if "deliverable_vs_exit" in report["comparisons"] and "deliverable_absolute" in report["comparisons"]:
        verdicts["batch1_deliverable"] = bool(report["comparisons"]["deliverable_vs_exit"]["1"]["ci95"][0] > 0
                                              and report["comparisons"]["deliverable_absolute"]["1"]["ci95"][0] > 0)
    if "enhanced_vs_selected" in report["comparisons"]:
        verdicts["intervention"] = bool(all(report["comparisons"]["enhanced_vs_selected"][str(b)]["gain"] > 0 for b in (1, 2))
                                        and report["comparisons"]["enhanced_vs_selected"]["pooled"]["ci95"][0] > 0)
    report["verdicts"] = verdicts
    return report


def decompose(saved, key):
    columns = saved[key]
    assert columns.ndim == 2 and columns.shape[1] == 13, (key, columns.shape)
    arrays = game_arrays(columns)
    net = arrays["net"]
    n = len(net)
    big = net > 10 ** 6
    k = max(1, int(np.ceil(.01 * n)))
    worst = np.sort(net, kind="stable")[:k]
    entry = summary_metrics(columns)
    entry.update(
        over1m=dict(games=int(big.sum()), share=float(big.mean()), contribution=float(net[big].sum() / n),
                    rest=float(net[~big].sum() / n), conditional=float(net[big].mean()) if big.any() else None),
        worst1pct_contribution=float(worst.sum() / n))
    if key + "_triggered" in saved:
        entry["trigger_rate"] = float(saved[key + "_triggered"].mean())
        entry["replace_rate"] = float(saved[key + "_replaced"].mean())
    return entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    install_loader()
    plan = planned_versions()
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    main_keys = ["exit", *[v["key"] for v in plan["main"]]]
    additional_keys = ["exit", *[v["key"] for v in plan["additional"]]]
    scenes_of = {"hand": MAIN_SCENES, "mixed": MAIN_SCENES, "trained": MAIN_SCENES,
                 "linear": ADDITIONAL_SCENES, "strong": ADDITIONAL_SCENES}
    overlap = scene_overlap_report()
    manifest = dict(selected={str(b): s for b, s in plan["selected"].items()}, enhanced=plan["enhanced"],
                    finalist=plan["finalist"], main_keys=main_keys, additional_keys=additional_keys,
                    main_lineups=list(LINEUPS), additional_lineups=list(ADDITIONAL),
                    lineups={name: list(EXTERNAL_LINEUPS[name]) for name in scenes_of},
                    scenes_per_lineup=scenes_of, seat_rotations=4,
                    versions=plan["main"], additional_versions=plan["additional"], overlap=overlap,
                    scripts=script_fingerprints(), environment=versions(), boot=5000)
    manifest_path = EXTERNAL / "manifest.json"
    if manifest_path.exists():
        recorded = json.loads(manifest_path.read_text())
        assert recorded["main_keys"] == main_keys and recorded["additional_keys"] == additional_keys, "locked manifest differs"
        assert recorded["scenes_per_lineup"] == scenes_of
    else:
        assert not overlap["cross_overlaps"] and not overlap["within_duplicates"], overlap
        write_once(manifest_path, manifest)
    started = time.time()
    data = {}
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
        for split, lineups, variants in (("test", list(LINEUPS), plan["main"]),
                                         ("additional", list(ADDITIONAL), plan["additional"])):
            for name in lineups:
                index = LINEUPS[name] if split == "test" else ADDITIONAL[name]
                scenes = scenes_of[name]
                _, saved = evaluate_lineup(pool, split, index, name, scenes, variants)
                data[name] = saved
    main = summarize(list(LINEUPS), data, plan["main"], main_keys, scenes_of, plan["selected"], plan["enhanced"], "main")
    additional = summarize(list(ADDITIONAL), data, plan["additional"], additional_keys, scenes_of,
                           plan["selected"], plan["enhanced"], "additional")
    decomposition = {name: {key: decompose(data[name], key) for key in (main_keys if name in LINEUPS else additional_keys)
                            if key in data[name]} for name in data}
    report = dict(selected={str(b): s for b, s in plan["selected"].items()}, enhanced=plan["enhanced"],
                  finalist=plan["finalist"], main=main, additional=additional,
                  decomposition=decomposition, overlap=overlap, elapsed_seconds=round(time.time() - started, 1))
    write_json(EXTERNAL / "report.json", report)
    print(json.dumps(dict(main_verdicts=main["verdicts"],
                          selected={b: main["absolute"][f"A1-median-{s}"] for b, s in plan["selected"].items()},
                          selection_value=main["comparisons"]["selection_value"],
                          participation=main["comparisons"]["selected_vs_exit"],
                          profitability=main["comparisons"]["selected_absolute"],
                          deliverable=main["comparisons"]["deliverable_vs_exit"],
                          deliverable_absolute=main["comparisons"]["deliverable_absolute"],
                          enhanced=main["comparisons"].get("enhanced_vs_selected")), indent=1), flush=True)
    print("external complete", report["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
