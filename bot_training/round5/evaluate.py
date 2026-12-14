"""Evaluate locked checkpoints. Replay complete games and bootstrap paired profits."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np

from collect import BATCH, GROUPS, OUT, SIZES, groups, manifest, play, verify
from train import apply, write
from bots.round5 import CHECKPOINT, FACTORS

NAMES = ("base", "full", "fixed", "no_history", "no_evidence")
REPLICATES = 5000


def frozen():
    selection = json.loads((OUT / "selection.json").read_text())
    models = {}
    for name, metadata in selection["models"].items():
        path = OUT / f"{name}.json"
        assert sha256(path.read_bytes()).hexdigest() == metadata["sha256"]
        models[name] = json.loads(path.read_text())
    assert CHECKPOINT.read_bytes() == (OUT / "full.json").read_bytes()
    return selection, models


def audit(task):
    group, seeds, seats, tape, net, won, expensive = task
    actual = play(group, seeds, seats, deployed=True)
    np.testing.assert_array_equal(actual["tape"], tape)
    for name, expected in zip(("net", "won", "expensive"), (net, won, expensive)):
        np.testing.assert_array_equal(actual[name][:, 0], expected)


def evaluate(pool, split, group, selection, models):
    with np.load(OUT / f"{split}_{group}.npz") as f:
        data = dict(f)
    np.testing.assert_array_equal(data["seeds"], manifest(split, group))
    rows = np.arange(len(data["seat"]))
    columns = dict(base=np.zeros_like(rows), fixed=np.full_like(rows, selection["fixed_column"]))
    columns.update({name: apply(model, data) for name, model in models.items()})
    result = {key: np.column_stack([data[key][rows, columns[name]] for name in NAMES])
              for key in ("net", "won", "expensive", "amounts")}
    result["reached"] = data["reached"]
    # Compare the deployed controller on the same games, including earlier actions.
    tape = data["tape"].copy()
    tape[rows, 9, data["seat"]] = result["amounts"][:, 1]
    tasks = []
    for i in range(0, len(rows), BATCH):
        sl = slice(i, i+BATCH)
        tasks.append((group, data["seeds"][sl], data["seat"][sl], tape[sl],
                      *(result[k][sl, 1] for k in ("net", "won", "expensive"))))
    list(pool.map(audit, tasks))
    # Unchanged decisions already have the original engine outcome. Replay each
    # distinct changed alternative once, sharing it between controls if needed.
    used = {(i, j) for i, j in enumerate(columns["full"])}
    checks = set()
    for name in ("fixed", "no_history", "no_evidence"):
        checks.update((i, j) for i, j in enumerate(columns[name]) if j and (i, j) not in used)
    if checks:
        i, j = np.array(sorted(checks)).T
        verify(group, data, i, j)
    print("Verified", split, group, len(rows), "games and", len(checks), "additional bids", flush=True)
    return result


def describe(data):
    net, won, expensive, amounts = (data[k] for k in ("net", "won", "expensive", "amounts"))
    reached = data["reached"]
    n = len(net)
    report = dict(games=n, reached=int(reached.sum()), strategies={})
    for k, name in enumerate(NAMES):
        win, base = won[:, k], won[:, 0]
        changed = amounts[:, k] != amounts[:, 0]
        diff = net[:, k] - net[:, 0]
        assert not changed[~reached].any() and not diff[~changed].any()
        stages = dict(kept=base & win, lost=base & ~win, gained=~base & win, other=~base & ~win)
        breakdown = {}
        for label, mask in stages.items():
            subset = changed & mask
            breakdown[label] = dict(changes=int(subset.sum()), gain_per_game=float(diff[subset].sum() / n))
        report["strategies"][name] = dict(
            mean_net=float(net[:, k].mean()), gain=float(diff.mean()),
            win_rate=float(win.mean()), overpaid_given_win=float(expensive[:, k].sum() / win.sum()),
            changes=int(changed.sum()), change_rate=float(changed.mean()),
            change_rate_round5=float(changed[reached].mean()),
            gain_round5=float(diff[reached].mean()),
            gain_given_change=float(diff[changed].mean()) if changed.any() else None,
            decomposition=breakdown)
    return report


def summarize(parts):
    combined = {k: np.concatenate([p[k] for p in parts.values()]) for k in next(iter(parts.values()))}
    overall = describe(combined)
    by_group = {g: describe(p) for g, p in parts.items()}
    rng = np.random.default_rng(637822)
    samples = []
    for group, data in parts.items():
        net = data["net"]
        delta = (net[:, 1:] - net[:, :1]).astype(float)
        sample = np.empty((REPLICATES, delta.shape[1]))
        for i in range(0, REPLICATES, 40):
            idx = rng.integers(len(net), size=(40, len(net)))
            sample[i:i+40] = delta[idx].mean(1)
        samples.append(sample)
        intervals(by_group[group], sample)
    intervals(overall, np.mean(samples, axis=0))
    return dict(overall=overall, groups=by_group)


def intervals(report, sample):
    strategies = report["strategies"]
    for k, name in enumerate(NAMES[1:]):
        strategies[name]["ci95"] = np.quantile(sample[:, k], [.025, .975]).tolist()
        if k:
            strategies[name]["full_minus_control"] = dict(
                gain=strategies["full"]["gain"] - strategies[name]["gain"],
                ci95=np.quantile(sample[:, 0] - sample[:, k], [.025, .975]).tolist())


def main():
    selection, models = frozen()
    report = dict(commit="8844747106ca9f5f5c9fb97b86eeeb95be695f38", opponents=GROUPS,
                  baseline="learned-100k", sizes_per_group=SIZES, factors=FACTORS,
                  base_sha256=models["full"]["base_sha256"], selection=selection,
                  bootstrap_replicates=REPLICATES, bootstrap_seed=637822, manifests={})
    for split in SIZES:
        for group in groups(split):
            with np.load(OUT / f"{split}_{group}.npz") as data:
                report["manifests"][f"{split}_{group}"] = dict(
                    games=len(data["seat"]), reached=int(data["reached"].sum()), ties=int(data["ties"]),
                    seeds_sha256=sha256(data["seeds"].tobytes()).hexdigest())
    with ProcessPoolExecutor(3) as pool:
        for split in ("val", "test", "novel"):
            parts = {g: evaluate(pool, split, g, selection, models) for g in groups(split)}
            report[split] = (describe({k: np.concatenate([p[k] for p in parts.values()])
                                       for k in next(iter(parts.values()))})
                             if split == "val" else summarize(parts))
            if split == "val":
                for name in models:
                    assert report[split]["strategies"][name]["gain"] == models[name]["validation_gain"]
            else:
                print(split, report[split]["overall"]["strategies"]["full"], flush=True)
    write(OUT / "report.json", report)


if __name__ == "__main__":
    main()
