"""Stage-six fit: paired round-four branch data on autonomous games, thresholds q and ridge fits.

Fit data (plan section 3.3): four autonomous opponent groups; group i uses the stage-four line's
327,680-game snapshot in two seats and the next line's 245,760-game snapshot in one seat, all
sampling; 16,384 scenes per group with a balanced experiment seat; both frozen weights play the
same scenes and seats. Branches copy the live rooms at the round-four bid and play raise/lower
to settlement. The original environment is never modified by a copy.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time

import numpy as np

import stage6
import stage6_play
from stage6 import (DEV_OPPONENTS, FIT_LINES, FIT_SCENES, LAMBDA, OUT, SAMPLES_MIN, TARGETS,
                    scene_seeds, script_fingerprints, versions, weights_manifest, write_json, write_once)
from stage6_features import FEATURES, feature_names, fit_conversion, gain_features, model_from_json, weighted_fit

FIT = OUT / "fit"
RAW_COLUMNS = ("b", "m", "role", "kit", "fees", "visible", "known_count", "price_sum",
               "quality0", "quality1", "quality2", "quality3", "quality4", "quality5", "rivals", "h2", "h3")
CHUNK = 128


def raw_matrix(raw):
    """Stack the visible round-four inputs of one active-bid subset into RAW_COLUMNS order."""
    return np.column_stack([raw["b"], raw["m"], raw["role"], raw["kit"], raw["fees"], raw["visible"],
                            raw["known_count"], raw["price_sum"], raw["quality"], raw["rivals"],
                            raw["h2"], raw["h3"]]).astype(np.int64)


def fit_chunk(task):
    scene, seats, spec, offset, target = task
    return stage6_play.execute_chunk((scene, seats, spec, offset, target, True))


def collect(pool, workers):
    """Collect branch returns for every active round-four bid of both frozen weights."""
    FIT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for weight in TARGETS:
        agent = f"C-{weight}-a1"
        target = stage6_play.Target("B", base=agent)
        for group in range(4):
            path = FIT / f"w{weight}-group{group}.npz"
            if path.exists():
                print("fit collect cached", weight, group, flush=True)
                continue
            scenes = scene_seeds("fit", group, FIT_SCENES)
            seats = np.arange(FIT_SCENES) % 4
            spec = dict(kind="fit", group=group)
            tasks = [(scenes[o:o + CHUNK], seats[o:o + CHUNK], spec, o, target) for o in range(0, FIT_SCENES, CHUNK)]
            pieces = list(pool.map(fit_chunk, tasks, chunksize=1))
            cols = {name: [] for name in ("raw", "g0", "gplus", "gminus", "raise_valid", "lower_valid",
                                          "game", "seat")}
            seen = 0
            for piece in pieces:
                fit = piece["fit"]
                piece_rows = np.flatnonzero(fit["rows"] >= 0)
                m = len(piece_rows)
                offset = seen
                seen += len(piece["net"])
                if not m:
                    continue
                cols["raw"].append(raw_matrix(fit["raw_active"]))
                cols["g0"].append(piece["net"][piece_rows])
                cols["gplus"].append(fit["gplus"][piece_rows])
                cols["gminus"].append(fit["gminus"][piece_rows])
                cols["raise_valid"].append(fit["raise_valid"][piece_rows])
                cols["lower_valid"].append(fit["lower_valid"][piece_rows])
                cols["game"].append(offset + piece_rows)
                cols["seat"].append((offset + piece_rows) % 4)
            assert seen == FIT_SCENES
            merged = {name: np.concatenate(value) for name, value in cols.items()}
            np.savez_compressed(path, raw=merged["raw"], raw_columns=np.array(RAW_COLUMNS), **{
                k: merged[k] for k in ("g0", "gplus", "gminus", "raise_valid", "lower_valid", "game", "seat")})
            print("fit collect", weight, group, "games", FIT_SCENES, "active-bid", len(merged["g0"]),
                  "raise-valid", int(merged["raise_valid"].sum()), "lower-valid", int(merged["lower_valid"].sum()),
                  "elapsed", round(time.time() - started, 1), flush=True)


def assemble():
    """Thresholds q from all active-bid fit bids, features and eligibility for the conditional rule."""
    data = {}
    thresholds = {}
    for weight in TARGETS:
        records = []
        for group in range(4):
            rec = np.load(FIT / f"w{weight}-group{group}.npz")
            records.append(dict(raw=rec["raw"], **{k: rec[k] for k in
                                                    ("g0", "gplus", "gminus", "raise_valid", "lower_valid", "game", "seat")},
                                group=np.full(len(rec["g0"]), group, np.int64)))
        raw = np.concatenate([r["raw"] for r in records])
        b = raw[:, RAW_COLUMNS.index("b")]
        n = len(b)
        order = np.sort(b)
        position = int(np.ceil(0.9 * n)) - 1
        q = int(order[position])
        thresholds[str(weight)] = q
        merged = {k: np.concatenate([r[k] for r in records]) for k in
                  ("g0", "gplus", "gminus", "raise_valid", "lower_valid", "game", "seat", "group")}
        columns = {name: raw[:, RAW_COLUMNS.index(name)] for name in RAW_COLUMNS}
        columns["quality"] = np.column_stack([columns.pop(f"quality{i}") for i in range(6)])
        x = gain_features(columns, q)
        high = b >= q
        data[str(weight)] = dict(x=x, b=b, high=high, **merged)
        print("assemble", weight, "active bids", n, "q", q, "coverage b>=q",
              f"{high.mean()*100:.2f}%", "high raise", int((high & merged["raise_valid"]).sum()),
              "high lower", int((high & merged["lower_valid"]).sum()), flush=True)
    elig = {}
    for weight in TARGETS:
        d = data[str(weight)]
        elig[str(weight)] = dict(raise_scenes=int((d["high"] & d["raise_valid"]).sum()),
                                 lower_scenes=int((d["high"] & d["lower_valid"]).sum()))
    eligible = all(v[k] >= SAMPLES_MIN for v in elig.values() for k in ("raise_scenes", "lower_scenes"))
    np.savez_compressed(FIT / "arrays.npz",
                        **{f"x_{w}": data[str(w)]["x"] for w in TARGETS},
                        **{f"yplus_{w}": (data[str(w)]["gplus"] - data[str(w)]["g0"]) / 1e6 for w in TARGETS},
                        **{f"yminus_{w}": (data[str(w)]["gminus"] - data[str(w)]["g0"]) / 1e6 for w in TARGETS},
                        **{f"{k}_{w}": data[str(w)][k] for w in TARGETS
                           for k in ("b", "high", "g0", "gplus", "gminus", "raise_valid", "lower_valid",
                                     "game", "seat", "group")})
    return data, thresholds, elig, eligible


def stratum_weights(strata):
    """Rows in each (weight, group) stratum share the stratum weight equally; strata weigh equally."""
    unique = sorted(set(strata.tolist()))
    w = np.zeros(len(strata), np.float64)
    for s in unique:
        mask = strata == s
        w[mask] = 1.0 / (len(unique) * mask.sum())
    return w, unique


def fit_models(data):
    folds = []
    for held in range(4):
        fold = {}
        for direction, valid_key, target_key in (("raise", "raise_valid", "gplus"), ("lower", "lower_valid", "gminus")):
            xs, ys, ss = [], [], []
            for weight in TARGETS:
                d = data[str(weight)]
                train = (d["group"] != held) & d[valid_key]
                xs.append(d["x"][train])
                ys.append((d[target_key][train] - d["g0"][train]) / 1e6)
                ss.append(np.array([f"{weight}-{int(g)}" for g in d["group"][train]]))
            x = np.concatenate(xs)
            y = np.concatenate(ys)
            strata = np.concatenate(ss)
            w, unique = stratum_weights(strata)
            model = weighted_fit(x, y, w, LAMBDA)
            cols = model["keep"]
            pred = np.full(len(y), model["intercept"])
            if cols.any():
                pred = pred + ((x[:, cols] - model["mean"][cols]) / model["std"][cols]) @ model["coef"]
            ybar = float(w @ y)
            fold[direction] = dict(model=model, conversion=fit_conversion(model),
                                   diagnostics=dict(rows=int(len(y)), strata=unique,
                                                    weighted_mean=float(w @ y),
                                                    weighted_mse=float(w @ ((pred - y) ** 2)),
                                                    baseline_mse=float(w @ ((y - ybar) ** 2)),
                                                    positive_share=float((y > 0).mean()),
                                                    kept_columns=model["keep"].tolist()))
            print("fit fold", held, direction, {k: v for k, v in fold[direction]["diagnostics"].items()
                                                if k != "kept_columns" and k != "strata"},
                  "kept", len(fold[direction]["conversion"]["columns"]), flush=True)
        folds.append(fold)
    return folds


def save_fit(thresholds, elig, eligible, folds):
    record = dict(
        thresholds=thresholds, eligibility=elig, eligible=eligible, min_samples=SAMPLES_MIN, lambda_=LAMBDA,
        fit_lines=list(FIT_LINES), fit_scenes=FIT_SCENES, targets=list(TARGETS),
        note="fit group i: line i M=327680 twice, next line H=245760 once, all sampling; experiment seat "
             "balanced; both frozen weights on the same scenes and seats; branches from copied live rooms",
        features=feature_names(),
        folds=[{direction: fold[direction]["conversion"] for direction in ("raise", "lower")} for fold in folds],
        diagnostics={str(f): {d: fold[d]["diagnostics"] for d in ("raise", "lower")} for f, fold in enumerate(folds)},
        scripts=script_fingerprints(), versions=versions(), weights=weights_manifest())
    write_once(FIT / "fit.json", record)
    return record


def load_fit():
    record = json.loads((FIT / "fit.json").read_text())
    folds = [{d: model_from_json(fold[d], FEATURES) for d in ("raise", "lower")} for fold in record["folds"]]
    return record, folds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--phase", choices=("collect", "fit", "all"), default="all")
    parser.add_argument("--scenes", type=int, default=FIT_SCENES)
    args = parser.parse_args()
    FIT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    if args.phase in ("collect", "all"):
        with ProcessPoolExecutor(args.workers) as pool:
            collect(pool, args.workers)
    if args.phase in ("fit", "all"):
        data, thresholds, elig, eligible = assemble()
        folds = fit_models(data) if eligible else []
        record = save_fit(thresholds, elig, eligible, folds)
        print("fit saved: eligible", eligible, "thresholds", thresholds, "eligibility", elig,
              "elapsed", round(time.time() - started, 1), flush=True)


if __name__ == "__main__":
    main()
