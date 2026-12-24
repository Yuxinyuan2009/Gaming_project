"""Stage-seven locked external evaluation (plan sections 6.1-6.3).

Fixed new-scene schedule: hand / mixed / trained 12,288 scenes each, strong 49,152 scenes
(the first 12,288 share warehouse, role/kit, seat and policy random stream with mixed and only
replace the middle opponent by information-bid v3; the other 36,864 are separately registered),
linear 3,072 scenes; four seat rotations.  Every version plays 356,352 games.  B, R and the
shared first-round exit are always evaluated; a candidate that passed internal review is added.
All statistics resample scenes within independent blocks (hand, mixed = strong shared, trained,
strong extra, linear) with 5,000 paired bootstrap draws (seed 202612227043); mixed and the strong
shared part use the same scene indices.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

import stage7
import stage7_play
from stage7 import (ALL_LINEUPS, BOOT_EXTERNAL, BOOT_N, COUNTS, ENTRY_FEE, EXTERNAL_LINEUPS, MAIN_LINEUPS, OUT,
                    TARGETS, interval, scene_seeds, script_fingerprints, sha256, versions, weights_manifest,
                    write_json, write_once)
from stage7_tree import TreePolicy

EXTERNAL = OUT / "external"
CHUNK = 128
MAIN = MAIN_LINEUPS
BLOCKS = ("hand", "mixed", "trained", "strong_shared", "strong_extra", "linear")


def scenes_for(lineup):
    if lineup == "strong":
        return np.concatenate([scene_seeds("mixed", 0, COUNTS["mixed"]),
                               scene_seeds("strong_extra", 0, COUNTS["strong_extra"])], axis=0)
    return scene_seeds(lineup, 0, COUNTS[lineup])


def eval_task(task):
    return stage7_play.execute_chunk(task)


def load_trees():
    rec = json.loads((OUT / "fit" / "fit.json").read_text())
    ins = {cls: TreePolicy(rec["trees"]["I"][cls], "skip") for cls in ("A", "B")}
    q = TreePolicy(rec["trees"]["Q"], "keep")
    return ins, q


def build_versions(lock, ins, q):
    versions_list = []

    def add(family, weight_index, kind, prefix):
        seed = TARGETS[weight_index] if weight_index is not None else None
        base = f"C-{seed}-a1" if seed is not None else None
        if kind == "exit":
            target = stage7_play.Target("exit")
        elif kind == "B":
            target = stage7_play.Target("B", base=base)
        elif kind == "R":
            target = stage7_play.Target("R", base=base)
        elif kind == "Q":
            target = stage7_play.Target("Q", base=base, trees={"Q": q})
        elif kind == "I":
            target = stage7_play.Target("I", base=base, trees=ins)
        else:
            raise ValueError(kind)
        versions_list.append(dict(key=f"{prefix}-{seed}" if weight_index is not None else "exit",
                                  family=family, weight=weight_index, kind=kind, target=target))

    for w in (0, 1):
        add("B", w, "B", "B")
    for w in (0, 1):
        add("R", w, "R", "R")
    if lock["external_mode"] == "selected":
        kind = lock["selected_kind"]
        for w in (0, 1):
            add("selected", w, kind, "selected")
    add("exit", None, "exit", "exit")
    return versions_list


def ensure_scenes():
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    scenes_path = EXTERNAL / "scenes.npz"
    blocks = {"hand": scene_seeds("hand", 0, COUNTS["hand"]),
              "mixed": scene_seeds("mixed", 0, COUNTS["mixed"]),
              "trained": scene_seeds("trained", 0, COUNTS["trained"]),
              "strong_extra": scene_seeds("strong_extra", 0, COUNTS["strong_extra"]),
              "linear": scene_seeds("linear", 0, COUNTS["linear"])}
    if scenes_path.exists():
        saved = np.load(scenes_path)
        for key, array in blocks.items():
            np.testing.assert_array_equal(saved[key], array)
    else:
        np.savez_compressed(scenes_path, **blocks)
    return scenes_path


def collect_lineups(pool, versions_list):
    ensure_scenes()
    started = time.time()
    data = {}
    for lineup in ALL_LINEUPS:
        scenes = scenes_for(lineup)
        games = np.repeat(scenes, 4, axis=0)
        seats = np.arange(len(games)) % 4
        spec = dict(kind="external", lineup=list(EXTERNAL_LINEUPS[lineup]))
        data[lineup] = {}
        for version in versions_list:
            path = EXTERNAL / f"{lineup}__{version['key']}.npz"
            if path.exists():
                saved = np.load(path)
                data[lineup][version["key"]] = (saved["columns"], saved["extra"])
                continue
            tasks = [(games[o:o + CHUNK], seats[o:o + CHUNK], spec, o, version["target"], ())
                     for o in range(0, len(games), CHUNK)]
            pieces = list(pool.map(eval_task, tasks, chunksize=1))
            columns = np.column_stack((np.concatenate([p["net"] for p in pieces]),
                                       np.concatenate([p["details"] for p in pieces]))).astype(np.int64)
            extra = np.concatenate([p["extras"] for p in pieces]).astype(np.int64)
            np.savez_compressed(path, columns=columns, extra=extra)
            data[lineup][version["key"]] = (columns, extra)
            print("external", lineup, version["key"], "games", len(columns),
                  "net", round(float(columns[:, 0].mean()), 1), "elapsed", round(time.time() - started, 1),
                  flush=True)
    return data


def scene_vector(columns):
    return columns[:, 0].reshape(-1, 4).mean(1)


def build_block_means(data, versions_list, families):
    weight_key = {(v["family"], v["weight"]): v["key"] for v in versions_list if v["family"] != "exit"}
    key = {f: [weight_key[(f, 0)], weight_key[(f, 1)]] for f in families if f != "exit"}
    key["exit"] = ["exit", "exit"]

    def lineup_matrix(lineup):
        cols = []
        for family in families:
            for w in (0, 1):
                cols.append(scene_vector(data[lineup][key[family][w]][0]))
        return np.stack(cols, axis=1)

    mats = {name: lineup_matrix(name) for name in ("hand", "mixed", "trained", "linear")}
    strong = lineup_matrix("strong")
    mats["strong_shared"] = strong[:COUNTS["mixed"]]
    mats["strong_extra"] = strong[COUNTS["mixed"]:]
    return mats, key


SHARED = COUNTS["mixed"]
EXTRA = COUNTS["strong_extra"]
STRONG_TOTAL = SHARED + EXTRA


def evaluate_means(means, families):
    index = {f: i for i, f in enumerate(families)}
    H, M, T = means["hand"], means["mixed"], means["trained"]
    SS, SE, L = means["strong_shared"], means["strong_extra"], means["linear"]
    S = (SHARED * SS + EXTRA * SE) / STRONG_TOTAL
    main = (H + M + T) / 3
    places = dict(hand=H, mixed=M, trained=T, strong_shared=SS, strong_extra=SE, strong=S, linear=L, main=main)

    def grab(family, arr, w=None):
        if family == "exit":
            return arr[..., index[family] * 2]
        if w is None:
            return arr[..., index[family] * 2:index[family] * 2 + 2].mean(-1)
        return arr[..., index[family] * 2 + w]

    out = {}
    for place, arr in places.items():
        out[f"exit_abs_{place}"] = grab("exit", arr)
    for f in families:
        for place, arr in places.items():
            out[f"abs_{f}_{place}"] = grab(f, arr)
            out[f"abs_{f}_{place}_w0"] = grab(f, arr, 0)
            out[f"abs_{f}_{place}_w1"] = grab(f, arr, 1)
            out[f"vs_exit_{f}_{place}"] = grab(f, arr) - grab("exit", arr)
            out[f"vs_exit_{f}_{place}_w0"] = grab(f, arr, 0) - grab("exit", arr)
            out[f"vs_exit_{f}_{place}_w1"] = grab(f, arr, 1) - grab("exit", arr)
    for f in families:
        if f in ("B", "exit"):
            continue
        for place, arr in places.items():
            out[f"delta_{f}_{place}"] = grab(f, arr) - grab("B", arr)
            out[f"delta_{f}_{place}_w0"] = grab(f, arr, 0) - grab("B", arr, 0)
            out[f"delta_{f}_{place}_w1"] = grab(f, arr, 1) - grab("B", arr, 1)
    if "selected" in families:
        for place, arr in places.items():
            out[f"selected_minus_R_{place}"] = grab("selected", arr) - grab("R", arr)
            out[f"selected_minus_R_{place}_w0"] = grab("selected", arr, 0) - grab("R", arr, 0)
            out[f"selected_minus_R_{place}_w1"] = grab("selected", arr, 1) - grab("R", arr, 1)
    return out


def bootstrap_external(mats, families, seed=BOOT_EXTERNAL, n_boot=BOOT_N):
    keys = sorted(mats)
    point_means = {k: mats[k].mean(0) for k in keys}
    point = evaluate_means(point_means, families)
    names = list(point)
    K = mats[keys[0]].shape[1]
    rng = np.random.default_rng(seed)
    acc = {name: [] for name in names}
    max_n = max(len(mats[k]) for k in keys)
    step = max(1, int(8_000_000 // (max_n * K)))
    layer = {"hand": "hand", "mixed": "shared", "strong_shared": "shared", "trained": "trained",
             "strong_extra": "strong_extra", "linear": "linear"}
    n_of = {k: len(mats[k]) for k in keys}
    for start in range(0, n_boot, step):
        size = min(step, n_boot - start)
        drawn = {}
        for k in keys:
            grp = layer[k]
            if grp not in drawn:
                drawn[grp] = rng.integers(n_of[k], size=(size, n_of[k]))
        means = {k: mats[k][drawn[layer[k]]].mean(1) for k in keys}
        result = evaluate_means(means, families)
        for name in names:
            acc[name].append(result[name])
    boot = {name: np.concatenate(acc[name]) for name in names}
    return ({k: float(v) for k, v in point.items()}, {k: interval(boot[k]) for k in names}, boot)


# ------------------------------------------------------------------ decomposition and sensitivity

def funnel(extra):
    tc5 = (extra[:, stage7_play.EI["tool_choices"]] >> 16) & 15
    codes = {str(c): int((tc5 == c).sum()) for c in range(10)}
    paid_bought = (extra[:, stage7_play.EI["step8_action"]] > 0) & (extra[:, stage7_play.EI["t_fee"]] > 0)
    return dict(
        games=int(len(extra)),
        r5_reached=int(extra[:, stage7_play.EI["r5_reached"]].sum()),
        proposed_paid=int(((extra[:, stage7_play.EI["proposed_slot"]] > 0)
                           & (extra[:, stage7_play.EI["proposed_fee"]] > 0)).sum()),
        skip_with_regular_available=int((extra[:, stage7_play.EI["class_code"]] == 2).sum()),
        real_purchases=int(paid_bought.sum()),
        fees_paid=int(extra[paid_bought, stage7_play.EI["t_fee"]].sum()),
        paid_proposed_skipped=int(((extra[:, stage7_play.EI["class_code"]] == 1)
                                   & (extra[:, stage7_play.EI["step8_action"]] == 0)).sum()),
        class_a_bought=int(((extra[:, stage7_play.EI["class_code"]] == 1)
                            & (extra[:, stage7_play.EI["step8_action"]] > 0)).sum()),
        class_b_bought=int(((extra[:, stage7_play.EI["class_code"]] == 2)
                            & (extra[:, stage7_play.EI["step8_action"]] > 0)).sum()),
        r5_bid_reached=int(extra[:, stage7_play.EI["r5_bid_reached"]].sum()),
        active_bid=int(extra[:, stage7_play.EI["b_active"]].sum()),
        bid_changed=int(((extra[:, stage7_play.EI["final_bid"]] != extra[:, stage7_play.EI["b0"]])
                         & (extra[:, stage7_play.EI["b0"]] >= 0)).sum()),
        lower=int((extra[:, stage7_play.EI["bid_action_code"]] == 1).sum()),
        raise_bid=int((extra[:, stage7_play.EI["bid_action_code"]] == 2).sum()),
        pass_override=int((extra[:, stage7_play.EI["bid_action_code"]] == 3).sum()),
        round6=int(extra[:, stage7_play.EI["r6_reached"]].sum()),
        tool_mismatch=int(extra[:, stage7_play.EI["tool_mismatch"]].sum()),
        round5_tool_codes=codes)


def sensitivity(delta_scene):
    """Top-five influential scenes of a pooled per-scene delta vector."""
    n = len(delta_scene)
    total = float(delta_scene.sum())
    mean = total / n
    order = np.argsort(-np.abs(delta_scene))[:5]
    rows = []
    for s in order:
        value = float(delta_scene[s])
        without = (total - value) / (n - 1)
        rows.append(dict(scene_index=int(s), scene_delta=value, contribution=value / n,
                         pooled_without=float(without), positive=bool(without > 0)))
    return dict(pooled_delta=float(mean), top5=rows,
                max_scene_sensitivity=dict(removed_scene_index=rows[0]["scene_index"],
                                           pooled_without=rows[0]["pooled_without"],
                                           positive=rows[0]["positive"]) if rows else None)


def pooled_scene_delta(data, keys, lineup):
    """Per-scene mean over four seats, pooled equally over the two weights of a pair."""
    spreads = []
    for kb, kn in keys:
        g0 = scene_vector(data[lineup][kb][0])
        g1 = scene_vector(data[lineup][kn][0])
        spreads.append(g1 - g0)
    return np.mean(spreads, axis=0)


def decomposition(data, keys, name="selected"):
    result = {}
    scopes = {"main": MAIN, "strong": ("strong",), "linear": ("linear",)}
    for scope, lineups in scopes.items():
        cb, cn, eb, en, wid = [], [], [], [], []
        for w, (kb, kn) in enumerate(keys):
            for lineup in lineups:
                cb.append(data[lineup][kb][0])
                cn.append(data[lineup][kn][0])
                eb.append(data[lineup][kb][1])
                en.append(data[lineup][kn][1])
                wid.append(np.full(len(data[lineup][kb][0]), w, np.int64))
        cb = np.concatenate(cb); cn = np.concatenate(cn)
        eb = np.concatenate(eb); en = np.concatenate(en)
        wid = np.concatenate(wid)
        n = len(cb)
        G0, G1 = cb[:, 0].astype(np.int64), cn[:, 0].astype(np.int64)
        margin0, margin1 = cb[:, 12].astype(np.int64), cn[:, 12].astype(np.int64)
        fees0, fees1 = cb[:, 3].astype(np.int64), cn[:, 3].astype(np.int64)
        # derived gross reward (includes unobserved bonus); decomposition identity only
        R0 = G0 + ENTRY_FEE + fees0 - margin0
        R1 = G1 + ENTRY_FEE + fees1 - margin1
        dG, dMargin, dR, dF = G1 - G0, margin1 - margin0, R1 - R0, fees1 - fees0
        resid = dG - (dMargin + dR - dF)
        entry = dict(games=int(n), weights=len(keys),
                     funnel_B_by_weight={str(TARGETS[w]): funnel(eb[wid == w]) for w in range(len(keys))},
                     funnel_new_by_weight={str(TARGETS[w]): funnel(en[wid == w]) for w in range(len(keys))},
                     funnel_B=funnel(eb), funnel_new=funnel(en))
        unchanged = (en[:, stage7_play.EI["step8_action"]] == eb[:, stage7_play.EI["step8_action"]]) & \
                    (en[:, stage7_play.EI["final_bid"]] == eb[:, stage7_play.EI["final_bid"]])
        entry["unchanged_games"] = int(unchanged.sum())
        entry["unchanged_record_mismatches"] = int((cn[unchanged] != cb[unchanged]).any(1).sum())
        fr0, fr1 = cb[:, 4], cn[:, 4]
        matrix = np.zeros((6, 6), np.int64)
        for a, b in zip(fr0, fr1):
            matrix[int(a) - 1, int(b) - 1] += 1
        entry["final_round_transition"] = dict(rows_B=list(range(1, 7)), cols_new=list(range(1, 7)),
                                               counts=matrix.tolist(), same_round4=int(matrix[3, 3]),
                                               r4_to_r5=int(matrix[3, 4]), r4_to_r6=int(matrix[3, 5]),
                                               r5_to_r4=int(matrix[4, 3]),
                                               r4_to_later=int(matrix[3, 4] + matrix[3, 5]))
        w0, w1 = cb[:, 1].astype(bool), cn[:, 1].astype(bool)
        win_report = {}
        cells = (("new_win", "0->1 未拍得→拍得", False, True), ("both_win", "1->1 两边都拍得", True, True),
                 ("lost_win", "1->0 拍得→未拍得", True, False), ("both_lose", "0->0 两边都未拍得", False, False))
        for keyname, label, a, b in cells:
            mask = (w0 == a) & (w1 == b)
            win_report[keyname] = dict(label=label, games=int(mask.sum()), share=float(mask.mean()),
                                       dG=float(dG[mask].sum() / n), dMargin=float(dMargin[mask].sum() / n),
                                       dR=float(dR[mask].sum() / n), minus_dF=float(-dF[mask].sum() / n))
        price0 = eb[:, stage7_play.EI["price"]]
        price1 = en[:, stage7_play.EI["price"]]
        both = w0 & w1
        dprice = price1[both].astype(np.int64) - price0[both].astype(np.int64)
        win_report["both_win_price_decrease"] = dict(label="两边都拍得且少付钱", games=int((dprice < 0).sum()),
                                                     contribution=float((-dprice[dprice < 0]).sum() / n))
        win_report["both_win_price_increase"] = dict(label="两边都拍得且买贵", games=int((dprice > 0).sum()),
                                                     contribution=float((-dprice[dprice > 0]).sum() / n))
        win_report["both_win_same_price"] = dict(games=int((dprice == 0).sum()))
        entry["win_state"] = win_report
        entry["accounting"] = dict(
            max_abs_residual=int(np.abs(resid).max()) if n else 0,
            mean_dG=float(dG.mean()), mean_dMargin=float(dMargin.mean()), mean_dR=float(dR.mean()),
            mean_minus_dF=float(-dF.mean()), identity_holds=bool(np.array_equal(dG, dMargin + dR - dF)),
            round_contrib_by_final_round={str(r): dict(games=int((fr1 == r).sum()),
                                                        dG=float(dG[fr1 == r].sum() / n)) for r in range(1, 7)})
        big1, big0 = G1 > 10 ** 6, G0 > 10 ** 6
        diff_big = float((G1 * big1).sum() / n - (G0 * big0).sum() / n)
        entry["large_gain"] = dict(share_new=float(big1.mean()), share_B=float(big0.mean()),
                                   contribution_new=float((G1 * big1).sum() / n),
                                   contribution_B=float((G0 * big0).sum() / n),
                                   difference=diff_big, remainder=float(dG.mean() - diff_big))
        # scene sensitivity for the pair
        influence = {}
        for pool_name, pool in (("main", MAIN), ("strong", ("strong",))):
            per = [pooled_scene_delta(data, keys, lineup) for lineup in pool]
            per_lineup = {lineup: arr for lineup, arr in zip(pool, per)}
            full = float(np.mean(np.concatenate(per)))
            ranked = []
            for lineup in pool:
                delta = per_lineup[lineup]
                for s, value in enumerate(delta):
                    contribution = float(value / len(delta) / len(pool))
                    ranked.append((abs(contribution), lineup, int(s), float(value), contribution))
            ranked.sort(key=lambda item: -item[0])
            rows = []
            for _, lineup, s, value, contribution in ranked[:5]:
                adjusted = {line: float(per_lineup[line].mean()) for line in pool}
                delta = per_lineup[lineup]
                adjusted[lineup] = float((delta.sum() - value) / (len(delta) - 1))
                without = float(np.mean([adjusted[line] for line in pool]))
                rows.append(dict(lineup=lineup, scene_index=s, scene_mean_delta=value,
                                 contribution=contribution, pooled_delta=full, pooled_without=without,
                                 positive=bool(without > 0)))
            influence[pool_name] = dict(pooled_delta=full, top5=rows,
                                        max_scene_sensitivity=rows[0] if rows else None)
        entry["scene_influence"] = influence
        result[scope] = entry
    return result


def attribution_i_minus_r(data, families):
    """I-R direct difference split by originally-paid / originally-skip classes (only when I is selected)."""
    if "selected" not in families:
        return None
    out = {}
    for scope, lineups in (("main", MAIN), ("strong", ("strong",))):
        rows = {}
        for cls, code in (("originally_paid", 1), ("originally_skip_regular", 2)):
            for label in ("conditional", "amortized"):
                rows[f"{cls}_{label}"] = {}
            diff_blocks, mask_blocks = {}, {}
            for lineup in lineups:
                diff_blocks[lineup], mask_blocks[lineup] = [], []
                for seed in TARGETS:
                    diff = (data[lineup][f"selected-{seed}"][0][:, 0].astype(np.float64)
                            - data[lineup][f"R-{seed}"][0][:, 0].astype(np.float64)).reshape(-1, 4).mean(1)
                    cc = data[lineup][f"B-{seed}"][1][:, stage7_play.EI["class_code"]].reshape(-1, 4)
                    diff_blocks[lineup].append(diff)
                    mask_blocks[lineup].append((cc == code).mean(1))
            all_diff = np.concatenate([d for lineup in lineups for d in diff_blocks[lineup]])
            all_mask = np.concatenate([m for lineup in lineups for m in mask_blocks[lineup]])
            num = float(all_mask.sum())
            conditional = float((all_diff * all_mask).sum() / num) if num > 0 else None
            amortized = float((all_diff * all_mask).mean()) if len(all_diff) else None
            rng = np.random.default_rng(BOOT_EXTERNAL + 17)
            cond, amort_b = [], []
            for start in range(0, BOOT_N, 50):
                size = min(50, BOOT_N - start)
                cond_sum = np.zeros(size)
                cond_cnt = np.zeros(size)
                amort_sum = np.zeros(size)
                count = 0
                for lineup in lineups:
                    idx = rng.integers(COUNTS[lineup], size=(size, COUNTS[lineup]))
                    for diff, mask in zip(diff_blocks[lineup], mask_blocks[lineup]):
                        cond_sum += (mask[idx] * diff[idx]).sum(1)
                        cond_cnt += mask[idx].sum(1)
                        amort_sum += (mask[idx] * diff[idx]).mean(1)
                        count += 1
                cond.append(cond_sum / np.maximum(cond_cnt, 1e-9))
                amort_b.append(amort_sum / max(count, 1))
            cond = np.concatenate(cond)
            amort_b = np.concatenate(amort_b)
            rows[f"{cls}_conditional"][scope] = dict(
                mean=conditional, ci95=[float(x) for x in np.quantile(cond, [0.025, 0.975])] if num > 0 else None,
                share_of_all_games=float(num / len(all_mask)) if len(all_mask) else None,
                lower_positive=bool(num > 0 and np.quantile(cond, 0.025) > 0))
            rows[f"{cls}_amortized"][scope] = dict(
                mean=amortized, ci95=[float(x) for x in np.quantile(amort_b, [0.025, 0.975])] if num > 0 else None,
                lower_positive=bool(num > 0 and np.quantile(amort_b, 0.025) > 0))
        out[scope] = rows
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    lock = json.loads((OUT / "lock.json").read_text())
    ins, q = load_trees()
    versions_list = build_versions(lock, ins, q)
    families = []
    for version in versions_list:
        if version["family"] not in families:
            families.append(version["family"])
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    ensure_scenes()
    started = time.time()
    bundle_hashes = {}
    bundle_dir = stage7.ROOT / "bot_training" / "information_bid" / "v3"
    for name in ("model.py", "config.json", "weights.pt"):
        if (bundle_dir / name).exists():
            bundle_hashes[f"bundle_v3/{name}"] = sha256(bundle_dir / name)
    manifest = dict(
        locked=lock["locked"], external_mode=lock["external_mode"], selected_kind=lock["selected_kind"],
        families=families,
        versions=[dict(key=v["key"], family=v["family"], weight=v["weight"], kind=v["kind"]) for v in versions_list],
        lineups=list(ALL_LINEUPS), lineups_opponents={k: list(v) for k, v in EXTERNAL_LINEUPS.items()},
        scenes=dict(hand=COUNTS["hand"], mixed=COUNTS["mixed"], trained=COUNTS["trained"],
                    strong=COUNTS["mixed"] + COUNTS["strong_extra"], linear=COUNTS["linear"],
                    strong_shared_with_mixed=COUNTS["mixed"], strong_extra=COUNTS["strong_extra"]),
        scene_codes={k: int(stage7.SCENE_CODES[k]) for k in ("hand", "mixed", "trained", "strong_extra", "linear")},
        scene_seed_base=stage7.SEED_BASE, seat_rotations=4,
        games_per_version=int(sum(4 * COUNTS[k] for k in ("hand", "mixed", "trained", "strong_extra", "linear"))),
        boot=dict(seed=BOOT_EXTERNAL, replicates=BOOT_N),
        lock_fingerprint=sha256(OUT / "lock.json"), fit_fingerprint=sha256(OUT / "fit" / "fit.json"),
        scene_audit_fingerprint=sha256(OUT / "scene_audit.json"),
        scene_blocks_sha256=sha256(EXTERNAL / "scenes.npz"),
        weights=weights_manifest(), opponent_bundles=bundle_hashes,
        scripts=script_fingerprints(), versions_environment=versions())
    manifest["total_games"] = len(versions_list) * manifest["games_per_version"]
    manifest_path = EXTERNAL / "manifest.json"
    if manifest_path.exists():
        recorded = json.loads(manifest_path.read_text())
        for key in ("versions", "families", "games_per_version", "total_games", "boot"):
            assert recorded[key] == manifest[key], f"external manifest differs: {key}"
    else:
        write_once(manifest_path, manifest)
    with ProcessPoolExecutor(args.workers) as pool:
        data = collect_lineups(pool, versions_list)
    mats, key = build_block_means(data, versions_list, families)
    point, ci, boot = bootstrap_external(mats, families)
    report = dict(locked=lock["locked"], external_mode=lock["external_mode"], selected_kind=lock["selected_kind"],
                  families=families, point=point, ci95=ci, manifest_fingerprint=sha256(manifest_path),
                  scene_blocks_sha256=manifest["scene_blocks_sha256"],
                  elapsed_seconds=round(time.time() - started, 1))
    # per-lineup funnel checks
    funnels = {}
    for lineup in ALL_LINEUPS:
        funnels[lineup] = {v["key"]: funnel(data[lineup][v["key"]][1]) for v in versions_list}
    pooled_funnels = {}
    for scope, lineups in (("main", MAIN), ("strong", ("strong",)), ("linear", ("linear",)), ("all", ALL_LINEUPS)):
        pooled_funnels[scope] = {v["key"]: funnel(np.concatenate([data[l][v["key"]][1] for l in lineups]))
                                 for v in versions_list}
    report["funnel_by_lineup"] = funnels
    report["funnel_pooled"] = pooled_funnels
    report["all_tool_mismatches_zero"] = bool(all(f["tool_mismatch"] == 0 for scope in pooled_funnels.values()
                                                  for f in scope.values()))
    # explanatory R-B sensitivity (main and strong)
    pair_r = [(f"B-{s}", f"R-{s}") for s in TARGETS]
    report["explanatory_R_minus_B"] = {
        scope: sensitivity(np.concatenate([pooled_scene_delta(data, pair_r, lineup) for lineup in pool]))
        for scope, pool in (("main", MAIN), ("strong", ("strong",)))}
    r_support = []
    for place in ("hand", "mixed", "trained", "strong", "linear", "main"):
        if ci[f"delta_R_{place}"][0] > 0 and point[f"delta_R_{place}_w0"] > 0 and point[f"delta_R_{place}_w1"] > 0:
            r_support.append(place)
    report["R_minus_B_support"] = dict(places_meeting_rule=r_support,
                                       supported=bool(len(r_support) > 0),
                                       rule="pooled 95% lower > 0 and both weight means > 0 in a lineup; explanatory only")
    if lock["external_mode"] == "selected":
        sel = "selected"
        strong_main = bool(point[f"delta_{sel}_strong_w0"] > 0 and point[f"delta_{sel}_strong_w1"] > 0
                           and ci[f"delta_{sel}_strong"][0] > 0 and ci[f"delta_{sel}_strong_w0"][0] > 0)
        main_protection = bool(
            point[f"delta_{sel}_main_w0"] >= 0 and point[f"delta_{sel}_main_w1"] >= 0
            and ci[f"delta_{sel}_main"][0] > -1000
            and all(ci[f"abs_{sel}_main_w{w}"][0] > 0 and ci[f"vs_exit_{sel}_main_w{w}"][0] > 0 for w in (0, 1)))
        strong_profit = bool(ci[f"abs_{sel}_strong_w0"][0] > 0 and ci[f"vs_exit_{sel}_strong_w0"][0] > 0)
        strong_profit_B = bool(ci[f"abs_B_strong_w0"][0] > 0 and ci[f"vs_exit_B_strong_w0"][0] > 0)
        verify_path = OUT / "exports" / "verify.json"
        export_verified = False
        verify_info = None
        if verify_path.exists():
            verify = json.loads(verify_path.read_text())
            entries = verify.get("exports", {})
            ok = bool(entries) and len(entries) == len(TARGETS)
            for seed in TARGETS:
                name = f"C-{seed}-a1-enhanced-{lock['selected_kind']}7"
                ent = entries.get(name)
                if not ent:
                    ok = False
                    continue
                ok = ok and bool(ent.get("arena_import")) and ent.get("checked_decisions", 0) > 0 \
                    and ent.get("mirror_checked_decisions", 0) > 0 \
                    and ent.get("closed_tree_reproduces_B_decisions", 0) > 0 \
                    and ent.get("runtime", {}).get("rooms", 0) > 0
                if lock["selected_kind"] == "Q":
                    syn = ent.get("synthetic", {})
                    ok = ok and bool(syn.get("clipped_lower_stays")) and bool(syn.get("clipped_raise_stays"))
            export_verified = bool(ok)
            verify_info = dict(path=str(verify_path.relative_to(stage7.ROOT)), sha256=sha256(verify_path),
                               entries_ok=bool(ok))
        sel_pair = [(f"B-{s}", f"{sel}-{s}") for s in TARGETS]
        strong_delta = np.concatenate([pooled_scene_delta(data, sel_pair, "strong")])
        strong_sens = sensitivity(strong_delta)
        report["selected_scene_sensitivity"] = strong_sens
        report["verdicts"] = dict(
            strong_main=strong_main,
            strong_main_detail=dict(
                both_weight_means_positive=bool(point[f"delta_{sel}_strong_w0"] > 0
                                                and point[f"delta_{sel}_strong_w1"] > 0),
                pooled_ci_lower=ci[f"delta_{sel}_strong"][0],
                delivery_6122102_paired_ci_lower=ci[f"delta_{sel}_strong_w0"][0]),
            main_protection=main_protection,
            strong_absolute_6122102=strong_profit,
            strong_absolute_6122102_detail=dict(
                abs_ci95=ci[f"abs_{sel}_strong_w0"], vs_exit_ci95=ci[f"vs_exit_{sel}_strong_w0"],
                point_abs=point[f"abs_{sel}_strong_w0"], point_vs_exit=point[f"vs_exit_{sel}_strong_w0"]),
            strong_absolute_B_6122102=strong_profit_B,
            export_verified=export_verified,
            export_verify=verify_info,
            strong_top5_sensitivity_ok=bool(all(t["positive"] for t in strong_sens["top5"])),
            internal_review=bool(lock.get("review_passed", lock["locked"])),
            replace_delivery=bool(lock.get("review_passed", lock["locked"]) and strong_main and main_protection
                                  and export_verified and all(t["positive"] for t in strong_sens["top5"])),
            attribution=("I_minus_R" if lock["selected_kind"] == "I" else
                         "Q changes the round-five bid only; not an information-gain claim"))
        if lock["selected_kind"] == "I":
            report["attribution_I_minus_R"] = attribution_i_minus_r(data, families)
        report["decomposition"] = {
            "R_vs_B": decomposition(data, pair_r, "R"),
            "selected_vs_B": decomposition(data, sel_pair, sel)}
    else:
        report["verdicts"] = dict(
            selected_tests="not tested: no candidate passed internal development/review",
            R_minus_B_support=report["R_minus_B_support"],
            strong_absolute_B_6122102=bool(ci["abs_B_strong_w0"][0] > 0 and ci["vs_exit_B_strong_w0"][0] > 0),
            strong_absolute_B_6122102_detail=dict(
                abs_ci95=ci["abs_B_strong_w0"], vs_exit_ci95=ci["vs_exit_B_strong_w0"]))
        report["decomposition"] = {"R_vs_B": decomposition(data, pair_r, "R")}
    write_json(EXTERNAL / "report.json", report)
    print("external complete", report["elapsed_seconds"], "verdicts", report.get("verdicts"), flush=True)


if __name__ == "__main__":
    main()
