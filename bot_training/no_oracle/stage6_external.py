"""Stage-six locked external evaluation and gain decomposition (plan section 4).

Fixed schedule: hand / mixed / trained 12,288 scenes each, strong 24,576 scenes (first 12,288
share warehouses, roles, seats, the two other opponents and random streams with mixed and only
the middle opponent becomes information-bid v3), linear 3,072 scenes; four seat rotations.
Independent blocks: hand, mixed (= strong first part), trained, strong extra, linear. Bootstrap
resamples scenes inside each block, synchronised across versions and weights; mixed and the
strong shared part use the same sampled scenes. All versions are paired on the same scenes.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time

import numpy as np

import stage6
import stage6_play
from stage6 import (ALL_LINEUPS, BOOT_N, BOOT_SEED, ENTRY_FEE, EXTERNAL_LINEUPS, LINEAR_SCENES, MAIN_SCENES,
                    OUT, STRONG_EXTRA_SCENES, TARGETS, interval, scene_seeds, script_fingerprints, sha256,
                    versions, weights_manifest, write_json, write_once)
from stage6_fit import FIT, load_fit

EXTERNAL = OUT / "external"
CHUNK = 128
MAIN = ("hand", "mixed", "trained")
BLOCKS = ("hand", "mixed", "trained", "strong_shared", "strong_extra", "linear")


def scenes_for(lineup):
    if lineup == "strong":
        return np.concatenate([scene_seeds("mixed", 0, MAIN_SCENES),
                               scene_seeds("strong_extra", 0, STRONG_EXTRA_SCENES)], axis=0)
    if lineup == "linear":
        return scene_seeds("linear", 0, LINEAR_SCENES)
    return scene_seeds(lineup, 0, MAIN_SCENES)


def eval_chunk(task):
    scene, seats, spec, offset, target = task
    return stage6_play.execute_chunk((scene, seats, spec, offset, target, False))


def build_versions(lock, fitrec, folds):
    """Version list: family, weight slot, key and Target."""
    threshold = {int(k): int(v) for k, v in fitrec["thresholds"].items()}
    versions_list = []

    def add(family, kind, key_prefix):
        for w, seed in enumerate(TARGETS):
            if kind == "exit":
                target = stage6_play.Target("exit")
            elif kind == "B":
                target = stage6_play.Target("B", base=f"C-{seed}-a1", q=threshold[seed])
            else:
                target = stage6_play.Target(kind, base=f"C-{seed}-a1", q=threshold[seed],
                                            folds=folds if kind == "P" else None)
            versions_list.append(dict(key=f"{key_prefix}-{seed}", family=family, weight=w, kind=kind, target=target))

    add("B", "B", "B")
    if lock["external_mode"] == "selected":
        selected_kind = lock["selected_kind"]
        add("selected", selected_kind, "selected")
        if selected_kind == "P" and lock.get("control_kind"):
            add("control", lock["control_kind"], "control")
    versions_list.append(dict(key="exit", family="exit", weight=None, kind="exit", target=stage6_play.Target("exit")))
    return versions_list


def collect_lineups(pool, lock, versions_list, workers):
    """Evaluate every version on every lineup; cache per (lineup, version)."""
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    scenes_path = EXTERNAL / "scenes.npz"
    if not scenes_path.exists():
        np.savez_compressed(scenes_path, **{
            block: (scenes_for("strong")[:MAIN_SCENES] if block == "mixed" else
                    scenes_for("strong")[MAIN_SCENES:] if block == "strong_extra" else scenes_for(block))
            for block in ("hand", "mixed", "trained", "strong_extra", "linear")})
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
            tasks = [(games[o:o + CHUNK], seats[o:o + CHUNK], spec, o, version["target"])
                     for o in range(0, len(games), CHUNK)]
            pieces = list(pool.map(eval_chunk, tasks, chunksize=1))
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
    """Per-lineup per-family per-weight scene vectors, assembled into six block matrices."""
    weight_key = {(v["family"], v["weight"]): v["key"] for v in versions_list if v["family"] != "exit"}
    key = {f: [weight_key[(f, 0)], weight_key[(f, 1)]] for f in families if f != "exit"}
    key["exit"] = ["exit", "exit"]  # exit is shared by both weight columns

    def lineup_matrix(lineup):
        cols = []
        for family in families:
            for w in (0, 1):
                columns = data[lineup][key[family][w]][0]
                cols.append(scene_vector(columns))
        return np.stack(cols, axis=1)

    mats = {}
    mats["hand"] = lineup_matrix("hand")
    mats["mixed"] = lineup_matrix("mixed")
    mats["trained"] = lineup_matrix("trained")
    strong = lineup_matrix("strong")
    mats["strong_shared"] = strong[:MAIN_SCENES]
    mats["strong_extra"] = strong[MAIN_SCENES:]
    mats["linear"] = lineup_matrix("linear")
    return mats, key


def evaluate_means(means, families):
    """All external statistics as functions of per-block scene means (shape (..., K))."""
    index = {f: i for i, f in enumerate(families)}
    H, M, T = means["hand"], means["mixed"], means["trained"]
    SS, SE, L = means["strong_shared"], means["strong_extra"], means["linear"]
    S = 0.5 * (SS + SE)
    main = (H + M + T) / 3
    places = dict(hand=H, mixed=M, trained=T, strong_shared=SS, strong_extra=SE, strong=S, linear=L, main=main)

    def grab(family, arr, w=None):
        if family == "exit":
            return arr[..., index[family] * 2] if w != 1 else arr[..., index[family] * 2 + 1]
        if w is None:
            return arr[..., index[family] * 2:index[family] * 2 + 2].mean(-1)
        return arr[..., index[family] * 2 + w]

    out = {}
    for (place, arr) in places.items():
        out[f"exit_abs_{place}"] = grab("exit", arr, None)
    for f in families:
        for place, arr in places.items():
            pooled = grab(f, arr)
            out[f"abs_{f}_{place}"] = pooled
            out[f"abs_{f}_{place}_w0"] = grab(f, arr, 0)
            out[f"abs_{f}_{place}_w1"] = grab(f, arr, 1)
            out[f"vs_exit_{f}_{place}"] = pooled - grab("exit", arr)
            out[f"vs_exit_{f}_{place}_w0"] = grab(f, arr, 0) - grab("exit", arr, 0)
            out[f"vs_exit_{f}_{place}_w1"] = grab(f, arr, 1) - grab("exit", arr, 1)
    candidates = [f for f in families if f not in ("B", "exit")]
    for f in candidates:
        for place, arr in places.items():
            out[f"delta_{f}_{place}"] = grab(f, arr) - grab("B", arr)
            out[f"delta_{f}_{place}_w0"] = grab(f, arr, 0) - grab("B", arr, 0)
            out[f"delta_{f}_{place}_w1"] = grab(f, arr, 1) - grab("B", arr, 1)
    # Explanatory: on the shared scenes, B under mixed vs under strong (swap one opponent only).
    for w in (None, 0, 1):
        suffix = "" if w is None else f"_w{w}"
        out[f"B_strong_shared_minus_mixed{suffix}"] = grab("B", SS, w) - grab("B", M, w)
    for f in candidates:
        for w in (None, 0, 1):
            suffix = "" if w is None else f"_w{w}"
            out[f"delta_diff_{f}{suffix}"] = (grab(f, SS, w) - grab("B", SS, w)) - (grab(f, M, w) - grab("B", M, w))
    if "control" in families and "selected" in families:
        for place, arr in places.items():
            out[f"P_minus_control_{place}"] = grab("selected", arr) - grab("control", arr)
            out[f"P_minus_control_{place}_w0"] = grab("selected", arr, 0) - grab("control", arr, 0)
            out[f"P_minus_control_{place}_w1"] = grab("selected", arr, 1) - grab("control", arr, 1)
    return out


def bootstrap_external(mats, families, seed=BOOT_SEED, n_boot=BOOT_N):
    """Scene bootstrap within independent blocks; mixed and strong_shared share their scene draws."""
    keys = sorted(mats)
    point_means = {k: mats[k].mean(0) for k in keys}
    point = evaluate_means(point_means, families)
    names = list(point)
    K = mats[keys[0]].shape[1]
    rng = np.random.default_rng(seed)
    acc = {name: [] for name in names}
    step = max(1, int(30_000_000 // (MAIN_SCENES * K)))
    also = {"hand": "hand", "mixed": "shared", "strong_shared": "shared", "trained": "trained",
            "strong_extra": "strong_extra", "linear": "linear"}
    n_of = {k: len(mats[k]) for k in keys}
    for start in range(0, n_boot, step):
        size = min(step, n_boot - start)
        drawn = {}
        for k in keys:
            group = also[k]
            if group not in drawn:
                drawn[group] = rng.integers(n_of[k], size=(size, n_of[k]))
        means = {k: mats[k][drawn[also[k]]].mean(1) for k in keys}
        result = evaluate_means(means, families)
        for name in names:
            acc[name].append(result[name])
    boot = {name: np.concatenate(acc[name]) for name in names}
    return ({k: float(v) for k, v in point.items()}, {k: interval(boot[k]) for k in names}, boot)


# ------------------------------------------------------------------ decomposition (plan 4.3)

def decomposition(data, keys, name_base, name_new):
    """Full decomposition of the selected version against B over main, strong and linear pools.

    keys: list of (base_version_key, new_version_key) pairs, one per weight.
    """

    def funnel(extra):
        return dict(all=int(len(extra)), reached_r4=int(extra[:, 0].sum()), active_bid=int(extra[:, 1].sum()),
                    high_zone=int(extra[:, 3].sum()), actual_raise=int((extra[:, 4] == 1).sum()),
                    actual_lower=int((extra[:, 4] == 2).sum()),
                    kept_active=int(((extra[:, 1] == 1) & (extra[:, 4] == 0)).sum()),
                    not_active=int((extra[:, 1] == 0).sum()))

    def tools(extra):
        tc = extra[:, 9]
        nibbles = {str(r + 1): [int(((tc >> (4 * r)) & 15) == c).sum() for c in range(10)] for r in range(5)}
        return dict(tool_mismatches=int(extra[:, 10].sum()), round5_reached=int(extra[:, 5].sum()),
                    round5_proposed_paid=int(extra[:, 6].sum()), round5_skipped=int(extra[:, 7].sum()),
                    round5_final_fee_sum=int(np.maximum(extra[:, 8], 0).sum()), round5_codes=nibbles["5"])

    result = {}
    scopes = {"main": MAIN, "strong": ("strong",), "linear": ("linear",)}
    for scope, lineups in scopes.items():
        cb, cn, eb, en, wid = [], [], [], [], []
        for w, (kb, kn) in enumerate(keys):
            for lineup in lineups:
                cb.append(data[lineup][kb][0]); cn.append(data[lineup][kn][0])
                eb.append(data[lineup][kb][1]); en.append(data[lineup][kn][1])
                wid.append(np.full(len(data[lineup][kb][0]), w, np.int64))
        cb = np.concatenate(cb); cn = np.concatenate(cn)
        eb = np.concatenate(eb); en = np.concatenate(en)
        wid = np.concatenate(wid)
        n = len(cb)
        G0, G1 = cb[:, 0], cn[:, 0]
        R0 = G0 + ENTRY_FEE + cb[:, 3] - cb[:, 12]
        R1 = G1 + ENTRY_FEE + cn[:, 3] - cn[:, 12]
        trade0, trade1 = cb[:, 12], cn[:, 12]
        fees0, fees1 = cb[:, 3], cn[:, 3]
        dG, dT, dR, dF = G1 - G0, trade1 - trade0, R1 - R0, fees1 - fees0
        resid = dG - (dT + dR - dF)
        entry = dict(games=int(n), weights=len(keys))
        entry["funnel_B"] = funnel(eb)
        entry["funnel_new"] = funnel(en)
        entry["funnel_new_by_weight"] = {str(TARGETS[w]): funnel(en[wid == w]) for w in range(len(keys))}
        entry["funnel_B_by_weight"] = {str(TARGETS[w]): funnel(eb[wid == w]) for w in range(len(keys))}
        unchanged = en[:, 4] <= 0
        entry["unchanged_games"] = int(unchanged.sum())
        entry["unchanged_record_mismatches"] = int((cn[unchanged] != cb[unchanged]).any(1).sum())
        fr0, fr1 = cb[:, 4], cn[:, 4]
        matrix = np.zeros((6, 6), np.int64)
        for a, b in zip(fr0, fr1):
            matrix[int(a) - 1, int(b) - 1] += 1
        entry["final_round_transition"] = dict(
            rows_B=list(range(1, 7)), cols_new=list(range(1, 7)), counts=matrix.tolist(),
            same_round4=int(matrix[3, 3]), r4_to_r5=int(matrix[3, 4]), r4_to_r6=int(matrix[3, 5]),
            r5_to_r4=int(matrix[4, 3]), r4_to_later=int(matrix[3, 4] + matrix[3, 5]),
            r1_to_3_to_4=int(matrix[:3, 3].sum()))
        w0, w1 = cb[:, 1].astype(bool), cn[:, 1].astype(bool)
        cells = {("new_win", "0→1 未拍得→拍得", False, True), ("both_win", "1→1 两边都拍得", True, True),
                 ("lost_win", "1→0 拍得→未拍得", True, False), ("both_lose", "0→0 两边都未拍得", False, False)}
        win_report = {}
        for keyname, label, a, b in cells.values():
            mask = (w0 == a) & (w1 == b)
            win_report[keyname] = dict(label=label, games=int(mask.sum()), share=float(mask.mean()),
                                       dG=float(dG[mask].sum() / n), dT=float(dT[mask].sum() / n),
                                       dR=float(dR[mask].sum() / n), minus_dF=float(-dF[mask].sum() / n))
        price0, price1 = eb[:, 11], en[:, 11]
        both = w0 & w1
        dprice = price1[both].astype(np.int64) - price0[both].astype(np.int64)
        win_report["both_win_price_decrease"] = dict(
            label="两边都拍得且少付钱", games=int((dprice < 0).sum()),
            contribution=float((-dprice[dprice < 0]).sum() / n))
        win_report["both_win_price_increase"] = dict(
            label="两边都拍得且买贵", games=int((dprice > 0).sum()),
            contribution=float((-dprice[dprice > 0]).sum() / n))
        win_report["both_win_same_price"] = dict(games=int((dprice == 0).sum()))
        entry["win_state"] = win_report
        entry["accounting"] = dict(
            max_abs_residual=int(np.abs(resid).max()) if n else 0,
            mean_dG=float(dG.mean()), mean_dT=float(dT.mean()), mean_dR=float(dR.mean()), mean_minus_dF=float(-dF.mean()),
            identity_holds=bool(np.array_equal(dG, dT + dR - dF)),
            round_contrib_by_final_round={str(r): dict(games=int((fr1 == r).sum()), dG=float(dG[fr1 == r].sum() / n))
                                          for r in range(1, 7)})
        big1, big0 = G1 > 10 ** 6, G0 > 10 ** 6
        diff_big = float((G1 * big1).sum() / n - (G0 * big0).sum() / n)
        entry["large_gain"] = dict(share_new=float(big1.mean()), share_B=float(big0.mean()),
                                   contribution_new=float((G1 * big1).sum() / n),
                                   contribution_B=float((G0 * big0).sum() / n),
                                   difference=diff_big, remainder=float(dG.mean() - diff_big))
        # top-five scene influence (sensitivity only; formal intervals keep every scene)
        influence = {}
        for pool_name, pool in (("main", MAIN), ("strong", ("strong",))):
            per_lineup = {}
            for lineup in pool:
                spread = []
                for kb, kn in keys:
                    g0 = data[lineup][kb][0][:, 0].reshape(-1, 4).mean(1)
                    g1 = data[lineup][kn][0][:, 0].reshape(-1, 4).mean(1)
                    spread.append(g1 - g0)
                per_lineup[lineup] = np.mean(spread, axis=0)      # per-scene delta, weights equal
            full = float(np.mean([per_lineup[lineup].mean() for lineup in pool]))
            ranked = []
            for lineup in pool:
                delta = per_lineup[lineup]
                for s, value in enumerate(delta):
                    contribution = float(value / len(delta) / len(pool))
                    ranked.append((abs(contribution), lineup, int(s), float(value), contribution))
            ranked.sort(key=lambda item: -item[0])
            rows = []
            for _, lineup, s, value, contribution in ranked[:5]:
                adjusted = {line: per_lineup[line].mean() for line in pool}
                delta = per_lineup[lineup]
                adjusted[lineup] = float((delta.sum() - value) / (len(delta) - 1))
                without = float(np.mean([adjusted[line] for line in pool]))
                rows.append(dict(lineup=lineup, scene_index=s, scene_mean_delta=value,
                                 contribution=contribution, pooled_delta=full, pooled_without=without,
                                 sign_flips=bool((without > 0) != (full > 0))))
            influence[pool_name] = dict(pooled_delta=full, top5=rows)
        entry["scene_influence"] = influence
        entry["tools_B"] = tools(eb)
        entry["tools_new"] = tools(en)
        result[scope] = entry
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    lock = json.loads((OUT / "lock.json").read_text())
    fitrec, folds = load_fit()
    versions_list = build_versions(lock, fitrec, folds)
    families = []
    for version in versions_list:
        if version["family"] not in families:
            families.append(version["family"])
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    started = time.time()
    manifest = dict(locked=lock["locked"], external_mode=lock["external_mode"], selected_kind=lock["selected_kind"],
                    control_kind=lock.get("control_kind"), families=families,
                    versions=[dict(key=v["key"], family=v["family"], weight=v["weight"], kind=v["kind"]) for v in versions_list],
                    thresholds=fitrec["thresholds"], lineups=list(ALL_LINEUPS),
                    lineups_opponents={k: list(v) for k, v in EXTERNAL_LINEUPS.items()},
                    scenes=dict(hand=MAIN_SCENES, mixed=MAIN_SCENES, trained=MAIN_SCENES, strong=MAIN_SCENES + STRONG_EXTRA_SCENES,
                                linear=LINEAR_SCENES, strong_shared_with_mixed=MAIN_SCENES, strong_extra=STRONG_EXTRA_SCENES),
                    seat_rotations=4, games_per_version=258048, boot=dict(seed=BOOT_SEED, replicates=BOOT_N),
                    lock_fingerprint=sha256(OUT / "lock.json"), weights=weights_manifest(),
                    scripts=script_fingerprints(), versions_environment=versions())
    manifest_path = EXTERNAL / "manifest.json"
    if manifest_path.exists():
        recorded = json.loads(manifest_path.read_text())
        assert recorded["versions"] == manifest["versions"] and recorded["families"] == families, "manifest differs"
    else:
        write_once(manifest_path, manifest)
    with ProcessPoolExecutor(args.workers) as pool:
        data = collect_lineups(pool, lock, versions_list, args.workers)
    mats, key = build_block_means(data, versions_list, families)
    point, ci, boot = bootstrap_external(mats, families)
    report = dict(locked=lock["locked"], external_mode=lock["external_mode"], selected_kind=lock["selected_kind"],
                  control_kind=lock.get("control_kind"), families=families, thresholds=fitrec["thresholds"],
                  point=point, ci95=ci, manifest_fingerprint=sha256(manifest_path),
                  elapsed_seconds=round(time.time() - started, 1))
    if lock["external_mode"] == "selected":
        verdicts = dict(
            strong_main=bool(all(point[f"delta_selected_strong_w{w}"] > 0 for w in (0, 1))
                             and ci["delta_selected_strong"][0] > 0),
            main_protection=bool(all(point[f"delta_selected_main_w{w}"] >= 0 for w in (0, 1))
                                 and ci["delta_selected_main"][0] > -1000
                                 and all(ci[f"abs_selected_main_w{w}"][0] > 0
                                         and ci[f"vs_exit_selected_main_w{w}"][0] > 0 for w in (0, 1))),
            strong_absolute=bool(ci["abs_selected_strong_w0"][0] > 0 and ci["vs_exit_selected_strong_w0"][0] > 0))
        verify_path = OUT / "exports" / "verify.json"
        export_verified = False
        if verify_path.exists():
            verify = json.loads(verify_path.read_text())
            export_verified = bool(verify) and all(bool(v.get("arena_import")) for v in verify.values())
        verdicts["export_verified"] = bool(export_verified)
        verdicts["batch1_delivery"] = bool(verdicts["strong_main"] and verdicts["main_protection"]
                                           and ci["delta_selected_strong_w0"][0] > 0 and export_verified)
        if lock["selected_kind"] == "P" and "control" in families:
            attrib = dict(strong_lower_positive=bool(ci["P_minus_control_strong"][0] > 0),
                          main_lower_positive=bool(ci["P_minus_control_main"][0] > 0),
                          internal_review_lower_positive=bool(review_lower_flag()))
            verdicts["conditional_attribution"] = bool(attrib["strong_lower_positive"] and attrib["main_lower_positive"]
                                                       and attrib["internal_review_lower_positive"])
        report["verdicts"] = verdicts
        report["decomposition"] = decomposition(data, [(f"B-{s}", f"selected-{s}") for s in TARGETS],
                                                "B", "selected")
        report["explanatory"] = {k: dict(point=point[k], ci95=ci[k]) for k in point
                                 if k.startswith(("B_strong_shared_minus_mixed", "delta_diff_", "P_minus_control_"))}
    else:
        bsum = {}
        for w, seed in enumerate(TARGETS):
            bsum[str(seed)] = dict(
                main_abs=dict(mean=point[f"abs_B_main_w{w}"], ci95=ci[f"abs_B_main_w{w}"]),
                main_vs_exit=dict(gain=point[f"vs_exit_B_main_w{w}"], ci95=ci[f"vs_exit_B_main_w{w}"]),
                strong_abs=dict(mean=point[f"abs_B_strong_w{w}"], ci95=ci[f"abs_B_strong_w{w}"]),
                strong_vs_exit=dict(gain=point[f"vs_exit_B_strong_w{w}"], ci95=ci[f"vs_exit_B_strong_w{w}"]),
                linear_abs=dict(mean=point[f"abs_B_linear_w{w}"], ci95=ci[f"abs_B_linear_w{w}"]),
                per_lineup_abs={p: dict(mean=point[f"abs_B_{p}_w{w}"], ci95=ci[f"abs_B_{p}_w{w}"])
                                for p in ("hand", "mixed", "trained", "strong", "linear")})
        report["b_replication"] = dict(
            note="internal development found no passing price-change candidate; B retained; new scenes re-test B and exit",
            by_weight=bsum,
            pooled=dict(main_abs=dict(mean=point["abs_B_main"], ci95=ci["abs_B_main"]),
                        main_vs_exit=dict(gain=point["vs_exit_B_main"], ci95=ci["vs_exit_B_main"]),
                        strong_abs=dict(mean=point["abs_B_strong"], ci95=ci["abs_B_strong"]),
                        strong_vs_exit=dict(gain=point["vs_exit_B_strong"], ci95=ci["vs_exit_B_strong"]),
                        exit_main=dict(mean=point["exit_abs_main"], ci95=ci["exit_abs_main"]),
                        exit_strong=dict(mean=point["exit_abs_strong"], ci95=ci["exit_abs_strong"])),
            explanatory={k: dict(point=point[k], ci95=ci[k]) for k in point
                         if k.startswith(("B_strong_shared_minus_mixed", "abs_B_", "vs_exit_B_"))},
            breakdown=b_breakdown(data, versions_list))
    write_json(EXTERNAL / "report.json", report)
    print("external complete", report["elapsed_seconds"], "verdicts", report.get("verdicts"), flush=True)


def _summary(columns):
    """Compact accounting and final-round breakdown for one pooled set of game columns."""
    net = columns[:, 0].astype(np.float64)
    won = columns[:, 1].astype(bool)
    over = columns[:, 2].astype(bool)
    fees = columns[:, 3].astype(np.float64)
    final_round = columns[:, 4]
    trade = columns[:, 12].astype(np.float64)
    reward = net + ENTRY_FEE + fees - trade
    n = len(net)
    out = dict(games=int(n), net=float(net.mean()), win_rate=float(won.mean()),
               overpaid_given_win=float(over.sum() / won.sum()) if won.any() else None,
               fees=float(fees.mean()), trade_contribution=float(trade.mean()),
               reward_contribution=float(reward.mean()),
               accounting_error=int(np.abs(net - (trade + reward - ENTRY_FEE - fees)).max()) if n else 0)
    out["by_round"] = {}
    for label, low, high in (("early_1_3", 1, 3), ("four", 4, 4), ("late_5_6", 5, 6)):
        mask = (final_round >= low) & (final_round <= high)
        out["by_round"][label] = dict(games=int(mask.sum()), share=float(mask.mean()),
                                      net_contribution=float(net[mask].sum() / n),
                                      trade_contribution=float(trade[mask].sum() / n),
                                      fees_contribution=float(fees[mask].sum() / n))
    big = net > 1e6
    out["large_gain"] = dict(games=int(big.sum()), share=float(big.mean()),
                             contribution=float(net[big].sum() / n), rest=float(net[~big].sum() / n))
    out["final_round_counts"] = {str(r): int((final_round == r).sum()) for r in range(1, 7)}
    return out


def b_breakdown(data, versions_list):
    """Pooled revenue-source breakdown of B and the exit baseline on main, strong and linear."""
    keys = [v["key"] for v in versions_list if v["family"] == "B"]
    out = {}
    for scope, lineups in (("main", MAIN), ("strong", ("strong",)), ("linear", ("linear",))):
        out[scope] = {}
        for label, columns in (
                ("exit", [data[l]["exit"][0] for l in lineups]),
                ("B", [data[l][k][0] for l in lineups for k in keys])):
            out[scope][label] = _summary(np.concatenate(columns))
        for w, k in enumerate(keys):
            out[scope][f"B_{TARGETS[w]}"] = _summary(np.concatenate([data[l][k][0] for l in lineups]))
    return out


def review_lower_flag():
    path = OUT / "review.json"
    if not path.exists():
        return False
    review = json.loads(path.read_text())
    return bool(review.get("conditional_vs_control", {}).get("lower_positive", False))


if __name__ == "__main__":
    main()
