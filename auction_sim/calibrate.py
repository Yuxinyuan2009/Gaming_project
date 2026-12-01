"""Rebuild the sampling model from the two local versions of the warehouse records.

Runtime uses only model.json. Recalibration requires numpy and openpyxl.
"""

import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import re
from random import Random
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook

from warehouse import DATA_FILE, HEIGHT, WIDTH, WarehouseFactory, place_shapes


PROJECT = Path(__file__).resolve().parent.parent
SOURCE = PROJECT / "达芙计算器"
RECORDS = SOURCE / "分析工具1.5" / "分析工具"
CATALOG_14 = RECORDS / "items.xlsx"
CATALOG_15 = SOURCE / "旧版" / "达芙计算器v5.3.4.zip"
ETERNAL = ("红色", "永恒之心")
ROUND = re.compile(r"^----- 第 \d+ 局 -----[^\n]*\n", re.MULTILINE)
LAYOUT = re.compile(r"(\d+),(\d+),(\d+)x(\d+),([^/]+)/(.+)")
QUALITIES = dict(zip(("白色", "绿色", "蓝色", "紫色", "金色", "红色", "特殊红色"),
                     ("white", "green", "blue", "purple", "gold", "red", "special")))
CATEGORIES = dict(zip(("古董", "宝石", "科技", "食品", "日用", "异象"),
                      ("antique", "gem", "tech", "food", "household", "anomaly")))


def read_catalog(filename):
    workbook = load_workbook(filename, read_only=True, data_only=True)
    try:
        result = {}
        for quality, category, name, value, size in list(workbook.active.values)[1:]:
            if name:
                width, height = map(int, size.strip().split("x"))
                result[quality, name] = (CATEGORIES[category], int(value), width, height)
        return result
    finally:
        workbook.close()


def item_key(quality, name, catalog):
    clean = name.strip().rstrip("!").strip()
    key = (quality, clean)
    if key not in catalog and ("特殊红色", clean) in catalog:
        key = ("特殊红色", clean)
    return key


def load_matches(path, catalog):
    counts, audits = Counter(), Counter()
    invalid = Counter()
    areas, layouts = [], []
    for block in ROUND.split(path.read_text(encoding="utf-8-sig"))[1:]:
        fields = dict(line.split("：", 1) for line in block.splitlines() if "：" in line)
        audits["rounds"] += 1
        reported = fields.get("仓库六色件数", "")
        if not sum(map(int, re.findall(r"色(\d+)", reported))):
            audits["empty_placeholders"] += 1
            continue
        if fields.get("闪耀之心") == "有":
            audits["item_replacement_rounds"] += 1
        area = int(fields["总格数"])
        areas.append(area)
        rectangles = []
        if fields["物品布局"] != "未记录":
            for token in fields["物品布局"].split("；"):
                if not token.strip():
                    continue
                match = LAYOUT.fullmatch(token.strip())
                if not match:
                    audits["unnamed_layout_slots"] += 1
                    continue
                x, y, w, h, quality, name = match.groups()
                key = item_key(quality, name, catalog)
                counts[key] += 1
                rectangles.append(tuple(map(int, (x, y, w, h))))
        else:
            for record in fields.get("仓库物品", "").split("、"):
                if not record.strip():
                    continue
                kind, qty = record.rsplit("×", 1)
                quality, name = kind.split("/", 1)
                counts[item_key(quality, name, catalog)] += int(qty)
            audits["inventory_only_rounds"] += 1
        if rectangles and sum(w * h for x, y, w, h in rectangles) == area:
            occupied = {(i, j) for x, y, w, h in rectangles
                        for i in range(x, x + w) for j in range(y, y + h)}
            if len(occupied) == area and all(0 <= i < WIDTH and 0 <= j < HEIGHT for i, j in occupied):
                layouts.append(rectangles)
    for key in list(counts):
        if key not in catalog:
            invalid[key] = counts.pop(key)
    if invalid:
        raise ValueError(f"{path.name}: unknown item names {invalid}")
    audits["observations"] = counts.total()
    audits["valid_areas"] = len(areas)
    audits["checked_layouts"] = len(layouts)
    return counts, areas, layouts, dict(audits)


def stopped_area_kernel(items, largest):
    """Matrix P(final occupied area = a | target area = k) for weighted IID draws."""
    area_counts = Counter()
    for i in items:
        area_counts[i["w"] * i["h"]] += i["weight"]
    total = area_counts.total()
    sizes = {s: count / total for s, count in area_counts.items()}
    renewal = np.zeros(largest)
    renewal[0] = 1
    for s in range(1, largest):
        renewal[s] = sum(renewal[s - a] * p for a, p in sizes.items() if a <= s)
    kernel = np.zeros((largest + max(sizes), largest))
    for a, p in sizes.items():
        for s, hit in enumerate(renewal):
            # A draw from s to s+a is the terminal draw for all s < k <= s+a.
            kernel[s + a, s:min(s + a, largest)] += p * hit
    if not np.allclose(kernel.sum(axis=0), 1):
        raise ValueError("The stopping model does not preserve probability")
    return kernel


def fit_threshold(areas, kernel, width=5):
    """Fit a grouped nonparametric likelihood to the final occupied-area histogram."""
    hist = np.bincount(areas, minlength=kernel.shape[0])
    last = max(areas)
    starts = range(0, last, width)
    blocks = [slice(i, min(i + width, last)) for i in starts]
    grouped = np.column_stack([kernel[:, b].mean(axis=1) for b in blocks])
    observed = hist > 0
    likelihood = grouped[observed]
    hits = hist[observed]
    weights = np.full(len(blocks), 1 / len(blocks))
    for _ in range(1500):
        updated = weights * (likelihood.T @ (hits / (likelihood @ weights))) / hist.sum()
        if np.max(np.abs(updated - weights)) < 1e-10:
            weights = updated
            break
        weights = updated
    probabilities = np.zeros(kernel.shape[1])
    for block, weight in zip(blocks, weights):
        probabilities[block] = weight / (block.stop - block.start)
    return probabilities / probabilities.sum()


def layout_statistics(rectangles):
    """Geometry summaries sensitive to large items tending to be placed later."""
    area = [w * h for x, y, w, h in rectangles]
    y = [y for x, y, w, h in rectangles]
    return (
        sum(a * p for a, p in zip(area, y)) / sum(area) - sum(y) / len(y),
        max(j + h for x, j, w, h in rectangles),
        area[0],
        sum(a for a, j in zip(area, y) if j < 4) / sum(area),
    )


def compare_placement(layouts, probabilities, repeats=24):
    """Compare conditional predictions on real shape multisets.

    Given its multiset and total area S, a stopping-order arrangement is uniform
    except for the last item. A candidate of area a can be last only for
    S-a < k <= S, so its conditional relative weight is the mass in that interval.
    """
    rng = Random(14015)
    cdf = np.concatenate(([0.0], np.cumsum(probabilities)))
    observed, predicted_draw, predicted_shuffle = [], [], []
    coverage = Counter()
    for rectangles in layouts:
        shapes = [(w, h) for x, y, w, h in rectangles]
        positions = [(x, y) for x, y, w, h in rectangles]
        if place_shapes(shapes) == positions:
            coverage["row_major_reconstructed"] += 1
        area = sum(w * h for w, h in shapes)
        weights = [cdf[min(area, len(probabilities))] -
                   cdf[min(area - w * h, len(probabilities))] for w, h in shapes]
        if not any(weights):
            continue
        observed.append(layout_statistics(rectangles))
        by_mode = ([], [])
        for trial in range(repeats):
            order = list(range(len(shapes)))
            rng.shuffle(order)
            last = rng.choices(range(len(shapes)), weights)[0]
            drawn = [i for i in order if i != last] + [last]
            for mode, indices in enumerate((drawn, order)):
                ordered = [shapes[i] for i in indices]
                placed = place_shapes(ordered)
                if placed is None:
                    coverage[("draw_overflow", "shuffle_overflow")[mode]] += 1
                    continue
                # The upper-left item was placed first in both simulation modes.
                packed = [(x, y, w, h) for (x, y), (w, h) in zip(placed, ordered)]
                by_mode[mode].append(layout_statistics(packed))
        if not all(by_mode):
            observed.pop()
            continue
        predicted_draw.append(np.mean(by_mode[0], axis=0))
        predicted_shuffle.append(np.mean(by_mode[1], axis=0))
    actual = np.array(observed)
    draw, shuffled = map(np.array, (predicted_draw, predicted_shuffle))
    # Positive improvement means the draw-order hypothesis has smaller error.
    scale = actual.std(axis=0)
    paired = (((actual - shuffled) / scale) ** 2 - ((actual - draw) / scale) ** 2).mean(axis=1)
    improvement = paired.mean()
    margin = 1.96 * paired.std(ddof=1) / np.sqrt(len(paired))
    return {
        "layout_count": len(actual),
        **dict(coverage),
        "features": ["area_weighted_y_minus_mean_y", "height", "area_of_first_item", "area_share_in_first_four_rows"],
        "observed": actual.mean(axis=0).round(5).tolist(),
        "draw_order": draw.mean(axis=0).round(5).tolist(),
        "reshuffle": shuffled.mean(axis=0).round(5).tolist(),
        "draw_order_loss_improvement": round(float(improvement), 6),
        "improvement_interval_95": [round(float(improvement - margin), 6), round(float(improvement + margin), 6)],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DATA_FILE)
    args = parser.parse_args()
    old = read_catalog(CATALOG_14)
    with ZipFile(CATALOG_15) as archive:
        latest = read_catalog(BytesIO(archive.read("items.xlsx")))
    assert set(old) <= set(latest)
    first = load_matches(next(RECORDS.glob("真珠场_v1.4_*.txt")), latest)
    second = load_matches(next(RECORDS.glob("真珠场_v1.5_*.txt")), latest)
    counts14, areas14, layouts14, audit14 = first
    counts15, areas15, layouts15, audit15 = second
    items, exceptions = [], {}
    for i, (key, (category, value, w, h)) in enumerate(latest.items(), start=1):
        v14, v15 = counts14[key], counts15[key]
        latest_only = key not in old or key == ETERNAL
        if latest_only:
            exceptions[key[1]] = {"id": f"L{i:03}", "v14": v14, "v15": v15}
        items.append(dict(id=f"L{i:03}", name=key[1], quality=QUALITIES[key[0]], category=category,
                          value=value, w=w, h=h, v14=v14, v15=v15,
                          weight=v15 if latest_only else v14 + v15))
    areas = areas14 + areas15
    kernel = stopped_area_kernel(items, max(areas))
    threshold = fit_threshold(areas, kernel)
    compared = compare_placement(layouts14 + layouts15, threshold)
    placement = "reshuffle" if compared["improvement_interval_95"][1] < 0 else "draw_order"
    fitted = kernel @ threshold
    data = {
        "items": items,
        "thresholds": [[k, p] for k, p in enumerate(threshold.tolist(), start=1) if p > 1e-16],
        "placement": placement,
    }
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    simulator = WarehouseFactory(args.output)
    rng = Random(20261201)
    generated = [sum(p.item.area for p in simulator.draw(rng)[1]) for _ in range(5000)]
    report = {
        "version_14": audit14, "version_15": audit15, "latest_only": exceptions,
        "weight_total": sum(i["weight"] for i in items), "placement_chosen": placement,
        "placement_comparison": compared,
        "threshold_bin_width": 5,
        "threshold_percentiles": np.searchsorted(np.cumsum(threshold), [.1, .25, .5, .75, .9]).tolist(),
        "recorded_area_percentiles": np.quantile(areas, [.1, .25, .5, .75, .9]).tolist(),
        "fitted_area_percentiles": np.searchsorted(np.cumsum(fitted), [.1, .25, .5, .75, .9]).tolist(),
        "simulated_area_percentiles": np.quantile(generated, [.1, .25, .5, .75, .9]).tolist(),
    }
    report["threshold_percentiles"] = [i + 1 for i in report["threshold_percentiles"]]
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
