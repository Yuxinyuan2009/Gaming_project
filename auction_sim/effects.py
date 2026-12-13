"""Information revealed by the seven roles and eleven instrument packs."""

QUALITY = dict(zip(("white", "green", "blue", "purple", "gold", "red"),
                   ("白", "绿", "蓝", "紫", "金", "红")))
CATEGORY = dict(zip(("antique", "gem", "tech", "food", "household", "anomaly"),
                    ("古董", "宝石", "科技", "食品", "日用", "异象")))
ROLES = {
    "survey": ("哈尼娅", "抽牌！", "第 1 轮随机显示 5 件藏品的品质和轮廓。此后每个常规回合随机显示最多 2 件完全未知藏品的品质。"),
    "followup": ("小吱", "下午茶", "第 1 轮随机记录 8 件藏品的位置和轮廓。第 3 轮认出同一批藏品，补齐名称、类别、品质和价格。"),
    "spectrum": ("哈索尔", "上膛", "第 5 轮开始时显示全仓每件藏品的品质。若此前已知某件藏品的轮廓，品质会合并显示在同一格。"),
    "counter": ("达芙蒂尔", "千眼其一", "第 1 轮获得一条总数情报，数值是紫品、金品和红品的合计件数。"),
    "category": ("浔", "时间长河", "第 1–3 轮各抽一个此前未探查的藏品类别，显示该类全部藏品的轮廓。第 5 轮为已知品质的藏品补齐轮廓。"),
    "random": ("黑羽", "未卜先知", "第 1、3、5 轮各抽一条命运的启言。启言 1–5 各占 17%，依次为全仓件数、随机一件最高品质藏品的轮廓、随机 3 件藏品的完整信息、随机 6 件藏品的品质、随机 6 件藏品的轮廓。启言 6 占 15%，只显示随机一件最高品质藏品的价值。品质或价值单独揭示时，会标在藏品占格内的一格。"),
    "observer": ("曳尔沐", "神秘来电", "每个常规回合随机显示最多 4 件完全未知藏品的轮廓。上一轮未报最高价时，场外来电随机选最多 3 件不同的藏品，各复制一条对手已知而自己未知的情报。浔的类别和轮廓作为一组，只有两项都未知时才能复制。并列最高也算最高。"),
}
FULL = frozenset(("quality", "shape", "value", "identity", "category"))
FIELDS = {"quality": "品质", "shape": "轮廓", "category": "类别", "identity": "藏品", "value": "价值"}


def clue_units(fields):
    """Remember evidence as issued, so a category never detaches from its source."""
    if "full" in fields or "identity" in fields:
        return (("identity",),)
    if "category" in fields:
        return (tuple(sorted(fields)),)
    return tuple((kind,) for kind in fields)


def random_items(game, ids, n):
    return game.rng.sample(ids, min(n, len(ids)))


def strongest(game, ids):
    if not ids:
        return []
    ranks = list(QUALITY)
    best = max(ranks.index(game.lot[i].item.quality) for i in ids)
    return [i for i in ids if game.lot[i].item.quality == ranks[best]]


def statistic(game, ids, kind):
    items = [game.lot[i].item for i in ids]
    if kind == "count":
        return len(items)
    if kind == "cells":
        return sum(i.area for i in items)
    total = sum(i.value for i in items)
    return total if kind == "total" else total // len(items) if items else "无样本"


# One-based IDs in the arena protocol. The native engine reads this same table.
PUBLIC_CARDS = (
    ("avg", "blue"), ("avg", "purple"), ("avg", "gold"),
    ("count", "purple"), ("count", "blue"), ("count", None),
    ("cells", None), ("cells", "gold"), ("cells", "purple"), ("cells", "blue"),
)


def public_clue(game):
    choice = game.rng.randrange(len(PUBLIC_CARDS))
    kind, q = PUBLIC_CARDS[choice]
    ids = game.ids if q is None else [i for i in game.ids if game.lot[i].item.quality == q]
    value = statistic(game, ids, kind)
    reading = f"{value:,}" if isinstance(value, int) else value
    target = "全仓" if q is None else QUALITY[q] + "品"
    label = {"count": "件数", "cells": "占格", "avg": "均价"}[kind]
    game.clue(f"{target}{label} {reading}。", public_card=choice + 1, reading=value,
              lot_count=value if q is None and kind == "count" else None,
              lot_area=value if q is None and kind == "cells" else None)


def observer_copy(game, seat_index, snapshot):
    known = game.players[seat_index].knowledge
    pool = {}
    for opponent, evidence in enumerate(snapshot):
        if opponent == seat_index:
            continue
        for item, units in evidence.items():
            already_known = known.get(item, ())
            eligible = [unit for unit in units if not any(field in already_known for field in unit)]
            if eligible:
                pool.setdefault(item, set()).update(eligible)
    items = random_items(game, sorted(pool), 3)
    copied = [(item, game.rng.choice(sorted(pool[item]))) for item in items]
    game.clue(f"场外来电 · 获得 {len(copied)} 件藏品的情报。", seat=seat_index, copied=copied)


def fortune_clue(game, seat_index):
    # Five 17-point ranges followed by the 15-point value range.
    number = game.rng.randrange(100) // 17 + 1
    title = f"命运的启言 {number}"
    if number == 1:
        count = len(game.lot)
        game.clue(f"{title} · 全仓共 {count} 件藏品。", seat=seat_index, lot_count=count, fortune=number)
        return
    kind, count, top = (("shape", 1, True), ("full", 3, False), ("quality", 6, False),
                        ("shape", 6, False), ("value", 1, True))[number - 2]
    ids = random_items(game, strongest(game, game.ids) if top else game.ids, count)
    label = FIELDS.get(kind, "完整信息")
    reading = (f"最高品质藏品中随机一件的价值为 {game.lot[ids[0]].item.value:,}。"
               if kind == "value" else f"揭示 {len(ids)} 件藏品的{label}。")
    game.clue(f"{title} · {reading}", ids, kind, seat=seat_index, fortune=number)


def role_clue(game, seat_index, snapshot):
    seat = game.players[seat_index]
    turn, role = game.round, seat.role
    if role == "survey":
        pool = game.ids if turn == 1 else [i for i in game.ids if i not in seat.knowledge]
        ids = random_items(game, pool, 5 if turn == 1 else 2)
        label = "品质和轮廓" if turn == 1 else "品质"
        game.clue(f"抽牌！ · 揭示 {len(ids)} 件藏品的{label}。", ids,
                  ("quality", "shape") if turn == 1 else "quality", seat=seat_index)
    elif role == "followup" and turn == 1:
        seat.first_samples = random_items(game, game.ids, 8)
        game.clue(f"下午茶 · 记录 {len(seat.first_samples)} 件藏品的轮廓。", seat.first_samples,
                  "shape", seat=seat_index)
    elif role == "followup" and turn == 3:
        game.clue("下午茶 · 鉴定首轮记录的藏品。", seat.first_samples, "full", seat=seat_index)
    elif role == "spectrum" and turn == 5:
        game.clue("上膛 · 揭示全仓藏品的品质。", game.ids, "quality", seat=seat_index, lot_count=len(game.lot))
    elif role == "counter" and turn == 1:
        n = sum(p.item.quality in ("purple", "gold", "red") for p in game.lot)
        game.clue(f"千眼其一 · 紫、金、红品合计 {n} 件。", seat=seat_index, reading=n)
    elif role == "category" and turn <= 3:
        category = game.rng.choice(sorted(set(CATEGORY) - seat.seen_categories))
        seat.seen_categories.add(category)
        ids = [i for i in game.ids if game.lot[i].item.category == category]
        game.clue(f"时间长河 · 揭示 {len(ids)} 件{CATEGORY[category]}类藏品的轮廓。",
                  ids, ("category", "shape"), seat=seat_index, scanned_category=CATEGORY[category])
    elif role == "category" and turn == 5:
        ids = [i for i, info in seat.knowledge.items() if "quality" in info]
        game.clue("时间长河 · 补齐已知品质的藏品轮廓。", ids, "shape", seat=seat_index)
    elif role == "random" and turn in (1, 3, 5):
        fortune_clue(game, seat_index)
    elif role == "observer":
        unknown = [i for i in game.ids if i not in seat.knowledge]
        ids = random_items(game, unknown, 4)
        game.clue(f"神秘来电 · 揭示 {len(ids)} 件未知藏品的轮廓。", ids, "shape", seat=seat_index)
        if turn > 1:
            bids = game.history[-1]["bids"]
            if bids[seat_index] != max(b for b in bids if b is not None):
                observer_copy(game, seat_index, snapshot)


def standard_pack(prefix, quality, outline, identity, fee):
    return ((f"{prefix}品鉴仪器", "quality", quality, "all", fee),
            (f"{prefix}尺寸仪器", "shape", outline, "all", fee),
            (f"{prefix}鉴定仪器", "full", identity, "all", fee))


MEDIUM = standard_pack("中型", 6, 8, 3, 2_000)
LARGE = standard_pack("大型", 8, 10, 5, 5_000)
SUPER = standard_pack("超级", 10, 12, 6, 10_000)
PACKS = {
    "none": ("不带仪器", ()),
    "supreme": ("至尊仪器组", (("至尊鉴定仪器", "full", 1, "top", 100_000), *SUPER,
                               ("九格均价仪器", "avg", 0, 9, 70_000))),
    "super": ("超级品鉴仪器组", (("特殊鉴定仪器", "full", 1, "largest", 50_000), *SUPER,
                                  ("金品计数仪器", "count", 0, "gold", 20_000))),
    "appraisal": ("高级品鉴仪器组", (*LARGE, ("紫品计数仪器", "count", 0, "purple", 5_000),
                                      ("金品均价仪器", "avg", 0, "gold", 5_000),
                                      ("特殊品鉴仪器", "quality", 1, "largest", 25_000))),
    "general": ("高级泛用仪器组", (*LARGE, ("金品估值仪器", "total", 0, "gold", 5_000),
                                    ("金品占格仪器", "cells", 0, "gold", 5_000),
                                    ("二格均价仪器", "avg", 0, 2, 25_000))),
    "advanced": ("进阶泛用仪器组", (*MEDIUM, ("特殊尺寸仪器", "shape", 1, "largest", 7_000),
                                      ("紫品占格仪器", "cells", 0, "purple", 2_000))),
    **{key: (f"{label}仪器组", ((f"{label}品鉴仪器", "quality", 3, key, 2_000), *MEDIUM,
                                  ("紫品均价仪器", "avg", 0, "purple", 2_000)))
       for key, label in CATEGORY.items()},
}


def instrument_info(tool):
    label, kind, n, target, fee = tool
    verb = {"quality": "品质", "shape": "轮廓", "full": "名称、类别、品质、轮廓与价格",
            "avg": "平均价格（向下取整）", "count": "总件数", "cells": "占格总数", "total": "总价值"}[kind]
    if target == "all":
        description = f"从全仓随机选取最多 {n} 件，揭示{verb}。可能与已有情报重复。"
    elif target == "largest":
        description = f"揭示占格数最多的一件藏品的{verb}。相同面积时随机选择。"
    elif target == "top":
        description = f"在完全未知的藏品中，选择品质最高的一件并揭示{verb}。同品质时随机选择。"
    elif target in CATEGORY:
        description = f"随机揭示最多 {n} 件{CATEGORY[target]}类藏品的{verb}。"
    else:
        group = f"{target} 格" if isinstance(target, int) else f"{QUALITY[target]}品"
        description = f"显示全仓所有{group}藏品的{verb}。"
    return {"label": label, "fee": fee, "detail": description}


def instrument(game, index, slot):
    seat = game.players[index]
    label, kind, n, target, fee = PACKS[seat.kit][1][slot]
    pool = game.ids
    if target == "largest":
        maximum = max(p.item.area for p in game.lot)
        pool = [i for i in pool if game.lot[i].item.area == maximum]
    elif target == "top":
        pool = strongest(game, [i for i in pool if i not in seat.knowledge])
    elif target in CATEGORY:
        pool = [i for i in pool if game.lot[i].item.category == target]
    elif target in QUALITY:
        pool = [i for i in pool if game.lot[i].item.quality == target]
    elif isinstance(target, int):
        pool = [i for i in pool if game.lot[i].item.area == target]
    if n:
        ids = random_items(game, pool, n)
        fields = (kind, "category") if target in CATEGORY else kind
        observed = FIELDS.get(kind, "完整资料")
        game.clue(f"{label} · 揭示 {len(ids)} 件藏品的{observed}。", ids, fields,
                  seat=index, instrument_label=label)
    else:
        value = statistic(game, pool, kind)
        reading = f"{value:,}" if isinstance(value, int) else value
        game.clue(f"{label} · {reading}。", seat=index, instrument_label=label, reading=value)
    seat.used.add(slot)
    seat.cost += fee
    return label
