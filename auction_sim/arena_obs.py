"""Encode a single player's room view using the same protocol as auction_engine.

Keep this module usable by the web server even if PyTorch is not installed.
Only the information present in a player's view is available to batch_view.
"""

from functools import lru_cache

from battle.config import KIT_PRESET, ROLE_PRESET
from effects import CATEGORY, PACKS, PUBLIC_CARDS, QUALITY, ROLES
from warehouse import HEIGHT, WIDTH, WarehouseFactory

CATEGORIES = tuple(sorted(CATEGORY))
QUALITY_IDS = tuple(QUALITY)
ROLES_IDX = tuple(ROLE_PRESET)
KITS = tuple(KIT_PRESET)
ROLE_NAMES = {ROLES[key][0]: i for i, key in enumerate(ROLES_IDX)}
CATEGORY_IDS = {CATEGORY[key]: i for i, key in enumerate(CATEGORIES)}
TOOL_IDS = {label: i + 1 for i, label in enumerate(dict.fromkeys(
    tool[0] for kit in KITS for tool in PACKS[kit][1]))}
FIELD_BITS = {"quality": 1, "shape": 2, "value": 4, "category": 8, "identity": 16}

# Order and lengths match Extra in auction_engine/auction.h. () denotes a scalar.
EXTRA = {
    "minimum": (), "floor": (), "public": (2, 3), "players": (4, 2),
    "tools": (5, 4), "bids": (5, 4), "prices": (8,), "used": (8,), "fortune": (3,),
}
METRICS = ("area", "count", "value", "winner", "price", "rounds", "red",
           "max_item", "top3", "sum_squares")
SEAT_METRICS = ("fees", "roles", "kits", "bids", "tool_choices")


@lru_cache(maxsize=1)
def _catalog():
    items = WarehouseFactory().items
    return {item.code: i for i, item in enumerate(items)}, sorted(items, key=lambda item: item.value)


def _fits(item, x, y, occupied):
    """Is any rectangle containing the revealed point still free?"""
    for top in range(max(0, y - item.height + 1), min(y, HEIGHT - item.height) + 1):
        for left in range(max(0, x - item.width + 1), min(x, WIDTH - item.width) + 1):
            mask = ((1 << item.width) - 1) << left
            if not any(occupied[row] & mask for row in range(top, top + item.height)):
                return True
    return False


def _price_floor(items, scans, candidates):
    occupied = [0] * HEIGHT
    for x, y, w, h, *_ in items:
        mask = ((1 << max(w, 1)) - 1) << x
        for row in range(y, y + max(h, 1)):
            occupied[row] |= mask
    total = 0
    for x, y, w, h, quality, category, price, *_ in items:
        if price != -1:
            total += price
            continue
        if w == -1:
            occupied[y] &= ~(1 << x)
        for candidate in candidates:
            if quality != -1 and candidate.quality != QUALITY_IDS[quality]:
                continue
            if category != -1 and candidate.category != CATEGORIES[category]:
                continue
            if category == -1 and (scans >> CATEGORIES.index(candidate.category)) & 1:
                continue
            if w != -1 and (candidate.width, candidate.height) != (w, h):
                continue
            if w == -1 and not _fits(candidate, x, y, occupied):
                continue
            total += candidate.value
            break
        if w == -1:
            occupied[y] |= 1 << x
    return total


def batch_view(view):
    """A one-room, one-seat batch, with opponents in relative seat order."""
    import numpy as np

    if view["result"] is not None:
        raise ValueError("A settled room is not a decision input.")
    extras = {k: np.zeros(shape, dtype=np.int64) for k, shape in EXTRA.items()}
    dense = np.zeros(74, dtype=np.float32)
    me = view["you"]
    tools = view["tools"]
    instrument = view["phase"] == "instrument"
    extras["minimum"][...] = view["minimum"]
    dense[:7] = (view["ready"], instrument, view["round"], view["minimum"],
                 ROLE_NAMES[view["players"][me]["role"]], KITS.index(view["kit"]), view["cost"])
    dense[7:10] = -1
    for offset, key in enumerate(("lot_count", "lot_area"), 7):
        if view.get(key) is not None:
            dense[offset] = view[key]
    for j in range(4):
        index = (me + j) % 4
        player = view["players"][index]
        extras["players"][j] = ROLE_NAMES[player["role"]], player["active"]
        for history in view["history"]:
            r = history["round"] - 1
            bid = history["bids"][index] or 0
            dense[39 + r * 4 + j] = bid
            extras["bids"][r, j] = bid
            extras["tools"][r, j] = TOOL_IDS.get(history["instruments"][index], 0)

    extras["prices"].fill(-1)
    for tool in tools:
        slot = tool["slot"]
        dense[15 + slot] = instrument and tool["enabled"]
        dense[31 + slot] = tool["fee"]
        extras["used"][slot] = tool["used"]
    markers = {}
    public_masks = ({}, {})
    scans = 0
    for clue in view["clues"]:
        turn = clue["round"]
        if "public_card" in clue:
            card = clue["public_card"]
            kind, target = PUBLIC_CARDS[card - 1]
            q = QUALITY_IDS.index(target) if target else -1
            extras["public"][turn // 2] = card, q, clue["reading"]
            group = (("count", "cells", "avg").index(kind) * 6 + 1 + q) if target else 18 + card
            dense[10 + turn:12 + turn] = group, clue["reading"]
        elif "instrument" in clue and "reading" in clue:
            slot = next(t["slot"] for t in tools if t["label"] == clue["instrument"])
            dense[23 + slot] = clue["reading"]
            extras["prices"][slot] = clue["reading"]
        elif "scanned_category" in clue:
            scans |= 1 << CATEGORY_IDS[clue["scanned_category"]]
        elif "fortune" in clue:
            extras["fortune"][turn // 2] = clue["fortune"]
        elif "reading" in clue and view["players"][me]["role"] == ROLES["counter"][0]:
            dense[9] = clue["reading"]
        for target in clue["targets"]:
            key = target["key"]
            if target.get("point_marker"):
                markers[key] = target["x"], target["y"]
            if clue["scope"] == "public":
                public_masks[turn // 2][key] = sum(FIELD_BITS[f] for f in target["fields"])

    dense[10] = scans
    codes, catalog = _catalog()
    rows = []
    for tile in view["visible"]:
        key = tile["key"]
        private = sum(FIELD_BITS[f] for f in tile["private_fields"])
        public = [m.get(key, 0) for m in public_masks]
        known = private | public[0] | public[1]
        q = QUALITY_IDS.index(tile["quality"]) if "quality" in tile else -1
        category = CATEGORY_IDS.get(tile.get("category"), -1)
        price = tile.get("value", -1)
        rows.append((tile["x"], tile["y"], tile.get("w", -1), tile.get("h", -1), q, category,
                     price, codes.get(tile.get("id"), -1), known, *public, *markers.get(key, (-1, -1)), private))
        if q >= 0:
            dense[60 + q] += 1
        if "w" in tile:
            dense[66] += tile["w"] * tile["h"]
        if price >= 0:
            dense[67] += price
        if category >= 0:
            dense[68 + category] += 1
    dense[59] = len(rows)
    extras["floor"][...] = _price_floor(rows, scans, catalog)
    return {"dense": dense[None, None, :], "items": np.asarray(rows, dtype=np.int64).reshape(-1, 14),
            "owners": np.zeros(len(rows), dtype=np.int64), **{k: v[None, None] for k, v in extras.items()}}
