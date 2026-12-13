"""Run the shared C++ rules with the Python room protocol and Bot controllers."""

from functools import lru_cache
from pathlib import Path
import sys
from weakref import ref

from bots.valuation import BotStrategy, VisibleFacts
from effects import CATEGORY, FIELDS, PACKS, PUBLIC_CARDS, QUALITY
from game import MAX_BID, Auction as ReferenceAuction
from warehouse import Placed, WarehouseFactory

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@lru_cache(maxsize=8)
def native_rules(factory):
    from auction_engine import native, settings
    return native().Rules(settings(factory)), {item: i for i, item in enumerate(factory.items)}


def draw_native(factory, rng):
    rules, _ = native_rules(factory)
    threshold, positions = rules.draw(rng)
    return threshold, tuple(Placed(factory.items[i], x, y) for i, x, y in positions)


CATEGORIES = tuple(sorted(CATEGORY))
QUALITIES = tuple(QUALITY)
FIELD_MASKS = ("quality", "shape", "value", "category", "identity")
EVIDENCE = (("category",), ("category", "quality"), ("category", "shape"),
            ("identity",), ("quality",), ("shape",), ("value",))


def display_reading(reading):
    return "无样本" if reading == -1 else f"{reading:,}"


@lru_cache(maxsize=8)
def load_clue_prior(factory):
    rules, _ = native_rules(factory)
    strategy = BotStrategy(factory)
    table = [
        [strategy.measure_clue(ReferenceAuction.item_fields(item, fields))[0:2] for fields in MASK_FIELDS]
        for item in factory.items
    ]
    rules.set_prior(table)
    return rules


MASK_FIELDS = tuple(tuple(field for bit, field in enumerate(FIELD_MASKS) if mask & (1 << bit))
                    for mask in range(32))


class Auction(ReferenceAuction):
    def __init__(self, warehouse, players, rng, factory=None, bot_modes=None, *, compact=None, **kwargs):
        from auction_engine import native
        factory = WarehouseFactory() if factory is None else factory
        rules, ids = native_rules(factory)
        if compact is None:
            compact = not kwargs.get("record_clues", True) and not any(
                kwargs.get(key) for key in ("controllers", "bid_estimators", "bid_policies"))
        if compact and kwargs.get("record_clues", True):
            raise ValueError("Compact Bot observations require record_clues=False.")
        if compact and (kwargs.get("bid_estimators") or kwargs.get("bid_policies")):
            raise ValueError("Custom estimators and bid policies require full Bot observations.")
        self.compact = compact
        self.valuation_cache = [(-1, None, 0)] * 4
        if compact:
            rules = load_clue_prior(factory)
        from battle.config import KIT_PRESET, ROLE_PRESET
        roles, kits = tuple(ROLE_PRESET), tuple(KIT_PRESET)
        loadout = [(roles.index(seat.role), kits.index(seat.kit)) for seat in players]
        target = ref(self)

        def clue(*event):
            target().present_clue(*event)

        self.engine = native().RoomGame(rules, rng, [ids[p.item] for p in warehouse], loadout, None if compact else clue)
        super().__init__(warehouse, players, rng, factory, bot_modes, **kwargs)

    def open_round(self):
        self.track_evidence = False  # Native rules own the observer evidence.
        self.engine.open_round()
        for index, controller in self.controllers.items():
            if not self.ready(index):
                continue
            if self.compact and index not in self.custom_seats:
                self.play_controller_turn(index, controller)
            else:
                if self.round <= 5:
                    self.decide(index, "instrument")
                self.decide(index, "bid")

    def play_controller_turn(self, index, controller):
        """Dispatch both decisions for an in-process built-in strategy."""
        strategy, rng = controller.strategy, controller.rng
        view = self.bot_observation(index, controller.values_items)
        kit = self.players[index].kit
        kwargs = {}
        if controller.values_items:
            kwargs["baseline"] = strategy.estimate(view)
        if self.round <= 5:
            slot = strategy.choose_instrument(view, kit, rng, **kwargs)
            if slot is not None:
                self.use_instrument(index, slot)
                if controller.values_items:
                    updated = self.bot_observation(index, True)
                    if (view["facts"] is not updated["facts"] or view["lot_count"] != updated["lot_count"]
                            or view["lot_area"] != updated["lot_area"]):
                        kwargs["baseline"] = strategy.estimate(updated)
                    view = updated
        amount = strategy.choose_bid(view, MAX_BID, rng, **kwargs)
        if not self.legal_bid(index, amount):
            raise ValueError("竞价阶段需要合法报价或弃权。")
        self.pending[index] = amount

    def present_clue(self, source, index, code, mask, ids, reading):
        fields = MASK_FIELDS[mask]
        if not self.record_clues and source != 2:
            # Batch controllers read revealed fields and warehouse totals, without clue text.
            totals = {}
            if source == 0:
                kind, target = PUBLIC_CARDS[code - 1]
                if target is None and kind == "count":
                    totals["lot_count"] = reading
                if target is None and kind == "cells":
                    totals["lot_area"] = reading
            if source == 1 and (self.players[index].role == "spectrum"
                                or self.players[index].role == "random" and not mask):
                totals["lot_count"] = reading
            if fields or totals:
                self.clue("", ids, fields, seat=None if source == 0 else index, **totals)
            return
        if source == 0:
            self.present_public(code, ids, fields, reading)
            return
        if source == 2:
            copied = [(item, EVIDENCE[(reading >> (3 * i)) & 7]) for i, item in enumerate(ids)]
            self.clue(f"场外来电 · 获得 {len(ids)} 件藏品的情报。", seat=index, copied=copied)
            return
        if source == 3:
            label, kind, n, _, _ = PACKS[self.players[index].kit][1][code]
            text = (f"揭示 {len(ids)} 件藏品的{FIELDS.get(kind, '完整资料')}。"
                    if n else f"{display_reading(reading)}。")
            self.clue(f"{label} · {text}", ids, fields, seat=index, instrument_label=label,
                      reading=None if n else reading)
            return
        self.present_role(index, code, ids, fields, reading)

    def present_public(self, code, ids, fields, reading):
        # C++ passes the one-based card index into effects.PUBLIC_CARDS.
        kind, target = PUBLIC_CARDS[code - 1]
        scope = "全仓" if target is None else QUALITY[target] + "品"
        label = {"count": "件数", "cells": "占格", "avg": "均价"}[kind]
        self.clue(f"{scope}{label} {display_reading(reading)}。", public_card=code, reading=reading,
                  lot_count=reading if target is None and kind == "count" else None,
                  lot_area=reading if target is None and kind == "cells" else None)

    def present_role(self, index, code, ids, fields, reading):
        role = self.players[index].role
        extra = {}
        if role == "survey":
            label = "品质和轮廓" if self.round == 1 else "品质"
            text = f"抽牌！ · 揭示 {len(ids)} 件藏品的{label}。"
        elif role == "followup":
            text = (f"下午茶 · 记录 {len(ids)} 件藏品的轮廓。" if self.round == 1
                    else "下午茶 · 鉴定首轮记录的藏品。")
        elif role == "spectrum":
            text = "上膛 · 揭示全仓藏品的品质。"
            extra["lot_count"] = reading
        elif role == "counter":
            text = f"千眼其一 · 紫、金、红品合计 {reading} 件。"
            extra["reading"] = reading
        elif role == "category":
            if self.round == 5:
                text = "时间长河 · 补齐已知品质的藏品轮廓。"
            else:
                label = CATEGORY[CATEGORIES[code]]
                text = f"时间长河 · 揭示 {len(ids)} 件{label}类藏品的轮廓。"
                extra["scanned_category"] = label
        elif role == "random":
            labels = ("", "轮廓", "完整信息", "品质", "轮廓", "价值")
            extra["fortune"] = code + 1
            if code == 0:
                detail = f"全仓共 {reading} 件藏品。"
                extra["lot_count"] = reading
            elif code == 5:
                detail = f"最高品质藏品中随机一件的价值为 {reading:,}。"
            else:
                detail = f"揭示 {len(ids)} 件藏品的{labels[code]}。"
            text = f"命运的启言 {code + 1} · {detail}"
        else:
            text = f"神秘来电 · 揭示 {len(ids)} 件未知藏品的轮廓。"
        self.clue(text, ids, fields, seat=index, **extra)

    def bot_observation(self, index, values_items):
        if not self.compact or not values_items:
            return super().bot_observation(index, values_items)
        seat = self.players[index]
        ready = self.ready(index)
        slots = (tuple(i for i, _ in enumerate(PACKS[seat.kit][1]) if i not in seat.used)
                 if ready and self.round <= 5 and index not in self.instrument_turn else ())
        previous, facts, visible = self.valuation_cache[index]
        version, count, area, updates, size = self.engine.valuation(index, previous)
        if updates is not None:
            facts, visible = VisibleFacts(*updates), size
            self.valuation_cache[index] = version, facts, visible
        return {"round": self.round, "ready": ready, "minimum": self.minimum(index) if ready and self.round == 6 else 1,
                "tool_slots": slots,
                "you": index, "visible_count": visible, "lot_count": None if count < 0 else count,
                "lot_area": None if area < 0 else area, "history": self.recent_bot_bids, "facts": facts}

    def legal_bid(self, index, amount):
        # Bound Python integers before converting to the native int64 interface.
        return type(amount) is int and 0 <= amount <= 2**63 - 1 and self.engine.legal_bid(index, amount)

    def minimum(self, index):
        return self.engine.minimum(index)

    def use_instrument(self, index, slot):
        seat = self.players[index]
        _, tools = PACKS[seat.kit]
        if not self.ready(index) or index in self.instrument_turn or self.round == 6:
            raise ValueError("当前不能使用仪器。")
        if type(slot) is not int or not 0 <= slot < len(tools) or slot in seat.used:
            raise ValueError("该仪器不可用。")
        self.engine.instrument(index, slot)
        label, *_, fee = tools[slot]
        seat.used.add(slot)
        seat.cost += fee
        self.instrument_turn[index] = label

    def leave(self, index):
        self.engine.leave(index)
        super().leave(index)

    def advance(self):
        while self.result is None and all(not s.active or i in self.pending for i, s in enumerate(self.players)):
            bids = [self.pending.get(i) for i in range(4)]
            self.history.append({"round": self.round, "bids": bids,
                                 "instruments": [self.instrument_turn.get(i) for i in range(4)]})
            self.recent_bot_bids = (*self.recent_bot_bids[-2:], {"bids": tuple(bids)})
            next_round, active, *result = self.engine.resolve([bid or 0 for bid in bids])
            if result:
                winner, price, value, area, net = result
                self.result = {"winner": None if winner == -1 else winner, "price": price,
                               "value": value, "area": area, "count": len(self.lot), "net": net}
                return
            for seat, playing in zip(self.players, active):
                seat.active = playing
            self.round = next_round
            self.pending.clear()
            self.instrument_turn.clear()
            self.open_round()
