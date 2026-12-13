"""Four-seat sealed-bid auction with per-seat observations."""

from dataclasses import dataclass, field
from operator import itemgetter
from random import Random

from bots import BOT_MODES, LEARNED_VERSIONS, default_bot_modes
from bots.bid_policy import safe_bid_policy
from bots.fixed_bid import FixedBidStrategy
from bots.learned import safe_estimator
from bots.valuation import BotStrategy
from effects import CATEGORY, FULL, PACKS, ROLES, clue_units, instrument, instrument_info, public_clue, role_clue
from warehouse import WarehouseFactory

ENTRY_FEE = 20_000
MAX_BID = 1_000_000_000
RATIOS = ((2, 1), (8, 5), (13, 10), (11, 10))


@dataclass
class Seat:
    name: str
    role: str
    kit: str = "none"
    bot: bool = False
    active: bool = True
    left: bool = False
    knowledge: dict = field(default_factory=dict)
    tile_keys: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    clues: list = field(default_factory=list)
    used: set = field(default_factory=set)
    cost: int = 0
    first_samples: list = field(default_factory=list)
    seen_categories: set = field(default_factory=set)
    lot_count: int | None = None
    lot_area: int | None = None
    bot_tiles: dict = field(default_factory=dict)
    changed_tiles: set = field(default_factory=set)
    bot_visible: tuple = ()
    bot_facts: tuple | None = None


class Auction:
    def __init__(self, warehouse, players, rng: Random, factory=None, bot_modes=None, *,
                 bid_estimators=None, bid_policies=None, record_clues=True):
        if len(players) != 4 or not warehouse:
            raise ValueError("对局需要四个席位和一个有藏品的货仓。")
        self.lot = warehouse
        self.players = players
        self.rng = rng
        self.record_clues = record_clues
        self.track_evidence = record_clues or any(seat.role == "observer" for seat in players)
        self.ids = list(range(len(warehouse)))
        self.round = 1
        self.public_knowledge = {}
        self.marker_cells = {}
        self.marker_rng = None
        self.pending = {}
        self.instrument_turn = {}
        self.history = []
        self.recent_bot_bids = ()
        self.result = None
        bot_seats = [i for i, seat in enumerate(players) if seat.bot]
        modes = default_bot_modes(len(bot_seats)) if bot_modes is None else bot_modes
        if len(modes) != len(bot_seats) or any(mode not in BOT_MODES for mode in modes):
            raise ValueError("Bot 策略与席位不匹配。")
        valuing_modes = ("estimate", *LEARNED_VERSIONS)
        if any(mode in valuing_modes for mode in modes) and factory is None:
            factory = WarehouseFactory()
        bid_estimators = {} if bid_estimators is None else dict(bid_estimators)
        bid_policies = {} if bid_policies is None else dict(bid_policies)
        learned = [(index, mode) for index, mode in zip(bot_seats, modes) if mode in LEARNED_VERSIONS]
        for index, mode in learned:
            version = LEARNED_VERSIONS[mode]
            predict = bid_estimators.get(index)
            if predict is None:
                predict = safe_estimator(version.value)
                bid_estimators[index] = predict
            if predict is not None and version.bid:
                bid_policies.setdefault(index, safe_bid_policy(version.bid, version.value))
        self.bot_strategies = {
            index: BotStrategy(factory, bid_estimator=bid_estimators.get(index), bid_policy=bid_policies.get(index))
            if mode in valuing_modes else FixedBidStrategy(offset)
            for offset, (index, mode) in enumerate(zip(bot_seats, modes))
        }
        self.open_round()

    def open_round(self):
        if self.round in (1, 3):
            public_clue(self)
        if self.round <= 5:
            snapshot = ()
            if self.round > 1 and any(s.active and s.role == "observer" for s in self.players):
                snapshot = [{i: units.copy() for i, units in s.evidence.items()} for s in self.players]
            for i, seat in enumerate(self.players):
                if seat.active:
                    role_clue(self, i, snapshot)
        for i, strategy in self.bot_strategies.items():
            if self.ready(i):
                values_items = isinstance(strategy, BotStrategy)
                observation = self.bot_observation(i, values_items)
                if values_items:
                    baseline = strategy.estimate(observation)
                    slot = strategy.choose_instrument(observation, self.players[i].kit, self.rng, baseline=baseline)
                else:
                    slot = strategy.choose_instrument(observation, self.players[i].kit, self.rng)
                if slot is not None:
                    self.use_instrument(i, slot)
                    if values_items:
                        updated = self.bot_observation(i, True)
                        if (updated["visible"] is not observation["visible"]
                                or updated.get("lot_count") != observation.get("lot_count")
                                or updated.get("lot_area") != observation.get("lot_area")):
                            baseline = strategy.estimate(updated)
                        observation = updated
                self.pending[i] = (strategy.choose_bid(observation, MAX_BID, self.rng, baseline=baseline)
                                   if values_items else strategy.choose_bid(observation, MAX_BID, self.rng))

    def clue(self, text, ids=(), fields=(), *, seat=None, copied=None, instrument_label=None, scanned_category=None,
             lot_count=None, lot_area=None):
        """Record the exact anchors and attributes each recipient learned."""
        if copied is None:
            fields = (fields,) if isinstance(fields, str) else tuple(fields)
            units = clue_units(fields)
            revealed = FULL if ("full" in fields or "identity" in fields) else frozenset(fields)
            updates = ((i, revealed, units) for i in dict.fromkeys(ids)) if units else ()
        else:
            grouped = {}
            for i, unit in copied:
                grouped.setdefault(i, []).append(unit)
            updates = ((i, frozenset(field for unit in units for field in (FULL if "identity" in unit else unit)),
                        units) for i, units in grouped.items())
        targets = {} if self.record_clues else None
        recipients = self.players if seat is None else [self.players[seat]]
        for i, fields, units in updates:
            if targets is not None:
                targets[i] = {**self.clue_position(i, fields), "fields": sorted(fields)}
            elif "shape" not in fields and ("quality" in fields or "value" in fields):
                self.marker_cell(i)
            for recipient in recipients:
                if self.track_evidence:
                    recipient.evidence.setdefault(i, set()).update(units)
                if targets is not None:
                    recipient.tile_keys.setdefault(i, len(recipient.tile_keys))
                known = recipient.knowledge.setdefault(i, set())
                if recipient.bot and not fields <= known:
                    recipient.changed_tiles.add(i)
                known.update(fields)
            if seat is None:
                self.public_knowledge.setdefault(i, set()).update(fields)
        # Private ids are consecutive per recipient, so gaps do not reveal other seats' clue counts.
        for recipient in recipients:
            if lot_count is not None:
                recipient.lot_count = lot_count
            if lot_area is not None:
                recipient.lot_area = lot_area
            if targets is None:
                continue
            clue = {"id": len(recipient.clues) + 1, "round": self.round, "text": text,
                    "scope": "public" if seat is None else "private",
                    "targets": [{**target, "key": recipient.tile_keys[i]} for i, target in targets.items()]}
            if instrument_label is not None:
                clue["instrument"] = instrument_label
            if scanned_category is not None:
                clue["scanned_category"] = scanned_category
            recipient.clues.append(clue)

    def clue_position(self, index, fields):
        placed = self.lot[index]
        if "shape" in fields or ("quality" not in fields and "value" not in fields):
            return {"x": placed.x, "y": placed.y}
        x, y = self.marker_cell(index)
        return {"x": x, "y": y, "point_marker": True}

    def marker_cell(self, index):
        if index not in self.marker_cells:
            if self.marker_rng is None:
                # Keep marker draws independent of later gameplay draws and reproducible by seed.
                self.marker_rng = Random(hash(self.rng.getstate()[1]) ^ 0xA76C26D4)
            placed = self.lot[index]
            item = placed.item
            offset = self.marker_rng.randrange(item.area)
            self.marker_cells[index] = (placed.x + offset % item.width, placed.y + offset // item.width)
        return self.marker_cells[index]

    def ready(self, index):
        return self.result is None and self.players[index].active and index not in self.pending

    def minimum(self, index):
        return self.history[-1]["bids"][index] if self.round == 6 else 1

    def use_instrument(self, index, slot):
        seat = self.players[index]
        _, tools = PACKS[seat.kit]
        if not self.ready(index) or index in self.instrument_turn or self.round == 6:
            raise ValueError("当前不能使用仪器。")
        if type(slot) is not int or not 0 <= slot < len(tools) or slot in seat.used:
            raise ValueError("该仪器不可用。")
        self.instrument_turn[index] = instrument(self, index, slot)

    def leave(self, index):
        seat = self.players[index]
        seat.left = True
        if self.result is None and seat.active:
            self.pending[index] = 0
            self.advance()
        seat.active = False

    def bid(self, index, amount):
        if not self.ready(index):
            raise ValueError("当前不能报价。")
        minimum = self.minimum(index)
        if type(amount) is not int or not 0 <= amount <= MAX_BID or 0 < amount < minimum:
            raise ValueError(f"报价为 0（弃权）或 {minimum:,} 至 {MAX_BID:,} 的整数。")
        self.pending[index] = amount
        self.advance()

    def advance(self):
        while self.result is None and all(not s.active or i in self.pending for i, s in enumerate(self.players)):
            bids = [self.pending.get(i) for i in range(4)]
            self.history.append({"round": self.round, "bids": bids,
                                 "instruments": [self.instrument_turn.get(i) for i in range(4)]})
            self.recent_bot_bids = (*self.recent_bot_bids[-2:], {"bids": tuple(bids)})
            positive = sorted((b for b in bids if b), reverse=True)
            if not positive:
                self.settle(None, 0)
                return
            highest = positive[0]
            second = positive[1] if len(positive) > 1 else 0
            n, d = RATIOS[self.round - 1] if self.round <= 4 else (1, 1)
            if highest * d > second * n:
                self.settle(bids.index(highest), highest)
                return
            if self.round == 6:
                self.settle(None, 0)
                return
            for i, seat in enumerate(self.players):
                seat.active = not seat.left and bool(bids[i]) and (self.round != 5 or bids[i] == highest)
            self.round += 1
            self.pending.clear()
            self.instrument_turn.clear()
            self.open_round()

    def settle(self, winner, price):
        value = sum(p.item.value for p in self.lot)
        bonus = max(0, price - value) // 10 if winner is not None else 0
        self.result = {
            "winner": winner, "price": price, "value": value,
            "area": sum(p.item.area for p in self.lot), "count": len(self.lot),
            "net": [(value - price if i == winner else bonus) - ENTRY_FEE - s.cost
                    for i, s in enumerate(self.players)],
        }

    def bot_observation(self, index, values_items):
        """Return just the revealed data used for instrument and bid decisions."""
        seat = self.players[index]
        ready = self.ready(index)
        slots = (tuple(i for i, _ in enumerate(PACKS[seat.kit][1]) if i not in seat.used)
                 if ready and self.round <= 5 and index not in self.instrument_turn else ())
        observation = {"round": self.round, "ready": ready, "minimum": self.minimum(index) if ready else 1,
                       "tool_slots": slots}
        if not values_items:
            return observation
        if seat.changed_tiles:
            strategy = self.bot_strategies.get(index)
            measure = strategy.measure_clue if isinstance(strategy, BotStrategy) else None
            for i in seat.changed_tiles:
                fields = seat.knowledge[i]
                position = self.clue_position(i, fields)
                order = position["y"], position["x"]
                tile = self.item_fields(self.lot[i].item, fields)
                seat.bot_tiles[i] = order, tile, measure(tile) if measure else None
            seat.changed_tiles.clear()
            tiles = sorted(seat.bot_tiles.values(), key=itemgetter(0))
            seat.bot_visible = tuple(entry[1] for entry in tiles)
            if measure:
                seat.bot_facts = strategy.summarize_clues(entry[2] for entry in tiles)
        observation.update(you=index, visible=seat.bot_visible, lot_count=seat.lot_count, lot_area=seat.lot_area,
                           history=self.recent_bot_bids, facts=seat.bot_facts)
        return observation

    @staticmethod
    def item_fields(item, fields):
        info = {}
        if "shape" in fields:
            info.update(w=item.width, h=item.height)
        if "quality" in fields:
            info["quality"] = item.quality
        if "value" in fields:
            info["value"] = item.value
        if "category" in fields:
            info["category"] = CATEGORY[item.category]
        if "identity" in fields:
            info["id"] = item.code
        return info

    def observation(self, index):
        seat = self.players[index]
        board = []
        for i, placed in enumerate(self.lot):
            fields = FULL if self.result is not None else seat.knowledge.get(i)
            if not fields:
                continue
            item = placed.item
            pub = self.public_knowledge.get(i, set())
            if i not in seat.tile_keys:
                seat.tile_keys[i] = len(seat.tile_keys)
            info = {**self.clue_position(i, fields), "key": seat.tile_keys[i],
                    "public_fields": sorted(pub), "private_fields": sorted(seat.knowledge.get(i, set()) - pub)}
            info.update(self.item_fields(item, fields))
            board.append(info)
        board.sort(key=lambda info: (info["y"], info["x"]))
        ready = self.ready(index)
        _, tools = PACKS[seat.kit]
        return {
            "round": self.round, "you": index, "ready": ready, "minimum": self.minimum(index) if ready else 1,
            "players": [{"name": s.name, "role": ROLES[s.role][0], "bot": s.bot, "active": s.active,
                         "skill": ROLES[s.role][1], "detail": ROLES[s.role][2],
                         "left": s.left, "locked": i in self.pending} for i, s in enumerate(self.players)],
            "visible": board, "clues": list(seat.clues),
            "history": list(self.history), "result": self.result, "cost": seat.cost,
            "tools": [{"slot": i, **instrument_info(t), "used": i in seat.used,
                       "enabled": ready and self.round <= 5 and index not in self.instrument_turn and i not in seat.used}
                      for i, t in enumerate(tools)],
        }
