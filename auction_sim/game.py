"""Four-seat sealed-bid auction with per-seat observations."""

from dataclasses import dataclass, field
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
    evidence: dict = field(default_factory=dict)
    clues: list = field(default_factory=list)
    used: set = field(default_factory=set)
    cost: int = 0
    first_samples: list = field(default_factory=list)
    seen_categories: set = field(default_factory=set)


class Auction:
    def __init__(self, warehouse, players, rng: Random, factory=None, bot_modes=None, *,
                 bid_estimators=None, bid_policies=None):
        if len(players) != 4 or not warehouse:
            raise ValueError("对局需要四个席位和一个有藏品的货仓。")
        self.lot = warehouse
        self.players = players
        self.rng = rng
        self.ids = list(range(len(warehouse)))
        self.round = 1
        self.public_knowledge = {}
        self.pending = {}
        self.instrument_turn = {}
        self.history = []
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
            snapshot = [{i: set(units) for i, units in s.evidence.items()} for s in self.players]
            for i, seat in enumerate(self.players):
                if seat.active:
                    role_clue(self, i, snapshot)
        for i, strategy in self.bot_strategies.items():
            if self.ready(i):
                observation = self.observation(i)
                slot = strategy.choose_instrument(observation, self.players[i].kit, self.rng)
                if slot is not None:
                    self.use_instrument(i, slot)
                    observation = self.observation(i)
                self.pending[i] = strategy.choose_bid(observation, MAX_BID, self.rng)

    def clue(self, text, ids=(), fields=(), *, seat=None, copied=None, instrument_label=None, scanned_category=None):
        """Record the exact anchors and attributes each recipient learned."""
        if copied is None:
            fields = (fields,) if isinstance(fields, str) else fields
            units = clue_units(fields)
            copied = [(i, unit) for i in ids for unit in units]
        targets = []
        recipients = self.players if seat is None else [self.players[seat]]
        updates = {}
        for i, unit in copied:
            updates.setdefault(i, set()).update(FULL if "identity" in unit else unit)
            for recipient in recipients:
                recipient.evidence.setdefault(i, set()).add(unit)
        for i, fields in updates.items():
            placed = self.lot[i]
            targets.append({"x": placed.x, "y": placed.y, "fields": sorted(fields)})
            for recipient in recipients:
                recipient.knowledge.setdefault(i, set()).update(fields)
            if seat is None:
                self.public_knowledge.setdefault(i, set()).update(fields)
        # Private ids are consecutive per recipient, so gaps do not reveal other seats' clue counts.
        for recipient in recipients:
            clue = {"id": len(recipient.clues) + 1, "round": self.round, "text": text,
                    "scope": "public" if seat is None else "private", "targets": targets}
            if instrument_label is not None:
                clue["instrument"] = instrument_label
            if scanned_category is not None:
                clue["scanned_category"] = scanned_category
            recipient.clues.append(clue)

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

    def observation(self, index):
        seat = self.players[index]
        board = []
        for i, placed in enumerate(self.lot):
            fields = FULL if self.result is not None else seat.knowledge.get(i)
            if not fields:
                continue
            item = placed.item
            pub = self.public_knowledge.get(i, set())
            info = {"x": placed.x, "y": placed.y,
                    "public_fields": sorted(pub), "private_fields": sorted(seat.knowledge.get(i, set()) - pub)}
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
