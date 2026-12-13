"""Room membership, readiness, and match lifecycle."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from random import Random
from secrets import token_urlsafe
from tempfile import TemporaryDirectory

from arena.store import Store, controllers
from battle.config import KIT_PRESET, ROLE_PRESET
from bots import WEB_MODES
from effects import PACKS, ROLES
from game import Seat
from native_game import Auction, draw_native


BOT_PACKS = tuple(key for key, (_, tools) in PACKS.items() if tools)
DRAW_OPTIONS = ("uniform", "preset")


def draw_loadout(selection, preset, rng):
    if selection == "preset":
        return rng.choices(tuple(preset), tuple(preset.values()))[0]
    if selection == "uniform":
        return rng.choice(tuple(key for key, weight in preset.items() if weight))
    return selection


@dataclass
class Room:
    code: str
    bot_count: int
    humans: list = field(default_factory=list)
    credentials: dict = field(default_factory=dict)
    ready: set = field(default_factory=set)
    game: Auction | None = None
    seed: int | None = None
    match: int = 0
    records_path: Path | None = None
    arena_store: Store | None = None
    records: list = field(default_factory=list, init=False)
    records_save_failed: bool = field(default=False, init=False)
    bot_modes: list = field(init=False)

    def __post_init__(self):
        self.bot_modes = list(WEB_MODES)[:self.bot_count]

    def add(self, seat):
        if self.game is not None:
            raise ValueError("房间已经开局。")
        if len(self.humans) >= 4 - self.bot_count:
            raise ValueError("房间已满。")
        token = token_urlsafe(24)
        self.credentials[token] = len(self.humans)
        self.humans.append(seat)
        return token

    def prepare(self, index, data, factory, rng):
        if self.game is not None or data.get("match") != self.match:
            raise ValueError("当前不在这一局的准备阶段。")
        ready = data.get("ready")
        if type(ready) is not bool:
            raise ValueError("无效的准备状态。")
        modes = data.get("bot_modes")
        if modes is not None:
            if not self.is_host(index):
                raise ValueError("只有房主可以配置 Bot。")
            if (not isinstance(modes, list) or len(modes) != self.bot_count
                    or any(not isinstance(mode, str) or (mode not in WEB_MODES
                           and not (self.arena_store and mode.startswith("arena:"))) for mode in modes)):
                raise ValueError("请选择有效的 Bot 策略。")
            if self.arena_store:
                self.arena_store.resolve(modes)
        if not ready:
            self.ready.discard(index)
            return
        role, kit = data.get("role"), data.get("kit")
        if (not isinstance(role, str) or not isinstance(kit, str)
                or role not in ROLES and role not in DRAW_OPTIONS
                or kit not in PACKS and kit not in DRAW_OPTIONS):
            raise ValueError("请选择有效的竞拍帮手和仪器组。")
        seat = self.humans[index]
        seat.role, seat.kit = role, kit
        if modes is not None:
            self.bot_modes = list(modes)
        self.ready.add(index)
        if len(self.ready) == 4 - self.bot_count:
            try:
                self.start(factory, rng)
            except Exception:
                self.ready.clear()
                raise

    def start(self, factory, rng):
        self.seed = rng.getrandbits(64)
        local = Random(self.seed)
        _, lot = draw_native(factory, local)
        players = [Seat(s.name, draw_loadout(s.role, ROLE_PRESET, local), draw_loadout(s.kit, KIT_PRESET, local))
                   for s in self.humans]
        players.extend(Seat(f"Bot {i + 1}", local.choice(tuple(ROLES)), bot=True)
                       for i in range(self.bot_count))
        for bot in players[len(self.humans):]:
            bot.kit = local.choice(BOT_PACKS)
        modes, specs = self.arena_store.resolve(self.bot_modes) if self.arena_store else (self.bot_modes, {})
        custom = controllers(specs, len(self.humans), Random(self.seed ^ 0xC08A3F59))
        self.game = Auction(lot, players, local, factory=factory, bot_modes=modes, controllers=custom)
        self.match += 1

    def compact(self):
        """Reindex retained seats when no active game needs their original positions."""
        retained = sorted(self.credentials.items(), key=lambda entry: entry[1])
        self.humans = [self.humans[index] for _, index in retained]
        self.ready = {current for current, (_, previous) in enumerate(retained) if previous in self.ready}
        self.credentials = {token: index for index, (token, _) in enumerate(retained)}

    def remove(self, index):
        token = next(token for token, seat in self.credentials.items() if seat == index)
        del self.credentials[token]
        if self.game is None:
            self.compact()
        else:
            self.game.leave(index)
            self.record_finished()

    def rematch(self):
        self.record_finished()
        self.compact()
        self.game = None
        self.ready.clear()

    def bid(self, index, amount):
        self.game.bid(index, amount)
        self.record_finished()

    def record_finished(self):
        game = self.game
        if game is None or game.result is None or (self.records and self.records[-1]["match"] == self.match):
            return
        self.records.append({
            "match": self.match, "seed": str(self.seed), "finished_at": datetime.now(timezone.utc).isoformat(),
            "bot_modes": list(self.bot_modes),
            "seats": [{"name": player.name, "role": player.role, "role_name": ROLES[player.role][0],
                       "bot": player.bot, "left": player.left} for player in game.players],
            "rounds": list(game.history),
            "public_clues": [{"round": clue["round"], "text": clue["text"],
                              "targets": [{key: value for key, value in target.items() if key != "key"}
                                          for target in clue["targets"]]}
                             for clue in game.players[0].clues if clue["scope"] == "public"],
            "warehouse": [{"id": p.item.code, "x": p.x, "y": p.y, "w": p.item.width, "h": p.item.height,
                           "quality": p.item.quality, "category": p.item.category, "value": p.item.value}
                          for p in game.lot],
            "result": game.result,
        })
        if self.records_path is None:
            return
        try:
            self.records_path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=self.records_path.parent) as folder:
                pending = Path(folder) / self.records_path.name
                payload = json.dumps(self.records_view(), ensure_ascii=False, indent=2)
                pending.write_text(payload + "\n", encoding="utf-8")
                pending.replace(self.records_path)
        except OSError:
            self.records_save_failed = True
            logging.exception("Room %s could not save its match archive", self.code)
        else:
            self.records_save_failed = False

    def records_view(self):
        return {"room": self.code, "completed": len(self.records), "matches": list(self.records)}

    def is_host(self, index):
        return index == min(self.credentials.values())

    def view(self, index):
        body = {"code": self.code, "host": self.is_host(index), "bot_count": self.bot_count, "match": self.match,
                "record_count": len(self.records), "records_save_failed": self.records_save_failed}
        if self.game is None:
            seat = self.humans[index]
            return {**body, "waiting": True, "you": index,
                    "roster": [{"name": player.name, "ready": i in self.ready} for i, player in enumerate(self.humans)],
                    "setup": {"role": seat.role, "kit": seat.kit, "ready": index in self.ready},
                    "bot_modes": list(self.bot_modes),
                    "required": 4 - self.bot_count}
        body.update(self.game.observation(index))
        body["kit"] = self.game.players[index].kit
        body["failed_bots"] = [self.game.players[i].name for i in self.game.custom_seats
                               if getattr(self.game.controllers[i], "failed", False)]
        if self.game.result is not None:
            body["seed"] = str(self.seed)
        return body
