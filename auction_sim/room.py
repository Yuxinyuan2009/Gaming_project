"""Room membership, readiness, and match lifecycle."""

from dataclasses import dataclass, field
from random import Random
from secrets import token_urlsafe

from bots import BOT_MODES, default_bot_modes
from effects import PACKS, ROLES
from game import Auction, Seat


BOT_PACKS = tuple(key for key, (_, tools) in PACKS.items() if tools)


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
    bot_modes: list = field(init=False)

    def __post_init__(self):
        self.bot_modes = default_bot_modes(self.bot_count)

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
                    or any(not isinstance(mode, str) or mode not in BOT_MODES for mode in modes)):
                raise ValueError("请选择有效的 Bot 策略。")
        if not ready:
            self.ready.discard(index)
            return
        role, kit = data.get("role"), data.get("kit")
        if not isinstance(role, str) or not isinstance(kit, str) or role not in ROLES or kit not in PACKS:
            raise ValueError("请选择有效的竞拍帮手和仪器组。")
        seat = self.humans[index]
        seat.role, seat.kit = role, kit
        if modes is not None:
            self.bot_modes = list(modes)
        self.ready.add(index)
        if len(self.ready) == 4 - self.bot_count:
            self.start(factory, rng)

    def start(self, factory, rng):
        self.seed = rng.getrandbits(64)
        local = Random(self.seed)
        _, lot = factory.draw(local)
        players = [Seat(s.name, s.role, s.kit) for s in self.humans]
        players.extend(Seat(f"Bot {i + 1}", local.choice(tuple(ROLES)), bot=True)
                       for i in range(self.bot_count))
        for bot in players[len(self.humans):]:
            bot.kit = local.choice(BOT_PACKS)
        self.game = Auction(lot, players, local, factory=factory, bot_modes=self.bot_modes)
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

    def rematch(self):
        self.compact()
        self.game = None
        self.ready.clear()

    def is_host(self, index):
        return index == min(self.credentials.values())

    def view(self, index):
        body = {"code": self.code, "host": self.is_host(index), "bot_count": self.bot_count, "match": self.match}
        if self.game is None:
            seat = self.humans[index]
            return {**body, "waiting": True, "you": index,
                    "roster": [{"name": player.name, "ready": i in self.ready} for i, player in enumerate(self.humans)],
                    "setup": {"role": seat.role, "kit": seat.kit, "ready": index in self.ready},
                    "bot_modes": list(self.bot_modes),
                    "required": 4 - self.bot_count}
        body.update(self.game.observation(index))
        if self.game.result is not None:
            body["seed"] = str(self.seed)
        return body
