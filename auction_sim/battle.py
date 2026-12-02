"""Run four-bot auctions and summarize each seat's observed results."""

from collections import defaultdict
from dataclasses import asdict, dataclass
import logging
from math import isclose
from random import Random
from secrets import randbits
from threading import Event, Lock
from time import perf_counter

from bot_strategy import BOT_MODES
from effects import PACKS, ROLES
from game import Auction, Seat


ROLE_PRESET = {
    "survey": 10, "followup": 15, "spectrum": 10, "counter": 5,
    "category": 20, "random": 20, "observer": 20,
}
KIT_PRESET = {
    "supreme": 20, "super": 20, "appraisal": 10, "general": 20, "advanced": 6,
    "antique": 4, "gem": 4, "tech": 4, "food": 4, "household": 4, "anomaly": 4, "none": 0,
}


@dataclass(frozen=True)
class Distribution:
    choices: tuple
    weights: tuple

    def draw(self, rng):
        return rng.choices(self.choices, self.weights)[0]


def distribution(data, preset, label):
    if not isinstance(data, dict):
        raise ValueError(f"请选择{label}抽取方式。")
    mode = data.get("mode")
    if mode == "fixed":
        choice = data.get("choice")
        if not isinstance(choice, str) or choice not in preset:
            raise ValueError(f"请选择固定的{label}。")
        weights = {choice: 100}
    elif mode == "preset":
        weights = preset
    elif mode == "custom":
        weights = data.get("weights")
        if not isinstance(weights, dict) or weights.keys() - preset.keys():
            raise ValueError(f"{label}概率包含无效选项。")
        if any(type(weight) not in (int, float) or not 0 <= weight <= 100 for weight in weights.values()):
            raise ValueError(f"{label}的每项概率须在 0%–100% 之间。")
        if not isclose(sum(weights.values()), 100, rel_tol=0, abs_tol=1e-7):
            raise ValueError(f"{label}的自定义概率总和须为 100%。")
    else:
        raise ValueError(f"请选择有效的{label}抽取方式。")
    return Distribution(tuple(preset), tuple(weights.get(key, 0) for key in preset))


@dataclass(frozen=True)
class BotConfig:
    strategy: str
    role: Distribution
    kit: Distribution


@dataclass(frozen=True)
class BattleConfig:
    matches: int
    seed: int
    bots: tuple

    @classmethod
    def parse(cls, data):
        matches = data.get("matches")
        if type(matches) is not int or not 1 <= matches <= 2**53 - 1:
            raise ValueError("对局数须为正整数。")
        seed = data.get("seed")
        if seed is None:
            seed = randbits(32)
        if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
            raise ValueError("随机种子须为 0 至 4,294,967,295 的整数。")
        bots = data.get("bots")
        if not isinstance(bots, list) or len(bots) != 4:
            raise ValueError("请配置四个 Bot。")
        configs = []
        for index, bot in enumerate(bots, start=1):
            strategy = bot.get("strategy") if isinstance(bot, dict) else None
            if not isinstance(strategy, str) or strategy not in BOT_MODES:
                raise ValueError(f"请选择 Bot {index} 的有效策略。")
            configs.append(BotConfig(
                strategy,
                distribution(bot.get("role"), ROLE_PRESET, f"Bot {index} 的角色"),
                distribution(bot.get("kit"), KIT_PRESET, f"Bot {index} 的仪器组"),
            ))
        return cls(matches, seed, tuple(configs))


@dataclass
class Totals:
    games: int = 0
    wins: int = 0
    net: int = 0
    profitable: int = 0
    fees: int = 0

    def record(self, won, net, fees):
        self.games += 1
        self.wins += won
        self.net += net
        self.profitable += net > 0
        self.fees += fees


class BotStats:
    def __init__(self):
        self.overall = Totals()
        self.by_role = defaultdict(Totals)
        self.by_kit = defaultdict(Totals)
        self.by_combo = defaultdict(Totals)

    def record(self, seat, won, net):
        for group in (self.overall, self.by_role[seat.role], self.by_kit[seat.kit],
                      self.by_combo[seat.role, seat.kit]):
            group.record(won, net, seat.cost)

    def report(self, strategy):
        return {
            "strategy": strategy,
            "overall": asdict(self.overall),
            "by_role": [{"role": role, **asdict(self.by_role[role])} for role in ROLES if role in self.by_role],
            "by_kit": [{"kit": kit, **asdict(self.by_kit[kit])} for kit in KIT_PRESET if kit in self.by_kit],
            "by_combo": [{"role": role, "kit": kit, **asdict(self.by_combo[role, kit])}
                         for role in ROLES for kit in KIT_PRESET if (role, kit) in self.by_combo],
        }


def simulate_battle(factory, config, *, stopped, progress):
    seeds = Random(config.seed)
    modes = [bot.strategy for bot in config.bots]
    stats = [BotStats() for _ in modes]
    completed = sold = rounds = 0
    for _ in range(config.matches):
        if stopped():
            break
        # Keep future warehouses independent of these strategies' decisions and match lengths.
        auction_rng = Random(seeds.getrandbits(64))
        loadout_rng = Random(seeds.getrandbits(64))
        _, lot = factory.draw(auction_rng)
        seats = [Seat(f"Bot {i}", bot.role.draw(loadout_rng), bot.kit.draw(loadout_rng), bot=True)
                 for i, bot in enumerate(config.bots, start=1)]
        auction = Auction(lot, seats, auction_rng, factory=factory, bot_modes=modes)
        auction.advance()
        result = auction.result
        sold += result["winner"] is not None
        rounds += len(auction.history)
        for index, seat in enumerate(seats):
            stats[index].record(seat, result["winner"] == index, result["net"][index])
        completed += 1
        progress(completed)
    return {
        "completed": completed, "sold": sold, "rounds": rounds,
        "bots": [bot.report(mode) for bot, mode in zip(stats, modes)],
    }


class BattleJob:
    def __init__(self, config):
        self.config = config
        self.stop = Event()
        self.lock = Lock()
        self.status = "running"
        self.completed = 0
        self.report = None
        self.engine = None
        self.started = None
        self.elapsed = None

    def update_progress(self, completed):
        with self.lock:
            self.completed = completed

    def run(self, factory):
        callbacks = {"stopped": self.stop.is_set, "progress": self.update_progress}
        try:
            from battle_native import NativeBattle, NativeUnavailable

            try:
                native = NativeBattle(factory, self.config)
            except NativeUnavailable as error:
                logging.warning("Python batch engine: %s", error)
                native = None
            with self.lock:
                self.engine = "native" if native else "python"
                self.started = perf_counter()
            report = native.run(**callbacks) if native else simulate_battle(factory, self.config, **callbacks)
        except Exception:
            logging.exception("Bot battle failed")
            with self.lock:
                self.elapsed = perf_counter() - self.started if self.started is not None else None
                self.status = "failed"
            return
        with self.lock:
            self.elapsed = perf_counter() - self.started
            self.report = report
            self.status = "complete" if self.completed == self.config.matches else "cancelled"

    def view(self):
        with self.lock:
            elapsed = self.elapsed
            if elapsed is None and self.started is not None:
                elapsed = perf_counter() - self.started
            return {"status": self.status, "matches": self.config.matches, "seed": self.config.seed,
                    "completed": self.completed, "report": self.report, "engine": self.engine, "elapsed": elapsed}
