"""Build and call the native batch engine. The Python auction remains the reference."""

from concurrent.futures import ThreadPoolExecutor
import ctypes as c
from functools import lru_cache
from hashlib import sha256
from itertools import accumulate, chain
import os
from pathlib import Path
from platform import machine
from random import Random
from shutil import which
import subprocess
import sys
from tempfile import TemporaryDirectory

from bots.fixed_bid import FixedBidStrategy
from bots.valuation import BotStrategy
from effects import CATEGORY, QUALITY, PACKS, ROLES
from game import ENTRY_FEE, MAX_BID, RATIOS
from warehouse import HEIGHT, WIDTH


from .config import KIT_PRESET, ROLE_PRESET
from .stats import BotStats, Totals


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "battle_native.cpp"
HEADER = HERE / "battle_rng.h"
ROLES_ORDER = ("survey", "followup", "spectrum", "counter", "category", "random", "observer")
CATEGORIES_ORDER = ("anomaly", "antique", "food", "gem", "household", "tech")
QUALITIES_ORDER = ("white", "green", "blue", "purple", "gold", "red")
MODES = ("estimate", "fixed")
MAX_TOOLS = 8
SEATS = 4
STAT_COLUMNS = 5
BLOCK_SIZE = 4096
FIELDS = {"quality": 1, "shape": 2, "value": 4, "category": 8, "identity": 16, "full": 31}
MASK_COUNT = FIELDS["full"] + 1
BUCKETS = SEATS * len(ROLE_PRESET) * len(KIT_PRESET)


class NativeUnavailable(RuntimeError):
    pass


class Item(c.Structure):
    _fields_ = [(field, c.c_int32) for field in ("quality", "category", "width", "height", "value")]


class Tool(c.Structure):
    _fields_ = [(field, c.c_int32) for field in ("fields", "count", "target", "filter", "fee")]


class Settings(c.Structure):
    _fields_ = [
        ("items", c.POINTER(Item)),
        ("item_cdf", c.POINTER(c.c_double)),
        ("priors", c.POINTER(c.c_double)),
        ("thresholds", c.POINTER(c.c_int32)),
        ("threshold_cdf", c.POINTER(c.c_double)),
        ("tools", c.POINTER(Tool)),
        ("tool_counts", c.POINTER(c.c_int32)),
        ("roles", c.POINTER(c.c_double)),
        ("kits", c.POINTER(c.c_double)),
        ("strategies", c.POINTER(c.c_int32)),
        ("ratios", c.POINTER(c.c_int32)),
        ("fixed_bids", c.POINTER(c.c_int32)),
        *[(field, c.c_int32) for field in ("item_count", "threshold_count", "shuffle", "entry_fee", "max_bid")],
        *[(field, c.c_double) for field in ("mean_value", "mean_count", "value_per_cell")],
    ]


class Report(c.Structure):
    _fields_ = [("sold", c.c_int64), ("rounds", c.c_int64), ("buckets", c.c_int64 * (BUCKETS * STAT_COLUMNS))]


def array(ctype, values):
    values = tuple(values)
    return (ctype * len(values))(*values)


@lru_cache(maxsize=1)
def library():
    flags = ["-std=c++20", "-O3", "-DNDEBUG", "-ffp-contract=off", "-shared"]
    if os.name == "nt":
        flags += ["-static-libgcc", "-static-libstdc++"]
    else:
        flags += ["-fPIC"]
    identity = f"{sys.platform}:{machine()}:{c.sizeof(c.c_void_p)}:{flags}".encode()
    version = sha256(SOURCE.read_bytes() + HEADER.read_bytes() + identity).hexdigest()[:16]
    folder = HERE.parent / "build"
    extension = ".dll" if os.name == "nt" else ".so"
    output = folder / f"battle-{version}{extension}"
    if not output.is_file():
        compiler = next((path for name in ("g++", "clang++", "c++") if (path := which(name))), None)
        if compiler is None:
            raise NativeUnavailable("未找到 C++20 编译器（g++ 或 clang++）。")
        try:
            folder.mkdir(exist_ok=True)
            with TemporaryDirectory(dir=folder) as temp:
                target = Path(temp) / output.name
                subprocess.run([compiler, *flags, str(SOURCE), "-o", str(target)], check=True, capture_output=True,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                try:
                    target.replace(output)
                except PermissionError:
                    if not output.is_file():
                        raise
        except (OSError, subprocess.CalledProcessError) as error:
            detail = (error.stderr.decode(errors="replace").strip()
                      if isinstance(error, subprocess.CalledProcessError) else str(error))
            raise NativeUnavailable(f"无法编译原生批跑引擎。{detail}") from error
    try:
        native = c.CDLL(str(output))
    except OSError as error:
        raise NativeUnavailable(f"无法加载原生批跑引擎。{error}") from error
    play = native.play_block
    play.argtypes = [c.POINTER(Settings), c.POINTER(c.c_uint64), c.c_int, c.POINTER(Report)]
    play.restype = c.c_int
    return play


def tool_spec(entry):
    _, kind, count, raw_target, fee = entry
    filter_id = 0
    if raw_target in ("all", "largest", "top"):
        target = ("all", "largest", "top").index(raw_target)
    elif raw_target in CATEGORY:
        target, filter_id = 3, CATEGORIES_ORDER.index(raw_target)
    elif raw_target in QUALITY:
        target, filter_id = 4, QUALITIES_ORDER.index(raw_target)
    elif type(raw_target) is int:
        target, filter_id = 5, raw_target
    else:
        raise NativeUnavailable("该仪器尚未接入原生批跑引擎。")
    if count and kind not in FIELDS:
        raise NativeUnavailable("该仪器效果尚未接入原生批跑引擎。")
    return Tool(FIELDS.get(kind, 0), count, target, filter_id, fee)


def priors(factory):
    for item in factory.items:
        for mask in range(MASK_COUNT):
            if mask & FIELDS["identity"]:
                yield item.value
                yield item.area
                continue
            value, area = BotStrategy.clue_means(
                factory, None,
                item.quality if mask & FIELDS["quality"] else None,
                CATEGORY[item.category] if mask & FIELDS["category"] else None,
                item.value if mask & FIELDS["value"] else None,
                item.width if mask & FIELDS["shape"] else None,
                item.height if mask & FIELDS["shape"] else None,
            )
            yield item.value if mask & FIELDS["value"] else value
            yield item.area if mask & FIELDS["shape"] else area


@lru_cache(maxsize=4)
def model_settings(factory):
    if (tuple(ROLES) != ROLES_ORDER or tuple(ROLE_PRESET) != ROLES_ORDER
            or tuple(sorted(CATEGORY)) != CATEGORIES_ORDER or tuple(QUALITY) != QUALITIES_ORDER
            or set(PACKS) != set(KIT_PRESET) or len(KIT_PRESET) != 12):
        raise NativeUnavailable("当前角色、品质或仪器配置尚未接入原生批跑引擎。")
    if ((WIDTH, HEIGHT) != (10, 25) or not all(0 < size <= WIDTH * HEIGHT for size in factory.thresholds)
            or len(factory.items) > 65536
            or any(not (1 <= item.width <= WIDTH and 1 <= item.height <= HEIGHT and 0 <= item.value < 2**31)
                   for item in factory.items)):
        raise NativeUnavailable("当前货仓尺寸尚未接入原生批跑引擎。")
    if len(FixedBidStrategy.BIDS) != 4 or len(RATIOS) != 4:
        raise NativeUnavailable("当前竞价轮次尚未接入原生批跑引擎。")
    packs = [PACKS[key][1] for key in KIT_PRESET]
    if any(len(pack) > MAX_TOOLS for pack in packs):
        raise NativeUnavailable("当前仪器组容量尚未接入原生批跑引擎。")
    tools = []
    for pack in packs:
        tools.extend(tool_spec(entry) for entry in pack)
        tools.extend(Tool() for _ in range(MAX_TOOLS - len(pack)))
    prior = BotStrategy(factory)
    return {
        "items": array(Item, (Item(QUALITIES_ORDER.index(item.quality), CATEGORIES_ORDER.index(item.category),
                                   item.width, item.height, item.value) for item in factory.items)),
        "item_cdf": array(c.c_double, accumulate(factory.weights)),
        "priors": array(c.c_double, priors(factory)),
        "thresholds": array(c.c_int32, factory.thresholds),
        "threshold_cdf": array(c.c_double, accumulate(factory.threshold_weights)),
        "tools": array(Tool, tools),
        "tool_counts": array(c.c_int32, map(len, packs)),
        "ratios": array(c.c_int32, chain.from_iterable(RATIOS)),
        "fixed_bids": array(c.c_int32, FixedBidStrategy.BIDS),
        "item_count": len(factory.items),
        "threshold_count": len(factory.thresholds),
        "shuffle": factory.shuffle,
        "entry_fee": ENTRY_FEE,
        "max_bid": MAX_BID,
        "mean_value": prior.mean_value,
        "mean_count": prior.mean_count,
        "value_per_cell": prior.value_per_cell,
    }


def make_settings(factory, config):
    if any(bot.strategy not in MODES for bot in config.bots):
        raise NativeUnavailable("当前竞价策略尚未接入原生批跑引擎。")
    roles = chain.from_iterable(accumulate(bot.role.weights) for bot in config.bots)
    kits = chain.from_iterable(accumulate(bot.kit.weights) for bot in config.bots)
    return Settings(**model_settings(factory), roles=array(c.c_double, roles), kits=array(c.c_double, kits),
                    strategies=array(c.c_int32, (MODES.index(bot.strategy) for bot in config.bots)))


def add_bucket(target, values):
    games, wins, net, profitable, fees = values
    target.games += games
    target.wins += wins
    target.net += net
    target.profitable += profitable
    target.fees += fees


def format_report(config, completed, sold, rounds, buckets):
    final = []
    offset = 0
    for bot in config.bots:
        stats = BotStats()
        for role in ROLE_PRESET:
            for kit in KIT_PRESET:
                values = buckets[offset:offset + STAT_COLUMNS]
                if values[0]:
                    stats.by_combo[role, kit] = Totals(*values)
                    for total in (stats.overall, stats.by_role[role], stats.by_kit[kit]):
                        add_bucket(total, values)
                offset += STAT_COLUMNS
        final.append(stats.report(bot.strategy))
    return {"completed": completed, "sold": sold, "rounds": rounds, "bots": final}


class NativeBattle:
    def __init__(self, factory, config, workers=None):
        self.settings = make_settings(factory, config)
        self.play_block = library()
        self.config = config
        core_count = getattr(os, "process_cpu_count", os.cpu_count)() or 1
        self.workers = workers if workers is not None else min(core_count, 8)

    def block(self, seeds):
        report = Report()
        failure = self.play_block(c.byref(self.settings), seeds, len(seeds) // 2, c.byref(report))
        if failure:
            raise RuntimeError(f"无法摆放货仓，随机种子 {seeds[2 * (failure - 1)]}")
        return report

    def run(self, *, stopped, progress):
        rng = Random(self.config.seed)
        completed = sold = rounds = 0
        buckets = [0] * (BUCKETS * STAT_COLUMNS)
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            while completed < self.config.matches and not stopped():
                wave = min(self.config.matches - completed, self.workers * BLOCK_SIZE)
                chunks = (min(BLOCK_SIZE, wave - offset) for offset in range(0, wave, BLOCK_SIZE))
                seeds = [array(c.c_uint64, (rng.getrandbits(64) for _ in range(2 * count))) for count in chunks]
                for block in pool.map(self.block, seeds):
                    sold += block.sold
                    rounds += block.rounds
                    for index, value in enumerate(block.buckets):
                        buckets[index] += value
                completed += wave
                progress(completed)
        return format_report(self.config, completed, sold, rounds, buckets)
