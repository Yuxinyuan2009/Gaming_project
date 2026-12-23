"""SQLite metadata and immutable, content-addressed model snapshots."""

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
from secrets import randbits
import sqlite3
from tempfile import NamedTemporaryFile

from bots import BOT_MODES, WEB_MODES
from . import metrics
from .identifiers import VERSION, upgrade

ROOT = Path(os.environ.get("AUCTION_ARENA_DIR", Path(__file__).resolve().parents[1] / "build" / "arena"))
BUSY = {"running", "queued", "paused"}
BUILTINS = ("estimate", "learned-100k", "learned-100k-value", "fixed")
LEGACY_SEARCH = ("learned", "learned-v2-bid-v5", "learned-v2-opponent", "learned-v2-trajectory")


def initial_world():
    world = dict(version=VERSION, generation=0, poolVersion=0, labVersion=0, models={}, bots={},
                 jobs=[], history=[], trainingGames=0, weights=dict(stability=0.5, robustness=0))
    for index, mode in enumerate(BUILTINS, 1):
        key = f"0-{index}"
        world["models"][key] = dict(id=key, owner=0, name=BOT_MODES[mode][0], builtin=mode, counter=0,
                                    singleton=True)
        create_bot(world, key, "active")
    return world


def create_bot(world, model, pool, parent=None, *, original=False, instance=None):
    info = world["models"][model]
    if original and (not info.get("hasOriginal") or f"{model}-0" in world["bots"]):
        raise ValueError("该模型没有独立原版，或原版已经存在。")
    if info.get("singleton") and info["counter"]:
        raise ValueError("固定策略只保留一个本体，无法生成副本。")
    if instance is not None:
        if (original or info.get("singleton") or type(instance) is not int or instance < 1
                or f"{model}-{instance}" in world["bots"]):
            raise ValueError("该实例编号不可用。")
        info["counter"] = max(info["counter"], instance)
    elif not original:
        info["counter"] += 1
    fixed = original or bool(info.get("singleton"))
    key = f"{model}-{0 if fixed else (instance or info['counter'])}"
    birth = world["generation"] if pool == "active" else None
    bot = dict(id=key, model=model, name=info["name"], builtin=info.get("builtin"), pool=pool,
               seed=randbits(53), weight=None, birth=birth, death=None, survived=None, parent=parent,
               singleton=fixed, frozen=bool(info.get("builtin") or fixed),
               games=0, updates=0, stats=metrics.summary(metrics.empty()),
               reports={}, robust=[])
    if original:
        bot["original"] = True
    world["bots"][key] = bot
    return bot


def changed(world, pool):
    # Lineups from before a roster change must not contribute to the next point.
    tail = world.get("chartTail")
    if tail and (pool != "lab" or tail["scope"]["pool"] == "lab"):
        world.pop("chartTail", None)
    world["labVersion"] += 1
    if pool != "lab":
        world["poolVersion"] += 1


def version(world, pool):
    return world["labVersion"] if pool == "lab" else world["poolVersion"]


def report_for(world, bot, pool=None):
    pool = pool or ("lab" if bot["pool"] == "lab" else "active")
    result = bot["reports"].get(pool)
    if not result:
        return None
    current = version(world, pool)
    tests = [r for r in bot["robust"] if r["pool"] == pool and r["version"] == current]
    drops = [r["drop"] for r in tests]
    drop = sum(drops) / len(drops) if drops else None
    return dict(result, fresh=result["version"] == current,
                score=metrics.score(result, world["weights"], drop or 0), drop=drop)


def read(db, key, default=None):
    row = db.execute("SELECT value FROM records WHERE key=?", (key,)).fetchone()
    return default if row is None else json.loads(row[0])


def write(db, key, value):
    db.execute("INSERT OR REPLACE INTO records VALUES (?,?)",
               (key, json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))))


def forget(db, key):
    db.execute("DELETE FROM records WHERE key=?", (key,))


def migrate(db, world, transform=upgrade):
    """The caller holds the write transaction. Roll back every key on failure."""
    records = {key: json.loads(value) for key, value in db.execute("SELECT key,value FROM records WHERE key!='world'")}
    before = set(records)
    records["world"] = world
    transform(records)
    for path in before - records.keys():
        forget(db, path)
    for path, value in records.items():
        write(db, path, value)


def put(path, data):
    if path.is_file():
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        output.write(data)
    temp = Path(output.name)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def referenced(world):
    for bot in world["bots"].values():
        if bot["weight"]:
            yield bot["weight"]
    for entry in world["history"]:
        for bot in entry["roster"].values():
            if bot.get("weight"):
                yield bot["weight"]
    for job in world["jobs"]:
        if job["status"] in BUSY:
            yield from job.get("temporary", {}).values()


class Store:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "index.sqlite3"
        self.weights = self.root / "weights"
        self.models = self.root / "models"
        with self.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS records (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            world = read(db, "world")
            if not world:
                write(db, "world", initial_world())
            elif world["version"] != VERSION:
                from .service import running
                if any(j["status"] == "running" and running(j.get("pid")) for j in world["jobs"]):
                    raise ValueError("旧版任务仍在执行，请先暂停任务再升级编号。")
                migrate(db, world)

    @contextmanager
    def connect(self, update=True):
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            db.execute("BEGIN IMMEDIATE" if update else "BEGIN")
            yield db
            db.commit()
        finally:
            db.close()

    @contextmanager
    def edit(self):
        with self.connect() as db:
            world = read(db, "world")
            yield db, world
            write(db, "world", world)

    def load(self):
        with self.connect(False) as db:
            return read(db, "world")

    def save_weights(self, data):
        name = sha256(data).hexdigest() + ".pt"
        put(self.weights / name, data)
        return name

    def model_folder(self, bot):
        folder = self.models / bot["model"]
        return folder / "original" if bot.get("original") else folder

    def specs(self, bots):
        return {key: dict(builtin=bot.get("builtin"), seed=bot["seed"],
                          folder=None if bot.get("builtin") else self.model_folder(bot),
                          weights=self.weights / bot["weight"] if bot["weight"] else None)
                for key, bot in bots.items()}

    def collect(self):
        with self.connect() as db:
            world = read(db, "world")
            keep = set(referenced(world))
            for file in self.weights.glob("*.pt"):
                if file.name not in keep:
                    file.unlink(missing_ok=True)

    def options(self):
        world = self.load()
        result = {}
        for key, bot in world["bots"].items():
            if bot["builtin"] in WEB_MODES and not bot["parent"] and bot["pool"] == "active":
                continue
            age = "实验池" if bot["birth"] is None else f"第 {bot['birth']} 代出生"
            if bot["death"] is not None:
                age += f" · 第 {bot['death']} 代淘汰"
            result["arena:" + key] = (f"{key} · {bot['name']} · {age}", f"{age} · 已训练 {bot['games']:,} 局")
        return result

    def resolve(self, modes):
        if not any(key.startswith("arena:") for key in modes):
            return list(modes), {}
        world = self.load()
        normalized, bots = [], {}
        for offset, key in enumerate(modes):
            if key.startswith("arena:"):
                bot = world["bots"].get(key[6:])
                if not bot:
                    raise ValueError("该 Bot 已删除，请重新选择策略。")
                if not bot["builtin"]:
                    bots[offset] = bot
                key = bot["builtin"] or "estimate"
            normalized.append(key)
        return normalized, self.specs(bots)


def controllers(specs, start, rng):
    if not specs:
        return None
    from .runner import room_controller
    return {start + i: room_controller(spec, rng) for i, spec in specs.items()}
