"""本机评测。参赛名单来自服务端目录，训练方也可直接传入 Runtime。"""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from itertools import islice
import json
from math import comb
from pathlib import Path
from secrets import randbelow
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import monotonic, time
from zipfile import ZIP_DEFLATED, ZipFile

from bots import BOT_MODES
from . import metrics
from .bundle import _unpack
from .roster import LINEAR, ROOT, TRAINING
from .runner import Runtime
from .schedule import MatchBatch, Schedule, number
from .store import BUSY
from .worker import sample_seed

WEIGHTS = dict(stability=0.5, robustness=0)


@dataclass
class Entry:
    name: str
    group: str
    folder: Path | None = None
    weights: Path | None = None
    builtin: str | None = None
    seed: int = 42
    config: dict | None = None

    def prepare(self, target):
        if self.builtin:
            return dict(builtin=self.builtin, seed=self.seed)
        target.mkdir()
        source = self.weights
        if source and source.suffix == ".zip":
            source_buffer = BytesIO()
            with source.open("rb") as stream:
                files, _ = _unpack(stream, source_buffer)
            for name, content in files.items():
                (target / name).write_text(content, encoding="utf8")
            source = source_buffer
        else:
            for name in ("model.py", "config.json"):
                path = self.folder / name
                if path.exists():
                    (target / name).write_bytes(path.read_bytes())
            if self.config is not None:
                (target / "config.json").write_text(json.dumps(self.config), encoding="utf8")
        checkpoint = None
        if source:
            from .policy import import_checkpoint
            checkpoint = BytesIO(import_checkpoint(target, self.seed, source, resume=False))
        return dict(folder=target, weights=checkpoint, seed=self.seed)


def catalog(store):
    entries = {}
    for mode, (name, _) in BOT_MODES.items():
        entries[mode] = Entry(name, "内置策略", builtin=mode)
    for version, name in LINEAR:
        path = TRAINING / "reports" / f"linear_bid_{version}.json"
        params = json.loads(path.read_bytes())["parameters"]
        params.setdefault("include_self", True)
        params.setdefault("recovery_threshold", None)
        entries["linear-" + version] = Entry(name, "线性报价", TRAINING / "linear_arena", config=params)
    entries["manual"] = Entry("手动线性报价", "线性报价", TRAINING / "linear_manual")
    entries["round45"] = Entry("Round45 原版", "组员模型", TRAINING / "round5/strengthened/arena_export")
    for path in sorted((TRAINING / "arena_models").glob("member*/*/weights.pt")):
        name = path.parent.name
        entries[name] = Entry(name, "组员模型", path.parent, path)
    info = TRAINING / "information_bid"
    for name, path in [("information-bid v2", info / "iter1.pt"),
                       ("information-bid v3", info / "v3/weights.pt"),
                       ("information-bid v3 实验版", info / "v3/experimental_1450k.pt")]:
        entries[name] = Entry(name, "组员模型", path.parent, path)
    for family, prefix in (("神秘bot", "2-0-"), ("更加神秘bot", "2-999-")):
        for path in sorted((TRAINING / "blackbox" / family).glob(prefix + "*.zip")):
            entries[path.stem] = Entry(f"{family} · {path.stem}", f"黑箱参赛包 · {family}", weights=path)
    for path in sorted((ROOT / "build").glob("no_oracle*/**/weights.pt")):
        folder = path.parent
        if "attempt" in str(folder) or not (folder / "model.py").exists():
            continue
        key = folder.relative_to(ROOT).as_posix()
        entries[key] = Entry(f"{folder.relative_to(ROOT / 'build').parts[0]} · {folder.name}",
                             "本地导出", folder, path)
    bots = store.load()["bots"]
    for key, spec in store.specs(bots).items():
        bot = bots[key]
        entries["bot:" + key] = Entry(f"{key} · {bot['name']}", "本机模型池 · " + bot["pool"], **spec)
    return entries


def plan(data, available):
    keys = data.get("ids")
    if not isinstance(keys, list) or any(type(k) is not str or k not in available for k in keys):
        raise ValueError("名单已变，请刷新后重新选择。")
    if len(keys) < 4 or len(set(keys)) != len(keys):
        raise ValueError("请选择至少四个不同的 Bot。")
    mode = data.get("mode")
    if mode not in ("random", "all"):
        raise ValueError("请选择赛程。")
    games = number(data, "games", 10000, high=10**9)
    random_seed = data.get("seed") is None
    seed = randbelow(1_000_000_001) if random_seed else number(data, "seed", 42, low=0)
    groups = comb(len(keys), 4)
    c = min(256, games)
    if mode == "all":
        c = games // (4 * groups) * 4
        if not c:
            raise ValueError(f"全组合轮座至少需要 {4 * groups} 局，请增加预算或选择完全随机。")
    total = games if mode == "random" else groups * c
    return dict(kind="evaluate", mode=mode, seed=seed, c=c, totalGames=total,
                budget=games, parallel=256, roster=sorted(keys), randomSeed=random_seed)


def match_batches(config):
    schedule = Schedule(config["roster"], config)
    steps = range((config["totalGames"] + config["c"] - 1) // config["c"])
    if config["mode"] == "random":
        for step in steps:
            yield schedule.batch(step)
        return

    # 将小组合装入同一推理批次，同时限制大组合的暂停延迟。
    stream = (row for step in steps for row in schedule.batch(step))
    while chunk := list(islice(stream, config["parallel"])):
        yield MatchBatch(len(chunk), lambda rows=chunk: iter(rows))


def play_batches(runtime, config, train_ids=()):
    """逐批返回实战数据。训练调用者须消费完整批次才能触发参数更新。"""
    for step, matches in enumerate(match_batches(config)):
        seed = sample_seed({"config": config}, "train" if train_ids else "eval", step)
        yield matches, runtime.batches(matches, seed, train_ids, config["parallel"])


def ranking(stats, names):
    rows = []
    for key, raw in stats.items():
        report = metrics.evaluation(raw)
        report.update(id=key, name=names[key], score=metrics.score(report, WEIGHTS) if report["n"] else None,
                      net=raw["overall"][1], wins=raw["overall"][3])
        rows.append(report)
    rows.sort(key=lambda row: (not row["n"], -(row["score"] or 0), row["id"]))
    for i, row in enumerate(rows, 1):
        row["rank"] = i if row["n"] else None
    return rows


def ranking_zip(files):
    """按网页当前排序和列选择打包，文件名由服务端固定。"""
    names = {"csv": "排行榜.csv", "json": "排行榜.json", "svg": "排行榜.svg",
             "settings": "测试设置.json"}
    output = BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        for key, name in names.items():
            content = files.get(key)
            if not isinstance(content, str) or not content:
                raise ValueError(f"缺少导出内容：{name}")
            archive.writestr(name, content)
    return output.getvalue()


class Benchmark:
    def __init__(self, store):
        self.store = store
        self.lock = Lock()
        self.pause = Event()
        self.active_since = None
        self.elapsed = 0.0
        self.stop = Event()
        self.state = dict(status="idle", done=0, rows=[])

    def _elapsed(self):
        if self.active_since is None:
            return self.elapsed
        return self.elapsed + monotonic() - self.active_since

    def _freeze_timer(self):
        self.elapsed = self._elapsed()
        self.active_since = None

    def _snapshot(self):
        elapsed = self._elapsed()
        return dict(self.state, elapsed=elapsed, gamesPerSecond=self.state["done"] / elapsed if elapsed else 0)

    def snapshot(self):
        with self.lock:
            return self._snapshot()

    def busy(self):
        return self.state["status"] in ("running", "pausing", "paused", "stopping")

    def control(self, data):
        with self.lock:
            action = data.get("action")
            status = self.state["status"]
            if action == "start":
                if self.busy() or any(j["status"] in BUSY for j in self.store.load()["jobs"]):
                    raise ValueError("请先结束当前评测或训练任务。")
                entries = catalog(self.store)
                cfg = plan(data, entries)
                self.elapsed = 0.0
                self.active_since = monotonic()
                self.stop.clear()
                self.pause.set()
                self.state = dict(status="running", config=cfg, done=0, rows=[], started=time(),
                                  weights=WEIGHTS, rule="局均净收益 − 0.5 × 对手标准差",
                                  names={k: entries[k].name for k in cfg["roster"]})
                Thread(target=self.run, args=(cfg, entries), daemon=True).start()
            elif action == "pause" and status == "running":
                self.pause.clear()
                self.state.update(status="pausing")
            elif action == "resume" and status == "paused":
                self.active_since = monotonic()
                self.state.update(status="running")
                self.pause.set()
            elif action == "stop" and status in ("running", "paused", "pausing"):
                self.state.update(status="stopping")
                self.stop.set()
                self.pause.set()
            else:
                raise ValueError("任务状态已变，请刷新。")
            return self._snapshot()

    def run(self, cfg, entries):
        phase = "准备评测"
        try:
            with TemporaryDirectory() as temp:
                specs = {}
                hashes = {}
                for i, key in enumerate(cfg["roster"]):
                    if self.stop.is_set():
                        break
                    phase = key
                    folder = Path(temp) / str(i)
                    entry = entries[key]
                    specs[key] = entry.prepare(folder)
                    digest = sha256(str((entry.builtin, entry.seed)).encode())
                    for path in sorted(folder.glob("*")):
                        digest.update(path.read_bytes())
                    if entry.weights: # 比对导入文件的原始字节，避免序列化差异。
                        digest.update(sha256(entry.weights.read_bytes()).digest())
                    hashes[key] = digest.hexdigest()
                if not self.stop.is_set():
                    phase = "初始化对战引擎"
                    runtime = Runtime(specs)
                    phase = "对战结算"
                    self.evaluate(runtime, cfg, hashes)
            with self.lock:
                self._freeze_timer()
                self.state.update(status="completed" if self.state["done"] == cfg["totalGames"] else "stopped")
        except Exception as exc:
            with self.lock:
                self._freeze_timer()
                self.state.update(status="failed", error=f"{phase}：{str(exc)[:600] or type(exc).__name__}")

    def evaluate(self, runtime, cfg, hashes):
        stats = {k: metrics.empty() for k in cfg["roster"]}
        with self.lock:
            self.state.update(hashes=hashes)
        for matches, batches in play_batches(runtime, cfg):
            with self.lock:
                should_pause = self.state["status"] == "pausing"
                if should_pause:
                    self._freeze_timer()
                    self.state.update(status="paused")
            if should_pause:
                self.pause.wait()
            if self.stop.is_set():
                break
            metrics.collect({k: stats[k] for k in matches.counts}, batches)
            rows = ranking(stats, self.state["names"])
            with self.lock:
                self.state.update(done=self.state["done"] + len(matches), rows=rows)
