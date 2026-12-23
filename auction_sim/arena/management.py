"""Pool mutations, scoring and public views. Changes commit with their snapshot."""

import json
import math
import shutil
from time import time
from uuid import uuid4

from . import metrics, recent
from .identifiers import AUTHORS
from .release import SERIES, install_entry
from .schedule import CHART_KINDS, chart_interval, configure, members, number
from .store import BUSY, changed, create_bot, forget, read, report_for, write


def idle(world):
    if any(job["status"] in BUSY for job in world["jobs"]):
        raise ValueError("有待处理的任务，请先完成或取消任务再变更模型池。")


def coefficient(data, field):
    value = data.get(field, 0)
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("权重和扰动幅度必须是非负的有限数值。")
    return value


def upload(store, data, checkpoint=None):
    from .runner import initialize

    owner = number(data, "owner", 1, 1, 4)
    count = number(data, "count", 1, high=1000)
    name = str(data.get("name", "")).strip()
    pool = data.get("pool", "lab")
    mode = data.get("mode", "random")
    files = data.get("files")
    if mode not in ("random", "weights", "resume"):
        raise ValueError("请选择有效的初始化方式。")
    if mode == "random" and checkpoint is not None:
        raise ValueError("随机初始化不使用参数文件，请选择导入模式。")
    if mode != "random" and checkpoint is None:
        raise ValueError("请选择预训练参数或单个 Bot 的训练状态。")
    if not name or len(name) > 64 or pool not in ("active", "lab"):
        raise ValueError("请输入模型名称并选择模型池。")
    if not isinstance(files, dict) or not files.get("model.py") or set(files) - {"model.py", "config.json"}:
        raise ValueError("模型包需要 model.py，可选 config.json。")
    if not all(isinstance(value, str) for value in files.values()):
        raise ValueError("模型文件必须为 UTF-8 文本。")
    config = json.loads(files.get("config.json", "{}").lstrip("\ufeff"))
    if not isinstance(config, dict):
        raise ValueError("模型配置应为 JSON 对象。")
    with store.edit() as (_, world):
        idle(world)
        if "arena_release" in config:
            install_entry(store, world, config, files, owner, pool, mode, count, checkpoint)
            changed(world, pool)
            return
        newest = max((int(model.split("-")[1]) for model in world["models"]
                      if model.startswith(f"{owner}-") and model != SERIES), default=0)
        model = f"{owner}-{newest + 1}"
        if model == SERIES:
            model = f"{owner}-{newest + 2}"
        folder = store.models / model
        folder.mkdir(parents=True, exist_ok=True)
        try:
            for key in ("model.py", "config.json"):
                # Preserve line endings across repeated Windows / Linux exports.
                (folder / key).write_text(files.get(key, "{}").lstrip("\ufeff"), encoding="utf-8", newline="")
            from .policy import Policy
            probe = Policy(folder, 0)
            # Manual estimators can train through update() without autograd.
            fixed = (probe.config.get("arena_trainable") is False or
                     getattr(probe.model, "arena_trainable", None) is False or
                     (not any(p.requires_grad for p in probe.model.parameters())
                      and not hasattr(probe.model, "update")))
            del probe
            world["models"][model] = dict(id=model, name=name, owner=owner, counter=0, singleton=fixed)
            imported = None
            for _ in range(1 if fixed else count):
                bot = create_bot(world, model, pool)
                bot["initMode"] = mode
                if mode == "random":
                    bot["weight"] = store.save_weights(initialize(folder, bot["seed"]))
                else:
                    # Snapshots are immutable. Each Bot gets its own runtime/optimizer on training.
                    if imported is None:
                        from .policy import import_checkpoint
                        imported = store.save_weights(import_checkpoint(
                            folder, bot["seed"], checkpoint, resume=mode == "resume"))
                    bot["weight"] = imported
            changed(world, pool)
        except Exception:
            shutil.rmtree(folder)
            raise


def erase(db, world, key):
    # Keep the high-water mark on the model to prevent accidental ID reuse.
    del world["bots"][key]
    db.execute("DELETE FROM records WHERE key LIKE ?", ("usage/%/" + key,))
    for bot in world["bots"].values():
        if bot["parent"] == key:
            bot["parent"] = None
        bot["robust"] = [test for test in bot["robust"] if test["challenger"] != key]
        for report in bot["reports"].values():
            report["opponents"].pop(key, None)
            report["spread"] = metrics.spread(report["opponents"])
    for item in world["history"]:
        item["roster"].pop(key, None)
        for group in ("retired", "born", "ranking"):
            item[group] = [name for name in item[group] if name != key]
    for job in world["jobs"]:
        job["roster"] = [name for name in job["roster"] if name != key]
        job.get("played", {}).pop(key, None)
        job.get("recent", {}).pop(key, None)
        for field in ("target", "challenger"):
            if job["config"].get(field) == key:
                job["config"][field] = "已删除"
        if "pairs" in job["config"]:
            job["config"]["pairs"] = [pair for pair in job["config"]["pairs"] if key not in pair]
        for attempt in job.get("attempts", []):
            if attempt["gate"] == key:
                attempt["gate"] = "已删除"
        if key in job.get("error", ""):
            job["error"] = job["error"].replace(key, "已删除")
    for (name,) in db.execute("SELECT key FROM records WHERE key LIKE 'stats/%'").fetchall():
        if name.split("/")[-1] == key:
            forget(db, name)
        else:
            raw = read(db, name)
            raw["groups"].get("opponent", {}).pop(key, None)
            write(db, name, raw)
    index = read(db, recent.INDEX)
    if index:
        for frame in index:
            frame["totals"].pop(key, None)
        write(db, recent.INDEX, index)
    chart = read(db, "chart", [])
    for point in chart:
        point["means"].pop(key, None)
        point["recent"].pop(key, None)
    write(db, "chart", chart)


def manage_bot(db, world, data):
    idle(world)
    key, action = data.get("id"), data.get("action")
    bot = world["bots"].get(key)
    if not bot:
        raise ValueError("该 Bot 不存在。")
    if action == "delete":
        erase(db, world, key)
        changed(world, bot["pool"])
    elif action == "promote" and bot["pool"] == "lab":
        bot.update(pool="active", birth=world["generation"])
        changed(world, "active")
    elif action in ("freeze", "unfreeze") and not bot["builtin"] and not bot.get("singleton"):
        bot["frozen"] = action == "freeze"
    else:
        raise ValueError("该操作不适用于所选 Bot。")


def evolve(store, world, data):
    from .runner import initialize

    idle(world)
    ids = members(world, "active")
    reports = {key: report_for(world, world["bots"][key]) for key in ids}
    if not all(r and r["fresh"] for r in reports.values()):
        raise ValueError("请先完成当前正式池的全员评估。")
    if world["weights"]["robustness"] and any(r["drop"] is None for r in reports.values()):
        raise ValueError("鲁棒性权重大于 0 时请先完成全员鲁棒性测试。")
    ranking = sorted(ids, key=lambda key: (-reports[key]["score"], key))
    remove = number(data, "remove", 0, 0, len(ids))
    top = number(data, "top", 0, 0, len(ids))
    copies = number(data, "copies", 0, 0, 1000)
    if (not remove and not top * copies) or len(ids) - remove + top * copies < 4:
        raise ValueError("至少进行一项进化操作，并保证新一代至少有四个 Bot。")
    if top * copies and (top + remove > len(ids) or top * copies > 1000):
        raise ValueError("亲本不能同时被淘汰，每次最多新增 1000 个 Bot。")
    mode = data.get("mode", "copy")
    if mode not in ("random", "copy", "mutate"):
        raise ValueError("请选择复制方式。")
    noise = coefficient(data, "noise") if mode == "mutate" else 0
    retired = ranking[len(ids) - remove:]
    parents = [key for key in ranking if key not in retired and not world["bots"][key].get("singleton")]
    if copies and top > len(parents):
        raise ValueError("可复制的幸存 Bot 不足，固定策略只保留一个本体。")
    outgoing = world["generation"]
    snapshot = {key: {field: world["bots"][key][field] for field in ("model", "builtin", "seed", "weight", "original")
                      if field in world["bots"][key]}
                for key in ids}
    world["generation"] += 1
    for key in ids:
        bot = world["bots"][key]
        if key in retired:
            bot.update(death=outgoing + 1, pool="retired", survived=outgoing)
        else:
            bot["survived"] = outgoing + 1
    born = []
    for key in parents[:top]:
        parent = world["bots"][key]
        for _ in range(copies):
            child = create_bot(world, parent["model"], "active", key)
            if not parent["builtin"]:
                source = store.weights / parent["weight"] if mode != "random" else None
                child["weight"] = store.save_weights(
                    initialize(store.models / parent["model"], child["seed"], source, noise))
            born.append(child["id"])
    world["history"].append(dict(generation=outgoing, roster=snapshot, born=born, retired=retired,
                                 ranking=ranking, mode=mode))
    changed(world, "active")


def enqueue(world, data):
    cfg, roster, total = configure(world, data)
    job = dict(id=uuid4().hex[:12], kind=cfg["kind"], pool=cfg["pool"], config=cfg, roster=roster,
               total=total, done=0, step=0, status="queued", created=int(time() * 1000), speed=0,
               error="", recent={}, temporary={})
    world["jobs"].insert(0, job)
    return job


def chart_scope(job):
    return dict(kind=job["kind"], pool=job["pool"], target=job["config"].get("target"),
                interval=chart_interval(job["config"]))


def finish(db, world, job):
    # Carry only the latest unfinished training interval. Evaluations leave it intact.
    if job.get("chartProgress") and job["status"] in ("completed", "cancelled"):
        world["chartTail"] = dict(scope=chart_scope(job), progress=job["chartProgress"],
                                  recent=job["recent"])
    # Preserve the task settings and result, drop temporary counters and staging data.
    for field in ("recent", "played", "temporary", "before", "request", "pid", "chartProgress"):
        job.pop(field, None)
    db.execute("DELETE FROM records WHERE key LIKE ?", ("pending/" + job["id"] + "/%",))


def control(db, world, data):
    job = next((j for j in world["jobs"] if j["id"] == data.get("id")), None)
    if not job:
        raise ValueError("找不到任务。")
    action = data.get("action")
    if action == "chartInterval" and job["status"] in BUSY and job["kind"] in CHART_KINDS:
        if "chartInterval" not in data:
            raise ValueError("请输入折线图记录间隔。")
        interval = chart_interval(data)
        if interval != chart_interval(job["config"]):
            job["config"]["chartInterval"] = interval
            if job["status"] != "running":
                job["chartProgress"] = 0
                job["recent"].clear()
    elif action == "resume" and job["status"] == "paused":
        job.update(status="queued", request=None, error="")
    elif action in ("pause", "cancel") and job["status"] in BUSY:
        if job["status"] == "running":
            job["request"] = action
        else:
            job["status"] = "paused" if action == "pause" else "cancelled"
            if action == "cancel":
                finish(db, world, job)
    else:
        raise ValueError("操作与任务状态不匹配。")


def bot_view(world, bot, start):
    return {**{key: value for key, value in bot.items() if key not in ("weight", "reports", "robust", "totalNet")},
            "recent": recent.summary(bot, start),
            "evaluation": report_for(world, bot)}


def view(store, route, args):
    with store.connect(False) as db:
        world = read(db, "world")
        if route == "state":
            start, _ = recent.window(db, world)
            jobs = [{k: v for k, v in job.items() if k not in ("temporary", "played", "recent")}
                    for job in world["jobs"]]
            history = [{k: item[k] for k in ("generation", "retired", "born", "mode")}
                       for item in world["history"]]
            tail = world.get("chartTail")
            return dict(generation=world["generation"], poolVersion=world["poolVersion"], authors=AUTHORS,
                        chartTail=dict(tail["scope"], progress=tail["progress"]) if tail else None,
                        models=list(world["models"].values()), weights=world["weights"], jobs=jobs,
                        history=history, chart=read(db, "chart", []), trainingGames=world["trainingGames"],
                        windowGames=world["trainingGames"] - start["at"],
                        bots=[bot_view(world, bot, start) for bot in world["bots"].values()])
        if route in ("bot", "usage"):
            key = args.get("id")
            bot = world["bots"].get(key)
            if not bot:
                raise ValueError("该 Bot 不存在。")
            if route == "usage":
                job_id = args.get("job")
                if job_id:
                    job = next((j for j in world["jobs"] if j["id"] == job_id and j["kind"] == "evaluate"
                                and j["status"] == "completed" and key in j["roster"]), None)
                    if not job:
                        raise ValueError("所选评估未完成或未包含该 Bot。")
                    data = read(db, f"usage/{job_id}/{key}")
                    return dict(job=job_id, games=job["done"], n=data["n"] if data else None,
                                **metrics.instrument_usage(data or {}))
                start, at = recent.window(db, world)
                raw, _ = recent.window_stats(db, bot, start, at)
                return dict(job=None, games=world["trainingGames"] - start["at"],
                            n=recent.summary(bot, start)["n"], **metrics.instrument_usage(raw))
            pool = args.get("pool") or ("lab" if bot["pool"] == "lab" else "active")
            evaluation = read(db, f"stats/{pool}/{key}")
            start, detailed_at = recent.window(db, world)
            training, covered = recent.detail(db, bot, start, detailed_at)
            return dict(bot=bot_view(world, bot, start), robust=bot["robust"], training=training,
                        windowGames=world["trainingGames"] - start["at"],
                        detailGames=world["trainingGames"] - covered,
                        evaluation=metrics.detail(evaluation) if evaluation else None)
        if route == "matrix":
            pool = args.get("pool", "active")
            ids = members(world, pool)
            reports = {key: report_for(world, world["bots"][key], pool) or {} for key in ids}
            return dict(ids=ids, rows={key: data.get("opponents", {}) for key, data in reports.items()},
                        reports=reports)
    raise ValueError("未知的竞技场页面。")
