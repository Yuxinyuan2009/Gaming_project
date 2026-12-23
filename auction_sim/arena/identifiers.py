"""Transactional Bot ID migration shared by SQLite and portable checkpoints."""

import re

VERSION = 2
AUTHORS = {0: "内置", 1: "yuxinyuan", 2: "L_Hospital_", 3: "组员 3", 4: "complexor"}


def reassign(records, changes):
    """Change model prefixes with their Bot IDs. Caller moves matching model folders."""
    world = records["world"]
    models = world["models"]
    if (not changes.keys() <= models.keys() or set(changes.values()) & models.keys()
            or len(set(changes.values())) != len(changes)):
        raise ValueError("原模型不存在或新编号已占用。")
    for source, dest in changes.items():
        if (not re.fullmatch(r"[1-4]-[1-9][0-9]*", dest) or models[source].get("builtin")
                or not re.fullmatch(r"[1-4]-[1-9][0-9]*", source)):
            raise ValueError("只能为非保留的自定义模型更正作者。")
    for source, dest in changes.items():
        model = models.pop(source)
        model.update(id=dest, owner=int(dest[0]))
        models[dest] = model
    ids = {}
    for roster in [world["bots"], *(item["roster"] for item in world["history"])]:
        for key, bot in roster.items():
            if bot["model"] in changes:
                bot["model"] = changes[bot["model"]]
                ids[key] = bot["model"] + "-" + key.rsplit("-", 1)[1]
    rename(records, ids)


def rename(records, changes):
    """Only rewrite Bot references. Model names, seeds and weight hashes are opaque."""
    if not changes:
        return

    def key(old):
        return changes.get(old, old)

    def mapping(table):
        result = {key(k): v for k, v in table.items()}
        if len(result) != len(table):
            raise ValueError("Bot 编号冲突，未覆盖原有记录。")
        return result

    world = records["world"]
    world["bots"] = mapping(world["bots"])
    if tail := world.get("chartTail"):
        tail["recent"] = mapping(tail["recent"])
        tail["scope"]["target"] = key(tail["scope"]["target"])
    for name, bot in world["bots"].items():
        bot["id"] = name
        bot["parent"] = key(bot["parent"])
        for report in bot["reports"].values():
            report["opponents"] = mapping(report["opponents"])
        for test in bot["robust"]:
            for field in ("target", "challenger"):
                test[field] = key(test[field])
    for history in world["history"]:
        history["roster"] = mapping(history["roster"])
        for field in ("born", "ranking", "retired"):
            history[field] = list(map(key, history[field]))
    for job in world["jobs"]:
        job["roster"] = list(map(key, job["roster"]))
        for field in ("played", "recent"):
            if field in job:
                job[field] = mapping(job[field])
        config = job.get("config", {})
        for field in ("target", "challenger"):
            if field in config:
                config[field] = key(config[field])
        if "pairs" in config:
            config["pairs"] = [list(map(key, pair)) for pair in config["pairs"]]
        for attempt in job.get("attempts", []):
            attempt["gate"] = key(attempt["gate"])
    for point in records.get("chart", []):
        for field in ("recent", "means"):
            if field in point:
                point[field] = mapping(point[field])
    for frame in records.get("trainingWindow", []):
        frame["totals"] = mapping(frame["totals"])
    for path in list(records):
        if path.startswith(("stats/", "pending/", "usage/")):
            groups = records[path].get("groups", {})
            if "opponent" in groups:
                groups["opponent"] = mapping(groups["opponent"])
            prefix, old = path.rsplit("/", 1)
            if old in changes:
                new = prefix + "/" + key(old)
                if new in records:
                    raise ValueError("Bot 统计编号冲突，未覆盖原有记录。")
                records[new] = records.pop(path)


def upgrade(records):
    world = records["world"]
    if world["version"] == VERSION:
        return
    if world["version"] != 1:
        raise ValueError("检查点格式版本不兼容，请先同步项目代码。")
    models = world["models"]
    changes = {}
    for model in models.values():
        if model.get("builtin"):
            model["singleton"] = True
    for old, bot in world["bots"].items():
        model = models[bot["model"]]
        if not model.get("singleton"):
            continue  # user-frozen learners retain their own serial numbers
        if not re.fullmatch(re.escape(model["id"]) + r"-[1-9][0-9]*", old):
            raise ValueError("旧检查点中的固定 Bot 编号无效。")
        name = model["id"]
        if name + "-0" in changes.values():
            # Before the singleton rule, built-ins could have independent copies.
            # Preserve their individual histories under unused model numbers.
            if not model.get("builtin"):
                raise ValueError("同一固定模型存在多个 Bot，未合并其权重。")
            owner = model["owner"]
            number = max(int(k.split("-")[1]) for k, m in models.items() if m["owner"] == owner) + 1
            name = f"{owner}-{number}"
            models[name] = dict(model, id=name, counter=1)
            bot["model"] = name
            for history in world["history"]:
                if old in history["roster"]:
                    history["roster"][old]["model"] = name
        bot.update(singleton=True, frozen=True)
        changes[old] = name + "-0"
    rename(records, changes)
    world["version"] = VERSION
