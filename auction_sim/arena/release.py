"""Import the four numbered black-box entries without replacing a roster."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .store import create_bot

SERIES = "2-999"
NAME = "更加神秘bot"
ENTRIES = tuple(f"{SERIES}-{i}" for i in range(4))


def install_entry(store, world, config, files, owner, pool, mode, count, checkpoint):
    from .policy import import_checkpoint

    key = config.pop("arena_release")
    if key not in ENTRIES or owner != 2:
        raise ValueError("参赛包的原作者或预留编号无效。")
    if mode == "random" or count != 1:
        raise ValueError("请选择「导入预训练权重」，每个参赛包单独导入一次，数量填 1。")
    if key in world["bots"]:
        raise ValueError(f"{key} 已在竞技场中，未覆盖已有记录。")
    original = key == ENTRIES[0]
    if config.pop("arena_trainable", True) is not (not original):
        raise ValueError("参赛包编号与冻结状态不一致。")

    # Reserve 1–3 even if the first package imported is the frozen entry.
    info = world["models"].get(SERIES)
    root = store.models / SERIES
    if info is not None and not info.get("numberedRelease"):
        raise ValueError("预留模型编号已被占用。")
    if info is None:
        if root.exists():
            raise ValueError("预留编号目录已存在，未覆盖。")
        info = dict(id=SERIES, name=NAME, owner=2, counter=3, singleton=False,
                    numberedRelease=True)
        world["models"][SERIES] = info
    if original:
        info["hasOriginal"] = True
    bot = create_bot(world, SERIES, pool, original=original,
                     instance=None if original else ENTRIES.index(key))
    bot["initMode"] = mode
    source = files["model.py"].lstrip("\ufeff").encode("utf-8")
    store.models.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=store.models) as temp:
        stage = Path(temp) / SERIES
        stage.mkdir()
        for target in ([stage, stage / "original"] if info.get("hasOriginal") else [stage]):
            target.mkdir(exist_ok=True)
            (target / "model.py").write_bytes(source)
            opts = dict(config, arena_trainable=target == stage)
            (target / "config.json").write_text(json.dumps(opts, ensure_ascii=False), encoding="utf-8")
        if root.exists() and ((root / "model.py").read_bytes() != source
                or json.loads((root / "config.json").read_bytes()) != dict(config, arena_trainable=True)):
            raise ValueError("该包与现有参赛系列版本不同，未修改已有 Bot。")
        target = stage / "original" if original else stage
        snapshot = import_checkpoint(target, bot["seed"], checkpoint, resume=mode == "resume")
        bot["weight"] = store.save_weights(snapshot)
        if not root.exists():
            stage.rename(root)
        elif original and not (root / "original").exists():
            target.rename(root / "original")
