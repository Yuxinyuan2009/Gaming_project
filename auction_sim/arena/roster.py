"""One-time installation of the group's policies into a fresh four-Bot pool."""

from datetime import datetime
import json
from pathlib import Path

from bots import BOT_MODES, LEARNED_VERSIONS
from .management import idle
from .identifiers import rename
from .runner import initialize
from .store import BUILTINS, LEGACY_SEARCH, Store, changed, create_bot, migrate, put
from .transfer import export_zip

ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / "bot_training"
BOTS = ROOT / "auction_sim" / "bots"
TRAINABLE_COUNT = 5
LINEAR = (
    ("200k", "线性报价 · 初代 20 万局"),
    ("opponents_500k", "线性报价 · 仅对手 50 万局"),
    ("recovery_500k", "线性报价 · 恢复竞价 50 万局"),
    ("joint_500k", "线性报价 · 联合训练 50 万局"),
)
VALUE = (("0-3", "learned-100k-value", "10 万局版"),
         ("1-1", "learned-v1", "v1"), ("1-2", "learned-v2", "v2"))


def add_member(store, world, key):
    bot = create_bot(world, key, "active")
    bot["initMode"] = "preset" if bot["singleton"] else "random"
    bot["weight"] = store.save_weights(initialize(store.models / key, bot["seed"]))
    return bot


def write_model(folder, files):
    for filename, content in files.items():
        path = folder / filename
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"模型目录 {folder.name} 已有其他文件，未覆盖。")
        put(path, content)


def register(store, world, key, name, source, config, *, locked=False):
    write_model(store.models / key, {"model.py": source.read_bytes(),
                                     "config.json": json.dumps(config, ensure_ascii=False, indent=2).encode()})
    world["models"][key] = dict(id=key, owner=int(key[0]), name=name, counter=0, singleton=locked)
    for _ in range(1 if locked else TRAINABLE_COUNT):
        add_member(store, world, key)


def scaling(path):
    data = json.loads(path.read_bytes())
    return {k: data[k] for k in ("mean", "scale")}


def add_round45(store, world):
    """Keep the author's original export separate from the five fresh learners."""
    if "4-2" in world["models"]:
        return False
    idle(world)
    models = TRAINING / "arena_models"
    register(store, world, "4-2", "Round45 · 第四、第五轮竞价", models / "round45.py",
             json.loads((models / "round45.json").read_bytes()))
    world["models"]["4-2"]["hasOriginal"] = True
    bot = create_bot(world, "4-2", "active", original=True)
    source = TRAINING / "round5" / "strengthened" / "arena_export"
    folder = store.model_folder(bot)
    write_model(folder, {name: (source / name).read_bytes() for name in ("model.py", "config.json")})
    bot.update(name="Round45 · 原版", initMode="preset",
               weight=store.save_weights(initialize(folder, bot["seed"])))
    world["bots"] = dict(sorted(world["bots"].items(),
                                key=lambda pair: tuple(map(int, pair[0].split("-")))))
    changed(world, "active")
    return True


def install(store):
    """Atomic registration. Do not reseed after deletion, training or a restart."""
    with store.edit() as (db, world):
        if world.get("teamRoster"):
            return add_round45(store, world)
        idle(world)
        original = {f"0-{i}-0": mode for i, mode in enumerate(BUILTINS, 1)}
        if (world["history"] or world["trainingGames"] or
                set(world["models"]) != {key[:-2] for key in original} or
                {k: b["builtin"] for k, b in world["bots"].items()} != original):
            raise ValueError("此导入仅用于初始四席池。现有自定义模型、代际和训练记录均未改动。")

        # The old built-in is replaced by the first trainable ridge estimator.
        migrate(db, world, lambda records: rename(records, {"0-3-0": "0-3-1"}))
        previous = world["bots"].pop("0-3-1")
        for bot in world["bots"].values():
            info = world["models"][bot["model"]]
            info["singleton"] = bot["singleton"] = True
            info["name"] = bot["name"] = BOT_MODES[bot["builtin"]][0]
        models = TRAINING / "arena_models"
        for key, mode, label in VALUE:
            config = scaling(BOTS / LEARNED_VERSIONS[mode].value)
            register(store, world, key, "岭回归估值 · " + label, models / "value.py", config)
        world["bots"]["0-3-1"]["reports"] = previous["reports"]
        for i, mode in enumerate(LEGACY_SEARCH, 3):
            key = f"1-{i}"
            name = "v2 + 出价 v4" if mode == "learned" else mode
            world["models"][key] = dict(id=key, owner=1, name=name, builtin=mode,
                                         counter=0, singleton=True)
            create_bot(world, key, "active")["initMode"] = "preset"
        for i, (version, name) in enumerate(LINEAR, 7):
            path = TRAINING / "reports" / f"linear_bid_{version}.json"
            params = json.loads(path.read_bytes())["parameters"]
            # Old checkpoints looked at all seats, and had no recovery threshold.
            params.setdefault("include_self", True)
            params.setdefault("recovery_threshold", None)
            register(store, world, f"1-{i}", name, TRAINING / "linear_arena/model.py",
                     params, locked=True)
        register(store, world, "1-11", "GRU Actor-Critic", models / "actor_critic.py", {})
        config = scaling(BOTS / "round5.json")
        config.update(learning_rate=.001, threshold=20000)
        register(store, world, "4-1", "第五轮神经网络竞价", models / "round5.py", config)
        world["teamRoster"] = 1
        return add_round45(store, world)


if __name__ == "__main__":
    arena = Store()
    if "4-2" not in arena.load()["models"]:
        backup = arena.root.parent / ("before-team-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".zip")
        backup.write_bytes(export_zip(arena))
        print("Backup:", backup)
    print("Installed" if install(arena) else "Already installed", len(arena.load()["bots"]), "bots")
