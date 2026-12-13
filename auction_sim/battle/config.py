"""Batch battle configuration and loadout distributions."""

from dataclasses import InitVar, dataclass
from functools import cached_property
from itertools import accumulate
from math import isclose
from secrets import randbits

from bots import BOT_MODES


BATTLE_MODES = BOT_MODES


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

    @cached_property
    def cumulative_weights(self):
        return tuple(accumulate(self.weights))

    def draw(self, rng):
        return rng.choices(self.choices, cum_weights=self.cumulative_weights)[0]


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
    save_report: bool = False
    deployment: InitVar[tuple | None] = None

    def __post_init__(self, deployment):
        # The report uses asdict(). InitVar keeps deployment paths and weights private.
        modes, specs = deployment or ([bot.strategy for bot in self.bots], {})
        object.__setattr__(self, "resolved_modes", tuple(modes))
        object.__setattr__(self, "arena_specs", specs)

    @classmethod
    def parse(cls, data, arena_store=None):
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
            if not isinstance(strategy, str) or (strategy not in BATTLE_MODES
                    and not (arena_store and strategy.startswith("arena:"))):
                raise ValueError(f"请选择 Bot {index} 的有效策略。")
            configs.append(BotConfig(
                strategy,
                distribution(bot.get("role"), ROLE_PRESET, f"Bot {index} 的角色"),
                distribution(bot.get("kit"), KIT_PRESET, f"Bot {index} 的仪器组"),
            ))
        save_report = data.get("save_report", False)
        if type(save_report) is not bool:
            raise ValueError("无效的对战报告保存选项。")
        deployment = None
        if arena_store:
            modes, specs = arena_store.resolve([bot.strategy for bot in configs])
            # Training may advance, and reclaim the previous checkpoint, during a long job.
            snapshots = {}
            for spec in specs.values():
                path = spec["weights"]
                if path not in snapshots:
                    try:
                        snapshots[path] = path.read_bytes()
                    except FileNotFoundError as error:
                        raise ValueError("模型已更新，请重试。") from error
                spec["checkpoint"] = snapshots[path]
            deployment = modes, specs
        return cls(matches, seed, tuple(configs), save_report, deployment)
