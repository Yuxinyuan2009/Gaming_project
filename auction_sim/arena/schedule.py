"""Deterministic schedules, indexed by completed batch so resuming needs no replay."""

from collections import Counter
from math import comb, gcd
from random import Random

CHART_KINDS = ("train", "solo", "rollback")
DEFAULT_CHART_INTERVAL = 100_000


class MatchBatch:
    """Replay a seed-derived lineup stream. Only the parallel chunk lives in memory."""

    def __init__(self, count, generate, totals=None):
        self.count = count
        self.generate = generate
        self.counts = totals or Counter(key for lineup in generate() for key in lineup)

    def __len__(self):
        return self.count

    def __iter__(self):
        return iter(self.generate())


def number(data, field, default, low=1, high=1_000_000_000):
    result = data.get(field, default)
    if type(result) is not int or not low <= result <= high:
        raise ValueError(f"{field} 应为 {low}–{high} 的整数。")
    return result


def chart_interval(data):
    return number(data, "chartInterval", DEFAULT_CHART_INTERVAL, high=2**53 - 1)


def members(world, pool):
    return [key for key, bot in world["bots"].items()
            if bot["pool"] == "active" or (pool == "lab" and bot["pool"] == "lab")]


def configure(world, data):
    kind = data.get("kind")
    if kind not in ("train", "evaluate", "solo", "robust", "rollback"):
        raise ValueError("请选择训练或评估任务。")
    pool = "active" if kind == "rollback" else data.get("pool", "active")
    mode = data.get("mode", "all")
    device = data.get("device", "cpu")
    if pool not in ("active", "lab") or mode not in ("all", "random") or device not in ("cpu", "cuda"):
        raise ValueError("模型池、赛程或设备无效。")
    roster = members(world, pool)
    n = len(roster)
    if n < 4 and kind != "rollback":
        raise ValueError("至少需要四个不同的 Bot。")
    c = number(data, "c", 256, high=10_000_000)
    random_pool = kind in ("train", "evaluate") and mode == "random"
    if random_pool and "totalGames" in data:
        total = number(data, "totalGames", None, high=2**53 - 1)
        k = (total + c - 1) // c
    else:
        # Older clients supply c and k instead of an exact game budget.
        k = 1 if kind == "evaluate" and mode == "all" else number(data, "k", 1)
        total = c * k
    config = dict(kind=kind, pool=pool, mode=mode, device=device, c=c, k=k,
                  seed=number(data, "seed", 42, 0, 2**53 - 1),
                  parallel=number(data, "parallel", 256, high=65536),
                  threads=number(data, "threads", 4, high=256),
                  autoEval=bool(data.get("autoEval") and kind in ("train", "solo")))
    if random_pool:
        config["totalGames"] = total
    if kind in CHART_KINDS:
        config["chartInterval"] = chart_interval(data)
    if config["autoEval"]:
        config["evalGames"] = number(data, "evalGames", c, high=2**53 - 1)
    eligible = [key for key in roster if world["bots"][key]["pool"] == pool]
    trainable = [key for key in eligible if not world["bots"][key]["frozen"]]
    if kind == "train" and not trainable:
        raise ValueError("当前只有冻结模型，请先上传可训练模型或解除冻结。")
    if not eligible and kind != "rollback":
        raise ValueError("所选模型池为空。")
    target = data.get("target")
    if kind == "solo" and target not in trainable:
        raise ValueError("请选择本池中可训练的 Bot。")
    if kind in ("solo", "rollback", "robust"):
        config["target"] = target
    if kind in ("train", "evaluate") and mode == "all":
        total *= comb(n, 4)
    if kind in ("robust", "rollback"):
        test = number(data, "testGames", c, high=10_000_000)
        config["testGames"] = test
        if kind == "robust":
            challenger = data.get("challenger", "auto")
            init = data.get("init", "copy")
            if target != "all" and target not in eligible:
                raise ValueError("请选择本池中要测试的目标。")
            targets = eligible if target == "all" else [target]
            if init not in ("copy", "random"):
                raise ValueError("挑战者初始化方式无效。")
            candidates = [key for key in roster if not world["bots"][key]["builtin"]
                          and not world["bots"][key].get("singleton")]
            pairs = []
            for i, key in enumerate(targets):
                allowed = [other for other in candidates if key != other]
                if not allowed:
                    raise ValueError(f"测试 {key} 需要另一个可训练模型作为挑战者。")
                if challenger != "auto" and challenger not in candidates:
                    raise ValueError("挑战者必须是可训练架构。")
                source = challenger if challenger in allowed else allowed[i % len(allowed)]
                pairs.append([key, source])
            strict = bool(data.get("strict"))
            config.update(init=init, challenger=challenger, pairs=pairs, strict=strict)
            total = len(pairs) * ((2 if strict else 1) * c * k + 2 * test)
        else:
            bot = world["bots"].get(target)
            if not bot or bot["builtin"] or bot["frozen"] or bot["pool"] == "lab":
                raise ValueError("请选择正式池或废弃池中的可训练 Bot。")
            start = number(data, "start", 0, 0, world["generation"])
            generations = [entry["generation"] for entry in world["history"]
                           if entry["generation"] >= start and len(entry["roster"]) >= 4
                           and set(entry["ranking"]) - set(entry["retired"])]
            if not generations:
                raise ValueError("该代尚无可用的进化前快照。")
            config.update(start=start, generations=generations)
            total = len(generations) * (k * c + 2 * test)
    if total + config.get("evalGames", 0) > 2**53 - 1:
        raise ValueError("总局数超出网页可精确显示的范围。")
    return config, roster, total


def balanced_seats(players, count, rng):
    order = list(players)
    for i in range(count):
        if i % 4 == 0:
            rng.shuffle(order)
        offset = i % 4
        yield tuple(order[offset:] + order[:offset])


def rank_group(roster, rank):
    # Unrank a lexicographic combination without materializing millions of tuples.
    result = []
    for index, name in enumerate(roster):
        skipped = comb(len(roster) - index - 1, 3 - len(result))
        if rank < skipped:
            result.append(name)
            if len(result) == 4:
                return result
        else:
            rank -= skipped
    raise ValueError("组合序号越界。")


class Schedule:
    def __init__(self, roster, config):
        self.roster = roster
        self.config = config
        self.round = -1
        self.count = comb(len(roster), 4)

    def group(self, step):
        epoch, index = divmod(step, self.count)
        if epoch != self.round:
            rng = Random(f"{self.config['seed']}:groups:{epoch}")
            self.names = self.roster.copy()
            if self.count <= 100000:
                self.order = list(range(self.count))
                rng.shuffle(self.order)
            else:
                # A shuffled roster plus a coprime stride visits every tuple
                # once without allocating an array of size C(n,4).
                rng.shuffle(self.names)
                self.first = rng.randrange(self.count)
                self.stride = rng.randrange(1, self.count)
                while gcd(self.stride, self.count) != 1:
                    self.stride = rng.randrange(1, self.count)
            self.round = epoch
        rank = (self.order[index] if self.count <= 100000
                else (self.first + index * self.stride) % self.count)
        return rank_group(self.names, rank)

    def batch(self, step):
        cfg = self.config
        if cfg["kind"] == "solo" or cfg["mode"] == "all":
            team = self.group(step) if cfg["kind"] != "solo" else self.solo(step)
            return MatchBatch(cfg["c"], lambda: balanced_seats(team, cfg["c"], Random(step + cfg["seed"])),
                              dict.fromkeys(team, cfg["c"]))
        size = cfg["c"]
        if "totalGames" in cfg:
            size = min(size, cfg["totalGames"] - step * size)
        if size <= 0:
            raise IndexError("超出计划局数。")
        return MatchBatch(size, lambda: self.random_matches(step, size))

    def solo(self, step):
        cfg = self.config
        rng = Random(f"{cfg['seed']}:solo:{step}")
        target = cfg["target"]
        return [target, *rng.sample([key for key in self.roster if key != target], 3)]

    def random_matches(self, step, size):
        sample = Random(f"{self.config['seed']}:seats:{step}").sample
        for _ in range(size):
            yield tuple(sample(self.roster, 4))
