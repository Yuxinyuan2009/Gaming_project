"""Four-seat arena jobs. Import PyTorch lazily so the normal lobby starts cheaply."""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import islice
import logging
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def initialize(folder, seed, source=None, noise=0.0):
    """Fresh or inherited network weights, always with a fresh optimizer."""
    from .policy import Policy

    return Policy(folder, seed, weights=source, clone=True, noise=noise).dump()


@lru_cache(maxsize=24)
def _room_policy(folder, weights, seed, revision):
    from .policy import Policy

    return Policy(folder, seed, weights=weights, clone=True)


class RoomController:
    def __init__(self, spec, rng):
        self.spec = spec
        self.rng = rng
        self.policy = None
        self.failed = False

    def act(self, view, memory):
        from bots.base import Bid, Pass, SkipInstrument, UseInstrument

        instrument = view["phase"] == "instrument"
        if not self.failed:
            try:
                choice, updated = self._predict(view, memory)
                if instrument:
                    if choice and choice - 1 not in view["tool_slots"]:
                        raise ValueError("模型选择了不可用的仪器。")
                    return (UseInstrument(choice - 1) if choice else SkipInstrument()), updated
                if choice and not view["minimum"] <= choice <= view["max_bid"]:
                    raise ValueError("模型报价超出合法范围。")
                return (Bid(choice) if choice else Pass()), updated
            except Exception as error:
                if "checkpoint" in self.spec:  # An invalid policy invalidates the entire four-bot report.
                    raise
                name = view["players"][view["you"]]["name"]
                logging.getLogger(__name__).exception("Room model failed on %s", name)
                if view["round"] == 1:
                    raise ValueError(f"{name} 首轮决策失败，请房主更换策略并重新准备。") from error
                self.failed = True
        # Human bids already committed in previous rounds must still settle.
        return (SkipInstrument() if instrument else Pass()), None

    def _predict(self, view, memory):
        import torch
        from arena_obs import batch_view
        from .policy import seeded

        if self.policy is None:
            folder, weights = Path(self.spec["folder"]), Path(self.spec["weights"])
            if "checkpoint" in self.spec:
                from io import BytesIO
                from .policy import Policy

                self.policy = Policy(folder, self.spec["seed"], weights=BytesIO(self.spec["checkpoint"]), clone=True)
            else:
                # New rooms see an updated checkpoint while an existing game keeps its own version.
                self.policy = _room_policy(folder, weights, self.spec["seed"], weights.stat().st_mtime_ns)
        one = batch_view(view)
        batch = {key: data if key in ("owners", "items") else data[0] for key, data in one.items()}
        with seeded(self.rng.getrandbits(64)), torch.inference_mode():
            _, out = self.policy.decide(batch, memory)
            return out["action"].item(), out.get("memory")


def room_controller(spec, rng):
    if spec.get("builtin"):
        from bots.controllers import build_controllers
        return build_controllers([0], [spec["builtin"]], None, rng, None, None, {})[0]
    return RoomController(spec, rng)


@lru_cache(maxsize=1)
def _warehouse_factory():
    from warehouse import WarehouseFactory

    return WarehouseFactory()


@lru_cache(maxsize=1)
def _valuation_table(factory):
    """Precompute the reference bot's prior for all attainable clue combinations."""
    import numpy as np
    from arena_obs import CATEGORIES, QUALITY_IDS
    from bots.valuation import BotStrategy
    from effects import CATEGORY

    # Each axis reserves index -1 for the hidden attribute. No real item indices
    # are used at inference, including when different items have the same price.
    prices = np.unique([-1, *(item.value for item in factory.items)])
    values = np.zeros((max(i.width for i in factory.items) + 2,
                       max(i.height for i in factory.items) + 2,
                       len(QUALITY_IDS) + 1, len(CATEGORIES) + 1, len(prices), 2))
    for item in factory.items:
        for width, height in ((-1, -1), (item.width, item.height)):
            for q in (-1, QUALITY_IDS.index(item.quality)):
                for c in (-1, CATEGORIES.index(item.category)):
                    for price in (-1, item.value):
                        mean, area = BotStrategy.clue_means(
                            factory, None, None if q < 0 else item.quality,
                            None if c < 0 else CATEGORY[item.category], None if price < 0 else price,
                            None if width < 0 else width, None if height < 0 else height)
                        values[width, height, q, c, prices.searchsorted(price)] = (
                            mean if price < 0 else price, area if width < 0 else width * height)
    return prices, values


class Builtin:
    """Feed only revealed C++ observations to the original Python strategies."""

    def __init__(self, mode, factory):
        from bots.controllers import build_controllers
        from bots.fixed_bid import FixedBidStrategy

        self.fixed = tuple(FixedBidStrategy(i) for i in range(4)) if mode == "fixed" else None
        self.strategy = build_controllers([0], [mode], factory, Random(0), None, None, {})[0].strategy
        if not self.fixed:
            self.prices, self.priors = _valuation_table(factory)

    def _summaries(self, batch):
        import numpy as np

        items, owners = batch["items"], batch["owners"]
        width, height, quality, category, price, item = items[:, 2:8].T
        prior = self.priors[width, height, quality, category, self.prices.searchsorted(price)]
        fields = prior[:, 0], prior[:, 1], np.maximum(price, 0), price >= 0, width >= 0, item >= 0
        return [np.bincount(owners, weights=field, minlength=len(batch["dense"])).tolist() for field in fields]

    def actions(self, batch, seats, rng, *, room_rngs=None):
        from arena_obs import KITS
        from bots.valuation import VisibleFacts
        from game import MAX_BID

        if not self.fixed:
            prior, area, known, prices, outlines, identities = self._summaries(batch)
            history = batch["bids"].tolist()
            offsets = batch["owners"].searchsorted(range(len(seats) + 1))
        result = []
        for i, row in enumerate(batch["dense"].tolist()):
            if room_rngs is not None:
                rng = room_rngs[seats[i] // 4]
            turn = int(row[2])
            kit = KITS[int(row[5])]
            view = dict(round=turn, ready=True, minimum=int(batch["minimum"][i]),
                        tool_slots=[j for j, enabled in enumerate(row[15:23]) if enabled])
            if self.fixed:
                strategy = self.fixed[seats[i] % 4]
            else:
                strategy = self.strategy
                facts = VisibleFacts(prior[i], area[i], int(known[i]), int(prices[i]), int(row[66]),
                                     tuple(row[60:66]), int(outlines[i]), int(identities[i]))
                view.update(you=0, visible=batch["items"][offsets[i]:offsets[i + 1]], facts=facts,
                            lot_count=int(row[7]) if row[7] >= 0 else None,
                            lot_area=int(row[8]) if row[8] >= 0 else None,
                            history=[{"bids": bids} for bids in history[i][max(0, turn - 4):turn - 1]])
            if row[1]:
                slot = strategy.choose_instrument(view, kit, rng)
                result.append(0 if slot is None else slot + 1)
            else:
                result.append(strategy.choose_bid(view, MAX_BID, rng))
        return result


def _select(obs, seats, offsets, builtin=None):
    """Project active seats, rebasing sparse owner indices into this model's own batch."""
    import numpy as np

    if builtin:
        keys = ("dense", "minimum", "bids")
    else:
        keys = (key for key in obs if key not in ("items", "owners"))
    batch = {}
    for key in keys:
        data = obs[key]
        batch[key] = data.reshape(-1, *data.shape[2:])[seats]
    if builtin and builtin.fixed:
        return batch
    starts = offsets[seats]
    counts = offsets[seats + 1] - starts
    owners = np.repeat(np.arange(len(seats), dtype=np.int64), counts)
    # Sparse rows are sorted by seat. Gather only those belonging to this model.
    indices = (starts - counts.cumsum() + counts)[owners] + np.arange(len(owners))
    batch["owners"] = owners
    batch["items"] = obs["items"][indices]
    return batch


class Runtime:
    """One mutable model per ID, one optimizer step per completed run."""

    def __init__(self, specs, device="cpu", threads=1):
        from auction_engine import AuctionEnvironment

        self.device = device
        factory = _warehouse_factory()
        self.policies = {}
        self.builtins = {}
        self.environment = lru_cache(maxsize=2)(lambda size: AuctionEnvironment(size, factory))
        if any(not spec.get("builtin") for spec in specs.values()):
            import torch
            from .policy import Policy

            if threads:
                torch.set_num_threads(threads)
            for name, spec in specs.items():
                if not spec.get("builtin"):
                    self.policies[name] = Policy(spec["folder"], spec["seed"], device, spec["weights"])
        for name, spec in specs.items():
            if spec.get("builtin"):
                self.builtins[name] = Builtin(spec["builtin"], factory)

    def dump(self, name):
        return self.policies[name].dump()

    def run(self, lineups, seed, train_ids, parallel):
        """Play complete episodes with frozen opponents, then update all learners together."""
        from contextlib import nullcontext

        if parallel < 1:
            raise ValueError("并行房间数必须大于零。")
        totals = getattr(lineups, "counts", None)
        if totals is None:
            totals = Counter(name for row in lineups for name in row)
        if set(totals) - self.policies.keys() - self.builtins.keys():
            raise ValueError("对战席位中含未知 Bot。")
        learners = set(train_ids) & totals.keys() & self.policies.keys()
        for name in totals:
            if name in self.policies:
                self.policies[name].begin(name in learners)
        if self.policies:
            from .policy import seeded
        seeds = Random(seed)
        action_seeds = Random(seed ^ 0xC08A3F59)
        schedule = iter(lineups)
        for start in range(0, len(lineups), parallel):
            batch = list(islice(schedule, parallel))
            if len(batch) != min(parallel, len(lineups) - start):
                raise ValueError("赛程局数与计划不一致。")
            pairs = [(seeds.getrandbits(64), seeds.getrandbits(64)) for _ in batch]
            context = seeded(action_seeds.getrandbits(64), self.device) if self.policies else nullcontext()
            with context:
                records = self._play(batch, pairs, learners, totals, action_seeds)
                if start + len(batch) == len(lineups):
                    for name in sorted(learners):
                        self.policies[name].update()
            yield from records
            del records

    def _play(self, lineups, pairs, learners, totals, rng):
        import numpy as np
        from arena_obs import KITS, ROLES_IDX

        if self.policies:
            import torch

        count = len(lineups)
        env = self.environment(count)
        obs = env.reset_sparse(seed_pairs=pairs)
        positions = defaultdict(list)
        for room, lineup in enumerate(lineups):
            if len(lineup) != 4:
                raise ValueError("每个房间需要四个 Bot。")
            for seat, name in enumerate(lineup):
                positions[name].append(room * 4 + seat)
        positions = {name: np.array(seats, dtype=np.int64) for name, seats in positions.items()}
        trajectories = defaultdict(list)
        memories = {}
        finished = np.zeros(count, dtype=bool)
        net = np.zeros((count, 4), dtype=np.int64)
        records = [None] * count
        while not finished.all():
            active = obs["dense"][:, :, 0].astype(bool)
            active[finished] = False
            offsets = np.searchsorted(obs["owners"], np.arange(count * 4 + 1))
            actions = np.zeros((count, 4), dtype=np.int64)
            pending = []
            for name, seats in positions.items():
                rows = np.flatnonzero(active.ravel()[seats])
                if not len(rows):
                    continue
                selected = seats[rows]
                builtin = self.builtins.get(name)
                view = _select(obs, selected, offsets, builtin)
                if builtin:
                    actions.ravel()[selected] = builtin.actions(view, selected, rng)
                    continue
                policy = self.policies[name]
                previous, memory = memories.get(name, (None, None))
                keep = None
                if memory is not None and len(previous) != len(rows):
                    keep = previous.searchsorted(rows)
                with torch.set_grad_enabled(name in learners):
                    inputs, out = policy.decide(view, memory, keep)
                memories[name] = rows, out.get("memory")
                pending.append((selected, out["action"]))
                if name in learners:
                    row_ids = torch.as_tensor(rows, device=self.device)
                    if policy.custom_loss:
                        trajectories[name].append(dict(rows=row_ids, obs=inputs, out=out))
                    else:
                        # Keep only the differentiable outputs. Backward retains any tensors it needs.
                        fields = {k: out[k] for k in ("log_prob", "value", "entropy") if k in out}
                        trajectories[name].append(dict(rows=row_ids, out=fields))
            if pending:
                # Transfer a single action buffer back to the CPU even with several CUDA policies.
                targets, result = zip(*pending)
                actions.ravel()[np.concatenate(targets)] = torch.cat(result).cpu().numpy()
            obs, rewards, done, metrics = env.step_sparse(actions)
            for index in np.flatnonzero(done & ~finished):
                net[index] = rewards[index]
                record = {key: value[index].tolist() for key, value in metrics.items()}
                record["players"] = list(lineups[index])
                record["net"] = rewards[index].tolist()
                record["roles"] = [ROLES_IDX[role] for role in record["roles"]]
                record["kits"] = [KITS[kit] for kit in record["kits"]]
                if record["winner"] < 0:
                    record["winner"] = None
                records[index] = record
            finished |= done
        for name, steps in trajectories.items():
            self.policies[name].accumulate(steps, net.ravel()[positions[name]], totals[name])
        return records
