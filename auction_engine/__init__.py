"""C++20 batch auctions with a NumPy boundary for external policies."""

from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from itertools import accumulate, chain
from hashlib import sha256
from math import prod
from pathlib import Path
import os
import platform
from shutil import which
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SIMULATOR = HERE.parent / "auction_sim"
if str(SIMULATOR) not in sys.path:
    sys.path.insert(0, str(SIMULATOR))

from battle.config import KIT_PRESET, ROLE_PRESET
from arena_obs import EXTRA, METRICS, SEAT_METRICS, TOOL_IDS
from effects import CATEGORY, PACKS, PUBLIC_CARDS, QUALITY
from game import ENTRY_FEE, MAX_BID, RATIOS
from warehouse import WarehouseFactory


@lru_cache(maxsize=1)
def native():
    try:
        import pybind11
    except ModuleNotFoundError:
        deps = SIMULATOR / "build" / "deps"
        if not (deps / "pybind11").is_dir():
            raise
        sys.path.append(str(deps))
        import pybind11

    sources = [HERE / filename for filename in ("bindings.cpp", "auction.h", "evaluate.h", "battle_rng.h",
                                                "arena_stats.h", "__init__.py")]
    platform_key = (sys.platform, platform.machine(), platform.libc_ver(), pybind11.__version__)
    digest = sha256(b"".join(path.read_bytes() for path in sources) + repr(platform_key).encode())
    folder = SIMULATOR / "build" / digest.hexdigest()[:16]
    output = folder / ("_auction_batch" + sysconfig.get_config_var("EXT_SUFFIX"))
    if not output.exists():
        msvc = which("cl") if os.name == "nt" else None
        compiler = msvc or which("g++") or which("clang++")
        if not compiler:
            raise RuntimeError("Batch training needs a C++20 compiler (MSVC, g++, or clang++).")
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as temp:
            target = Path(temp) / output.name
            include = [pybind11.get_include(), sysconfig.get_path("include")]
            libraries = Path(sys.base_prefix) / "libs"
            if msvc:
                command = [msvc, "/nologo", "/std:c++20", "/O2", "/fp:strict", "/EHsc", "/LD",
                           *("/I" + path for path in include), str(sources[0]),
                           "/link", "/OUT:" + str(target), "/LIBPATH:" + str(libraries)]
            else:
                command = [compiler, "-std=c++20", "-O3", "-ffp-contract=off", "-shared", "-fvisibility=hidden",
                           *("-I" + path for path in include), str(sources[0]), "-o", str(target)]
                if os.name == "nt":
                    version = f"{sys.version_info.major}{sys.version_info.minor}"
                    command += ["-static", "-L" + str(libraries), f"-lpython{version}"]
                else:
                    command += ["-fPIC"]
                    if sys.platform == "darwin":
                        command += ["-undefined", "dynamic_lookup"]
                    elif sys.platform.startswith("linux"):
                        command += ["-static-libstdc++"]
            subprocess.run(command, check=True, cwd=temp)
            target.replace(output)
    spec = spec_from_file_location("_auction_batch", output)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def settings(factory):
    categories = sorted(CATEGORY)
    qualities = tuple(QUALITY)
    fields = {"quality": 1, "shape": 2, "full": 31, "count": 0, "cells": 1, "avg": 2, "total": 3}

    def tool(entry):
        label, kind, count, target, fee = entry
        if target in categories:
            group, key = 3, categories.index(target)
        elif target in qualities:
            group, key = 4, qualities.index(target)
        elif isinstance(target, int):
            group, key = 5, target
        else:
            group, key = ("all", "largest", "top").index(target), 0
        return fields[kind], count, group, key, fee, TOOL_IDS[label]

    return dict(items=[(qualities.index(item.quality), categories.index(item.category),
                        item.width, item.height, item.value) for item in factory.items],
                item_cdf=factory.item_cdf, thresholds=factory.thresholds, threshold_cdf=factory.threshold_cdf,
                roles=list(accumulate(ROLE_PRESET.values())), kits=list(accumulate(KIT_PRESET.values())),
                cards=[(fields[kind], qualities.index(q) if q else -1) for kind, q in PUBLIC_CARDS],
                tools=[[tool(entry) for entry in PACKS[key][1]] for key in KIT_PRESET],
                shuffle=factory.shuffle, entry_fee=ENTRY_FEE, max_bid=MAX_BID,
                ratios=list(chain.from_iterable(RATIOS)))


class AuctionEnvironment:
    """Each step consumes one int64 action per seat. Finished rooms reset automatically."""

    def __init__(self, num_envs, factory=None):
        self.batch = native().Batch(num_envs, settings(factory or WarehouseFactory()))

    def reset(self, seed=0, *, seed_pairs=()):
        return self.batch.reset(seed, seed_pairs)

    def step(self, actions):
        return self.batch.step(actions)

    @staticmethod
    def _view(batch):
        dense, extra, items, owners = batch
        obs = dict(dense=dense, items=items, owners=owners)
        start = 0
        for key, shape in EXTRA.items():
            end = start + prod(shape)
            obs[key] = extra[..., start:end].reshape(*extra.shape[:2], *shape)
            start = end
        return obs

    def reset_sparse(self, seed=0, *, seed_pairs=(), loadouts=()):
        """Begin a finite batch. Optional loadouts are [room, seat, (role, kit)]."""
        return self._view(self.batch.reset_sparse(seed, seed_pairs, loadouts))

    def step_sparse(self, actions):
        """Settled rooms stay done; rewards and privileged metrics fire exactly once."""
        batch, reward, done, result = self.batch.step(actions, True)
        metrics = {key: result[:, i] for i, key in enumerate(METRICS)}
        for i, key in enumerate(SEAT_METRICS):
            start = len(METRICS) + i * 4
            metrics[key] = result[:, start:start + 4]
        return self._view(batch), reward, done, metrics

    def step_arena(self, actions):
        """Private finite-batch path. Terminal rows persist in lineup order until reset."""
        batch, net, done, results = self.batch.step(actions, True, True)
        return self._view(batch), net, done, results

    def fork(self, rooms):
        """Clone selected active rooms before applying alternative bids."""
        other = type(self).__new__(type(self))
        other.batch = self.batch.fork(rooms)
        return other
