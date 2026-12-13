"""Bounded process pool for Python batch battles."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from itertools import islice
import logging
from multiprocessing import get_context
import os

from .reference import BattleTotals, match_seeds, play_matches, simulate_battle


BLOCK_SIZE = 256


def initialize_worker(factory, config):
    global worker_factory, worker_config
    worker_factory, worker_config = factory, config


def play_block(seeds):
    totals = BattleTotals(worker_config)
    play_matches(worker_factory, worker_config, seeds, totals)
    return totals


def available_workers():
    cores = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    return min(15, max(1, cores - 1))


def simulate_parallel(factory, config, *, stopped, progress, workers=None):
    if config.arena_specs:
        # Each spawned interpreter loads PyTorch and a full copy of every network.
        return simulate_battle(factory, config, stopped=stopped, progress=progress)
    if workers is None:
        workers = min(available_workers(), max(1, config.matches // (2 * BLOCK_SIZE)))
    if workers <= 1 or stopped():
        return simulate_battle(factory, config, stopped=stopped, progress=progress)

    totals = BattleTotals(config)
    seeds = match_seeds(config)
    blocks = iter(lambda: tuple(islice(seeds, BLOCK_SIZE)), ())
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                 initializer=initialize_worker, initargs=(factory, config)) as pool:
            pending = deque(pool.submit(play_block, block) for block in islice(blocks, workers))
            try:
                while pending and not stopped():
                    # Commit in seed order so a cancelled report is an exact prefix.
                    totals.merge(pending.popleft().result())
                    progress(totals.completed)
                    block = next(blocks, None)
                    if block and not stopped():
                        pending.append(pool.submit(play_block, block))
            finally:
                for future in pending:
                    future.cancel()
    except (BrokenProcessPool, OSError):
        if totals.completed:
            raise
        logging.warning("无法启动并行 Python 工作进程，改用单进程批跑。", exc_info=True)
        return simulate_battle(factory, config, stopped=stopped, progress=progress)
    return totals.report()
