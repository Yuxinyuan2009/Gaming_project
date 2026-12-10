"""Bounded, ordered Python process pool for independent training matches."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from multiprocessing import get_context

from battle.parallel import available_workers


def initialize(factory):
    global worker_factory
    worker_factory = factory


def run_block(task, block, args):
    return task(worker_factory, block, *args)


class TrainingPool:
    def __init__(self, factory, workers, workload):
        self.factory = factory
        self.workers = workers if workers is not None else min(available_workers(), max(1, workload // 128))
        self.executor = None

    def __enter__(self):
        if self.workers > 1:
            self.executor = ProcessPoolExecutor(max_workers=self.workers, mp_context=get_context("spawn"),
                                                initializer=initialize, initargs=(self.factory,))
        return self

    def __exit__(self, *_):
        if self.executor is not None:
            self.executor.shutdown(cancel_futures=True)

    def blocks(self, task, cases, *args, size=128):
        cases = iter(cases)
        blocks = iter(lambda: tuple(islice(cases, size)), ())
        if self.executor is None:
            for block in blocks:
                yield task(self.factory, block, *args)
            return
        pending = deque(self.executor.submit(run_block, task, block, args)
                        for block in islice(blocks, 2 * self.workers))
        try:
            while pending:
                result = pending.popleft().result()
                block = next(blocks, None)
                if block is not None:
                    pending.append(self.executor.submit(run_block, task, block, args))
                yield result
        finally:
            for future in pending:
                future.cancel()
