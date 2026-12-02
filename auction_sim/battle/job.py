"""Batch job lifecycle and engine selection."""

import logging
from threading import Event, Lock
from time import perf_counter

from .native import NativeBattle, NativeUnavailable
from .reference import simulate_battle


class BattleJob:
    def __init__(self, config):
        self.config = config
        self.stop = Event()
        self.lock = Lock()
        self.status = "running"
        self.completed = 0
        self.report = None
        self.engine = None
        self.started = None
        self.elapsed = None

    def update_progress(self, completed):
        with self.lock:
            self.completed = completed

    def run(self, factory):
        callbacks = {"stopped": self.stop.is_set, "progress": self.update_progress}
        try:
            try:
                native = NativeBattle(factory, self.config)
            except NativeUnavailable as error:
                logging.warning("Python batch engine: %s", error)
                native = None
            with self.lock:
                self.engine = "native" if native else "python"
                self.started = perf_counter()
            report = native.run(**callbacks) if native else simulate_battle(factory, self.config, **callbacks)
        except Exception:
            logging.exception("Bot battle failed")
            with self.lock:
                self.elapsed = perf_counter() - self.started if self.started is not None else None
                self.status = "failed"
            return
        with self.lock:
            self.elapsed = perf_counter() - self.started
            self.report = report
            self.status = "complete" if self.completed == self.config.matches else "cancelled"

    def view(self):
        with self.lock:
            elapsed = self.elapsed
            if elapsed is None and self.started is not None:
                elapsed = perf_counter() - self.started
            return {"status": self.status, "matches": self.config.matches, "seed": self.config.seed,
                    "completed": self.completed, "report": self.report, "engine": self.engine, "elapsed": elapsed}
