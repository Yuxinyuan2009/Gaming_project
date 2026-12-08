"""Batch job lifecycle and engine selection."""

from dataclasses import asdict
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from time import perf_counter

from .native import NativeBattle, NativeUnavailable
from .reference import simulate_battle


class BattleJob:
    def __init__(self, config, report_path=None):
        self.config = config
        self.report_path = report_path
        self.stop = Event()
        self.lock = Lock()
        self.status = "running"
        self.completed = 0
        self.report = None
        self.report_saved = False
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
            status = "complete" if report["completed"] == self.config.matches else "cancelled"
            elapsed = perf_counter() - self.started
            if self.report_path and report["completed"]:
                self.save_report(report, status, elapsed)
        except Exception:
            logging.exception("Bot battle failed")
            with self.lock:
                self.elapsed = perf_counter() - self.started if self.started is not None else None
                self.status = "failed"
            return
        with self.lock:
            self.elapsed = elapsed
            self.report = report
            self.status = status
            self.report_saved = bool(self.report_path and report["completed"])

    def save_report(self, report, status, elapsed):
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.report_path.parent) as folder:
            pending = Path(folder) / self.report_path.name
            payload = {"config": asdict(self.config), "status": status,
                       "engine": self.engine, "elapsed": elapsed, "report": report}
            pending.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            pending.replace(self.report_path)

    def view(self):
        with self.lock:
            elapsed = self.elapsed
            if elapsed is None and self.started is not None:
                elapsed = perf_counter() - self.started
            return {"status": self.status, "matches": self.config.matches, "seed": self.config.seed,
                    "completed": self.completed, "report": self.report, "engine": self.engine, "elapsed": elapsed,
                    "report_ready": self.report_saved}
