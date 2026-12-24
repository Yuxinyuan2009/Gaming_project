"""本地评测的赛程、计分和任务互斥回归测试。"""
from collections import Counter
from itertools import combinations
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from unittest import TestCase
from unittest.mock import patch

from . import league
from .league import Benchmark, match_batches, plan
from .store import Store


class LeagueTest(TestCase):
    ids = list("abcdef")

    def test_balanced(self):
        cfg = plan(dict(ids=self.ids, mode="all", seed=0, games=619), self.ids)
        games = [row for batch in match_batches(cfg) for row in batch]
        self.assertEqual(len(games), 600)
        self.assertEqual(Counter(tuple(sorted(row)) for row in games),
                         dict.fromkeys(combinations(self.ids, 4), 40))
        for seat in zip(*games):
            self.assertEqual(Counter(seat), dict.fromkeys(self.ids, 100))

    def test_seed_and_validation(self):
        data = dict(ids=self.ids, mode="random", seed=None, games=513)
        cfg = plan(data, self.ids)
        data.update(ids=self.ids[::-1], seed=cfg["seed"])
        replay = plan(data, self.ids)
        schedule = [list(batch) for batch in match_batches(cfg)]
        self.assertEqual(schedule, [list(batch) for batch in match_batches(replay)])
        self.assertEqual(list(map(len, schedule)), [256, 256, 1])
        self.assertTrue(all(len(set(row)) == 4 for batch in schedule for row in batch))
        for bad in [dict(ids=self.ids[:3]), dict(ids=["a"] * 4), dict(seed=-1),
                    dict(games=0), dict(mode="all", games=59)]:
            with self.assertRaises(ValueError):
                plan({**data, **bad}, self.ids)

    def test_exclusive_pause_stop(self):
        entered, release = Event(), Event()

        def evaluate(*args):
            entered.set()
            release.wait(10)

        with TemporaryDirectory() as folder, patch.object(Benchmark, "evaluate", evaluate):
            arena = Benchmark(Store(folder))
            data = dict(action="start", ids=["bot:" + key for key in arena.store.load()["bots"]],
                        mode="random", games=1, seed=0)
            with patch.object(league, "Runtime"):
                arena.control(data)
                try:
                    self.assertTrue(entered.wait(10))
                    arena.control(dict(action="pause"))
                    with self.assertRaises(ValueError):
                        arena.control(data)
                    arena.control(dict(action="stop"))
                    with self.assertRaises(ValueError):
                        arena.control(data)
                finally:
                    release.set()
                self.wait_for(arena, "stopped")

    def wait_for(self, arena, status):
        deadline = monotonic() + 60
        while arena.busy() and monotonic() < deadline:
            sleep(.02)
        self.assertEqual(arena.snapshot()["status"], status, arena.snapshot().get("error"))

    def test_pause_excludes_wait(self):
        arena = Benchmark(None)
        arena.active_since = 10
        arena.state.update(status="pausing", names={})
        cfg = dict(roster=[])
        with patch.object(league, "monotonic", return_value=15) as clock, \
                patch.object(league, "play_batches", return_value=[(None, None)]):
            def resume():
                clock.return_value = 100
                self.assertEqual(arena.snapshot()["elapsed"], 5)
                arena.control(dict(action="resume"))
                clock.return_value = 103
                arena.stop.set()

            with patch.object(arena.pause, "wait", side_effect=resume):
                arena.evaluate(None, cfg, {})
            self.assertEqual(arena.snapshot()["elapsed"], 8)

    def test_engine_and_replay(self):
        with TemporaryDirectory() as folder:
            arena = Benchmark(Store(folder))
            ids = ["bot:" + key for key in arena.store.load()["bots"]]
            data = dict(action="start", ids=ids, mode="all", games=12, seed=42)
            arena.control(data)
            self.wait_for(arena, "completed")
            rows = arena.snapshot()["rows"]
            self.assertEqual([r["n"] for r in rows], [12] * 4)
            self.assertTrue(all(r["score"] == r["mean"] for r in rows))
            arena.control(data)
            self.wait_for(arena, "completed")
            self.assertEqual(arena.snapshot()["rows"], rows)
