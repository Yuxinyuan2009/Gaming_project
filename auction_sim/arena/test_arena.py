"""Regression coverage for scheduling, checkpoint recovery and evolution."""

from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from importlib.util import find_spec

from .management import enqueue, evolve, manage_bot, upload, view
from .metrics import score
from .schedule import Schedule
from .store import Store
from .test_runner import NATIVE, PROBE, load
from .transfer import export_zip, restore_zip
from .worker import run


class ScheduleTest(TestCase):
    def test_complete_epoch_and_random_replay(self):
        names = list("ABCDEFG")
        schedule = Schedule(names, dict(kind="train", mode="all", seed=1, c=4))
        for epoch in range(2):
            seen = set()
            for index in range(schedule.count):
                rows = list(schedule.batch(epoch * schedule.count + index, {}))
                self.assertEqual(len(set(row[0] for row in rows)), 4)
                self.assertEqual(len({tuple(sorted(row)) for row in rows}), 1)
                seen.add(tuple(sorted(rows[0])))
            self.assertEqual(seen, set(combinations(names, 4)))
        random = Schedule(names, dict(kind="train", mode="random", c=13, group=3, participants=5, seed=23))
        played = {}
        for step in range(8):
            before = played.copy()
            batch = random.batch(step, played)
            self.assertEqual(len(batch), 13)
            self.assertEqual(sum(batch.counts.values()), 13 * 4)
            self.assertEqual(list(batch), list(random.batch(step, before)))
            self.assertEqual(played, before)
            self.assertTrue(all(len(set(row)) == 4 for row in batch))
            self.assertLessEqual(len(batch.counts), 5)
        self.assertEqual(sum(played.values()), 13 * 8 * 4)

    def test_score(self):
        report = dict(mean=100, spread=30)
        weights = dict(stability=.5, robustness=.25)
        self.assertEqual(score(report, weights, 20), 80)
        self.assertEqual(score(report, weights, -20), 85)


@skipUnless(NATIVE and find_spec("torch") and find_spec("numpy"), "需要训练依赖")
class LifecycleTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name)
        self.store = Store(path / "start")
        self.other = Store(path / "new-host")
        upload(self.store, dict(owner=1, name="Probe", pool="active", count=2,
                                files={"model.py": PROBE, "config.json": '{"amount": 333333}'}))

    def test_resume_and_erase(self):
        import torch

        with self.store.edit() as (_, world):
            job = enqueue(world, dict(kind="train", mode="random", c=7, group=2, k=3,
                                      seed=9, parallel=4, threads=1))
            job["status"] = "running"
            job["request"] = "pause"
        run(self.store, job["id"])
        self.assertEqual(self.store.load()["jobs"][0]["done"], 7)
        restore_zip(self.other, export_zip(self.store))
        for store in (self.store, self.other):
            with store.edit() as (_, world):
                task = world["jobs"][0]
                self.assertEqual(task["status"], "paused")
                task.update(status="running", request=None)
            run(store, job["id"])
            self.assertEqual(store.load()["trainingGames"], 21)
        for name in ("1-1-1", "1-1-2"):
            left, right = [load((s.weights / s.load()["bots"][name]["weight"]).read_bytes())
                           for s in (self.store, self.other)]
            self.assertEqual(left.pop("optimizer_type"), "Adam")
            self.assertEqual(right.pop("optimizer_type"), "Adam")
            torch.testing.assert_close(left, right, rtol=0, atol=0)
            self.assertEqual(view(self.store, "bot", {"id": name}), view(self.other, "bot", {"id": name}))
        with self.store.edit() as (db, world):
            manage_bot(db, world, dict(action="delete", id="1-1-2"))
        self.assertNotIn("1-1-2", str(view(self.store, "state", {})))

    def test_evaluation_snapshot_and_temporary_challenger(self):
        before = self.store.load()["bots"]
        for kind in ("evaluate", "robust"):
            with self.store.edit() as (_, world):
                job = enqueue(world, dict(kind=kind, c=2, seed=1, threads=1, target="1-1-1",
                                          strict=True, challenger="1-1-2", testGames=2))
                job["status"] = "running"
            run(self.store, job["id"])
        after = self.store.load()["bots"]
        for key, bot in after.items():
            self.assertEqual(bot["weight"], before[key]["weight"])
            self.assertEqual(bot["reports"]["active"]["n"], 20)
        self.assertEqual(len(after["1-1-1"]["robust"]), 1)
        with self.store.edit() as (db, world):
            self.assertFalse(db.execute("SELECT key FROM records WHERE key LIKE 'pending/%'").fetchall())
            evolve(self.store, world, dict(remove=1, top=1, copies=1, mode="copy"))
        world = self.store.load()
        self.assertEqual(world["generation"], 1)
        snapshot = world["history"][0]
        self.assertEqual(len(snapshot["roster"]), len(before))
        self.assertEqual(world["bots"][snapshot["retired"][0]]["death"], 1)
        self.assertEqual(world["bots"][snapshot["born"][0]]["birth"], 1)
