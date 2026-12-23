"""Regression coverage for scheduling, checkpoint recovery and evolution."""

from itertools import combinations
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
from importlib.util import find_spec

from .management import control, enqueue, evolve, manage_bot, upload, view
from .metrics import score
from .schedule import Schedule, configure
from .store import Store, initial_world
from .test_runner import NATIVE, PROBE, load
from .transfer import export_zip, restore_zip
from .worker import run, training_records


class ScheduleTest(TestCase):
    def test_complete_epoch_and_random_replay(self):
        names = list("ABCDEFG")
        schedule = Schedule(names, dict(kind="train", mode="all", seed=1, c=4))
        for epoch in range(2):
            seen = set()
            for index in range(schedule.count):
                rows = list(schedule.batch(epoch * schedule.count + index))
                self.assertEqual(len(set(row[0] for row in rows)), 4)
                self.assertEqual(len({tuple(sorted(row)) for row in rows}), 1)
                seen.add(tuple(sorted(rows[0])))
            self.assertEqual(seen, set(combinations(names, 4)))
        random = Schedule(names, dict(kind="train", mode="random", c=13, totalGames=29, seed=23))
        for step, size in enumerate((13, 13, 3)):
            batch = random.batch(step)
            self.assertEqual(len(batch), size)
            self.assertEqual(sum(batch.counts.values()), size * 4)
            rng = Random(f"23:seats:{step}")
            self.assertEqual(list(batch), [tuple(rng.sample(names, 4)) for _ in range(size)])
            self.assertEqual(list(batch), list(random.batch(step)))
        self.assertGreater(max(random.batch(0).counts.values()) - min(random.batch(0).counts.values()), 1)

    def test_random_budget(self):
        world = initial_world()
        for total, steps in ((1, 1), (256, 1), (257, 2), (1000, 4)):
            cfg, roster, games = configure(world, dict(kind="evaluate", mode="random", c=256, totalGames=total))
            self.assertEqual((games, cfg["k"]), (total, steps))
            self.assertEqual(sum(len(Schedule(roster, cfg).batch(i)) for i in range(steps)), total)
        self.assertEqual(configure(world, dict(kind="evaluate", mode="random", c=3, k=7))[2], 21)
        for invalid in (False, 0, -1, 1.5, 2**53):
            with self.assertRaises(ValueError):
                configure(world, dict(kind="evaluate", mode="random", totalGames=invalid))

    def test_score(self):
        report = dict(mean=100, spread=30)
        weights = dict(stability=.5, robustness=.25)
        self.assertEqual(score(report, weights, 20), 80)
        self.assertEqual(score(report, weights, -20), 85)

    def test_chart_config(self):
        world = initial_world()
        world["bots"]["0-1-0"]["frozen"] = False
        config = dict(kind="train", mode="random", c=7, totalGames=15)
        self.assertEqual(configure(world, config)[0]["chartInterval"], 100000)
        for invalid in (False, 0, -1, 1.5, 2**53):
            with self.assertRaises(ValueError):
                configure(world, dict(config, chartInterval=invalid))
        job = enqueue(world, dict(config, chartInterval=3))
        control(None, world, dict(id=job["id"], action="chartInterval", chartInterval=5))
        self.assertEqual((job["config"]["chartInterval"], job["config"]["c"], job["total"]), (5, 7, 15))
        evaluate = enqueue(world, dict(kind="evaluate", chartInterval=3))
        self.assertNotIn("chartInterval", evaluate["config"])
        with self.assertRaises(ValueError):
            control(None, world, dict(id=evaluate["id"], action="chartInterval", chartInterval=1))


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
            job = enqueue(world, dict(kind="train", mode="random", c=7, totalGames=16, chartInterval=5,
                                      seed=9, parallel=4, threads=1))
            job["status"] = "running"
            job["request"] = "pause"
        run(self.store, job["id"])
        paused = view(self.store, "state", {})
        self.assertEqual(paused["jobs"][0]["done"], 7)
        self.assertEqual(paused["jobs"][0]["chartProgress"], 2)
        self.assertEqual([p["games"] for p in paused["chart"]], [5])
        restore_zip(self.other, export_zip(self.store))
        for store in (self.store, self.other):
            with store.edit() as (_, world):
                task = world["jobs"][0]
                self.assertEqual(task["status"], "paused")
                task.update(status="running", request=None)
            run(store, job["id"])
            self.assertEqual(store.load()["trainingGames"], 16)
            self.assertEqual([p["games"] for p in view(store, "state", {})["chart"]], [5, 10, 15])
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

    def test_interval_change_in_flight(self):
        # Adjust the interval during the first batch. The optimizer and RNG
        # must follow the identical trajectory in both copies.
        restore_zip(self.other, export_zip(self.store))
        data = dict(kind="train", mode="random", c=8, totalGames=20, threads=1, chartInterval=3)
        for store in (self.store, self.other):
            with store.edit() as (_, world):
                task = enqueue(world, data)
                task["status"] = "running"

        returns = []

        def track(batches):
            for players, net, results in batches:
                returns.extend(dict(zip(lineup, values)) for lineup, values in zip(players, net.tolist()))
                yield players, net, results

        def change_in_flight(job, stats, games, start):
            if not job["step"]:
                with self.store.edit() as (db, world):
                    control(db, world, dict(id=job["id"], action="chartInterval", chartInterval=5))
            return training_records(job, stats, track(games), start)

        with patch("arena.worker.training_records", change_in_flight):
            run(self.store, self.store.load()["jobs"][0]["id"])
        run(self.other, self.other.load()["jobs"][0]["id"])
        state = view(self.store, "state", {})
        self.assertEqual(state["jobs"][0]["config"]["chartInterval"], 5)
        self.assertEqual(state["jobs"][0]["step"], 3)
        self.assertEqual([p["games"] for p in state["chart"]], [3, 6, 13, 18])
        start = 0
        for point in state["chart"]:
            if point["games"] == 13:
                start = 8  # The old partial interval was not published or mixed into the new one.
            for series, first in (("means", 0), ("recent", start)):
                for bot in state["bots"]:
                    key = bot["id"]
                    values = [row[key] for row in returns[first:point["games"]] if key in row]
                    self.assertEqual(point[series].get(key), sum(values) / len(values) if values else None)
            start = point["games"]
        self.assertEqual(state["bots"], view(self.other, "state", {})["bots"])
        self.assertEqual(state["chartTail"]["progress"], 2)

    def test_short_random_followup(self):
        with self.store.edit() as (_, world):
            job = enqueue(world, dict(kind="train", mode="random", c=8, totalGames=13,
                                      autoEval=True, evalGames=3, seed=9, threads=1, chartInterval=4))
            job["status"] = "running"
        run(self.store, job["id"])
        with self.store.edit() as (_, world):
            follow, train = world["jobs"]
            self.assertEqual((train["step"], train["done"], world["trainingGames"]), (2, 13, 13))
            self.assertEqual((follow["kind"], follow["config"]["mode"], follow["total"]),
                             ("evaluate", "random", 3))
            follow["status"] = "running"
        run(self.store, follow["id"])
        world = self.store.load()
        self.assertEqual(world["jobs"][0]["done"], 3)
        self.assertEqual(world["trainingGames"], 13)
        self.assertEqual([p["games"] for p in view(self.store, "state", {})["chart"]], [4, 8, 12])
        self.assertEqual(world["chartTail"]["progress"], 1)
        self.assertEqual(sum(b["reports"].get("active", {}).get("n", 0) for b in world["bots"].values()), 12)

    def test_short_jobs_share_only_a_complete_interval(self):
        data = dict(kind="train", mode="random", c=3, threads=1, chartInterval=5)
        for size, request in [(3, "cancel"), (1, None), (1, None)]:
            with self.store.edit() as (_, world):
                job = enqueue(world, dict(data, totalGames=10 if request else size))
                job.update(status="running", request=request)
            run(self.store, job["id"])
            state = view(self.store, "state", {})
            if state["trainingGames"] < 5:
                self.assertEqual(state["chart"], [])
                self.assertEqual(state["chartTail"]["progress"], state["trainingGames"])
                restore_zip(self.other, export_zip(self.store))
                self.store, self.other = self.other, self.store
        self.assertEqual(state["trainingGames"], 5)
        self.assertIsNone(state["chartTail"])
        self.assertEqual([p["games"] for p in state["chart"]], [5])
        self.assertEqual(state["chart"][0]["recent"],
                         {b["id"]: b["stats"]["mean"] for b in state["bots"] if b["games"]})

    def test_change_interval_while_paused(self):
        with self.store.edit() as (_, world):
            job = enqueue(world, dict(kind="train", mode="random", c=3, totalGames=8, chartInterval=5, threads=1))
            job.update(status="running", request="pause")
        run(self.store, job["id"])
        before = self.store.load()["bots"]
        with self.store.edit() as (db, world):
            control(db, world, dict(id=job["id"], action="chartInterval", chartInterval=4))
            world["jobs"][0].update(status="running", request=None)
        run(self.store, job["id"])
        state = view(self.store, "state", {})
        self.assertEqual([p["games"] for p in state["chart"]], [7])
        after = self.store.load()
        tail = after["chartTail"]["recent"]
        for key, bot in after["bots"].items():
            net, n = tail.get(key, (0, 0))
            count = bot["games"] - before[key]["games"] - n
            total = bot.get("totalNet", 0) - before[key].get("totalNet", 0) - net
            self.assertEqual(state["chart"][0]["recent"].get(key), total / count if count else None)

    def test_changed_interval_and_roster_start_fresh(self):
        for interval in (5, 4):
            with self.store.edit() as (_, world):
                job = enqueue(world, dict(kind="train", mode="random", c=3, totalGames=3,
                                          threads=1, chartInterval=interval))
                job["status"] = "running"
            run(self.store, job["id"])
            state = view(self.store, "state", {})
            self.assertEqual(state["chart"], [])
            self.assertEqual(state["chartTail"]["progress"], 3)
        with self.store.edit() as (db, world):
            manage_bot(db, world, dict(id="1-1-1", action="delete"))
        self.assertIsNone(view(self.store, "state", {})["chartTail"])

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
