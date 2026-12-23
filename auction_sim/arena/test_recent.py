"""Check global rolling statistics against the actual subset of settled games."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from . import metrics, recent
from .management import manage_bot, view
from .store import Store, read, write
from .test_runner import NATIVE
from .transfer import export_zip, restore_zip
from .worker import chart_point, commit_evaluation, record_batch, training_records


@skipUnless(NATIVE, "需要 C++ 统计模块")
class RecentTest(TestCase):
    def setUp(self):
        import numpy as np
        from arena_obs import METRICS, SEAT_METRICS

        self.enterContext(patch.object(recent, "STEP", 4))
        self.enterContext(patch.object(recent, "WINDOW", 8))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.store = Store(self.root / "arena")
        self.ids = list(self.store.load()["bots"])
        a, b, c, d = self.ids
        self.players = [(a if i % 3 else "guest", b, c, d if i < 12 else "old")
                        for i in range(24)]
        self.net = np.array([[-2_000_000_000 + i if i < 16 else i, i * i, -i, i + 10]
                             for i in range(24)], dtype=np.int64)
        self.results = np.zeros((24, len(METRICS) + 4 * len(SEAT_METRICS)), dtype=np.int64)
        self.results[:, METRICS.index("rounds")] = 5
        self.results[:, METRICS.index("value")] = 10000
        self.results[:, METRICS.index("winner")] = 1
        self.job = dict(config=dict(chartInterval=5), recent={}, pool="active")

    def games(self, first, last):
        return self.players[first:last], self.net[first:last], self.results[first:last]

    def commit(self, end, keys):
        with self.store.edit() as (db, world):
            first = world["trainingGames"]
            stats = {key: read(db, "stats/train/" + key, metrics.empty()) for key in keys}
            batches = (self.games(i, min(end, i + 7)) for i in range(first, end, 7))
            records = training_records(self.job, stats, batches, first)
            record_batch(db, world, self.job, records, {}, end-first)

    def test_window_across_batches_checkpoint_and_deletion(self):
        self.commit(6, self.ids)
        self.commit(13, self.ids)
        other = Store(self.root / "restored")
        restore_zip(other, export_zip(self.store))
        self.store = other
        self.commit(24, self.ids[:3])
        state = view(other, "state", {})
        self.assertEqual([p["games"] for p in state["chart"]], [5, 10, 15, 20])
        self.assertEqual(self.job["chartProgress"], 4)
        self.assertEqual(state["windowGames"], 8)
        wanted, _ = metrics.collect({key: metrics.empty() for key in self.ids}, [self.games(16, 24)])
        for bot in state["bots"]:
            key = bot["id"]
            report = view(other, "bot", {"id": key})
            self.assertEqual(report["training"], metrics.detail(wanted[key]))
            n, net = wanted[key]["overall"][:2]
            self.assertEqual(bot["recent"], dict(n=n, mean=net/n if n else None))
        self.assertGreater(state["bots"][0]["recent"]["mean"], 0)
        self.assertLess(state["bots"][0]["stats"]["mean"], 0)
        with other.edit() as (db, world):
            self.assertEqual([p["at"] for p in read(db, recent.INDEX)], [16, 20, 24])
            manage_bot(db, world, dict(id=self.ids[0], action="delete"))
            self.assertNotIn(self.ids[0], str(read(db, recent.INDEX)))
            self.assertFalse(db.execute("SELECT 1 FROM records WHERE key LIKE ?",
                                        ("stats/window/%/" + self.ids[0],)).fetchone())

    def test_backfill_verified_unequal_counts_and_partial_detail(self):
        self.commit(12, self.ids)
        with self.store.edit() as (db, world):
            # Legacy checkpoints forced a final, partial point at game 12.
            means = {key: b["stats"]["mean"] for key, b in world["bots"].items()}
            write(db, "chart", read(db, "chart") + [chart_point(self.job, 12, means)])
            self.job["chartProgress"] = 0
            db.execute("DELETE FROM records WHERE key=? OR key LIKE 'stats/window/%'", (recent.INDEX,))
            for bot in world["bots"].values():
                bot.pop("totalNet", None)
            recent.save(db, world)
        key = self.ids[1]
        report = view(self.store, "bot", {"id": key})
        self.assertEqual(report["windowGames"], 7)
        self.assertEqual(report["bot"]["recent"], dict(n=7, mean=sum(i*i for i in range(5, 12))/7))
        self.assertEqual(report["detailGames"], 0)
        self.commit(14, self.ids[:3])
        report = view(self.store, "bot", {"id": key})
        self.assertEqual(report["detailGames"], 2)
        self.assertEqual(report["training"]["overall"]["mean"], (12**2 + 13**2)/2)

    def test_usage_window_and_old_data(self):
        key = self.ids[1]
        self.commit(8, self.ids)
        get = lambda: view(self.store, "usage", {"id": key})
        self.assertEqual((get()["n"], get()["covered"]), (8, 0))
        # Turn one always uses a tool, so the skip counter never increases.
        self.results[8:, -3] = 0x12
        self.results[12:16, -3] = 0x3
        self.results[16:, -3] = 0x1312
        self.commit(12, self.ids)
        self.assertEqual((get()["n"], get()["covered"]), (8, 4))
        self.commit(20, self.ids)
        usage = get()
        self.assertEqual((usage["n"], usage["covered"]), (8, 8))
        rounds = usage["kits"][0]["rounds"]
        self.assertEqual([r["n"] for r in rounds], [8, 4, 4, 4, 0])
        self.assertEqual(rounds[0]["rates"][:3], [0, .5, .5])
        self.assertEqual(rounds[2]["counts"][2], 4)
        self.assertIsNone(rounds[4]["rates"][0])

    def test_eval_usage_history_cleanup_and_restore(self):
        key = self.ids[1]
        for job_id, trace in (("a", 0x12), ("b", 0x1)):
            self.results[:, -3] = trace
            self.results[1::2, 19] = 1
            cfg = dict(id=job_id, roster=[key], pool="active", done=4, total=4,
                       status="completed", kind="evaluate", config={})
            stats, _ = metrics.collect({key: metrics.empty()}, [self.games(0, 4)])
            with self.store.edit() as (db, world):
                world["jobs"].append(cfg)
                commit_evaluation(db, world, cfg, stats)
        other = Store(self.root / "copy")
        restore_zip(other, export_zip(self.store))
        first = view(other, "usage", dict(id=key, job="a"))
        last = view(other, "usage", dict(id=key, job="b"))
        self.assertEqual([g["games"] for g in first["kits"][:2]], [2, 2])
        self.assertEqual(first["kits"][0]["rounds"][0]["rates"][1], 1)
        self.assertEqual(last["kits"][0]["rounds"][0]["rates"][1], 0)
        with self.assertRaises(ValueError):
            view(other, "usage", dict(id=self.ids[2], job="a"))
        with other.edit() as (db, world):
            manage_bot(db, world, dict(id=key, action="delete"))
            self.assertIsNone(read(db, "usage/a/" + key))
            self.assertIsNone(read(db, "usage/b/" + key))
