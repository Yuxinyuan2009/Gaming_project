"""The team pool must remain runnable after transfer and never train in-place in tests."""

from importlib.util import find_spec
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from .management import enqueue, evolve, manage_bot
from .roster import install
from .runner import Runtime, room_controller
from .store import Store
from .test_runner import NATIVE, load
from .transfer import export_zip, restore_zip
from .worker import run


@skipUnless(NATIVE and find_spec("torch") and find_spec("numpy"), "需要训练依赖")
class TeamTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = Store(self.root / "pool")
        self.assertTrue(install(self.store))

    def test_roster_and_transfer(self):
        world = self.store.load()
        self.assertFalse(install(self.store))
        self.assertEqual(world, self.store.load())
        bots = world["bots"]
        self.assertEqual((len(world["models"]), len(bots)), (16, 36))
        self.assertEqual(sum(bot["frozen"] for bot in bots.values()), 11)
        self.assertEqual({k for k, b in bots.items() if b["singleton"]},
                         {"0-1-0", "0-2-0", "0-4-0", *(f"1-{i}-0" for i in range(3, 11))})
        for key in ("0-3", "1-1", "1-2", "1-11", "4-1"):
            members = [bots[f"{key}-{i}"] for i in range(1, 6)]
            self.assertTrue(all(not b["frozen"] and b["initMode"] == "random" for b in members))
            states = [load((self.store.weights / b["weight"]).read_bytes())["model"] for b in members]
            for i in range(len(states)):
                for j in range(i):
                    self.assertTrue(any((states[i][k] != states[j][k]).any() for k in states[i]))
        self.assertFalse(any(b["builtin"] in {f"learned-v2-bid-v{i}" for i in range(1,4)}
                             for b in bots.values()))
        with self.assertRaises(ValueError), self.store.edit() as (db, w):
            manage_bot(db, w, dict(id="1-8-0", action="unfreeze"))
        other = Store(self.root / "copy")
        restore_zip(other, export_zip(self.store))
        self.assertEqual(world, other.load())
        runtime = Runtime(other.specs(other.load()["bots"]))
        for key in ("1-7-0", "1-8-0", "1-9-0", "1-10-0"):
            policy = runtime.policies[key].model
            self.assertEqual(policy.include_self, key == "1-7-0")
            self.assertEqual(policy.recovery_threshold is None, key in ("1-7-0", "1-8-0"))

    def test_training_evaluation_and_evolution(self):
        before = self.store.load()["bots"]
        original = {k: load((self.store.weights / row["weight"]).read_bytes())["model"]
                    for k, row in before.items() if not row["frozen"]}
        for kind in ("train", "evaluate"):
            with self.store.edit() as (_, world):
                job = enqueue(world, dict(kind=kind, mode="random", seed=22, c=384,
                                          k=1, parallel=64, threads=1))
                job["status"] = "running"
            run(self.store, job["id"])
            current = self.store.load()["bots"]
            for k, bot in current.items():
                if bot["frozen"] or kind == "evaluate":
                    self.assertEqual(before[k]["weight"], bot["weight"])
                else:
                    self.assertEqual(bot["updates"], 1)
                    a = original[k]
                    b = load((self.store.weights / bot["weight"]).read_bytes())["model"]
                    self.assertTrue(any((a[p] != b[p]).any() for p in a if "weight" in p), k)
            before = current
        with self.store.edit() as (_, world):
            for k, bot in world["bots"].items():
                bot["reports"]["active"]["mean"] = 1e12 if bot["singleton"] else 0
            evolve(self.store, world, dict(top=1, copies=1))
            self.assertFalse(world["bots"][world["history"][0]["born"][0]]["singleton"])

    def test_room_and_fixed(self):
        from game import Auction, Seat
        from warehouse import WarehouseFactory
        factory = WarehouseFactory()
        rng = Random(5)
        for modes in (["0-4-0"] * 4, ["1-1-1", "1-7-0", "4-1-1", "1-11-1"]):
            strategies, specs = self.store.resolve(["arena:" + k for k in modes])
            bots = {i: room_controller(spec, rng) for i,spec in specs.items()}
            seats = [Seat(str(i), "counter", "tech", bot=True) for i in range(4)]
            game = Auction(factory.draw(rng)[1], seats, rng, factory, bot_modes=strategies, controllers=bots)
            game.advance()
            self.assertIsNotNone(game.result)
            self.assertFalse(any(bot.failed for bot in bots.values()))
            if not specs:
                self.assertEqual(len(game.history), 6)
                self.assertTrue(all(row["bids"] == [1] * 4 and not any(row["instruments"])
                                    for row in game.history))
        runtime = Runtime({"one": dict(builtin="fixed")})
        result, = runtime.run([("one",)*4], 20, set(), 1)
        self.assertEqual(result["bids"], [1]*4)
        self.assertEqual(result["fees"], [0]*4)
