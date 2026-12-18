"""The team pool must remain runnable after transfer and never train in-place in tests."""

from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
from zipfile import ZipFile

from .bundle import export_bot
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
        # Random initial policies can end every auction before round five.
        # Give the training assertions a reproducible set of starting weights.
        with patch("arena.store.randbits", side_effect=range(101, 10001, 100)):
            self.assertTrue(install(self.store))

    def test_roster_and_transfer(self):
        world = self.store.load()
        self.assertFalse(install(self.store))
        self.assertEqual(world, self.store.load())
        bots = world["bots"]
        self.assertEqual((len(world["models"]), len(bots)), (17, 42))
        self.assertEqual(sum(bot["frozen"] for bot in bots.values()), 12)
        self.assertEqual({k for k, b in bots.items() if b["singleton"]},
                         {"0-1-0", "0-2-0", "0-4-0", "4-2-0", *(f"1-{i}-0" for i in range(3, 11))})
        for key in ("0-3", "1-1", "1-2", "1-11", "4-1", "4-2"):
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
        original = "4-2-0"
        self.assertIn("models", runtime.policies[original].config)
        self.assertNotIn("models", runtime.policies["4-2-1"].config)
        with self.assertRaises(ValueError), other.edit() as (db, w):
            manage_bot(db, w, dict(id=original, action="unfreeze"))
        with ZipFile(BytesIO(export_bot(other, original))) as package:
            self.assertEqual(package.read("model.py"), (other.models / "4-2/original/model.py").read_bytes())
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
        other = Store(self.root / "evolved")
        restore_zip(other, export_zip(self.store))
        snapshot = other.load()["history"][0]["roster"]
        self.assertEqual(other.specs(snapshot)["4-2-0"]["folder"], other.models / "4-2/original")

    def test_round45_replay_and_resume(self):
        bots = self.store.load()["bots"]
        ids = ("4-2-1", "4-2-0", "1-11-1", "4-2-2")
        specs = self.store.specs({k: bots[k] for k in ids})
        runtime = Runtime(specs)
        original = load(runtime.dump(ids[0]))["model"]
        matches = [ids] * 48
        evaluation = list(runtime.run(matches, 90, set(), 24))
        training = list(runtime.run(matches, 90, {ids[0]}, 24))
        self.assertEqual(training, evaluation)
        self.assertEqual(runtime.updated, {ids[0]})
        weights = self.root / "continued.pt"
        weights.write_bytes(runtime.dump(ids[0]))
        specs[ids[0]]["weights"] = weights
        resumed = Runtime(specs)
        state = load(resumed.dump(ids[0]))
        self.assertIsNotNone(state["optimizer"])
        for turn in (4, 5):
            for i in range(3):
                name = f"nets.{turn}.{i}.head.4.weight"
                self.assertTrue((original[name] != state["model"][name]).any())
        list(resumed.run(matches, 91, {ids[0]}, 48))
        self.assertEqual(resumed.updated, {ids[0]})

    def test_room_and_fixed(self):
        from game import Auction, Seat
        from warehouse import WarehouseFactory
        factory = WarehouseFactory()
        rng = Random(5)
        for modes in (["0-4-0"] * 4, ["1-1-1", "1-7-0", "4-1-1", "1-11-1"],
                      ["4-2-0", "4-2-1", "4-2-2", "4-2-3"]):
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
