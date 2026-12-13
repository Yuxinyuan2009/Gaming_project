"""Regression tests for sparse seat routing, update boundaries and live inference."""

from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from random import Random
from shutil import which
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .runner import RoomController, Runtime, initialize, room_controller


# A deterministic per-seat probe. Verify the precise row order and recurrent
# memory as rooms finish at different times and new batches start.
PROBE = """
import torch

class Model(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.probe = torch.nn.Parameter(torch.rand(()))
        self.amount = config['amount']

    def forward(self, obs, memory):
        dense = obs["dense"]
        size = len(dense)
        assert torch.equal(torch.bincount(obs["owners"], minlength=size), dense[:, 59].long())
        assert len(obs["items"]) == len(obs["owners"])
        assert "winner" not in obs and "net" not in obs
        turn = dense[:, 2].long()
        instrument = dense[:, 1].bool()
        phase = (2 * (turn - 1) + (~instrument).long()).clamp_max(10)
        if memory is not None:
            assert torch.equal(memory, phase)
        else:
            assert not phase.any()
        action = torch.where(instrument, 0, obs["minimum"].clamp_min(self.amount))
        value = self.probe.expand(size)
        return dict(action=action, log_prob=value * 0, entropy=value * 0,
                    memory=phase + 1, value=value)
"""

CUSTOM = """
    def make_optimizer(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)

    def accumulate(self, steps, returns, fraction, optimizer):
        (steps[0]['out']['value'].mean() * fraction).backward()

    def update(self, optimizer):
        optimizer.step()
"""


def load(blob):
    import torch
    return torch.load(BytesIO(blob), weights_only=True)


ROOT = Path(__file__).resolve().parents[1]
NATIVE = (find_spec("pybind11") or (ROOT / "build/deps/pybind11").exists()) and (which("g++") or which("clang++"))


@unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "需要 PyTorch 与 NumPy")
class RunnerTest(unittest.TestCase):
    def setUp(self):
        files = TemporaryDirectory()
        self.addCleanup(files.cleanup)
        self.folder = Path(files.name)
        self.spec = self.install(PROBE)

    def install(self, code):
        (self.folder / "model.py").write_text(code, encoding="utf-8")
        (self.folder / "config.json").write_text('{"amount": 358723}', encoding="utf-8")
        weights = self.folder / "model.pt"
        weights.write_bytes(initialize(self.folder, 27))
        return dict(folder=self.folder, seed=27, weights=weights, builtin=None)

    def test_copy_noise_and_room(self):
        from game import Auction, Seat
        from warehouse import WarehouseFactory

        source = self.spec["weights"]
        original = load(source.read_bytes())["model"]["probe"]
        clone = load(initialize(self.folder, 81, source))
        changed = load(initialize(self.folder, 81, source, 0.1))
        self.assertEqual(original, clone["model"]["probe"])
        self.assertNotEqual(original, changed["model"]["probe"])
        self.assertIsNone(clone["optimizer"])
        rng = Random(4)
        seats = [Seat(str(i), "counter", "tech", bot=True) for i in range(4)]
        controllers = {i: room_controller(self.spec, rng) for i in range(4)}
        game = Auction(WarehouseFactory().draw(rng)[1], seats, rng, controllers=controllers)
        game.advance()
        self.assertEqual(len(game.history), 6)
        self.assertEqual(game.history[0]["bids"], [358723] * 4)
        self.assertEqual(game.result["net"], [-20000] * 4)

    def test_pool_selection_and_random_rematch(self):
        from dataclasses import asdict
        import json
        from battle import BattleConfig, BattleJob
        from game import Seat
        from room import Room
        from warehouse import WarehouseFactory
        from .management import upload
        from .store import Store

        store = Store(self.folder / "pool")
        upload(store, dict(name="Probe", owner=4, count=1, pool="active",
                           files={"model.py": PROBE, "config.json": '{"amount":358723}'}))
        name = "arena:4-1-1"
        mode = dict(strategy=name, role={"mode": "preset"}, kit={"mode": "preset"})
        config = BattleConfig.parse(dict(matches=3, bots=[mode] * 4, seed=27), arena_store=store)
        self.assertNotIn("checkpoint", json.dumps(asdict(config)))
        factory, rng = WarehouseFactory(), Random(15)
        room = Room("TEST", 3, arena_store=store)
        room.add(Seat("Me", "counter"))
        room.prepare(0, dict(role="preset", kit="uniform", bot_modes=[name] * 3,
                             match=0, ready=True), factory, rng)
        self.assertNotIn(room.view(0)["kit"], ("none", "uniform"))
        room.bid(0, 900000)
        self.assertEqual(room.game.history[0]["bids"][1:], [358723] * 3)
        room.rematch()
        self.assertEqual(room.view(0)["setup"], {"role": "preset", "kit": "uniform", "ready": False})

        # A training job might collect the old checkpoint after the match was queued.
        weight = store.load()["bots"]["4-1-1"]["weight"]
        (store.weights / weight).unlink()
        path = self.folder / "report.json"
        job = BattleJob(config, report_path=path)
        job.run(factory)
        result = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(result["report"]["completed"], 3)
        self.assertTrue(all(row["strategy"] == name for row in result["report"]["bots"]))
        self.assertNotIn(str(store.root), str(result))

    def test_room_recovers_from_model_failure(self):
        from game import Seat
        from room import Room
        from warehouse import WarehouseFactory
        from .management import upload
        from .store import Store

        store = Store(self.folder / "pool")
        upload(store, dict(name="Probe", owner=2, count=1, pool="active",
                           files={"model.py": PROBE, "config.json": '{"amount":358723}'}))
        factory, rng = WarehouseFactory(), Random(9)
        room = Room("TEST", 3, arena_store=store)
        room.add(Seat("Me", "counter"))
        ready = dict(role="counter", kit="none", bot_modes=["arena:2-1-1"] * 3, match=0, ready=True)
        with patch.object(RoomController, "_predict", side_effect=RuntimeError("probe")):
            with self.assertLogs(level="ERROR"), self.assertRaisesRegex(ValueError, "首轮决策失败"):
                room.prepare(0, ready, factory, rng)
            self.assertFalse(room.ready)
            self.assertIsNone(room.game)
            batch = RoomController({"checkpoint": b""}, rng)
            with self.assertRaisesRegex(RuntimeError, "probe"):
                batch.act({"phase": "instrument"}, None)
        room.prepare(0, ready, factory, rng)
        with patch.object(RoomController, "_predict", return_value=(-1, None)), self.assertLogs(level="ERROR"):
            room.bid(0, 358723)
        self.assertEqual(len(room.view(0)["failed_bots"]), 3)
        room.bid(0, 1)
        self.assertEqual(room.game.result["winner"], 0)

    @unittest.skipUnless(NATIVE, "需要 C++20 和 pybind11")
    def test_multi_policy_learner_only_and_resume(self):
        specs = {name: self.spec for name in "abcd"}
        specs.update({name: {"builtin": name} for name in ("fixed", "estimate", "learned-100k", "learned-100k-value")})
        runtime = Runtime(specs)
        lineups = [("a", "b", "c", "d"), ("a", "fixed", "estimate", "learned-100k"),
                   ("learned-100k-value", "a", "fixed", "b")] * 3
        before = load(runtime.dump("a"))
        results = list(runtime.run(lineups, 47, {"a"}, 4))
        self.assertEqual([tuple(result["players"]) for result in results], lineups)
        self.assertTrue(all(len(result["net"]) == 4 for result in results))
        self.assertEqual(results[0]["rounds"], 6)
        self.assertEqual(load(runtime.dump("b")), before)
        data = runtime.dump("a")
        trained = load(data)
        self.assertNotEqual(trained["model"], before["model"])
        self.assertEqual(trained["optimizer"]["state"][0]["step"], 1)
        checkpoint = self.folder / "resumed.pt"
        checkpoint.write_bytes(data)
        specs["a"] = dict(self.spec, weights=checkpoint)
        resumed = Runtime(specs)
        self.assertEqual(list(runtime.run(lineups, 91, set(), 4)),
                         list(resumed.run(lineups, 91, set(), 4)))
        self.assertEqual(load(resumed.dump("a")), trained)
        list(resumed.run(lineups, 92, {"a"}, 4))
        self.assertEqual(load(resumed.dump("a"))["optimizer"]["state"][0]["step"], 2)

    @unittest.skipUnless(NATIVE, "需要 C++20 和 pybind11")
    def test_custom_accumulation_and_update(self):
        from .schedule import MatchBatch

        spec = self.install(PROBE + CUSTOM)
        runtime = Runtime({name: spec for name in "abcd"})
        before = load(runtime.dump("a"))["model"]["probe"]
        lineups = MatchBatch(5, lambda: (tuple("abcd") for _ in range(5)), dict.fromkeys("abcd", 5))
        list(runtime.run(lineups, 67, {"a", "b"}, 2))
        for name in "ab":
            after = load(runtime.dump(name))["model"]["probe"]
            self.assertAlmostEqual(float(before - after), 0.1, places=6)
