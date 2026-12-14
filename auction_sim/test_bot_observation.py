import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from battle import BattleConfig, BattleJob, simulate_battle
from battle.parallel import BLOCK_SIZE, simulate_parallel
from bots.base import Bid, SkipInstrument
from game import Auction, Seat
from warehouse import Item, Placed, WarehouseFactory


class FullViewAuction(Auction):
    def __init__(self, *args, **kwargs):
        kwargs["record_clues"] = True
        super().__init__(*args, **kwargs)

    def bot_observation(self, index, values_items):
        return self.observation(index)


class BotObservationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.factory = WarehouseFactory()

    def test_custom_controller_memory_and_private_views(self):
        calls = []

        class Controller:
            def act(self, view, memory):
                calls.append((view["you"], view["phase"], memory))
                if view["history"]:
                    view["history"][0]["bids"][0] = 99
                action = SkipInstrument() if view["phase"] == "instrument" else Bid(1)
                return action, (memory or 0) + 1

        bot = Controller()
        rng = Random(12)
        for _ in range(2):
            calls.clear()
            seats = [Seat(str(i), "counter", bot=i < 2) for i in range(4)]
            game = Auction(self.factory.draw(rng)[1], seats, rng, controllers={0: bot, 1: bot})
            self.assertEqual(calls, [(0, "instrument", None), (0, "bid", 1),
                                     (1, "instrument", None), (1, "bid", 1)])
            game.bid(2, 1)
            game.bid(3, 1)
            self.assertEqual(game.history[0]["bids"][0], 1)
            self.assertEqual(game.memories, {0: 4, 1: 4})

    def test_revealed_fields_and_view_cache(self):
        item = Item("L001", "red", "tech", 5121024, 2, 1)
        players = [Seat("A", "counter", bot=True), Seat("B", "counter", bot=True)] + [
            Seat(str(i), "counter") for i in range(2)
        ]
        with patch("game.public_clue"):
            game = Auction([Placed(item, 4, 9)], players, Random(42), self.factory,
                           bot_modes=["estimate", "fixed"])
        game.clue("Private quality", [0], "quality", seat=0)
        game.clue("Public warehouse area", lot_area=2)
        first = game.bot_observation(0, True)
        self.assertEqual(first["visible"], ({"quality": "red"},))
        self.assertEqual(first["lot_area"], 2)
        self.assertEqual(game.bot_observation(1, True)["visible"], ())
        self.assertEqual(set(game.bot_observation(1, False)), {"round", "ready", "minimum", "tool_slots"})
        game.clue("Repeated private quality", [0], "quality", seat=0)
        self.assertIs(game.bot_observation(0, True)["visible"], first["visible"])
        game.clue("Private outline", [0], "shape", seat=0)
        self.assertEqual(game.bot_observation(0, True)["visible"], ({"quality": "red", "w": 2, "h": 1},))
        self.assertTrue(game.observation(0)["clues"])

    @staticmethod
    def config(modes, matches=80):
        return BattleConfig.parse({"matches": matches, "seed": 42, "bots": [
            {"strategy": mode, "role": {"mode": "preset"}, "kit": {"mode": "preset"}} for mode in modes
        ]})

    def test_seeded_battle_matches_full_view(self):
        for modes in [["estimate"] * 4, ["learned", "learned-v2-trajectory", "learned-v2-opponent", "fixed"],
                      ["learned-round5", "estimate", "learned-100k-value", "learned-100k"]]:
            with self.subTest(modes=modes):
                config = self.config(modes)
                callbacks = {"stopped": lambda: False, "progress": lambda _: None}
                with patch("battle.reference.Auction", FullViewAuction):
                    expected = simulate_battle(self.factory, config, **callbacks)
                self.assertEqual(simulate_battle(self.factory, config, **callbacks), expected)

    def test_saved_report_includes_exact_final_progress(self):
        config = self.config(["fixed"] * 4, matches=9)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "report.json"
            job = BattleJob(config, report_path=path)
            job.run(self.factory)
            view = job.view()
            self.assertEqual((view["status"], view["completed"], view["engine"]), ("complete", 9, "cpp"))
            self.assertTrue(view["report_ready"])
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["report"], view["report"])

    def test_parallel_keeps_seed_order_and_cancelled_prefix(self):
        modes = ["estimate", "learned", "learned-v2-opponent", "fixed"]
        ticks = []
        config = self.config(modes, matches=2 * BLOCK_SIZE + 9)
        actual = simulate_parallel(self.factory, config, stopped=lambda: False, progress=ticks.append, workers=2)
        self.assertEqual(ticks, [BLOCK_SIZE, 2 * BLOCK_SIZE, config.matches])
        expected = simulate_battle(self.factory, config, stopped=lambda: False, progress=lambda _: None)
        self.assertEqual(actual, expected)

        ticks.clear()
        partial = simulate_parallel(self.factory, config, stopped=lambda: bool(ticks), progress=ticks.append, workers=2)
        prefix = simulate_battle(self.factory, self.config(modes, matches=BLOCK_SIZE),
                                 stopped=lambda: False, progress=lambda _: None)
        self.assertEqual(ticks, [BLOCK_SIZE])
        self.assertEqual(partial, prefix)


if __name__ == "__main__":
    unittest.main()
