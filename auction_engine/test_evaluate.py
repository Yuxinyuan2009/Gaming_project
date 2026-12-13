"""Compare compiled Bot decisions with the Python policies."""

from random import Random
import unittest

from bot_training.evaluate_linear import LinearBidBot, WarehouseFactory, compiled_evaluator, python_rooms
from effects import PACKS


class LearnedEvaluationTest(unittest.TestCase):
    def test_replays_match_at_every_decision(self):
        for include_self in (False, True):
            with self.subTest(include_self=include_self):
                self.check_replays(include_self)
        self.check_replays(False, 1_100_000)

    def check_replays(self, include_self, recovery_threshold=None):
        factory = WarehouseFactory()
        bot = LinearBidBot((12609, 9850, 500, 7360, 6824), 938888, include_self, recovery_threshold)
        rng = Random(501213)
        cases = [(i, rng.getrandbits(64), rng.getrandbits(64)) for i in range(512)]
        compiled = compiled_evaluator(factory, bot.factors, bot.threshold, bot.include_self, recovery_threshold)
        if recovery_threshold is not None:
            self.assertTrue(any(row[3] for row in compiled.play(cases, include_recovery=True)))
        for (index, seed, loadout), room in zip(cases, python_rooms(factory, cases, bot), strict=True):
            net, winner, bids, tools = compiled.trace(index % 4, seed, loadout)
            self.assertEqual(net, room.result["net"], index)
            self.assertEqual(winner, -1 if room.result["winner"] is None else room.result["winner"], index)
            self.assertEqual(bids, [[value or 0 for value in row["bids"]] for row in room.history], index)
            slots = [{tool[0]: i for i, tool in enumerate(PACKS[seat.kit][1])} for seat in room.players]
            expected_tools = [[slots[i].get(label, -1) for i, label in enumerate(row["instruments"])]
                              for row in room.history]
            self.assertEqual(tools, expected_tools, index)
