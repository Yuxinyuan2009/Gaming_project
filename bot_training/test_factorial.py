"""Run with python bot_training/test_factorial.py."""

import unittest

import numpy as np

from factorial import (PRESET, RIVALS, BattleConfig, WarehouseFactory, block,
                       cases, draw_case, summary)
from game import Seat
from native_game import Auction


class FactorialTests(unittest.TestCase):
    def test_against_room_controllers(self):
        factory = WarehouseFactory()
        batch = list(cases(621, 16))
        net, wins, over, errors = block(factory, batch)
        self.assertEqual(errors[0, 0], len(batch))
        self.assertTrue(np.all(~over | wins))
        for i, (group, seat, seeds) in enumerate(batch):
            modes = list(tuple(RIVALS.values())[group])
            modes.insert(seat, "estimate")
            config = BattleConfig.parse({
                "matches": 1, "seed": 0,
                "bots": [dict(strategy=m, role=PRESET, kit=PRESET) for m in modes]})
            for j, mode in [(0, "estimate"), (2, "learned-100k-value"), (3, "learned-100k")]:
                case = draw_case(factory, config, seeds)
                modes[seat] = mode
                room = Auction(case.lot, [Seat(*s, bot=True) for s in case.loadout],
                               case.rng, factory=factory, bot_modes=modes,
                               compact=False, record_clues=False)
                room.advance()
                self.assertEqual(room.result["net"][seat], net[i, j])
                self.assertEqual(room.result["winner"] == seat, wins[i, j])

    def test_paired_effects(self):
        # Shared shocks cancel within a scenario even with different group means.
        net = np.array([0, 2, 4, 9]) + np.array([0, 100, -20, -30])[:, None]
        mask = np.zeros_like(net, dtype=bool)
        result = summary(net, mask, mask, 2)
        for name, expected in {"valuation": 5.5, "bidding": 3.5, "interaction": 3,
                               "valuation_minus_bidding": 2}.items():
            self.assertEqual(result["effects"][name]["ci95"], [expected, expected])
        self.assertIsNone(result["arms"]["A"]["overpaid_given_win"])


if __name__ == "__main__":
    unittest.main()
