"""Compare the C++ room adapter with the Python rules on full observations."""

from random import Random
import unittest

import auction_engine  # Set up simulator imports.
from battle.config import KIT_PRESET, ROLE_PRESET
from game import Auction as ReferenceAuction, Seat
from native_game import Auction, draw_native
from warehouse import WarehouseFactory


class RoomParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.factory = WarehouseFactory()

    def test_full_room_traces(self):
        roles, kits = tuple(ROLE_PRESET), tuple(KIT_PRESET)
        for seed in range(80):
            with self.subTest(seed=seed):
                rng, reference_rng = Random(seed), Random(seed)
                threshold, lot = draw_native(self.factory, rng)
                self.assertEqual((threshold, lot), self.factory.draw(reference_rng))
                self.assertEqual(rng.getstate(), reference_rng.getstate())

                def players():
                    return [Seat(str(i), roles[(seed + i) % len(roles)], kits[(seed + 3 * i) % len(kits)])
                            for i in range(4)]

                native = Auction(lot, players(), rng, self.factory)
                reference = ReferenceAuction(lot, players(), reference_rng)
                while reference.result is None:
                    for i in range(4):
                        self.assertEqual(native.observation(i), reference.observation(i))
                        enabled = [tool["slot"] for tool in reference.observation(i)["tools"] if tool["enabled"]]
                        if enabled:
                            slot = enabled[(seed + reference.round) % len(enabled)]
                            native.use_instrument(i, slot)
                            reference.use_instrument(i, slot)
                            self.assertEqual(native.observation(i), reference.observation(i))
                    current = reference.round
                    for i in [j for j in range(4) if reference.ready(j)]:
                        if seed % 3 == 0 and current == 2 and i == 0:
                            native.leave(i)
                            reference.leave(i)
                        else:
                            amount = 500_000 + (i if current == 6 else 0)
                            native.bid(i, amount)
                            reference.bid(i, amount)
                    self.assertEqual(native.history, reference.history)
                    self.assertEqual(rng.getstate(), reference_rng.getstate())
                for i in range(4):
                    self.assertEqual(native.observation(i), reference.observation(i))

    def test_seeded_builtin_models(self):
        modes = ["estimate", "learned-100k", "learned-100k-value", "fixed"]
        roles, kits = tuple(ROLE_PRESET), tuple(KIT_PRESET)
        for seed in range(32):
            def play(engine, draw, **options):
                rng = Random(seed)
                lot = draw(rng)[1]
                players = [Seat(str(i), roles[(seed + i) % len(roles)], kits[(seed + 3 * i) % len(kits)], bot=True)
                           for i in range(4)]
                game = engine(lot, players, rng, self.factory, modes, record_clues=False, **options)
                game.advance()
                return game.history, game.result
            expected = play(ReferenceAuction, self.factory.draw)
            for compact in (False, True):
                with self.subTest(seed=seed, compact=compact):
                    actual = play(Auction, lambda rng: draw_native(self.factory, rng), compact=compact)
                    self.assertEqual(actual, expected)
