"""Exercise the native boundary against the room engine using identical actions."""

from random import Random
import unittest

import numpy as np

from auction_engine import AuctionEnvironment
from battle.config import KIT_PRESET, ROLE_PRESET
from effects import PACKS, QUALITY
from game import Auction, Seat
from warehouse import WarehouseFactory


class BatchTest(unittest.TestCase):
    def test_seeded_games(self):
        factory = WarehouseFactory()
        env = AuctionEnvironment(1, factory)
        for seed in range(64):
            rng, loadout = Random(seed), Random(seed + 123)
            _, lot = factory.draw(rng)
            seats = []
            for i in range(4):
                role = loadout.choices(tuple(ROLE_PRESET), tuple(ROLE_PRESET.values()))[0]
                kit = loadout.choices(tuple(KIT_PRESET), tuple(KIT_PRESET.values()))[0]
                seats.append(Seat(str(i), role, kit))
            game = Auction(lot, seats, rng)
            obs = env.reset(seed_pairs=[(seed, seed + 123)])
            while game.result is None:
                for index, seat in enumerate(seats):
                    row = obs[0, index]
                    self.assertEqual(row[2], game.round)
                    self.assertEqual(row[4], tuple(ROLE_PRESET).index(seat.role))
                    self.assertEqual(row[5], tuple(KIT_PRESET).index(seat.kit))
                    self.assertEqual(row[6], seat.cost)
                    self.assertEqual(row[7], seat.lot_count if seat.lot_count is not None else -1)
                    self.assertEqual(row[8], seat.lot_area if seat.lot_area is not None else -1)
                    self.assertEqual(row[59], len(seat.knowledge))
                    visible = game.observation(index)["visible"]
                    for rank, name in enumerate(QUALITY):
                        self.assertEqual(row[60 + rank], sum(t.get("quality") == name for t in visible))
                actions = np.zeros((1, 4), dtype=np.int64)
                if obs[0, 0, 1]:
                    for index, seat in enumerate(seats):
                        available = [s for s in range(len(PACKS[seat.kit][1])) if s not in seat.used]
                        if available and seat.active:
                            slot = available[seed % len(available)]
                            actions[0, index] = slot + 1
                            game.use_instrument(index, slot)
                else:
                    for index, seat in enumerate(seats):
                        if seat.active:
                            amount = 500000 if game.round < 6 else 500000 + index
                            if seed % 3 == 0 and index == 0:
                                amount = 0
                            actions[0, index] = amount
                            game.bid(index, amount)
                obs, reward, done = env.step(actions)
                self.assertEqual(done[0], game.result is not None)
            self.assertEqual(reward[0].tolist(), game.result["net"])

    def test_invalid_action_is_atomic(self):
        env = AuctionEnvironment(2)
        env.reset(42)
        with self.assertRaises(ValueError):
            env.step(np.array([[0, 0, 0, 0], [0, 0, 0, 9]], dtype=np.int64))
        obs, _, done = env.step(np.zeros((2, 4), dtype=np.int64))
        self.assertFalse(done.any())
        self.assertFalse(obs[:, :, 1].any())
        obs, _, done = env.step(np.zeros((2, 4), dtype=np.int64))
        self.assertTrue(done.all())
        self.assertTrue(obs[:, :, 1].all())
