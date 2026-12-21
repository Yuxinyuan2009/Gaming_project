"""Exercise the native boundary against the room engine using identical actions."""

from random import Random
import unittest

import numpy as np

from auction_engine import AuctionEnvironment
from arena_obs import KITS, METRICS, ROLES_IDX, SEAT_METRICS, batch_view
from battle.config import KIT_PRESET, ROLE_PRESET
from effects import PACKS, QUALITY
from game import Auction, Seat
from warehouse import WarehouseFactory


class BatchTest(unittest.TestCase):
    def test_bid_fork_keeps_rng_and_parent_independent(self):
        env = AuctionEnvironment(1)
        env.reset_sparse(137)
        for phase in range(7):
            env.step_arena(np.full((1, 4), 500000 if phase % 2 else 0, np.int64))
        for rooms in ([], [-1], [1]):
            with self.assertRaises(ValueError):
                env.fork(rooms)
        branch = env.fork([0, 0])
        bids = np.full((1, 4), 500000, np.int64)
        _, _, done, _ = branch.step_arena(np.array([[900000, 500000, 500000, 500000], *bids], np.int64))
        self.assertEqual(done.tolist(), [True, False])
        with self.assertRaises(ValueError):
            branch.fork([0])
        env.step_arena(bids)
        for action in (0, 500000, 500000):
            obs, net, finished, result = env.step_arena(np.full((1, 4), action, np.int64))
            actions = np.zeros((2, 4), np.int64)
            actions[1] = action
            other, rewards, ended, metrics = branch.step_arena(actions)
            for key in obs:
                if key != "owners":
                    np.testing.assert_array_equal(obs[key], other[key] if key == "items" else other[key][1:])
            np.testing.assert_array_equal(net, rewards[1:])
            np.testing.assert_array_equal(result, metrics[1:])
            np.testing.assert_array_equal(finished, ended[1:])
        self.assertTrue(finished.all())

    def test_sparse_games_and_public_cards(self):
        factory = WarehouseFactory()
        env = AuctionEnvironment(1, factory)
        cards, repeated = set(), False
        for seed in range(32):
            rng = Random(seed)
            lot = factory.draw(rng)[1]
            selected = [((seed + i) % len(ROLES_IDX), (seed + 3 * i) % len(KITS)) for i in range(4)]
            seats = [Seat(str(i), ROLES_IDX[role], KITS[kit]) for i, (role, kit) in enumerate(selected)]
            game = Auction(lot, seats, rng)
            obs = env.reset_sparse(seed_pairs=[(seed, seed + 1)], loadouts=[selected])
            while game.result is None:
                instrument = bool(obs["dense"][0, 0, 1])
                for index, seat in enumerate(seats):
                    view = game.observation(index)
                    view.update(phase="instrument" if instrument else "bid", kit=seat.kit)
                    expected = batch_view(view)
                    for key, data in expected.items():
                        if key == "owners":
                            continue
                        if key == "items":
                            got = obs["items"][obs["owners"] == index]
                        else:
                            got, data = obs[key][0, index], data[0, 0]
                        if not np.array_equal(got, data):
                            self.fail(f"{seed=} {index=} {game.round=} {key=} native {got} vs room {data}")
                if game.round == 3:
                    a, b = obs["public"][0, 0, :, 0]
                    cards.update((a, b))
                    repeated |= a == b
                actions = np.zeros((1, 4), dtype=np.int64)
                for i, seat in enumerate(seats):
                    if instrument:
                        slots = np.flatnonzero(obs["dense"][0, i, 15:23])
                        if len(slots):
                            slot = int(slots[seed % len(slots)])
                            actions[0, i] = slot + 1
                            game.use_instrument(i, slot)
                    else:
                        actions[0, i] = 500000 if game.round < 6 else 500000 + i
                        game.bid(i, int(actions[0, i]))
                obs, reward, done, result = env.step_sparse(actions)
                self.assertEqual(done[0], game.result is not None)
                if not done[0]:
                    self.assertFalse(any(v.any() for v in result.values()))
            self.assertEqual(reward[0].tolist(), game.result["net"])
            prices = sorted((p.item.value for p in lot), reverse=True)
            self.assertEqual(result["winner"][0], game.result["winner"])
            self.assertEqual(result["sum_squares"][0], sum(p * p for p in prices))
            self.assertEqual(result["top3"][0], sum(prices[:3]))
            self.assertEqual(result["value"][0], sum(prices))
            self.assertEqual(result["rounds"][0], 6)
            self.assertEqual(result["fees"][0].tolist(), [s.cost for s in seats])
            self.assertEqual(len(obs["items"]), 0)
        self.assertEqual(cards, set(range(1, 11)))
        self.assertTrue(repeated)

    def test_sparse_ended_rooms_do_not_restart_or_pay_twice(self):
        env = AuctionEnvironment(2)
        env.reset_sparse(17)
        actions = np.zeros((2, 4), dtype=np.int64)
        env.step_sparse(actions)
        actions[1] = 1
        obs, _, done, result = env.step_sparse(actions)
        self.assertEqual(done.tolist(), [True, False])
        self.assertEqual(result["winner"][0], -1)
        self.assertFalse(obs["dense"][0].any())
        actions.fill(0)
        _, reward, done, result = env.step_sparse(actions)
        self.assertFalse(reward[0].any())
        self.assertTrue(done[0])
        self.assertFalse(any(v[0].any() for v in result.values()))

    def test_arena_preserves_terminal_rows_in_schedule_order_until_reset(self):
        arena, reference = AuctionEnvironment(3), AuctionEnvironment(3)
        for seed in (21, 42):
            arena.reset_sparse(seed)
            reference.reset_sparse(seed)
            expected = np.zeros((3, 4), dtype=np.int64)
            results = np.zeros((3, len(METRICS) + 4 * len(SEAT_METRICS)), dtype=np.int64)
            for phase in range(11):
                actions = np.zeros((3, 4), dtype=np.int64)
                if phase % 2 or phase == 10:
                    actions[0] = 1  # last to finish
                    if phase == 1:
                        actions[2, 1] = 20
                _, delta, ended, rows = reference.step_sparse(actions)
                expected += delta
                results += np.column_stack([rows[key] for key in METRICS + SEAT_METRICS])
                _, net, done, raw = arena.step_arena(actions)
                np.testing.assert_array_equal(ended, done)
                np.testing.assert_array_equal(net, expected)
                np.testing.assert_array_equal(raw, results)
            self.assertTrue(done.all())

    def test_instrument_trace_distinguishes_skip_exit_and_tiebreak(self):
        env = AuctionEnvironment(1)
        env.reset_sparse(21, loadouts=[[(0, 0)] * 4])
        for turn in range(5):
            actions = [[0, turn + 1, 0, 5 if turn == 0 else 0]]
            env.step_sparse(np.array(actions, dtype=np.int64))
            env.step_sparse(np.array([[0, 100, 100, 100]], dtype=np.int64))
        _, _, done, result = env.step_sparse(np.array([[0, 120, 130, 140]], dtype=np.int64))
        self.assertTrue(done[0])
        self.assertEqual(result["tool_choices"][0].tolist(), [0x1, 0x65432, 0x11111, 0x11116])

    def test_metrics_use_last_decision_for_non_finalists(self):
        env = AuctionEnvironment(1)
        env.reset_sparse(21)
        for _ in range(5):
            env.step_sparse(np.zeros((1, 4), dtype=np.int64))
            env.step_sparse(np.array([[250, 450, 500, 500]], dtype=np.int64))
        _, _, done, result = env.step_sparse(np.array([[0, 0, 0, 505]], dtype=np.int64))
        self.assertTrue(done[0])
        self.assertEqual(result["bids"][0].tolist(), [250, 450, 0, 505])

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
