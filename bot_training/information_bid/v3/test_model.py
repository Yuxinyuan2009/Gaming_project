"""Protocol, settlement boundaries, data isolation and real Arena import tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np
import torch

from arena.management import enqueue, upload
from arena.policy import Policy
from arena.store import Store
from arena.worker import run
from arena_obs import KITS
from auction_engine import AuctionEnvironment
from bot_training.information_bid.v3.collect import samples
from bot_training.information_bid.v3.model import (
    BINS, FEATURES, Model, RATIOS6, STEP, boundaries, features, integrate, tool_table)
from bot_training.information_bid.v3.simulate import HERE, paired_stats
from game import MAX_BID


def empty_obs(size=1):
    dense = np.zeros((size, 74), dtype=np.float32)
    dense[:, 2] = 1
    dense[:, 7:10] = -1
    return dict(dense=dense, owners=np.empty(0, np.int64), items=np.empty((0, 14), np.int64),
                bids=np.zeros((size, 5, 4), np.int64), tools=np.zeros((size, 5, 4), np.int64),
                public=np.zeros((size, 2, 3), np.int64), players=np.zeros((size, 4, 2), np.int64),
                minimum=np.ones(size, np.int64), floor=np.zeros(size, np.int64))


class BidderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Policy(HERE, 0, weights=HERE / "weights.pt").model

    def test_strict_price_boundaries_in_native_engine(self):
        for turn, (n, d) in enumerate(RATIOS6[:4], 1):
            high = 1100003
            block, clear = boundaries(high, n, d)
            env = AuctionEnvironment(4)
            env.reset_sparse(1123)
            for phase in range(2 * turn - 1):
                env.step_arena(np.full((4, 4), 700000 if phase % 2 else 0, np.int64))
            offers = np.array([[offer, high, 420000, 1] for offer in (block - 1, block, clear - 1, clear)])
            _, _, done, result = env.step_arena(offers.astype(np.int64))
            self.assertEqual(done.tolist(), [True, False, False, True])
            self.assertEqual(result[0, 3], 1)
            self.assertEqual(result[-1, 3], 0)

    def test_integration_includes_lost_bonus_and_blocking(self):
        prob = torch.zeros(1, BINS)
        prob[0, 9] = 1
        value, keep, guard = [torch.full_like(prob, v) for v in (1.4, 0.12, 0.06)]
        pred = integrate(prob, value, keep, guard, 2)[0]
        # Rival bids lie between 450k and 500k.
        self.assertAlmostEqual(pred[4].item(), 0)
        self.assertAlmostEqual(pred[5].item(), 0.06)
        self.assertAlmostEqual(pred[20].item(), 1.4 - 0.12 - 20 * STEP / 1e6 + 0.06, places=5)
        final = integrate(prob, value, keep, torch.zeros_like(guard), 1)[0]
        self.assertAlmostEqual(final[9].item(), 0)
        self.assertAlmostEqual(final[10].item(), 1.4 - 0.12 - 0.5, places=5)

    def test_sparse_features_are_per_seat_and_ignore_settlement(self):
        obs = empty_obs(2)
        before = features(obs)
        self.assertEqual(before.shape, (2, FEATURES))
        obs["owners"] = np.array([1])
        obs["items"] = np.array([[2, 1, 3, 3, 5, 2, 16800000] + [-1] * 7])
        obs["value"] = np.array([77, 99])
        obs["others"] = np.full((2, 3), MAX_BID)
        after = features(obs)
        np.testing.assert_array_equal(before[0], after[0])
        self.assertFalse(np.array_equal(before[1], after[1]))
        self.assertTrue(np.isfinite(after).all())
        self.assertEqual(self.model(obs)["action"][0], self.model(empty_obs())["action"][0])

    def test_mixed_phases_tool_mask_and_exact_tiebreak(self):
        model = Model({"extra_fee_cap": 2000, "tool_plan": "F--Q-"}).eval()
        obs = empty_obs(7)
        dense = obs["dense"]
        dense[:, 2] = [1, 1, 4, 4, 3, 5, 6]
        dense[:4, 1] = 1
        dense[:, 5] = KITS.index("advanced")
        dense[:4, 15:18] = 1
        dense[1, 17] = 0
        dense[2:4, 31] = [2000, 2001]
        obs["minimum"][4:] = [990001, 3790001, 19123457]
        out = model(obs)
        self.assertEqual(out["action"].dtype, torch.int64)
        self.assertEqual(out["action"][:4].tolist(), [3, 0, 1, 0])
        self.assertTrue((out["action"][4:] >= torch.tensor(obs["minimum"][4:])).all())
        self.assertEqual(out["action"][-1].item(), 19123457)
        self.assertEqual(tool_table("F--QS")[:, KITS.index("none")].sum(), 0)

    def test_high_value_bids_respect_guaranteed_value(self):
        obs = empty_obs(3)
        obs["dense"][:, 2] = [1, 4, 5]
        obs["floor"][:] = [10000000, 8000000, 3333333]
        obs["bids"][1, 2, :] = [9000000, 6000000, 4000000, 0]
        obs["bids"][2, 3, 1] = 20000000
        action = self.model(obs)["action"].numpy()
        self.assertTrue((action <= obs["floor"]).all())
        self.assertGreater(action[1], 6600000)
        self.assertGreater(action[0], 2500000)

    def test_delayed_rows_after_elimination_and_ties(self):
        # Room 0 settles immediately, our player passes in room 1, room 2 ties.
        rows = [empty_obs(3)] + [empty_obs() for _ in range(4)]
        for t, obs in enumerate(rows, 1):
            obs["dense"][:, 2] = t
        bids = [np.array([[100, 4, 3, 2], [10, 0, 10, 1], [4, 5, 6, 6]]) for _ in rows]
        results = np.zeros((3, 26), np.int64)
        results[:, 2] = [700000, 900000, 1300000]
        results[:, 5] = [1, 3, 6]
        labels = list(samples(rows, bids, np.array([0, 1, 2]), results, np.zeros((3, 4)), 8))
        self.assertEqual([len(a) for a in labels], [3, 1, 1, 1, 1])
        self.assertEqual(labels[0][:, -1].tolist(), [0, 0, 1])
        self.assertTrue(all(a[-1, -1] == 1 for a in labels))
        self.assertAlmostEqual(labels[1][0, -8], 1.3, places=5)
        self.assertAlmostEqual(labels[0][1, -7], 0.00001)

    def test_comparison_rejects_unmatched_games(self):
        a = np.zeros((3, 8))
        b = a.copy()
        b[:, 0] = 340
        self.assertEqual(paired_stats(a, b)["all"]["difference"], 340)
        b[0, 6] = 1
        with self.assertRaises(ValueError):
            paired_stats(a, b)

    def test_checkpoint_upload_training_and_eval(self):
        with TemporaryDirectory() as root:
            store = Store(Path(root))
            files = {name: (HERE / name).read_text(encoding="utf-8") for name in ("model.py", "config.json")}
            self.assertIn("tool_plan", json.loads(files["config.json"]))
            with (HERE / "weights.pt").open("rb") as weights:
                upload(store, dict(owner=1, name="v3", pool="lab", mode="weights", files=files), weights)
            key = "1-1-1"
            original = store.load()["bots"][key]["weight"]
            for phase in ("train", "evaluate"):
                with store.edit() as (_, world):
                    job = enqueue(world, dict(kind=phase, pool="lab", mode="random", totalGames=64,
                                              c=32, parallel=16, threads=1, seed=835))
                    job["status"] = "running"
                run(store, job["id"])
                self.assertEqual(store.load()["jobs"][0]["status"], "completed")
            bot = store.load()["bots"][key]
            self.assertNotEqual(bot["weight"], original)
            self.assertGreater(bot["updates"], 0)
            self.assertGreater(bot["reports"]["lab"]["n"], 0)


if __name__ == "__main__":
    unittest.main()
