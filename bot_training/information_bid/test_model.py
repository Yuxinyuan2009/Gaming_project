from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from arena.management import enqueue, upload
from arena.store import Store
from arena.worker import run
from bots.valuation import VisibleFacts
from bot_training.information_bid.model import FEATURES, RUNGS, Model, instrument_pick, situation


HERE = Path(__file__).resolve().parent


class FakeStrategy:
    mean_count = 8.0
    mean_area = 40.0


def seat(turn=4, minimum=1, bids=(0, 1100000, 900000, 800000), slots=()):
    facts = VisibleFacts(500000, 4, 400000, 2, 4, (0,) * 6, 2, 0)
    return dict(facts=facts, lot_count=4, lot_area=20, visible_count=2, minimum=minimum, round=turn,
                history=[{"bids": list(bids)}], tool_slots=list(slots))


class InformationBidTest(unittest.TestCase):
    def test_ladder_is_a_shading_range_available_every_round(self):
        row, ladder = situation(seat(), 2000000, FakeStrategy())
        self.assertEqual(len(row), FEATURES - 11)
        # Floor, 0.4 … 1.0 of the estimate, then max(1,100,001, 900,000 × 1.1 + 1).
        self.assertEqual(ladder, [1, 800000, 1000000, 1200000, 1400000, 1600000, 1800000, 2000000, 1100001])
        self.assertAlmostEqual(row[1], .5)
        self.assertAlmostEqual(row[2], .5)
        self.assertAlmostEqual(row[3], .2)
        self.assertAlmostEqual(row[4], .55)
        self.assertAlmostEqual(row[5], .45)
        self.assertAlmostEqual(row[6], 900000 / 1100000)
        self.assertAlmostEqual(row[7], 1)
        self.assertAlmostEqual(row[8], 4 / 6)
        for turn in (1, 2, 3, 5):
            other, ladder = situation(seat(turn=turn), 2000000, FakeStrategy())
            self.assertEqual(ladder[1:8], [800000, 1000000, 1200000, 1400000, 1600000, 1800000, 2000000])
            self.assertEqual(len(other), len(row))
        # Round two clears at 1.6 times the second-highest bid.
        self.assertEqual(situation(seat(turn=2), 2000000, FakeStrategy())[1][-1], 1440001)
        # The ratio-clearing bid never exceeds the estimate.
        self.assertEqual(situation(seat(turn=2), 1000000, FakeStrategy())[1][-1], 1000000)

    def test_ladder_respects_the_floor_and_empty_history(self):
        _, ladder = situation(seat(minimum=2000000), 1000000, FakeStrategy())
        self.assertTrue(all(b >= 2000000 for b in ladder))
        _, ladder = situation(seat(bids=(0, 0, 0, 0)), 1000000, FakeStrategy())
        self.assertEqual(ladder[-1], 1)
        row, _ = situation(seat(bids=(0, 0, 0, 0)), 1000000, FakeStrategy())
        self.assertEqual((row[4], row[5], row[6], row[7]), (0, 0, 0, 0))

    def test_instruments_follow_the_round_budget(self):
        view = seat(turn=1, slots=(0, 1, 2, 3, 4))
        fees = [2000.0, 2000.0, 2000.0, 7000.0, 2000.0, 0, 0, 0]
        self.assertEqual(instrument_pick(view, "advanced", fees, 0, FakeStrategy()), -1)
        self.assertEqual(instrument_pick(view, "advanced", fees, 1999, FakeStrategy()), -1)
        # Quality is the largest uncovered signal; the two special tools are never bought.
        self.assertEqual(instrument_pick(view, "advanced", fees, 2000, FakeStrategy()), 0)
        view["facts"] = VisibleFacts(500000, 4, 400000, 2, 4, (8, 0, 0, 0, 0, 0), 2, 0)
        self.assertEqual(instrument_pick(view, "advanced", fees, 2000, FakeStrategy()), 2)
        self.assertEqual(instrument_pick(seat(turn=1), "advanced", fees, 12000, FakeStrategy()), -1)

    def observation(self, turn, instrument, minimum=1):
        obs = dict(dense=torch.zeros(1, 74), minimum=torch.full((1,), minimum, dtype=torch.float32),
                   bids=torch.zeros(1, 5, 4), items=torch.empty(0, 14), owners=torch.empty(0, dtype=torch.long))
        obs["dense"][0, 1] = float(instrument)
        obs["dense"][0, 2] = turn
        return obs

    def test_skipping_is_legal_in_every_instrument_round(self):
        model = Model({"instrument_budget": [0] * 6}).eval()
        view = seat(turn=1, slots=(0,))
        model.bot.views = lambda batch: iter([(view, "advanced", True)])
        for turn in range(1, 6):
            view["round"] = turn
            self.assertEqual(model(self.observation(turn, True), None)["action"].item(), 0)
        model = Model({"instrument_budget": [12000] * 6}).eval()
        model.bot.views = lambda batch: iter([(view, "advanced", True)])
        for turn in range(1, 6):
            view["round"] = turn
            self.assertEqual(model(self.observation(turn, True), None)["action"].item(), 1)
        self.assertEqual(model(self.observation(1, True), None)["log_prob"].shape, (1,))

    def test_bids_come_from_the_ladder_and_the_tiebreak_never_escalates(self):
        model = Model({}).eval()
        view = seat()
        model.bot.views = lambda batch: iter([(view, "advanced", False)])
        for turn in (1, 2, 3, 4, 5):
            view["round"] = turn
            out = model(self.observation(turn, False), None)
            estimate = model.strategy.bid_estimator(view, model.strategy.estimate(view))
            ladder = situation(view, estimate, model.strategy)[1]
            self.assertEqual(out["action"].item(), ladder[4])  # Prior: 0.7 of the estimate.
            self.assertEqual(out["action"].dtype, torch.int64)
            for field in ("log_prob", "value", "entropy"):
                self.assertEqual(out[field].shape, (1,))
        view["minimum"] = 1500000
        self.assertEqual(model(self.observation(6, False, 1500000), None)["action"].item(), 1500000)

    def test_arena_training_and_evaluation(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp))
            files = {name: (HERE / name).read_text(encoding="utf-8") for name in ("model.py", "config.json")}
            upload(store, dict(owner=1, name="information", pool="lab", count=1, files=files))
            with store.edit() as (_, world):
                job = enqueue(world, dict(kind="train", pool="lab", mode="random",
                                          totalGames=64, c=32, seed=42, parallel=16, threads=1))
                job["status"] = "running"
            run(store, job["id"])
            world = store.load()
            self.assertEqual(world["jobs"][0]["status"], "completed")
            self.assertGreater(world["bots"]["1-1-1"]["updates"], 0)
            with store.edit() as (_, world):
                job = enqueue(world, dict(kind="evaluate", pool="lab", mode="random",
                                          totalGames=32, c=32, seed=43, parallel=16, threads=1))
                job["status"] = "running"
            run(store, job["id"])
            world = store.load()
            self.assertEqual(world["jobs"][0]["status"], "completed")
            self.assertGreater(world["bots"]["1-1-1"]["reports"]["lab"]["n"], 0)


if __name__ == "__main__":
    unittest.main()
