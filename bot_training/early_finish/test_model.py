import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from arena.management import enqueue, upload
from arena.store import Store
from arena.worker import run
from bot_training.early_finish.model import Model, bid_candidates
from bots.valuation import VisibleFacts

HERE = Path(__file__).resolve().parent


class EarlyFinishTest(unittest.TestCase):
    def test_third_round_push(self):
        model = Model(json.loads((HERE / "config.json").read_text()))
        model.load_state_dict(torch.load(HERE / "trained.pt", map_location="cpu",
                                         weights_only=True)["model"])
        for turn, high, expected in [(1, 0, 150000), (2, 200000, 320001),
                                     (2, 800000, 350000), (3, 0, 800000),
                                     (3, 640000, 832001), (3, 900000, 850000)]:
            view = dict(round=turn, minimum=1, history=[{"bids": [999999, high, 0, 0]}])
            self.assertEqual(bid_candidates(view, 1000000, model.early_caps, model.targets,
                                            model.protect_known), [expected])

    def test_early_ratio_and_caps(self):
        view = dict(round=2, minimum=1, history=[{"bids": [0, 500000, 400000, 0]}])
        self.assertEqual(bid_candidates(view, 2000000, (.88, .93, .98)), [1560000])
        view["minimum"] = 2000000
        self.assertEqual(bid_candidates(view, 1000000, (.88, .93, .98)), [2000000])

    def test_instrument_rounds(self):
        model = Model({}).eval()
        facts = VisibleFacts(500000, 4, 400000, 2, 4, (0,) * 6, 2, 0)
        view = dict(facts=facts, lot_count=4, lot_area=None, visible_count=2, minimum=1, round=1,
                    history=[], tool_slots=[0])
        model.bot.views = lambda batch: iter([(view, "", True)])
        model.strategy.choose_instrument = lambda *args: 0
        obs = dict(dense=torch.zeros(1, 74), minimum=torch.ones(1),
                   bids=torch.zeros(1, 5, 4), items=torch.empty(0, 14),
                   owners=torch.empty(0, dtype=torch.long))
        obs["dense"][0, 1] = 1
        for turn in range(1, 6):
            view["round"] = turn
            self.assertEqual(model(obs, None)["action"].item(), 1 if turn in (1, 4) else 0)

    def test_arena_training(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp))
            files = {name: (HERE / name).read_text() for name in ("model.py", "config.json")}
            upload(store, dict(owner=1, name="early", pool="lab", count=1, files=files))
            with store.edit() as (_, world):
                job = enqueue(world, dict(kind="solo", pool="lab", mode="random", target="1-1-1",
                                          c=32, k=2, seed=42, parallel=16, threads=1))
                job["status"] = "running"
            run(store, job["id"])
            world = store.load()
            self.assertEqual(world["jobs"][0]["status"], "completed")
            self.assertGreater(world["bots"]["1-1-1"]["updates"], 0)


if __name__ == "__main__":
    unittest.main()
