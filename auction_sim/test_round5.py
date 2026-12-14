"""Regression checks for the optional fifth-round bot."""

from random import Random
import unittest
from unittest.mock import Mock

from bots.controllers import build_controllers
from bots.round5 import attach, choose, features, load_model, offers, predict
from bots.valuation import BotStrategy
from game import MAX_BID
from warehouse import WarehouseFactory


class RoundFiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.factory = WarehouseFactory()

    def test_limits_duplicates_threshold_and_priority(self):
        self.assertEqual(offers(0, 1, MAX_BID), [0] * 8)
        self.assertEqual(choose(offers(1, 1, MAX_BID), [0] + [1] * 6, 0), 1)
        bids = offers(100, 1, MAX_BID)
        self.assertEqual(choose(bids, [.02] * 7, 20000), 100)
        self.assertEqual(choose(bids, [.021] * 7, 20000), 95)
        self.assertEqual(choose(bids, [.03] + [.021] * 6, 20000), 0)
        self.assertEqual(max(offers(MAX_BID, 1, MAX_BID)), MAX_BID)

    def test_room_and_sparse_views(self):
        strategy = BotStrategy(self.factory)
        visible = [{"value": 100, "quality": "red", "w": 3, "h": 2}]
        history = [[1, 2, 3, 4], [0, 7, 50, 3], [0, 9, 50, 4], [0, 10, 50, 6]]
        view = dict(you=2, history=[dict(bids=b) for b in history], visible=visible,
                    clues=[dict(text="全仓占格 55。")])
        sparse = dict(you=0, history=[dict(bids=b[2:] + b[:2]) for b in history[-3:]],
                      visible_count=1, facts=strategy.summarize_clues(map(strategy.measure_clue, visible)),
                      lot_area=55)
        row = features(strategy, view, 100, 90)
        self.assertEqual(row, features(strategy, sparse, 100, 90))
        self.assertEqual(row[26:30], [.1, .08, .06, 2])
        self.assertEqual(row[30:36], [.07, True, .09, True, .10, True])
        self.assertEqual(row[-6:], [0] * 6)
        self.assertEqual(len(predict(load_model(), row)), 7)

    def test_call_once_and_keep_other_rounds(self):
        base = Mock(return_value=999)
        strategy = BotStrategy(self.factory, bid_policy=base, bid_estimator=lambda v, b: b)
        attach(strategy)
        for turn in (1, 2, 3, 4, 6):
            self.assertEqual(strategy.bid_policy(dict(round=turn), 1000, MAX_BID, 998), 999)
        base.return_value = 0
        self.assertEqual(strategy.bid_policy(dict(round=5), 1000, MAX_BID, 0), 0)
        self.assertEqual(base.call_count, 6)

    def test_registered_controller(self):
        rng = Random(0)
        bot = build_controllers([0], ["learned-round5"], self.factory, rng, None, None, {})[0]
        view = dict(round=5, ready=True, you=0, minimum=1, visible=[],
                    history=[dict(bids=[1, 2, 3, 4])] * 3)
        bid = bot.strategy.choose_bid(view, MAX_BID, rng)
        self.assertTrue(0 <= bid <= MAX_BID)


if __name__ == "__main__":
    unittest.main()
