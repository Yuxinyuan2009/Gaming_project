import unittest

from bots.base import Bid, SkipInstrument
from bots.linear_bid import LinearBidBot


class LinearBidTest(unittest.TestCase):
    def test_instrument_and_opening(self):
        bot = LinearBidBot(factors=[8500, 9000, 9500, 10000, 10100])
        self.assertEqual(bot, LinearBidBot())
        self.assertEqual(bot.act({"phase": "instrument"}, True), (SkipInstrument(), True))
        self.assertEqual(bot.act({"phase": "bid", "round": 1}, None), (Bid(888_888), False))

    def test_round_coefficients_and_irreversible_switch(self):
        bot = LinearBidBot()

        def act(round_number, bids, memory, minimum=1):
            return bot.act({"phase": "bid", "round": round_number, "minimum": minimum,
                            "you": 0, "max_bid": 10**9, "history": [{"bids": bids}]}, memory)

        self.assertEqual(act(2, [888_888, 1_000_000, 1, None], False), (Bid(850_000), False))
        self.assertEqual(act(3, [2_000_000, None, 1_000_000, None], False), (Bid(900_000), False))
        action, memory = act(4, [3_000_000, 888_888, 1, None], False)
        self.assertEqual((action, memory), (Bid(1), True))
        self.assertEqual(act(5, [2_000_000, None, 1, None], memory), (Bid(1), True))
        self.assertEqual(act(6, [800, 800, None, None], memory, 800), (Bid(800), True))

    def test_recovery_uses_the_higher_threshold_and_can_switch_back(self):
        bot = LinearBidBot(threshold=938_888, recovery_threshold=1_100_000)

        def choose(round_number, rival, memory):
            view = {"phase": "bid", "round": round_number, "you": 0, "minimum": 1,
                    "max_bid": 10**9, "history": [{"bids": [2_000_000, rival, None, None]}]}
            return bot.act(view, memory)

        self.assertEqual(choose(2, 900_000, False), (Bid(1), True))
        self.assertEqual(choose(3, 1_099_999, True), (Bid(1), True))
        self.assertEqual(choose(4, 1_100_000, True), (Bid(1_045_000), False))
        self.assertEqual(choose(5, 900_000, False), (Bid(1), True))
