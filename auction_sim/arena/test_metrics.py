"""Independent oracle from the pre-migration Python recorder."""
from bisect import bisect_right
from copy import deepcopy
from random import Random
from unittest import TestCase, skipUnless

from arena_obs import KITS, METRICS, ROLES_IDX, SEAT_METRICS
from effects import PACKS, ROLES
from . import metrics
from .runner import Runtime
from .test_runner import NATIVE


def band(amount, limits, labels):
    return labels[bisect_right(limits, amount)]


def record(stats, game):
    value, area, rounds = game["value"], game["area"], game["rounds"]
    price = game["price"]
    total = max(1, value)
    concentration = game["sum_squares"] / total ** 2
    common = (
        ("area", band(area, (80, 120, 160, 200), ("<80格", "80–119格", "120–159格", "160–199格", "≥200格"))),
        ("value", band(value, (500000, 1000000, 1500000, 2000000, 3000000),
                       ("<50万", "50–100万", "100–150万", "150–200万", "200–300万", "≥300万"))),
        ("concentration", band(concentration, (.05, .1, .2, .4),
                               ("<0.05", "0.05–0.1", "0.1–0.2", "0.2–0.4", "≥0.4"))),
        ("reds", str(game["red"]) + " 件"),
        ("top", band(game["max_item"] / total, (.1, .25, .5), ("<10%", "10–25%", "25–50%", "≥50%"))),
        ("top3", band(game["top3"] / total, (.25, .5, .75), ("<25%", "25–50%", "50–75%", "≥75%"))),
        ("maxValue", band(game["max_item"], (100000, 300000, 1000000),
                          ("<10万", "10–30万", "30–100万", "≥100万"))),
        ("round", f"第 {rounds} 轮"),
    )
    for i, bot_id in enumerate(game["players"]):
        if bot_id not in stats:
            continue
        raw = stats[bot_id]
        groups = raw["groups"]
        role, kit = ROLES[game["roles"][i]][0], PACKS[game["kits"][i]][0]
        trace = game["tool_choices"][i]
        if trace:
            counts = raw.setdefault("tools", {}).setdefault(game["kits"][i], [0] * 45)
            for turn in range(5):
                code = (trace >> (turn * 4)) & 15
                if code:
                    counts[turn * 9 + code - 1] += 1
        keys = [("role", role), ("kit", kit), ("combo", f"{role} · {kit}"), *common]
        keys.extend(("opponent", other) for other in game["players"] if other != bot_id)
        net, cost = int(game["net"][i]), int(game["fees"][i])
        bid = int(game["bids"][i])
        won = int(game["winner"] == i)
        excess = max(0, price - value) if won else 0
        raw["bid"] = raw.get("bid", 0) + bid
        key = str((1 if net >= 0 else -1) * abs(net).bit_length())
        bucket = raw["tail"].setdefault(key, [0, 0])
        bucket[0] += 1
        bucket[1] += net
        rows = [raw["overall"]]
        for kind, label in keys:
            table = groups.setdefault(kind, {})
            if label not in table:
                table[label] = [0] * 12
            rows.append(table[label])
        square = net * net
        for row in rows:
            row[0] += 1
            row[1] += net
            row[2] += square
            row[3] += won
            row[4] += net > 0
            row[5] += cost
            row[6] += rounds
            row[7] += excess > 0
            row[8] += excess
            row[9] += won * net
            row[10] += won and net < 0
            row[11] += bid == 0


@skipUnless(NATIVE, "需要 C++20 和 pybind11")
class MetricsTest(TestCase):
    def test_summary_and_opponent_spread(self):
        raw = {"overall": [4, 40, 2400, 2, 2, 12, 13, 1, 9, 22, 1, 1], "bid": 120,
               "tail": {"6": [1, 50], "-5": [2, -40], "5": [1, 30]},
               "groups": {"opponent": {"b": [2, 30], "c": [1, 5]}}}
        report = metrics.evaluation(raw)
        self.assertAlmostEqual(report["sd"], 500 ** 0.5)
        self.assertEqual((report["n"], report["mean"], report["winRate"], report["profitRate"]),
                         (4, 10, .5, .5))
        self.assertEqual((report["avgBid"], report["fees"], report["tail"], report["rounds"]),
                         (30, 3, -20, 3.25))
        self.assertEqual((report["overRate"], report["overpay"], report["winMean"],
                          report["lossOnWin"], report["passRate"]), (.5, 9, 11, .5, .25))
        self.assertEqual(report["spread"], 5)

    def test_mixed_finish_times_untracked_seats_and_partial_points(self):
        rng = Random(93)
        roster = dict(a="estimate", b="learned-100k", c="estimate", d="fixed", e="fixed", f="fixed")
        runtime = Runtime({key: dict(builtin=mode) for key, mode in roster.items()})
        lineups = [tuple(rng.sample(list(roster), 4)) for _ in range(133)]
        games = list(runtime.run(lineups, 17, set(), 37))
        self.assertGreater(len({row["rounds"] for row in games}), 1)
        expected = {name: metrics.empty() for name in "acdf"}
        for game in games[:7]:
            record(expected, game)
        actual = deepcopy(expected)
        totals = lambda: {key: s["overall"][:2] for key, s in expected.items()}
        points = [(0, totals())]
        for index, game in enumerate(games, 1):
            record(expected, game)
            if (index + 7) % 19 == 0:
                points.append((index, totals()))
        result = metrics.collect(actual, runtime.batches(lineups, 17, set(), 37), 19, 7)
        self.assertEqual(result, (expected, points))
        amounts = [row["net"][row["players"].index("a")] for row in games if "a" in row["players"]]
        self.assertEqual(metrics.mean_return(runtime.batches(lineups, 17, set(), 37), "a"),
                         sum(amounts) / len(amounts))

    def test_money_precision_thresholds_and_aliases(self):
        import numpy as np
        from .worker import trainee_games

        n = 64
        players = [("trainee", "a", "b", "c")] * n
        net = np.array([[-1_000_020_000, 0, 1, -64]] * n, dtype=np.int64)
        data = np.zeros((n, len(METRICS) + 4 * len(SEAT_METRICS)), dtype=np.int64)
        expected = {key: metrics.empty() for key in "abc"}
        for i, row in enumerate(data):
            row[:10] = [80, 5, 1_000_000, -1 if i % 2 else 0, 1_000_000_000, 6,
                        2, 250_000, 500_000, 200_000_000_000]
            row[10:26] = [1000, 0, 0, 0, 6, 2, 5, 0, 11, 0, 4, 7, 1_000_000_000, 0, 0, 1]
            game = dict(zip(METRICS, row[:10].tolist()))
            game.update(zip(SEAT_METRICS, row[10:].reshape(-1, 4).tolist()))
            game.update(players=["a", "历史版本", "b", "c"], net=net[i].tolist(),
                        roles=[ROLES_IDX[x] for x in game["roles"]], kits=[KITS[x] for x in game["kits"]])
            record(expected, game)
        self.assertGreater(expected["a"]["overall"][2], 2**64)
        actual = {key: metrics.empty() for key in expected}
        metrics.collect(actual, trainee_games([(players, net, data)], "a"))
        self.assertEqual(actual, expected)
