"""Bounded, mergeable statistics. Only post-settlement data enters this module."""

from bisect import bisect_right
from math import ceil, sqrt
from statistics import pstdev

from effects import PACKS, ROLES


def empty():
    return {"overall": [0] * 12, "groups": {}, "tail": {}}


def describe(row, tail=None):
    count, net, square, wins, profit, fees, rounds, over, excess, win_net, bad, passes = row
    n = max(count, 1)
    mean = net / n
    result = dict(n=count, mean=mean, sd=sqrt(max(0, square / n - mean * mean)),
                  winRate=wins / n, profitRate=profit / n, fees=fees / n, rounds=rounds / n,
                  overRate=over / max(1, wins), overpay=excess / max(1, over),
                  winMean=win_net / max(1, wins), lossOnWin=bad / max(1, wins),
                  passRate=passes / n)
    if tail is not None:
        # Exact sums within logarithmic buckets. Only the cutoff bucket is interpolated.
        remaining = worst = max(1, ceil(count / 20))
        total = 0
        for key in sorted(tail, key=int):
            size, amount = tail[key]
            used = min(remaining, size)
            total += amount * used / size
            remaining -= used
            if not remaining:
                break
        result["tail"] = total / worst
    return result


def summary(raw):
    result = describe(raw["overall"], raw["tail"])
    result["avgBid"] = raw.get("bid", 0) / max(1, result["n"])
    return result


def detail(raw):
    groups = {name: {label: describe(row) for label, row in rows.items()}
              for name, rows in raw["groups"].items()}
    return {"overall": summary(raw), "groups": groups}


def evaluation(raw):
    opponents = {name: row[1] / row[0] for name, row in raw["groups"].get("opponent", {}).items()}
    return dict(summary(raw), opponents=opponents, spread=pstdev(opponents.values()) if opponents else 0)


def score(report, weights, drop=0):
    return report["mean"] - weights["stability"] * report["spread"] - weights["robustness"] * max(0, drop)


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
