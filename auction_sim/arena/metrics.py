"""Bounded, mergeable statistics. Only post-settlement data enters this module."""

from functools import cache
from operator import add


def empty():
    return {"overall": [0] * 12, "groups": {}, "tail": {}}


def _engine():
    from auction_engine import native
    return native()


def describe(row):
    return _engine().describe_stats(row, None, 0)


def summary(raw):
    return _engine().describe_stats(raw["overall"], raw["tail"], raw.get("bid", 0))


def detail(raw):
    groups = {name: {label: describe(row) for label, row in rows.items()}
              for name, rows in raw["groups"].items()}
    return {"overall": summary(raw), "groups": groups}


def spread(opponents):
    return _engine().opponent_spread(list(opponents.values()))


def evaluation(raw):
    opponents = {name: row[1] / row[0] for name, row in raw["groups"].get("opponent", {}).items()}
    return dict(summary(raw), opponents=opponents, spread=spread(opponents))


def score(report, weights, drop=0):
    return _engine().arena_score(report["mean"], report["spread"], weights["stability"],
                                 drop, weights["robustness"])


# The numeric bins in arena_stats.h are translated only once for each occupied
# bucket per optimizer step. Checkpoint keys remain compatible with older pools.
@cache
def _labels():
    from arena_obs import KITS, ROLES_IDX
    from effects import PACKS, ROLES
    from warehouse import HEIGHT, WIDTH

    roles = tuple(ROLES[key][0] for key in ROLES_IDX)
    kits = tuple(PACKS[key][0] for key in KITS)
    return (
        ("role", roles), ("kit", kits),
        ("combo", tuple(f"{role} · {kit}" for role in roles for kit in kits)),
        ("area", ("<80格", "80–119格", "120–159格", "160–199格", "≥200格")),
        ("value", ("<50万", "50–100万", "100–150万", "150–200万", "200–300万", "≥300万")),
        ("concentration", ("<0.05", "0.05–0.1", "0.1–0.2", "0.2–0.4", "≥0.4")),
        ("reds", tuple(f"{n} 件" for n in range(WIDTH * HEIGHT + 1))),
        ("top", ("<10%", "10–25%", "25–50%", "≥50%")),
        ("top3", ("<25%", "25–50%", "50–75%", "≥75%")),
        ("maxValue", ("<10万", "10–30万", "30–100万", "≥100万")),
        ("round", tuple(f"第 {n} 轮" for n in range(7))),
    )


def _merge(table, key, delta):
    table[key] = list(map(add, table[key], delta)) if key in table else delta


def collect(stats, batches, interval=0, progress=0):
    """Aggregate a whole optimizer batch, including partial chart intervals."""
    accumulator = _engine().ArenaStats(list(stats), interval, progress, True)
    for players, net, results in batches:
        accumulator.add(players, net, results)
    names, rows, points = accumulator.finish()
    snapshots = []
    if interval:
        start = {key: raw["overall"][:2] for key, raw in stats.items()}
        snapshots.append((0, start))
        for offset, deltas in points:
            snapshots.append((offset, {key: [n + dn, total + dt]
                                        for (key, (n, total)), (dn, dt) in zip(start.items(), deltas)}))
    labels = (*_labels(), ("opponent", names))
    for raw, (overall, bids, tail, groups) in zip(stats.values(), rows):
        if not overall[0]:
            continue
        _merge(raw, "overall", overall)
        raw["bid"] = raw.get("bid", 0) + bids
        for bucket, delta in tail.items():
            _merge(raw["tail"], str(bucket), delta)
        for (field, keys), values in zip(labels, groups, strict=True):
            if values:
                table = raw["groups"].setdefault(field, {})
                for index, delta in values.items():
                    _merge(table, keys[index], delta)
    return stats, snapshots


def mean_return(batches, target):
    """Held-out robustness and rollback games only need the target's net."""
    accumulator = _engine().ArenaStats([target], 0, 0, False)
    for players, net, results in batches:
        accumulator.add(players, net, results)
    _, rows, _ = accumulator.finish()
    count, net = rows[0][0][:2]
    return net / count
