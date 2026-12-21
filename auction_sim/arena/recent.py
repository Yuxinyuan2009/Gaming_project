"""Bot-pool window. Keep cumulative checkpoints, never individual games."""

from collections import deque
from copy import deepcopy
from itertools import groupby
from operator import sub

from . import metrics
from .store import read, write

WINDOW = 2_000_000
STEP = 100_000
INDEX = "trainingWindow"


def _parts(batches, start):
    """Cut only settlement matrices, never the optimizer or the lineup RNG."""
    for players, net, results in batches:
        pos = 0
        while pos < len(players):
            size = min(len(players) - pos, STEP - start % STEP)
            if size == len(players):
                yield start // STEP, (players, net, results)
            else:
                part = slice(pos, pos + size)
                yield start // STEP, (players[part], net[part], results[part])
            start += size
            pos += size


def collect(stats, batches, interval, progress, start):
    """Preserve chart offsets even when a single optimizer batch spans many windows."""
    points = []
    frames = deque(maxlen=WINDOW // STEP + 1)
    offset = 0
    for block, group in groupby(_parts(batches, start), key=lambda pair: pair[0]):
        end = (block + 1) * STEP
        size = 0

        def rows():
            nonlocal size
            for _, batch in group:
                size += len(batch[0])
                yield batch

        _, snapshots = metrics.collect(stats, rows(), interval, (progress + offset) % interval)
        points.extend((offset + at, totals) for at, totals in snapshots if not offset or at)
        offset += size
        if start + offset == end:
            frames.append((end, deepcopy(stats)))
    return stats, points, frames


def _totals(world):
    return {key: [b["games"], b.get("totalNet", round(b["games"] * b["stats"]["mean"]))]
            for key, b in world["bots"].items() if b["games"]}


def _legacy(world, chart):
    """Invert old cumulative and interval means, accepting only verified integer totals."""
    now = world["trainingGames"]
    totals = _totals(world)
    frames = [dict(at=now, full=True, totals=totals)]
    if not now:
        return frames
    if not chart or chart[-1]["games"] != now:
        return frames
    for i in range(len(chart) - 1, 0, -1):
        point, previous = chart[i], chart[i-1]
        at = previous["games"]
        if at <= 0 or point["games"] <= at:
            break
        before = totals.copy()
        for key, mean in point.get("recent", {}).items():
            n, net = totals.get(key, (0, 0))
            old = previous.get("means", {}).get(key)
            if old is None:
                count = n
            elif old != mean:
                count = round((net - old * n) / (mean - old))
            else:
                # Two identical means do not identify a participation count.
                return frames
            gain = round(mean * count)
            if (not 0 < count <= min(n, point["games"] - at) or gain / count != mean
                    or net - gain != round((old or 0) * (n - count))):
                return frames
            before[key] = [n - count, net - gain]
        if not point.get("recent"):
            break
        totals = before
        if frames[0]["at"] - at >= STEP:
            frames.insert(0, dict(at=at, full=False, totals=totals))
        if now - at >= WINDOW:
            break
    return frames


def _initial(db, world):
    now = world["trainingGames"]
    if now < STEP:
        return [dict(at=0, full=True, totals={})]
    frames = _legacy(world, read(db, "chart", []))
    if now <= WINDOW:
        frames.insert(0, dict(at=0, full=True, totals={}))
    return frames


def _snapshot(db, at, updates):
    # Unchanged Bots (including retired Bots) retain their cumulative counters.
    prefix = f"stats/window/{at}/"
    db.execute("INSERT OR REPLACE INTO records SELECT ? || substr(key, length('stats/train/') + 1), value "
               "FROM records WHERE key LIKE 'stats/train/%'", (prefix,))
    for key, raw in updates.items():
        write(db, prefix + key, raw)


def save(db, world, frames=()):
    """Called inside the batch transaction, before writing the new lifetime totals."""
    if not frames and db.execute("SELECT 1 FROM records WHERE key=?", (INDEX,)).fetchone():
        return
    index = read(db, INDEX)
    if index is None:
        index = _initial(db, world)
        if index[-1]["at"]:
            _snapshot(db, index[-1]["at"], {})
    if frames:
        old = _totals(world)
        for at, updates in frames:
            _snapshot(db, at, updates)
            totals = {**old, **{key: raw["overall"][:2] for key, raw in updates.items()}}
            index.append(dict(at=at, full=True, totals=totals))
        # Keep the last boundary preceding the cutoff as well as all newer ones.
        cutoff = index[-1]["at"] - WINDOW
        while len(index) > 1 and index[1]["at"] <= cutoff:
            expired = index.pop(0)
            db.execute("DELETE FROM records WHERE key LIKE ?", (f"stats/window/{expired['at']}/%",))
    write(db, INDEX, index)


def window(db, world):
    index = read(db, INDEX) or _initial(db, world)
    now = world["trainingGames"]
    start = min(index, key=lambda item: abs(item["at"] - (now - WINDOW)))
    detail = next(item for item in index if item["at"] >= start["at"] and item["full"])
    return start, detail["at"]


def summary(bot, start):
    n, net = start["totals"].get(bot["id"], (0, 0))
    count = bot["games"] - n
    total = bot.get("totalNet", round(bot["games"] * bot["stats"]["mean"]))
    return dict(n=count, mean=(total - net) / count if count else None)


def _difference(current, base):
    def delta(table, old):
        return {key: list(map(sub, row, old[key])) if key in old else row
                for key, row in table.items() if key not in old or row[0] > old[key][0]}

    groups = {name: delta(table, base["groups"].get(name, {}))
              for name, table in current["groups"].items()}
    # Slot zero is a skip count, not a sample count. It can stay unchanged
    # while every action in a window uses an instrument.
    tools = {}
    for kit, counts in current.get("tools", {}).items():
        prior = base.get("tools", {}).get(kit)
        tools[kit] = list(map(sub, counts, prior)) if prior else counts
    return dict(overall=list(map(sub, current["overall"], base["overall"])), tools=tools,
                bid=current.get("bid", 0) - base.get("bid", 0),
                tail=delta(current["tail"], base["tail"]),
                groups={name: rows for name, rows in groups.items() if rows})


def window_stats(db, bot, start, detailed_at):
    key = bot["id"]
    current = read(db, "stats/train/" + key, metrics.empty())
    # A Bot born inside the window already has complete grouped data.
    if not start["totals"].get(key, [0])[0]:
        return current, start["at"]
    base = read(db, f"stats/window/{detailed_at}/{key}")
    if base is None:
        # A legacy archive viewed before its first post-upgrade write has
        # no detailed baseline yet. Never substitute lifetime performance.
        return metrics.empty(), detailed_at
    return _difference(current, base), detailed_at


def detail(db, bot, start, detailed_at):
    raw, covered = window_stats(db, bot, start, detailed_at)
    return metrics.detail(raw), covered
