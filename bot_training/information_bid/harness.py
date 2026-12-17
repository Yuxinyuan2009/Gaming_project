"""Paired four-seat simulations against the rivals of an arena store.

The same lineups and seeds can be replayed for several seat policies, so
differences between policies are paired on identical warehouses and rivals.
Every bid decision of the observed seat is labelled by replaying the rivals'
sealed bids of that round from the recorded action tape.

A seat policy is written as ``shade:0.7:0,0,0,12000,12000,0`` (bid a multiple of
the estimate in every round), ``patient:0.7:BUDGETS`` (floor through round four),
``model:FOLDER[:WEIGHTS]`` (an arena model with its config.json) or ``bot:ID``
(an existing arena bot).
"""
from pathlib import Path
from random import Random
import os
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
# Same default as arena.store: the training arena of this working copy.
ARENA = Path(os.environ.get("AUCTION_ARENA_DIR", ROOT / "auction_sim/build/arena"))
for folder in (ROOT / "auction_sim", ROOT):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from auction_engine import AuctionEnvironment  # noqa: E402
from arena import runner  # noqa: E402
from arena.policy import Policy  # noqa: E402
from arena.runner import Runtime, _select, _warehouse_factory  # noqa: E402
from arena_obs import METRICS  # noqa: E402
from bots.learned import features as valuation_features  # noqa: E402
from game import ENTRY_FEE, MAX_BID  # noqa: E402
from bot_training.information_bid.model import (  # noqa: E402
    RATIO_FRACTIONS, RUNGS, UNIT, instrument_pick, situation)

ME = "me"
DEFAULT_BUDGETS = (0.0, 0.0, 0.0, 12_000.0, 12_000.0, 0.0)
VALUE, WINNER, PRICE, ROUNDS = (METRICS.index(name) for name in ("value", "winner", "price", "rounds"))
LAST = {}
_select_original = runner._select


def capture(obs, seats, offsets, builtin=None):
    if builtin is None:
        LAST["seats"] = np.asarray(seats)
    return _select_original(obs, seats, offsets, builtin)


runner._select = capture


def rivals(store, exclude=()):
    """Active and lab bots of the arena, as runtime specs."""
    world = store.load()
    keys = [key for key, bot in world["bots"].items()
            if bot["pool"] in ("active", "lab") and key not in exclude]
    return keys, store.specs({key: world["bots"][key] for key in keys})


def schedule(games, names, seed):
    """One observed seat and three distinct rivals per game, shuffled over the seats."""
    rng = Random(seed)
    lineups = []
    for _ in range(games):
        seats = [ME, *rng.sample(names, 3)]
        rng.shuffle(seats)
        lineups.append(tuple(seats))
    return lineups


def shade(k):
    """Bid a fixed multiple of the estimate; the tiebreak repeats the fifth-round bid."""
    def bid(turn, estimate, ladder):
        return ladder[0] if turn == 6 else max(ladder[0], min(MAX_BID, int(k * estimate)))
    return bid


def patient(k):
    """Stay in at the floor through round four, bid k times the estimate in round five."""
    def bid(turn, estimate, ladder):
        return max(ladder[0], min(MAX_BID, int(k * estimate))) if turn == 5 else ladder[0]
    return bid


def record(seats, index, turn, estimate, amount, features, ladder, dense, valuation):
    """One bid decision of the observed seat, before its label is known."""
    return dict(room=int(seats[index]) // 4, seat=int(seats[index]) % 4, turn=turn,
                step=2 * turn - 1 if turn <= 5 else 10,  # instrument then bid; round six only bids
                estimate=estimate, amount=int(amount), x=np.array(features, dtype=np.float32),
                ladder=np.array(ladder, dtype=np.int64), dense=np.asarray(dense, dtype=np.float32),
                valuation=np.asarray(valuation, dtype=np.float64))


class Rule:
    """Hand-written observed seat: a bid rule and per-round instrument budgets."""

    supervised = custom_loss = False

    def __init__(self, bid, budgets=DEFAULT_BUDGETS):
        self.bid, self.budgets, self.rows = bid, tuple(float(amount) for amount in budgets), []
        self.estimator = runner.Builtin("learned-100k", _warehouse_factory())

    def begin(self, train):
        self.rows = []

    def decide(self, obs, memory=None, keep=None):
        strategy = self.estimator.strategy
        actions = np.zeros(len(obs["dense"]), dtype=np.int64)
        seats = LAST["seats"]
        for i, (view, kit, instrument) in enumerate(self.estimator.views(obs)):
            turn = view["round"]
            fees = obs["dense"][i, 31:39].tolist()
            if instrument:
                actions[i] = instrument_pick(view, kit, fees, self.budgets[turn - 1], strategy) + 1
                continue
            baseline = strategy.estimate(view)
            estimate = strategy.bid_estimator(view, baseline)
            row, ladder = situation(view, estimate, strategy)
            amount = self.bid(turn, estimate, ladder)
            actions[i] = amount
            self.rows.append(record(seats, i, turn, estimate, amount,
                                    row + [min(1.0, max(0.0, fee) / UNIT) for fee in fees] + [0.0] * 3,
                                    ladder, obs["dense"][i], valuation_features(view, baseline)))
        return obs, {"action": torch.from_numpy(actions)}


class Neural:
    """A trained arena model as the observed seat, in evaluation mode."""

    supervised = custom_loss = False

    def __init__(self, model):
        self.model, self.rows = model, []

    def begin(self, train):
        self.model.eval()
        self.rows = []

    def decide(self, obs, memory=None, keep=None):
        with torch.inference_mode():
            out = self.model(obs)
        seats = LAST["seats"]
        actions = out["action"].numpy()
        for i, seat in enumerate(self.model.describe(obs)):
            if not seat["instrument"]:
                self.rows.append(record(seats, i, seat["turn"], seat["estimate"], actions[i], seat["features"],
                                        seat["ladder"], obs["dense"][i], seat["valuation"]))
        return obs, out


def seat(spec, store):
    """Build an observed seat from its text specification."""
    kind, *parts = spec.split(":")
    if kind in ("shade", "patient"):
        k = float(parts[0])
        budgets = tuple(float(amount) for amount in parts[1].split(",")) if len(parts) > 1 else DEFAULT_BUDGETS
        return Rule((shade if kind == "shade" else patient)(k), budgets)
    if kind == "model":
        weights = Path(parts[1]) if len(parts) > 1 and parts[1] else None
        return Neural(Policy(Path(parts[0]), 0, "cpu", weights).model)
    if kind == "bot":
        world = store.load()
        policy = store.specs({parts[0]: world["bots"][parts[0]]})[parts[0]]
        return Policy(policy["folder"], policy["seed"], "cpu", policy["weights"])
    raise ValueError(f"Unknown seat policy {spec!r}")


class Taped:
    """Environment of one parallel chunk, recording every action matrix and its seeds."""

    def __init__(self, size):
        self.env = AuctionEnvironment(size, _warehouse_factory())
        self.tape, self.pairs = [], None

    def reset_sparse(self, seed_pairs):
        self.tape, self.pairs = [], [tuple(pair) for pair in seed_pairs]
        return self.env.reset_sparse(seed_pairs=seed_pairs)

    def step_arena(self, actions):
        self.tape.append(np.array(actions, dtype=np.int64, copy=True))
        return self.env.step_arena(actions)


def settle(amount, others, turn):
    """(won, price) when this round ends the auction, else None."""
    positive = sorted((bid for bid in (*others, amount) if bid), reverse=True)
    if not positive:
        return False, 0
    highest = positive[0]
    second = positive[1] if len(positive) > 1 else 0
    numerator, denominator = RATIO_FRACTIONS[turn - 1] if turn <= 4 else (1, 1)
    return (amount == highest, highest) if highest * denominator > second * numerator else None


def label(rows, tape, net, results, offset):
    """Net return of every ladder rung, given the rivals' sealed bids of that round."""
    for row in rows:
        room, seat, step, turn = row["room"], row["seat"], row["step"], row["turn"]
        value, continued = int(results[room, VALUE]), turn < results[room, ROUNDS]
        others = [int(tape[step][room, other]) for other in range(4) if other != seat]
        spent = sum(int(row["dense"][31 + int(tape[earlier][room, seat]) - 1])
                    for earlier in range(0, step, 2) if tape[earlier][room, seat] > 0)
        base, top = -ENTRY_FEE - spent, max(others, default=0)
        row.update(game=offset + room, value=value, net=int(net[room, seat]), others=others, continued=continued)
        outcome = np.full(RUNGS, np.nan)
        for rung, amount in enumerate(row["ladder"]):
            amount = int(amount)
            settled = settle(amount, others, turn)
            if settled is not None:
                won, price = settled
                outcome[rung] = (value - amount if won else max(0, price - value) // 10) + base
            elif turn <= 4:  # Still in the auction: the recorded game is the continuation.
                outcome[rung] = row["net"] if continued else np.nan
            elif turn == 5 and amount == top:  # Tie for the top: goes to the tiebreak.
                outcome[rung] = row["net"] if continued and amount == row["amount"] else np.nan
            elif turn == 5:  # Out after this round; rivals left tieing settle it later.
                price = int(results[room, PRICE]) if continued and results[room, WINNER] >= 0 else top
                outcome[rung] = max(0, price - value) // 10 + base
            else:  # Tiebreak without a unique highest bid: no sale.
                outcome[rung] = base
        row["y"] = outcome
    return rows


def play(specs, me, lineups, seed, parallel=256):
    """Yield each parallel chunk with labelled rows of the observed seat."""
    runtime = Runtime(specs, "cpu", 1)
    runtime.policies[ME] = me
    envs = {}

    def environment(size):
        envs.setdefault(size, Taped(size))
        return envs[size]

    runtime.environment = environment
    lineups, seen, offset = list(lineups), 0, 0
    for batch, net, results in runtime.batches(lineups, seed, set(), parallel):
        rows = getattr(me, "rows", [])[seen:]
        seen += len(rows)
        yield dict(batch=list(batch), net=net, results=results, tape=envs[len(batch)].tape,
                   pairs=envs[len(batch)].pairs, offset=offset,
                   rows=label(rows, envs[len(batch)].tape, net, results, offset))
        offset += len(batch)


def summarize(net, results, lineups):
    own = np.array([lineup.index(ME) for lineup in lineups])
    index = np.arange(len(own))
    mine = net[index, own]
    return dict(games=len(own), mean=float(mine.mean()), se=float(mine.std() / np.sqrt(len(own))),
                fees=float(results[index, len(METRICS) + own].mean()), nets=mine,
                win=float((results[:, WINNER] == own).mean()), profit=float((mine > 0).mean()),
                rounds=float(results[:, ROUNDS].mean()))


def evaluate(specs, me, lineups, seed, parallel=256):
    nets, results = [], []
    for chunk in play(specs, me, lineups, seed, parallel):
        nets.append(chunk["net"])
        results.append(chunk["results"])
    return summarize(np.concatenate(nets), np.concatenate(results), lineups)


def replay(chunk, row, amount):
    """Re-run the recorded prefix with one bid replaced; the engine settles the rest."""
    env = AuctionEnvironment(len(chunk["batch"]), _warehouse_factory())
    env.reset_sparse(seed_pairs=chunk["pairs"])
    for step in range(row["step"] + 1):
        actions = np.array(chunk["tape"][step], dtype=np.int64, copy=True)
        if step == row["step"]:
            actions[row["room"], row["seat"]] = amount
        _, net, finished, results = env.step_arena(actions)
    room = row["room"]
    return bool(finished[room]), int(net[room, row["seat"]]), int(results[room, ROUNDS])
