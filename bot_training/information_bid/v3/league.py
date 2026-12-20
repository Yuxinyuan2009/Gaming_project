"""Score a v3 candidate alongside the lab pool, without changing its lineup or records."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

from arena import metrics
from arena.runner import Runtime
from arena.schedule import Schedule, configure
from arena.store import Store
from arena.worker import sample_seed
from bot_training.information_bid.v3.simulate import BUILD, HERE


CANDIDATE = "information-bid-v3"


def league(store, games, seed, parallel, weights):
    world = store.load()
    world["bots"][CANDIDATE] = dict(pool="lab", name="information-bid v3", frozen=True)
    cfg, roster, total = configure(world, dict(kind="evaluate", mode="random", pool="lab", c=8192,
                                               totalGames=games, seed=seed, parallel=parallel, threads=1))
    specs = store.specs({key: world["bots"][key] for key in roster if key != CANDIDATE})
    specs[CANDIDATE] = dict(folder=HERE, weights=weights, seed=0)
    runtime = Runtime(specs, "cpu", threads=1)
    schedule = Schedule(roster, cfg)
    stats = {key: metrics.empty() for key in roster}
    start, done = monotonic(), 0
    for step in range(cfg["k"]):
        lineups = schedule.batch(step)
        batch_seed = sample_seed({"config": cfg}, "eval", step)
        metrics.collect(stats, runtime.batches(lineups, batch_seed, set(), parallel))
        done += len(lineups)
        if step % 10 == 0 or done == total:
            print(f"{done}/{total} games, {done / (monotonic() - start):.0f}/s", flush=True)
    players = []
    for key in roster:
        if not stats[key]["overall"][0]:
            continue
        result = metrics.evaluation(stats[key])
        score = metrics.score(result, world["weights"])
        result.pop("opponents")
        result["se"] = result["sd"] / result["n"] ** 0.5
        bot = world["bots"][key]
        players.append(dict(bot=key, name=bot["name"], pool=bot["pool"], score=score, **result))
    players.sort(key=lambda row: -row["score"])
    for i, row in enumerate(players, 1):
        row["rank"] = i
    if sum(row["n"] for row in players) != 4 * total:
        raise RuntimeError("Arena returned an incomplete result")
    return dict(kind="evaluate", pool="lab", mode="random", candidate=CANDIDATE, livePoolUpdated=False,
                games=total, seed=seed, c=cfg["c"], parallel=parallel, weights=world["weights"],
                sha256={p.name: sha256(p.read_bytes()).hexdigest()
                        for p in (weights, HERE / "model.py", HERE / "config.json")}, bots=players)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path)
    parser.add_argument("--weights", type=Path, default=HERE / "weights.pt")
    parser.add_argument("--games", type=int, default=1000000)
    parser.add_argument("--parallel", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=321101)
    parser.add_argument("--out", type=Path, default=BUILD / "league.json")
    args = parser.parse_args()
    result = league(Store(args.store) if args.store else Store(), args.games, args.seed, args.parallel, args.weights)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in result["bots"]:
        print(f"{row['rank']:>2} {row['bot']:>19} n {row['n']:>8} mean {row['mean']:>10,.0f} score {row['score']:>10,.0f}")
