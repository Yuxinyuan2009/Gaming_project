"""Run one queued job. A completed optimizer batch is the atomic resume boundary."""

from random import Random
import sys
from time import monotonic
import traceback

from . import metrics, recent
from .management import chart_scope, enqueue, finish
from .runner import Runtime, initialize
from .schedule import CHART_KINDS, MatchBatch, Schedule, balanced_seats, chart_interval
from .store import Store, changed, forget, read, version, write


def current(world, job_id):
    return next(job for job in world["jobs"] if job["id"] == job_id)


def sample_seed(job, scope, step):
    return Random(f"{job['config']['seed']}:{scope}:{step}").getrandbits(63)


def chart_point(job, games, means):
    recent = {key: amount / n for key, (amount, n) in job["recent"].items() if n}
    job["recent"].clear()
    return dict(games=games, means=means.copy(), recent=recent)


def training_records(job, stats, batches, start):
    return recent.collect(stats, batches, chart_interval(job["config"]), job.get("chartProgress", 0), start)


def record_batch(db, world, job, records, weights, count):
    stats, snapshots, frames = records
    recent.save(db, world, frames)
    world.pop("chartTail", None)
    interval = chart_interval(job["config"])
    progress = job.get("chartProgress", 0)
    job["chartProgress"] = (progress + count) % interval
    if snapshots[-1][0] < count:
        snapshots.append((count, {key: raw["overall"][:2] for key, raw in stats.items()}))
    # The last partial interval is carried across updates and checkpoint transfers.
    points = []
    means = {key: bot["stats"]["mean"] for key, bot in world["bots"].items() if bot["stats"]["n"]}
    previous = snapshots[0][1]
    for offset, totals in snapshots[1:]:
        for key, (n, net) in totals.items():
            old_n, old_net = previous[key]
            if n == old_n:
                continue
            means[key] = net / n
            segment = job["recent"].setdefault(key, [0, 0])
            segment[0] += net - old_net
            segment[1] += n - old_n
        if (progress + offset) % interval == 0:
            points.append(chart_point(job, world["trainingGames"] + offset, means))
        previous = totals
    if points:
        write(db, "chart", read(db, "chart", []) + points)
    for key, raw in stats.items():
        bot = world["bots"][key]
        if key in weights:
            bot["weight"] = weights[key]
            bot["updates"] += 1
        bot["stats"] = metrics.summary(raw)
        bot["games"] = bot["stats"]["n"]
        bot["totalNet"] = raw["overall"][1]
        write(db, "stats/train/" + key, raw)
    if weights:
        changed(world, job["pool"])
    world["trainingGames"] += count


def commit_evaluation(db, world, job, stats):
    prefix = "pending/" + job["id"] + "/"
    for key, raw in stats.items():
        write(db, prefix + key, raw)
    if job["done"] < job["total"]:
        return
    pool = job["pool"]
    for key in job["roster"]:
        raw = read(db, prefix + key)
        bot = world["bots"][key]
        # Keep only kit counters for past evaluations, not whole rounds or full reports.
        write(db, f"usage/{job['id']}/{key}",
              dict(n=raw["overall"][0], tools=raw.get("tools", {})) if raw else dict(n=0, tools={}))
        if raw:
            result = metrics.evaluation(raw)
            result.update(version=version(world, pool), job=job["id"])
            bot["reports"][pool] = result
            write(db, f"stats/{pool}/{key}", raw)
            forget(db, prefix + key)
        else:
            bot["reports"].pop(pool, None)
            forget(db, f"stats/{pool}/{key}")


def regular(store, world, job):
    cfg = job["config"]
    evaluation = job["kind"] == "evaluate"
    roster = {key: world["bots"][key] for key in job["roster"]}
    runtime = Runtime(store.specs(roster), cfg["device"], cfg["threads"])
    schedule = Schedule(job["roster"], cfg)
    prefix = "pending/" + job["id"] + "/" if evaluation else "stats/train/"
    start = world["trainingGames"]
    limit = (job["total"] + cfg["c"] - 1) // cfg["c"]
    for index in range(job["step"], limit):
        lineups = schedule.batch(index)
        selected = set(lineups.counts)
        if not evaluation and job["pool"] == "lab":
            selected = {key for key in selected if roster[key]["pool"] == "lab"}
        if evaluation:
            learners = set()
        elif job["kind"] == "solo":
            learners = {cfg["target"]}
        else:
            learners = {key for key in selected if not roster[key]["frozen"] and roster[key]["pool"] == cfg["pool"]}
        with store.connect(False) as db:
            stats = {key: read(db, prefix + key, metrics.empty()) for key in selected}
        seed = sample_seed(job, "eval" if evaluation else "train", index)
        games = runtime.batches(lineups, seed, learners, cfg["parallel"])
        if evaluation:
            records, _ = metrics.collect(stats, games)
        else:
            records = training_records(job, stats, games, start)
            start += len(lineups)
        weights = {key: store.save_weights(runtime.dump(key)) for key in runtime.updated}
        yield len(lineups), records, weights


def test_lineups(roster, target, source, count, seed, *, control=False):
    rng = Random(seed)
    remaining = [key for key in roster if key not in (source, target)]
    others = remaining + [target]
    for _ in range(count):
        if control:
            seats = [source, *rng.sample(others, 3)]
        else:
            seats = [source, target, *rng.sample(remaining, 2)]
        rng.shuffle(seats)
        yield tuple(seats)


def robustness(store, world, job):
    cfg, roster = job["config"], job["roster"]
    bots = {key: world["bots"][key] for key in roster}
    steps = cfg["k"] + 1
    width = steps * 2 if cfg["strict"] else steps + 1
    for pair_index, (target, source) in enumerate(cfg["pairs"]):
        offset = pair_index * width
        if job["step"] >= offset + width:
            continue
        # A matched control and challenger start at identical weights. The original
        # pool is read-only throughout this experiment, including the source bot.
        initial = store.specs(bots)
        template = initial[source]
        seed = sample_seed(job, "initial", pair_index)
        origin = template["weights"] if cfg["init"] == "copy" else None
        initial_weights = initialize(template["folder"], seed, origin)
        for control in (True, False):
            train_steps = cfg["k"] if not control or cfg["strict"] else 0
            if job["step"] > offset + train_steps:
                offset += train_steps + 1
                continue
            specs = store.specs(bots)
            path = job["temporary"].get("challenger") or store.save_weights(initial_weights)
            specs[source].update(seed=seed, weights=store.weights / path)
            runtime = Runtime(specs, cfg["device"], cfg["threads"])
            for index in range(job["step"] - offset, train_steps):
                seed_batch = sample_seed(job, f"practice-{pair_index}", index)
                lineups = MatchBatch(cfg["c"], lambda: test_lineups(
                    roster, target, source, cfg["c"], seed_batch, control=control))
                for _ in runtime.batches(lineups, seed_batch, {source}, cfg["parallel"]):
                    pass
                job["temporary"]["challenger"] = store.save_weights(runtime.dump(source))
                yield len(lineups), None, {}
            test_seed = sample_seed(job, "heldout", pair_index)
            lineups = MatchBatch(cfg["testGames"], lambda: test_lineups(
                roster, target, source, cfg["testGames"], test_seed))
            mean = metrics.mean_return(runtime.batches(lineups, test_seed, set(), cfg["parallel"]), target)
            job["temporary"].clear()
            if control:
                job["before"] = mean
                record = None
            else:
                before = job.pop("before")
                record = dict(target=target, challenger=source, before=before, after=mean,
                              drop=before - mean, mode="strict" if cfg["strict"] else "quick",
                              pool=job["pool"], version=version(world, job["pool"]), job=job["id"])
            yield len(lineups), record, {}
            offset += train_steps + 1


def gate_matches(seed, available, label, count):
    rng = Random(seed)
    for _ in range(count):
        seats = [label, *rng.sample(available, 3)]
        rng.shuffle(seats)
        yield tuple(seats)


def trainee_games(batches, key):
    # Don't count a historical version of the trainee as a second current seat.
    aliases = {"trainee": key, key: "历史版本"}
    for lineups, net, results in batches:
        yield [tuple(aliases.get(name, name) for name in row) for row in lineups], net, results


def rollback(store, world, job):
    cfg = job["config"]
    start = world["trainingGames"]
    key = cfg["target"]
    width = cfg["k"] + 1
    stages = cfg["generations"]
    for stage, generation in enumerate(stages):
        offset = width * stage
        if job["step"] >= offset + width:
            continue
        snapshot = next(h for h in world["history"] if h["generation"] == generation)
        survivors = [bot for bot in snapshot["ranking"] if bot not in snapshot["retired"]]
        gate = survivors[-1]
        specs = store.specs(snapshot["roster"])
        # Keep a distinct alias for the historical version, even if the trainee
        # already participated in the original generation.
        specs["trainee"] = store.specs({key: world["bots"][key]})[key]
        if job["temporary"].get("trainee"):
            specs["trainee"]["weights"] = store.weights / job["temporary"]["trainee"]
        runtime = Runtime(specs, cfg["device"], cfg["threads"])
        available = [name for name in snapshot["roster"] if name != gate]
        for index in range(job["step"] - offset, cfg["k"]):
            seed = sample_seed(job, f"rollback-{generation}", index)
            team = ["trainee", *Random(seed).sample(available, 3)]
            lineups = MatchBatch(cfg["c"], lambda: balanced_seats(team, cfg["c"], Random(seed)),
                                 dict.fromkeys(team, cfg["c"]))
            with store.connect(False) as db:
                stats = {key: read(db, "stats/train/" + key, metrics.empty())}
            games = runtime.batches(lineups, seed, {"trainee"}, cfg["parallel"])
            records = training_records(job, stats, trainee_games(games, key), start)
            start += len(lineups)
            updates = {}
            if "trainee" in runtime.updated:
                job["temporary"]["trainee"] = store.save_weights(runtime.dump("trainee"))
                updates[key] = job["temporary"]["trainee"]
            yield len(lineups), records, updates
        seed = sample_seed(job, "gate", generation)
        means = []
        for label in (gate, "trainee"):
            seats = MatchBatch(cfg["testGames"], lambda: gate_matches(seed, available, label, cfg["testGames"]))
            means.append(metrics.mean_return(runtime.batches(seats, seed, set(), cfg["parallel"]), label))
        passed = means[1] >= means[0]
        record = dict(generation=generation, gate=gate, threshold=means[0], mean=means[1], passed=passed)
        if not passed:
            job["total"] = job["done"] + cfg["testGames"] * 2
        yield cfg["testGames"] * 2, record, {}
        if not passed:
            return


def apply_rollback(world, job, record):
    if not record:
        return
    job.setdefault("attempts", []).append(record)
    bot = world["bots"][job["config"]["target"]]
    bot["survived"] = record["generation"] if record["passed"] else record["generation"] - 1
    if not record["passed"]:
        bot.update(death=bot["survived"] + 1, pool="retired")
    elif job["done"] == job["total"]:
        bot.update(death=None, pool="active", survived=world["generation"])
    changed(world, "active")


def run(store, job_id):
    world = store.load()
    job = current(world, job_id)
    if job["status"] != "running":
        return
    if job["kind"] in CHART_KINDS:
        tail = world.get("chartTail")
        if not job["step"] and tail and tail["scope"] == chart_scope(job):
            job.update(chartProgress=tail["progress"], recent=tail["recent"])
        if job.get("chartProgress") and not job["recent"]:
            # Older workers flushed a point on pause but kept the interval offset.
            with store.connect(False) as db:
                chart = read(db, "chart", [])
            if chart and chart[-1]["games"] == world["trainingGames"]:
                job["chartProgress"] = 0
    execute = {"robust": robustness, "rollback": rollback}.get(job["kind"], regular)
    started, start_games = monotonic(), job["done"]
    for count, records, weights in execute(store, world, job):
        job["step"] += 1
        job["done"] += count
        job["speed"] = (job["done"] - start_games) / max(0.001, monotonic() - started)
        with store.edit() as (db, live):
            previous = current(live, job_id)
            if previous["status"] != "running":
                return
            job["request"] = previous.get("request")
            reschedule = (job["kind"] in CHART_KINDS and
                          chart_interval(previous["config"]) != chart_interval(job["config"]))
            if job["kind"] == "evaluate":
                commit_evaluation(db, live, job, records)
            elif job["kind"] == "robust":
                if records:
                    live["bots"][records["target"]]["robust"].append(records)
            elif job["kind"] == "rollback" and isinstance(records, dict):
                apply_rollback(live, job, records)
            else:
                record_batch(db, live, job, records, weights, count)
            if reschedule:
                job["config"]["chartInterval"] = chart_interval(previous["config"])
                job["chartProgress"] = 0
                job["recent"].clear()
            if job["done"] == job["total"]:
                job["status"] = "completed"
                if job["config"]["autoEval"] and job["request"] != "cancel":
                    cfg = job["config"]
                    config = dict(cfg, kind="evaluate", mode="random", autoEval=False,
                                  totalGames=cfg.get("evalGames", cfg["c"]),
                                  seed=sample_seed(job, "autoeval", 0) % 2**32)
                    auto = enqueue(live, config)
                    live["jobs"].remove(auto)
                    live["jobs"].insert(live["jobs"].index(previous), auto)
                    if job["request"] == "pause":
                        auto["status"] = "paused"
            elif job["request"]:
                job["status"] = "paused" if job["request"] == "pause" else "cancelled"
            previous.update(job)
            if job["status"] in ("completed", "cancelled"):
                finish(db, live, previous)
        if job["status"] != "running":
            break
        if job["step"] % 16 == 0 and job["kind"] != "evaluate":
            store.collect()
    store.collect()


if __name__ == "__main__":
    store = Store(sys.argv[1])
    job_id = sys.argv[2]
    try:
        run(store, job_id)
    except Exception as error:
        traceback.print_exc()
        with store.edit() as (db, world):
            job = current(world, job_id)
            job.update(status="failed", error=str(error)[:600] or type(error).__name__)
            finish(db, world, job)
        store.collect()
