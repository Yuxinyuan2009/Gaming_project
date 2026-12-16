"""Same-table evaluation through the arena runtime, with synchronized seeds."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from stage2 import ROOT, RUNS, LEARNERS
from stage2_train import init, paired, write
from auction_engine import native
from arena.policy import import_checkpoint
from arena.runner import Runtime


def run(task):
    seed, rival = task
    folder = RUNS / f"arena-{seed}"
    specs = {"new": dict(folder=folder,seed=seed,weights=folder/"snapshot.pt"),
             "base": dict(builtin="learned-100k"), "hand": dict(builtin="estimate")}
    if rival == "original":
        path = RUNS / f"original-{seed}"
        specs["rival"] = dict(folder=path,seed=seed,weights=folder/"snapshot.pt")
    elif rival == "round45":
        path = ROOT / "bot_training/round5/strengthened/arena_export"
        specs["rival"] = dict(folder=path,seed=seed,weights=None)
    elif rival == "linear":
        path = ROOT / "bot_training/linear_arena"
        specs["rival"] = dict(folder=path,seed=seed,weights=None)
    else:
        specs["rival"] = dict(builtin=rival)
    runtime = Runtime(specs)
    ids = ["new","rival","base","hand"]
    rows = list(runtime.run([ids[-i:]+ids[:-i] for i in range(4)]*1500,82160549,set(),128))
    values = np.array([[r["net"][r["players"].index(k)] for k in ids[:2]] for r in rows])
    print(seed,rival,values.mean(0).tolist(),flush=True)
    return values


if __name__=="__main__":
    init()
    native()
    for seed in LEARNERS:
        folder = RUNS / f"arena-{seed}"
        source = RUNS / f"original-{seed}"
        source.mkdir(exist_ok=True)
        (source/"model.py").write_bytes((folder/"model.py").read_bytes())
        config = json.loads((folder/"config.json").read_text())
        (source/"config.json").write_text(json.dumps({"range":config["range"]}))
        (folder/"snapshot.pt").write_bytes(import_checkpoint(folder,seed,folder/"weights.pt",resume=False))
    rivals = ("original","estimate","learned-100k","learned-round5","round45","linear")
    result = {}
    with ProcessPoolExecutor(3,initializer=init) as pool:
        for rival in rivals:
            arrays = list(pool.map(run,[(seed,rival) for seed in LEARNERS]))
            delta = np.column_stack([a[:,0]-a[:,1] for a in arrays])
            measures = paired([np.column_stack((delta,delta.mean(1)))])
            result[rival] = dict(seed_gains=dict(zip(map(str,LEARNERS),measures[:3])),
                                 pooled=measures[3], mean_net=np.stack(arrays).mean((0,1)).tolist(),
                                 games_per_seed=len(delta))
            write(RUNS/"duel.json",result)
