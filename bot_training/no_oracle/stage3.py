"""Frozen interventions and isolated no-Oracle module training."""
from concurrent.futures import ProcessPoolExecutor
import json
import time

import numpy as np
from stage2 import LEARNERS, DEVELOPMENT, RUNS, SPLITS, key, seeds, play, scores, choose
from stage2_train import init, metrics, paired, write, joined, fit, EXTERNAL
from auction_engine import native

OUT = RUNS.parent / "stage3"
SPLITS.update({name:30+i for i,name in enumerate(
    ("diag3","fit3","cal3","check3","learn3","dev3","verify3","test3","novel3","r4train3","r4dev3"))})
INTERVENTIONS = {"A":{}, "B":{"skip_tools":True}, "C":{"delay":True},
                 "D":{"skip_tools":True,"delay":True}}


def pools(split):
    a,b = map(key,DEVELOPMENT)
    e,f = key(DEVELOPMENT[0],30720),key(DEVELOPMENT[1],12288)
    if split in ("test3","novel3"):
        return [EXTERNAL["linear"]] if split=="novel3" else list(EXTERNAL.values())[:3]
    if split in ("fit3","learn3","r4train3"):
        x,y,z = map(key,LEARNERS)
        return [(x,y,z),("E-final",x,y),(key(LEARNERS[2],30720),x,"E-best"),(y,z,z)]
    if split in ("check3","verify3"):
        return [(b,a,f),(a,b,a),("E-best",a,b),("E-final",f,b)]
    return [(a,e,b),(a,a,a),(b,b,b),("E-final",a,b)]


def jobs(split,group,n,agent,config,*,rotate=True,offset=0,phase=9,feedback="paired"):
    scene = seeds(split,group,n+offset)[offset:]
    if rotate:
        scene = np.repeat(scene,4,axis=0)
    seats = np.arange(len(scene))%4
    table = pools(split)[group]
    return [(scene[i:i+128],seats[i:i+128],[table]*len(seats[i:i+128]),agent,config,phase,feedback)
            for i in range(0,len(scene),128)]


def simulate(job):
    net,_,_,_,detail = play(*job[:5],diagnostic=True)
    return np.column_stack((net,detail))


def evaluate(pool,split,group,n,agent,config):
    return np.concatenate(list(pool.map(simulate,jobs(split,group,n,agent,config),chunksize=3)))


def variants(lock,seed):
    line = lock["lines"][str(seed)]
    cfg = {"range":lock["range"],"5":line["models"][line["selected5"]]}
    if lock["enable4"]:
        cfg["4"] = line["round4"]["model"]
    return cfg


def detail(array):
    m = metrics(array)
    m["by_round"] = {}
    for label, low,high in (("early",1,3),("four",4,4),("late",5,6)):
        mask = (array[:,4]>=low)&(array[:,4]<=high)
        m["by_round"][label] = dict(games=int(mask.sum()),net=float(array[mask,0].sum()/len(array)),
                                    trade=float(array[mask,12].sum()/len(array)),
                                    conditional=float(array[mask,0].mean()) if mask.any() else None)
    return m


def contrast(groups, treatment, baseline):
    blocks = []
    for group in groups:
        x = np.column_stack([(group[s][treatment][:,0]-group[s][baseline][:,0]).reshape(-1,4).mean(1)
                             for s in LEARNERS])
        blocks.append(np.column_stack((x,x.mean(1))))
    p = paired(blocks)
    return dict(seeds=dict(zip(map(str,LEARNERS),p[:3])),pooled=p[-1])


def diagnostic(pool,lock,n):
    output = {}
    for base in ("stage2","ppo"):
        groups = []
        for g in range(4):
            group = {}
            for seed in LEARNERS:
                agent = key(seed) if base=="stage2" else f"C-{seed}-ppo-steps"
                config = variants(lock,seed) if base=="stage2" else {"range":lock["range"]}
                group[seed] = {name:evaluate(pool,"diag3",g,n,agent,{**config,**override})
                               for name,override in INTERVENTIONS.items()}
                group[seed]["exit"] = evaluate(pool,"diag3",g,n,"exit",{})
                print("diagnostic",base,g,seed,{k:round(v[:,0].mean()) for k,v in group[seed].items()},flush=True)
            groups.append(group)
            np.savez_compressed(OUT/f"diag-{base}-{g}.npz",**{f"{s}-{k}":v for s,values in group.items() for k,v in values.items()})
        for group in groups:
            for run in group.values():
                run["effect"] = run["D"]-run["C"]
                run["tools"] = run["B"]-run["A"]
        stats = {f"{a}-{b}":contrast(groups,a,b) for a,b in
                 (("B","A"),("D","C"),("C","A"),("D","B"),("D","A"),("effect","tools"),("A","exit"),("D","exit"))}
        output[base] = dict(contrasts=stats,groups=[{str(s):{k:detail(v) for k,v in runs.items()
                                                            if k in (*INTERVENTIONS,"exit")}
                                                     for s,runs in group.items()} for group in groups])
        write(OUT/"diagnostic.json",output)
    return output


def main():
    init()
    native()
    OUT.mkdir(parents=True,exist_ok=True)
    lock = json.loads((RUNS/"locked.json").read_text())
    with ProcessPoolExecutor(3,initializer=init) as pool:
        diagnostic(pool,lock,256)


if __name__=="__main__":
    main()
