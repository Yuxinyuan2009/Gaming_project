"""Verify and test trained stage-three candidates while PPO controls run."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
from stage2 import RUNS, LEARNERS, key
from stage2_train import init, paired, write
from stage3 import OUT, INTERVENTIONS, evaluate, contrast, detail, variants
from stage3_train import stable
from auction_engine import native


def main():
    init()
    native()
    original=json.loads((RUNS/"locked.json").read_text())
    lock=json.loads((OUT/"development.json").read_text())
    if len(lock["lines"])!=3:
        raise RuntimeError("All three training lines must finish before verification")
    with ProcessPoolExecutor(1,initializer=init) as pool:
        confirm=[]
        for g in range(4):
            group={}
            for seed in LEARNERS:
                old=variants(original,seed)
                simple={**old,**INTERVENTIONS[lock["prefix"]]}
                group[seed]={name:evaluate(pool,"verify3",g,256,key(seed),policy)
                             for name,policy in (("new",lock["lines"][str(seed)]["policy"]),
                                                 ("old",old),("simple",simple))}
            confirm.append(group)
        lock["confirm"]={f"new-{k}":contrast(confirm,"new",k) for k in ("old","simple")}
        lock["use_trained"]=stable(lock["confirm"]["new-simple"])
        write(OUT/"primary-lock.json",lock)
        print("verification",lock["confirm"],lock["use_trained"],flush=True)
        report={}
        for split,count in (("test3",3),("novel3",1)):
            groups=[]
            for g in range(count):
                group={}
                quit_now=evaluate(pool,split,g,1500,"exit",{})
                for seed in LEARNERS:
                    old=variants(original,seed)
                    simple={**old,**INTERVENTIONS[lock["prefix"]]}
                    trained=lock["lines"][str(seed)]["policy"]
                    data={"old":evaluate(pool,split,g,1500,key(seed),old),
                          "trained":evaluate(pool,split,g,1500,key(seed),trained),
                          "exit":quit_now,
                          "long_ppo":evaluate(pool,split,g,1500,f"C-{seed}-ppo-steps",{})}
                    data["simple"]=data["old"] if simple==old else evaluate(pool,split,g,1500,key(seed),simple)
                    data["selected"]=data["trained" if lock["use_trained"] else "simple"]
                    group[seed]=data
                    print(split,g,seed,{k:round(v[:,0].mean()) for k,v in data.items()},flush=True)
                groups.append(group)
                np.savez_compressed(OUT/f"primary-{split}-{g}.npz",
                                    **{f"{s}-{k}":v for s,d in group.items() for k,v in d.items()})
            report[split]={}
            for name in ("trained","selected"):
                blocks=[np.column_stack([group[s][name][:,0].reshape(-1,4).mean(1)
                                         for s in LEARNERS]) for group in groups]
                report[split][name]=dict(contrasts={k:contrast(groups,name,k) for k in ("exit","old","long_ppo")},
                                         absolute=paired([np.column_stack((b,b.mean(1))) for b in blocks])[-1])
            report[split]["groups"]=[{str(s):{k:detail(v) for k,v in d.items()}
                                      for s,d in group.items()} for group in groups]
            write(OUT/"primary-report.json",report)


if __name__=="__main__":
    main()
