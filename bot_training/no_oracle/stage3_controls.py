"""Compare the frozen main test against post-training PPO controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from stage3 import OUT, LEARNERS, evaluate, contrast
from stage2_train import init, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("budget",choices=("steps","cpu"))
    budget=parser.parse_args().budget
    init()
    result={}
    with ProcessPoolExecutor(3,initializer=init) as pool:
        for split,n in (("test3",3),("novel3",1)):
            groups=[]
            for g in range(n):
                group={}
                with np.load(OUT/f"primary-{split}-{g}.npz") as f:
                    for seed in LEARNERS:
                        data={k:f[f"{seed}-{k}"] for k in ("old","trained","exit")}
                        data["ppo"]=evaluate(pool,split,g,1500,f"C-{seed}-ppo-stage3-{budget}",{})
                        group[seed]=data
                groups.append(group)
                print(split,g,budget,flush=True)
            result[split]={k:contrast(groups,k,"ppo") for k in ("old","trained","exit")}
            write(OUT/f"{budget}-control.json",result)


if __name__=="__main__":
    main()
