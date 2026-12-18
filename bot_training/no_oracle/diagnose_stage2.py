"""Measure out-of-sample score calibration for the frozen fifth-round scorer."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np

from stage2 import RUNS, key, scores
from stage2_train import init, joined, tasks, write
from auction_engine import native


def main():
    init()
    native()
    lock = json.loads((RUNS/"locked.json").read_text())
    output = {}
    with ProcessPoolExecutor(3,initializer=init) as pool:
        for seed,line in lock["lines"].items():
            options = line["models"][line["selected5"]]
            bins = []
            for group in range(3):
                config = {"range":lock["range"]}
                if lock.get("enable4"):
                    config["4"] = line["round4"]["model"]
                data,_,_ = joined(pool,tasks("test",group,512,key(int(seed)),config,9,rotate=True))
                chosen,pred = scores(options,data)
                i = np.arange(len(chosen))
                estimate = pred[i,chosen]*1e6
                observed = data["net"][i,chosen]-data["net"][:,0]
                active = chosen!=0
                bins.append(np.column_stack((estimate[active],observed[active])))
            distribution = np.concatenate(bins)
            order = np.argsort(distribution[:,0])
            output[seed] = [dict(states=int(len(rows)),predicted=float(distribution[rows,0].mean()),
                                 actual=float(distribution[rows,1].mean()))
                            for rows in np.array_split(order,5) if len(rows)]
    write(RUNS/"calibration.json",output)


if __name__=="__main__":
    main()
