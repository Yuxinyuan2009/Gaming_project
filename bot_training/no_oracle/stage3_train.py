"""Train the module indicated by the frozen diagnostic and run locked tests."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
from stage3 import OUT, INTERVENTIONS, LEARNERS, RUNS, contrast, detail, evaluate, jobs, variants
from stage2 import key
from stage2_train import continue_ppo, fit, init, joined, paired, write
from auction_engine import native


def stable(result):
    return result["pooled"]["ci95"][0]>0 and sum(v["gain"]>0 for v in result["seeds"].values())>=2


def route(report):
    r = report["stage2"]["contrasts"]
    tools = stable(r["B-A"]) and stable(r["D-C"])
    delay = stable(r["C-A"]) and stable(r["D-B"])
    if tools and delay:
        tools = r["B-A"]["pooled"]["gain"]>=r["C-A"]["pooled"]["gain"]
        delay = not tools
    if tools:
        return "tool","B"
    if delay:
        return "round3","C"
    if stable(r["effect-tools"]) and stable(r["D-A"]):
        return "late","D"
    return "calibration","A"


def sample(pool,split,agent,config,step,states):
    arrays = []
    steps, cpu, openings = 0,0.,0
    while sum(len(x["x"]) for x in arrays)<states and openings<100000:
        g = (openings//2048)%4
        offset = (openings//8192)*2048
        data, used, seconds = joined(pool,jobs(split,g,2048,agent,config,rotate=False,
                                             offset=offset,phase=step))
        openings += 2048
        steps += used
        cpu += seconds
        if data is not None:
            arrays.append(data)
    data = {k:np.concatenate([x[k] for x in arrays])[:states] for k in arrays[0]}
    stat = dict(states=len(data["x"]),openings=openings,steps=steps,cpu=cpu,labels=int(data["seen"].sum()))
    print("collection",split,agent,step,stat,flush=True)
    return data,stat


def development(pool,agent,config,step,split="dev3"):
    data, steps, cpu = [],0,0.
    for g in range(4):
        values,k,t = joined(pool,jobs(split,g,512,agent,config,phase=step))
        data.append(values)
        steps += k
        cpu += t
    return data,dict(steps=steps,cpu=cpu)


def calibrate(pool,agent,config):
    parts = {}
    steps,cpu = 0,0.
    for split in ("fit3","cal3","check3"):
        arrays=[]
        for g in range(4):
            d,k,t = joined(pool,jobs(split,g,512,agent,config,feedback="calibration"))
            i = np.arange(len(d["best"]))
            arrays.append(np.column_stack((d["score"],(d["net"][i,d["best"]]-d["net"][:,0])/1e6)))
            steps += k
            cpu += t
        parts[split] = np.concatenate(arrays)
    x,y = parts["fit3"].T
    slope = max(0.,float(np.mean((x-x.mean())*(y-y.mean()))/max(np.var(x),1e-12)))
    intercept = float(y.mean()-slope*x.mean())
    affine = max(0.,-intercept/slope)*1e6 if slope else (0. if intercept>0 else 1e12)
    def gain(data,tau):
        return float(data[data[:,0]>tau/1e6,1].sum()*1e6/8192)
    grid = (0,5000,10000,20000,40000,80000,120000,1e12)
    tuned = max(grid,key=lambda t:gain(parts["cal3"],t))
    original = config["5"]["threshold"]
    cutoffs = dict(old=original, affine=affine,tuned=tuned,pass_all=1e12)
    result = dict(intercept=intercept,slope=slope,steps=steps,cpu=cpu,cutoffs=cutoffs,
                  check={k:gain(parts["check3"],t) for k,t in cutoffs.items()},
                  calibration_states={k:len(v) for k,v in parts.items()})
    for k,v in parts.items():
        result.setdefault("bias",{})[k] = [float(v[:,0].mean()*1e6),float(v[:,1].mean()*1e6)]
    return result


def main():
    init()
    native()
    stage2 = json.loads((RUNS/"locked.json").read_text())
    direction,prefix = route(json.loads((OUT/"diagnostic.json").read_text()))
    lock = dict(direction=direction,prefix=prefix,lines={})
    print("direction",direction,prefix,flush=True)
    with (ProcessPoolExecutor(3,initializer=init) as pool,
          ProcessPoolExecutor(3,initializer=init) as ppo_pool):
        ppo = {}
        for seed in LEARNERS:
            agent = key(seed)
            old = variants(stage2,seed)
            cfg = {**old,**INTERVENTIONS[prefix]}
            cal = calibrate(pool,agent,cfg)
            data,s5 = sample(pool,"learn3",agent,cfg,9,4096)
            dev,d5 = development(pool,agent,cfg,9)
            m5,v5 = {},{}
            for mode in ("absolute","direct"):
                m5[mode],v5[mode] = fit(data,dev,mode,seed)
            choice = max(v5,key=lambda m:v5[m]["gain"])
            # Respect the prior policy as an option on the selection data.
            cfg["5"] = m5[choice] if v5[choice]["gain"]>0 else old["5"]
            data,s4 = sample(pool,"r4train3",agent,cfg,7,4096)
            dev,d4 = development(pool,agent,cfg,7,"r4dev3")
            m4,v4 = fit(data,dev,"direct",seed)
            cfg["4"] = m4 if v4["gain"]>0 else old["4"]
            supplemental = {}
            budgets = [cal,s5,d5,s4,d4]
            train_cpu = sum(v["cpu"] for v in v5.values())+v4["cpu"]
            if direction in ("tool","round3"):
                step = 8 if direction=="tool" else 5
                data,info = sample(pool,"learn3",agent,cfg,step,4096)
                dev,dev_info = development(pool,agent,cfg,step)
                m,v = fit(data,dev,"direct",seed)
                field = "tool" if direction=="tool" else "3"
                if v["gain"]>0:
                    cfg[field] = m
                supplemental = dict(stats=info,fit=v,model=m)
                budgets.extend((info,dev_info))
                train_cpu += v["cpu"]
            budget = dict(steps=sum(t["steps"] for t in budgets),cpu=sum(t["cpu"] for t in budgets)+train_cpu)
            lock["lines"][str(seed)] = dict(policy=cfg,calibration=cal,fifth=v5,fourth=v4,additional=supplemental,
                                            collection=[s5,s4],budget=budget)
            ppo[seed] = ppo_pool.submit(continue_isolated,seed,budget)
            write(OUT/"development.json",lock)
        confirm = []
        for g in range(4):
            group={}
            for seed in LEARNERS:
                old=variants(stage2,seed)
                group[seed] = {name:evaluate(pool,"verify3",g,256,key(seed),config)
                               for name,config in (("new",lock["lines"][str(seed)]["policy"]),
                                                   ("old",old),("simple",{**old,**INTERVENTIONS[prefix]}))}
            confirm.append(group)
        lock["confirm"]={f"new-{b}":contrast(confirm,"new",b) for b in ("old","simple")}
        lock["use_trained"]=stable(lock["confirm"]["new-simple"])
        for seed,job in ppo.items():
            lock["lines"][str(seed)]["ppo"]=job.result()
        write(OUT/"locked.json",lock)
        external(pool,lock,stage2)


def continue_isolated(seed,budget):
    return continue_ppo(seed,budget["steps"],budget["cpu"],suffix="stage3")


def external(pool,lock,stage2):
    report = {}
    for split,groups in (("test3",3),("novel3",1)):
        rows=[]
        for g in range(groups):
            group={}
            quit_now=evaluate(pool,split,g,1500,"exit",{})
            for s in LEARNERS:
                old=variants(stage2,s)
                simple={**old,**INTERVENTIONS[lock["prefix"]]}
                raw=lock["lines"][str(s)]["policy"]
                plan={"old":(key(s),old),"simple":(key(s),simple),"trained":(key(s),raw),
                      "long_ppo":(f"C-{s}-ppo-steps",{}),"cpu_ppo":(f"C-{s}-ppo-stage3-cpu",{}),
                      "steps_ppo":(f"C-{s}-ppo-stage3-steps",{})}
                data={"exit":quit_now}
                for name,(agent,cfg) in plan.items():
                    data[name]=evaluate(pool,split,g,1500,agent,cfg)
                data["selected"]=data["trained" if lock["use_trained"] else "simple"]
                group[s]=data
                print("external",split,g,s,{k:round(v[:,0].mean()) for k,v in data.items()},flush=True)
            rows.append(group)
            np.savez_compressed(OUT/f"{split}-{g}.npz",**{f"{s}-{name}":value for s,data in group.items()
                                                        for name,value in data.items()})
        values=[np.column_stack([group[s]["selected"][:,0].reshape(-1,4).mean(1) for s in LEARNERS])
                for group in rows]
        report[split]=dict(contrasts={name:contrast(rows,"selected",name) for name in
                                     ("exit","old","simple","long_ppo","cpu_ppo","steps_ppo")},
                           absolute=paired([np.column_stack((b,b.mean(1))) for b in values])[-1],
                           groups=[{str(s):{k:detail(v) for k,v in data.items()} for s,data in row.items()} for row in rows])
        write(OUT/"report.json",report)


if __name__=="__main__":
    main()
