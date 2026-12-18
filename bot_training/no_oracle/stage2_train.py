"""Run the locked stage-two experiment and paired external comparisons."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time

import numpy as np
import torch

from stage2 import (CHECKPOINTS, DEVELOPMENT, LEARNERS, RUNS, branch_batch, choose, distinct,
                    environment, features, key, opponents, play, seeds)
from auction_engine import native

MODES = ("single", "absolute", "direct", "split", "no_history")
THRESHOLDS = (0,5000,10000,20000)
EXTERNAL = {
    "hand": ("estimate","estimate","fixed"),
    "mixed": ("estimate","learned-100k-value","learned-100k"),
    "trained": ("learned-100k",)*3,
    "linear": ("linear","learned-100k","learned-100k"),
}
BASELINES = ("exit","estimate","learned-100k","learned-round5","linear","round45")


def write(path, result):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(path)


def init(threads=1):
    torch.set_num_threads(threads)


def tasks(split,group,count,seed,config,phase,*,start=0,rooms=128,rotate=False,feedback="paired"):
    scenes = seeds(split,group,count+start)[start:]
    if rotate:
        scenes = np.repeat(scenes,4,axis=0)
    seats = np.arange(len(scenes))%4
    if split in ("test","novel"):
        lineups = [list(EXTERNAL.values())[group]]*len(seats)
    else:
        pool = "confirm" if split=="confirm" else "dev" if split=="dev" else "train"
        lineups = [opponents(pool,start+i,group) for i in range(len(seats))]
    return [(scenes[i:i+rooms],seats[i:i+rooms],lineups[i:i+rooms],seed,config,phase,feedback)
            for i in range(0,len(scenes),rooms)]


def collect_task(item):
    start = time.process_time()
    data, steps = branch_batch(*item[:-1],feedback=item[-1])
    return data,steps,time.process_time()-start


def eval_task(item):
    start = time.process_time()
    net, _, _, steps, detail = play(*item[:-2],diagnostic=True)
    return np.column_stack((net,detail)),steps,time.process_time()-start


def joined(pool, work):
    results = list(pool.map(collect_task,work,chunksize=1))
    parts = [data for data,_,_ in results if data is not None]
    data = {k:np.concatenate([part[k] for part in parts]) for k in parts[0]} if parts else None
    return data,sum(n for _,n,_ in results),sum(seconds for *_,seconds in results)


def quote_range(pool):
    config = {"range":[1000,3000000]}
    positives = []
    for seed in LEARNERS:
        work = tasks("pilot",0,2048,key(seed),config,9,feedback="single")
        data,_,_ = joined(pool,work)
        public = data["public"]
        positives.extend(public[public>0].tolist())
    return np.quantile(positives,[.05,.95]).clip(1).tolist()


def collect(pool, seed, config, split, phase, feedback, states=8192, *,
            budget_steps=None,budget_cpu=None):
    start, actions, cpu = 0,0,0.
    parts, measured = [],0
    cap = 100000
    while start<cap:
        count = min(4096,cap-start)
        data,used,seconds = joined(pool,tasks(split,0,count,seed,config,phase,start=start,feedback=feedback))
        start += count
        actions += used
        cpu += seconds
        if data is not None:
            parts.append(data)
            measured += len(data["x"])
        if ((budget_steps is not None and actions>=budget_steps) or
            (budget_cpu is not None and cpu>=budget_cpu) or
            (budget_steps is None and budget_cpu is None and measured>=states)):
            break
    if not parts:
        raise RuntimeError("No eligible states before opening cap")
    result = {k:np.concatenate([part[k] for part in parts]) for k in parts[0]}
    if budget_steps is None and budget_cpu is None:
        result = {k:array[:states] for k,array in result.items()}
    used_data = len(result["x"])
    stats = dict(openings=start,states=used_data,observed=measured,steps=actions,cpu=cpu,
                 labels=int(result["seen"].sum()),candidate_support=result["seen"].sum(0).tolist())
    print("collect",seed,split,feedback,stats,flush=True)
    return result,stats


def validation(pool, seed, config, phase):
    result = []
    for group in range(4):
        data,_,_ = joined(pool,tasks("dev",group,512,seed,config,phase,rotate=True))
        result.append(data)
    return result


def fit(data,dev,mode,seed):
    from torch import nn

    start = time.process_time()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x,bids = data["x"],data["bids"]
    raw = features(bids,data["high"],data["minimum"])
    mask = data["seen"].copy()
    if mode in ("direct","split","no_history"):
        mask[:,0] = False
    if mode=="no_history":
        mask[:,-2] = False
    keep = mask.any(1)
    xm,xs = x[keep].mean(0),x[keep].std(0)
    am,ass = raw[mask].mean(0),raw[mask].std(0)
    xs[xs<1e-7] = 1
    ass[ass<1e-7] = 1
    encoder = nn.Sequential(nn.Linear(x.shape[1],64),nn.ReLU(),nn.Linear(64,32),nn.ReLU())
    head = nn.Sequential(nn.Linear(37,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),
                         nn.Linear(16,2 if mode=="split" else 1))
    params = [*encoder.parameters(),*head.parameters()]
    optimizer = torch.optim.Adam(params,lr=.001)

    def tensor(x):
        return torch.as_tensor(x,dtype=torch.float32)

    def predict(state,act):
        code = encoder(state)[:,None].expand(-1,act.shape[1],-1)
        out = head(torch.cat((code,act),-1))
        if mode=="split":
            both = torch.nn.functional.softplus(out)
            return both[:,:,0]-both[:,:,1],both
        return out[:,:,0],None

    def export(threshold):
        def layers(seq):
            return [(layer.weight.detach().T.tolist(),layer.bias.detach().tolist())
                    for layer in seq if isinstance(layer,nn.Linear)]
        return dict(mode=mode,threshold=threshold,xm=xm.tolist(),xs=xs.tolist(),am=am.tolist(),
                    **{"as":ass.tolist()},encoder=layers(encoder),head=layers(head),
                    no_history=mode=="no_history")

    target = data["net"] if mode in ("single","absolute") else data["net"]-data["net"][:,:1]
    tx,ta,ty,tm = tensor((x-xm)/xs),tensor((raw-am)/ass),tensor(target/1e6),torch.from_numpy(mask)
    valid_indices = np.flatnonzero(keep)
    dev_inputs = []
    for d in dev:
        a = features(d["bids"],d["high"],d["minimum"])
        m = distinct(d["bids"])
        if mode=="no_history":
            m[:,-2] = False
        dev_inputs.append((tensor((d["x"]-xm)/xs),tensor((a-am)/ass),m))
    best, patience = None,0
    for epoch in range(1,21):
        order = rng.permutation(valid_indices)
        for low in range(0,len(order),512):
            chunk = order[low:low+512]
            predicted,both = predict(tx[chunk],ta[chunk])
            truth = ty[chunk]
            err = (predicted-truth).square()
            if both is not None:
                err += .25*((both[:,:,0]-truth.clamp_min(0)).square()+
                            (both[:,:,1]-(-truth).clamp_min(0)).square())
            m = tm[chunk]
            loss = ((err*m).sum(1)/m.sum(1)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
            optimizer.step()
        validation_gains = np.zeros((len(THRESHOLDS),len(dev)))
        with torch.no_grad():
            for j,(d,(vx,va,mask)) in enumerate(zip(dev,dev_inputs,strict=True)):
                value = predict(vx,va)[0].numpy()
                if mode in ("single","absolute"):
                    value = value-value[:,:1]
                for i,tau in enumerate(THRESHOLDS):
                    col = choose(d["bids"],value,mask,tau)
                    validation_gains[i,j] = (d["net"][np.arange(len(col)),col]-d["base"]).sum()/2048
        means = validation_gains.mean(1)
        best_tau = int(means.argmax())
        result = float(means[best_tau])
        if best is None or result>best[0]:
            best = result,export(THRESHOLDS[best_tau]),epoch,validation_gains[best_tau].tolist()
            patience = 0
        else:
            patience += 1
            if patience>=4:
                break
    result,model,epoch,groups = best
    summary = dict(gain=result,epoch=epoch,threshold=model["threshold"],groups=groups,worst=min(groups),
                   cpu=time.process_time()-start)
    print("fit",seed,mode,summary,flush=True)
    return model,summary


def eval_run(pool,split,group,count,agent,config,rotate=True):
    work = tasks(split,group,count,agent,config,9,rotate=rotate)
    parts = list(pool.map(eval_task,work,chunksize=2))
    return np.concatenate([data for data,_,_ in parts])


def metrics(values):
    net,won,overpaid,fees,rounds = values[:,:5].T
    result = dict(games=len(net),net=float(net.mean()),win=float(won.mean()),
                  overpaid=float(overpaid.sum()/max(1,won.sum())),fees=float(fees.mean()),
                  final_round=float(rounds.mean()),bids={},
                  role_net={str(r):float(net[values[:,11]==r].mean()) for r in np.unique(values[:,11])})
    for step,bid in enumerate(values[:,5:11].T,1):
        active = bid>=0
        amount = bid[active]
        result["bids"][step] = dict(seats=len(amount),reach=float(active.mean()),
                                    pass_rate=float((amount==0).mean()) if len(amount) else None,
                                    minimum=float((amount==1).mean()) if len(amount) and step<6 else None,
                                    quantiles=np.quantile(amount[amount>0],[.1,.5,.9]).tolist()
                                    if (amount>0).any() else None)
    return result


def paired(blocks, seed=27811):
    rng = np.random.default_rng(seed)
    bootstrap = np.zeros((5000,blocks[0].shape[1]))
    for data in blocks:
        for start in range(0,len(bootstrap),50):
            index = rng.integers(len(data),size=(50,len(data)))
            bootstrap[start:start+50] += data[index].mean(1)/len(blocks)
    mean = np.mean([data.mean(0) for data in blocks],0)
    stack = np.column_stack((mean,np.quantile(bootstrap,.025,axis=0),np.quantile(bootstrap,.975,axis=0)))
    return [dict(gain=float(a),ci95=[float(b),float(c)]) for a,b,c in stack]


def confirmation(pool,entries):
    output = {}
    for seed,(agent,config) in entries.items():
        gains,against_pass = [],[]
        for group in range(4):
            new,old,quit5 = [eval_run(pool,"confirm",group,512,agent,variant)[:,0]
                            for variant in (config,{"range":config["range"]},
                                            {"range":config["range"],"rule":"pass"})]
            gains.append(float((new-old).mean()))
            against_pass.append(float((new-quit5).mean()))
        output[seed] = dict(groups=gains,gain=float(np.mean(gains)),pass_gain=float(np.mean(against_pass)))
        print("confirmation",seed,output[seed],flush=True)
    return output


def checkpoint_ready():
    return all((CHECKPOINTS/(key(seed)+".pt")).exists() for seed in (*LEARNERS,*DEVELOPMENT))


def continue_ppo(seed, step_budget, cpu_budget, suffix=None):
    from random import Random
    from train import AuctionEnvironment, Model, optimize, rollout

    checkpoint = torch.load(CHECKPOINTS/(key(seed)+".pt"),weights_only=True)
    actor = Model("C")
    actor.load_state_dict(checkpoint["model"])
    optimizer = torch.optim.Adam(actor.parameters(),lr=.0003)
    optimizer.load_state_dict(checkpoint["optimizer"])
    rng = Random()
    rng.setstate(checkpoint["random"])
    torch.set_rng_state(checkpoint["torch_rng"])
    env = AuctionEnvironment(128)
    pending = dict(steps=step_budget,cpu=cpu_budget)
    start = time.process_time()
    games, steps, records = 0,0,{}
    while pending:
        samples = [rollout(env,actor,[],rng,128,False) for _ in range(4)]
        optimize(actor,optimizer,samples,rng,128,checkpoint["value_loss"])
        games += 512
        steps += sum(stats[f"end_{turn}"]*min(2*turn,11)
                     for _,_,stats in samples for turn in range(1,7))
        seconds = time.process_time()-start
        for name,budget in list(pending.items()):
            if (steps if name=="steps" else seconds)>=budget:
                torch.save(dict(checkpoint,model=actor.state_dict(),optimizer=optimizer.state_dict(),
                                random=rng.getstate(),torch_rng=torch.get_rng_state(),games=50176+games),
                           CHECKPOINTS/(f"C-{seed}-ppo-{suffix}-{name}.pt" if suffix else f"C-{seed}-ppo-{name}.pt"))
                records[name] = dict(games=games,steps=steps,cpu=seconds,target=budget)
                del pending[name]
    return records


def prepare(pool,pilot_only,ppo_pool=None):
    limits = quote_range(pool)
    config = dict(range=limits)
    chosen = {}
    ppo_jobs = {}
    log = dict(range=limits,seeds=list(LEARNERS),development=list(DEVELOPMENT),lines={})
    for seed in LEARNERS:
        agent = key(seed)
        if pilot_only:
            break
        line = {}
        log["lines"][str(seed)] = line
        paired_data, paired_stats = collect(pool,agent,config,"train",9,"paired")
        single, single_stats = collect(pool,agent,config,"train",9,"single")
        dev = validation(pool,agent,config,9)
        variants = {}
        summary = {}
        for mode in MODES:
            variants[mode],summary[mode] = fit(single if mode=="single" else paired_data,dev,mode,seed)
        # Each comparison reuses the same decision architecture. The prefix
        # of the larger single-action run supplies the two budget controls.
        for metric,budget_args in (("steps",{"budget_steps":paired_stats["steps"]}),
                                   ("cpu",{"budget_cpu":paired_stats["cpu"]})):
            data, stats = collect(pool,agent,config,"budget",9,"single",**budget_args)
            name = "single_"+metric
            variants[name], summary[name] = fit(data,dev,"single",seed)
            summary[name]["collection"] = stats
        diagnostics = {}
        for name in ("sample","median","greedy"):
            diagnostics[name] = [metrics(eval_run(pool,"dev",g,512,agent,{**config,"inference":name}))
                                 for g in range(4)]
        direct, split = summary["direct"],summary["split"]
        # Guard against a decomposition win concentrated in one lineup.
        prefer_split = split["gain"]>direct["gain"] and sum(a>b for a,b in zip(split["groups"],direct["groups"]))>=3
        selected = "split" if prefer_split else "direct"
        line.update(collection=dict(paired=paired_stats,single=single_stats),fit=summary,
                    diagnostics=diagnostics,selected5=selected,models=variants)
        ppo_jobs[str(seed)] = ppo_pool.submit(continue_ppo,seed,paired_stats["steps"],
                                             paired_stats["cpu"]+summary["direct"]["cpu"])
        chosen[str(seed)] = (agent,{**config,"5":variants[selected]})
        write(RUNS/"development.json",log)
    if pilot_only:
        data,steps,cpu = joined(pool,tasks("pilot",0,2048,key(LEARNERS[0]),config,9))
        other,steps2,cpu2 = joined(pool,tasks("pilot",0,2048,key(LEARNERS[0]),config,9,rooms=256))
        for name in data:
            if name=="x":
                np.testing.assert_allclose(data[name],other[name],rtol=1e-5,atol=1e-6)
            else:
                np.testing.assert_array_equal(data[name],other[name])
        write(RUNS/"pilot.json",dict(openings=2048,states=len(data["x"]),steps=[steps,steps2],cpu=[cpu,cpu2]))
        return
    log["confirmation5"] = confirmation(pool,chosen)
    scores = list(log["confirmation5"].values())
    proceed = (np.mean([x["gain"] for x in scores])>0 and sum(x["gain"]>0 for x in scores)>=2
               and np.mean([x["pass_gain"] for x in scores])>0)
    log["proceed4"] = bool(proceed)
    if proceed:
        round4 = {}
        for seed,(agent,policy) in chosen.items():
            data,stats = collect(pool,agent,policy,"round4",7,"paired")
            dev = validation(pool,agent,policy,7)
            scoring,summary = fit(data,dev,"direct",int(seed))
            log["lines"][seed]["round4"] = dict(collection=stats,fit=summary,model=scoring)
            round4[seed] = (agent,{**policy,"4":scoring})
        log["confirmation4"] = confirmation(pool,round4)
        gain = [log["confirmation4"][s]["gain"]-log["confirmation5"][s]["gain"] for s in chosen]
        log["enable4"] = bool(np.mean(gain)>0 and sum(v>0 for v in gain)>=2)
    for seed,job in ppo_jobs.items():
        log["lines"][seed]["ppo"] = job.result()
        print("ppo control",seed,log["lines"][seed]["ppo"],flush=True)
    write(RUNS/"locked.json",log)
    external(pool,log)


def external(pool,lock):
    results = {}
    settings = {"range":lock["range"]}
    variants = ("sample","median","greedy","pass","minimum","single","single_steps","single_cpu",
                "absolute","direct","split","no_history","frozen5","selected")
    for group,name in enumerate(EXTERNAL):
        split = "novel" if name=="linear" else "test"
        arrays = {}
        for baseline in BASELINES:
            arrays[baseline] = eval_run(pool,split,group,1500,baseline,settings)
        for seed,line in lock["lines"].items():
            agent = key(int(seed))
            selected = line["selected5"]
            configurations = {**{n:{**settings,"inference":n} for n in ("sample","median","greedy")},
                              **{n:{**settings,"rule":n} for n in ("pass","minimum")},
                              **{n:{**settings,"5":v} for n,v in line["models"].items()}}
            configurations["frozen5"] = configurations[selected]
            configurations["selected"] = ({**configurations[selected],"4":line["round4"]["model"]}
                                          if lock.get("enable4") else configurations[selected])
            for name2 in variants:
                prior = next((n for n in variants if f"{seed}:{n}" in arrays
                              and configurations[n]==configurations[name2]),None)
                arrays[f"{seed}:{name2}"] = (arrays[f"{seed}:{prior}"] if prior else
                                            eval_run(pool,split,group,1500,agent,configurations[name2]))
            for comparison in ("steps","cpu"):
                agent = f"C-{seed}-ppo-{comparison}"
                if (CHECKPOINTS/(agent+".pt")).exists():
                    arrays[f"{seed}:ppo_{comparison}"] = eval_run(pool,split,group,1500,agent,settings)
            print("external",name,seed,metrics(arrays[f"{seed}:selected"])["net"],flush=True)
        np.savez_compressed(RUNS/f"external-{name}.npz",**arrays)
        results[name] = arrays
    report = dict(groups={name:{k:metrics(v) for k,v in arrays.items()} for name,arrays in results.items()},
                  comparisons={})
    contrasts = [("selected",comp) for comp in ("sample","exit","pass","minimum","median","learned-round5","round45",
                                               "single","single_steps","single_cpu","absolute","ppo_steps","ppo_cpu")]
    contrasts += [("split","direct"),("direct","absolute"),("absolute","single"),("direct","no_history")]
    for treatment,baseline in contrasts:
        record = {}
        for split,groups in (("main",list(EXTERNAL)[:3]),("novel",["linear"])):
            parts = []
            for g in groups:
                f = results[g]
                delta = []
                for seed in LEARNERS:
                    a = f.get(f"{seed}:{treatment}")
                    b = f[baseline] if baseline in BASELINES else f.get(f"{seed}:{baseline}")
                    if a is None or b is None:
                        break
                    delta.append((a[:,0]-b[:,0]).reshape(-1,4).mean(1))
                if len(delta)==len(LEARNERS):
                    d = np.stack(delta,axis=1)
                    parts.append(np.column_stack((d,d.mean(1))))
            if len(parts)==len(groups):
                comparison = paired(parts)
                record[split] = dict(seeds=dict(zip(map(str,LEARNERS),comparison[:3])),pooled=comparison[3])
        if record:
            report["comparisons"][f"{treatment}_vs_{baseline}"] = record
    main_groups = [results[g] for g in list(EXTERNAL)[:3]]
    report["absolute"] = {}
    for label in ("sample","selected","pass","minimum","median"):
        matrices = [np.column_stack([group[f"{s}:{label}"][:,0].reshape(-1,4).mean(1)
                                    for s in LEARNERS]) for group in main_groups]
        p = paired([np.column_stack((v,v.mean(1))) for v in matrices])
        report["absolute"][label] = dict(seeds=dict(zip(map(str,LEARNERS),p[:3])),pooled=p[3])
    write(RUNS/"report.json",report)
    print("complete",report["comparisons"]["selected_vs_sample"],flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-only",action="store_true")
    parser.add_argument("--external-only",action="store_true")
    args = parser.parse_args()
    init()
    native()
    RUNS.mkdir(parents=True,exist_ok=True)
    if args.external_only:
        with ProcessPoolExecutor(3,initializer=init) as pool:
            external(pool,json.loads((RUNS/"locked.json").read_text()))
        return
    while not checkpoint_ready():
        time.sleep(10)
    with (ProcessPoolExecutor(3,initializer=init) as pool,
          ProcessPoolExecutor(3,initializer=init) as ppo_pool):
        prepare(pool,args.pilot_only,ppo_pool)


if __name__=="__main__":
    main()
