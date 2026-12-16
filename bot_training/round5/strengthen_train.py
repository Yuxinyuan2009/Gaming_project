"""Train and lock the round-four and round-five ensembles, then run paired tests."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from strengthen import (GROUPS, MODES, OLD, OUT, SEEDS, TAUS, apply, cases, choose, collect,
                        event4, native, ordered_mask, play, action_features, write,
                        sha256)


def prepared(data,width):
    amounts = data["amounts"][:,:width]
    action = action_features(amounts,data["scale"],data["high"])
    valid,_ = ordered_mask(amounts)
    return amounts, action, valid


def fit(data,dev,mode,width,seed):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    amounts, action, mask = prepared(data,width)
    eligible = mask.any(1)
    action, mask, amounts = action[eligible],mask[eligible],amounts[eligible]
    state = data["x"][eligible]
    xm,xs = state.mean(0), state.std(0).clip(1e-8)
    am,ass = action[mask].mean(0), action[mask].std(0).clip(1e-8)
    xs[xs<1e-7] = 1
    ass[ass<1e-7] = 1

    def tensor(value):
        return torch.as_tensor(value,dtype=torch.float32)
    x,a = tensor((state-xm)/xs),tensor((action-am)/ass)
    events = torch.tensor(data["events"][eligible,:width])
    gap = tensor((amounts-amounts[:,:1])/1e6)
    target = tensor(data["delta"][eligible,:width]/1e6)
    valid = torch.as_tensor(mask)
    encoder = nn.Sequential(nn.Linear(48,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU())
    head = nn.Sequential(nn.Linear(41,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),
                         nn.Linear(16,1 if mode=="direct" else 5))
    optimizer = torch.optim.Adam([*encoder.parameters(),*head.parameters()],lr=.001)

    def forward(state,action,gap):
        enc = encoder(state)[:,None].expand(-1,width,-1)
        out = head(torch.cat((enc,action),-1))
        if mode=="decompose":
            p = out[:,:,:4].softmax(2)
            return -p[:,:,0]*gap+p[:,:,1]*out[:,:,4]*gap.sign(),out[:,:,:4],out[:,:,4]
        return out[:,:,0],out[:,:,1:],None

    def export():
        def layers(stack):
            return [(m.weight.detach().T.tolist(),m.bias.detach().tolist()) for m in stack
                    if isinstance(m,nn.Linear)]
        return dict(mode=mode,xm=xm.tolist(),xs=xs.tolist(),am=am.tolist(),**{"as":ass.tolist()},
                    state=layers(encoder),head=layers(head))

    val_amounts,val_action,_ = prepared(dev,width)
    vx, va = tensor((dev["x"]-xm)/xs),tensor((val_action-am)/ass)
    vg = tensor((val_amounts-val_amounts[:,:1])/1e6)
    validation = dict(amounts=val_amounts)
    rows = np.arange(len(vx))
    best, curve, patience = None, [], 0
    for epoch in range(1,31):
        for indexes in np.array_split(rng.permutation(len(x)),max(1,(len(x)+511)//512)):
            score,logits,conditional = forward(x[indexes],a[indexes],gap[indexes])
            m = valid[indexes]
            e = events[indexes]
            err = (score-target[indexes]).square()
            if mode!="direct":
                err = err + .1*F.cross_entropy(logits.transpose(1,2),e,reduction="none")
            loss = ((err*m).sum(1)/m.sum(1)).mean()
            if mode=="decompose":
                switch = m & (e==1)
                conditional_error = (conditional-target[indexes]*gap[indexes].sign()).square()
                loss = loss + .25*((conditional_error*switch).sum(1)/switch.sum(1).clamp_min(1)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([*encoder.parameters(),*head.parameters()],1,error_if_nonfinite=True)
            optimizer.step()
        with torch.no_grad():
            scores = forward(vx,va,vg)[0].numpy()
            # Stopping uses the all-game validation denominator (constant across checkpoints).
            gains = [int(dev["delta"][rows,choose(validation,scores,tau)].sum())/15000 for tau in TAUS]
        curve.append(gains)
        gain = max(gains[:-1])
        if best is None or gain>best[0]:
            best = gain,epoch,export()
            patience = 0
        else:
            patience += 1
        if patience>=5:
            break
    return best[2],dict(seed=seed,epoch=best[1],gain=best[0],curve=curve)


def ensemble(data,dev,mode,width):
    nets,summary = zip(*(fit(data,dev,mode,width,seed) for seed in SEEDS))
    model = dict(width=width,nets=list(nets),threshold=None)
    rows = np.arange(len(dev["x"]))
    results = []
    for threshold in TAUS:
        model["threshold"] = threshold
        results.append(float(dev["delta"][rows,apply(model,dev)].sum()/15000))
    index = max(range(len(TAUS)),key=lambda k:(results[k],k))
    model["threshold"] = TAUS[index]
    return model,dict(seeds=summary,threshold=model["threshold"],gain=results[index],curve=results)


def simulate_task(task):
    group,seeds,seats,policies = task
    r = play(group,seeds,seats,policies)
    i = np.arange(len(seats))
    reached4 = r["end"] >= 4
    round4 = r["tape"][:,7] if r["tape"].shape[1]>7 else np.zeros((len(seats),4),int)
    events = event4(round4[i,seats,None],round4,seats)[:,0]
    reached5 = r["end"] >= 5
    round5 = r["tape"][:,9] if r["tape"].shape[1]>9 else np.zeros((len(seats),4),int)
    won = r["winner"]==seats
    return np.column_stack((r["net"],won,r["price"],reached4,np.where(reached4,events,-1),
                            round4[i,seats],reached5,round5[i,seats],won & (r["price"]>r["value"]),
                            r["end"]==6))


def simulate(split,variants,rotate):
    groups = ["linear"] if split=="novel" else list(GROUPS)[:3]
    result = {}
    with ProcessPoolExecutor(3) as pool:
        for group in groups:
            seeds = cases(split,group)
            if rotate:
                seeds = np.repeat(seeds,4,axis=0)
            seats = np.arange(len(seeds))%4
            result[group] = {}
            for variant,policies in variants.items():
                identical = next((name for name in result[group] if variants[name]==policies),None)
                if identical is not None:
                    result[group][variant] = result[group][identical]
                    continue
                tasks = [(group,seeds[i:i+128],seats[i:i+128],policies) for i in range(0,len(seeds),128)]
                result[group][variant] = np.concatenate(list(pool.map(simulate_task,tasks,chunksize=3)))
                print(split,group,variant,len(seeds),result[group][variant][:,0].mean(),flush=True)
    return result


def paired(blocks,rotate):
    rng = np.random.default_rng(216719)
    boot = np.zeros(5000)
    means = []
    for values in blocks:
        if rotate:
            values = values.reshape(-1,4).mean(1)
        means.append(values.mean())
        for j in range(0,5000,50):
            boot[j:j+50] += values[rng.integers(len(values),size=(50,len(values)))].mean(1)/len(blocks)
    return dict(gain=float(np.mean(means)),ci95=np.quantile(boot,[.025,.975]).tolist())


def report(results,rotate):
    comps = [(name,"old") for name in next(iter(results.values())) if name!="old"]
    if ("two","old") in comps:
        comps.append(("two","frozen5"))
    if "linear" not in results and ("fine","old") in comps:
        comps.append(("fine","decompose"))
    summary = {}
    for new,base in comps:
        entry, blocks = {},[]
        for group, runs in results.items():
            a,b = runs[new],runs[base]
            delta = a[:,0]-b[:,0]
            blocks.append(delta)
            outcomes = {}
            for i in range(4):
                for j in range(4):
                    mask = (b[:,4]==i)&(a[:,4]==j)
                    outcomes[f"{i}->{j}"] = dict(games=int(mask.sum()),contribution=float(delta[mask].sum()/len(a)))
            wins = {}
            for i,j in ((0,0),(0,1),(1,0),(1,1)):
                mask = (b[:,1]==i)&(a[:,1]==j)
                wins[f"{i}->{j}"] = dict(games=int(mask.sum()),contribution=float(delta[mask].sum()/len(a)))
            entry[group] = dict(**paired([delta],rotate),games=len(a),net=float(a[:,0].mean()),
                                baseline_net=float(b[:,0].mean()),win_rate=float(a[:,1].mean()),
                                overpay=float(a[:,8].sum()/max(1,a[:,1].sum())),
                                changed4=int((a[:,5]!=b[:,5]).sum()),changed5=int((a[:,7]!=b[:,7]).sum()),
                                reached5=int(a[:,6].sum()),tiebreak=int(a[:,9].sum()),
                                round4=outcomes,win_transitions=wins)
        summary[f"{new}_vs_{base}"] = dict(**paired(blocks,rotate),groups=entry)
    return summary


def main():
    native()
    OUT.mkdir(parents=True,exist_ok=True)
    stats,models,selection = {},{},{}
    for step in (9,7):
        _,stats[f"pilot{step}"] = collect("pilot",step,{})
    train5,stats["train5"] = collect("train5",9,{})
    dev5,stats["dev5"] = collect("dev",9,{})
    for name in MODES:
        models[name],selection[name] = ensemble(train5,dev5,"direct" if name=="direct" else "decompose",
                                                15 if name=="fine" else 9)
        print("development",name,selection[name]["gain"],selection[name]["threshold"],flush=True)
    valid = [k for k in MODES if selection[k]["gain"]>0]
    winner = max(valid,key=lambda k:selection[k]["gain"]) if valid else None
    frozen = {9:models[winner]} if winner else {}
    train4,stats["train4"] = collect("train4",7,frozen)
    dev4,stats["dev4"] = collect("dev",7,frozen)
    stage4,selection["round4"] = ensemble(train4,dev4,"round4",9)
    variants = {"old":{}, **{k:({9:m} if m["threshold"] is not None else {}) for k,m in models.items()},
                "frozen5":frozen,"two":{**frozen,7:stage4} if stage4["threshold"] is not None else frozen}
    lock = dict(stage5=winner,models=models,stage4=stage4,selection=selection,
                sha256=sha256(OLD.read_bytes()).hexdigest(),base="16d8591",
                manifests={f"{s}:{g}":sha256(cases(s,g).tobytes()).hexdigest()
                           for s in ("train5","train4","dev","confirm","test","novel")
                           for g in (["linear"] if s=="novel" else list(GROUPS)[:3])})
    write(OUT/"locked.json",lock)
    result = dict(collect=stats,selection=selection,stage5=winner,
                  fifth_special=dict(pairs=int((train5["events"]==3).sum()),
                                     signed_delta=int(train5["delta"][train5["events"]==3].sum())))
    for split in ("confirm","test","novel"):
        chosen = variants if split!="confirm" else {k:variants[k] for k in ("old","frozen5","two")}
        result[split] = report(simulate(split,chosen,split!="confirm"),split!="confirm")
        write(OUT/"report.json",result)
        print(split,{k:round(v["gain"]) for k,v in result[split].items()},flush=True)


if __name__=="__main__":
    main()
