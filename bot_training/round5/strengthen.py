"""Branch replay for round four and five. Only decision views enter the scorer."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from random import Random
import time

import numpy as np

from collect import BASE, GROUPS, LINEAR, ROOT, builtin, environment, positions, native
from arena.runner import _select
from bots import round5
from game import ENTRY_FEE, MAX_BID

OUT = ROOT / "build/strengthen"
SIZES = dict(pilot=1000, train5=40000, train4=10000, dev=5000, confirm=5000, test=5000, novel=2500)
FINE = (.85, .925, .975, 1.025, 1.075, 1.15)
MODES = ("direct", "decompose", "fine")
SEEDS = (2077, 5103, 9149)
TAUS = (0, 5000, 10000, 20000, 40000, None)
OLD = round5.CHECKPOINT


def cases(split, group):
    rng = Random(202612160413 + 100 * list(SIZES).index(split) + list(GROUPS).index(group))
    return np.array([[rng.getrandbits(64) for _ in range(3)] for _ in range(SIZES[split])], dtype=np.uint64)


def candidates(turn, bid, reference, minimum, maximum, high):
    def clip(value):
        return max(minimum, min(maximum, round(value)))
    if turn == 5:
        return [reference, *round5.offers(bid, minimum, maximum),
                *(clip(bid*f) if bid else 0 for f in FINE)]
    return [reference, 0, minimum, *(clip(bid*f) if bid else 0 for f in (.85,.95,1.05,1.15)),
            clip((10*high+10)//11) if high else reference,
            clip(11*high//10+1) if high else reference]


def action_features(amounts, scale, high):
    reference = amounts[:, :1]
    low, upper = np.minimum(amounts, reference), np.maximum(amounts, reference)
    scale, high = scale[:,None], high[:,None]
    return np.stack((np.log1p(low/1e6), np.log1p(upper/1e6), low/scale, upper/scale,
                     (upper-low)/scale, low==0, (low-high)/scale, (upper-high)/scale,
                     np.broadcast_to(high==0, low.shape)), -1)


def event4(offers, bids, seats):
    other = bids.copy()
    other[np.arange(len(seats)), seats] = 0
    ordered = np.sort(other, axis=1)
    first, second = ordered[:, -1:], ordered[:, -2:-1]
    return np.where(10*offers>11*first, 0, np.where(10*first>11*np.maximum(offers,second), 1,
                                                        np.where(offers>0,2,3)))


def ordered_mask(amounts):
    reference = amounts[:,:1]
    order = np.lexsort((amounts, abs(amounts-reference)), axis=1)
    valid = np.zeros(amounts.shape, dtype=bool)
    rows = np.arange(len(amounts))
    seen = []
    for rank in range(amounts.shape[1]):
        col = order[:,rank]
        value = amounts[rows,col]
        unique = np.logical_and.reduce([x != value for x in seen]) if seen else np.ones(len(rows),bool)
        valid[rows,col] = unique & (col != 0)
        seen.append(value)
    return valid, order


def choose(data, scores, threshold):
    n = len(data["amounts"])
    if threshold is None:
        return np.zeros(n,dtype=int)
    valid, order = ordered_mask(data["amounts"])
    rows = np.arange(n)
    eligible = np.where(valid, scores, -np.inf)
    sorted_scores = eligible[rows[:,None],order]
    best = sorted_scores.argmax(1)
    return np.where(sorted_scores[rows,best] > threshold/1e6, order[rows,best], 0)


def decision(obs, layout, seeds, step, target_seats, memory, policies):
    flat = obs["dense"][:,:,0].astype(bool).ravel()
    offsets = np.searchsorted(obs["owners"], np.arange(len(flat)+1))
    actions = np.zeros(len(flat),np.int64)
    captured = None
    for mode, indices in layout.items():
        active = indices[flat[indices]]
        if not len(active):
            continue
        if mode == "linear":
            for k in active:
                i,j = divmod(k,4)
                if step % 2 == 0 and step < 10:
                    continue
                turn = int(obs["dense"][i,j,2])
                view = dict(phase="bid", round=turn, you=0, minimum=int(obs["minimum"][i,j]),
                            max_bid=MAX_BID, history=[dict(bids=obs["bids"][i,j,turn-2].tolist())])
                action, memory[i] = LINEAR.act(view,memory[i])
                actions[k] = action.amount
            continue
        bot = builtin(BASE if mode == "target" else mode)
        batch = _select(obs, active, offsets, bot)
        if bot.fixed:
            actions[active] = bot.actions(batch,active,None)
            continue
        strategy = bot.strategy
        rows, amounts, highs, scales = [], [], [], []
        capture = mode == "target" and step in (7,9)
        for k,(view, kit, instrument) in zip(active,bot.views(batch),strict=True):
            i,j = divmod(int(k),4)
            # Separate random stream for each seat and decision, stable under branching.
            rng = Random(int(seeds[i,2]) ^ ((step*4+j+1)*0x9E3779B97F4A7C15))
            if instrument:
                slot = strategy.choose_instrument(view,kit,rng)
                actions[k] = 0 if slot is None else slot+1
            elif capture:
                estimate = strategy.bid_estimator(view,strategy.estimate(view))
                raw = strategy.bid_from_estimate(view,estimate,MAX_BID,rng)
                bid = strategy.bid_policy(view,estimate,MAX_BID,raw)
                row = round5.features(strategy,view,estimate,bid)
                reference = bid
                if step == 9 and bid:
                    old = round5.load_model()
                    reference = round5.choose(round5.offers(bid,view["minimum"],MAX_BID),
                                              round5.predict(old,row),old["threshold"])
                high = max(view["history"][-1]["bids"][1:])
                rows.append(row)
                amounts.append(candidates(view["round"],bid,reference,view["minimum"],MAX_BID,high))
                highs.append(high)
                scales.append(max(1,estimate))
            else:
                actions[k] = strategy.choose_bid(view,MAX_BID,rng)
        if capture:
            captured = dict(x=np.array(rows), amounts=np.array(amounts), high=np.array(highs), scale=np.array(scales))
            model = policies.get(step)
            if model:
                chosen = apply(model,captured)
            else:
                chosen = np.zeros(len(active),int)
            actions[active] = captured["amounts"][np.arange(len(active)),chosen]
            captured["idx"] = active//4
    return actions.reshape(-1,4),captured


def play(group,seeds,seats,policies, *, prefix=None, fork=None, replacement=None, collect=None):
    size = len(seats)
    env = environment(size)
    obs = env.reset_sparse(seed_pairs=seeds[:,:2].tolist())
    layout = positions(group,seats)
    memory = np.zeros(size,bool)
    done = np.zeros(size,bool)
    net, winner, value, fees, end, price = [np.zeros(size,dtype=np.int64) for _ in range(6)]
    tape = []
    saved = None
    for step in range(11):
        if prefix is not None and step <= fork:
            actions = prefix[:,step].copy()
            if step == fork:
                actions[np.arange(size),seats] = replacement
            # Linear Bot is the only stateful opponent. Rebuild its memory from the replay view.
            if group == "linear":
                decide_layout = {"linear":layout["linear"]}
                expected,_ = decision(obs,decide_layout,seeds,step,seats,memory,{})
                ids = layout["linear"]
                np.testing.assert_array_equal(expected.ravel()[ids],actions.ravel()[ids])
        else:
            actions,view = decision(obs,layout,seeds,step,seats,memory,policies)
            if collect==step and view is not None:
                saved = view
        tape.append(actions)
        obs,reward,finished,m = env.step_sparse(actions)
        i = np.flatnonzero(finished & ~done)
        net[i] = reward[i,seats[i]]
        winner[i],value[i],fees[i],end[i],price[i] = (m[k][i] if k!="fees" else m[k][i,seats[i]]
                                                       for k in ("winner","value","fees","rounds","price"))
        done |= finished
        if done.all():
            break
    assert done.all()
    return dict(net=net,winner=winner,value=value,fees=fees,end=end,price=price,
                tape=np.stack(tape,axis=1),view=saved)


def labels(group,seeds,seats,policies,step,verify=False):
    base = play(group,seeds,seats,policies,collect=step)
    data = base["view"]
    if data is None:
        return None, 0
    i = data.pop("idx")
    amounts = data["amounts"]
    bids = base["tape"][i,step]
    np.testing.assert_array_equal(amounts[:,0],bids[np.arange(len(i)),seats[i]])
    valid,_ = ordered_mask(amounts)
    outcomes = np.broadcast_to(base["net"][i,None],amounts.shape).copy()
    events = event4(amounts,bids,seats[i])
    calls = 0
    if step == 9:
        other = bids.copy()
        other[np.arange(len(i)),seats[i]] = 0
        top = other.max(1,keepdims=True)
        maximum = np.maximum(amounts,top)
        ties = ((other[:,None,:]==maximum[:,:,None]).sum(2)+(amounts==maximum))>1
        special = ties | (maximum==0)
        value = base["value"][i,None]
        outcomes = np.where(amounts>top,value-amounts,np.maximum(top-value,0)//10) - base["fees"][i,None] - ENTRY_FEE
        low,upper = np.minimum(amounts,amounts[:,:1]),np.maximum(amounts,amounts[:,:1])
        events = np.where(special|special[:,:1],3,np.where(low>top,0,np.where(upper>top,1,2)))
        branch = ties & (maximum>0)
    else:
        branch = valid.copy()
        branch[:,0] = verify
    if verify and step==9:
        branch[:] = True
    r,c = np.nonzero(branch)
    for start in range(0,len(r),128):
        rr,cc = r[start:start+128],c[start:start+128]
        source = i[rr]
        result = play(group,seeds[source],seats[source],policies,prefix=base["tape"][source],
                      fork=step,replacement=amounts[rr,cc])
        if step==9:
            computed = ~special[rr,cc] | (np.maximum(amounts[rr,cc],top[rr,0])==0)
            np.testing.assert_array_equal(result["net"][computed],outcomes[rr,cc][computed])
        outcomes[rr,cc] = result["net"]
        calls += len(rr)
    np.testing.assert_array_equal(outcomes[:,0],base["net"][i])
    data.update(events=events,delta=outcomes-outcomes[:,:1])
    return data,calls


def collected_task(task):
    group,seeds,seats,policies,step,verify = task
    return labels(group,seeds,seats,policies,step,verify)


def collect(split,step,policies):
    groups = list(GROUPS)[:3]
    result, counts = [], {}
    with ProcessPoolExecutor(3) as pool:
        for group in groups:
            start = time.monotonic()
            seeds = cases(split,group)
            tasks = [(group,seeds[i:i+128],np.arange(i,min(i+128,len(seeds)))%4,policies,step,split=="pilot")
                     for i in range(0,len(seeds),128)]
            parts = list(pool.map(collected_task,tasks,chunksize=2))
            data = [value for value,_ in parts if value is not None]
            result.extend(data)
            counts[group] = dict(games=len(seeds),states=sum(len(p["x"]) for p in data),
                                 replayed=sum(n for _,n in parts),seconds=time.monotonic()-start)
            print(split,step,group,counts[group],flush=True)
    return {k:np.concatenate([p[k] for p in result]) for k in result[0]},counts


def apply(model,data):
    args = action_features(data["amounts"],data["scale"],data["high"])
    width = model["width"]
    narrowed = dict(amounts=data["amounts"][:,:width])
    scores = np.mean([predict(net,data["x"],args[:,:width],narrowed["amounts"]) for net in model["nets"]],axis=0)
    return choose(narrowed,scores,model["threshold"])


def project(x,layers,linear_last=False):
    for index,(weight,bias) in enumerate(layers):
        x = x @ weight + bias
        if index<len(layers)-1 or not linear_last:
            x = np.maximum(x,0)
    return x


def predict(net,state,action,amounts):
    state = project((state-net["xm"])/net["xs"],net["state"])
    action = (action-net["am"])/net["as"]
    features = np.concatenate((np.broadcast_to(state[:,None],(*action.shape[:2],state.shape[-1])),action),axis=-1)
    out = project(features,net["head"],True)
    if net["mode"] != "decompose":
        return out[:,:,0]
    logits = out[:,:,:4]
    probability = np.exp(logits-logits.max(2,keepdims=True))
    probability /= probability.sum(2,keepdims=True)
    gap = (amounts-amounts[:,:1])/1e6
    return -probability[:,:,0]*gap + probability[:,:,1]*out[:,:,4]*np.sign(gap)


def load_model(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf8")
