"""Seat-local rollouts and branch returns for no-Oracle auction training."""
from functools import lru_cache
from random import Random
import sys

import numpy as np
import torch

from train import Model, ROOT, observe, subset, update_memory
from auction_engine import AuctionEnvironment

RUNS = ROOT / "runs" / "stage2"
CHECKPOINTS = ROOT / "runs"
LEARNERS = (6121601,6121602,6121603)
DEVELOPMENT = (6121641,6121642)
MILESTONES = (12288,30720,50176)
SPLITS = dict(pilot=1, train=2, dev=3, confirm=4, test=5, novel=6, budget=7, round4=8)
SALT = np.uint64(0x9E3779B97F4A7C15)
MAXIMUM = 10**9
PERCENTILES = np.array([-1.2815515655,0,1.2815515655])


def seeds(split, group, count):
    source = Random(2026121601 + 1000*SPLITS[split]+group)
    return np.array([[source.getrandbits(64) for _ in range(3)] for _ in range(count)],dtype=np.uint64)


def uniforms(scene, seat, step, purpose=0, width=4):
    index = ((step*4+seat)*8+purpose)*8
    value = scene[:,None] ^ (SALT*(index[:,None].astype(np.uint64)+np.arange(1,width+1,dtype=np.uint64)))
    value = (value ^ (value>>30))*np.uint64(0xBF58476D1CE4E5B9)
    value = (value ^ (value>>27))*np.uint64(0x94D049BB133111EB)
    value ^= value>>31
    return (((value>>40).astype(np.float64)+.5)/2**24).astype(np.float32).clip(1e-7,1-1e-7)


@lru_cache(maxsize=20)
def model(key):
    ckpt = torch.load(CHECKPOINTS / (key+".pt"),weights_only=True,map_location="cpu")
    result = Model(ckpt["variant"],ckpt["components"],ckpt["auxiliary"])
    result.load_state_dict(ckpt["model"])
    return result.eval().requires_grad_(False)


def key(seed, phase=50176):
    return f"C-{seed}-{phase}"


def opponents(pool, index, group=None):
    """Draw from frozen C policies. Pool membership is absent from the policy view."""
    if pool=="train":
        kind = index%3
        if kind==0:
            return tuple(key(LEARNERS[(index+j)%3],phase) for j,phase in enumerate(MILESTONES))
        if kind==1:
            return (key(LEARNERS[(index//3)%3]),)*3
        return tuple(map(key,LEARNERS))
    left,right = DEVELOPMENT
    if pool=="confirm":
        patterns = [(key(right,12288),key(left),key(right,30720)),
                    (key(left),key(left,30720),key(right)),
                    (key(right),key(right,30720),key(left)),
                    (key(left,12288),key(right),key(left))]
    else:
        patterns = [(key(left,12288),key(right,30720),key(right)),
                    (key(left),)*3,(key(right),)*3,(key(left),key(right),key(left))]
    return patterns[group]


def layout(target, seats, lineups):
    assignments = {}
    for i,(seat, rivals) in enumerate(zip(seats,lineups,strict=True)):
        names = list(rivals)
        names.insert(seat,target)
        for j,code in enumerate(names):
            assignments.setdefault(code,[]).append(4*i+j)
    return {k:np.array(v) for k,v in assignments.items()}


@lru_cache(maxsize=6)
def environment(size):
    return AuctionEnvironment(size)


def clipped(z, minimum):
    return np.maximum(minimum[:,None],np.minimum(MAXIMUM,np.rint(np.exp(np.clip(z,-40,np.log(1000)))*1e6))).astype(np.int64)


def describe(view, state, mu, scale, original, exploratory, turn):
    d = view["dense"].numpy()
    history = view["bids"].numpy()
    high = history[:,turn-2,1:].max(1)
    minimum = view["minimum"].numpy()
    quantiles = clipped(mu[:,None] + scale[:,None]*PERCENTILES,minimum)
    historical = [np.where(high,np.minimum(high+1,MAXIMUM),0)]
    if turn==4:
        historical = [np.where(high,(10*high+10)//11,minimum),
                      np.where(high,np.minimum(11*high//10+1,MAXIMUM),minimum)]
    reference = np.zeros_like(minimum) if turn==5 else minimum
    alternate = minimum if turn==5 else np.zeros_like(minimum)
    bids = np.column_stack((reference,alternate,original,quantiles,*historical,exploratory))
    features = np.column_stack((state[0].numpy(),d[:,59],np.log1p(d[:,67]/1e6),d[:,60:66],
                               np.log1p(d[:,6]/1e6),np.log1p(history[:,:turn-1,1:].max(2)/1e6),
                               history[:,:turn-1,1:].max(2)==0))
    return dict(x=features, bids=bids, high=high, minimum=minimum,
                public=history[:,:turn-1,1:])


def distinct(bids):
    return ~(np.tril(bids[:,:,None]==bids[:,None,:],-1).any(2))


def features(bids, high, minimum):
    relative = (bids-high[:,None])/np.maximum(100000.,high[:,None])
    return np.stack((np.log1p(bids/1e6),relative,bids==0,bids==minimum[:,None],
                     np.broadcast_to(high[:,None]==0,bids.shape)),-1)


def infer(scoring, data):
    return scores(scoring,data)[0]


def scores(scoring, data):
    bids = data["bids"]
    mask = distinct(bids)
    if scoring.get("no_history"):
        mask[:,-2] = False
    raw = features(bids,data["high"],data["minimum"])
    x = (data["x"]-scoring["xm"])/scoring["xs"]
    a = (raw-scoring["am"])/scoring["as"]

    def forward(z, layers):
        for i,(weight,bias) in enumerate(layers):
            z = z @ weight + bias
            if i<len(layers)-1:
                z = np.maximum(z,0)
        return z

    state = np.maximum(forward(x,scoring["encoder"]),0)
    z = np.concatenate((np.broadcast_to(state[:,None],(*a.shape[:2],state.shape[-1])),a),axis=-1)
    pred = forward(z,scoring["head"])
    value = pred[:,:,0]
    if scoring["mode"]=="split":
        parts = np.logaddexp(0,pred)
        value = parts[:,:,0]-parts[:,:,1]
    elif scoring["mode"] in {"single","absolute"}:
        value = value-value[:,:1]
    value[:,0] = 0
    return choose(bids,value,mask,scoring["threshold"]),value


def choose(bids,value,mask,threshold):
    rank = np.argsort(bids,axis=1,kind="stable")
    ids = np.arange(len(bids))
    mask = mask.copy()
    mask[:,0] = False
    eligible = np.where(mask,value,-np.inf)[ids[:,None],rank]
    best = eligible.argmax(1)
    return np.where(eligible[ids,best]>threshold/1e6,rank[ids,best],0)


@lru_cache(maxsize=1)
def external_bots():
    sys.path.insert(0,str(ROOT/"bot_training/round5"))
    from collect import builtin, LINEAR
    return builtin, LINEAR


def external_actions(obs, active, name, rows, cols, scene, step, memory):
    # Imports are confined to evaluation. Training and selection use only C checkpoints.
    from arena.runner import _select
    builtin, LINEAR = external_bots()
    if name=="linear":
        result = []
        for row,col in zip(rows,cols):
            turn = int(obs["dense"][row,col,2])
            if obs["dense"][row,col,1]:
                result.append(0)
                continue
            view = dict(phase="bid",round=turn,you=0,minimum=int(obs["minimum"][row,col]),
                        max_bid=MAXIMUM,history=[dict(bids=obs["bids"][row,col,turn-2].tolist())])
            bid,memory[row] = LINEAR.act(view,memory[row])
            result.append(bid.amount)
        return result
    offsets = np.searchsorted(obs["owners"],np.arange(obs["dense"].shape[0]*4+1))
    bot = builtin("learned-100k" if name=="round45" else name)
    batch = _select(obs,active,offsets,bot)
    if bot.fixed:
        return bot.actions(batch,active,None)
    if name=="round45":
        return stronger_export(bot,batch,rows,cols,scene,step)
    result = []
    for (view,kit,instrument),i,j in zip(bot.views(batch),rows,cols):
        rng = Random(int(scene[i,2]) ^ ((step*4+int(j)+1)*0x9E3779B97F4A7C15))
        if instrument:
            slot = bot.strategy.choose_instrument(view,kit,rng)
            result.append(0 if slot is None else slot+1)
        else:
            result.append(bot.strategy.choose_bid(view,MAXIMUM,rng))
    return result


@lru_cache(maxsize=1)
def load_stronger():
    from arena.policy import Policy
    return Policy(ROOT/"bot_training/round5/strengthened/arena_export",1842).model


def stronger_export(bot,batch,rows,cols,scene,step):
    import random
    policy = load_stronger()
    result = []
    for (view,kit,instrument),i,j in zip(bot.views(batch),rows,cols,strict=True):
        random.seed(int(scene[i,2]) ^ ((step*4+int(j)+1)*0x9E3779B97F4A7C15))
        if instrument:
            slot = policy.strategy.choose_instrument(view,kit,random)
            result.append(0 if slot is None else slot+1)
        else:
            output = {"action":torch.zeros(1,dtype=torch.long)}
            policy.bid(output,[view],torch.tensor([0]))
            result.append(output["action"].item())
    return result


@torch.inference_mode()
def play(scene,seats,lineups,target, config, *, capture=None, prefix=None, fork=None, replacement=None,
         saved_memory=None, diagnostic=False, take_one=False):
    n = len(seats)
    env = environment(n)
    obs = env.reset_sparse(seed_pairs=scene[:,:2].tolist())
    assigned = layout("target",seats,lineups)
    recurrent = Model.memory(n*4)
    linear = np.zeros(n,bool)
    tape = []
    net = np.zeros(n,np.int64)
    ended = np.zeros(n,bool)
    details = np.zeros((n,12),np.int64)
    details[:,4:10] = -1
    if diagnostic:
        details[:,10] = obs["dense"][np.arange(n),seats,4]
    observed = None
    steps = 0
    for step in range(11):
        steps += int((~ended).sum())
        actions = np.zeros(n*4,np.int64)
        active_mask = obs["dense"][:,:,0].astype(bool).ravel()
        if prefix is not None and step<=fork:
            actions = prefix[:,step].ravel().copy()
            if step==fork:
                actions[4*np.arange(n)+seats] = replacement
                recurrent = tuple(t.clone() for t in saved_memory)
                recurrent[2][4*np.arange(n)+seats,0] = torch.as_tensor(
                    replacement/8 if step%2==0 else np.log1p(replacement/1e6),dtype=torch.float32)
        else:
            for name,indices in assigned.items():
                active = indices[active_mask[indices]]
                if not len(active):
                    continue
                rows,cols = np.divmod(active,4)
                agent = target if name=="target" else name
                if agent=="exit":
                    continue
                if not agent.startswith(("C-","E-")):
                    actions[active] = external_actions(obs,active,agent,rows,cols,scene,step,linear)
                    continue
                view = observe(obs,active)
                draw = uniforms(scene[rows,2],cols,step)
                inference = config.get("inference","sample") if name=="target" else "sample"
                action,state,mu,scale = model(agent)(view,subset(recurrent,active),
                    uniforms=torch.from_numpy(draw),inference=inference,describe=True)
                chosen = action.numpy().copy()
                if name=="target" and step in (5,7,9):
                    turn = (step+1)//2
                    scorer = config.get(str(turn))
                    if capture==step or scorer or (step==9 and config.get("rule")):
                        low,upper = config["range"]
                        probe = uniforms(scene[rows,2],cols,step,purpose=5,width=1)[:,0]
                        exploratory = clipped(np.log(low/1e6)+np.log(upper/low)*probe[:,None],view["minimum"].numpy())[:,0]
                        data = describe(view,state,mu.numpy(),scale.numpy(),chosen,exploratory,turn)
                        if scorer:
                            chosen = data["bids"][np.arange(len(active)),infer(scorer,data)]
                        elif step==9 and config.get("rule") in {"pass","minimum"}:
                            chosen = data["bids"][:,int(config["rule"]=="minimum")]
                        if capture==step:
                            observed = dict(data, rows=rows, original=chosen.copy())
                            if take_one:
                                draw = uniforms(scene[rows,2],cols,step,purpose=6,width=data["bids"].shape[1])
                                which = np.where(distinct(data["bids"]),draw,-1).argmax(1)
                                observed["sampled"] = which
                                chosen = data["bids"][np.arange(len(rows)),which]
                if name=="target" and step in (1,3,5) and config.get("delay") and not (step==5 and config.get("3")):
                    chosen = view["minimum"].numpy().copy()
                    if capture==step:
                        observed["original"] = chosen.copy()
                if name=="target" and step%2==0 and step<10:
                    if config.get("skip_tools"):
                        chosen[:] = 0
                    if step==8 and (capture==step or config.get("tool")):
                        d = view["dense"].numpy()
                        slots = np.arange(1,9)
                        bids = np.column_stack((np.zeros(len(active),int),np.where(d[:,15:23],slots,0)))
                        x = np.column_stack((state[0].numpy(),d[:,59:67],d[:,15:23],np.log1p(d[:,31:39]/1e6),
                                             np.log1p(d[:,6]/1e6)))
                        data = dict(x=x,bids=bids,high=np.zeros(len(active),int),minimum=np.zeros(len(active),int))
                        if config.get("tool"):
                            chosen = bids[np.arange(len(active)),infer(config["tool"],data)]
                        if capture==step:
                            observed = dict(data,rows=rows,original=chosen.copy())
                if name=="target":
                    state[2][:,0] = torch.as_tensor(chosen/8 if step%2==0 and step<10 else np.log1p(chosen/1e6),
                                                    dtype=torch.float32)
                actions[active] = chosen
                recurrent = update_memory(recurrent,torch.from_numpy(active),state)
            if observed is not None and step==capture:
                observed["memory"] = recurrent
        if diagnostic:
            if step in (1,3,5,7,9,10):
                bids = actions[4*np.arange(n)+seats]
                alive = active_mask[4*np.arange(n)+seats]
                index = step//2 if step<10 else 5
                details[:,4+index] = np.where(alive,bids,-1)
        tape.append(actions.reshape(n,4))
        obs,reward,done,metrics = env.step_sparse(tape[-1])
        new = np.flatnonzero(done & ~ended)
        net[new] = reward[new,seats[new]]
        if diagnostic:
            won = metrics["winner"][new]==seats[new]
            details[new,:4] = np.column_stack((won,won & (metrics["price"][new]>metrics["value"][new]),
                                               metrics["fees"][new,seats[new]],metrics["rounds"][new]))
            details[new,11] = np.where(won,metrics["value"][new]-metrics["price"][new],0)
        ended |= done
        if ended.all():
            break
    assert ended.all()
    assert not diagnostic or prefix is None
    return net, np.stack(tape,axis=1), observed, steps, details


def branch_batch(scene,seats,lineups,target,config,step, feedback="paired"):
    base,tape,state,steps,_ = play(scene,seats,lineups,target,config,capture=step,take_one=feedback=="single")
    if state is None:
        return None,steps
    i = state.pop("rows")
    memory = state.pop("memory")
    bids = state["bids"]
    original = state.pop("original")
    result = np.zeros(bids.shape,np.int64)
    valid = distinct(bids)
    if feedback=="single":
        chosen = state.pop("sampled")
        allowed = np.zeros_like(valid)
        allowed[np.arange(len(i)),chosen] = True
        result[allowed] = base[i]
        return dict(**state,net=result,seen=allowed,base=base[i],original=chosen),steps
    elif feedback=="calibration":
        _,score = scores(config["5"],state)
        valid_positive = valid & (bids>0)
        allowed = np.zeros_like(valid)
        allowed[:,0] = True
        best = np.where(valid_positive,score,-np.inf).argmax(1)
        allowed[np.arange(len(i)),best] = True
        state["best"] = best
        state["score"] = score[np.arange(len(i)),best]
    else:
        allowed = valid
    r,c = np.nonzero(allowed)
    for start in range(0,len(r),128):
        rr,cc = r[start:start+128],c[start:start+128]
        source = i[rr]
        piece = (source[:,None]*4 + np.arange(4)).ravel()
        net,_,_,used,_ = play(scene[source],seats[source],[lineups[k] for k in source],target,config,
                              prefix=tape[source],fork=step,replacement=bids[rr,cc],
                              saved_memory=subset(memory,piece))
        result[rr,cc] = net
        same = bids[rr,cc]==original[rr]
        np.testing.assert_array_equal(net[same],base[source[same]])
        steps += used
    # Quantile/historical duplicates share their executed engine return.
    if feedback=="paired":
        source = (bids[:,:,None]==bids[:,None,:]).argmax(2)
        result = np.take_along_axis(result,source,1)
    original_col = (bids==original[:,None]).argmax(1)
    return dict(**state, net=result, seen=allowed, base=base[i], original=original_col),steps
