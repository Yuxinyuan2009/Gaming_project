"""Evaluate a frozen self-play checkpoint with paired four-seat rotations."""
import argparse
import json
from pathlib import Path
from random import Random
import sys

import numpy as np
import torch

from train import ROOT, Model, observe, subset, update_memory
sys.path.insert(0, str(ROOT / "bot_training/round5"))
from collect import BASE, GROUPS, decide, environment

SELF = "no-oracle"
STRATEGIES = (SELF, "estimate", BASE, "learned-round5", "linear")
METRIC_COUNT = 6
DECISION_COLUMNS = 12
ROLE_COUNT = 7


@torch.no_grad()
def evaluate_group(policy, group, strategies, count, seed):
    rng = Random(seed)
    seeds = [[rng.getrandbits(64) for _ in range(3)] for _ in range(count)]
    records = []
    for start in range(0, count, 32):
        batch = seeds[start:start+32]
        size = len(batch)*4
        seats = np.arange(size)%4
        combined = []
        for strategy in strategies:
            env = environment(size)
            obs = env.reset_sparse(seed_pairs=[s[:2] for s in batch for _ in range(4)])
            rngs = [Random(s[2]) for s in batch for _ in range(4)]
            torch.manual_seed(batch[0][2])
            modes = {}
            for room, seat in enumerate(seats):
                lineup = list(GROUPS[group])
                lineup.insert(seat, strategy)
                for i, name in enumerate(lineup):
                    modes.setdefault(name, []).append(room*4+i)
            modes = {name: np.array(indices) for name, indices in modes.items() if name != SELF}
            memory = Model.memory(size*4)
            linear_memory = np.zeros(size,dtype=bool)
            results = np.zeros((size,METRIC_COUNT+DECISION_COLUMNS+2*ROLE_COUNT))
            rows = np.arange(size)
            role = obs["dense"][rows,seats,4].astype(int)
            role_offset = METRIC_COUNT + DECISION_COLUMNS
            results[rows,role_offset+role] = 1
            while True:
                actions = decide(obs,modes,rngs,linear_memory)
                if strategy == SELF:
                    active = np.flatnonzero(obs["dense"][rows,seats,0])
                    if len(active):
                        indices = torch.from_numpy(active*4+seats[active])
                        decision, state, *_ = policy(observe(obs,indices.numpy()),subset(memory,indices))
                        memory = update_memory(memory,indices,state)
                        actions[active,seats[active]] = decision.numpy()
                own = obs["dense"][rows,seats]
                bidding = (own[:,0] != 0) & (own[:,1] == 0)
                bidders = rows[bidding]
                if len(bidders):
                    turn = own[bidders,2].astype(int)-1
                    results[bidders,METRIC_COUNT+turn] += 1
                    results[bidders,METRIC_COUNT+6+turn] += actions[bidders,seats[bidders]] == 0
                obs,reward,done,metrics = env.step_sparse(actions)
                settled = metrics["rounds"] > 0
                won = settled & (metrics["winner"] == seats)
                results[:,0] += reward[rows,seats]
                results[:,1] += won
                results[:,2] += won & (metrics["price"] > metrics["value"])
                results[:,3] += settled & (metrics["price"] == 0)
                results[:,4] += metrics["fees"][rows,seats]
                results[:,5] += metrics["rounds"]
                results[rows,role_offset+ROLE_COUNT+role] += reward[rows,seats]
                if done.all():
                    break
            combined.append(results.reshape(len(batch),4,-1).mean(1))
        records.append(np.stack(combined,axis=1))
    return np.concatenate(records)


def describe(data):
    mean = data.mean(0)
    result = {}
    for strategy, row in zip(STRATEGIES, mean):
        bids, passes, role_count, role_net = np.split(row[METRIC_COUNT:], [6, 12, 12+ROLE_COUNT])
        result[strategy] = dict(
            net=float(row[0]), win_rate=float(row[1]), overpay_given_win=float(row[2]/row[1]) if row[1] else None,
            no_sale=float(row[3]), instrument_fees=float(row[4]), final_round=float(row[5]),
            pass_by_round=[float(p/n) if n else None for p,n in zip(passes,bids)],
            net_by_role=[float(v/n) if n else None for v,n in zip(role_net,role_count)])
    return result


def intervals(parts):
    rng = np.random.default_rng(920329)
    boot = np.zeros((5000,len(STRATEGIES)-1))
    for part in parts:
        difference = part[:,0,0,None]-part[:,1:,0]
        for start in range(0,len(boot),50):
            sample = rng.integers(len(part), size=(50,len(part)))
            boot[start:start+50] += difference[sample].mean(1)/len(parts)
    summary = {}
    for i, strategy in enumerate(STRATEGIES[1:]):
        delta = np.mean([(part[:,0,0]-part[:,i+1,0]).mean() for part in parts])
        summary[strategy] = dict(delta=float(delta), ci95=np.quantile(boot[:,i],[.025,.975]).tolist())
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--scenarios",type=int,default=1500)
    args = parser.parse_args()
    torch.set_num_threads(1)
    ckpt = torch.load(args.checkpoint,weights_only=True)
    policy = Model(ckpt["variant"],ckpt["components"],ckpt["auxiliary"])
    policy.load_state_dict(ckpt["model"])
    policy.eval()
    parts = {}
    for index, group in enumerate(GROUPS):
        parts[group] = evaluate_group(policy,group,STRATEGIES,args.scenarios,922410+index)
        print(group,describe(parts[group]),flush=True)
    primary = [parts[g] for g in ("hand","mixed","trained")]
    report = dict(variant=ckpt["variant"],training_games=ckpt["games"],scenarios_per_group=args.scenarios,
                  rotations=4,groups={group:describe(part) for group,part in parts.items()},
                  primary=describe(np.concatenate(primary)), paired=intervals(primary),
                  novel_paired=intervals([parts["linear"]]))
    args.checkpoint.with_suffix(".eval.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["paired"],flush=True)


if __name__ == "__main__":
    main()
