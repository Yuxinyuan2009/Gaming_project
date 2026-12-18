"""Independent four-seat PPO using only observations and terminal seat rewards."""
import argparse
from collections import Counter
from pathlib import Path
from random import Random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from auction_engine import AuctionEnvironment
from arena.runner import _select
from model import Model, money

KEYS = ("dense", "items", "owners", "minimum", "players", "bids", "tools", "public", "prices", "fortune", "used")


def observe(obs, seats):
    offsets = np.searchsorted(obs["owners"], np.arange(obs["dense"].size // obs["dense"].shape[-1] + 1))
    data = _select({key: obs[key] for key in KEYS}, seats, offsets)
    # Remove item identity indices and keep disclosed attributes only.
    data["items"] = data["items"][:, :8].copy()
    data["items"][:, 7] = 0
    return {k: torch.from_numpy(v) for k, v in data.items()}


def subset(memory, seats):
    return tuple(m[seats] for m in memory)


def update_memory(memory, seats, state):
    return tuple(m.index_copy(0, seats, s) for m, s in zip(memory, state))


@torch.no_grad()
def rollout(env, model, snapshots, rng, size, history, validation_offset=None):
    obs = env.reset_sparse(seed_pairs=[(rng.getrandbits(64), rng.getrandbits(64)) for _ in range(size)])
    assignment = np.zeros((size,4), dtype=int)
    if validation_offset is not None:
        assignment.fill(1)
        assignment[np.arange(size), (np.arange(size)+validation_offset)%4] = 0
    elif snapshots and history:
        for row in assignment:
            count = rng.choices(range(4), (40,30,20,10))[0]
            for i in rng.sample(range(4), count):
                row[i] = rng.randrange(1,len(snapshots)+1)
    assignment = assignment.ravel()
    memory = Model.memory(size*4)
    tape = []
    net = np.zeros((size,4))
    stats = Counter()
    while True:
        active = obs["dense"][:,:,0].astype(bool).ravel()
        actions = np.zeros(size*4, np.int64)
        for policy_id, policy in enumerate([model, *snapshots]):
            indices = np.flatnonzero(active & (assignment == policy_id))
            if not len(indices):
                continue
            view = observe(obs, indices)
            seats = torch.from_numpy(indices)
            action, state, latent, logp, _, value, _ = policy(view, subset(memory,seats))
            actions[indices] = action.numpy()
            memory = update_memory(memory, seats, state)
            if policy_id == 0:
                turn = view["dense"][:,2].long()
                instrument = view["dense"][:,1].bool()
                labels = torch.zeros(len(seats),3)
                mask = torch.zeros_like(labels,dtype=torch.bool)
                if model.auxiliary and tape:
                    old_seats, old_view, _, _, _, old_labels, old_mask = tape[-1]
                    _, old_rows, new_rows = np.intersect1d(
                        old_seats.numpy(), indices, assume_unique=True, return_indices=True)
                    old_turn = old_view["dense"][old_rows,2].long()
                    revealed = (old_view["dense"][old_rows,1] == 0) & (old_turn < turn[new_rows])
                    previous_rows, following_rows = old_rows[revealed.numpy()], new_rows[revealed.numpy()]
                    old_labels[previous_rows] = view["bids"][following_rows,old_turn[revealed]-1,1:].float()
                    old_mask[previous_rows] = old_view["players"][previous_rows,1:,1].bool()
                tape.append((seats, view, latent, logp, value, labels, mask))
                for r in range(1,7):
                    selected = (turn == r) & ~instrument
                    stats[f"bids_{r}"] += int(selected.sum())
                    stats[f"pass_{r}"] += int((selected & (action == 0)).sum())
                    stats[f"minimum_{r}"] += int((selected & (action == view["minimum"])).sum())
                    stats[f"cap_{r}"] += int((selected & (action == 10**9)).sum())
                stats["instruments"] += int((instrument & (action > 0)).sum())
        obs, reward, done, metrics = env.step_sparse(actions.reshape(size,4))
        net += reward
        settled = metrics["rounds"] > 0
        stats["no_sale"] += int((settled & (metrics["price"] == 0)).sum())
        stats["fees"] += int(metrics["fees"][settled].sum())
        for turn in range(1,7):
            stats[f"end_{turn}"] += int((metrics["rounds"] == turn).sum())
        if done.all():
            break
    if validation_offset is not None:
        return float(net.ravel()[assignment == 0].mean())
    return tape, torch.tensor(net.ravel()/1e6, dtype=torch.float32), stats


def optimize(model, optimizer, trajectories, rng, size, value_loss):
    blocks = []
    for tape, rewards, _ in trajectories:
        blocks.append([(seats, obs, latent, old, rewards[seats], rewards[seats]-value, labels, mask)
                       for seats, obs, latent, old, value, labels, mask in tape])
    advantages = torch.cat([step[5] for block in blocks for step in block])
    center, scale = advantages.mean(), advantages.std(unbiased=False).clamp_min(1e-6)
    for _ in range(3):
        rng.shuffle(blocks)
        for block in blocks:
            memory = Model.memory(size*4)
            losses = []
            count = sum(len(step[0]) for step in block)
            aux_count = max(1, sum(int(step[-1].sum()) for step in block))
            for seats, obs, latent, old, target, advantage, labels, mask in block:
                _, state, _, logp, entropy, value, prediction = model(obs, subset(memory,seats),latent)
                memory = update_memory(memory,seats,state)
                ratio = (logp-old).clamp(-20,20).exp()
                adv = (advantage-center)/scale
                objective = torch.minimum(ratio*adv, ratio.clamp(.8,1.2)*adv)
                error = (F.smooth_l1_loss(value,target,reduction="sum") if value_loss == "huber"
                         else F.mse_loss(value,target,reduction="sum"))
                loss = (-objective.sum() + .5*error - .005*entropy.sum())/count
                if model.auxiliary and mask.any():
                    positive = mask & (labels > 0)
                    aux = F.binary_cross_entropy_with_logits(prediction[:,:,0][mask],
                                                              (labels[mask]==0).float(),reduction="sum")
                    aux += F.smooth_l1_loss(prediction[:,:,1][positive],money(labels[positive]),reduction="sum")
                    loss += .05*aux/aux_count
                losses.append(loss)
            optimizer.zero_grad(set_to_none=True)
            torch.stack(losses).sum().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
            optimizer.step()


def save(path, model, optimizer, rng, snapshots, games, args, diagnostics, best):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), random=rng.getstate(),
                    torch_rng=torch.get_rng_state(), snapshots=[s.state_dict() for s in snapshots],
                    games=games, variant=args.variant, value_loss=args.value_loss,
                    auxiliary=args.auxiliary, components=args.components, seed=args.seed,
                    diagnostics=dict(diagnostics), best=best),tmp)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=list("ABCDEF"), default="E")
    parser.add_argument("--games", type=int, default=300032)
    parser.add_argument("--warmup", type=int, default=50176)
    parser.add_argument("--rooms", type=int, choices=(32,64,128,256),default=128)
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--seed", type=int, default=918101)
    parser.add_argument("--value-loss",choices=("huber","mse"),default="huber")
    parser.add_argument("--auxiliary",action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    args.components = 3 if args.variant == "F" else 1
    if args.games % 512:
        parser.error("--games must be a multiple of 512")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = Random(args.seed)
    env = AuctionEnvironment(args.rooms)
    model = Model(args.variant,args.components,args.auxiliary)
    with torch.no_grad():
        initial_obs = env.reset_sparse(seed_pairs=[(i,i+args.rooms) for i in range(args.rooms)])
        model(observe(initial_obs,np.arange(args.rooms*4)),Model.memory(args.rooms*4))
    optimizer = torch.optim.Adam(model.parameters(),lr=.0003)
    snapshots = []
    diagnostics = Counter()
    best = float("-inf")
    games = 0
    if args.resume:
        previous = torch.load(args.output,weights_only=False)
        for key in ("variant","components","value_loss","auxiliary","seed"):
            assert previous[key] == getattr(args,key), key
        games = previous["games"]
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        diagnostics.update(previous["diagnostics"])
        best = previous["best"]
        for weights in previous["snapshots"]:
            frozen = Model(args.variant,args.components,args.auxiliary)
            frozen.load_state_dict(weights)
            snapshots.append(frozen.eval().requires_grad_(False))
        rng.setstate(previous["random"])
        torch.set_rng_state(previous["torch_rng"])
    print("parameters",sum(p.numel() for p in model.parameters()),flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    start = time.monotonic()
    start_games = games
    for games in range(games+512,args.games+1,512):
        blocks = [rollout(env,model,snapshots,rng,args.rooms,args.variant in "EF")
                  for _ in range(512//args.rooms)]
        optimize(model,optimizer,blocks,rng,args.rooms,args.value_loss)
        for _,_,stats in blocks:
            diagnostics.update(stats)
        if games >= args.warmup and (not snapshots or games % 10240 == 0) and args.variant in "EF":
            import copy
            if len(snapshots) == 8:
                snapshots.pop(1)
            snapshots.append(copy.deepcopy(model).eval().requires_grad_(False))
        if snapshots and (games == args.warmup or games % 10240 == 0 or games == args.games):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(741909)
                validation_rng = Random(741908)
                score = float(np.mean([rollout(env,model,snapshots[:1],validation_rng,args.rooms,False,i*args.rooms)
                                       for i in range(1024//args.rooms)]))
            print(games, "internal validation net", score, flush=True)
            if score > best:
                best = score
                save(args.output.with_suffix(".best.pt"),model,optimizer,rng,snapshots,games,args,diagnostics,best)
        if games == start_games+512 or games % 5120 == 0 or games == args.games or games == args.warmup:
            save(args.output,model,optimizer,rng,snapshots,games,args,diagnostics,best)
            print(games, "rooms/s",round((games-start_games)/(time.monotonic()-start),1),
                  "pool",len(snapshots),"actions",dict(diagnostics),flush=True)


if __name__ == "__main__":
    main()
