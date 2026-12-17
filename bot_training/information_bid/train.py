"""Fit the bid head: expected net return of every ladder rung from engine-verified labels.

Rows come from collect.py. The trunk and bid head of the arena model are trained
by masked regression on the labelled rungs; the tool and value heads keep their
initialisation. Games are split into train and validation parts.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bot_training.information_bid.model import FEATURES, RUNGS, Model

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "bot_training/information_bid/build"
CLIP = 4.0  # millions: rare jackpots should not dominate the mean squared error


def load(paths):
    data = [dict(np.load(path)) for path in paths]
    for index, part in enumerate(data):
        part["game"] = part["game"] + index * 10_000_000_000
    return {name: np.concatenate([part[name] for part in data]) for name in data[0]}


def split(data, seed, share=0.2):
    """Whole games go to validation, so no row of a game leaks across the split."""
    generator = np.random.default_rng(seed)
    games = np.unique(data["game"])
    held = generator.random(len(games)) < share
    is_held = np.isin(data["game"], games[held])
    return ~is_held, is_held


def tensors(data, rows, center, spread):
    x = torch.from_numpy(np.asarray((data["x"][rows] - center) / spread, dtype=np.float32))
    y = torch.from_numpy(np.clip(np.asarray(data["y"][rows], dtype=np.float64) / 1e6, -CLIP, CLIP).astype(np.float32))
    mask = torch.from_numpy(np.isfinite(data["y"][rows]))
    y = torch.nan_to_num(y)
    turn = torch.from_numpy(np.asarray(data["turn"][rows], dtype=np.int64))
    return x, y, mask, turn


def loss_fn(model, x, y, mask):
    error = (model.bid_head(model.hidden(x)) - y).square()
    return error[mask].mean() if mask.any() else error.sum() * 0


def policy_report(model, data, rows, center, spread, turn_range=range(1, 6)):
    """Offline one-step check on rows where every rung is labelled."""
    model.eval()
    x, y, mask, turn = tensors(data, rows, center, spread)
    complete = mask.all(1)
    with torch.no_grad():
        scores = model.bid_head(model.hidden(x))
    print(f"{'turn':>4} {'rows':>7} {'chosen(k)':>9} {'best fixed(k)':>13} {'floor(k)':>8} {'0.7 rung(k)':>11} {'agree%':>6}")
    total = dict(chosen=[], best=[])
    for t in turn_range:
        rows_t = complete & (turn == t)
        if not rows_t.any():
            continue
        chosen = scores[rows_t].argmax(1)
        labels = y[rows_t]
        picked = labels.gather(1, chosen[:, None]).ravel()
        fixed = labels.mean(0)
        best = fixed.argmax().item()
        total["chosen"].append(picked)
        total["best"].append(labels[:, best])
        print(f"{t:>4} {int(rows_t.sum()):>7} {picked.mean().item() * 1000:>9.0f} {fixed[best].item() * 1000:>10.0f} (rung {best})"
              f"{fixed[0].item() * 1000:>8.0f} {fixed[4].item() * 1000:>11.0f} {100 * (chosen == best).float().mean():>6.1f}")
    if total["chosen"]:
        chosen, best = torch.cat(total["chosen"]), torch.cat(total["best"])
        gap = chosen - best
        print(f"all: chosen {chosen.mean() * 1000:.0f} vs best single rung {best.mean() * 1000:.0f} per game, "
              f"paired se {gap.std() / len(gap) ** .5 * 1000:.0f}")
    model.train()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", nargs="+", help=".npz files written by collect.py")
    parser.add_argument("--config", default=str(ROOT / "bot_training/information_bid/config.json"))
    parser.add_argument("--out", default=str(OUT / "model.pt"))
    parser.add_argument("--start", default="", help="initialize from a saved state dict")
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    data = load(args.data)
    train_rows, valid_rows = split(data, args.seed)
    # Round six always repeats the fifth-round bid, so its rows are not trained.
    train_rows &= data["turn"] < 6
    valid_rows &= data["turn"] < 6
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    model = Model(config)
    if args.start:
        model.load_state_dict(torch.load(args.start, map_location="cpu", weights_only=True)["model"], strict=False)
    center = data["x"][train_rows].mean(0)
    spread = data["x"][train_rows].std(0) + 1e-6
    model.center.copy_(torch.from_numpy(np.asarray(center, dtype=np.float32)))
    model.spread.copy_(torch.from_numpy(np.asarray(spread, dtype=np.float32)))
    print(f"rows {len(data['turn'])} train {int(train_rows.sum())} validation {int(valid_rows.sum())}")
    xt, yt, mt, _ = tensors(data, train_rows, center, spread)
    xv, yv, mv, _ = tensors(data, valid_rows, center, spread)
    optimizer = torch.optim.Adam([*model.hidden.parameters(), *model.bid_head.parameters()], lr=args.lr)
    generator = torch.manual_seed(args.seed)
    best, stale, best_state = float("inf"), 0, None
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(xt), generator=generator)
        for start in range(0, len(order), args.batch):
            index = order[start:start + args.batch]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model, xt[index], yt[index], mt[index])
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*model.hidden.parameters(), *model.bid_head.parameters()], 5.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            valid = loss_fn(model, xv, yv, mv).item()
        if valid < best - 1e-6:
            best, stale = valid, 0
            best_state = {name: value.clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
        if epoch % 10 == 0 or stale == 0:
            print(f"epoch {epoch:>3} validation mse {valid:.5f} (rmse {valid ** .5 * 1000:.0f})", flush=True)
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    print(f"best validation mse {best:.5f}; rungs {RUNGS}, features {FEATURES}")
    policy_report(model, data, valid_rows, center, spread)
    torch.manual_seed(args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict()}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
