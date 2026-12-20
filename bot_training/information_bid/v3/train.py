"""Supervised training from compressed decisions written by collect.py."""
import argparse
from copy import deepcopy
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bot_training.information_bid.v3.model import BINS, FEATURES, Forecast, Model, STEP, UNIT
from bot_training.information_bid.v3.simulate import BUILD


def parts(paths, turn=None):
    """A game's split is assigned at collection and reused for all predictors."""
    arrays = []
    for path in paths:
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
        if raw.ndim != 2 or raw.shape[1] != FEATURES + 8:
            raise ValueError(f"Wrong v3 feature schema in {path}")
        arrays.append(raw if turn is None else raw[raw[:, 0] == turn])
    data = torch.from_numpy(np.concatenate(arrays))
    held = data[:, -1] > 0
    if not held.any() or held.all():
        raise ValueError("Collect more games for the training and validation sets")
    return data[~held], data[held]


def losses(net, batch, phase=None):
    x, y = batch[:, :FEATURES], batch[:, FEATURES:]
    value, high, clear, continued, remaining, turn, floor, _ = y.T
    cat = (high * (UNIT / STEP)).long().clamp(max=BINS - 1)
    logits, terms = net(x)
    pred, sale, future = net.conditional(terms, high.clamp(max=3)[:, None])
    # Train ordinary values separately from the rarer high-value tail.
    ordinary = (value < 4).float()
    marginal = ((1.25 + terms[:, 0] - value).square() * ordinary).mean()
    conditional = ((pred[:, 0] - value).square() * ordinary).mean()
    rival = F.cross_entropy(logits, cat, reduction="none").mean()
    already = F.binary_cross_entropy_with_logits(sale[:, 0], clear, reduction="none")
    already = (already * (turn < 5)).mean()
    rest = (future[:, 0] - remaining.clamp(-1, 1.5 if phase else 2)).square()
    rest = (rest * continued * ordinary * (turn < 5 if phase else 1)).mean()
    metrics = [marginal, conditional, rival, already, rest]
    if phase:
        # A positive mean model (Poisson deviance up to constants) avoids
        # treating a single valuable item like thousands of typical labels.
        expected = net.tail(x, terms, high[:, None])[:, 0]
        extra = (value - 1.25 - terms[:, 0].detach()).clamp(0, 23) * (value >= 4)
        surprise = expected - extra * expected.clamp_min(1e-5).log()
        metrics.append((surprise * (floor < 2.6) * (high < 3)).mean())
    return torch.stack(metrics)


def fit(args, phase=None, base=None):
    torch.manual_seed(args.seed if phase is None else args.late_seed + phase)
    train, valid = parts(args.data, phase)
    net = Forecast()
    if phase is None:
        net.center.copy_(train[:, :FEATURES].mean(0))
        net.spread.copy_(train[:, :FEATURES].std(0).clamp(min=1e-3))
        weights = torch.tensor([1.5, 4.0, 0.35, 0.25, 0.8])
    else:
        net.load_state_dict(base)
        # Retain the feature trunk and the rival histogram. Fit new value
        # coefficients and two extra terms for high-value lots.
        net.terms = nn.Linear(64, 10)
        weights = torch.tensor([1.0, 5.0, 0.3, 0.3, 1.0, 0.16])
    print(f"round {phase or 'all'} train {len(train)} held {len(valid)}", flush=True)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.late_lr if phase else args.lr)
    best, stale, state = float("inf"), 0, None
    for epoch in range(args.late_epochs if phase else args.epochs):
        start = monotonic()
        net.train()
        for index in torch.randperm(len(train)).split(args.batch):
            optimizer.zero_grad(set_to_none=True)
            loss = losses(net, train[index], phase) @ weights
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
        net.eval()
        with torch.no_grad():
            metrics = sum(len(b) * losses(net, b, phase) for b in valid.split(args.batch)) / len(valid)
        objective = (metrics @ weights).item()
        if objective < best - (0 if phase else 1e-5):
            best, stale, state = objective, 0, deepcopy(net.state_dict())
        else:
            stale += 1
            if stale == (3 if phase else 2):
                optimizer.param_groups[0]["lr"] *= 0.35 if phase else 0.4
        if not phase and args.pilot and epoch == 4:
            args.pilot.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": state}, args.pilot)
        print(f"{epoch:>2} loss {objective:.6f} best {best:.6f} {monotonic() - start:.1f}s", flush=True)
        if stale >= (6 if phase else 5):
            break
    if state is None:
        raise ValueError("Training did not produce a finite checkpoint")
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="+", type=Path)
    parser.add_argument("--seed", type=int, default=314001)
    parser.add_argument("--late-seed", type=int, default=315011)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--late-epochs", type=int, default=26)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--late-lr", type=float, default=0.0014)
    parser.add_argument("--pilot", type=Path, help="Also save the best of the first five epochs")
    parser.add_argument("--base", type=Path, help="Fit rounds four and five from this shared predictor")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.threads, args.epochs, args.late_epochs, args.batch) <= 0:
        parser.error("Epochs, batch size and threads must all be positive")
    torch.set_num_threads(args.threads)
    if args.base:
        model = Model({})
        base = torch.load(args.base, map_location="cpu", weights_only=True)["model"]
        model.early.load_state_dict(base)
        model.fifth.load_state_dict(fit(args, 5, base))
        model.fourth.load_state_dict(fit(args, 4, base))
        state = model.state_dict()
    else:
        state = fit(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
