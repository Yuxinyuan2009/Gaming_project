"""Estimate the posterior width of the frozen valuation and test whether it is predictable.

Targets are the absolute error of the estimate and its ratio to the estimate.
Three estimators are compared on held-out games: ridge regression on the situation
features, a small MLP on the full observation row, and the former linear fit on the
16 valuation features. An estimator may drive bidding only when its rank
correlation with the absolute error reaches 0.3.
"""
import argparse

import numpy as np
import torch
from torch import nn

from train import load, split

THRESHOLD = 0.3


def rank(values):
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values))
    ranks[order] = np.arange(len(values))
    return ranks


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(width, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, x):
        return self.layers(x).squeeze(1)


def fit_mlp(x, y, valid, epochs=60, seed=0, quantile=None):
    """Huber regression, or pinball regression when a quantile is given."""
    torch.manual_seed(seed)
    model = MLP(x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    xt, yt = torch.from_numpy(x[~valid]), torch.from_numpy(y[~valid])
    generator = torch.manual_seed(seed)
    best, stale, state = float("inf"), 0, None
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(xt), generator=generator)
        for start in range(0, len(order), 4096):
            index = order[start:start + 4096]
            optimizer.zero_grad(set_to_none=True)
            residual = yt[index] - model(xt[index])
            if quantile is None:
                loss = nn.functional.huber_loss(model(xt[index]), yt[index])
            else:
                loss = torch.where(residual >= 0, quantile * residual, (quantile - 1) * residual).mean()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            residual = torch.from_numpy(y[valid]) - model(torch.from_numpy(x[valid]))
            score = (nn.functional.huber_loss(model(torch.from_numpy(x[valid])), torch.from_numpy(y[valid]), reduction="none")
                     if quantile is None else
                     torch.where(residual >= 0, quantile * residual, (quantile - 1) * residual)).mean().item()
        if score < best - 1e-7:
            best, stale = score, 0
            state = {name: value.clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
        if stale >= 8:
            break
    model.load_state_dict(state)
    with torch.no_grad():
        return model(torch.from_numpy(x)).numpy()


def ridge(x, y, valid, penalty=1e-3):
    xt, yt = x[~valid], y[~valid]
    weights = np.linalg.solve(xt.T @ xt + penalty * len(xt) * np.eye(x.shape[1]), xt.T @ yt)
    return x @ weights


def report(name, predicted, error, relative, valid):
    test = valid
    print(f"{name}")
    print(f"  spearman with |error| {spearman(predicted[test], error[test]):.3f}, "
          f"with |error|/estimate {spearman(predicted[test], relative[test]):.3f}; "
          f"mae {np.abs(predicted[test] - error[test]).mean() * 1000:.0f}k vs constant "
          f"{np.abs(error[test].mean() - error[test]).mean() * 1000:.0f}k")
    edges = np.quantile(predicted[test], np.linspace(0, 1, 6))
    cells = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (predicted[test] >= lo) & (predicted[test] <= hi)
        cells.append(f"{predicted[test][mask].mean():.2f} -> median {np.median(error[test][mask]) * 1000:.0f}k, mean {error[test][mask].mean() * 1000:.0f}k")
    print("  quintiles, predicted -> actual |error|: " + " | ".join(cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", nargs="+")
    parser.add_argument("--seed", type=int, default=20261218)
    args = parser.parse_args()
    data = load(args.data)
    _, valid = split(data, args.seed)
    error = np.abs(data["value"] - data["estimate"]) / 1e6
    relative = error / np.maximum(data["estimate"], 1) * 1e6
    situation = np.asarray(data["x"][:, :13], dtype=np.float64)
    dense = np.asarray(data["dense"], dtype=np.float64)
    valuation = np.asarray(data["valuation"], dtype=np.float64).copy()
    valuation[:, 0] = data["estimate"]

    def standardized(block):
        center, spread = block[~valid].mean(0), block[~valid].std(0) + 1e-9
        return ((block - center) / spread).astype(np.float32)

    report("ridge on the 13 situation features", ridge(standardized(situation), error, valid), error, relative, valid)
    report("ridge on the 16 valuation features (former fit)", ridge(standardized(valuation), error, valid),
           error, relative, valid)
    full = np.concatenate((dense, data["x"]), axis=1)
    report("MLP on the full observation row (|error|)", fit_mlp(standardized(full), error.astype(np.float32), valid),
           error, relative, valid)
    log_error = np.log1p(error).astype(np.float32)
    predicted = np.exp(fit_mlp(standardized(full), log_error, valid)) - 1
    report("MLP on the full observation row (log|error|)", predicted, error, relative, valid)
    for turn in range(1, 6):
        rows = valid & (data["turn"] == turn)
        print(f"round {turn}: rows {int(rows.sum()):>7} median |error| {np.median(error[rows]) * 1000:.0f}k "
              f"median |error|/estimate {np.median(relative[rows]) * 1000:.0f}k per million")
    # Decision-oriented check: is a low quantile of the residual better than a constant one?
    residual = ((data["value"] - data["estimate"]) / np.maximum(data["estimate"], 1)).astype(np.float32)
    quantile = 0.25
    predicted = fit_mlp(standardized(full), residual, valid, quantile=quantile)
    actual = residual[valid]
    constant = np.quantile(residual[~valid], quantile)
    pinball = lambda guess: float(np.where(actual - guess >= 0, quantile * (actual - guess), (quantile - 1) * (actual - guess)).mean())
    print(f"25th percentile of (value - estimate)/estimate: pinball loss {pinball(predicted[valid]):.5f} "
          f"vs constant {pinball(constant):.5f} (constant {constant:.3f}); predicted sd {predicted[valid].std():.3f}, "
          f"range {np.percentile(predicted[valid], 10):.3f} to {np.percentile(predicted[valid], 90):.3f}")


if __name__ == "__main__":
    main()
