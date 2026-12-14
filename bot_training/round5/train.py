"""Fit and freeze models using only the training and validation manifests."""

from hashlib import sha256
import json

import numpy as np

from collect import OUT, groups, manifest
from bots.round5 import FACTORS, FEATURES, MILLION, PRIORITY, fingerprints

THRESHOLDS = (0, 5000, 10000, 20000)
COLUMNS = {
    "full": list(range(len(FEATURES))),
    "no_history": list(range(18)),
    "no_evidence": [0, 1, 2, *range(18, len(FEATURES))],
}
SEED = 621411


def load_split(split):
    parts = []
    for group in groups(split):
        with np.load(OUT / f"{split}_{group}.npz") as f:
            np.testing.assert_array_equal(f["seeds"], manifest(split, group))
            parts.append({key: f[key] for key in ("x", "amounts", "net")})
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def eligible(amounts):
    # Duplicates use the head closest to the original price. Passing stays a pass.
    mask = np.ones_like(amounts, dtype=bool)
    for j, col in enumerate(PRIORITY):
        if j:
            mask[:, col] = (amounts[:, col, None] != amounts[:, PRIORITY[:j]]).all(axis=1)
    return mask[:, 1:]


def forward(params, x):
    w1, b1, w2, b2, w3, b3 = params
    a = np.maximum(0, x @ w1 + b1)
    b = np.maximum(0, a @ w2 + b2)
    return a, b, b @ w3 + b3


def gradients(params, x, y, mask):
    a, b, out = forward(params, x)
    diff = (out - y) * mask
    dy = diff * (2 / mask.sum())
    db = (dy @ params[4].T) * (b > 0)
    da = (db @ params[2].T) * (a > 0)
    return (diff ** 2).sum(), [x.T @ da, da.sum(0), a.T @ db, db.sum(0), b.T @ dy, dy.sum(0)]


def choices(scores, mask, threshold):
    columns = np.array(PRIORITY)
    gains = np.column_stack((np.full(len(mask), threshold / MILLION), np.where(mask, scores, -np.inf)))
    return columns[gains[:, columns].argmax(axis=1)]


def parameters(model):
    return [p for layer in model["layers"]
            for p in (np.array(layer["weight"]).T, np.array(layer["bias"]))]


def apply(model, data):
    x = (data["x"][:, model["columns"]] - model["mean"]) / model["scale"]
    scores = forward(parameters(model), x)[-1]
    return choices(scores, eligible(data["amounts"]), model["threshold"])


def fit(name, train, val):
    cols = COLUMNS[name]
    rng = np.random.default_rng(SEED)
    idx = np.flatnonzero(train["amounts"][:, 0])
    raw = train["x"][idx][:, cols]
    mean, scale = raw.mean(0), raw.std(0)
    scale[scale < 1e-10] = 1.
    x = (raw - mean) / scale
    y = (train["net"][idx, 1:] - train["net"][idx, :1]) / MILLION
    mask = eligible(train["amounts"][idx])
    vx = (val["x"][:, cols] - mean) / scale
    vm = eligible(val["amounts"])
    dims = (len(cols), 64, 32, 7)
    params = []
    for fan_in, fan_out in zip(dims, dims[1:]):
        limit = 1 / np.sqrt(fan_in)
        params.extend([rng.uniform(-limit, limit, (fan_in, fan_out)), np.zeros(fan_out)])
    first, second = [[np.zeros_like(p) for p in params] for _ in range(2)]
    step, best, log = 0, None, []
    for epoch in range(1, 31):
        order = rng.permutation(len(x))
        loss = 0.
        for start in range(0, len(x), 512):
            rows = order[start:start+512]
            squared, grads = gradients(params, x[rows], y[rows], mask[rows])
            loss += squared
            norm = np.sqrt(sum((g ** 2).sum() for g in grads))
            step += 1
            for p, m, v, g in zip(params, first, second, grads):
                g /= max(1., norm)
                m *= .9
                m += .1 * g
                v *= .999
                v += .001 * g ** 2
                p -= .001 * (m / (1 - .9 ** step)) / (np.sqrt(v / (1 - .999 ** step)) + 1e-8)
        scores = forward(params, vx)[-1]
        gains = {}
        for tau in THRESHOLDS:
            actions = choices(scores, vm, tau)
            gains[tau] = float((val["net"][np.arange(len(vx)), actions] - val["net"][:, 0]).mean())
        log.append(dict(epoch=epoch, mse=float(loss / mask.sum()), validation=gains))
        tau = max(gains, key=gains.get)
        if best is None or gains[tau] > best["validation_gain"]:
            best = dict(epoch=epoch, threshold=tau, validation_gain=gains[tau],
                        features=[FEATURES[i] for i in cols], columns=cols,
                        mean=mean.tolist(), scale=scale.tolist(), factors=FACTORS,
                        base_sha256=fingerprints(), training_states=len(x), seed=SEED,
                        layers=[dict(weight=w.T.tolist(), bias=b.tolist())
                                for w, b in zip(params[::2], params[1::2])])
        if epoch - best["epoch"] >= 5:
            break
    print(name, best["epoch"], best["threshold"], best["validation_gain"], flush=True)
    return best, log


def write(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n", encoding="utf8")


def train_all():
    train, val = load_split("train"), load_split("val")
    gains = (val["net"] - val["net"][:, :1]).mean(0)
    fixed = max(PRIORITY, key=lambda i: gains[i])
    record = dict(fixed_column=fixed, fixed_factor=FACTORS[fixed], validation_fixed=gains.tolist(),
                  thresholds=THRESHOLDS, models={}, curves={})
    for name in COLUMNS:
        model, curve = fit(name, train, val)
        path = OUT / f"{name}.json"
        write(path, model)
        record["models"][name] = dict(sha256=sha256(path.read_bytes()).hexdigest(),
                                     **{k: model[k] for k in ("epoch", "threshold", "validation_gain",
                                                               "training_states", "seed", "features")})
        record["curves"][name] = curve
    write(OUT / "selection.json", record)
    print("fixed", FACTORS[fixed], gains[fixed])


if __name__ == "__main__":
    train_all()
