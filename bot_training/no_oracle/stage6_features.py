"""Stage-six round-four price-change features, weighted ridge fits and the conditional rule.

Feature definitions (plan section 3.2):
  bid and competition: log(b / q), high-price-zone flag (b >= q), active rivals, h2, h3
      (public highest positive opponent bids of rounds two and three, log1p(x/1e6)),
      log(b / h3), log(h3 / h2), flag 10*b > 11*h3, missing flags for h2 and h3;
  own visible information: one-hot role (7) and kit (12), log1p(cumulative fees/1e6),
      visible item count, known-price item count, log1p(sum of known prices/1e6),
      six known-quality counts;
  interactions: high flag times log(b / h3), log(h3 / h2) and active rivals.

Missing highest bids put the related ratios and comparison flag at zero and set a missing
flag. Ratios use natural logarithms; absolute amounts use log1p(x / 1e6). No hidden values,
undisclosed attributes, opponent identities or future information enter the features.
"""
import numpy as np

from stage6 import LAMBDA, MAX_BID, N_KITS, N_QUALITIES, N_ROLES


def one_hot(values, width):
    out = np.zeros((len(values), width), dtype=np.float64)
    out[np.arange(len(values)), np.asarray(values, dtype=np.int64)] = 1.0
    return out


def raw_from_view(view, chosen):
    """Extract the raw round-four visible inputs for the view rows (all are experiment-seat rows).

    view: observe()/batch dict of torch tensors for active seats; chosen: their proposed bids (numpy).
    Every array is a function of the seat's legal observation only.
    """
    d = view["dense"].numpy()
    bids = view["bids"].numpy()
    players = view["players"].numpy()
    minimum = view["minimum"].numpy()
    items = view["items"].numpy()
    owners = view["owners"].numpy()
    known_price = items[:, 6] >= 0
    count_known = np.bincount(owners, weights=known_price.astype(np.int64), minlength=len(d))
    sum_known = np.bincount(owners, weights=np.maximum(items[:, 6], 0), minlength=len(d))
    h2 = bids[:, 1, 1:].max(1)
    h3 = bids[:, 2, 1:].max(1)
    return dict(
        b=np.asarray(chosen, dtype=np.int64), m=minimum.astype(np.int64),
        role=d[:, 4].astype(np.int64), kit=d[:, 5].astype(np.int64), fees=d[:, 6].astype(np.int64),
        visible=d[:, 59].astype(np.int64), known_count=count_known.astype(np.int64),
        price_sum=sum_known.astype(np.int64), quality=d[:, 60:60 + N_QUALITIES].astype(np.int64),
        rivals=players[:, 1:, 1].sum(1).astype(np.int64), h2=h2.astype(np.int64), h3=h3.astype(np.int64))


def feature_names():
    names = ["log_b_over_q", "high_zone", "active_rivals", "log_h2", "log_h3", "log_b_over_h3",
             "log_h3_over_h2", "flag_10b_gt_11h3", "missing_h2", "missing_h3"]
    names += [f"role_{i}" for i in range(N_ROLES)]
    names += [f"kit_{i}" for i in range(N_KITS)]
    names += ["log_fees", "visible_count", "known_price_count", "log_price_sum"]
    names += [f"quality_{i}" for i in range(N_QUALITIES)]
    names += ["high_x_log_b_over_h3", "high_x_log_h3_over_h2", "high_x_rivals"]
    return names


FEATURES = len(feature_names())


def gain_features(raw, q):
    """Design matrix for one weight's threshold q (all rows have positive bids)."""
    b = raw["b"].astype(np.float64)
    q = float(q)
    h2 = raw["h2"].astype(np.float64)
    h3 = raw["h3"].astype(np.float64)
    miss2 = h2 <= 0
    miss3 = h3 <= 0
    high = (raw["b"] >= q).astype(np.float64)
    h2s, h3s = np.maximum(h2, 1.0), np.maximum(h3, 1.0)
    log_bq = np.log(b / q)
    log_h2 = np.log1p(h2 / 1e6)
    log_h3 = np.log1p(h3 / 1e6)
    log_bh3 = np.where(miss3, 0.0, np.log(b / h3s))
    log_h3h2 = np.where(miss2 | miss3, 0.0, np.log(h3s / h2s))
    flag = np.where(miss3, 0.0, (10.0 * b > 11.0 * h3).astype(np.float64))
    rivals = raw["rivals"].astype(np.float64)
    fees = np.log1p(raw["fees"].astype(np.float64) / 1e6)
    parts = [
        log_bq[:, None], high[:, None], rivals[:, None], log_h2[:, None], log_h3[:, None],
        log_bh3[:, None], log_h3h2[:, None], flag[:, None], miss2.astype(np.float64)[:, None],
        miss3.astype(np.float64)[:, None],
        one_hot(raw["role"], N_ROLES), one_hot(raw["kit"], N_KITS),
        fees[:, None], raw["visible"].astype(np.float64)[:, None],
        raw["known_count"].astype(np.float64)[:, None],
        np.log1p(raw["price_sum"].astype(np.float64) / 1e6)[:, None],
        raw["quality"].astype(np.float64),
        (high * log_bh3)[:, None], (high * log_h3h2)[:, None], (high * rivals)[:, None],
    ]
    x = np.column_stack(parts)
    assert x.shape[1] == FEATURES, x.shape
    return x


def raise_lower(b, m):
    """Integer raise and lower bids around b: min(M, floor(11b/10)+1) and max(m, ceil(10b/11))."""
    b = np.asarray(b, dtype=np.int64)
    m = np.asarray(m, dtype=np.int64)
    raise_bid = np.minimum(MAX_BID, (11 * b) // 10 + 1)
    lower_bid = np.maximum(m, (10 * b + 10) // 11)
    return raise_bid, lower_bid


def weighted_fit(x, y, w, lam=LAMBDA):
    """Weighted mean squared error + lam * ||coef||^2, intercept free and unpenalized.

    Every column (including binary flags) is weighted-centred and weighted-scaled; columns with
    no weighted variation are dropped. Returns a prediction model with the kept columns.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    total = w.sum()
    wn = w / total
    mean = wn @ x
    var = wn @ (x - mean) ** 2
    std = np.sqrt(np.maximum(var, 0.0))
    keep = std > 1e-12
    y_center = float(wn @ y)
    if keep.any():
        z = (x[:, keep] - mean[keep]) / std[keep]
        gram = (z * wn[:, None]).T @ z + lam * np.eye(z.shape[1])
        rhs = z.T @ (wn * (y - y_center))
        coef = np.linalg.solve(gram, rhs)
    else:
        coef = np.zeros(0)
    return dict(keep=keep, mean=mean, std=np.where(keep, std, 1.0), coef=coef, intercept=y_center)


def ridge_predict(model, x):
    cols = model["keep"]
    if not cols.any():
        return np.full(len(x), model["intercept"])
    z = (x[:, cols] - model["mean"][cols]) / model["std"][cols]
    return model["intercept"] + z @ model["coef"]


def fit_conversion(model):
    """JSON-storable copy of a fit (kept columns and their transforms)."""
    cols = np.flatnonzero(model["keep"])
    return dict(columns=cols.tolist(), mean=model["mean"][cols].tolist(), std=model["std"][cols].tolist(),
                coef=np.asarray(model["coef"]).tolist(), intercept=float(model["intercept"]))


def model_from_json(item, width=FEATURES):
    keep = np.zeros(width, dtype=bool)
    keep[item["columns"]] = True
    mean = np.zeros(width)
    std = np.ones(width)
    mean[item["columns"]] = item["mean"]
    std[item["columns"]] = item["std"]
    return dict(keep=keep, mean=mean, std=std, coef=np.asarray(item["coef"], dtype=np.float64),
                intercept=float(item["intercept"]))


def predict_both(folds, x):
    """Stack fold predictions: (n_folds, n) arrays for raise and lower."""
    pr = np.stack([ridge_predict(fold["raise"], x) for fold in folds])
    pl = np.stack([ridge_predict(fold["lower"], x) for fold in folds])
    return pr, pl


def conditional_choice(folds, x, b, m):
    """Plan section 3.2 voting rule for high-zone bids.

    Four fold models vote among the valid directions and keeping the original bid (zero gain).
    The conditional rule changes the bid only when the four-fold mean predicted gain has a unique
    positive maximum, and at least three of four models vote for that direction. Otherwise keep.
    Returns (choice, raise_bid, lower_bid): choice 0 keep, 1 raise, 2 lower.
    """
    b = np.asarray(b, dtype=np.int64)
    raise_bid, lower_bid = raise_lower(b, m)
    raise_valid = raise_bid != b
    lower_valid = lower_bid != b
    n = len(b)
    if n == 0:
        return np.zeros(0, np.int64), raise_bid, lower_bid
    pr, pl = predict_both(folds, x)
    pr = np.where(raise_valid[None], pr, -np.inf)
    pl = np.where(lower_valid[None], pl, -np.inf)
    vote_r = (pr > 0) & (pr > pl)
    vote_l = (pl > 0) & (pl > pr)
    votes_r, votes_l = vote_r.sum(0), vote_l.sum(0)
    mean_r = np.where(raise_valid, pr.mean(0), -np.inf)
    mean_l = np.where(lower_valid, pl.mean(0), -np.inf)
    options = np.stack([np.zeros(n), mean_r, mean_l])          # keep, raise, lower
    top = options.max(0)
    is_top = options == top[None]
    unique = is_top.sum(0) == 1
    best = is_top.argmax(0)
    take = unique & (top > 0)
    choice = np.where(take & (best == 1) & (votes_r >= 3), 1,
                      np.where(take & (best == 2) & (votes_l >= 3), 2, 0))
    return choice.astype(np.int64), raise_bid, lower_bid
