"""Stage-seven visible features for the round-five instrument (I) and bid (Q) policy trees.

Only information visible to the experiment seat before its action enters a feature. Amounts use
log(1 + x / 10^6); positive ratios use natural logs; missing values put ratios and comparison
flags at zero and add a missing flag. No scene/weight/opponent identity, undisclosed bid, private
clue, floor, catalogue index or settlement field is used.
"""
import numpy as np

KIND_ORDER = ("quality", "shape", "full", "avg", "count", "cells", "total")
COMMON_SPEC = (
    ("active_rivals", "cont"), ("role", "cat"), ("kit", "cat"), ("log_fees", "cont"),
    ("visible_count", "cont"), ("known_price_count", "cont"), ("log_price_sum", "cont"),
    ("quality_0", "cont"), ("quality_1", "cont"), ("quality_2", "cont"), ("quality_3", "cont"),
    ("quality_4", "cont"), ("quality_5", "cont"),
    ("log_h3", "cont"), ("log_h4", "cont"), ("log_own4", "cont"), ("log_h4_over_h3", "cont"),
    ("missing_h3", "bin"), ("missing_h4", "bin"), ("missing_ratio", "bin"), ("lead_r4", "bin"),
)
I_SPEC = COMMON_SPEC + (
    ("log_cand_fee", "cont"), ("cand_type", "cat"), ("cand_n", "cont"), ("used_slots", "cont"),
    ("ratio_known_quality", "cont"), ("ratio_known_price", "cont"), ("missing_visible_ratio", "bin"),
)
Q_SPEC = COMMON_SPEC + (
    ("log_b", "cont"), ("log_b_over_own4", "cont"), ("log_b_over_h4", "cont"), ("min_to_active", "bin"),
    ("missing_own4_ratio", "bin"), ("missing_h4_ratio", "bin"),
)


def feature_spec(kind):
    return [list(x) for x in (I_SPEC if kind == "I" else Q_SPEC)]


def common_raw(view):
    """Visible row-four history and own state for the experiment-seat rows of a view.

    view rows must be the active experiment seats only (observe(obs, active) convention).
    """
    d = view["dense"].numpy()
    bids = view["bids"].numpy()
    players = view["players"].numpy()
    items = view["items"].numpy()
    owners = view["owners"].numpy()
    n = len(d)
    known = items[:, 6] >= 0
    known_count = np.bincount(owners, weights=known.astype(np.int64), minlength=n).astype(np.int64)
    price_sum = np.bincount(owners, weights=np.maximum(items[:, 6], 0).astype(np.float64),
                            minlength=n).round().astype(np.int64)
    h3 = bids[:, 2, 1:].max(1)
    h4 = bids[:, 3, 1:].max(1)
    return dict(active_rivals=players[:, 1:, 1].sum(1).astype(np.int64),
                role=d[:, 4].astype(np.int64), kit=d[:, 5].astype(np.int64), fees=d[:, 6].astype(np.int64),
                visible=d[:, 59].astype(np.int64), known_count=known_count, price_sum=price_sum,
                quality=d[:, 60:66].astype(np.int64), h3=h3.astype(np.int64), h4=h4.astype(np.int64),
                own4=bids[:, 3, 0].astype(np.int64))


def _common_columns(raw):
    h3 = raw["h3"].astype(np.float64)
    h4 = raw["h4"].astype(np.float64)
    own4 = raw["own4"].astype(np.float64)
    miss3 = h3 <= 0
    miss4 = h4 <= 0
    ratio_bad = miss3 | miss4
    log_ratio = np.where(ratio_bad, 0.0, np.log(np.maximum(h4, 1.0) / np.maximum(h3, 1.0)))
    cols = [
        raw["active_rivals"].astype(np.float64)[:, None],
        raw["role"].astype(np.float64)[:, None],
        raw["kit"].astype(np.float64)[:, None],
        np.log1p(raw["fees"].astype(np.float64) / 1e6)[:, None],
        raw["visible"].astype(np.float64)[:, None],
        raw["known_count"].astype(np.float64)[:, None],
        np.log1p(raw["price_sum"].astype(np.float64) / 1e6)[:, None],
        raw["quality"].astype(np.float64),
        np.log1p(h3 / 1e6)[:, None],
        np.log1p(h4 / 1e6)[:, None],
        np.log1p(own4 / 1e6)[:, None],
        log_ratio[:, None],
        miss3.astype(np.float64)[:, None],
        miss4.astype(np.float64)[:, None],
        ratio_bad.astype(np.float64)[:, None],
        (own4 > h4).astype(np.float64)[:, None],
    ]
    return cols


def ifeatures(raw, cand_fee, cand_type, cand_n, used_slots):
    """Instrument features for class A/B rows: candidate fee, public type, sample count, ratios."""
    visible = raw["visible"].astype(np.float64)
    missing = visible <= 0
    q_count = raw["quality"].sum(1).astype(np.float64)
    denom = np.where(missing, 1.0, visible)
    parts = _common_columns(raw) + [
        np.log1p(np.asarray(cand_fee, dtype=np.float64) / 1e6)[:, None],
        np.asarray(cand_type, dtype=np.float64)[:, None],
        np.asarray(cand_n, dtype=np.float64)[:, None],
        np.asarray(used_slots, dtype=np.float64)[:, None],
        np.where(missing, 0.0, q_count / denom)[:, None],
        np.where(missing, 0.0, raw["known_count"].astype(np.float64) / denom)[:, None],
        missing.astype(np.float64)[:, None],
    ]
    x = np.column_stack(parts)
    assert x.shape[1] == len(I_SPEC), x.shape
    return x


def qfeatures(raw, b):
    """Bid features for Q rows: proposed b, ratios to own round-four bid and opponent round-four high."""
    b = np.asarray(b, dtype=np.float64)
    own4 = raw["own4"].astype(np.float64)
    h4 = raw["h4"].astype(np.float64)
    bad_own = own4 <= 0
    bad_h4 = h4 <= 0
    parts = _common_columns(raw) + [
        np.log1p(b / 1e6)[:, None],
        np.where(bad_own, 0.0, np.log(b / np.maximum(own4, 1.0)))[:, None],
        np.where(bad_h4, 0.0, np.log(b / np.maximum(h4, 1.0)))[:, None],
        ((own4 <= 1) & (b > 1)).astype(np.float64)[:, None],
        bad_own.astype(np.float64)[:, None],
        bad_h4.astype(np.float64)[:, None],
    ]
    x = np.column_stack(parts)
    assert x.shape[1] == len(Q_SPEC), x.shape
    return x
