"""Stage-seven depth <= 2 policy trees (I and Q) with split selection and leaf action locking.

Training rows are triggered original games (a tree's class).  Each of the eight strata
(two frozen weights x four opponent groups) carries total weight 1/8 in the combined gain and
within a stratum every original game is equal, with the original-game count as denominator
(1 / (8 * 32768) per triggered game).  Split selection only uses the tree-building set; leaf
actions are decided separately on the independent action-decision set and its fingerprints.
"""
import numpy as np

from stage7 import N_LAYER, SUPPORT_LAYER, SUPPORT_SCENES, write_json  # noqa: F401


def _support_ok(mask, weight, group, scene):
    """Each child/leaf needs >=256 distinct scenes per weight and >=32 rows per weight-group.

    Scene indices are local to each opponent group (each group draws its own independent
    stream), so distinct scenes are (group, scene) pairs, not the bare scene index.
    """
    for w in (0, 1):
        mw = mask & (weight == w)
        if len(np.unique(_scene_keys(group[mw], scene[mw]))) < SUPPORT_SCENES:
            return False
        for g in range(4):
            if int((mw & (group == g)).sum()) < SUPPORT_LAYER:
                return False
    return True


def _candidates(x, kind, values_cache, thresholds_cache, f):
    if kind == "cont":
        return [("le", t) for t in thresholds_cache[f]]
    if kind == "bin":
        return [("le", 0.5)]
    if kind == "cat":
        return [("eq", v) for v in values_cache[f]]
    raise ValueError(kind)


def _left_mask(xf, op, value):
    if op == "le":
        return xf <= value
    return xf == value


def _split_masks(x, f, op, value):
    left = _left_mask(x[:, f], op, value)
    return left, ~left


def fit_tree(x, d, spec, weight, group, scene, max_depth=2):
    """Fit split structure on the tree-building set.  d columns are action gains vs B (column 0 = B)."""
    x = np.asarray(x, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    n = len(x)
    thresholds_cache, values_cache = {}, {}
    for f, (name, kind) in enumerate(spec):
        if kind == "cont":
            thresholds_cache[f] = sorted(set(float(t) for t in np.quantile(x[:, f], (0.25, 0.5, 0.75))))
        elif kind == "cat":
            values_cache[f] = sorted(set(float(v) for v in np.unique(x[:, f])))
    all_mask = np.ones(n, bool)

    scale = 8.0 * N_LAYER

    def node(mask, depth):
        raw_parent = max(0.0, float(d[mask].sum(0).max()))
        parent = raw_parent / scale
        if depth >= max_depth or int(mask.sum()) == 0:
            return dict(leaf=True, rows=int(mask.sum()), value=parent)
        best = None
        for f, (name, kind) in enumerate(spec):
            for op, value in _candidates(x, kind, values_cache, thresholds_cache, f):
                lm, rm = _split_masks(x, f, op, value)
                lm &= mask
                rm &= mask
                if not lm.any() or not rm.any():
                    continue
                if not _support_ok(lm, weight, group, scene) or not _support_ok(rm, weight, group, scene):
                    continue
                val_l = max(0.0, float(d[lm].sum(0).max()))
                val_r = max(0.0, float(d[rm].sum(0).max()))
                gain = val_l + val_r - raw_parent
                if gain > 0 and (best is None or gain > best["gain"]):
                    best = dict(f=f, name=name, kind=kind, op=op, value=float(value), gain=float(gain),
                                left_mask=lm, right_mask=rm, value_left=val_l, value_right=val_r)
        if best is None:
            return dict(leaf=True, rows=int(mask.sum()), value=parent)
        left = node(best["left_mask"], depth + 1)
        right = node(best["right_mask"], depth + 1)
        return dict(leaf=False, depth=depth, feature=best["f"], feature_name=best["name"], kind=best["kind"],
                    op=best["op"], threshold=best["value"], rows=int(mask.sum()), value=parent,
                    increment=best["gain"] / scale, value_left=best["value_left"] / scale,
                    value_right=best["value_right"] / scale, left=left, right=right)

    return node(all_mask, 0)


def leaf_ids(tree, spec, x):
    """Leaf index (full DFS order) for each row of x.

    Every leaf node receives its DFS index even when this batch of rows routes no row to it,
    so leaf indices are identical for a single row, a chunk, or the full fitting dataset.
    """
    x = np.asarray(x, dtype=np.float64)
    leaves = np.zeros(len(x), np.int64)
    counter = [0]

    def walk(node, mask):
        if node["leaf"]:
            leaves[mask] = counter[0]
            counter[0] += 1
            return
        lm, rm = _split_masks(x, node["feature"], node["op"], node["threshold"])
        walk(node["left"], mask & lm)
        walk(node["right"], mask & rm)

    walk(tree, np.ones(len(x), bool))
    return leaves, counter[0]


def _scene_keys(group, scene):
    group = np.asarray(group, np.int64)
    scene = np.asarray(scene, np.int64)
    return group * (int(scene.max(initial=0)) + 1) + scene


def leaf_report(mask, d, actions, weight, group, scene, mech=None):
    """Per-leaf gain figures on the action-decision set."""
    n = len(mask)

    def gain_w(w):
        m = mask & (weight == w)
        return d[m].sum(0) / (4.0 * N_LAYER)

    gw = {w: gain_w(w) for w in (0, 1)}
    per_group = {w: np.array([d[mask & (weight == w) & (group == g)].sum(0) / N_LAYER for g in range(4)])
                 for w in (0, 1)}
    rows = np.flatnonzero(mask)
    report = dict(rows=int(mask.sum()), support_ok=bool(_support_ok(mask, weight, group, scene)),
                  gain_by_weight={str(w): gw[w].tolist() for w in (0, 1)},
                  group_gain={str(w): per_group[w].tolist() for w in (0, 1)},
                  actions={})
    combined = 0.5 * (gw[0] + gw[1])
    keys = None
    inv = None
    if len(rows):
        keys = _scene_keys(group[rows], scene[rows])
        _, inv = np.unique(keys, return_inverse=True)
    for ai, action in enumerate(actions):
        if ai == 0:
            continue
        contrib = None
        if len(rows):
            contrib = np.bincount(inv, weights=d[rows, ai] / (8.0 * N_LAYER))
        max_scene = float(contrib.max()) if contrib is not None and len(contrib) else 0.0
        positive_groups = {str(w): int((per_group[w][:, ai] > 0).sum()) for w in (0, 1)}
        mech_mean = float(mech[mask].sum() / (8.0 * N_LAYER)) if mech is not None else None
        eligible = bool(report["support_ok"] and gw[0][ai] > 0 and gw[1][ai] > 0
                        and positive_groups["0"] >= 3 and positive_groups["1"] >= 3
                        and float(combined[ai] - max_scene) > 0)
        if mech is not None:
            eligible = bool(eligible and mech_mean is not None and mech_mean > 0)
        report["actions"][action] = dict(combined_gain=float(combined[ai]), gain_w0=float(gw[0][ai]),
                                         gain_w1=float(gw[1][ai]), positive_groups=positive_groups,
                                         max_scene_contribution=max_scene,
                                         without_max_scene=float(combined[ai] - max_scene),
                                         mechanism_mean=mech_mean, eligible=eligible)
    return report


# ------------------------------------------------------------------ policy tree wrapper

class TreePolicy:
    """Loaded stage-seven tree: feature spec, split nodes and locked leaf actions."""

    def __init__(self, record, default):
        self.spec = [tuple(s) for s in record["spec"]]
        self.nodes = record["nodes"]
        self.leaf_actions = {str(k): v for k, v in record["leaf_actions"].items()}
        self.default = default

    def leaf_ids(self, x):
        leaves, _ = leaf_ids(self.nodes, self.spec, x)
        return leaves

    def actions(self, x):
        x = np.asarray(x, dtype=np.float64)
        if len(x) == 0:
            return np.array([], dtype=object)
        leaves = self.leaf_ids(x)
        return np.array([self.leaf_actions.get(str(int(l)), self.default) for l in leaves], dtype=object)

    def record(self):
        return dict(spec=[list(s) for s in self.spec], nodes=self.nodes, leaf_actions=self.leaf_actions)


def decide_leaf_actions(tree, spec, x, d, actions, weight, group, scene, mech=None):
    """Lock each leaf action on the action-decision set; ties and failures keep B (action index 0)."""
    leaves, n_leaves = leaf_ids(tree, spec, x)
    leaf_actions, diagnostics = {}, {}
    for leaf in range(n_leaves):
        mask = leaves == leaf
        rep = leaf_report(mask, d, actions, weight, group, scene, mech=mech)
        diagnostics[str(leaf)] = rep
        eligible = [(ai, rep["actions"][act]["combined_gain"]) for ai, act in enumerate(actions)
                    if ai > 0 and rep["actions"][act]["eligible"]]
        if not eligible:
            leaf_actions[str(leaf)] = actions[0]
            continue
        best_val = max(value for _, value in eligible)
        best = [actions[ai] for ai, value in eligible if value == best_val]
        leaf_actions[str(leaf)] = best[0] if len(best) == 1 else actions[0]
    return leaf_actions, diagnostics


def predict(tree, spec, x):
    """Leaf action name for each row (tree['leaf_actions'] must be set)."""
    leaves, _ = leaf_ids(tree, spec, x)
    mapping = tree.get("leaf_actions", {})
    return np.array([mapping.get(str(int(l)), "skip") for l in leaves], dtype=object)
