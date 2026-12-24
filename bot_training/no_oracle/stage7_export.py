"""Stage-seven export of the locked round-five tree as an importable arena model.

The export keeps the frozen stage-five checkpoint (A1 median active bids, B's first four rounds and
round-five instrument rule) and adds the locked stage-seven tree of the selected kind (Q or I).
Verification uses the real arena import path (`auction_sim.arena.policy.import_checkpoint` +
`Policy`) and compares, decision by decision, the exported model with the reference loop logic
under the same median draws; checks that the mirror logic matches the actual stage-seven loop
decisions under their scene-derived draws; checks that a closed tree reproduces the frozen B
export bit for bit; and runs a small real arena `Runtime` evaluation.
"""
import argparse
from io import BytesIO
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

import stage7
import stage7_play
from stage5_export import arena_import
from stage7 import (FROZEN, OUT, TARGETS, load_agent, regular_appraisal_slot, sha256,
                    script_fingerprints, tool_at, tool_table, versions, write_json, write_once)
from stage7_features import I_SPEC, Q_SPEC, common_raw, ifeatures, qfeatures
from stage7_tree import TreePolicy
from train import observe, subset, update_memory
from model import Model
from stage2 import uniforms
from auction_engine import AuctionEnvironment

EXPORTS = OUT / "exports"


ADAPTER = r'''

import numpy as np

AuctionPolicy = Model


class Model(AuctionPolicy):
    """Arena adapter: frozen A1 median + B's first four rounds and round-five instrument rule,
    plus the locked stage-seven tree (Q round-five bid tree or I instrument trees).

    The numpy float64 feature and intervention arithmetic mirrors stage7_play.decide and
    stage7_features.py exactly, so an imported model takes the same decisions as the loop.
    """

    def __init__(self, config):
        super().__init__(config["variant"], config["components"], config["auxiliary"])
        self.stats[0].initialize_parameters(torch.zeros(1, 110))
        self.inference_mode = config.get("inference", "sample")
        self.debug = False
        rule = config.get("stage7") or {}
        self.s7_kind = rule.get("kind")
        self.features = [tuple(x) for x in rule.get("features", [])]
        self.trees = rule.get("trees", {})
        self.tools = rule.get("tools")
        self.regular = rule.get("regular")
        self.max_bid = 10 ** 9

    def initial_memory(self, size, device):
        return tuple(value.to(device) for value in self.memory(size))

    @staticmethod
    def _raw(obs):
        d = obs["dense"].numpy()
        bids = obs["bids"].numpy()
        players = obs["players"].numpy()
        items = obs["items"].numpy()
        owners = obs["owners"].numpy()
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

    @staticmethod
    def _common_columns(raw):
        h3 = raw["h3"].astype(np.float64)
        h4 = raw["h4"].astype(np.float64)
        own4 = raw["own4"].astype(np.float64)
        miss3 = h3 <= 0
        miss4 = h4 <= 0
        ratio_bad = miss3 | miss4
        log_ratio = np.where(ratio_bad, 0.0, np.log(np.maximum(h4, 1.0) / np.maximum(h3, 1.0)))
        return [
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

    def _ifeatures(self, raw, cand_fee, cand_type, cand_n, used_slots):
        visible = raw["visible"].astype(np.float64)
        missing = visible <= 0
        q_count = raw["quality"].sum(1).astype(np.float64)
        denom = np.where(missing, 1.0, visible)
        parts = self._common_columns(raw) + [
            np.log1p(np.asarray(cand_fee, dtype=np.float64) / 1e6)[:, None],
            np.asarray(cand_type, dtype=np.float64)[:, None],
            np.asarray(cand_n, dtype=np.float64)[:, None],
            np.asarray(used_slots, dtype=np.float64)[:, None],
            np.where(missing, 0.0, q_count / denom)[:, None],
            np.where(missing, 0.0, raw["known_count"].astype(np.float64) / denom)[:, None],
            missing.astype(np.float64)[:, None],
        ]
        x = np.column_stack(parts)
        assert x.shape[1] == len(self.features), x.shape
        return x

    def _qfeatures(self, raw, b):
        b = np.asarray(b, dtype=np.float64)
        own4 = raw["own4"].astype(np.float64)
        h4 = raw["h4"].astype(np.float64)
        bad_own = own4 <= 0
        bad_h4 = h4 <= 0
        parts = self._common_columns(raw) + [
            np.log1p(b / 1e6)[:, None],
            np.where(bad_own, 0.0, np.log(b / np.maximum(own4, 1.0)))[:, None],
            np.where(bad_h4, 0.0, np.log(b / np.maximum(h4, 1.0)))[:, None],
            ((own4 <= 1) & (b > 1)).astype(np.float64)[:, None],
            bad_own.astype(np.float64)[:, None],
            bad_h4.astype(np.float64)[:, None],
        ]
        x = np.column_stack(parts)
        assert x.shape[1] == len(self.features), x.shape
        return x

    def _tree_actions(self, key, x):
        tree = self.trees[key]
        node_root = tree["nodes"]
        actions = tree["leaf_actions"]
        x = np.asarray(x, dtype=np.float64)
        out = np.empty(len(x), dtype=object)
        counter = [0]

        def walk(node, idx):
            if node.get("leaf"):
                out[idx] = actions.get(str(counter[0]), "keep")
                counter[0] += 1
                return
            col = x[idx, node["feature"]]
            left = col <= node["threshold"] if node["op"] == "le" else col == node["threshold"]
            walk(node["left"], idx[left])
            walk(node["right"], idx[~left])

        walk(node_root, np.arange(len(x)))
        return out

    def _override(self, obs, state, action):
        instrument = obs["dense"][:, 1].bool()
        turn = obs["dense"][:, 2].long()
        final = action.clone()
        kind = self.s7_kind
        if kind is not None:
            inst = instrument.numpy()
            turns = turn.numpy()
            if kind == "Q":
                at8 = inst & (turns == 5)
                if bool(at8.any()):
                    rows = np.flatnonzero(at8)
                    chosen = action[rows].numpy().astype(np.int64)
                    d = obs["dense"][rows].numpy()
                    fees = d[:, 31:39]
                    ar = np.arange(len(rows))
                    fee = np.where(chosen > 0, fees[ar, np.maximum(chosen - 1, 0)], 0)
                    paid = (chosen > 0) & (fee > 0)
                    if bool(paid.any()):
                        final[rows[paid]] = torch.zeros(int(paid.sum()), dtype=torch.int64)
                at9 = (~inst) & (turns == 5)
                if bool(at9.any()):
                    rows = np.flatnonzero(at9)
                    chosen = action[rows].numpy().astype(np.int64)
                    minimum = obs["minimum"][rows].numpy().astype(np.int64)
                    active = (chosen > minimum) & (chosen > 0)
                    if bool(active.any()):
                        rows_a = rows[active]
                        b0 = chosen[active]
                        m = minimum[active]
                        raw_all = self._raw(obs)
                        raw = {key: value[rows] for key, value in raw_all.items()}
                        sel = np.flatnonzero(active)
                        sub = {key: value[sel] for key, value in raw.items()}
                        x = self._qfeatures(sub, b0)
                        acts = self._tree_actions("Q", x)
                        low = np.maximum(m, (20 * b0 + 20) // 21)
                        high = np.minimum(self.max_bid, (21 * b0) // 20)
                        new = b0.copy()
                        lower = (acts == "lower") & (low != b0)
                        raise_ = (acts == "raise") & (high != b0)
                        new = np.where(lower, low, np.where(raise_, high, new))
                        change = lower | raise_
                        if bool(change.any()):
                            final[rows_a[change]] = torch.from_numpy(new[change].astype(np.int64))
            elif kind == "I":
                at8 = inst & (turns == 5)
                if bool(at8.any()):
                    rows = np.flatnonzero(at8)
                    chosen = action[rows].numpy().astype(np.int64)
                    d = obs["dense"][rows].numpy()
                    fees = d[:, 31:39]
                    ar = np.arange(len(rows))
                    fee0 = np.where(chosen > 0, fees[ar, np.maximum(chosen - 1, 0)], 0).astype(np.int64)
                    paid = (chosen > 0) & (fee0 > 0)
                    kit = d[:, 5].astype(np.int64)
                    used = obs["used"][rows].numpy()
                    n = len(rows)
                    reg_slot = np.zeros(n, np.int64)
                    reg_ok = np.zeros(n, bool)
                    for k in range(n):
                        ent = self.regular[int(kit[k])]
                        if ent is not None:
                            rs = int(ent["slot"])
                            reg_slot[k] = rs
                            reg_ok[k] = (int(fees[k, rs - 1]) == int(ent["fee"]) and bool(d[k, 15 + rs - 1])
                                         and not bool(used[k, rs - 1]))
                    class_a = paid
                    class_b = (chosen == 0) & reg_ok
                    t_slot = np.where(class_a, chosen, np.where(class_b, reg_slot, 0)).astype(np.int64)
                    t_fee = np.where(t_slot > 0, fees[np.arange(n), np.maximum(t_slot - 1, 0)], 0).astype(np.int64)
                    raw_all = self._raw(obs)
                    raw = {kk: vv[rows] for kk, vv in raw_all.items()}
                    new = chosen.copy()
                    for c, key in ((1, "A"), (2, "B")):
                        idx = np.flatnonzero(class_a if c == 1 else class_b)
                        if not len(idx):
                            continue
                        sub = {kk: vv[idx] for kk, vv in raw.items()}
                        types = np.zeros(len(idx), np.int64)
                        ns = np.zeros(len(idx), np.int64)
                        for j, i in enumerate(idx):
                            if c == 1:
                                tool = self.tools[int(kit[i])][int(t_slot[i]) - 1]
                            else:
                                tool = self.regular[int(kit[i])]
                            types[j] = int(tool["kind_id"])
                            ns[j] = int(tool["n"])
                        x = self._ifeatures(sub, t_fee[idx], types, ns, used[idx].sum(1))
                        acts = self._tree_actions(key, x)
                        buy = acts == "buy"
                        new[idx] = np.where(buy, t_slot[idx], 0)
                    final[rows] = torch.from_numpy(new.astype(np.int64))
        memory = list(state)
        last = memory[2].clone()
        encoding = np.where(instrument.numpy(), final.numpy() / 8, np.log1p(final.numpy() / 1e6))
        last[:, 0] = torch.as_tensor(encoding, dtype=torch.float32)
        memory[2] = last
        return final, tuple(memory)

    def forward(self, obs, memory):
        if self.inference_mode == "median":
            draws = torch.rand((len(obs["dense"]), 4), device=obs["dense"].device).clamp(1e-7, 1 - 1e-7)
            action, state, latent, logp, entropy, value, _ = super().forward(
                obs, memory, uniforms=draws, inference="median")
        else:
            action, state, latent, logp, entropy, value, _ = super().forward(obs, memory)
        action, state = self._override(obs, state, action)
        result = dict(action=action, memory=state, log_prob=logp, entropy=entropy, value=value)
        if self.debug:
            result["latent"] = latent
        return result
'''


def rule_payload(fitrec, kind):
    tools_table, _ = tool_table()
    tools = [[dict(kind=t["kind"], kind_id=t["kind_id"], n=t["n"], target=t["target"], fee=t["fee"])
              for t in kit] for kit in tools_table]
    regular = []
    for kit in range(len(tools_table)):
        rs = regular_appraisal_slot(kit)
        if rs:
            tool = tool_at(kit, rs)
            regular.append(dict(slot=int(rs), fee=int(tool["fee"]), kind_id=int(tool["kind_id"]),
                                n=int(tool["n"])))
        else:
            regular.append(None)
    if kind == "Q":
        trees = {"Q": dict(nodes=fitrec["trees"]["Q"]["nodes"],
                           leaf_actions=fitrec["trees"]["Q"]["leaf_actions"])}
        spec = [list(x) for x in Q_SPEC]
    else:
        trees = {cls: dict(nodes=fitrec["trees"]["I"][cls]["nodes"],
                           leaf_actions=fitrec["trees"]["I"][cls]["leaf_actions"]) for cls in ("A", "B")}
        spec = [list(x) for x in I_SPEC]
    return dict(kind=kind, features=spec, trees=trees, tools=tools, regular=regular)


def export_one(weight, kind, fitrec, output):
    if output.exists():
        raise FileExistsError(f"{output} exists; stage-seven exports never overwrite an existing folder")
    from stage7 import WEIGHTS
    checkpoint = torch.load(WEIGHTS / f"C-{weight}-a1.pt", map_location="cpu", weights_only=True)
    config = {key: checkpoint[key] for key in ("variant", "components", "auxiliary")}
    config["inference"] = "median"
    config["stage7"] = rule_payload(fitrec, kind)
    output.mkdir(parents=True)
    source = Path(__file__).with_name("model.py").read_text(encoding="utf8")
    (output / "model.py").write_text(source + ADAPTER, encoding="utf8")
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf8")
    torch.save(checkpoint["model"], output / "weights.pt")
    return config


def reference_override(view, state, action, kind, ins, q):
    """Mirror of stage7_play.decide's target intervention built from stage7_features/TreePolicy."""
    instrument = view["dense"][:, 1].bool().numpy()
    turns = view["dense"][:, 2].long().numpy()
    chosen = action.numpy().astype(np.int64).copy()
    flags = {}
    if kind == "Q":
        at8 = instrument & (turns == 5)
        if bool(at8.any()):
            rows = np.flatnonzero(at8)
            d = view["dense"][rows].numpy()
            fees = d[:, 31:39]
            ar = np.arange(len(rows))
            fee0 = np.where(chosen[rows] > 0, fees[ar, np.maximum(chosen[rows] - 1, 0)], 0)
            paid = (chosen[rows] > 0) & (fee0 > 0)
            chosen[rows[paid]] = 0
            flags["paid_skipped"] = int(paid.sum())
            flags["free_kept"] = int(((chosen[rows] > 0)).sum())
        at9 = (~instrument) & (turns == 5)
        if bool(at9.any()):
            rows = np.flatnonzero(at9)
            b0 = chosen[rows].copy()
            minimum = view["minimum"].numpy()[rows].astype(np.int64)
            active = (b0 > minimum) & (b0 > 0)
            raw = common_raw(view)
            idx = rows[active]
            if len(idx):
                sub = {key: value[idx] for key, value in raw.items()}
                x = qfeatures(sub, b0[active])
                acts = q.actions(x)
                m = minimum[active]
                b = b0[active]
                low = np.maximum(m, (20 * b + 20) // 21)
                high = np.minimum(stage7.MAX_BID, (21 * b) // 20)
                flags = dict(flags, active=int(active.sum()), keep=int((acts == "keep").sum()),
                             lower=int((acts == "lower").sum()), raise_=int((acts == "raise").sum()),
                             clip_lower=int(((acts == "lower") & (low == b)).sum()),
                             clip_raise=int(((acts == "raise") & (high == b)).sum()))
                new = np.where(acts == "lower", low, np.where(acts == "raise", high, b))
                chosen[idx] = new
    elif kind == "I":
        at8 = instrument & (turns == 5)
        if bool(at8.any()):
            rows = np.flatnonzero(at8)
            d = view["dense"][rows].numpy()
            fees = d[:, 31:39]
            ar = np.arange(len(rows))
            slot = chosen[rows].copy()
            fee0 = np.where(slot > 0, fees[ar, np.maximum(slot - 1, 0)], 0).astype(np.int64)
            paid = (slot > 0) & (fee0 > 0)
            kit = d[:, 5].astype(np.int64)
            used = view["used"].numpy()[rows]
            reg_slot = np.zeros(len(rows), np.int64)
            reg_ok = np.zeros(len(rows), bool)
            for k in range(len(rows)):
                rs = regular_appraisal_slot(int(kit[k]))
                if rs > 0:
                    tool = tool_at(int(kit[k]), rs)
                    avail = bool(d[k, 15 + rs - 1])
                    reg_slot[k] = rs
                    reg_ok[k] = (fees[k, rs - 1] == tool["fee"]) and avail and (not bool(used[k, rs - 1]))
            class_a = paid
            class_b = (slot == 0) & reg_ok
            t_slot = np.where(class_a, slot, np.where(class_b, reg_slot, 0)).astype(np.int64)
            t_fee = np.where(t_slot > 0, fees[np.arange(len(rows)), np.maximum(t_slot - 1, 0)], 0).astype(np.int64)
            raw_all = common_raw(view)
            raw_rows = {kk: vv[rows] for kk, vv in raw_all.items()}
            has_regular = np.array([regular_appraisal_slot(int(k)) > 0 for k in kit], bool)
            flags = dict(flags, class_a=int(class_a.sum()), class_b=int(class_b.sum()),
                         regular_unavailable=int((has_regular & (~reg_ok)).sum()))
            new = slot.copy()
            for c, key in ((1, "A"), (2, "B")):
                idx = np.flatnonzero(class_a if c == 1 else class_b)
                if not len(idx):
                    continue
                sub = {kk: vv[idx] for kk, vv in raw_rows.items()}
                types = np.zeros(len(idx), np.int64)
                ns = np.zeros(len(idx), np.int64)
                for j, k in enumerate(idx):
                    tool = tool_at(int(kit[k]), int(t_slot[k]))
                    if tool is not None:
                        types[j] = tool["kind_id"]
                        ns[j] = tool["n"]
                x = ifeatures(sub, t_fee[idx], types, ns, used[idx].sum(1))
                acts = ins[key].actions(x)
                buy = acts == "buy"
                new[idx] = np.where(buy, t_slot[idx], 0)
                flags[f"class_{key}_buy"] = int(buy.sum())
                flags[f"class_{key}_skip"] = int((~buy).sum())
            chosen[rows] = new
    memory = list(state)
    last = memory[2].clone()
    encoding = np.where(instrument, chosen / 8, np.log1p(chosen / 1e6))
    last[:, 0] = torch.as_tensor(encoding, dtype=torch.float32)
    memory[2] = last
    return torch.from_numpy(chosen), tuple(memory), flags


@torch.inference_mode()
def collect_states(weight, kind, trees, per_group=256):
    """Drive live internal games with the reference loop and record target decision states."""
    base = f"C-{weight}-a1"
    target = stage7_play.Target(kind, base=base, trees=trees)
    states = []
    for group in range(4):
        seeds = stage7.scene_seeds("dev", group, per_group)
        games = np.repeat(seeds, 4, axis=0)
        seats = np.arange(len(games)) % 4
        lineups = stage7.lineups_for(dict(kind="internal", phase="dev", group=group), 0, len(games))
        env = AuctionEnvironment(len(games))
        obs = env.reset_sparse(seed_pairs=games[:, :2].tolist())
        memory = Model.memory(len(games) * 4)
        assigned = stage7_play.layout(seats, lineups)
        linear = np.zeros(len(games), bool)
        for step in range(11):
            active_mask = obs["dense"][:, :, 0].astype(bool).ravel()
            if not active_mask.any():
                break
            tgt = assigned["target"]
            act = tgt[active_mask[tgt]]
            if len(act):
                rows, cols = divmod(act, 4)
                view = observe(obs, act)
                prev = subset(memory, act)
                actions, new_memory, _ = stage7_play.decide(obs, memory, games, step, assigned, target, linear)
                ref_action = actions.ravel()[act].copy()
                ref_state = subset(new_memory, act)
                states.append(dict(view=view, prev=prev, step=int(step), scene=games[rows, 2].copy(),
                                   seats=cols.astype(np.int64), ref_action=ref_action, ref_state=ref_state,
                                   synthetic=False))
            else:
                actions, new_memory, _ = stage7_play.decide(obs, memory, games, step, assigned, target, linear)
            memory = new_memory
            obs, reward, done, _ = env.step_sparse(actions)
            if done.all():
                break
    # Forced round-six tie synthetic state so the step-10 path is covered.
    env6 = AuctionEnvironment(16)
    obs6 = env6.reset_sparse(seed_pairs=[(11 + i, 23 + i) for i in range(16)])
    for step in range(10):
        acts = np.zeros((16, 4), np.int64) if step % 2 == 0 else np.full((16, 4), 100, np.int64)
        obs6, _, _, _ = env6.step_sparse(acts)
    act = np.flatnonzero(obs6["dense"][:, :, 0].astype(bool).ravel())
    if len(act):
        rows, cols = divmod(act, 4)
        states.append(dict(view=observe(obs6, act), prev=Model.memory(16 * 4)[0:0] if False else None,
                           step=10, scene=np.array([11 + int(r) for r in rows], dtype=np.uint64),
                           seats=cols.astype(np.int64), ref_action=None, ref_state=None, synthetic=True))
    return states


def _mem_equal(a, b):
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


@torch.inference_mode()
def verify_one(weight, kind, fitrec, output, frozen):
    policy = arena_import(output)
    exported = policy.model
    exported.debug = True
    base_model = load_agent(f"C-{weight}-a1")
    ins, q, _ = _trees(fitrec)
    trees = {"Q": q} if kind == "Q" else ins
    states = collect_states(weight, kind, trees)
    # fix synthetic memory with correct batch size
    for st in states:
        if st["synthetic"]:
            st["prev"] = Model.memory(len(st["view"]["dense"]))
    coverage = {}
    def bump(key, value):
        coverage[key] = coverage.get(key, 0) + int(value)

    checked = mirror_checked = 0
    for k, st in enumerate(states):
        view, prev, step, seats = st["view"], st["prev"], st["step"], st["seats"]
        n = len(view["dense"])
        token = int(torch.randint(0, 2 ** 31 - 1, (1,), generator=torch.Generator().manual_seed(7001 + k)).item())
        torch.manual_seed(token)
        out = exported(view, prev)
        torch.manual_seed(token)
        draws = torch.rand((n, 4)).clamp(1e-7, 1 - 1e-7)
        action0, state0, *_ = base_model(view, prev, uniforms=draws, inference="median", describe=True)
        action_ref, state_ref, flags = reference_override(view, state0, action0, kind, ins, q)
        assert torch.equal(out["action"], action_ref), f"{weight} {kind} exported action differs at state {k}"
        assert _mem_equal(out["memory"], state_ref), f"{weight} {kind} exported memory differs at state {k}"
        checked += n
        if not st["synthetic"]:
            # mirror logic must also match the actual stage-seven loop decision with its scene draws
            draws_scene = uniforms(st["scene"], seats, step)
            action_s, state_s, *_ = base_model(view, prev, uniforms=torch.from_numpy(draws_scene),
                                               inference="median", describe=True)
            action_m, state_m, flags = reference_override(view, state_s, action_s, kind, ins, q)
            assert np.array_equal(action_m.numpy().astype(np.int64), st["ref_action"]), \
                f"{weight} {kind} mirror differs from stage7 loop at state {k} step {step}"
            assert _mem_equal(state_m, st["ref_state"]), f"{weight} {kind} mirror memory differs at state {k}"
            mirror_checked += n
        # coverage from the loop-matched reference action
        inst = view["dense"][:, 1].bool().numpy()
        turn = view["dense"][:, 2].long().numpy()
        chosen = action_ref.numpy().astype(np.int64)
        if bool(inst.any()):
            bump("instrument_states", inst.sum())
            bump("instrument_use_tool", ((chosen > 0) & inst).sum())
            bump("instrument_skip", ((chosen == 0) & inst).sum())
            at5 = inst & (turn == 5)
            if bool(at5.any()):
                d = view["dense"].numpy()[at5]
                fees = d[:, 31:39]
                a5 = chosen[at5]
                ar = np.arange(len(a5))
                fee5 = np.where(a5 > 0, fees[ar, np.maximum(a5 - 1, 0)], 0)
                bump("round5_instrument_states", len(a5))
                paid_skipped = (flags.get("paid_skipped", 0) if kind == "Q"
                                else flags.get("class_a", 0) - flags.get("class_A_buy", 0))
                bump("round5_paid_proposed_skipped", paid_skipped)
                bump("round5_free_tool_used", ((a5 > 0) & (fee5 == 0)).sum())
                bump("round5_paid_tool_bought", ((a5 > 0) & (fee5 > 0)).sum())
                bump("round5_skip_kept", (a5 == 0).sum())
                if kind == "I":
                    bump("class_A", flags.get("class_a", 0))
                    bump("class_B", flags.get("class_b", 0))
                    bump("regular_tool_unavailable_or_used", flags.get("regular_unavailable", 0))
                    bump("class_A_buy", flags.get("class_A_buy", 0))
                    bump("class_A_skip", flags.get("class_A_skip", 0))
                    bump("class_B_buy", flags.get("class_B_buy", 0))
                    bump("class_B_skip", flags.get("class_B_skip", 0))
        if bool((~inst).any()):
            bid = ~inst
            b = chosen[bid]
            minimum = view["minimum"].numpy()[bid].astype(np.int64)
            t = turn[bid]
            bump("bid_states", bid.sum())
            bump("pass_bid", (b == 0).sum())
            bump("minimum_bid", ((b > 0) & (b == minimum)).sum())
            bump("active_bid", ((b > minimum) & (b > 0)).sum())
            bump("round6", (t == 6).sum())
            if kind == "Q":
                ch = flags
                bump("q_active", ch.get("active", 0))
                bump("q_keep", ch.get("keep", 0))
                bump("q_lower", ch.get("lower", 0))
                bump("q_raise", ch.get("raise_", 0))
                bump("q_clip_lower", ch.get("clip_lower", 0))
                bump("q_clip_raise", ch.get("clip_raise", 0))
    # closed tree must reproduce the frozen B export bit for bit on every collected state
    with tempfile.TemporaryDirectory() as tmp:
        closed_dir = Path(tmp) / f"C-{weight}-closed"
        payload = rule_payload(fitrec, kind)
        if kind == "Q":
            payload["trees"]["Q"]["leaf_actions"] = {k: "keep" for k in payload["trees"]["Q"]["leaf_actions"]}
        else:
            for cls in ("A", "B"):
                payload["trees"][cls]["leaf_actions"] = {k: "skip" for k in payload["trees"][cls]["leaf_actions"]}
        from stage7 import WEIGHTS
        checkpoint = torch.load(WEIGHTS / f"C-{weight}-a1.pt", map_location="cpu", weights_only=True)
        config = {key: checkpoint[key] for key in ("variant", "components", "auxiliary")}
        config["inference"] = "median"
        config["stage7"] = payload
        closed_dir.mkdir()
        (closed_dir / "model.py").write_text((output / "model.py").read_text(encoding="utf8"), encoding="utf8")
        (closed_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf8")
        torch.save(checkpoint["model"], closed_dir / "weights.pt")
        closed = arena_import(closed_dir).model
        frozen_policy = arena_import(frozen).model
        closed_checked = 0
        for k, st in enumerate(states):
            n = len(st["view"]["dense"])
            token = int(torch.randint(0, 2 ** 31 - 1, (1,), generator=torch.Generator().manual_seed(9001 + k)).item())
            torch.manual_seed(token)
            out_closed = closed(st["view"], st["prev"])
            torch.manual_seed(token)
            out_frozen = frozen_policy(st["view"], st["prev"])
            assert torch.equal(out_closed["action"], out_frozen["action"]), f"closed {kind} differs from B action at {k}"
            assert _mem_equal(out_closed["memory"], out_frozen["memory"]), f"closed {kind} differs from B memory at {k}"
            closed_checked += n
    # synthetic clipping and boundary checks of the exported override
    synthetic = {}
    if kind == "Q":
        synthetic = synthetic_checks(exported, base_model, fitrec, int(states[0]["view"]["dense"].shape[1]))
    runtime = runtime_check(output, weight)
    frozen_runtime = runtime_check(frozen, weight)
    return dict(kind=kind, weight=weight, inference="median", arena_import=True, model_py_sha256=sha256(output / "model.py"),
                config_sha256=sha256(output / "config.json"), weights_sha256=sha256(output / "weights.pt"),
                checked_decisions=int(checked), mirror_checked_decisions=int(mirror_checked),
                closed_tree_reproduces_B_decisions=int(closed_checked), coverage=coverage, synthetic=synthetic,
                runtime=runtime, frozen_B_runtime=frozen_runtime)


def synthetic_checks(exported, base_model, fitrec, dense_width):
    """Directed Q states: clipped lower / clipped raise stay at b; real lower changes the bid."""
    result = {}
    n = 3
    dense = torch.zeros((n, dense_width), dtype=torch.float32)
    dense[:, 1] = 0.0
    dense[:, 2] = 5.0
    dense[:, 4] = torch.tensor([6.0, 0.0, 6.0])   # role: 6 -> lower leaf; 0 -> raise leaf when log_b > threshold
    dense[:, 5] = 0.0
    bids = torch.zeros((n, 4, 4), dtype=torch.int64)
    bids[:, 3, 0] = torch.tensor([5, 10 ** 9, 1000], dtype=torch.int64)
    bids[0, 3, 1] = 1      # role 6, b=5, log(b/h4)>0.0635 -> lower leaf, low clips to 5
    bids[1, 3, 1] = 0      # role 0, log b > 0.577 -> raise leaf, high clips to 1e9
    bids[2, 3, 1] = 900    # role 6, b=1000, h4=900 -> lower leaf, low = 953
    obs = dict(dense=dense, bids=bids, players=torch.zeros((n, 4, 2)),
               items=torch.zeros((0, 8)), owners=torch.zeros(0, dtype=torch.int64),
               used=torch.zeros((n, 8), dtype=torch.int64), minimum=torch.ones(n, dtype=torch.int64))
    action = torch.tensor([5, 10 ** 9, 1000], dtype=torch.int64)
    raw = exported._raw(obs)
    acts = exported._tree_actions("Q", exported._qfeatures(raw, action.numpy()))
    result["synthetic_tree_actions"] = [str(a) for a in acts]
    assert result["synthetic_tree_actions"] == ["lower", "raise", "lower"]
    state = (torch.zeros(n, 64), torch.zeros(n, 3, 16), torch.zeros(n, 2))
    final, mem = exported._override(obs, state, action)
    result["clipped_lower_stays"] = bool(int(final[0]) == 5)
    result["clipped_raise_stays"] = bool(int(final[1]) == 10 ** 9)
    result["real_lower_value"] = int(final[2])
    result["real_lower_expected"] = int((20 * 1000 + 20) // 21)
    assert result["clipped_lower_stays"] and result["clipped_raise_stays"]
    assert result["real_lower_value"] == result["real_lower_expected"]
    return result


def runtime_check(folder, weight):
    """Small real arena Runtime evaluation of an exported folder against builtin opponents."""
    from auction_sim.arena.policy import import_checkpoint
    from auction_sim.arena.runner import Runtime
    with tempfile.TemporaryDirectory() as tmp:
        snap = Path(tmp) / "snapshot.pt"
        snap.write_bytes(import_checkpoint(folder, 27, folder / "weights.pt", resume=False))
        specs = {"cand": {"folder": str(folder), "weights": str(snap), "seed": 27},
                 "estimate": {"builtin": "estimate"}, "fixed": {"builtin": "fixed"}}
        runtime = Runtime(specs)
        lineups = []
        for rep in range(8):
            for seat in range(4):
                row = ["estimate", "fixed", "estimate"]
                row.insert(seat, "cand")
                lineups.append(tuple(row))
        records = list(runtime.run(lineups, seed=202612227901, train_ids=set(), parallel=32))
        nets = [float(rec["net"][list(rec["players"]).index("cand")]) for rec in records]
        return dict(rooms=len(records), candidate_games=len(nets), mean_net=float(np.mean(nets)),
                    winner_candidate_share=float(np.mean([rec["winner"] == list(rec["players"]).index("cand")
                                                          for rec in records])))


def _trees(fitrec):
    ins = {cls: TreePolicy(fitrec["trees"]["I"][cls], "skip") for cls in ("A", "B")}
    q = TreePolicy(fitrec["trees"]["Q"], "keep")
    return ins, q, fitrec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    lock = json.loads((OUT / "lock.json").read_text())
    if lock["external_mode"] != "selected":
        print("export skipped: no candidate passed review", flush=True)
        return
    kind = lock["selected_kind"]
    fitrec = json.loads((OUT / "fit" / "fit.json").read_text())
    EXPORTS.mkdir(parents=True, exist_ok=True)
    record = dict(selected_kind=kind, locked=lock["locked"], lock_fingerprint=sha256(OUT / "lock.json"),
                  fit_fingerprint=sha256(OUT / "fit" / "fit.json"), exports={},
                  scripts=script_fingerprints(), versions=versions())
    for weight in TARGETS:
        name = f"C-{weight}-a1-enhanced-{kind}7"
        output = EXPORTS / name
        frozen = FROZEN / f"C-{weight}-a1-enhanced-I5-always"
        if not output.exists():
            export_one(weight, kind, fitrec, output)
        report = verify_one(weight, kind, fitrec, output, frozen)
        report["folder"] = str(output.relative_to(stage7.ROOT))
        report["source_checkpoint"] = f"C-{weight}-a1"
        record["exports"][name] = report
        print("export verified", name, report["checked_decisions"], report["coverage"],
              "closed", report["closed_tree_reproduces_B_decisions"], "runtime", report["runtime"]["mean_net"],
              flush=True)
    write_json(EXPORTS / "verify.json", record)
    print("export complete", flush=True)


if __name__ == "__main__":
    main()
