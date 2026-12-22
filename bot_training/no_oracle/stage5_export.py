"""Export stage-five C weights for the arena and verify them against the original training checkpoints.

The stage-four self-test built its reference from a default-initialised Policy and then copied
the exported parameters into it, so it could only compare a model with itself. Here the
reference is loaded from the training checkpoint that the export was made from, and both
networks see the same real decision inputs under the same torch seed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from model import Model as BaseModel
from stage4_export import ADAPTER, compare_tensors, export
from stage5 import (BATCHES, CANDIDATES, OUT, agent_name, checkpoint_path, load_agent, sha256,
                    weight_fingerprint, write_json)
from train import ROOT, observe, subset
from auction_engine import AuctionEnvironment

EXPORTS = OUT / "exports"


def arena_import(output):
    """Load an export folder the way the arena does: normalize weights.pt, then build the policy."""
    from io import BytesIO
    from auction_sim.arena.policy import Policy, import_checkpoint
    dump = import_checkpoint(output, 27, output / "weights.pt", resume=False)
    return Policy(output, 27, weights=BytesIO(dump), clone=True)

ENHANCED_ADAPTER = '''

import numpy as np

AuctionPolicy = Model


class Model(AuctionPolicy):
    """Arena adapter: median active-bid inference plus one detachable single-action intervention.

    The intervention mirrors bot_training/no_oracle/stage5_play.py with the same numpy float64
    arithmetic, so an imported model takes exactly the decisions of the evaluation loop.
    """

    def __init__(self, config):
        super().__init__(config["variant"], config["components"], config["auxiliary"])
        self.stats[0].initialize_parameters(torch.zeros(1, 110))
        self.inference_mode = config.get("inference", "sample")
        self.debug = False
        rule = config.get("intervention")
        self.kind = rule["kind"] if rule else None
        self.mode = rule["mode"] if rule else None
        self.gain = None
        if rule and "mean" in rule:
            self.gain = dict(mean=np.asarray(rule["mean"], dtype=np.float64), scale=np.asarray(rule["scale"], dtype=np.float64),
                             binary=np.asarray(rule["binary"], dtype=bool), weight=np.asarray(rule["weight"], dtype=np.float64),
                             intercept=float(rule["intercept"]))

    def initial_memory(self, size, device):
        return tuple(value.to(device) for value in self.memory(size))

    @staticmethod
    def money(value):
        return np.log1p(np.maximum(value, 0) / 1e6)

    def override(self, obs, state, action):
        instrument = obs["dense"][:, 1].bool()
        turn = obs["dense"][:, 2].long()
        final = action.clone()
        if self.kind is not None:
            at = (~instrument) & (turn == 3) if self.kind == "P3" else instrument & (turn == int(self.kind[1]))
            if bool(at.any()):
                rows = torch.nonzero(at).squeeze(1)
                chosen = action[rows].numpy()
                d = obs["dense"][rows].numpy()
                minimum = obs["minimum"][rows].numpy()
                if self.kind == "P3":
                    marked = chosen > minimum
                    replacement = minimum
                else:
                    fees = d[:, 31:39]
                    fee = np.where(chosen > 0, fees[np.arange(len(rows)), np.maximum(chosen - 1, 0)], 0)
                    marked = (chosen > 0) & (fee > 0)
                    replacement = np.zeros(len(rows), np.int64)
                index = np.flatnonzero(marked)
                if len(index):
                    rows_i, d_i, chosen_i = rows[index], d[index], chosen[index]
                    turn_i = d_i[:, 2].astype(int)
                    history = obs["bids"][rows_i].numpy()
                    players = obs["players"][rows_i].numpy()
                    at_i = np.arange(len(index))
                    high = history[at_i, turn_i - 2, 1:].max(1) if turn_i.min() >= 2 else np.zeros(len(index), np.int64)
                    common = np.column_stack((state[0][rows_i].numpy(), d_i[:, 6], d_i[:, 59], self.money(d_i[:, 67]),
                                              d_i[:, 60:66], players[:, :, 1].sum(1), self.money(high), high == 0))
                    if self.kind == "P3":
                        extra = np.column_stack((self.money(chosen_i), self.money(minimum[index]), (chosen_i - high) / 1e6))
                    else:
                        fee_i = d_i[:, 31:39][at_i, np.maximum(chosen_i - 1, 0)]
                        extra = np.column_stack((chosen_i / 8, self.money(fee_i), d_i[:, 5] / 12, obs["used"][rows_i].numpy()))
                    x = np.column_stack((common, extra))
                    if self.mode == "always":
                        take = np.ones(len(index), bool)
                    else:
                        z = (x - self.gain["mean"]) / self.gain["scale"]
                        z = np.where(self.gain["binary"], x, z)
                        take = (z @ self.gain["weight"] + self.gain["intercept"]) > 0
                    pick = index[take]
                    final[rows[pick]] = torch.from_numpy(replacement[pick])
        memory = list(state)
        last = memory[2].clone()
        encoding = np.where(instrument.numpy(), final.numpy() / 8, np.log1p(final.numpy() / 1e6))
        last[:, 0] = torch.as_tensor(encoding, dtype=torch.float32)
        memory[2] = last
        return final, tuple(memory)

    def forward(self, obs, memory):
        if self.inference_mode == "median":
            draws = torch.rand((len(obs["dense"]), 4), device=obs["dense"].device).clamp(1e-7, 1 - 1e-7)
            action, state, latent, logp, entropy, value, _ = super().forward(obs, memory, uniforms=draws, inference="median")
        else:
            action, state, latent, logp, entropy, value, _ = super().forward(obs, memory)
        action, state = self.override(obs, state, action)
        result = dict(action=action, memory=state, log_prob=logp, entropy=entropy, value=value)
        if self.debug:
            result["latent"] = latent
        return result
'''


def collect_states(seeds=(2026122101, 2026122102)):
    """Real decision views driven by a stage-four A1 policy, plus a forced round-six view."""
    states = []
    env = AuctionEnvironment(128)
    model = load_agent("C-6121801-a1")
    for seed in seeds:
        torrent = torch.Generator()
        torrent.manual_seed(seed)
        pairs = [(int(torch.randint(0, 2 ** 62, (1,), generator=torrent).item()),
                  int(torch.randint(0, 2 ** 62, (1,), generator=torrent).item())) for _ in range(128)]
        obs = env.reset_sparse(seed_pairs=pairs)
        memory = BaseModel.memory(128 * 4)
        for step in range(11):
            active = obs["dense"][:, :, 0].astype(bool).ravel()
            indices = np.flatnonzero(active)
            if not len(indices):
                break
            view = observe(obs, indices)
            seats = torch.from_numpy(indices)
            previous = subset(memory, seats)
            with torch.no_grad():
                draws = torch.rand((len(indices), 4)).clamp(1e-7, 1 - 1e-7)
                action, state, *_ = model(view, previous, uniforms=draws, inference="median")
            memory = tuple(m.index_copy(0, seats, s) for m, s in zip(memory, state))
            states.append((view, previous))
            actions = np.zeros(128 * 4, dtype=np.int64)
            actions[indices] = action.numpy()
            obs, _, done, _ = env.step_sparse(actions.reshape(128, 4))
            if done.all():
                break
    # Forced tie through round five so the round-six decision path is exercised.
    env6 = AuctionEnvironment(16)
    obs = env6.reset_sparse(seed_pairs=[(11 + i, 23 + i) for i in range(16)])
    for step in range(10):
        actions = np.zeros((16, 4), dtype=np.int64) if step % 2 == 0 else np.ones((16, 4), dtype=np.int64)
        obs, _, _, _ = env6.step_sparse(actions)
    indices = np.flatnonzero(obs["dense"][:, :, 0].astype(bool).ravel())
    if len(indices):
        view = observe(obs, indices)
        states.append((view, subset(BaseModel.memory(16 * 4), torch.from_numpy(indices))))
    return states


def verify(output, checkpoint, inference):
    """Compare the arena-imported policy with the checkpoint it came from, decision by decision."""
    import sys
    policy = arena_import(output)
    exported = policy.model
    exported.debug = True
    config = policy.config
    reference = load_agent(checkpoint.stem)
    reference.debug = True
    assert config["inference"] == inference
    states = collect_states()
    coverage = dict(skip_tool=False, use_tool=False, pass_bid=False, minimum_bid=False,
                    active_bid=False, round6=False)
    checked = 0
    for view, memory in states:
        dense = view["dense"]
        instrument = dense[:, 1].bool()
        turn = dense[:, 2].long()
        token = int(torch.randint(0, 2 ** 31 - 1, (1,), generator=torch.Generator().manual_seed(991 + checked)).item())
        torch.manual_seed(token)
        with torch.inference_mode():
            out = exported(view, memory)
        torch.manual_seed(token)
        with torch.inference_mode():
            if inference == "sample":
                # The adapter samples from the global torch stream; mirror that call exactly.
                ref = reference(view, memory)
            else:
                draws = torch.rand((len(dense), 4)).clamp(1e-7, 1 - 1e-7)
                ref = reference(view, memory, uniforms=draws, inference=inference)
            ref_action, ref_state, ref_latent, ref_logp, ref_entropy, ref_value = ref[:6]
        action = out["action"]
        assert torch.equal(action, ref_action), "exported action differs from the training checkpoint"
        assert compare_tensors(out["memory"], ref_state), "exported memory differs"
        assert compare_tensors(out["latent"], ref_latent), "exported branch/latent differs"
        torch.testing.assert_close(out["log_prob"], ref_logp, atol=0, rtol=0)
        torch.testing.assert_close(out["value"], ref_value, atol=0, rtol=0)
        for i in range(len(action)):
            a = int(action[i])
            if bool(instrument[i]):
                coverage["use_tool"] |= a > 0
                coverage["skip_tool"] |= a == 0
            else:
                minimum = int(view["minimum"][i])
                coverage["round6"] |= int(turn[i]) == 6
                coverage["pass_bid"] |= a == 0
                coverage["minimum_bid"] |= a == minimum
                coverage["active_bid"] |= a > minimum
        checked += len(action)
    with torch.inference_mode():
        _, decided = policy.decide(*states[0])
    assert decided["action"].shape == (len(states[0][0]["dense"]),)
    assert decided["action"].dtype == torch.int64
    # The exported parameters must be byte-identical tensors to the checkpoint's.
    saved = torch.load(output / "weights.pt", map_location="cpu", weights_only=True)
    original = torch.load(checkpoint_path(checkpoint.stem), map_location="cpu", weights_only=True)["model"]
    assert saved.keys() == original.keys() and all(torch.equal(saved[k], original[k]) for k in saved)
    return dict(inference=inference, checked_decisions=int(checked), coverage=coverage, arena_import=True,
                source=str(checkpoint.relative_to(ROOT)), source_sha256=sha256(checkpoint),
                weights_sha256=sha256(output / "weights.pt"))


def export_enhanced(agent, output, intervention):
    """Export A1 median plus one intervention as an importable arena model."""
    from pathlib import Path as _P
    checkpoint = torch.load(checkpoint_path(agent), map_location="cpu", weights_only=True)
    config = {key: checkpoint[key] for key in ("variant", "components", "auxiliary")}
    config["inference"] = "median"
    rule = dict(kind=intervention["kind"], mode=intervention["mode"])
    if intervention.get("model") is not None:
        model = intervention["model"]
        rule.update(mean=model["mean"].tolist(), scale=model["scale"].tolist(), binary=model["binary"].tolist(),
                    weight=model["weight"].tolist(), intercept=model["intercept"])
    config["intervention"] = rule
    output.mkdir(parents=True, exist_ok=True)
    source = _P(__file__).with_name("model.py").read_text(encoding="utf8")
    (output / "model.py").write_text(source + ENHANCED_ADAPTER, encoding="utf8")
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf8")
    torch.save(checkpoint["model"], output / "weights.pt")
    return config


def collect_states_enhanced(agent, intervention, seeds=(2026122103, 2026122104)):
    """Decision inputs from live games in which every seat runs the enhanced policy."""
    import stage5_play
    from train import update_memory
    states = []
    env = AuctionEnvironment(128)
    model = load_agent(agent)
    for seed in seeds:
        torrent = torch.Generator()
        torrent.manual_seed(seed)
        pairs = [(int(torch.randint(0, 2 ** 62, (1,), generator=torrent).item()),
                  int(torch.randint(0, 2 ** 62, (1,), generator=torrent).item())) for _ in range(128)]
        obs = env.reset_sparse(seed_pairs=pairs)
        memory = BaseModel.memory(128 * 4)
        for step in range(11):
            active = obs["dense"][:, :, 0].astype(bool).ravel()
            indices = np.flatnonzero(active)
            if not len(indices):
                break
            rows, cols = divmod(indices, 4)
            view = observe(obs, indices)
            seats = torch.from_numpy(indices)
            previous = subset(memory, seats)
            states.append((view, previous, step))
            with torch.no_grad():
                draws = torch.rand((len(indices), 4)).clamp(1e-7, 1 - 1e-7)
                action, state, *_ = model(view, previous, uniforms=draws, inference="median", describe=True)
                info = dict(step=step, rows=rows, cols=cols, view=view, state=state, chosen=action.numpy().copy())
                stage5_play.intervene(info, intervention)
                state[2][:, 0] = torch.as_tensor(stage5_play.encode(info["chosen"], step), dtype=torch.float32)
            memory = update_memory(memory, seats, state)
            actions = np.zeros(128 * 4, dtype=np.int64)
            actions[indices] = info["chosen"]
            obs, _, done, _ = env.step_sparse(actions.reshape(128, 4))
            if done.all():
                break
    # Forced tie through round five so the round-six path is exercised for the enhanced model too.
    env6 = AuctionEnvironment(16)
    obs = env6.reset_sparse(seed_pairs=[(11 + i, 23 + i) for i in range(16)])
    for step in range(10):
        actions = np.zeros((16, 4), dtype=np.int64) if step % 2 == 0 else np.ones((16, 4), dtype=np.int64)
        obs, _, _, _ = env6.step_sparse(actions)
    indices = np.flatnonzero(obs["dense"][:, :, 0].astype(bool).ravel())
    if len(indices):
        states.append((observe(obs, indices), subset(BaseModel.memory(16 * 4), torch.from_numpy(indices)), 10))
    return states


def verify_enhanced(output, agent, intervention):
    """The imported enhanced model must match the evaluation loop decision by decision."""
    import stage5_play
    policy = arena_import(output)
    exported = policy.model
    exported.debug = True
    reference = load_agent(agent)
    states = collect_states_enhanced(agent, intervention)
    coverage = dict(instrument=False, bid=False, round6=False, triggered=False, replaced=False, kept=False)
    checked = replaced_total = 0
    for view, memory, step in states:
        dense = view["dense"]
        instrument = dense[:, 1].bool()
        token = int(torch.randint(0, 2 ** 31 - 1, (1,), generator=torch.Generator().manual_seed(1777 + checked)).item())
        torch.manual_seed(token)
        with torch.inference_mode():
            out = exported(view, memory)
        torch.manual_seed(token)
        with torch.inference_mode():
            draws = torch.rand((len(dense), 4)).clamp(1e-7, 1 - 1e-7)
            action, state, *_ = reference(view, memory, uniforms=draws, inference="median", describe=True)
            rows, cols = divmod(np.arange(len(dense)), 4)
            info = dict(step=step, rows=rows, cols=cols, view=view, state=state, chosen=action.numpy().copy())
            original = info["chosen"].copy()
            index, _ = stage5_play.trigger(info, intervention["kind"])
            stage5_play.intervene(info, intervention)
            changed = np.flatnonzero(info["chosen"] != original)
            state[2][:, 0] = torch.as_tensor(stage5_play.encode(info["chosen"], step), dtype=torch.float32)
        assert torch.equal(out["action"], torch.from_numpy(info["chosen"])), "enhanced export action differs"
        assert compare_tensors(out["memory"], state), "enhanced export memory differs"
        coverage["instrument"] |= bool(instrument.any())
        coverage["bid"] |= bool((~instrument).any())
        coverage["round6"] |= bool((dense[:, 2] == 6).any())
        coverage["triggered"] |= bool(len(index))
        coverage["replaced"] |= bool(len(changed))
        coverage["kept"] |= bool(len(index) > len(changed))
        checked += len(dense)
        replaced_total += len(changed)
    return dict(inference="median", intervention=dict(kind=intervention["kind"], mode=intervention["mode"]),
                checked_decisions=int(checked), replaced_decisions=int(replaced_total), coverage=coverage,
                arena_import=True, source=str(checkpoint_path(agent).relative_to(ROOT)),
                source_sha256=sha256(checkpoint_path(agent)), weights_sha256=sha256(output / "weights.pt"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-selected", action="store_true")
    parser.add_argument("--enhanced", action="store_true", help="also export the two enhanced policies")
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--workers", type=int, default=1, help="accepted for pipeline uniformity; verification is single-process")
    args = parser.parse_args()
    selection = json.loads((OUT / "selection.json").read_text()) if (OUT / "selection.json").exists() else {}
    chosen = {int(v) for v in selection.get("selected", {}).values()}
    jobs = []
    for seed in CANDIDATES:
        jobs.append((seed, "A0", "sample"))
        jobs.append((seed, "A1", "median"))
        if seed in chosen:
            jobs.append((seed, "A1", "sample"))
    if args.only_selected:
        jobs = [job for job in jobs if job[1] == "A1"]
    summary_path = EXPORTS / "verify.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for seed, weight, inference in jobs:
        agent = agent_name(seed, weight)
        output = EXPORTS / f"{agent}-{weight}-{inference}"
        export(checkpoint_path(agent), output, inference)
        entry = dict(fingerprint=weight_fingerprint(agent))
        if not args.no_verify:
            entry.update(verify(output, checkpoint_path(agent), inference))
        summary[output.name] = entry
        print(output.name, entry.get("checked_decisions"), entry.get("coverage"), flush=True)
    if args.enhanced:
        lock_path = OUT / "gain" / "lock.json"
        if not lock_path.exists() or not json.loads(lock_path.read_text())["passed"]:
            print("enhanced export skipped: no intervention passed the review", flush=True)
        else:
            from stage5_gain import load_models
            from stage5 import batch_of
            lock = json.loads(lock_path.read_text())
            models = load_models()
            finalist = lock["finalist"]
            for seed in chosen:
                agent = agent_name(seed, "A1")
                output = EXPORTS / f"{agent}-enhanced-{finalist['kind']}-{finalist['mode']}"
                intervention = dict(kind=finalist["kind"], mode=finalist["mode"],
                                    model=models.get(f"b{batch_of(seed)}_{finalist['kind']}"))
                export_enhanced(agent, output, intervention)
                entry = dict(fingerprint=weight_fingerprint(agent))
                if not args.no_verify:
                    entry.update(verify_enhanced(output, agent, intervention))
                summary[output.name] = entry
                print(output.name, entry.get("checked_decisions"), entry.get("replaced_decisions"),
                      entry.get("coverage"), flush=True)
    write_json(summary_path, summary)


if __name__ == "__main__":
    main()
