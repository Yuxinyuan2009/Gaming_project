"""Export stage-four C weights and verify arena inference, including median bids."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from model import Model as BaseModel
from train import ROOT, observe, subset
from stage4 import OUT, agent_name, game_arrays
from auction_engine import AuctionEnvironment

ADAPTER = '''

AuctionPolicy = Model


class Model(AuctionPolicy):
    """Arena adapter with optional median active-bid inference."""

    def __init__(self, config):
        super().__init__(config["variant"], config["components"], config["auxiliary"])
        self.stats[0].initialize_parameters(torch.zeros(1, 110))
        self.inference_mode = config.get("inference", "sample")
        self.debug = False

    def initial_memory(self, size, device):
        return tuple(value.to(device) for value in self.memory(size))

    def forward(self, obs, memory):
        if self.inference_mode == "median":
            draws = torch.rand((len(obs["dense"]), 4),
                               device=obs["dense"].device).clamp(1e-7, 1 - 1e-7)
            action, state, latent, logp, entropy, value, _ = super().forward(
                obs, memory, uniforms=draws, inference="median")
        else:
            action, state, latent, logp, entropy, value, _ = super().forward(obs, memory)
        result = dict(action=action, memory=state, log_prob=logp, entropy=entropy, value=value)
        if self.debug:
            result["latent"] = latent
        return result
'''


def export(checkpoint_path, output, inference):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = {key: checkpoint[key] for key in ("variant", "components", "auxiliary")}
    config["inference"] = inference
    output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name("model.py").read_text(encoding="utf8")
    (output / "model.py").write_text(source + ADAPTER, encoding="utf8")
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf8")
    torch.save(checkpoint["model"], output / "weights.pt")
    return config


def collect_states(inference="sample", seeds=(2026121801, 2026121802)):
    """Collect real decision views and a forced round-six view."""
    states = []
    env = AuctionEnvironment(128)
    model = BaseModel("C", 1, False)
    agent = OUT / f"C-{6121801}-327680.pt"
    ckpt = torch.load(agent, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"])
    model.eval().requires_grad_(False)
    for seed in seeds:
        torrent = torch.Generator()
        torrent.manual_seed(seed)
        pairs = [(int(torch.randint(0, 2**62, (1,), generator=torrent).item()),
                  int(torch.randint(0, 2**62, (1,), generator=torrent).item()))
                 for _ in range(128)]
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
                action, state, *_ = model(view, previous)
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
        seats = torch.from_numpy(indices)
        states.append((view, subset(BaseModel.memory(16 * 4), seats)))
    return states


def compare_tensors(a, b):
    if isinstance(a, tuple):
        return all(compare_tensors(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    return a == b


def verify(output, inference, seeds=(2026121801, 2026121802)):
    import sys
    from auction_sim.arena.policy import Policy
    policy = Policy(output, 27)
    exported = policy.model
    exported.debug = True
    config = policy.config
    reference = BaseModel(config["variant"], config["components"], config["auxiliary"])
    reference.load_state_dict(exported.state_dict())
    reference.eval().requires_grad_(False)
    states = collect_states()
    coverage = dict(skip_tool=False, use_tool=False, pass_bid=False, minimum_bid=False,
                    active_bid=False, round6=False)
    checked = 0
    for view, memory in states:
        dense = view["dense"]
        instrument = dense[:, 1].bool()
        turn = dense[:, 2].long()
        token = int(torch.randint(0, 2**31 - 1, (1,), generator=torch.Generator().manual_seed(
            991 + checked)).item())
        torch.manual_seed(token)
        with torch.inference_mode():
            out = exported(view, memory)
        torch.manual_seed(token)
        with torch.inference_mode():
            if inference == "median":
                draws = torch.rand((len(dense), 4)).clamp(1e-7, 1 - 1e-7)
                ref = reference(view, memory, uniforms=draws, inference="median")
                ref_action, ref_state, ref_latent, ref_logp, ref_entropy, ref_value = ref[:6]
            else:
                ref = reference(view, memory)
                ref_action, ref_state, ref_latent, ref_logp, ref_entropy, ref_value = ref[:6]
        action = out["action"]
        assert torch.equal(action, ref_action), "exported action differs"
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
                if int(turn[i]) == 6:
                    coverage["round6"] = True
                if a == 0:
                    coverage["pass_bid"] = True
                elif a == minimum:
                    coverage["minimum_bid"] = True
                elif a > minimum:
                    coverage["active_bid"] = True
        checked += len(action)
    # Arena Policy loading smoke test on the first state.
    view, memory = states[0]
    with torch.inference_mode():
        _, decided = policy.decide(view, memory)
    assert decided["action"].shape == (len(view["dense"]),)
    assert decided["action"].dtype == torch.int64
    return dict(inference=inference, checked_decisions=int(checked), coverage=coverage,
                arena_import=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inference", choices=("sample", "median"), default="sample")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    config = export(args.checkpoint, args.output, args.inference)
    print("exported", args.output, config, flush=True)
    if args.verify:
        result = verify(args.output, args.inference)
        (args.output / "verify.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
