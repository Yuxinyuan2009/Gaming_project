"""Batched recurrent actor-critic self-play against copies of the same policy."""

import argparse
from pathlib import Path
import sys

import torch
from torch import nn
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from auction_engine import AuctionEnvironment
from game import MAX_BID


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.memory = nn.GRUCell(74, 64)
        self.instrument = nn.Linear(64, 9)
        self.bidding = nn.Linear(64, 33)
        self.value = nn.Linear(64, 1)
        # Index zero means pass. The other bins span the legal auction range.
        amounts = torch.logspace(0, 9, 32, dtype=torch.float64).round().long()
        self.register_buffer("amounts", torch.cat((torch.zeros(1, dtype=torch.long), amounts)))

    def encode(self, observation, memory):
        x = observation
        encoded = torch.sign(x) * torch.log1p(x.abs()) / 10
        return self.memory(encoded.flatten(0, 1), memory.flatten(0, 1)).view_as(memory)

    @torch.no_grad()
    def act(self, observation, memory):
        return self.sample(observation, memory)[:2]

    def sample(self, x, memory):
        state = self.encode(x, memory)
        use_tools = x[..., 1].bool()
        active = x[..., 0].bool()
        tool_mask = torch.nn.functional.pad(x[..., 15:23].bool(), (1, 0), value=True)
        tool_logits = self.instrument(state).masked_fill(~tool_mask, -torch.inf)
        tool_logits = torch.nn.functional.pad(tool_logits, (0, len(self.amounts) - 9), value=-torch.inf)
        minimum = x[..., 3:4].long()
        allowed = (self.amounts == 0) | ((self.amounts >= minimum) & (self.amounts <= MAX_BID))
        bid_logits = self.bidding(state).masked_fill(~allowed, -torch.inf)
        distribution = Categorical(logits=torch.where(use_tools.unsqueeze(-1), tool_logits, bid_logits))
        choice = distribution.sample()
        actions = torch.where(use_tools, choice, self.amounts[choice])
        actions = torch.where(active, actions, 0)
        return actions, state, distribution.log_prob(choice), self.value(state).squeeze(-1), distribution.entropy()


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    env = AuctionEnvironment(args.envs)
    model = ActorCritic().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0003)
    obs = torch.as_tensor(env.reset(args.seed), device=device)
    memory = torch.zeros(args.envs, 4, 64, device=device)
    completed = 0
    for update in range(args.updates):
        trajectory = []
        for _ in range(args.steps):
            actions, memory, log_prob, value, entropy = model.sample(obs, memory)
            next_obs, rewards, done = env.step(actions.cpu().numpy())
            finished = torch.as_tensor(done, device=device).unsqueeze(-1)
            completed += int(done.sum())
            reward = torch.as_tensor(rewards, device=device, dtype=torch.float32) / 1_000_000
            trajectory.append((log_prob, value, entropy, reward, finished, obs[..., 0]))
            memory = memory.masked_fill(finished.unsqueeze(-1), 0)
            obs = torch.as_tensor(next_obs, device=device)

        with torch.no_grad():
            future = model.value(model.encode(obs, memory)).squeeze(-1)
        losses = []
        for log_prob, value, entropy, reward, finished, active in reversed(trajectory):
            future = reward + future.masked_fill(finished, 0)
            advantage = future - value
            actor = (-log_prob * advantage.detach() - 0.01 * entropy) * active
            losses.append((actor + 0.5 * advantage.square()).mean())
        loss = torch.stack(losses).mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        memory = memory.detach()
        print(f"update {update + 1}, completed {completed}, loss {loss.item():.5f}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "updates": args.updates, "completed": completed,
                "seed": args.seed, "envs": args.envs, "steps": args.steps}, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, default=256)
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "auction_sim/build/self-play/model.pt")
    args = parser.parse_args()
    if min(args.envs, args.updates, args.steps) < 1 or not 0 <= args.seed < 2**64:
        parser.error("envs, updates and steps must be positive and seed must fit uint64")
    train(args)
