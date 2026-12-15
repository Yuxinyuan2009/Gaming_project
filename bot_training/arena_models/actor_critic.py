"""Adapt the GRU self-play policy to sparse arena batches and terminal returns."""

import torch

from bot_training.self_play import ActorCritic


class Model(ActorCritic):
    def __init__(self, config):
        super().__init__()

    def initial_memory(self, size, device):
        return torch.zeros(size, self.memory.hidden_size, device=device)

    def forward(self, obs, memory):
        action, state, log_prob, value, entropy = self.sample(
            obs["dense"].unsqueeze(1), memory.unsqueeze(1))
        return dict(action=action[:, 0], memory=state[:, 0], log_prob=log_prob[:, 0],
                    value=value[:, 0], entropy=entropy[:, 0])
