"""Shared seat preprocessing for the historical estimators and fifth-round model."""

import random

import torch

from .runner import Builtin, _warehouse_factory


class LegacyPolicy(torch.nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.bot = Builtin(mode, _warehouse_factory())
        self.strategy = self.bot.strategy

    def forward(self, obs, memory):
        # The original valuation catalog and instrument rules are CPU functions.
        # Only move the inputs they use. No result or opponent-private data here.
        batch = {k: obs[k].detach().cpu().numpy()
                 for k in ("dense", "minimum", "bids", "items", "owners")}
        device = obs["dense"].device
        choices, seats, views = [], [], []
        for i, (view, kit, instrument) in enumerate(self.bot.views(batch)):
            if instrument:
                slot = self.strategy.choose_instrument(view, kit, random)
                choices.append(0 if slot is None else slot + 1)
            else:
                seats.append(i)
                views.append(view)
                choices.append(0)
        result = {"action": torch.tensor(choices, dtype=torch.long, device=device)}
        if views:
            self.bid(result, views, torch.tensor(seats, device=device))
        return result
