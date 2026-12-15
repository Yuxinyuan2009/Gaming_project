"""Arena adapter for the instrument-free linear bid bot.

Upload this file together with config.json. The adapter is self-contained so a
model checkpoint can be moved to another machine without the rest of the repo.
"""

import torch

OPENING_BID = 888_888
SCALE = 10_000
MAX_BID = 1_000_000_000

# Parameters of the joint 500k run. config.json overrides them when present.
TRAINED = {
    "factors": (3500, 4250, 8250, 10750, 10600),
    "threshold": 1163888,
    "include_self": False,
    "recovery_threshold": 1188888,
}


class Model(torch.nn.Module):
    arena_trainable = False

    def __init__(self, config: dict):
        super().__init__()
        self.factors = tuple(int(value) for value in config.get("factors", TRAINED["factors"]))
        if len(self.factors) != 5:
            raise ValueError("factors needs one value for each of rounds 2-6")
        self.threshold = int(config.get("threshold", TRAINED["threshold"]))
        self.include_self = bool(config.get("include_self", TRAINED["include_self"]))
        recovery = config.get("recovery_threshold", TRAINED["recovery_threshold"])
        self.recovery_threshold = None if recovery is None else int(recovery)
        if self.recovery_threshold is not None and not self.threshold < self.recovery_threshold:
            raise ValueError("recovery_threshold must exceed threshold")
        # The linear rule has no learnable weights, but Arena expects an optimizer
        # when this bot is selected for a training job. Keep a harmless parameter.
        self._unused = torch.nn.Parameter(torch.zeros(()))
        self.register_buffer("_factors", torch.tensor(self.factors, dtype=torch.int64),
                             persistent=False)

    def initial_memory(self, size: int, device):
        return torch.zeros(size, dtype=torch.bool, device=device)

    def loss(self, steps, returns):
        # The rule is fixed; training it is a deliberate no-op rather than an error.
        return self._unused * 0.0

    def forward(self, obs: dict, memory):
        dense = obs["dense"]
        batch = len(dense)
        device = dense.device
        if memory is None:
            memory = torch.zeros(batch, dtype=torch.bool, device=device)
        else:
            memory = memory.to(device=device, dtype=torch.bool)

        turn = dense[:, 2].long()
        instrument = dense[:, 1].bool()
        minimum = obs["minimum"].to(torch.int64)
        own = torch.arange(batch, device=device)

        # Arena rotates the four seats so the acting bot is always column zero.
        previous = obs["bids"][own, (turn - 2).clamp(min=0)]
        rivals = previous if self.include_self else previous[:, 1:]
        previous_high = rivals.clamp(min=0).max(dim=1).values

        factor = self._factors[(turn - 2).clamp(0, 4)]
        linear = (previous_high * factor + SCALE // 2) // SCALE

        if self.recovery_threshold is None:
            recovered = torch.zeros(batch, dtype=torch.bool, device=device)
        else:
            recovered = previous_high >= self.recovery_threshold
        giving_up = torch.where(memory, ~recovered, previous_high <= self.threshold)
        giving_up = torch.where(turn == 1, torch.zeros_like(giving_up), giving_up)

        amount = torch.where(turn == 1, torch.full_like(linear, OPENING_BID), linear)
        amount = torch.where(giving_up, torch.ones_like(amount), amount)
        amount = torch.maximum(amount, minimum).clamp(max=MAX_BID)

        action = torch.where(instrument, torch.zeros_like(amount), amount).to(torch.int64)
        return {"action": action, "memory": torch.where(instrument, memory, giving_up)}
