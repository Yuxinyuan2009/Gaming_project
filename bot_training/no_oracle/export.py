"""Create a standalone arena model and a weights-only checkpoint."""
import argparse
import json
from pathlib import Path
import torch

ADAPTER = '''

AuctionPolicy = Model


class Model(AuctionPolicy):
    def __init__(self, config):
        super().__init__(config["variant"], config["components"], config["auxiliary"])
        # Initialize the statistics projection before the arena checks tensor shapes.
        self.stats[0].initialize_parameters(torch.zeros(1, 110))

    def initial_memory(self, size, device):
        return tuple(value.to(device) for value in self.memory(size))

    def forward(self, obs, memory):
        action, state, _, logp, entropy, value, _ = super().forward(obs, memory)
        return dict(action=action, memory=state, log_prob=logp, entropy=entropy, value=value)
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = {key: checkpoint[key] for key in ("variant", "components", "auxiliary")}
    args.output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name("model.py").read_text(encoding="utf8")
    (args.output / "model.py").write_text(source + ADAPTER, encoding="utf8")
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf8")
    torch.save(checkpoint["model"], args.output / "weights.pt")


if __name__ == "__main__":
    main()
