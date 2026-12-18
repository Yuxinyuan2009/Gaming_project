"""Export a frozen C encoder and no-Oracle scorer for arena evaluation."""
import argparse
from inspect import getsource
import json
from pathlib import Path

import torch

import stage2
from model import Model


ADAPTER = '''
BasePolicy = Model


class Model(BasePolicy):
    def __init__(self, config):
        super().__init__("C", 1, False)
        self.stats[0].initialize_parameters(torch.zeros(1, 110))
        self.config = config

    def initial_memory(self, size, device):
        return tuple(value.to(device) for value in self.memory(size))

    def forward(self, obs, memory):
        if self.training:
            raise RuntimeError("Use the frozen stage-two export for arena evaluation")
        draws = torch.rand((len(obs["dense"]),5),device=obs["dense"].device).clamp(1e-7,1-1e-7)
        action, state, mu, scale = super().forward(obs,memory,uniforms=draws[:,:4],describe=True)
        rounds = obs["dense"][:,2]
        for turn in (4,5):
            scoring = self.config.get(str(turn))
            if scoring is None:
                continue
            mask = (rounds==turn) & (obs["dense"][:,1]==0)
            if not mask.any():
                continue
            local = {k:v[mask].detach().cpu() for k,v in obs.items()
                     if k in ("dense","minimum","bids")}
            low, high = self.config["range"]
            z = np.log(low/1e6)+np.log(high/low)*draws[mask,4:5].cpu().numpy()
            probe = clipped(z,local["minimum"].numpy())[:,0]
            data = describe(local,tuple(value[mask].cpu() for value in state),
                            mu[mask].cpu().numpy(),scale[mask].cpu().numpy(),
                            action[mask].cpu().numpy(),probe,turn)
            choice = infer(scoring,data)
            amounts = data["bids"][np.arange(len(choice)),choice]
            action[mask] = torch.as_tensor(amounts,device=action.device)
            state[2][mask,0] = torch.log1p(action[mask].float()/1e6)
        return dict(action=action,memory=state)
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed",type=int)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--lock",type=Path,default=stage2.RUNS/"locked.json")
    parser.add_argument("--stage3",action="store_true",help="export the trained stage-three late-round candidate")
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text())
    line = lock["lines"][str(args.seed)]
    if args.stage3:
        config = line["policy"]
        unsupported = config.keys()-{"range","4","5"}
        if unsupported:
            raise ValueError(f"Unsupported evaluation switches: {sorted(unsupported)}")
    else:
        config = {"range":lock["range"],"5":line["models"][line["selected5"]]}
        if lock.get("enable4"):
            config["4"] = line["round4"]["model"]
    checkpoint = torch.load(stage2.CHECKPOINTS/(stage2.key(args.seed)+".pt"),weights_only=True)
    functions = (stage2.clipped,stage2.describe,stage2.distinct,stage2.features,
                 stage2.choose,stage2.scores,stage2.infer)
    helpers = "\n\n".join(map(getsource,functions))
    definitions = "\n\nimport numpy as np\nMAXIMUM = 10**9\nPERCENTILES = np.array([-1.2815515655, 0, 1.2815515655])\n"
    source = Path(__file__).with_name("model.py").read_text(encoding="utf8")
    args.destination.mkdir(parents=True,exist_ok=True)
    (args.destination/"model.py").write_text(source+definitions+helpers+"\n"+ADAPTER,encoding="utf8")
    (args.destination/"config.json").write_text(json.dumps(config,allow_nan=False),encoding="utf8")
    torch.save(checkpoint["model"],args.destination/"weights.pt")


if __name__=="__main__":
    main()
