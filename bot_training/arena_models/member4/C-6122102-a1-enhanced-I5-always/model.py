"""Seat-local auction policy and latent action distribution."""
import math

import torch
from torch import nn
from torch.distributions import Categorical, Normal


def money(value):
    return torch.log1p(value.clamp_min(0).float() / 1e6)


def reading(value):
    return torch.stack((torch.log1p(value.clamp_min(0).float()), (value >= 0).float()), -1).flatten(1)


class Model(nn.Module):
    def __init__(self, variant="E", components=1, auxiliary=True):
        super().__init__()
        self.items_enabled = variant != "A"
        self.recurrent = variant in "CDEF"
        self.opponents_enabled = variant in "DEF"
        self.auxiliary = auxiliary and self.opponents_enabled
        self.role = nn.Embedding(8, 8)
        self.kit = nn.Embedding(13, 8)
        self.quality = nn.Embedding(7, 4)
        self.category = nn.Embedding(16, 4)
        self.tool = nn.Embedding(256, 8)
        self.items = nn.Sequential(nn.Linear(14, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU())
        self.stats = nn.Sequential(nn.LazyLinear(64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.opp = nn.GRUCell(21, 16)
        self.combine = nn.Sequential(nn.Linear(144, 64), nn.ReLU())
        self.state = nn.GRUCell(64, 64)
        self.instrument = nn.Linear(64, 9)
        self.branch = nn.Linear(64, 3)
        self.price = nn.Linear(64, 3 * components)
        self.value = nn.Linear(64, 1)
        self.forecast = nn.Sequential(nn.Linear(80, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, obs, memory, latent=None, *, uniforms=None, inference="sample", describe=False):
        d = obs["dense"]
        n = len(d)
        turn = d[:, 2].long()
        instrument = d[:, 1].bool()
        own, opponents, previous = memory
        items = d.new_zeros(n, 48)
        if self.items_enabled and len(obs["items"]):
            x, y, w, h, q, category, price, _ = obs["items"].T[:8]
            vectors = self.items(torch.cat((
                torch.stack((x/10, y/25, w.clamp_min(0)/10, h.clamp_min(0)/25,
                             money(price), (price >= 0).float()), -1),
                self.quality(q+1), self.category(category+1)), -1))
            owners = obs["owners"]
            totals = d.new_zeros(n, 16).index_add(0, owners, vectors)
            maxima = d.new_zeros(n, 16).scatter_reduce(
                0, owners[:, None].expand_as(vectors), vectors, "amax", include_self=True)
            count = owners.bincount(minlength=n).clamp_min(1)
            items = torch.cat((totals, totals/count[:, None], maxima), -1)
        rows = torch.arange(n, device=d.device)
        history = obs["bids"]
        players = obs["players"]
        if self.opponents_enabled:
            last = (turn-2).clamp_min(0)
            recent = money(history[rows, last, 1:])
            earlier = money(history[rows, (turn-3).clamp_min(0), 1:]) * (turn > 2)[:, None]
            tools = self.tool(obs["tools"][rows, last.clamp_max(4), 1:])
            extra = torch.stack((recent, recent-earlier, players[:,1:,1].float(),
                                 (turn[:,None].expand(-1,3)-1)/5,
                                 (history[rows,last,1:] > 0).float()), -1)
            candidate = self.opp(torch.cat((self.role(players[:,1:,0]), tools, extra), -1).flatten(0,1),
                                 opponents.flatten(0,1)).reshape(n,3,16)
            opponents = torch.where((instrument & (turn > 1) | (turn == 6))[:,None,None],
                                    candidate, opponents)
        cards = obs["public"].float()
        slots = d[:,15:23]
        info = self.stats(torch.cat((
            self.role(d[:,4].long()), self.kit(d[:,5].long()), d[:,1:3]/d.new_tensor([1.,6.]),
            money(d[:,6:7]), reading(d[:,7:10]), money(obs["minimum"])[:,None],
            slots, money(d[:,31:39]), d[:,59:67]/25,
            cards[:,:,:2].flatten(1)/20, reading(cards[:,:,2]),
            reading(obs["prices"]), reading(obs["fortune"]), obs["used"].float(),
            money(history).flatten(1), previous), -1))
        hidden = self.combine(torch.cat((items, opponents.mean(1), opponents.amax(1), info), -1))
        state = self.state(hidden, own) if self.recurrent else hidden
        legal = torch.cat((torch.ones_like(slots[:,:1]), slots), -1).bool()
        tool = Categorical(logits=self.instrument(state).masked_fill(~legal, -1e9))
        branch = Categorical(logits=self.branch(state))
        weights, means, scales = self.price(state).chunk(3, -1)
        component = Categorical(logits=weights)
        normal = Normal(means, scales.clamp(-4, 1).exp())
        if uniforms is not None:
            def select(distribution, uniform):
                return (distribution.probs.cumsum(1) < uniform[:, None]).sum(1).clamp_max(
                    distribution.probs.shape[1]-1)

            if inference == "greedy":
                instrument_index, behavior, k = (dist.probs.argmax(1) for dist in (tool, branch, component))
            else:
                instrument_index = select(tool, uniforms[:, 0])
                behavior = select(branch, uniforms[:, 1])
                k = select(component, uniforms[:, 2])
            z = means[rows,k]
            if inference == "sample":
                z = z + normal.scale[rows,k] * torch.erfinv(2*uniforms[:,3]-1) * math.sqrt(2)
        elif latent is None:
            instrument_index = tool.sample()
            behavior = branch.sample()
            k = component.sample()
            z = normal.sample()[rows, k]
        else:
            instrument_index, behavior, k, z = latent
        amount = (z.double().clamp(-40, math.log(1000)).exp()*1e6).round().long()
        minimum = obs["minimum"]
        bid = torch.where(behavior == 2, amount.clamp_max(10**9).maximum(minimum),
                          torch.where(behavior == 1, minimum, 0))
        action = torch.where(instrument, instrument_index, bid)
        last_action = torch.stack((torch.where(instrument, action/8, money(action)), instrument.float()),-1)
        if describe:
            return action, (state, opponents, last_action), means[:,0], normal.scale[:,0]
        joint = component.log_prob(k) + normal.log_prob(z[:,None])[rows,k]
        logp = torch.where(instrument, tool.log_prob(instrument_index),
                           branch.log_prob(behavior) + (behavior == 2)*joint)
        entropy = torch.where(instrument, tool.entropy(), branch.entropy() + branch.probs[:,2] *
                              (component.entropy() + (component.probs*normal.entropy()).sum(-1)))
        prediction = self.forecast(torch.cat((state[:,None].expand(-1,3,-1), opponents),-1))
        return action, (state, opponents, last_action), (instrument_index, behavior, k, z), logp, entropy, self.value(state)[:,0], prediction

    @staticmethod
    def memory(size):
        return torch.zeros(size,64), torch.zeros(size,3,16), torch.zeros(size,2)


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
