"""Supervised, information-rich value model for the public Arena interface."""

import random

import numpy as np
import torch
from torch import nn

from arena.runner import Builtin, _warehouse_factory
from bots.learned import features as legacy_features
from arena_obs import ROLES_IDX, KITS, QUALITY_IDS, CATEGORIES
from game import MAX_BID


Q = len(QUALITY_IDS) + 1   # unknown quality has its own bucket
C = len(CATEGORIES) + 1
BASE = 24                 # legacy features plus eight reference statistics
DENSE = [2, 7, 8, 9, 10, *range(11, 15), *range(15, 39), *range(59, 74)]
N = BASE + 1 + len(DENSE) + len(ROLES_IDX) + len(KITS) + 2 * 12 + 8 + 8 + 3 + 4 * Q + 3 * C


def base_row(view, estimate):
    f = view['facts']
    count, area = view.get('lot_count'), view.get('lot_area')
    return (*legacy_features(view, estimate), f.prior_value, f.prior_area,
            f.known_outlines, f.known_identities, count or 0, area or 0,
            int(count is not None), int(area is not None))


def _onehot(ids, size):
    ids = np.asarray(ids, dtype=np.int64)
    assert ((ids >= 0) & (ids < size)).all()
    return np.eye(size, dtype=np.float32)[ids]


def _group(owners, code, values, groups, batch):
    return np.bincount(owners * groups + code, weights=values,
                       minlength=batch * groups).reshape(batch, groups).astype(np.float32)


def extra_features(batch):
    dense = batch['dense']
    size = len(dense)
    items, owners = batch['items'], batch['owners']
    q = items[:, 4] + 1
    c = items[:, 5] + 1
    width, height, price = items[:, 2], items[:, 3], items[:, 6]
    known_area = np.maximum(width, 0) * np.maximum(height, 0)
    known_value = np.maximum(price, 0)
    one = np.ones(len(items), dtype=np.float32)
    card = batch['public']
    public = []
    for i in range(2):
        public += [_onehot(card[:, i, 0], 11), card[:, i, 2:3]]
    parts = [batch['floor'].reshape(-1,1), dense[:, DENSE],
             _onehot(dense[:,4], len(ROLES_IDX)), _onehot(dense[:,5],len(KITS)),
             *public, batch['prices'], batch['used'], batch['fortune']]
    for vals in (one, known_area, known_value, (price>=0).astype(np.float32)):
        parts.append(_group(owners,q,vals,Q,size))
    for vals in (one, known_area, known_value):
        parts.append(_group(owners,c,vals,C,size))
    return np.concatenate(parts,axis=1).astype(np.float32)


def transform(x):
    return torch.sign(x) * torch.log1p(torch.abs(x))


class Model(nn.Module):
    arena_trainable = False

    def __init__(self, config):
        super().__init__()
        self.bot = Builtin('estimate',_warehouse_factory())
        self.strategy = self.bot.strategy
        width = int(config.get('width',96))
        self.blend = float(config.get('blend',0.5))
        self.register_buffer('location', torch.zeros(N))
        self.register_buffer('scale', torch.ones(N))
        self.register_buffer('calibration',torch.zeros(2))
        self.network = nn.Sequential(nn.Linear(N,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),
                                     nn.Linear(width,width//2),nn.SiLU(),nn.Linear(width//2,2))

    def components(self,x,calibrate=True):
        correction=self.network((transform(x)-self.location)/self.scale)
        if calibrate:
            correction=correction+self.calibration
        pred=x[:,0:1]/1e6+correction
        return torch.maximum(pred,x[:,BASE:BASE+1]/1e6)

    def predict(self,x):
        heads=self.components(x)
        return (1-self.blend)*heads[:,0]+self.blend*heads[:,1]

    @torch.no_grad()
    def forward(self, obs, memory=None):
        batch={k:v.detach().cpu().numpy() for k,v in obs.items()}
        views, rows, seats, actions = [], [], [], []
        for i,(view,kit,instrument) in enumerate(self.bot.views(batch)):
            if instrument:
                slot=self.strategy.choose_instrument(view,kit,random)
                actions.append(0 if slot is None else slot+1)
            else:
                prior=self.strategy.estimate(view)
                rows.append(base_row(view,prior)); views.append(view); seats.append(i); actions.append(0)
        device=obs['dense'].device
        if seats:
            ext=extra_features(batch)[seats]
            x=torch.as_tensor(np.concatenate((np.asarray(rows,np.float32),ext),axis=1),device=device)
            values=(self.predict(x)*1e6).round().long().tolist()
            for seat,view,val in zip(seats,views,values):
                actions[seat]=self.strategy.bid_from_estimate(view,val,MAX_BID,random)
        return {'action':torch.tensor(actions,dtype=torch.int64,device=device)}
