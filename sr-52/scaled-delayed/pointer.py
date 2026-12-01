"""A sparse-query copy head over all earlier tokens, conditioned on the vocabulary LM."""
import math
import torch
from torch import nn
import torch.nn.functional as F


def tables(tok, canon):
    V = tok.vocab_size
    raw = torch.arange(V)
    esc = raw.clone()
    flip = raw.clone()
    keys = torch.as_tensor(canon).clone()
    mr = tok.mergeable_ranks
    for b, i in mr.items():
        # When reproducing a viewed file inside JSON, line-number gutters disappear.
        src = tok.pb[int(keys[i])]
        e = src.replace(b'\\', b'\\\\').replace(b'"', b'\\"').replace(b'\n', b'\\n').replace(b'\r', b'\\r').replace(b'\t', b'\\t')
        esc[i] = mr.get(e, i)
        flip[i] = mr.get(b[1:] if b.startswith(b' ') else b' ' + b, i)
        if src.strip():
            keys[i] = mr.get(src.strip().lower(), int(keys[i]))
    return keys, torch.stack((raw, esc, flip))


class SessionPointer(nn.Module):
    def __init__(self, d, canon, emissions, eos=-1):
        super().__init__()
        self.register_buffer('canon', canon)
        self.register_buffer('emissions', emissions)
        self.eos = int(eos)
        self.horizons = (2, 8, 32)
        self.rightkey = nn.Linear(d, 3*32, bias=False)
        self.rightquery = nn.Linear(d, 3*32, bias=False)
        self.rightgate = nn.Linear(d, 3)
        nn.init.zeros_(self.rightgate.weight)
        nn.init.constant_(self.rightgate.bias, -1.)
        self.key = nn.Linear(d, 64, bias=False)
        self.valkey = nn.Linear(d, 64, bias=False)
        self.query = nn.Linear(d, 64, bias=False)
        self.controls = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 13))
        self.mix = nn.Sequential(nn.Linear(64 + 7, 32), nn.SiLU(), nn.Linear(32, 4))
        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(torch.tensor([2.,1.5,1.,1.,1.,1.,.2,.1,.1,0.,0.,0.,0.]))
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.,0.,-1.,-2.]))

    def prepare(self, ids, h):
        h = h.float()
        # Position j provides the jth token, and carries its preceding context state.
        z = self.valkey(h) + F.pad(self.key(h)[:-1], (0,0,1,0))
        c = self.canon[ids]
        hashes = []
        for n in (1,2,3,4,6,10):
            # All sequence fingerprints are prefix-only; wraparound is never read.
            u = c + 1
            for lag in range(1,n):
                u = u * 1000003 + F.pad(c[:-lag], (lag,0))[:len(c)] + 1 if lag < len(c) else u * 1000003
            hashes.append(u)
        delayed = F.normalize(self.rightkey(h).reshape(len(h), 3, 32), dim=-1)
        doc = F.pad((ids[:-1] == self.eos).long().cumsum(0), (1,0))
        return F.normalize(z, dim=-1).to(h.dtype), hashes, self.emissions[:,ids], delayed, doc

    def forward(self, ids, h, pos, lm, state, target=None, delayed=True):
        keys, hashes, emissions, right, doc = state
        hq = h[pos].float()
        u = self.controls[0](hq)
        f = self.controls[-1](F.silu(u))
        qp = F.normalize(self.query(hq),dim=-1)
        s = qp @ keys.T * (12. + 8.*f[:,9:10].tanh())
        j = torch.arange(len(ids), device=ids.device)
        lag = pos[:,None] - j[None,:]
        if delayed:
            rq = F.normalize(self.rightquery(hq).reshape(-1,3,32), dim=-1)
            gate = 10.0 * self.rightgate(hq).sigmoid()
            for k, delay in enumerate(self.horizons):
                endpoint = (j + delay).clamp_max(len(ids)-1)
                available = (lag >= delay) & (doc[j] == doc[endpoint])[None,:]
                delta = rq[:,k] @ right[endpoint,k].T
                s = s + gate[:,k:k+1] * torch.where(available, delta, 0.)
        for i, (n, hx) in enumerate(zip((1,2,3,4,6,10), hashes)):
            same = (hx[pos,None] == F.pad(hx[:-1], (1,0))[None,:]) & (j >= n) & (pos[:,None] >= n-1)
            s = s + f[:,i:i+1] * same
        s = s - F.softplus(f[:,6:7]) * .4 * torch.log1p(lag.clamp_min(0).float())
        lm = F.log_softmax(lm.float(),dim=-1)
        lm_top = lm.amax(1,keepdim=True)
        lm_ent = -(lm.exp()*lm).sum(1,keepdim=True)
        features = [F.silu(u),lm_top,lm_ent]
        experts = []
        for i in range(3):
            emit = emissions[i]
            sim = s + torch.sigmoid(f[:,10+i:11+i]) * lm[:,emit]
            sim = sim.masked_fill((lag < 0) | (doc[pos,None] != doc[None,:]), -1e5)
            w = sim.softmax(-1)
            peak = sim.amax(1,keepdim=True)
            features.append(peak - sim.logsumexp(1,keepdim=True))
            if i == 0:
                features += [peak * .1, (w*lm[:,emit]).sum(1,keepdim=True)]
            if target is None:
                votes = torch.zeros_like(lm).scatter_add_(1, emit.expand(len(pos),-1), w)
            else:
                votes = (w * (target[:,None] == emit)).sum(1)
            experts.append(votes)
        gates = self.mix(torch.cat(features,1)).softmax(1)
        if target is None:
            # Logaddexp retains finite logits even for very low probability base tokens.
            c = sum(gates[:,i+1:i+2]*p for i,p in enumerate(experts))
            return torch.logaddexp(lm + gates[:,:1].clamp_min(1e-15).log(), c.clamp_min(1e-38).log())
        base = lm.gather(1,target[:,None])[:,0]
        p = gates[:,0] * base.exp() + sum(gates[:,i+1]*v for i,v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


def call_positions(ids, enter, leave, eot):
    idx = torch.arange(1,len(ids)+1,device=ids.device)
    start = torch.where(ids == enter,idx,0).cummax(0).values
    end = torch.where((ids == leave)|(ids == eot),idx,0).cummax(0).values
    return torch.nonzero(start > end).flatten()
