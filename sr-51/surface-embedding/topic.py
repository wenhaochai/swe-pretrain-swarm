"""Prefix-only residual vocabulary adaptation on completed lexical blocks."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from pointer import call_positions


class TopicAdapter(nn.Module):
    block = 128

    def __init__(self, dim, prior):
        super().__init__()
        self.register_buffer('prior', prior.float())
        self.key = nn.Linear(dim, 48, bias=False)
        self.control = nn.Sequential(nn.Linear(dim + 48 * 4, 128), nn.LayerNorm(128), nn.SiLU())
        self.readout = nn.Linear(128, dim, bias=False)
        self.gate = nn.Linear(128, 5)
        self.register_buffer('scale', torch.tensor(1.))
        nn.init.normal_(self.readout.weight, std=.0005)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def prepare(self, ids, embed, enter, leave, eot):
        V = len(self.prior)
        pos = torch.arange(len(ids), device=ids.device)
        b = pos // self.block
        nr = (len(ids)+self.block-1)//self.block
        calls = torch.zeros_like(ids, dtype=torch.float)
        calls[call_positions(ids, enter, leave, eot)] = 1.
        def histogram(weights):
            hist = torch.zeros((nr,V),device=ids.device)
            hist.view(-1).scatter_add_(0,b*V+ids,weights)
            return F.pad(hist.cumsum(0),(0,0,1,0))
        counts = histogram(torch.ones_like(calls))
        cncall = histogram(calls)
        # Avoid data-dependent CUDA scatter accumulation for floating point embeddings.
        k = self.key(F.normalize(embed[ids].detach().float(),dim=-1))
        p = (-len(ids)) % self.block
        def summary(x):
            return F.pad(F.pad(x,(0,0,0,p)).reshape(nr,self.block,-1).sum(1).cumsum(0),(0,0,1,0))
        return counts, cncall, summary(k), summary(k * calls[:,None])

    def forward(self, h, ix, logp, W, state):
        counts, cncall, k, kc = state
        b = ix // self.block
        c = counts[b]
        short = c - counts[(b-4).clamp_min(0)]
        mid = c - counts[(b-32).clamp_min(0)]
        call = cncall[b]
        docs = [k[b]-k[(b-4).clamp_min(0)], k[b]-k[(b-32).clamp_min(0)], k[b], kc[b]]
        z = self.control(torch.cat([F.layer_norm(h[ix].float(),(h.shape[-1],))] + [F.layer_norm(v,(v.shape[-1],)) for v in docs],-1))
        g = self.gate(z).tanh()
        residual = (self.readout(z).to(W.dtype) @ W.detach().T).float()
        for i, mass in enumerate((short,mid,c,call)):
            expected = (.5 + self.prior * (256 + mass.sum(-1,keepdim=True)))
            residual = residual + (.05 + .65*g[:,i:i+1]) * torch.log1p(mass/expected)
        # An independent calibration slope makes the residual explicit instead of
        # forcing document-topic features to correct the baseline's temperature.
        residual = residual + .18*g[:,4:5] * logp.clamp_min(-25.)
        return residual.clamp(-8.,8.)
