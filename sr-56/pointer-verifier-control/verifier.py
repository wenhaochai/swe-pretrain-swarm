"""Rerank the LM's top proposals by testing each against its occurrence history.

For a predictor at q, only occurrences at j <= q are available. Each proposal
retrieves its own examples, not the examples of the other (usually dominant)
proposal. Exact within-set normalization leaves the tail distribution alone.
"""
import torch
from torch import nn
import torch.nn.functional as F

K = 16
ROWS = 128


def call_rows(ids, enter, close, eot, eos=-1):
    pos = torch.arange(1, len(ids) + 1, device=ids.device)
    opened = torch.where(ids == enter, pos, 0).cummax(0).values
    closed = torch.where((ids == close) | (ids == eot) | (ids == eos), pos, 0).cummax(0).values
    return torch.nonzero(opened > closed).flatten()


class Verifier(nn.Module):
    def __init__(self, d):
        super().__init__()
        width = 32
        self.key = nn.Linear(d, width, bias=False)
        self.query = nn.Linear(d, width, bias=False)
        self.after = nn.Linear(d, width, bias=False)
        self.word = nn.Linear(d, width, bias=False)
        self.ctx = nn.Linear(d, width, bias=False)
        self.local = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 8))
        self.out = nn.Sequential(nn.Linear(3*width + 8 + 7, 96), nn.SiLU(), nn.Linear(96, 1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    @staticmethod
    def prepare(ids, eos):
        # Fixed-width pair ordering, independent of the length of the suffix.
        idx = torch.arange(len(ids), device=ids.device)
        last = torch.where(ids == eos, idx+1, 0).cummax(0).values
        key, perm = ((ids.long() << 32) + idx).sort()
        return key, perm, last

    def project_history(self, h):
        x = h.float()
        return (F.normalize(self.key(x), dim=-1, eps=1e-6),
                F.normalize(self.after(x), dim=-1, eps=1e-6))

    @staticmethod
    def normalize_topk(base, adjustment, alpha):
        if alpha == 0:
            return base
        z = base.float() + alpha * adjustment
        return z + (base.float().logsumexp(-1) - z.logsumexp(-1))[:, None]

    def adjustment(self, ids, h, words, q, cand, base, state, projected=None):
        key, perm, first = state
        ck = cand.long() << 32
        hi = torch.searchsorted(key, ck + q[:, None], right=True)
        lo = torch.searchsorted(key, ck + first[q, None])
        # 6 most recent, earliest, middle. The same index can occur twice;
        # max pooling is invariant to duplication (unlike attention voting).
        indices = torch.cat([hi[..., None]-torch.arange(1,7,device=q.device),
                             lo[..., None], ((lo+hi)//2)[..., None]], dim=-1)
        valid = (indices >= lo[..., None]) & (indices < hi[..., None])
        j = perm[indices.clamp(0,len(perm)-1)]
        # Never even gather a future or other-document state into masked paths.
        j = torch.where(valid, j, q[:,None,None]); prev=torch.maximum(j-1, first[q,None,None]).minimum(q[:,None,None])
        hq = h[q].float(); w = F.rms_norm(words[cand].float(), (h.shape[-1],))
        # Project once per token, avoiding O(R*K*Q*D) hidden gathers.
        norm = lambda x: F.normalize(x.float(), dim=-1, eps=1e-6)
        k, a = self.project_history(h) if projected is None else projected
        u = norm(self.query(hq)); word = self.word(w)
        sim = (u[:,None,None,:]*k[prev]).sum(-1)
        sim = sim.masked_fill(j <= first[q,None,None], 0.)
        after = (u[:,None,None,:]*a[j]).sum(-1)
        same = torch.ones_like(valid)
        exact = torch.zeros_like(sim)
        for lag in range(6):
            same = same & (j-1-lag >= first[q,None,None]) & (ids[(j-1-lag).clamp_min(0)] == ids[(q-lag).clamp_min(0),None,None]); exact += same
        age = torch.log1p((q[:,None,None]-j).clamp_min(0).float()) * .1
        local = torch.stack((sim, after, age, exact/6., (j==q[:,None,None]).float(), ((norm(word)[:,:,None,:]*a[j]).sum(-1))), dim=-1)
        hist = self.local(local).masked_fill(~valid[...,None], -1e4).amax(-2)
        hist = torch.where((hi>lo)[...,None], hist, 0.)
        ctx = self.ctx(hq)[:,None,:].expand_as(word)
        lp = base.float() - base.amax(-1,keepdim=True)
        scalar = torch.stack((lp*.125, lp.exp(), (hi-lo).clamp_min(0).float().log1p()*.125,
                              (cand==ids[q,None]).float(), exact.masked_fill(~valid,0.).amax(-1)/6.,
                              sim.masked_fill(~valid,0.).amax(-1), age.masked_fill(~valid,1.5).amin(-1)),dim=-1)
        z = self.out(torch.cat((word, ctx, ctx*word, hist, scalar),dim=-1)).squeeze(-1)
        return 3. * torch.tanh(z/3.)

    def forward(self, ids, h, words, q, cand, base, state, alpha=1., projected=None):
        adjustment = self.adjustment(ids,h,words,q,cand,base,state,projected)
        return self.normalize_topk(base, adjustment, alpha)
