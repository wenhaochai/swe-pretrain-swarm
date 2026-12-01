"""Nonparametric train-corpus LM: reverse contexts sorted as big-endian strings.
For each query the lexicographic predecessor or successor maximizes common prefix.
We also back off to a shorter suffix and calibrate a three-expert mixture.
"""
import os
import time
import numpy as np
import torch

ORDER = 16
SAMPLES = 24
NF = 15


def build_index(toks, cats, offsets, holdout, seed, outdir, cap=16_000_000):
    t0 = time.monotonic()
    rng = np.random.default_rng(seed + 917)
    docs = rng.permutation(len(offsets))
    # Accumulate a bounded-size, random-document prefix (do not cross boundaries).
    keys, values, total = [], [], 0
    for d in docs:
        if int(d) in holdout:
            continue
        lo, hi = map(int, offsets[d])
        cat = cats[lo+ORDER:hi]
        where = np.flatnonzero((cat == 6) | (cat == 7))[:max(0, cap-total)] + lo + ORDER
        if not len(where):
            continue
        keys.append(toks[where[:, None] - np.arange(1, ORDER + 1)].astype('>u2').view('V32').ravel())
        values.append(np.array(toks[where], copy=True))
        total += len(where)
        if total >= cap:
            break
    k = np.concatenate(keys) if keys else np.empty(0, 'V32')
    v = np.concatenate(values) if values else np.empty(0, 'u2')
    del keys, values
    p = np.argsort(k, kind='stable')
    np.save(os.path.join(outdir, 'retrieval_keys.npy'), k[p]); np.save(os.path.join(outdir, 'retrieval_vals.npy'), v[p])
    print(f'[retrieval] indexed {len(v)} reversed argument prefixes in {time.monotonic()-t0:.1f}s', flush=True)


class Retrieval:
    def __init__(self, outdir, tok):
        self.keys = np.load(os.path.join(outdir, 'retrieval_keys.npy'), mmap_mode='r')
        self.vals = np.load(os.path.join(outdir, 'retrieval_vals.npy'), mmap_mode='r')
        self.open = tok.token_to_id('<tool_call>')
        self.close = np.array([tok.token_to_id(s) for s in ('</tool_call>', '<|start_header_id|>', '<|eot_id|>', '<think>', '<tool_response>') if tok.token_to_id(s) is not None])

    def rows(self, x):
        # Only interpolate in a known tool call. A missing opener simply backs off.
        i = np.arange(len(x))
        starts = np.maximum.accumulate(np.where(x == self.open, i, -1))
        stops = np.maximum.accumulate(np.where(np.isin(x, self.close), i, -1))
        return i[starts > stops]

    def find(self, x, rows):
        k = self.keys
        padded = np.r_[np.full(ORDER-1, 65535, 'u2'), x.astype('u2')]
        q = padded[rows[:,None] + np.arange(ORDER-1, -1, -1)].astype('>u2')
        askeys = lambda m: np.ascontiguousarray(m, dtype='>u2').view('V32').ravel()
        pivot = k.searchsorted(askeys(q))
        def lcp(a):
            neighbor = k[np.clip(a, 0, len(k)-1)].view('>u2').reshape(-1, ORDER)
            return np.minimum.accumulate(neighbor == q, axis=1).sum(1)
        n = np.maximum(lcp(pivot), lcp(pivot-1))
        keep = n >= 2
        q, n, rows = q[keep], n[keep], rows[keep]
        cand, support, orders = [], [], []
        for order in (n, np.maximum(2, (n+1)//2)):
            mask = np.arange(ORDER) < order[:,None]
            lo = k.searchsorted(askeys(np.where(mask, q, 0)))
            hi = k.searchsorted(askeys(np.where(mask, q, 65535)), 'right')
            count = hi-lo
            # Equidistant systematic sample of the prefix interval. For tiny buckets
            # every candidate occurs proportionally to its count (+/- one slot).
            pos = lo[:,None] + count[:,None]*(2*np.arange(SAMPLES)+1)//(2*SAMPLES)
            cand.append(self.vals[pos].astype('int64')); support.append(count); orders.append(order)
        return rows, np.stack(cand,1), np.stack(support,1), np.stack(orders,1)

    def chunks(self, x, logits, rows):
        if not len(rows) or not len(self.keys):
            return
        rows, ids, count, order = self.find(x, rows)
        dev = logits.device
        tensor = lambda a: torch.as_tensor(a, device=dev)
        for i in range(0,len(rows),256):
            sl = slice(i,i+256)
            r, c = tensor(rows[sl]), tensor(ids[sl])
            lg = logits[r].float()
            z = lg.logsumexp(-1); top, argmax = lg.max(-1)
            logp = lg.gather(1,c.flatten(1)) - z[:,None]
            prob = logp.exp().view_as(c)
            agree = (argmax[:,None,None] == c).float().mean(-1)
            concentration = (c[:,:,:,None] == c[:,:,None,:]).float().mean((2,3))
            f = torch.cat([tensor(order[sl]).float().log1p()/3,tensor(count[sl]).float().log1p()/12,prob.mean(-1),agree,concentration,prob.amax(-1), (top-z).exp()[:,None],logp.view_as(c).mean(-1).clamp(-30,0)/15],-1)
            yield r,c,z,f,lg

    def apply(self, x, logits, params):
        for r,c,z,f,lg in self.chunks(x,logits,self.rows(x)):
            wt = gate(f,params)
            # Add sparse retrieval mass relative to unchanged backbone logits. In
            # each sample its votes sum to its expert's total mixture weight.
            extra = torch.zeros_like(lg)
            for j in range(2):
                extra.scatter_add_(1,c[:,j],(wt[:,j+1]/(SAMPLES*wt[:,0]))[:,None].expand(-1,SAMPLES).contiguous())
            # Untouched rows and noncandidate columns keep their original logits.
            logits[r] = torch.logaddexp(lg,extra.log()+z[:,None])
        return logits


def gate(f, params):
    w,b,v,u = params
    return torch.cat([torch.zeros_like(f[:,:1]), (torch.tanh(f@w+b)@v+u).clamp(-12,5)],1).softmax(-1)


def init_gate(device):
    gen = torch.Generator(device=device).manual_seed(1901)
    d = 16
    return [p.requires_grad_() for p in (torch.randn(NF,d,generator=gen,device=device)*.2, torch.zeros(d,device=device), torch.zeros(d,2,device=device),torch.full((2,),-3.,device=device))]


def fit_gate(data, device):
    data = torch.as_tensor(data,device=device)
    f, p = data[:,:NF], data[:,NF:]
    pars = init_gate(device)
    opt = torch.optim.AdamW(pars, lr=.024,weight_decay=.04)
    gen = torch.Generator(device=device).manual_seed(901)
    for i in range(420):
        ix = torch.randint(len(f),(min(2048,len(f)),),device=device,generator=gen)
        w = gate(f[ix],pars)
        obj = -(w*p[ix]).sum(-1).clamp_min(1e-30).log().mean()
        opt.zero_grad(); obj.backward(); opt.step()
    return [a.detach() for a in pars]
