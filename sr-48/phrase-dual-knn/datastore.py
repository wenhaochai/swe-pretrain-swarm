"""Train-only kNN-LM index. No model forward, file discovery or fit at import/load time.

Fit in the timed training block, using eval-mode hidden states of the *final* LM.
For unshifted sequences use (h[:, :-1], ids[:, 1:], arg_token_mask[:, 1:]);
exclude padding, cross-document targets and calibration sessions in the producer.
At inference use h[t] directly. Never pass next-token roles as a query mask:
without a prefix-only mask, search all positions with the same policy.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _scan(Q, P, START, LENGTH, CODE, INV, OUT,
              D: tl.constexpr, BD: tl.constexpr, W: tl.constexpr, NP: tl.constexpr,
              BR: tl.constexpr):
        # One block scores BR adjacent SQ8 rows against one query, without
        # materializing gathered/dequantized [queries, probes, page_size, D].
        qp = tl.program_id(0)
        i = tl.program_id(1) * BR + tl.arange(0, BR)
        c = tl.load(P + qp)
        row = tl.load(START + c) + i
        ok = i < tl.load(LENGTH + c)
        d = tl.arange(0, BD)
        q = tl.load(Q + (qp // NP) * D + d, d < D, 0.)
        key = tl.load(CODE + row[:, None] * D + d[None, :], ok[:, None] & (d[None, :] < D), 0)
        score = tl.sum(key.to(tl.float32) * q[None, :], 1) * tl.load(INV + row, ok, 0.)
        tl.store(OUT + qp * W + i, tl.where(ok, score, -float('inf')), i < W)


def _train(split):
    if split != 'train':
        raise ValueError("datastore fit accepts only split='train'")


def _positive(**params):
    for name, value in params.items():
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f'{name} must be a positive integer')


class KNNDataStore:
    """Centered PCA, unit-normalized keys, per-row symmetric SQ8, paged IVF.

    Each nonempty coarse list is split into pages ordered by first PC. Page
    centroids are the actual routing table; every page contains <=page_size
    vectors. Search scans *every* row of each probed page (no truncation).
    nprobe >= len(store.centers) gives exhaustive search over compressed keys.
    """
    def __init__(self, mean, projection, centers, starts, lengths, codes, inv_norms, values, page_size):
        self.mean, self.projection, self.centers = mean, projection, centers
        self.starts, self.lengths, self.codes = starts, lengths, codes
        self.inv_norms, self.values, self.page_size = inv_norms, values, page_size

    @classmethod
    @torch.no_grad()
    def fit_shards(cls, directory, ranks, hidden_dim, *, split='train', device='cpu',
                   max_entries=None, seed=0, **kwargs):
        """Read prefiltered store.{rank}.{bf16,i32}, with no headers. Sample
        uniformly over eligible rows across ranks *before* materializing keys.
        Shards must already exclude calibration and all non-training sessions.
        """
        _train(split)
        _positive(hidden_dim=hidden_dim)
        if max_entries is not None:
            _positive(max_entries=max_entries)
        if sys.byteorder != 'little':
            raise ValueError('train shards require a little-endian host')
        shards, total = [], 0
        ranks = list(ranks)
        if len(set(ranks)) != len(ranks):
            raise ValueError('duplicate shard rank')
        for r in ranks:
            p = Path(directory) / f'store.{r}.bf16'
            v = Path(directory) / f'store.{r}.i32'
            n, rem = divmod(v.stat().st_size, 4)
            if rem or p.stat().st_size != n * 2 * hidden_dim:
                raise ValueError(f'inconsistent shard sizes for rank {r}')
            if n:
                shards.append((total, n, p, v))
                total += n
        selected = None
        if max_entries is not None and total > max_entries:
            selected = np.sort(np.random.default_rng(seed).choice(total, max_entries, replace=False))

        def batches():
            for off, n, p, v in shards:
                h = torch.from_file(str(p), size=n * hidden_dim, dtype=torch.bfloat16).view(n, hidden_dim)
                y = torch.from_file(str(v), size=n, dtype=torch.int32)
                ix = None if selected is None else selected[np.searchsorted(selected, off):np.searchsorted(selected, off+n)] - off
                for a in range(0, n if ix is None else len(ix), 8192):
                    j = slice(a, a+8192) if ix is None else torch.from_numpy(ix[a:a+8192])
                    yield h[j], y[j]
        return cls._build(batches(), device, seed, **kwargs)

    @classmethod
    @torch.no_grad()
    def fit(cls, train_batches, *, split='train', device='cpu', max_entries=None, seed=0, **kwargs):
        """Consume (hidden[...,D], next_token_ids[...], arg_target_mask[...] bool).
        Targets/masks are aligned, NOT shifted internally. Optional max_entries
        samples train rows uniformly using random priorities, without replacement.
        """
        _train(split)
        if max_entries is not None:
            _positive(max_entries=max_entries)

        def batches():
            reservoir, size = [], 0
            rng = torch.Generator().manual_seed(seed)
            def keep():
                h, y, pri = (torch.cat(xs) for xs in zip(*reservoir))
                j = pri.topk(min(max_entries, len(y))).indices
                return h[j], y[j], pri[j]
            for h, y, m in train_batches:
                if (h.ndim < 2 or h.shape[:-1] != y.shape or m.shape != y.shape or
                        m.dtype != torch.bool or not h.is_floating_point() or y.dtype not in (torch.int64, torch.int32)):
                    raise ValueError('expected float states, aligned integer targets and boolean argument mask')
                h, y = h[m], y[m]
                if not y.numel():
                    continue
                if max_entries is None:
                    yield h, y
                else:
                    reservoir.append((h.cpu(), y.cpu(), torch.rand(len(y), generator=rng, dtype=torch.float64)))
                    size += len(y)
                    if size >= 2 * max_entries:
                        reservoir = [keep()]
                        size = len(reservoir[0][1])
            if reservoir:
                yield keep()[:2]
        return cls._build(batches(), device, seed, **kwargs)

    @classmethod
    def _build(cls, batches, device, seed, projected_dim=64, nlist=None, page_size=256,
               fit_samples=16384, kmeans_iters=4):
        _positive(projected_dim=projected_dim, page_size=page_size, fit_samples=fit_samples,
                  kmeans_iters=kmeans_iters)
        device = torch.device(device)
        keys, ys = [], []
        for h, y in batches:
            keys.append(h.to(device=device))
            ys.append(y.to(device=device))
        if not keys:
            raise ValueError('no train argument targets')
        raw = torch.cat(keys); vals = torch.cat(ys)
        del keys, ys
        n, d = raw.shape
        if vals.min() < 0 or vals.max() > 2**31-1:
            raise ValueError('selected token IDs must fit nonnegative int32')
        if nlist is None:
            nlist = min(1024, math.ceil(n/page_size))
        _positive(nlist=nlist)
        rng = torch.Generator(device=device).manual_seed(seed)
        s = raw[torch.randperm(n, generator=rng, device=device)[:fit_samples]].float()
        with torch.autocast(device_type=device.type, enabled=False):
            mean = s.mean(0)
            if projected_dim < d:
                centered = s - mean
                _, basis = torch.linalg.eigh(centered.T @ centered)
                projection = basis[:, -projected_dim:].flip([1]).contiguous()
            else:
                projection = torch.empty((d, 0), device=device)
            def project(h):
                x = h.float() - mean
                return F.normalize(x @ projection if projection.numel() else x, dim=1)
            s = project(s)
            nc = min(nlist, len(s))
            centers = s[:nc].clone()
            for _ in range(kmeans_iters):
                labels = (s @ centers.T).argmax(1)
                sums = torch.zeros_like(centers).index_add_(0, labels, s)
                centers = F.normalize(torch.where(sums.norm(dim=1, keepdim=True)>0, sums, centers), dim=1)
            codes = torch.empty((n, s.shape[1]), device=device, dtype=torch.int8)
            group = torch.empty(n, device=device, dtype=torch.long)
            pc = torch.empty(n, device=device)
            for a in range(0, n, 8192):
                j = slice(a, a+8192)
                x = project(raw[j]); group[j] = (x @ centers.T).argmax(1); pc[j] = x[:, 0]
                codes[j] = (x * (127 / x.abs().amax(1, keepdim=True).clamp_min(1e-12))).round().clamp(-127,127).to(torch.int8)
            if not torch.isfinite(pc).all():
                raise ValueError('non-finite train hidden state')
            del raw
            by_pc = pc.argsort(stable=True)
            order = by_pc[group[by_pc].argsort(stable=True)]
            codes = codes[order]; vals = vals[order].int()
            counts = group.bincount(minlength=nc)
            offsets = counts.cumsum(0) - counts
            row = torch.arange(n, device=device)
            starts = row[((row - offsets[group[order]]) % page_size) == 0]
            lengths = torch.diff(starts, append=row.new_tensor([n]))
            # Mean unit key in each page. Bound the float working set during fit.
            page = torch.repeat_interleave(torch.arange(len(starts), device=device), lengths, output_size=n)
            centers = s.new_zeros((len(starts), s.shape[1])); inv = s.new_empty(n)
            for a in range(0, n, 8192):
                j = slice(a, a+8192); z = codes[j].float()
                inv[j] = z.norm(dim=1).clamp_min(1).reciprocal()
                centers.index_add_(0, page[j], z * inv[j,None])
            return cls(mean, projection, F.normalize(centers,dim=1), starts, lengths, codes, inv, vals,
                       min(page_size, int(lengths.max())))

    @torch.no_grad()
    def neighbors(self, hidden, *, query_mask=None, k=8, nprobe=4):
        """Return (token IDs, raw projected cosine scores) shaped [...,k].
        Missing/masked slots are (0,-inf). Duplicate token IDs are intentional.
        Equal coarse scores favor lower page ID; equal neighbor scores favor
        probe order then row order. No mutable cache or cross-query adaptation.
        """
        _positive(k=k, nprobe=nprobe)
        shape, device = hidden.shape[:-1], self.mean.device
        if hidden.shape[-1] != self.mean.numel() or hidden.device != device or not hidden.is_floating_point():
            raise ValueError('query must be floating point, same device and hidden dimension as store')
        h = hidden.reshape(-1, hidden.shape[-1]); active = None
        if query_mask is not None:
            if query_mask.shape != shape or query_mask.dtype != torch.bool or query_mask.device != device:
                raise ValueError('expected aligned boolean prefix mask')
            active = query_mask.reshape(-1).nonzero().flatten()
        nq = len(h) if active is None else len(active)
        ids = torch.zeros((len(h), k), device=device, dtype=torch.long)
        scores = torch.full_like(ids, -torch.inf, dtype=torch.float32)
        npb, w = min(nprobe,len(self.centers)), self.page_size
        # Fixed GEMM shape, including the final tile, for prefix-invariant routing.
        tile = min(128, max(1, (1<<17)//(npb*w)))
        with torch.autocast(device_type=device.type, enabled=False):
            for a in range(0, nq, tile):
                j = slice(a, min(nq,a+tile)) if active is None else active[a:a+tile]
                x = h[j].float() - self.mean; m = len(x)
                if m < tile:
                    x = F.pad(x,(0,0,0,tile-m))
                q = F.normalize(x @ self.projection if self.projection.numel() else x,dim=1)
                coarse = (q @ self.centers.T)[:m]
                probes = coarse.argsort(dim=1, descending=True, stable=True)[:,:npb].contiguous()
                if device.type == 'cuda' and triton is not None:
                    sim = q.new_empty((m,npb,w))
                    _scan[(m*npb,triton.cdiv(w,16))](q, probes, self.starts,self.lengths,self.codes,
                        self.inv_norms,sim,q.shape[1],triton.next_power_of_2(q.shape[1]),w,npb,16)
                else:
                    i = torch.arange(w,device=device)
                    rows = (self.starts[probes][:,:,None] + i).clamp_max(len(self.codes)-1)
                    sim = (self.codes[rows].float()*q[:m,None,None,:]).sum(-1)*self.inv_norms[rows]
                    sim.masked_fill_(i >= self.lengths[probes][:,:,None], -torch.inf)
                sim = sim.flatten(1)
                ix = sim.argsort(dim=1,descending=True,stable=True)[:,:k]; nk = ix.shape[1]
                sc = sim.gather(1,ix)
                rows = self.starts[probes.gather(1,ix//w)] + ix%w
                ids[j,:nk] = self.values[rows.clamp_max(len(self.values)-1)].long().masked_fill(~torch.isfinite(sc),0)
                scores[j,:nk] = sc
        return ids.reshape(*shape,k), scores.reshape(*shape,k)

    def search(self, hidden, *, query_mask=None, k=8, nprobe=4, temperature=0.1):
        """As neighbors, but probabilities sum to 1 on active rows, 0 otherwise.
        Sum mass across matching token IDs (scatter_add, not scatter).
        """
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('temperature must be finite and positive')
        ids, s = self.neighbors(hidden, query_mask=query_mask, k=k, nprobe=nprobe)
        peak = s[..., :1].nan_to_num(neginf=0.)
        w = ((s-peak)/temperature).exp()
        return ids, w/w.sum(-1,keepdim=True).clamp_min(1.)

    def save(self, path):
        torch.save({'version': 1, **vars(self)}, path)

    @classmethod
    def load(cls, path, *, device='cpu'):
        state = torch.load(path, map_location=device, weights_only=True)
        if state.pop('version') != 1:
            raise ValueError('unsupported datastore version')
        return cls(**state)
