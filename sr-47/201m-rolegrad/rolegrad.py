"""Train-only cross-batch comparison of unweighted, ordinary CE head gradients."""
import math

import torch
import torch.distributed as dist
import torch.nn.functional as F


class RoleGrad:
    """Compare current role gradients with a lagged mixture of argument roles 6/7.

    observe takes flat, target-aligned h[N,D], W[V,D], tgt/cat/valid[N]. Call
    reweight on the nine base weights *before* observe to affect only future
    batches. Neither operation modifies model tensors or their gradients.
    """
    sample_cap = 512
    min_tokens = 5
    min_comparisons = 3

    def __init__(self, v, d, device, seed):
        # Ranks must share a sketch basis, but not sampling offsets.
        g = torch.Generator(device=device).manual_seed(seed + 856)
        dtype = torch.bfloat16 if torch.device(device).type == 'cuda' else torch.float32
        self.U = (torch.randn(v, 32, device=device, generator=g) / math.sqrt(32)).to(dtype)
        self.V = (torch.randn(d, 16, device=device, generator=g) / 4).to(dtype)
        rank = dist.get_rank() if dist.is_initialized() else 0
        self.rng = torch.Generator(device=device).manual_seed(seed + 1234 + rank)
        self.roles = torch.arange(9, device=device)
        self.aux = (self.roles != 6) & (self.roles != 7)
        self.ref = torch.zeros(512, device=device)
        self.count = torch.zeros(9, device=device)  # EMA frequencies for mass normalization
        self.seen = torch.zeros(9, device=device, dtype=torch.long)
        self.comparisons = torch.zeros_like(self.seen)
        self.agree = torch.zeros_like(self.count)
        self.weight = torch.ones_like(self.count)
        self.it = 0

    @torch.no_grad()
    def observe(self, h, W, tgt, cat, valid):
        n = tgt.numel()
        if (tgt.shape != (n,) or cat.shape != (n,) or valid.shape != (n,)
                or h.shape != (n, self.V.shape[0]) or W.shape != (self.U.shape[0], self.V.shape[0])):
            raise ValueError('expected h[N,D], W[V,D], and flat target-aligned tgt/cat/valid[N]')
        if n > self.sample_cap:
            # One token from each disjoint stratum: no duplicates or N-sized permutation.
            edges = torch.arange(self.sample_cap + 1, device=h.device) * n // self.sample_cap
            jitter = torch.rand(self.sample_cap, device=h.device, generator=self.rng)
            ix = edges[:-1] + (jitter * edges.diff()).long()
            h, tgt, cat, valid = h[ix], tgt[ix], cat[ix], valid[ix]

        y, role = tgt.long(), cat.long()
        keep = valid.bool() & (y >= 0) & (y < W.shape[0]) & (role >= 0) & (role < 9)
        # Mask before lookup and matmul: sentinel IDs and NaNs in ignored rows
        # cannot index the sketch or leak through a zero-times-NaN reduction.
        a = torch.where(keep[:, None], h.to(self.V.dtype), 0.)
        y = torch.where(keep, y, 0)
        p = (a @ W.to(a.dtype).T).float().softmax(-1).to(a.dtype)
        # U.T @ ((p - onehot(y)) outer h) @ V, without forming a [V,D] gradient.
        err = (p @ self.U).float() - self.U[y].float()
        feat = (err[:, :, None] * (a @ self.V).float()[:, None, :]).flatten(1)
        membership = ((role[:, None] == self.roles) & keep[:, None]).float()
        packed = membership.T @ torch.cat((feat, torch.ones_like(feat[:, :1])), dim=1)
        if dist.is_initialized():
            dist.all_reduce(packed)  # sums first, then a single cross-rank cosine
        sums, count = packed[:, :-1], packed[:, -1]

        # Compute cosine BEFORE updating the reference. Use sums (not equally
        # weighted role means) so both argument roles contribute per token.
        cos = F.cosine_similarity(sums, self.ref[None], dim=1)
        usable = (count >= self.min_tokens) & (sums.norm(dim=1) > 1e-8) & (self.ref.norm() > 1e-8)
        self.agree = torch.where(usable, self.agree.lerp(cos, .12), self.agree)
        self.comparisons += usable.long()
        arg_sum = sums[6:8].sum(0)
        self.ref = torch.where(count[6:8].sum() >= self.min_tokens, self.ref.lerp(arg_sum, .08), self.ref)
        self.seen += count.long()
        self.count = torch.where(count.sum() > 0, self.count.lerp(count, .08), self.count)
        self.weight = torch.where(self._active(), (.6 * self.agree).exp(), 1.)
        self.it += 1

    def _active(self):
        return self.aux & (self.comparisons >= self.min_comparisons)

    @torch.no_grad()
    def reweight(self, w):
        if w.shape != (9,):
            raise ValueError('expected nine base role weights')
        # Normalize only supported auxiliaries. Unmeasured roles, arguments,
        # and roles with zero base weight are left exactly as scheduled.
        active = self._active()
        mass = torch.where(active, w * self.count, 0.)
        post = (mass * self.weight).sum()
        scale = torch.where(post > 0, mass.sum() / post.clamp_min(1e-30), 1.)
        return torch.where(active, w * self.weight * scale, w)

    def report(self):
        """JSON-safe, rank-local snapshot; host transfer only when requested."""
        return dict(observations=self.it, sample_cap=self.sample_cap,
                    sampled_valid=self.seen.tolist(), comparisons=self.comparisons.tolist(),
                    cosine_ema=self.agree.tolist(), raw_multiplier=self.weight.tolist())
