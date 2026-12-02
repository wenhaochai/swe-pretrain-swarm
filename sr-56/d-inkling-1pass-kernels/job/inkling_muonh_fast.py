"""Drop-in Inkling 2 Mini MuonH matrix update. Call patch_muonh(train) before
constructing train.MuonH. The optimizer/checkpoint layout and wait protocol stay
stock. Inactive (grad is None) parameters are skipped, not treated as zeros.

Keep the stock batched GEMMs, Frobenius reductions, dtype, and TF32 setting.
Only the FP32 pointwise polynomial epilogues are fused on CUDA: two launches
rather than five per iteration, without FMA contraction or BF16 casts. Without
Triton or for other dtypes/layouts use ordinary PyTorch operations.
"""
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _combine_kernel(x, y, out, n, a: tl.constexpr, b: tl.constexpr,
                        BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        left = tl.load(x + i, i < n, other=0.) * a
        right = tl.load(y + i, i < n, other=0.)
        if b != 1.:
            right = right * b
        tl.store(out + i, left + right, i < n)


def _combine(x, y, a, b):
    # y is a fresh contiguous GEMM result and can be overwritten elementwise.
    n = y.numel()
    _combine_kernel[(triton.cdiv(n, 256),)](x, y, y, n, a, b, 256, enable_fp_fusion=False)
    return y


def newton_schulz(G, steps=5, eps=1e-5):
    """Stock orientation convention: G is the already oriented [batch,r,c] stack."""
    x = G / (torch.linalg.matrix_norm(G, keepdim=True) + eps)
    fuse = (triton is not None and x.is_cuda and x.dtype == torch.float32
            and x.ndim == 3 and x.is_contiguous() and x.numel() != 0
            and not x.requires_grad and not torch.is_autocast_enabled('cuda'))
    for _ in range(steps):
        gram = x @ x.mT
        gram2 = gram @ gram
        if fuse:
            poly = _combine(gram, gram2, -4.7750, 2.0315)
            x = _combine(x, poly @ x, 3.4445, 1.)
        else:
            poly = -4.7750 * gram + 2.0315 * gram2
            x = 3.4445 * x + poly @ x
    return x


def patch_muonh(train):
    """Install before optimizer construction. No changes to existing instances."""
    if getattr(train.MuonH, '_inkling_muonh_fast', False):
        return train.MuonH

    class FastMuonH(train.MuonH):
        _inkling_muonh_fast = True

        @torch.no_grad()
        def step(self, lr, adam_lr, wait=lambda group: None):
            self.t += 1
            stats = {}
            wait('muon')
            # Filter *after* wait. A zero tensor is active (old momentum matters).
            active = [i for i, p in enumerate(self.muon) if p.grad is not None]
            if active:
                grads = [self.muon[i].grad for i in active]
                stats['gnorm_muon'] = train.clip_(grads, self.mgn)
                buffers = [self.buf[i] for i in active]
                torch._foreach_mul_(buffers, self.m)
                torch._foreach_add_(buffers, grads)
                updates = dict(zip(active, torch._foreach_add(grads, torch._foreach_mul(buffers, self.m))))
                for group in self.groups.values():
                    ids = [i for i in group if i in updates]
                    if not ids:
                        continue
                    ps, us = [], []
                    for i in ids:
                        p, u = self.muon[i], updates.pop(i)
                        if p.shape[0] > p.shape[1]:
                            p, u = p.mT, u.mT
                        ps.append(p)
                        us.append(u)
                    newp = train.norm_preserving(torch.stack(ps), newton_schulz(torch.stack(us)), lr)
                    torch._foreach_copy_(ps, newp.unbind(0))
            else:
                stats['gnorm_muon'] = self.head.new_zeros(())

            wait('head')
            gh = self.head.grad
            if gh is not None:
                stats['gnorm_head'] = train.clip_([gh], self.mgn)
                train._adamh_c(self.head, gh, self.h_mu, self.h_nu, torch.tensor(lr, device=gh.device),
                               self.b1, self.b2, torch.tensor(1 - self.b1 ** self.t, device=gh.device),
                               torch.tensor(1 - self.b2 ** self.t, device=gh.device), self.eps)
            else:
                stats['gnorm_head'] = self.head.new_zeros(())
            wait('adam')
            grads = [p.grad for p in self.adam_params if p.grad is not None]
            stats['gnorm_adam'] = train.clip_(grads, self.mgn) if grads else self.head.new_zeros(())
            for grp in self.adam.param_groups:
                grp['lr'] = adam_lr
            self.adam.step()
            return stats

    train.MuonH = FastMuonH
    return FastMuonH
