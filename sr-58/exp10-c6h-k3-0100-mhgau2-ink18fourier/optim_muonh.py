"""Zero-padding ZeRO-1 ShardedMuonH (2D Linear + 3D MoE expert Frobenius spheres) + RowEq-AdamH + Adam + Sphere-SWA/BEMA.

Extends exp04's verified `ShardedMuonH` with:
  - Optional `RowEq-AdamH` (`head_row_eq > 0`): gentle per-row radial norm equilibrium on `lm_head.weight`
    prior to global Frobenius sphere projection (prevents high-frequency memorized training token rows from
    radially cannibalizing rare/unseen-repo token rows across multi-epoch training; zero extra memory/NCCL/eval cost).
"""
from __future__ import annotations

import math
import torch
import torch.distributed as dist

NS_COEFFS = (3.4445, -4.7750, 2.0315)


def newton_schulz(G: torch.Tensor, steps: int = 5, eps: float = 1e-5) -> torch.Tensor:
    """Batched zeropower_via_newtonschulz5, G [n, r, c] f32 with r <= c."""
    X = G / (torch.linalg.matrix_norm(G, keepdim=True) + eps)
    a, b, c = NS_COEFFS
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X


def norm_preserving(P: torch.Tensor, U: torch.Tensor, lr: float) -> torch.Tensor:
    """Frobenius norm-preserving spherical step per matrix of stack P [n, r, c]."""
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * pn


def clip_(grads: list[torch.Tensor], max_norm: float) -> torch.Tensor:
    if not grads:
        return torch.zeros(())
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
    if max_norm > 0:
        torch._foreach_mul_(grads, torch.clamp(max_norm / norm.clamp(min=1e-12), max=1.0))
    return norm


def _adamh(W, g, mu, nu, lr, b1, b2, bc1, bc2, eps, row_eq: float = 0.0, priv_dim: int = 0):
    mu.lerp_(g, 1.0 - b1)
    nu.mul_(b2).addcmul_(g, g, value=1.0 - b2)
    u = (mu / bc1) / ((nu / bc2).sqrt() + eps)
    Wf = W.float()
    pn = torch.linalg.matrix_norm(Wf)
    un = torch.linalg.matrix_norm(u).clamp(min=1e-10)
    newp = Wf - lr * u * (pn / un)
    if row_eq > 0.0 and lr > 0.0:
        alpha = min(0.05, float(lr) * float(row_eq))
        if 0 < priv_dim < Wf.shape[1]:
            sl = newp[:, :priv_dim]
            pn_sl = torch.linalg.matrix_norm(sl)
            r0 = pn_sl / math.sqrt(float(Wf.shape[0]))
            rc = torch.linalg.vector_norm(sl, dim=-1, keepdim=True).clamp(min=1e-10)
            rt = rc * (1.0 - alpha) + r0 * alpha
            newp = torch.cat((sl * (rt / rc), newp[:, priv_dim:]), dim=-1)
        else:
            r0 = pn / math.sqrt(float(Wf.shape[0]))
            rc = torch.linalg.vector_norm(newp, dim=-1, keepdim=True).clamp(min=1e-10)
            rt = rc * (1.0 - alpha) + r0 * alpha
            newp = newp * (rt / rc)
    newp = newp * (pn / torch.linalg.matrix_norm(newp).clamp(min=1e-10))
    W.copy_(newp.to(W.dtype))


class ShardedMuonH:
    """Zero-padding ZeRO-1 MuonH + RowEq-AdamH (lm_head) + Adam (embed, norms, sconv, router, queries, optional aux)."""

    def __init__(
        self,
        model,
        extra_adam_params: list[torch.nn.Parameter] | None = None,
        momentum: float = 0.95,
        beta1: float = 0.9,
        beta2: float = 0.98,
        eps: float = 1e-20,
        max_grad_norm: float = 1.0,
        head_row_eq: float = 0.0,
        wd_emb: float = 0.0,
        rank: int = 0,
        world: int = 1,
    ):
        self.m = float(momentum)
        self.b1 = float(beta1)
        self.b2 = float(beta2)
        self.eps = float(eps)
        self.mgn = float(max_grad_norm)
        self.head_row_eq = float(head_row_eq)
        self.wd_emb = float(wd_emb)
        self.rank = int(rank)
        self.world = int(world)
        self.t = 0
        self.b1_prod = 1.0
        self.b2_prod = 1.0

        self.muon_params: list[torch.nn.Parameter] = []
        self.items: list[tuple[torch.nn.Parameter, int | None, bool, tuple[int, int]]] = []
        seen_ids: set[int] = set()

        for blk in model.layers:
            for _, p in blk.named_parameters():
                if not p.requires_grad:
                    continue
                if p.ndim == 2 and not getattr(p, "_adam_only", False):
                    self.muon_params.append(p)
                    seen_ids.add(id(p))
                    r, c = p.shape
                    tr = r > c
                    key = (c, r) if tr else (r, c)
                    self.items.append((p, None, tr, key))
                elif p.ndim == 3 and getattr(p, "_is_moe_expert", False):
                    self.muon_params.append(p)
                    seen_ids.add(id(p))
                    E, r, c = p.shape
                    tr = r > c
                    key = (c, r) if tr else (r, c)
                    for e in range(E):
                        self.items.append((p, e, tr, key))

        self.head = model.lm_head.weight
        self.head_priv_dim = (self.head.shape[1] // 2) if getattr(model, "head_surface_rows", None) is not None else 0
        seen_ids.add(id(self.head))

        self.adam_params: list[torch.nn.Parameter] = []
        for p in model.parameters():
            if p.requires_grad and id(p) not in seen_ids:
                self.adam_params.append(p)
                seen_ids.add(id(p))

        n_model_req = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_part = sum(p.numel() for p in self.muon_params) + self.head.numel() + sum(p.numel() for p in self.adam_params)
        assert n_part == n_model_req, f"Parameter partition mismatch: {n_part} vs {n_model_req}"

        if extra_adam_params:
            for p in extra_adam_params:
                if p.requires_grad and id(p) not in seen_ids:
                    self.adam_params.append(p)
                    seen_ids.add(id(p))

        shape_groups: dict[tuple[int, int], list[int]] = {}
        for idx, (_, _, _, key) in enumerate(self.items):
            shape_groups.setdefault(key, []).append(idx)

        self.owner_of: list[int] = [0] * len(self.items)
        self.rank_items: list[list[int]] = [[] for _ in range(self.world)]
        self.local_groups: dict[tuple[int, int], list[int]] = {}

        rr = 0
        for key in sorted(shape_groups.keys()):
            idxs = shape_groups[key]
            for idx in idxs:
                owner = rr % self.world
                rr += 1
                self.owner_of[idx] = owner
                self.rank_items[owner].append(idx)
                if owner == self.rank:
                    self.local_groups.setdefault(key, []).append(idx)

        self.local_bufs: dict[int, torch.Tensor] = {}
        for idx in self.rank_items[self.rank]:
            p, sl, _, _ = self.items[idx]
            mat = p if sl is None else p[sl]
            self.local_bufs[idx] = torch.zeros_like(mat, dtype=torch.float32)

        self.rank_flat_sizes: list[int] = []
        for r in range(self.world):
            tot = 0
            for idx in self.rank_items[r]:
                p, sl, _, _ = self.items[idx]
                tot += (p.numel() if sl is None else p[sl].numel())
            self.rank_flat_sizes.append(tot)

        self.h_mu = torch.zeros_like(self.head, dtype=torch.float32)
        self.h_nu = torch.zeros_like(self.head, dtype=torch.float32)

        self.emb_params: list[torch.nn.Parameter] = [
            p for p in self.adam_params if getattr(p, "_is_embed", False)
        ]

        self.adam = torch.optim.Adam(
            self.adam_params,
            lr=0.0,
            betas=(self.b1, self.b2),
            eps=self.eps,
            weight_decay=0.0,
            fused=bool(self.head.is_cuda),
        )

    def set_beta2(self, new_b2: float):
        self.b2 = float(new_b2)
        for grp in self.adam.param_groups:
            grp["betas"] = (self.b1, self.b2)

    @torch.no_grad()
    def step(self, lr: float, adam_lr: float, head_lr: float | None = None, wait=lambda group: None) -> dict:
        self.t += 1
        self.b1_prod *= self.b1
        self.b2_prod *= self.b2
        bc1 = 1.0 - self.b1_prod
        bc2 = 1.0 - self.b2_prod
        h_lr = float(lr if head_lr is None else head_lr)
        stats = {}

        wait("muon")
        muon_grads = [p.grad for p in self.muon_params if p.grad is not None]
        stats["gnorm_muon"] = clip_(muon_grads, self.mgn)

        for key, idxs in self.local_groups.items():
            U_list = []
            P_list = []
            valid_idxs = []
            for idx in idxs:
                p, sl, tr, _ = self.items[idx]
                if p.grad is None:
                    continue
                g = (p.grad if sl is None else p.grad[sl]).float()
                buf = self.local_bufs[idx]
                buf.mul_(self.m).add_(g)
                u = g + self.m * buf
                mat = (p if sl is None else p[sl]).float()
                U_list.append(u.mT if tr else u)
                P_list.append(mat.mT if tr else mat)
                valid_idxs.append(idx)
            if not valid_idxs:
                continue
            U = torch.stack(U_list, dim=0)
            P = torch.stack(P_list, dim=0)
            newP = norm_preserving(P, newton_schulz(U), lr)
            for idx, q in zip(valid_idxs, newP.unbind(0)):
                p, sl, tr, _ = self.items[idx]
                out_q = q.mT if tr else q
                if sl is None:
                    p.copy_(out_q.to(p.dtype))
                else:
                    p[sl].copy_(out_q.to(p.dtype))

        if self.world > 1:
            device = self.head.device
            bufs = [torch.empty(sz, dtype=torch.float32, device=device) for sz in self.rank_flat_sizes]
            if self.rank_flat_sizes[self.rank] > 0:
                offset = 0
                my_buf = bufs[self.rank]
                for idx in self.rank_items[self.rank]:
                    p, sl, _, _ = self.items[idx]
                    mat = p if sl is None else p[sl]
                    n = mat.numel()
                    my_buf[offset:offset + n].copy_(mat.detach().float().reshape(-1))
                    offset += n
            works = []
            for r in range(self.world):
                if self.rank_flat_sizes[r] > 0:
                    works.append(dist.broadcast(bufs[r], src=r, async_op=True))
            for w in works:
                w.wait()
            for r in range(self.world):
                if r == self.rank or self.rank_flat_sizes[r] == 0:
                    continue
                offset = 0
                rbuf = bufs[r]
                for idx in self.rank_items[r]:
                    p, sl, _, _ = self.items[idx]
                    mat = p if sl is None else p[sl]
                    n = mat.numel()
                    mat.copy_(rbuf[offset:offset + n].view_as(mat).to(mat.dtype))
                    offset += n

        wait("head")
        gh = self.head.grad
        if gh is not None:
            stats["gnorm_head"] = clip_([gh], self.mgn)
            _adamh(
                self.head, gh.float(), self.h_mu, self.h_nu,
                h_lr, self.b1, self.b2, bc1, bc2, self.eps,
                row_eq=self.head_row_eq,
                priv_dim=self.head_priv_dim,
            )
        else:
            stats["gnorm_head"] = torch.zeros((), device=self.head.device)

        wait("adam")
        adam_grads = [p.grad for p in self.adam_params if p.grad is not None]
        stats["gnorm_adam"] = clip_(adam_grads, self.mgn)
        if self.wd_emb > 0.0 and adam_lr > 0.0:
            decay = 1.0 - float(adam_lr) * self.wd_emb
            if decay < 1.0:
                for p in self.emb_params:
                    p.mul_(decay)
        for grp in self.adam.param_groups:
            grp["lr"] = adam_lr
        self.adam.step()
        return stats


class SphereWeightTracker:
    """CPU-resident SWA or BEMA weight tracker with exact Frobenius-sphere projection for MuonH + AdamH weights."""

    def __init__(self, model, mode: str = "swa", beta: float = 0.995):
        self.mode = mode
        self.beta = float(beta)
        self.n = 0
        self.accum: dict[str, torch.Tensor] = {}
        self.sphere_norms: dict[str, tuple[torch.Tensor, bool]] = {}
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name == "lm_head.weight":
                    self.sphere_norms[name] = (torch.linalg.matrix_norm(p.detach().float().cpu()), False)
                elif name.startswith("layers."):
                    if p.ndim == 2 and not getattr(p, "_adam_only", False):
                        self.sphere_norms[name] = (torch.linalg.matrix_norm(p.detach().float().cpu()), False)
                    elif p.ndim == 3 and getattr(p, "_is_moe_expert", False):
                        norms = torch.linalg.matrix_norm(p.detach().float().cpu())
                        self.sphere_norms[name] = (norms, True)

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        sd = model.state_dict()
        if self.n == 1:
            for k, v in sd.items():
                self.accum[k] = v.detach().float().cpu().clone()
            return
        w = (1.0 / float(self.n)) if self.mode == "swa" else (1.0 - self.beta)
        for k, v in sd.items():
            if v.is_floating_point():
                self.accum[k].lerp_(v.detach().float().cpu(), w)
            else:
                self.accum[k].copy_(v.detach().cpu())

    @torch.no_grad()
    def export_state_dict(self, project_sphere: bool = True) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for k, v in self.accum.items():
            t = v.clone()
            if project_sphere and k in self.sphere_norms:
                target_norm, is_3d = self.sphere_norms[k]
                if is_3d:
                    cur = torch.linalg.matrix_norm(t).clamp(min=1e-10)
                    t.mul_((target_norm / cur)[:, None, None])
                else:
                    cur = torch.linalg.matrix_norm(t).clamp(min=1e-10)
                    t.mul_(target_norm / cur)
            out[k] = t
        return out
