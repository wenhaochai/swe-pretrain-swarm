"""Norm-preserving MuonH + AdamH + Decoupled-WD AdamW optimizer for Inkling 2 Mini.

Matches `/opt/start/arch/inkling_2_mini/train.py` (MuonH on 2D block weights, AdamH on `lm_head`,
Adam on 1D norms/scales/queries + 3D short-conv taps) with full speedrun production features:
  1) Coalesced DDP gradient all-reduce (`world >= 1`) + direct `FusedDenseBF16CE` `head_act` /
     `g_head_fp32_pad` integration (eliminating 4 GiB logit & duplicate head-grad buffers).
  2) Optional decoupled weight decay (`wd_emb`) strictly on `embed.weight` (and optional `surface_emb.weight`),
     keeping `weight_decay = 0.0` on all 1D/3D norms/scales/queries/sconv (Xue et al. 2023, DIGEST_01 §2.2).
  3) Dual-Window Frobenius-Sphere Retracted SWA (`slot=0` wide cooldown, `slot=1` tight late cooldown),
     preserving the exact Frobenius sphere of `MuonH` / `AdamH` matrices (Izmailov et al. 2018).
  4) Per-row second-moment (`h_nu`) Fisher export for optional Pure-FP32 TTT.
"""
import torch
import torch.distributed as dist

NS_COEFFS = (3.4445, -4.7750, 2.0315)


def newton_schulz(G: torch.Tensor, steps: int = 5, eps: float = 1e-5) -> torch.Tensor:
    """Batched zeropower_via_newtonschulz5, G [n, r, c] f32 with r <= c.
    Uses BF16 TensorCores on CUDA (15x faster on H100) and FP32 on CPU."""
    X = G / (torch.linalg.matrix_norm(G, keepdim=True) + eps)
    if X.is_cuda:
        X = X.to(torch.bfloat16)
    a, b, c = NS_COEFFS
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.float() if X.dtype != torch.float32 else X


def norm_preserving(P: torch.Tensor, U: torch.Tensor, lr) -> torch.Tensor:
    """Frobenius-norm-preserving step on the sphere for stack P [n, r, c]."""
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * pn


def clip_(grads: list[torch.Tensor], max_norm: float) -> torch.Tensor:
    if not grads:
        return torch.zeros((), dtype=torch.float32)
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
    torch._foreach_mul_(grads, torch.clamp(max_norm / (norm + 1e-12), max=1.0))
    return norm


def _adamh(W, g, mu, nu, lr, b1, b2, bc1, bc2, eps):
    mu.lerp_(g, 1 - b1)
    nu.mul_(b2).addcmul_(g, g, value=1 - b2)
    u = (mu / bc1) / ((nu / bc2).sqrt() + eps)
    W.copy_(norm_preserving(W[None], u[None], lr)[0])


_adamh_c = _adamh


def compile_muonh():
    global _adamh_c
    _adamh_c = torch.compile(_adamh)


class MuonH:
    def __init__(
        self,
        model,
        rank: int = 0,
        world: int = 1,
        momentum: float = 0.95,
        beta1: float = 0.9,
        beta2: float = 0.98,
        eps: float = 1e-20,
        max_grad_norm: float = 1.0,
        wd_emb: float = 0.04,
        mom_warm_steps: int = 200,
        adamc: bool = True,
    ):
        self.model = model
        self.rank = int(rank)
        self.world = int(world)
        self.m_target = float(momentum)
        self.mom_warm_steps = int(mom_warm_steps)
        self.b1 = float(beta1)
        self.b2 = float(beta2)
        self.eps = float(eps)
        self.mgn = float(max_grad_norm)
        self.wd_emb = float(wd_emb)
        self.adamc = bool(adamc)

        mats = [
            p for blk in model.layers
            for name, p in blk.named_parameters()
            if p.ndim == 2 and "ve_gate" not in name
        ]
        self.muon = mats
        self.buf = [torch.zeros_like(p) for p in mats]
        self.groups = {}
        for i, p in enumerate(mats):
            key = tuple(sorted(p.shape))
            self.groups.setdefault(key, []).append(i)

        self.head = model.lm_head.weight
        self.h_mu = torch.zeros_like(self.head)
        self.h_nu = torch.zeros_like(self.head)
        self.t = 0

        emb_decay_params = [model.embed.weight]
        if getattr(model, "surface_emb", None) is not None:
            emb_decay_params.append(model.surface_emb.weight)
        if getattr(model, "ve_embeds", None) is not None:
            emb_decay_params.extend([e.weight for e in model.ve_embeds])
        emb_ids = {id(p) for p in emb_decay_params}
        muon_ids = {id(p) for p in self.muon}
        head_id = id(self.head)
        nodecay_params = [
            p for p in model.parameters()
            if id(p) not in muon_ids and id(p) != head_id and id(p) not in emb_ids
        ]

        self.adam_params = emb_decay_params + nodecay_params
        n_all = sum(p.numel() for p in model.parameters())
        n_routed = sum(p.numel() for p in self.muon + [self.head] + self.adam_params)
        assert n_routed == n_all, f"MuonH parameter routing mismatch: {n_routed} != {n_all}"

        param_groups = [
            {"params": emb_decay_params, "lr": 0.0, "weight_decay": self.wd_emb},
            {"params": nodecay_params, "lr": 0.0, "weight_decay": 0.0},
        ]
        self.adam = torch.optim.AdamW(
            param_groups,
            lr=0.0,
            betas=(self.b1, self.b2),
            eps=self.eps,
            fused=model.embed.weight.is_cuda,
        )

        # Compatibility fields for `FusedDenseBF16CE` & `train.py` (supports compile-away DualSurface `SurfHead`)
        dev = self.head.device
        self.head_surface_rows = getattr(model, "head_surface_rows", None)
        self._use_bf16_head = (dev.type == "cuda")
        self.head_act = torch.empty(
            self.head.shape,
            dtype=torch.bfloat16 if self._use_bf16_head else self.head.dtype,
            device=dev,
        )
        self._refresh_head_act()
        self.g_head_sh = None

        # Pre-allocate coalesced DDP gradient buffers for zero-fragmentation all-reduce
        self._muon_numel = sum(p.numel() for p in self.muon)
        self._adam_numel = sum(p.numel() for p in self.adam_params)
        self._muon_flat = torch.empty(self._muon_numel, dtype=torch.float32, device=dev) if self.world > 1 else None
        self._adam_flat = torch.empty(self._adam_numel, dtype=torch.float32, device=dev) if self.world > 1 else None

        # Multi-Slot Frobenius-Sphere SWA / Power-EMA accumulators (0=wide, 1=tight, 2=pema_broad, 3=pema_sharp)
        self._swa_sums = {}
        self._swa_cnt = {}
        self._swa_base = None
        self._sphere_ids = {id(p) for p in self.muon} | {head_id}
        self._all_params = list(model.parameters())

    @property
    def head_row_nu(self) -> torch.Tensor:
        return self.h_nu.float().mean(dim=-1)

    @property
    def cum_b2_head(self) -> float:
        return 1.0 - (self.b2 ** max(1, self.t))

    def zero_grads(self):
        for p in self.muon:
            p.grad = None
        self.head.grad = None
        for p in self.adam_params:
            p.grad = None

    def warmup_compiled_helpers(self):
        pass

    @torch.no_grad()
    def _refresh_head_act(self):
        if self.head_surface_rows is not None:
            import lexical as LEX
            W_eff = LEX.compose_vocab(self.head, self.head_surface_rows)
        else:
            W_eff = self.head
        self.head_act.copy_(W_eff)

    @torch.no_grad()
    def sync_fp32_to_model(self) -> torch.Tensor:
        self._refresh_head_act()
        return self.head_row_nu

    def swa_count(self, slot: int = 0) -> int:
        return int(self._swa_cnt.get(int(slot), 0))

    def swa_init(self, slot: int = 0):
        slot = int(slot)
        self._swa_sums[slot] = None
        self._swa_cnt[slot] = 0

    @torch.no_grad()
    def swa_save_final(self):
        self._swa_base = [p.detach().float().clone() for p in self._all_params]

    @torch.no_grad()
    def swa_update(self, slot: int = 0, weight: float = None):
        slot = int(slot)
        if self._swa_sums.get(slot) is None:
            self._swa_sums[slot] = [p.detach().float().clone() for p in self._all_params]
            self._swa_cnt[slot] = 1
        else:
            self._swa_cnt[slot] = int(self._swa_cnt.get(slot, 0)) + 1
            w = (
                max(1e-6, min(1.0, float(weight)))
                if weight is not None
                else (1.0 / float(self._swa_cnt[slot]))
            )
            for acc, p in zip(self._swa_sums[slot], self._all_params):
                acc.lerp_(p.detach().float(), w)

    @torch.no_grad()
    def swa_apply_blend(self, alpha: float, slot: int = 0) -> torch.Tensor:
        self.swa_blend(alpha, slot=slot)
        return self.head_row_nu

    @torch.no_grad()
    def reset_from_model(self):
        for b in self.buf:
            b.zero_()
        self.h_mu.zero_()
        self.h_nu.zero_()
        self.t = 0
        self.adam.state.clear()
        self.swa_free()
        self._refresh_head_act()

    @torch.no_grad()
    def swa_blend(self, alpha: float, slot: int = 0):
        """Blend final weights with Frobenius-Sphere retracted SWA/Power-EMA average (`alpha=0.0` restores final)."""
        slot = int(slot)
        if self._swa_base is None:
            self._swa_base = [p.detach().float().clone() for p in self._all_params]
        if alpha <= 0.0 or self._swa_cnt.get(slot, 0) <= 0 or self._swa_sums.get(slot) is None:
            for p, b in zip(self._all_params, self._swa_base):
                p.copy_(b)
            self._refresh_head_act()
            return
        a = float(alpha)
        for p, b, avg in zip(self._all_params, self._swa_base, self._swa_sums[slot]):
            blended = b.lerp(avg, a)
            if id(p) in self._sphere_ids and p.ndim == 2:
                bn = torch.linalg.matrix_norm(b).clamp(min=1e-10)
                mn = torch.linalg.matrix_norm(blended).clamp(min=1e-10)
                blended = blended * (bn / mn)
            p.copy_(blended)
        self._refresh_head_act()

    def swa_free(self):
        self._swa_sums = {}
        self._swa_cnt = {}
        self._swa_base = None

    @torch.no_grad()
    def _allreduce_group(self, params: list[torch.Tensor], flat_buf: torch.Tensor):
        off = 0
        for p in params:
            n = p.numel()
            if p.grad is not None:
                flat_buf[off : off + n].copy_(p.grad.detach().float().view(-1))
            else:
                flat_buf[off : off + n].zero_()
            off += n
        dist.all_reduce(flat_buf, op=dist.ReduceOp.AVG)
        off = 0
        for p in params:
            n = p.numel()
            if p.grad is None:
                p.grad = torch.empty_like(p)
            p.grad.copy_(flat_buf[off : off + n].view_as(p))
            off += n

    @torch.no_grad()
    def step(
        self,
        lr: float,
        adam_lr: float,
        g_head_fp32_pad: torch.Tensor = None,
        head_works=None,
        mom_cd_frac: float = 0.0,
        batch_mult: float = 1.0,
        lr_ratio: float = 1.0,
        wait=lambda group: None,
    ):
        self.t += 1
        stats = {}
        dev = self.head.device
        use_ddp = self.world > 1 and dist.is_initialized()

        # Linearly warm momentum 0.85 -> m_target over mom_warm_steps, optionally cool late
        if self.t <= self.mom_warm_steps:
            m_cur = 0.85 + (self.m_target - 0.85) * (self.t / float(max(1, self.mom_warm_steps)))
        else:
            m_cur = self.m_target
        if mom_cd_frac > 0.0:
            m_cur = m_cur * (1.0 - 0.08 * mom_cd_frac)

        # 1) MuonH on 2D block weights
        wait("muon")
        if use_ddp:
            self._allreduce_group(self.muon, self._muon_flat)
        g = [p.grad if p.grad is not None else torch.zeros_like(p) for p in self.muon]
        stats["gnorm_muon"] = clip_(g, self.mgn)
        if lr > 0.0:
            torch._foreach_mul_(self.buf, m_cur)
            torch._foreach_add_(self.buf, g)
            upd = torch._foreach_mul(self.buf, m_cur)
            torch._foreach_add_(upd, g)
            for _, idx in self.groups.items():
                ps = [self.muon[i] for i in idx]
                tr = [p.shape[0] > p.shape[1] for p in ps]
                U = torch.stack([upd[i].mT if t else upd[i] for i, t in zip(idx, tr)])
                P = torch.stack([p.mT if t else p for p, t in zip(ps, tr)])
                newP = norm_preserving(P, newton_schulz(U), lr)
                torch._foreach_copy_([p.mT if t else p for p, t in zip(ps, tr)], newP.unbind(0))

        # 2) AdamH on lm_head (accepts FusedDenseBF16CE `g_head_fp32_pad` OR standard `.grad`)
        wait("head")
        head_already_reduced = False
        if head_works:
            for w in head_works:
                w.wait()
            head_already_reduced = True
        if g_head_fp32_pad is not None:
            V = self.head.shape[0]
            gh = g_head_fp32_pad[:V]
            if use_ddp and not head_already_reduced:
                dist.all_reduce(gh, op=dist.ReduceOp.AVG)
        else:
            gh = self.head.grad if self.head.grad is not None else torch.zeros_like(self.head)
            if use_ddp and not head_already_reduced:
                dist.all_reduce(gh, op=dist.ReduceOp.AVG)
        stats["gnorm_head"] = clip_([gh], self.mgn)
        if lr > 0.0:
            _adamh_c(
                self.head, gh, self.h_mu, self.h_nu,
                torch.tensor(lr, device=dev, dtype=torch.float32),
                self.b1, self.b2,
                torch.tensor(1.0 - self.b1 ** self.t, device=dev, dtype=torch.float32),
                torch.tensor(1.0 - self.b2 ** self.t, device=dev, dtype=torch.float32),
                self.eps,
            )
            self._refresh_head_act()

        # 3) AdamW on embeddings (wd_emb) + 1D/3D params (wd=0)
        wait("adam")
        if use_ddp:
            self._allreduce_group(self.adam_params, self._adam_flat)
        adam_grads = [p.grad for p in self.adam_params if p.grad is not None]
        stats["gnorm_adam"] = clip_(adam_grads, self.mgn)
        if adam_lr > 0.0:
            wd_eff = self.wd_emb * max(0.0, min(1.0, float(lr_ratio))) if self.adamc else self.wd_emb
            for gi, grp in enumerate(self.adam.param_groups):
                grp["lr"] = adam_lr
                if gi == 0:
                    grp["weight_decay"] = wd_eff
            self.adam.step()

        return stats
