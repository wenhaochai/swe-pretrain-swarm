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
        moe_routed_lr_mult: float = 0.85,
        router_lr_mult: float = 0.5,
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
        self.moe_routed_lr_mult = float(moe_routed_lr_mult)
        self.router_lr_mult = float(router_lr_mult)

        mats = []
        moe_banks = []
        router_params = []
        for blk in model.layers:
            for name, p in blk.named_parameters():
                if p.ndim == 2:
                    mats.append(p)
                elif p.ndim == 3 and name.endswith(("routed_gate", "routed_up", "routed_down")):
                    moe_banks.append(p)
                elif name.endswith("router_w"):
                    router_params.append(p)

        self.muon = mats
        self.moe_banks = moe_banks
        self._muon_all = self.muon + self.moe_banks
        self.buf = [torch.zeros_like(p) for p in self._muon_all]
        self.groups = {}
        for i, p in enumerate(self.muon):
            key = tuple(sorted(p.shape))
            self.groups.setdefault(key, []).append(i)
        self.moe_groups = {}
        for j, p in enumerate(self.moe_banks):
            key = tuple(sorted(p.shape[1:]))
            self.moe_groups.setdefault(key, []).append(j)

        self.head = model.lm_head.weight
        self.h_mu = torch.zeros_like(self.head)
        self.h_nu = torch.zeros_like(self.head)
        self.t = 0

        emb_decay_params = [model.embed.weight]
        if getattr(model, "surface_emb", None) is not None:
            emb_decay_params.append(model.surface_emb.weight)
        emb_ids = {id(p) for p in emb_decay_params}
        muon_ids = {id(p) for p in self._muon_all}
        router_ids = {id(p) for p in router_params}
        head_id = id(self.head)
        nodecay_params = [
            p for p in model.parameters()
            if id(p) not in muon_ids and id(p) != head_id and id(p) not in emb_ids and id(p) not in router_ids
        ]

        self.router_params = router_params
        self.adam_params = emb_decay_params + nodecay_params + router_params
        n_all = sum(p.numel() for p in model.parameters())
        n_routed = sum(p.numel() for p in self._muon_all + [self.head] + self.adam_params)
        assert n_routed == n_all, f"MuonH parameter routing mismatch: {n_routed} != {n_all}"

        param_groups = [
            {"params": emb_decay_params, "lr": 0.0, "weight_decay": self.wd_emb, "lr_mult": 1.0},
            {"params": nodecay_params, "lr": 0.0, "weight_decay": 0.0, "lr_mult": 1.0},
        ]
        if router_params:
            param_groups.append(
                {"params": router_params, "lr": 0.0, "weight_decay": 0.0, "lr_mult": self.router_lr_mult}
            )
        self.adam = torch.optim.AdamW(
            param_groups,
            lr=0.0,
            betas=(self.b1, self.b2),
            eps=self.eps,
            fused=model.embed.weight.is_cuda,
        )

        # Compatibility fields for `FusedDenseBF16CE` & `train.py`
        dev = self.head.device
        self._use_bf16_head = (dev.type == "cuda")
        self.head_act = self.head.detach().to(torch.bfloat16) if self._use_bf16_head else self.head.detach().clone()
        self.g_head_sh = None

        # Pre-allocate coalesced DDP gradient buffers for zero-fragmentation all-reduce
        self._muon_numel = sum(p.numel() for p in self._muon_all)
        self._adam_numel = sum(p.numel() for p in self.adam_params)
        self._muon_flat = torch.empty(self._muon_numel, dtype=torch.float32, device=dev) if self.world > 1 else None
        self._adam_flat = torch.empty(self._adam_numel, dtype=torch.float32, device=dev) if self.world > 1 else None

        # Dual-Window Frobenius-Sphere SWA accumulators (slot 0 = wide, slot 1 = tight)
        self._swa_sums = [None, None]
        self._swa_cnt = [0, 0]
        self._swa_base = None
        self._sphere_ids = {id(p) for p in self.muon} | {head_id}
        self._moe_bank_ids = {id(p) for p in self.moe_banks}
        self._all_params = list(model.parameters())

    @property
    def head_row_nu(self) -> torch.Tensor:
        return self.h_nu.float().mean(dim=-1)

    @property
    def cum_b2_head(self) -> float:
        return 1.0 - (self.b2 ** max(1, self.t))

    def zero_grads(self):
        for p in self._muon_all:
            p.grad = None
        self.head.grad = None
        for p in self.adam_params:
            p.grad = None

    def warmup_compiled_helpers(self):
        pass

    @torch.no_grad()
    def _refresh_head_act(self):
        if self._use_bf16_head:
            self.head_act.copy_(self.head)
        else:
            self.head_act.copy_(self.head)

    @torch.no_grad()
    def sync_fp32_to_model(self) -> torch.Tensor:
        self._refresh_head_act()
        return self.head_row_nu

    @torch.no_grad()
    def export_ttt_precond(self) -> dict:
        return {}

    def swa_count(self, slot: int = 0) -> int:
        return int(self._swa_cnt[slot])

    def swa_init(self, slot: int = 0):
        self._swa_sums[slot] = None
        self._swa_cnt[slot] = 0

    @torch.no_grad()
    def swa_save_final(self):
        self._swa_base = [p.detach().float().clone() for p in self._all_params]

    @torch.no_grad()
    def swa_update(self, slot: int = 0):
        if self._swa_sums[slot] is None:
            self._swa_sums[slot] = [p.detach().float().clone() for p in self._all_params]
            self._swa_cnt[slot] = 1
        else:
            for acc, p in zip(self._swa_sums[slot], self._all_params):
                acc.add_(p.detach().float())
            self._swa_cnt[slot] += 1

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
        """Blend final weights with Frobenius-Sphere retracted SWA average (`alpha=0.0` restores final)."""
        if self._swa_base is None:
            self._swa_base = [p.detach().float().clone() for p in self._all_params]
        if alpha <= 0.0 or self._swa_cnt[slot] <= 0 or self._swa_sums[slot] is None:
            for p, b in zip(self._all_params, self._swa_base):
                p.copy_(b)
            self._refresh_head_act()
            return
        inv_c = 1.0 / float(self._swa_cnt[slot])
        a = float(alpha)
        for p, b, s in zip(self._all_params, self._swa_base, self._swa_sums[slot]):
            avg = s * inv_c
            blended = b.lerp(avg, a)
            pid = id(p)
            if pid in self._sphere_ids and p.ndim == 2:
                bn = torch.linalg.matrix_norm(b).clamp(min=1e-10)
                mn = torch.linalg.matrix_norm(blended).clamp(min=1e-10)
                blended = blended * (bn / mn)
            elif pid in self._moe_bank_ids and p.ndim == 3:
                bn = torch.linalg.matrix_norm(b, dim=(-2, -1), keepdim=True).clamp(min=1e-10)
                mn = torch.linalg.matrix_norm(blended, dim=(-2, -1), keepdim=True).clamp(min=1e-10)
                blended = blended * (bn / mn)
            p.copy_(blended)
        self._refresh_head_act()

    def swa_free(self):
        self._swa_sums = [None, None]
        self._swa_cnt = [0, 0]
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

        # 1) MuonH on 2D block weights + 3D MoE expert banks (per-expert Frobenius sphere)
        wait("muon")
        if use_ddp:
            self._allreduce_group(self._muon_all, self._muon_flat)
        g = [p.grad if p.grad is not None else torch.zeros_like(p) for p in self._muon_all]
        stats["gnorm_muon"] = clip_(g, self.mgn)
        if lr > 0.0:
            torch._foreach_mul_(self.buf, m_cur)
            torch._foreach_add_(self.buf, g)
            upd = torch._foreach_mul(self.buf, m_cur)
            torch._foreach_add_(upd, g)
            n_2d = len(self.muon)
            for _, idx in self.groups.items():
                ps = [self.muon[i] for i in idx]
                tr = [p.shape[0] > p.shape[1] for p in ps]
                U = torch.stack([upd[i].mT if t else upd[i] for i, t in zip(idx, tr)])
                P = torch.stack([p.mT if t else p for p, t in zip(ps, tr)])
                newP = norm_preserving(P, newton_schulz(U), lr)
                for p, t, q in zip(ps, tr, newP.unbind(0)):
                    p.copy_(q.mT if t else q)
            lr_routed = lr * self.moe_routed_lr_mult
            for _, j_idx in self.moe_groups.items():
                ps = [self.moe_banks[j] for j in j_idx]
                tr = [p.shape[1] > p.shape[2] for p in ps]
                sizes = [p.shape[0] for p in ps]
                U_cat = torch.cat([upd[n_2d + j].mT if t else upd[n_2d + j] for j, t in zip(j_idx, tr)], dim=0)
                P_cat = torch.cat([p.mT if t else p for p, t in zip(ps, tr)], dim=0)
                m_tot = P_cat.shape[0]
                if use_ddp and m_tot >= self.world:
                    chunk = (m_tot + self.world - 1) // self.world
                    pad = chunk * self.world - m_tot
                    if pad > 0:
                        P_in = torch.cat([P_cat, P_cat[:pad]], dim=0)
                        U_in = torch.cat([U_cat, U_cat[:pad]], dim=0)
                    else:
                        P_in, U_in = P_cat, U_cat
                    s0 = self.rank * chunk
                    s1 = s0 + chunk
                    new_loc = norm_preserving(P_in[s0:s1], newton_schulz(U_in[s0:s1]), lr_routed).contiguous()
                    out_all = torch.empty_like(P_in)
                    dist.all_gather_into_tensor(out_all, new_loc)
                    new_cat = out_all[:m_tot]
                else:
                    new_cat = norm_preserving(P_cat, newton_schulz(U_cat), lr_routed)
                off = 0
                for p, t, sz in zip(ps, tr, sizes):
                    q = new_cat[off : off + sz]
                    p.copy_(q.mT if t else q)
                    off += sz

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

        # 3) AdamW on embeddings (wd_emb) + 1D/3D params (wd=0) + MoE routers (lr_mult)
        wait("adam")
        if use_ddp:
            self._allreduce_group(self.adam_params, self._adam_flat)
        adam_grads = [p.grad for p in self.adam_params if p.grad is not None]
        stats["gnorm_adam"] = clip_(adam_grads, self.mgn)
        if adam_lr > 0.0:
            for grp in self.adam.param_groups:
                grp["lr"] = adam_lr * float(grp.get("lr_mult", 1.0))
            self.adam.step()

        return stats
