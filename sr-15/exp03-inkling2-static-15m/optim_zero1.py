"""ZeRO-1 Distributed Sharded `MuonH` + `AdamH` + `AdamW` + Frobenius-Sphere SWA (`optim_zero1.py`)
for `Inkling 2 Mini` (`sr-15/exp03-inkling2-static-15m`).

Exact mathematical equivalence to Thinking Machines Lab / `/opt/start/arch/inkling_2_mini/train.py` `MuonH`:
  - Orientation-normalized 5-step Newton-Schulz (`r <= c`: `A = X @ X.mT` is `[sh, min(R,C), min(R,C)]`,
    computing `16x16` / `12x12` Gram matrices on rank-16 `MessageGate` & `rel_proj` instead of `1536x1536`),
  - Nesterov momentum (`momentum=0.95` -> `0.88` in cooldown),
  - Hyperball / Frobenius-sphere retraction (`norm_preserving`: `||W_t||_F == ||W_0||_F` across all 2-D trunk weights
    and `lm_head`),
  - ZeRO-1 sharding of FP32 master weights, Nesterov states, Newton-Schulz orthogonalization, `lm_head` `AdamH` states,
    and Frobenius-Sphere SWA accumulators across all `world` GPUs,
  - Direct integration with `CK.FusedDenseBF16CE` (`opt.head_act` & `opt.g_head_sh` on CUDA; automatic fallback to
    `lm_head.weight.grad` when `used_direct_leaf=False` on CPU preflight).
"""
import math
import torch
import torch._dynamo
import torch.distributed as dist

# KNOWN_FAILURES.md #7: Inkling 2 Mini + MTP has 9 canonical 2-D parameter shape groups (> default limit 8).
torch._dynamo.config.recompile_limit = max(getattr(torch._dynamo.config, "recompile_limit", 8), 128)

NS_COEFFS = (3.4445, -4.7750, 2.0315)


def _newton_schulz_eager(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Batched 5-step quintic Newton-Schulz on `G` `[B, r, c]` with `r <= c` (`A = X @ X.mT` is `[B, r, r]`)."""
    a, b, c = NS_COEFFS
    X = G.to(torch.bfloat16)
    X = X / (X.flatten(1).norm(dim=-1).view(-1, 1, 1) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * (A @ A)) @ X
    return X.float()


def _norm_preserving(p: torch.Tensor, u: torch.Tensor, lr: float, eps: float) -> torch.Tensor:
    """Hyperball / Frobenius-sphere retraction step (`MuonH` / `AdamH`)."""
    shape = (-1,) + (1,) * (p.ndim - 1)
    pn = p.flatten(1).norm(dim=-1).clamp(min=eps).view(shape)
    un = u.flatten(1).norm(dim=-1).clamp(min=eps).view(shape)
    new_p = p - (lr * pn / un) * u
    new_pn = new_p.flatten(1).norm(dim=-1).clamp(min=eps).view(shape)
    return new_p * (pn / new_pn)


def _muonh_sharded_step_impl(
    g_sh: torch.Tensor,
    buf_sh: torch.Tensor,
    p_sh: torch.Tensor,
    lr: float,
    mom: float,
    eps: float,
):
    buf_sh.mul_(mom).add_(g_sh)
    u = g_sh.add(buf_sh, alpha=mom)
    orth = _newton_schulz_eager(u, steps=5)
    p_new = _norm_preserving(p_sh, orth, lr, eps)
    p_sh.copy_(p_new)


_MUONH_STEP = torch.compile(_muonh_sharded_step_impl, dynamic=False) if torch.cuda.is_available() else _muonh_sharded_step_impl


class ShardedInklingMuonH:
    """ZeRO-1 sharded `MuonH` (2-D trunk + MTP) + ZeRO-1 sharded `AdamH` (`lm_head`) + `AdamW` (`embed` + 1D/3D)."""

    def __init__(
        self,
        model,
        mtp_head=None,
        rank: int = 0,
        world: int = 1,
        momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.98),
        eps: float = 1e-20,
        max_grad_norm: float = 1.0,
        act_dtype: torch.dtype | None = None,
    ):
        self.model = model
        self.mtp_head = mtp_head
        self.rank = int(rank)
        self.world = int(world)
        self.momentum = float(momentum)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.max_grad_norm = float(max_grad_norm)

        self.head = model.lm_head.weight
        self.embed = model.embed.weight
        self.device = self.head.device
        self.is_cuda = (self.device.type == "cuda")
        if act_dtype is None:
            act_dtype = torch.bfloat16 if self.is_cuda else torch.float32
        self.act_dtype = act_dtype

        # Convert 2-D layer/MTP weights & lm_head to act_dtype so `.to(torch.bfloat16)` in forward is a zero-copy no-op
        with torch.no_grad():
            if self.head.dtype != act_dtype:
                self.head.data = self.head.data.to(act_dtype)

        muon_params = []
        seen_ids = {id(self.head), id(self.embed)}
        for blk in model.layers:
            for _, p in blk.named_parameters():
                if p.ndim == 2 and id(p) not in seen_ids:
                    if p.dtype != act_dtype:
                        with torch.no_grad():
                            p.data = p.data.to(act_dtype)
                    muon_params.append(p)
                    seen_ids.add(id(p))
        if mtp_head is not None:
            for _, p in mtp_head.named_parameters():
                if p.ndim == 2 and id(p) not in seen_ids:
                    if p.dtype != act_dtype:
                        with torch.no_grad():
                            p.data = p.data.to(act_dtype)
                    muon_params.append(p)
                    seen_ids.add(id(p))

        self.muon_params = muon_params

        # Group 2-D Muon parameters by orientation-normalized shape (r <= c)
        by_shape: dict[tuple[int, int], list[tuple[torch.nn.Parameter, bool]]] = {}
        for p in muon_params:
            r0, c0 = p.shape
            if r0 <= c0:
                key = (r0, c0)
                tr = False
            else:
                key = (c0, r0)
                tr = True
            by_shape.setdefault(key, []).append((p, tr))

        self.groups = []
        for (r, c), items in sorted(by_shape.items()):
            cnt = len(items)
            sh = (cnt + self.world - 1) // self.world
            tot = sh * self.world
            s0 = self.rank * sh
            s1 = min(s0 + sh, cnt)
            real_sh = max(0, s1 - s0)

            p_tot_f32 = torch.zeros((tot, r, c), dtype=torch.float32, device=self.device)
            with torch.no_grad():
                for idx, (p, tr) in enumerate(items):
                    pf = p.detach().float()
                    p_tot_f32[idx].copy_(pf.mT if tr else pf)
                # Fill padded slots on tail ranks with unit-norm dummy identity so norm_preserving never divides by 0
                for idx in range(cnt, tot):
                    p_tot_f32[idx, 0, 0] = 1.0

            p_sh = p_tot_f32[s0:s0 + sh].clone().contiguous()
            init_norm_sh = p_sh.flatten(1).norm(dim=-1).clamp(min=self.eps).clone()
            del p_tot_f32

            self.groups.append(
                dict(
                    r=r,
                    c=c,
                    cnt=cnt,
                    sh=sh,
                    tot=tot,
                    real_sh=real_sh,
                    items=items,
                    P_sh=p_sh,
                    init_norm_sh=init_norm_sh,
                    buf_sh=torch.zeros((sh, r, c), dtype=torch.float32, device=self.device),
                    g_tot=torch.zeros((tot, r, c), dtype=torch.float32, device=self.device),
                    g_sh=torch.zeros((sh, r, c), dtype=torch.float32, device=self.device),
                    w_act_tot=torch.empty((tot, r, c), dtype=act_dtype, device=self.device),
                    swa_P_sh=torch.zeros((sh, r, c), dtype=torch.float32, device=self.device),
                )
            )

        # ZeRO-1 sharded `AdamH` for `lm_head.weight` ([V, D])
        V, D = self.head.shape
        assert V % self.world == 0, f"vocab={V} must be divisible by world={self.world}"
        self.V = V
        self.D = D
        self.V_sh = V // self.world
        self.v0 = self.rank * self.V_sh
        self.v1 = self.v0 + self.V_sh

        with torch.no_grad():
            head_f32_full = self.head.detach().float()
            self.head_init_norm = float(head_f32_full.norm().clamp(min=self.eps).item())
            self.head_f32_sh = head_f32_full[self.v0:self.v1].clone().contiguous()
            del head_f32_full
            # Contiguous activation-dtype head weight & FP32 grad shard consumed directly by `CK.FusedDenseBF16CE`
            self.head_act = self.head.detach().to(act_dtype).contiguous()
            self.head.copy_(self.head_act)

        self.g_head_sh = torch.zeros((self.V_sh, D), dtype=torch.float32, device=self.device)
        self.head_m1_sh = torch.zeros((self.V_sh, D), dtype=torch.float32, device=self.device)
        self.head_m2_sh = torch.zeros((self.V_sh, D), dtype=torch.float32, device=self.device)
        self.swa_head_sh = torch.zeros((self.V_sh, D), dtype=torch.float32, device=self.device)
        self.head_step = 0

        # Remaining parameters (`embed.weight` + 1D/3D norms, scales, AttnRes/Message queries, short-conv taps) -> AdamW
        scalar_params = []
        for _, p in model.named_parameters():
            if id(p) not in seen_ids:
                if p.dtype != torch.float32:
                    with torch.no_grad():
                        p.data = p.data.float()
                scalar_params.append(p)
                seen_ids.add(id(p))
        if mtp_head is not None:
            for _, p in mtp_head.named_parameters():
                if id(p) not in seen_ids:
                    if p.dtype != torch.float32:
                        with torch.no_grad():
                            p.data = p.data.float()
                    scalar_params.append(p)
                    seen_ids.add(id(p))

        if self.embed.dtype != torch.float32:
            with torch.no_grad():
                self.embed.data = self.embed.data.float()

        self.scalar_params = scalar_params
        self.adam_all_params = [self.embed, *scalar_params]
        self.adam = torch.optim.AdamW(
            [
                {"params": [self.embed], "weight_decay": 0.0},
                {"params": scalar_params, "weight_decay": 0.0},
            ],
            lr=3e-4,
            betas=(self.beta1, self.beta2),
            eps=self.eps,
            fused=self.is_cuda,
        )
        total_adam_numel = sum(p.numel() for p in self.adam_all_params)
        self._adam_grad_flat = torch.zeros(total_adam_numel, dtype=torch.float32, device=self.device)

        # Backup + SWA accumulators for `adam_all_params` and `P_sh` / `head_f32_sh`
        self.swa_adam = [torch.zeros_like(p, dtype=torch.float32) for p in self.adam_all_params]
        self.swa_weight_sum = 0.0
        self.swa_count = 0
        self._backup_P_sh = None
        self._backup_head_sh = None
        self._backup_adam = None

        # Ensure initial BF16/FP32 synchronization across ranks
        self.sync_fp32_to_model()

    @torch.no_grad()
    def zero_grad(self):
        self.g_head_sh.zero_()
        if self.head.grad is not None:
            self.head.grad = None
        for p in self.muon_params:
            if p.grad is not None:
                p.grad = None
        for p in self.adam_all_params:
            if p.grad is not None:
                p.grad = None

    @torch.no_grad()
    def sync_fp32_to_model(self):
        """All-gathers sharded FP32 master weights (`P_sh`, `head_f32_sh`) back into model buffers."""
        for g in self.groups:
            w_sh_act = g["P_sh"].to(self.act_dtype)
            if self.world > 1 and dist.is_initialized():
                dist.all_gather_into_tensor(g["w_act_tot"], w_sh_act)
            else:
                g["w_act_tot"].copy_(w_sh_act)
            w_tot = g["w_act_tot"]
            for idx, (p, tr) in enumerate(g["items"]):
                src = w_tot[idx].mT if tr else w_tot[idx]
                p.copy_(src)

        h_sh_act = self.head_f32_sh.to(self.act_dtype)
        if self.world > 1 and dist.is_initialized():
            dist.all_gather_into_tensor(self.head_act, h_sh_act)
        else:
            self.head_act.copy_(h_sh_act)
        self.head.copy_(self.head_act)

    @torch.no_grad()
    def step(
        self,
        muon_lr: float,
        head_lr: float,
        emb_lr: float,
        scalar_lr: float,
        emb_wd: float = 0.0,
        muon_momentum: float | None = None,
        used_direct_leaf: bool = False,
    ) -> dict:
        mom = self.momentum if muon_momentum is None else float(muon_momentum)
        use_dist = (self.world > 1 and dist.is_initialized())

        # 1. Pack & reduce-scatter 2-D Muon gradients across ranks, accumulating sharded L2 grad norm
        sq_norms = torch.zeros(3, dtype=torch.float32, device=self.device)
        for g in self.groups:
            g_tot = g["g_tot"]
            g_tot.zero_()
            for idx, (p, tr) in enumerate(g["items"]):
                if p.grad is not None:
                    gf = p.grad.detach().float()
                    g_tot[idx].copy_(gf.mT if tr else gf)
            if use_dist:
                dist.reduce_scatter_tensor(g["g_sh"], g_tot, op=dist.ReduceOp.AVG)
            else:
                g["g_sh"].copy_(g_tot)
            rsh = g["real_sh"]
            if rsh > 0:
                sq_norms[0] += (g["g_sh"][:rsh] * g["g_sh"][:rsh]).sum()
            if rsh < g["sh"]:
                g["g_sh"][rsh:].zero_()

        # 2. Prepare `lm_head` gradient shard (`g_head_sh` is already AVG-reduced when `used_direct_leaf=True`)
        if not used_direct_leaf:
            if self.head.grad is not None:
                gh_full = self.head.grad.detach().float()
                if use_dist:
                    dist.reduce_scatter_tensor(self.g_head_sh, gh_full, op=dist.ReduceOp.AVG)
                else:
                    self.g_head_sh.copy_(gh_full)
            else:
                self.g_head_sh.zero_()
        sq_norms[1] = (self.g_head_sh * self.g_head_sh).sum()

        # 3. Pack & all-reduce `adam_all_params` (`embed` + 1D/3D) gradients in one flat FP32 collective
        flat = self._adam_grad_flat
        flat.zero_()
        off = 0
        for p in self.adam_all_params:
            n = p.numel()
            if p.grad is not None:
                flat[off:off + n].copy_(p.grad.detach().float().view(-1))
            off += n
        if use_dist:
            dist.all_reduce(flat, op=dist.ReduceOp.AVG)
        sq_norms[2] = (flat * flat).sum()

        # Single 3-float all_reduce for exact global gradient norms of (muon, head); flat is already replicated
        if use_dist:
            red_pair = sq_norms[:2].clone()
            dist.all_reduce(red_pair, op=dist.ReduceOp.SUM)
            sq_norms[:2].copy_(red_pair)

        gnorm_muon = float(torch.sqrt(sq_norms[0]).item())
        gnorm_head = float(torch.sqrt(sq_norms[1]).item())
        gnorm_adam = float(torch.sqrt(sq_norms[2]).item())
        gnorm_total = math.sqrt(gnorm_muon ** 2 + gnorm_head ** 2 + gnorm_adam ** 2)

        # Clip gradients to max_grad_norm independently within each of the 3 groups (exact Inkling-2-Mini MuonH protocol)
        if self.max_grad_norm > 0.0:
            if gnorm_muon > self.max_grad_norm:
                c_muon = self.max_grad_norm / (gnorm_muon + 1e-6)
                for g in self.groups:
                    if g["real_sh"] > 0:
                        g["g_sh"][:g["real_sh"]].mul_(c_muon)
            if gnorm_head > self.max_grad_norm:
                self.g_head_sh.mul_(self.max_grad_norm / (gnorm_head + 1e-6))
            if gnorm_adam > self.max_grad_norm:
                flat.mul_(self.max_grad_norm / (gnorm_adam + 1e-6))

        # 4. Step sharded `MuonH` groups (`newton_schulz` on 1/world matrices per GPU + Frobenius retraction + all-gather)
        for g in self.groups:
            _MUONH_STEP(g["g_sh"], g["buf_sh"], g["P_sh"], float(muon_lr), mom, self.eps)
            w_sh_act = g["P_sh"].to(self.act_dtype)
            if use_dist:
                dist.all_gather_into_tensor(g["w_act_tot"], w_sh_act)
            else:
                g["w_act_tot"].copy_(w_sh_act)
            w_tot = g["w_act_tot"]
            for idx, (p, tr) in enumerate(g["items"]):
                p.copy_(w_tot[idx].mT if tr else w_tot[idx])

        # 5. Step sharded `AdamH` on `lm_head.weight` with exact global Frobenius sphere retraction
        self.head_step += 1
        self.head_m1_sh.lerp_(self.g_head_sh, 1.0 - self.beta1)
        self.head_m2_sh.lerp_(self.g_head_sh.square(), 1.0 - self.beta2)
        bc1 = 1.0 - (self.beta1 ** self.head_step)
        bc2 = 1.0 - (self.beta2 ** self.head_step)
        u_head_sh = (self.head_m1_sh / bc1) / ((self.head_m2_sh / bc2).sqrt() + self.eps)

        head_stats = torch.stack(
            [(self.head_f32_sh * self.head_f32_sh).sum(), (u_head_sh * u_head_sh).sum()]
        )
        if use_dist:
            dist.all_reduce(head_stats, op=dist.ReduceOp.SUM)
        pn_h = torch.sqrt(head_stats[0]).clamp(min=self.eps)
        un_h = torch.sqrt(head_stats[1]).clamp(min=self.eps)
        self.head_f32_sh.sub_(u_head_sh, alpha=float(head_lr * float((pn_h / un_h).item())))

        new_sq = (self.head_f32_sh * self.head_f32_sh).sum()
        if use_dist:
            dist.all_reduce(new_sq, op=dist.ReduceOp.SUM)
        new_pn_h = torch.sqrt(new_sq).clamp(min=self.eps)
        self.head_f32_sh.mul_(float((pn_h / new_pn_h).item()))

        h_sh_act = self.head_f32_sh.to(self.act_dtype)
        if use_dist:
            dist.all_gather_into_tensor(self.head_act, h_sh_act)
        else:
            self.head_act.copy_(h_sh_act)
        self.head.copy_(self.head_act)

        # 6. Step fused FP32 `AdamW` on `embed.weight` (group 0) and 1D/3D scalars (group 1)
        off = 0
        for p in self.adam_all_params:
            n = p.numel()
            g_view = flat[off:off + n].view_as(p)
            if p.grad is None:
                p.grad = g_view.clone()
            else:
                p.grad.copy_(g_view)
            off += n

        self.adam.param_groups[0]["lr"] = float(emb_lr)
        self.adam.param_groups[0]["weight_decay"] = float(emb_wd)
        self.adam.param_groups[1]["lr"] = float(scalar_lr)
        self.adam.param_groups[1]["weight_decay"] = 0.0
        self.adam.step()

        return {
            "gnorm_total": gnorm_total,
            "gnorm_muon": gnorm_muon,
            "gnorm_head": gnorm_head,
            "gnorm_adam": gnorm_adam,
        }

    @torch.no_grad()
    def accumulate_swa(self, weight: float = 1.0):
        w = float(weight)
        if w <= 0.0:
            return
        for g in self.groups:
            g["swa_P_sh"].add_(g["P_sh"], alpha=w)
        self.swa_head_sh.add_(self.head_f32_sh, alpha=w)
        for swa_p, p in zip(self.swa_adam, self.adam_all_params):
            swa_p.add_(p.detach().float(), alpha=w)
        self.swa_weight_sum += w
        self.swa_count += 1

    @torch.no_grad()
    def save_live_backup(self):
        self._backup_P_sh = [g["P_sh"].clone() for g in self.groups]
        self._backup_head_sh = self.head_f32_sh.clone()
        self._backup_adam = [p.detach().float().clone() for p in self.adam_all_params]

    @torch.no_grad()
    def restore_live_backup(self):
        if self._backup_P_sh is None:
            return
        for g, b in zip(self.groups, self._backup_P_sh):
            g["P_sh"].copy_(b)
        self.head_f32_sh.copy_(self._backup_head_sh)
        for p, b in zip(self.adam_all_params, self._backup_adam):
            p.copy_(b.to(p.dtype))
        self.sync_fp32_to_model()

    @torch.no_grad()
    def apply_swa_blend(self, blend: float = 0.75, retract_frob: bool = True):
        """Applies `(1 - blend) * W_live + blend * W_swa` (from saved live backup) with Frobenius-sphere retraction."""
        if self.swa_count == 0 or self.swa_weight_sum <= 0.0:
            return
        if self._backup_P_sh is None:
            self.save_live_backup()
        b = float(blend)
        inv_w = 1.0 / self.swa_weight_sum
        use_dist = (self.world > 1 and dist.is_initialized())

        for g, live_sh in zip(self.groups, self._backup_P_sh):
            avg_sh = g["swa_P_sh"] * inv_w
            cand = torch.lerp(live_sh, avg_sh, b)
            if retract_frob and b > 0.0:
                target_norm = live_sh.flatten(1).norm(dim=-1).clamp(min=self.eps).view(-1, 1, 1)
                cand_norm = cand.flatten(1).norm(dim=-1).clamp(min=self.eps).view(-1, 1, 1)
                cand = cand * (target_norm / cand_norm)
            g["P_sh"].copy_(cand)

        avg_head_sh = self.swa_head_sh * inv_w
        cand_head_sh = torch.lerp(self._backup_head_sh, avg_head_sh, b)
        if retract_frob and b > 0.0:
            sq_pair = torch.stack(
                [(self._backup_head_sh * self._backup_head_sh).sum(), (cand_head_sh * cand_head_sh).sum()]
            )
            if use_dist:
                dist.all_reduce(sq_pair, op=dist.ReduceOp.SUM)
            live_n = torch.sqrt(sq_pair[0]).clamp(min=self.eps)
            cand_n = torch.sqrt(sq_pair[1]).clamp(min=self.eps)
            cand_head_sh = cand_head_sh * float((live_n / cand_n).item())
        self.head_f32_sh.copy_(cand_head_sh)

        for p, live_p, swa_p in zip(self.adam_all_params, self._backup_adam, self.swa_adam):
            avg_p = swa_p * inv_w
            p.copy_(torch.lerp(live_p, avg_p, b).to(p.dtype))

        self.sync_fp32_to_model()
