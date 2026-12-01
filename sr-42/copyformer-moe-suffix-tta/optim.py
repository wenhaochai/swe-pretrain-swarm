"""ZeRO-1 Sharded True-Axis PE-NorMuonH + Sharded Global-Frobenius AdamH (`lm_head`) + AdamW (`embed`/1D/gates)
with built-in per-row global squared-gradient EMA collection (`v_rms_ema`) for Full-Model Krause-RMS Dynamic Eval.
"""
import math
import torch
import torch.distributed as dist

PE_COEFFS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def polar_express_fp32(G: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    tr = G.shape[-2] > G.shape[-1]
    X = (G.mT if tr else G).float()
    X = X / (torch.linalg.matrix_norm(X, keepdim=True) * 1.02 + eps)
    for a, b, c in PE_COEFFS:
        S = X @ X.mT
        X = a * X + (b * S + c * (S @ S)) @ X
    return X.mT if tr else X


def norm_preserving(P: torch.Tensor, U: torch.Tensor, lr: float) -> torch.Tensor:
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * pn


def _muon_shard_step(P_sh, g_sh, buf_sh, v_buf_sh, clip_coef, mom: float, lr: float,
                     v_alpha: float, bc2: float, col_axis: bool):
    g_f = g_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_f)
    U_sh = g_f + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_dim = -2 if col_axis else -1
    v_mean = O.square().mean(dim=v_dim, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = norm_preserving(P_sh, O_eq, lr)
    P_sh.copy_(newP)
    return newP


_muon_step_row_c = None
_muon_step_col_c = None


def _muon_row(P_sh, g_sh, buf_sh, v_buf_sh, clip_coef, mom: float, lr: float, v_alpha: float, bc2: float):
    return _muon_shard_step(P_sh, g_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, False)


def _muon_col(P_sh, g_sh, buf_sh, v_buf_sh, clip_coef, mom: float, lr: float, v_alpha: float, bc2: float):
    return _muon_shard_step(P_sh, g_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, True)


_muon_row_fn = _muon_row
_muon_col_fn = _muon_col


def compile_optim_helpers(**kw):
    global _muon_row_fn, _muon_col_fn
    try:
        import torch._dynamo as _dyn
        _dyn.config.cache_size_limit = max(64, int(getattr(_dyn.config, "cache_size_limit", 8)))
    except Exception:
        pass
    _muon_row_fn = torch.compile(_muon_row, **kw)
    _muon_col_fn = torch.compile(_muon_col, **kw)


class CopyFormerMuonH:
    """Shape-grouped ZeRO-1 PE-NorMuonH for all 2D trunk weights + sharded AdamH for `lm_head` + AdamW for embed/1D."""

    def __init__(
        self,
        model,
        rank: int = 0,
        world: int = 1,
        momentum: float = 0.95,
        beta1: float = 0.9,
        beta2: float = 0.98,
        muon_beta2: float = 0.95,
        eps: float = 1e-10,
        max_grad_norm: float = 1.0,
        mom_warm_steps: int = 200,
        extra_adam_params=None,
    ):
        self.model = model
        self.rank = int(rank)
        self.world = int(world)
        self.m_target = float(momentum)
        self.b1 = float(beta1)
        self.b2 = float(beta2)
        self.muon_b2 = float(muon_beta2)
        self.eps = float(eps)
        self.mgn = float(max_grad_norm)
        self.mom_warm_steps = int(mom_warm_steps)
        self.dev = model.embed.weight.device
        self.step_count = 0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0

        # Partition parameters:
        # 1) Muon 2D large trunk matrices (`w_qkv`, `w_ve`, `w_o`, `w_gu`, `w_down`, `w_gu_sh`, `w_down_sh`)
        #    including all MoE routed expert weights (`experts_gu.<i>.weight`, `experts_down.<i>.weight`)
        # 2) `lm_head` -> Sharded Global-Frobenius AdamH
        # 3) `embed` + small 2D gates/routers/copy_head + 1D norms/scalars -> AdamW (3 groups: embed, fast, base)
        muon_names = ("w_qkv", "w_ve", "w_o", "w_gu", "w_down", "w_gu_sh", "w_down_sh")
        self.muon_list = []
        self.adam_embed = []
        self.adam_fast = []
        self.adam_base = []
        self.head = model.lm_head.weight

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p is self.head:
                continue
            if p is model.embed.weight:
                self.adam_embed.append((name, p))
            elif p.ndim == 2 and (
                any(f".{mn}.weight" in name for mn in muon_names)
                or ".experts_gu." in name
                or ".experts_down." in name
            ):
                self.muon_list.append((name, p))
            elif any(k in name for k in ("atom_q", "atom_k", "lag_w", "skip_weights", "lam_0")):
                self.adam_fast.append((name, p))
            else:
                self.adam_base.append((name, p))
        if extra_adam_params:
            for name, p in extra_adam_params:
                if p.requires_grad:
                    self.adam_base.append((name, p))

        # Group Muon 2D params by exact shape for batched ZeRO-1 PolarExpress!
        self.groups = {}
        for name, p in self.muon_list:
            key = tuple(p.shape)
            self.groups.setdefault(key, []).append((name, p))

        self.P_sh = {}
        self.buf_sh = {}
        self.v_sh = {}
        self.rms_sh = {}      # per-row squared-gradient EMA for Krause-RMS TTA!
        self.g_tot = {}
        self.g_sh = {}
        self.p_tot = {}
        self.valid_sh = {}
        self.pad_lists = {}

        for key, items in self.groups.items():
            d_out, d_in = key
            cnt = len(items)
            per = (cnt + self.world - 1) // self.world if self.world > 1 else cnt
            tot = per * self.world if self.world > 1 else cnt
            padded = items + [items[0]] * (tot - cnt)
            self.pad_lists[key] = padded
            s0 = self.rank * per if self.world > 1 else 0
            s1 = s0 + per
            self.P_sh[key] = torch.stack([padded[i][1].detach().float().clone() for i in range(s0, s1)]).contiguous()
            self.buf_sh[key] = torch.zeros_like(self.P_sh[key])
            v_shape = (per, 1, d_in) if d_out < d_in else (per, d_out, 1)
            self.v_sh[key] = torch.zeros(v_shape, dtype=torch.float32, device=self.dev)
            self.rms_sh[key] = torch.zeros((per, d_out), dtype=torch.float32, device=self.dev)
            vm = [1.0 if (s0 + k) < cnt else 0.0 for k in range(per)]
            self.valid_sh[key] = torch.tensor(vm, dtype=torch.float32, device=self.dev).view(per, 1, 1)
            self.g_tot[key] = torch.zeros((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
            self.g_sh[key] = torch.zeros((per, d_out, d_in), dtype=torch.float32, device=self.dev)
            self.p_tot[key] = torch.zeros((tot, d_out, d_in), dtype=torch.float32, device=self.dev)

        # Sharded lm_head AdamH
        V, D = self.head.shape
        self.head_V = V
        self.head_per = (V + self.world - 1) // self.world if self.world > 1 else V
        self.head_pad = self.head_per * self.world if self.world > 1 else V
        hs0 = self.rank * self.head_per if self.world > 1 else 0
        hs1 = min(V, hs0 + self.head_per)
        h_sh = torch.zeros((self.head_per, D), dtype=torch.float32, device=self.dev)
        if hs1 > hs0:
            h_sh[:hs1 - hs0].copy_(self.head.detach()[hs0:hs1].float())
        self.head_P_sh = h_sh
        self.head_mu_sh = torch.zeros_like(h_sh)
        self.head_nu_sh = torch.zeros_like(h_sh)
        self.head_g_pad = torch.zeros((self.head_pad, D), dtype=torch.float32, device=self.dev)
        self.head_g_sh = torch.zeros((self.head_per, D), dtype=torch.float32, device=self.dev)
        self.head_p_pad = torch.zeros((self.head_pad, D), dtype=torch.float32, device=self.dev)
        self.head_valid = torch.zeros((self.head_per, 1), dtype=torch.float32, device=self.dev)
        if hs1 > hs0:
            self.head_valid[:hs1 - hs0] = 1.0

        # AdamW for embed + 1D + small gates
        self.adam_all = self.adam_embed + self.adam_fast + self.adam_base
        self.adam_opt = torch.optim.AdamW(
            [
                {"params": [p for _, p in self.adam_embed], "lr": 1e-2, "weight_decay": 0.0},
                {"params": [p for _, p in self.adam_fast], "lr": 3e-2, "weight_decay": 0.0},
                {"params": [p for _, p in self.adam_base], "lr": 1e-2, "weight_decay": 0.0},
            ],
            betas=(self.b1, self.b2),
            eps=1e-8,
            fused=(self.dev.type == "cuda"),
        )
        self.rms_steps = 0

    @torch.no_grad()
    def step(self, lr_muon: float, lr_head: float, lr_adam: float, batch_mult: float = 1.0,
             collect_rms: bool = False):
        self.step_count += 1
        t = self.step_count
        mom = 0.85 + (self.m_target - 0.85) * min(1.0, t / max(1, self.mom_warm_steps))
        b2_head = self.b2 ** batch_mult
        b2_muon = self.muon_b2 ** batch_mult
        self.cum_b2_head *= b2_head
        self.cum_b2_muon *= b2_muon
        bc1_h = 1.0 - (self.b1 ** t)
        bc2_h = 1.0 - self.cum_b2_head
        bc2_m = 1.0 - self.cum_b2_muon
        v_alpha = 1.0 - b2_muon

        # 1) Reduce-scatter / all-reduce gradients
        works = []
        # 1a) lm_head
        if self.head.grad is not None:
            self.head_g_pad[:self.head_V].copy_(self.head.grad.float())
            if self.head_pad > self.head_V:
                self.head_g_pad[self.head_V:].zero_()
        else:
            self.head_g_pad.zero_()
        if self.world > 1:
            works.append(dist.reduce_scatter_tensor(self.head_g_sh, self.head_g_pad, op=dist.ReduceOp.AVG, async_op=True))
        else:
            self.head_g_sh.copy_(self.head_g_pad[:self.head_per])

        # 1b) Muon groups
        for key, items in self.groups.items():
            cnt = len(items)
            gt = self.g_tot[key]
            for i, (_, p) in enumerate(items):
                if p.grad is not None:
                    gt[i].copy_(p.grad.float())
                else:
                    gt[i].zero_()
            if gt.shape[0] > cnt:
                gt[cnt:].zero_()
            if self.world > 1:
                works.append(dist.reduce_scatter_tensor(self.g_sh[key], gt, op=dist.ReduceOp.AVG, async_op=True))
            else:
                self.g_sh[key].copy_(gt[:self.g_sh[key].shape[0]])

        # 1c) Adam params
        for _, p in self.adam_all:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            elif self.world > 1:
                works.append(dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, async_op=True))

        for w in works:
            w.wait()

        # 2) Global gradient norm across all sharded + replicated parameters
        sq_muon = torch.zeros((), dtype=torch.float64, device=self.dev)
        for key in self.groups:
            gs = self.g_sh[key]
            sq_muon = sq_muon + (gs.square() * self.valid_sh[key]).double().sum()
        sq_head = (self.head_g_sh.square() * self.head_valid).double().sum()
        sq_sharded = sq_muon + sq_head
        if self.world > 1:
            dist.all_reduce(sq_sharded, op=dist.ReduceOp.SUM)
        sq_adam = torch.zeros((), dtype=torch.float64, device=self.dev)
        for _, p in self.adam_all:
            sq_adam = sq_adam + p.grad.float().square().double().sum()
        gnorm = torch.sqrt((sq_sharded + sq_adam).clamp(min=0.0)).float()
        clip_coef = torch.clamp(self.mgn / (gnorm + 1e-12), max=1.0)

        # Optional per-row squared-gradient EMA collection for Krause-RMS TTA
        if collect_rms:
            self.rms_steps += 1
            ema_a = 1.0 / min(self.rms_steps, 50)
            for key in self.groups:
                g_row = (self.g_sh[key] * clip_coef).square().mean(dim=-1)  # [per, d_out]
                self.rms_sh[key].lerp_(g_row, ema_a)

        # 3) Sharded AdamH on lm_head
        gf = self.head_g_sh * clip_coef * self.head_valid
        self.head_mu_sh.lerp_(gf, 1.0 - self.b1)
        self.head_nu_sh.lerp_(gf * gf, 1.0 - b2_head)
        u_sh = (self.head_mu_sh / bc1_h) / ((self.head_nu_sh / bc2_h).sqrt() + self.eps)
        u_sh.mul_(self.head_valid)
        wf = self.head_P_sh.double()
        uf = u_sh.double()
        scalars = torch.stack(((uf * uf).sum(), (wf * uf).sum(), (wf * wf).sum()))
        if self.world > 1:
            dist.all_reduce(scalars, op=dist.ReduceOp.SUM)
        u_sq, wu_dot, w_sq = scalars[0], scalars[1], scalars[2]
        pn = w_sq.clamp(min=1e-24).sqrt()
        un = u_sq.clamp(min=1e-20).sqrt()
        alpha = float(lr_head) * pn / un
        new_sq = (w_sq - 2.0 * alpha * wu_dot + alpha * alpha * u_sq).clamp(min=1e-24)
        scale = (pn / new_sq.sqrt()).float()
        self.head_P_sh.sub_(u_sh, alpha=alpha.float()).mul_(scale).mul_(self.head_valid)

        ag_works = []
        if self.world > 1:
            ag_works.append(dist.all_gather_into_tensor(self.head_p_pad, self.head_P_sh, async_op=True))
        else:
            self.head_p_pad[:self.head_per].copy_(self.head_P_sh)

        # 4) Sharded PE-NorMuonH on trunk 2D matrices
        for key in self.groups:
            d_out, d_in = key
            col_axis = d_out < d_in
            fn = _muon_col_fn if col_axis else _muon_row_fn
            newP = fn(
                self.P_sh[key], self.g_sh[key], self.buf_sh[key], self.v_sh[key],
                clip_coef, mom, float(lr_muon), v_alpha, bc2_m,
            )
            if self.world > 1:
                ag_works.append(dist.all_gather_into_tensor(self.p_tot[key], newP, async_op=True))
            else:
                self.p_tot[key][:newP.shape[0]].copy_(newP)

        # 5) AdamW on embed + fast + base (clip manually using exact global clip_coef)
        for _, p in self.adam_all:
            p.grad.mul_(clip_coef)
        self.adam_opt.param_groups[0]["lr"] = float(lr_adam)
        self.adam_opt.param_groups[1]["lr"] = float(lr_adam) * 3.0
        self.adam_opt.param_groups[2]["lr"] = float(lr_adam)
        self.adam_opt.step()

        for w in ag_works:
            w.wait()

        # Copy gathered weights back into model params
        self.head.data.copy_(self.head_p_pad[:self.head_V].to(self.head.dtype))
        for key, items in self.groups.items():
            pt = self.p_tot[key]
            for i, (_, p) in enumerate(items):
                p.data.copy_(pt[i].to(p.dtype))

        return float(gnorm.item())

    def zero_grad(self):
        self.model.zero_grad(set_to_none=True)
        for _, p in self.adam_all:
            p.grad = None

    @torch.no_grad()
    def gather_rms_prior(self) -> dict:
        """Gathers per-row squared-gradient EMA across all ranks for Krause-RMS TTA (`{param_name: [d_out] fp32}`)."""
        out = {}
        # lm_head row-wise second moment from AdamH
        h_row_sh = (self.head_nu_sh / max(1e-8, 1.0 - self.cum_b2_head)).mean(dim=-1).contiguous()  # [head_per]
        if self.world > 1:
            h_row_all = torch.zeros(self.head_pad, dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(h_row_all, h_row_sh)
            out["lm_head.weight"] = h_row_all[:self.head_V].cpu()
        else:
            out["lm_head.weight"] = h_row_sh[:self.head_V].cpu()

        for key, items in self.groups.items():
            d_out, _ = key
            cnt = len(items)
            per = self.rms_sh[key].shape[0]
            if self.world > 1:
                tot_buf = torch.zeros((per * self.world, d_out), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(tot_buf, self.rms_sh[key].contiguous())
            else:
                tot_buf = self.rms_sh[key]
            for i, (name, _) in enumerate(items):
                out[name] = tot_buf[i].clamp(min=1e-10).cpu()
        return out
