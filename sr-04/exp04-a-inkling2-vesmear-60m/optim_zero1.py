"""8x ZeRO-1 NorMuonH + Global-Frobenius AdamH + Frobenius-Sphere SWA for Inkling-2-VESmear (`sr-04/exp03`).

Adapts the proven Hopper SM90 ZeRO-1 True-Axis PolarExpress NorMuonH + 8x-sharded `lm_head` Global-Frobenius AdamH +
zero-copy flat `AdamW` engine (`sr-30/exp01`, `sr-68/exp02a`) to arbitrary 2-D `nn.Linear` weight shapes in
`Inkling2VESmear` + `ToolCallMTPAdapter`:
  1. Collects all `2-D` parameters (`p.ndim == 2`) outside `embed.weight` and `lm_head.weight` — every single one in
     `Inkling2VESmear` is a non-zero initialized `nn.Linear` weight (all zero-initialized residual queries, sconv taps,
     VE gates, and Smear gates are `1-D` or `3-D` and routed to Adam).
  2. Auto-transposes tall `2-D` matrices (`d_out > d_in`) whenever a matching `(d_in, d_out)` wide matrix exists
     (unifying `gate_proj` + `up_proj` + `down_proj` into one 36-matrix `[D, I]` bucket), and runs transpose-equivariant
     `_muon_shard_step_col` (`d_out < d_in`) or `_muon_shard_step_row` (`d_out >= d_in`) on `1/8` shard per GPU.
  3. Consumes pre-backward async FP32 `reduce_scatter_tensor` from 396-CTA `FusedDenseBF16CE` into L2-resident
     sharded `lm_head` Global-Frobenius `AdamH`, overlapped with Muon `reduce_scatter` + flat `adam_flat_buf` `all_reduce`.
  4. Supports Multi-Horizon Frobenius-Sphere SWA (`swa_accumulate`, `swa_apply(reproject_sphere=True)`, `swa_restore_final`).
"""
import os
import torch
import torch.distributed as dist

PE_COEFFS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def polar_express_fp32(G, eps: float = 1e-6):
    tr = G.shape[-2] > G.shape[-1]
    X = (G.mT if tr else G).float()
    X = X / (torch.linalg.matrix_norm(X, keepdim=True) * 1.02 + eps)
    for a, b, c in PE_COEFFS:
        S = X @ X.mT
        X = a * X + (b * S + c * (S @ S)) @ X
    return X.mT if tr else X


def norm_preserving(P, U, lr, P_init_norm, fball_scale):
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    rn = torch.where(fball_scale < 0.999999, P_init_norm * fball_scale, pn)
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * rn


def _muon_shard_step_row(
    P_sh, g_raw_sh, buf_sh, v_buf_sh, P_init_norm_sh,
    clip_coef, mom, lr, v_alpha, bc2, fball_scale, act_dtype: torch.dtype,
):
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-1, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = norm_preserving(P_sh, O_eq, lr, P_init_norm_sh, fball_scale)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _muon_shard_step_col(
    P_sh, g_raw_sh, buf_sh, v_buf_sh, P_init_norm_sh,
    clip_coef, mom, lr, v_alpha, bc2, fball_scale, act_dtype: torch.dtype,
):
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-2, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = norm_preserving(P_sh, O_eq, lr, P_init_norm_sh, fball_scale)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _adamh_sharded_part1(W_sh, g_sh, mu_sh, nu_sh, clip_coef, b1: float, one_m_b2_t, bc1, bc2, eps: float):
    gf = g_sh.float() * clip_coef
    mu_sh.lerp_(gf, 1.0 - b1)
    nu_sh.lerp_(gf * gf, one_m_b2_t)
    u_sh = (mu_sh / bc1) / ((nu_sh / bc2).sqrt() + eps)
    wf = W_sh.double()
    uf = u_sh.double()
    scalars = torch.stack((uf.square().sum(), (wf * uf).sum(), wf.square().sum()))
    return u_sh, scalars


def _adamh_sharded_part2(W_sh, u_sh, scalars_tot, lr, act_dtype: torch.dtype):
    u_sq = scalars_tot[0]
    wu_dot = scalars_tot[1]
    w_sq = scalars_tot[2]
    pn = w_sq.clamp(min=1e-24).sqrt()
    un = u_sq.clamp(min=1e-20).sqrt()
    alpha = lr.double() * pn / un
    new_sq = (w_sq - 2.0 * alpha * wu_dot + alpha * alpha * u_sq).clamp(min=1e-24)
    scale = (pn / new_sq.sqrt()).float()
    alpha_f = alpha.float()
    newW = (W_sh - alpha_f * u_sh) * scale
    W_sh.copy_(newW)
    return newW.to(act_dtype)


_muon_shard_c_row = _muon_shard_step_row
_muon_shard_c_col = _muon_shard_step_col
_adamh_sh1_c = _adamh_sharded_part1
_adamh_sh2_c = _adamh_sharded_part2


def compile_optim_helpers(**kw):
    global _muon_shard_c_row, _muon_shard_c_col, _adamh_sh1_c, _adamh_sh2_c
    _muon_shard_c_row = torch.compile(_muon_shard_step_row, **kw)
    _muon_shard_c_col = torch.compile(_muon_shard_step_col, **kw)
    _adamh_sh1_c = torch.compile(_adamh_sharded_part1, **kw)
    _adamh_sh2_c = torch.compile(_adamh_sharded_part2, **kw)


class ShardedInklingMuonH:
    """8x ZeRO-1 NorMuonH + Sharded `lm_head` Global-Frobenius AdamH + Flat Zero-Copy AdamW + Frobenius-Sphere SWA."""

    def __init__(
        self,
        model,
        extra_module=None,
        rank: int = 0,
        world: int = 1,
        momentum: float = 0.95,
        beta1: float = 0.9,
        beta2: float = 0.95,
        muon_beta2: float = 0.95,
        horizon_b2: bool = True,
        eps: float = 1e-20,
        max_grad_norm: float = 1.0,
        mom_warm_steps: int = 200,
        embed_wd: float = 0.01,
    ):
        self.model = model
        self.extra_module = extra_module
        self.rank, self.world = rank, world
        self.m_target, self.b1, self.b2, self.eps, self.mgn = momentum, beta1, beta2, eps, max_grad_norm
        self.muon_b2 = float(muon_beta2)
        self.horizon_b2 = bool(horizon_b2)
        self.mom_warm_steps = int(mom_warm_steps)
        self.embed_wd = float(embed_wd)

        self.swa_n = 0
        self._swa_P_sh = None
        self._swa_P_norm_sh = None
        self._swa_head_sh = None
        self._swa_adam = None
        self.swa_tail_n = 0
        self._swa_tail_P_sh = None
        self._swa_tail_P_norm_sh = None
        self._swa_tail_head_sh = None
        self._swa_tail_adam = None
        self._final_P_sh = None
        self._final_head_sh = None
        self._final_adam = None

        dev = model.embed.weight.device
        self.dev = dev
        self.act_dtype = (
            torch.bfloat16
            if (dev.type == "cuda" or os.environ.get("NANOTB_CPU_BF16_TEST") == "1")
            else torch.float32
        )

        self.emb = model.embed.weight
        self.head = model.lm_head.weight
        emb_id, head_id = id(self.emb), id(self.head)

        named_all = list(model.named_parameters())
        if extra_module is not None:
            for k, p in extra_module.named_parameters():
                named_all.append((f"extra.{k}", p))

        self.muon_params = []
        fast_p, base_1d = [], []
        seen = {emb_id, head_id}
        for name, p in named_all:
            if id(p) in seen or not p.requires_grad:
                continue
            seen.add(id(p))
            if p.ndim == 2:
                # Safety check: norm-preserving MuonH requires strictly non-zero initialization.
                assert float(p.detach().float().norm().item()) > 0.0, f"Zero-init 2D param {name} cannot use MuonH!"
                self.muon_params.append(p)
            else:
                if any(tag in name for tag in ("ve_gate", "smear_gate", "smear_scale")):
                    fast_p.append(p)
                else:
                    base_1d.append(p)

        # Auto-transpose tall matrices (d_out > d_in) when a matching wide (d_in, d_out) bucket exists
        wide_shapes = {tuple(p.shape) for p in self.muon_params if p.shape[0] <= p.shape[1]}
        self.is_transposed = []
        for p in self.muon_params:
            r, c = p.shape
            if r > c and (c, r) in wide_shapes:
                self.is_transposed.append(True)
            else:
                self.is_transposed.append(False)

        self.groups = {}
        for i, p in enumerate(self.muon_params):
            key = (p.shape[1], p.shape[0]) if self.is_transposed[i] else tuple(p.shape)
            self.groups.setdefault(key, []).append(i)

        self.P_sh = {}
        self.P_init_norm_sh = {}
        self.buf_sh = {}
        self.v_bufs = {}
        self.valid_mask_sh = {}
        self.has_padding = {}
        self.w_act_tot = {}
        self.g_tot_buf = {}
        self.g_sh_buf = {}
        self.padded_idx = {}

        def _canon(orig_i: int):
            p = self.muon_params[orig_i]
            return p.t() if self.is_transposed[orig_i] else p

        for key, idx in self.groups.items():
            d_out, d_in = key
            v_shape_2d = (1, d_in) if d_out < d_in else (d_out, 1)
            cnt = len(idx)
            per = (cnt + world - 1) // world if world > 1 else cnt
            tot = per * world if world > 1 else cnt
            p_idx = idx + [idx[0]] * (tot - cnt)
            self.padded_idx[key] = p_idx
            self.has_padding[key] = (tot != cnt)

            s0, s1 = (rank * per, (rank + 1) * per) if world > 1 else (0, cnt)
            self.P_sh[key] = torch.stack(
                [_canon(p_idx[k]).detach().float().clone() for k in range(s0, s1)]
            ).contiguous()
            self.P_init_norm_sh[key] = torch.linalg.matrix_norm(self.P_sh[key], keepdim=True).clone()
            self.buf_sh[key] = torch.zeros_like(self.P_sh[key])
            self.v_bufs[key] = torch.zeros((per,) + v_shape_2d, dtype=torch.float32, device=dev)
            vm = [1.0 if (s0 + k) < cnt else 0.0 for k in range(per)]
            self.valid_mask_sh[key] = torch.tensor(vm, dtype=torch.float32, device=dev).view(per, 1, 1)

            self.w_act_tot[key] = torch.stack(
                [_canon(p_idx[k]).detach().to(self.act_dtype) for k in range(tot)]
            ).contiguous()
            self.g_tot_buf[key] = torch.zeros((tot, d_out, d_in), dtype=torch.float32, device=dev)
            self.g_sh_buf[key] = torch.zeros((per, d_out, d_in), dtype=torch.float32, device=dev)

        # Prebuild multi-tensor copy lists for fast end-of-step weight refresh
        self._param_dsts = []
        self._param_srcs = []
        for key, idx in self.groups.items():
            for pos, oi in enumerate(idx):
                self._param_dsts.append(self.muon_params[oi].data)
                w_view = self.w_act_tot[key][pos]
                self._param_srcs.append(w_view.t() if self.is_transposed[oi] else w_view)

        # 8x ZeRO-1 Sharded `lm_head` Global-Frobenius AdamH
        V, D = self.head.shape
        self.head_vocab = V
        self.head_per_rank = (V + world - 1) // world if world > 1 else V
        self.head_vocab_pad = self.head_per_rank * world if world > 1 else V
        self.head_r0 = rank * self.head_per_rank if world > 1 else 0
        self.head_r1 = min(V, self.head_r0 + self.head_per_rank)
        self.head_valid_rows = max(0, self.head_r1 - self.head_r0)

        self.head_act_pad = torch.zeros((self.head_vocab_pad, D), dtype=self.act_dtype, device=dev)
        self.head_act_pad[:V].copy_(self.head.detach().to(self.act_dtype))
        self.head_act = self.head_act_pad[:V]

        self.head_sh = torch.zeros((self.head_per_rank, D), dtype=torch.float32, device=dev)
        if self.head_valid_rows > 0:
            self.head_sh[:self.head_valid_rows].copy_(self.head.detach()[self.head_r0:self.head_r1].float())
        self.h_mu_sh = torch.zeros_like(self.head_sh)
        self.h_nu_sh = torch.zeros_like(self.head_sh)
        self.g_head_sh = torch.zeros_like(self.head_sh)

        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0

        pin_sched = (dev.type == "cuda")
        self._sched_cpu = torch.zeros(9, dtype=torch.float32, pin_memory=pin_sched)
        self._sched_gpu = torch.zeros(9, dtype=torch.float32, device=dev)

        self.oned = fast_p + base_1d
        groups_spec = []
        if self.embed_wd > 0.0:
            groups_spec.append({"params": [self.emb], "lr": 0.0, "lr_scale": 1.0, "weight_decay": self.embed_wd})
            if base_1d:
                groups_spec.append({"params": base_1d, "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.0})
        else:
            groups_spec.append({"params": [self.emb] + base_1d, "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.0})
        if fast_p:
            groups_spec.append({"params": fast_p, "lr": 0.0, "lr_scale": 2.5, "weight_decay": 0.0})
        self._adam_groups_spec = groups_spec

        self.adam_params = [self.emb] + self.oned
        self.adam_flat_numel = sum(p.numel() for p in self.adam_params)
        self.adam_flat_buf = torch.zeros(self.adam_flat_numel, dtype=torch.float32, device=dev)
        self._adam_flat_views = []
        off = 0
        for p in self.adam_params:
            n = p.numel()
            fv = self.adam_flat_buf[off:off + n].view_as(p)
            self._adam_flat_views.append(fv)
            p.grad = fv
            off += n
        emb_n = self.emb.numel()
        self._adam_clip_slices = (
            [self.adam_flat_buf[:emb_n], self.adam_flat_buf[emb_n:]]
            if self.adam_flat_numel > emb_n
            else [self.adam_flat_buf[:emb_n]]
        )

        n_expected = sum(p.numel() for _, p in named_all if p.requires_grad)
        n_tracked = sum(p.numel() for p in self.muon_params + [self.head] + self.adam_params)
        assert n_tracked == n_expected, f"Optimizer param mismatch: {n_tracked} vs {n_expected}"
        self._init_adam()

    def _init_adam(self):
        opt_cls = torch.optim.AdamW if self.embed_wd > 0.0 else torch.optim.Adam
        self.adam = opt_cls(
            [dict(g) for g in self._adam_groups_spec],
            betas=(self.b1, self.b2),
            eps=1e-8,
            fused=torch.cuda.is_available(),
        )

    @torch.no_grad()
    def reset_from_model(self):
        """Re-snapshots exact initial model weights and wipes warmup momentum/variance buffers before timed Step 1."""
        def _canon(orig_i: int):
            p = self.muon_params[orig_i]
            return p.t() if self.is_transposed[orig_i] else p

        for key in self.groups:
            p_idx = self.padded_idx[key]
            tot = len(p_idx)
            per = self.P_sh[key].shape[0]
            s0, s1 = (self.rank * per, (self.rank + 1) * per) if self.world > 1 else (0, per)
            self.P_sh[key].copy_(torch.stack([_canon(p_idx[k]).detach().float() for k in range(s0, s1)]))
            self.P_init_norm_sh[key].copy_(torch.linalg.matrix_norm(self.P_sh[key], keepdim=True))
            self.buf_sh[key].zero_()
            self.v_bufs[key].zero_()
            self.w_act_tot[key].copy_(torch.stack([_canon(p_idx[k]).detach().to(self.act_dtype) for k in range(tot)]))
            self.g_tot_buf[key].zero_()
            self.g_sh_buf[key].zero_()

        V = self.head_vocab
        self.head_act_pad.zero_()
        self.head_act_pad[:V].copy_(self.head.detach().to(self.act_dtype))
        self.head_sh.zero_()
        if self.head_valid_rows > 0:
            self.head_sh[:self.head_valid_rows].copy_(self.head.detach()[self.head_r0:self.head_r1].float())
        self.h_mu_sh.zero_()
        self.h_nu_sh.zero_()
        self.g_head_sh.zero_()

        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0
        self.swa_n = 0
        self._swa_P_sh = None
        self._swa_P_norm_sh = None
        self._swa_head_sh = None
        self._swa_adam = None
        self.swa_tail_n = 0
        self._swa_tail_P_sh = None
        self._swa_tail_P_norm_sh = None
        self._swa_tail_head_sh = None
        self._swa_tail_adam = None
        self._final_P_sh = None
        self._final_head_sh = None
        self._final_adam = None
        self._init_adam()
        self.zero_grads()

    @torch.no_grad()
    def warmup_compiled_helpers(self):
        one = torch.ones((), dtype=torch.float32, device=self.dev)
        zero = torch.zeros((), dtype=torch.float32, device=self.dev)
        mom = torch.tensor(0.90, dtype=torch.float32, device=self.dev)
        va = torch.tensor(0.05, dtype=torch.float32, device=self.dev)
        omb2 = torch.tensor(1.0 - self.b2, dtype=torch.float32, device=self.dev)
        for key in self.groups:
            d_out, d_in = key
            fn = _muon_shard_c_col if d_out < d_in else _muon_shard_c_row
            _ = fn(
                self.P_sh[key].clone(),
                torch.zeros_like(self.g_sh_buf[key]),
                torch.zeros_like(self.buf_sh[key]),
                torch.zeros_like(self.v_bufs[key]),
                self.P_init_norm_sh[key],
                one, mom, zero, va, one, one, self.act_dtype,
            )
        h_tmp = self.head_sh.clone()
        u_tmp, sc_tmp = _adamh_sh1_c(
            h_tmp, torch.zeros_like(self.g_head_sh),
            torch.zeros_like(self.h_mu_sh), torch.zeros_like(self.h_nu_sh),
            one, self.b1, omb2, one, one, self.eps,
        )
        _ = _adamh_sh2_c(h_tmp, u_tmp, sc_tmp, zero, self.act_dtype)

    @torch.no_grad()
    def zero_grads(self):
        for p in self.muon_params:
            p.grad = None
        self.head.grad = None
        self.adam_flat_buf.zero_()
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                p.grad = fv

    @torch.no_grad()
    def sync_fp32_to_model(self):
        use_dist = dist.is_initialized() and self.world > 1
        for key, idx in self.groups.items():
            cnt = len(idx)
            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(full_fp32, self.P_sh[key])
                src = full_fp32[:cnt]
            else:
                src = self.P_sh[key][:cnt]
            for pos_in_grp, orig_i in enumerate(idx):
                mat = src[pos_in_grp].t() if self.is_transposed[orig_i] else src[pos_in_grp]
                self.muon_params[orig_i].copy_(mat)

        V, D = self.head_vocab, self.head.shape[1]
        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_head, self.head_sh)
            self.head.copy_(full_head[:V])
        else:
            self.head.copy_(self.head_sh[:V])
        self.head_act_pad[:V].copy_(self.head.detach().to(self.act_dtype))

    @torch.no_grad()
    def swa_accumulate(self, is_tail: bool = False):
        cur_norms = {k: torch.linalg.matrix_norm(v, keepdim=True) for k, v in self.P_sh.items()}
        if self._swa_P_sh is None:
            self._swa_P_sh = {k: v.clone() for k, v in self.P_sh.items()}
            self._swa_P_norm_sh = {k: n.clone() for k, n in cur_norms.items()}
            self._swa_head_sh = self.head_sh.clone()
            self._swa_adam = [p.detach().float().clone() for p in self.adam_params]
            self.swa_n = 1
        else:
            self.swa_n += 1
            alpha = 1.0 / float(self.swa_n)
            for k, v in self.P_sh.items():
                self._swa_P_sh[k].lerp_(v, alpha)
                self._swa_P_norm_sh[k].lerp_(cur_norms[k], alpha)
            self._swa_head_sh.lerp_(self.head_sh, alpha)
            for s_p, p in zip(self._swa_adam, self.adam_params):
                s_p.lerp_(p.detach().float(), alpha)
        if is_tail:
            if self._swa_tail_P_sh is None:
                self._swa_tail_P_sh = {k: v.clone() for k, v in self.P_sh.items()}
                self._swa_tail_P_norm_sh = {k: n.clone() for k, n in cur_norms.items()}
                self._swa_tail_head_sh = self.head_sh.clone()
                self._swa_tail_adam = [p.detach().float().clone() for p in self.adam_params]
                self.swa_tail_n = 1
            else:
                self.swa_tail_n += 1
                alpha_t = 1.0 / float(self.swa_tail_n)
                for k, v in self.P_sh.items():
                    self._swa_tail_P_sh[k].lerp_(v, alpha_t)
                    self._swa_tail_P_norm_sh[k].lerp_(cur_norms[k], alpha_t)
                self._swa_tail_head_sh.lerp_(self.head_sh, alpha_t)
                for s_p, p in zip(self._swa_tail_adam, self.adam_params):
                    s_p.lerp_(p.detach().float(), alpha_t)

    @torch.no_grad()
    def swa_apply(self, reproject_sphere: bool = True, use_tail: bool = False, blend_final: float = 0.0):
        src_n = self.swa_tail_n if use_tail else self.swa_n
        src_P = self._swa_tail_P_sh if use_tail else self._swa_P_sh
        src_Pn = self._swa_tail_P_norm_sh if use_tail else self._swa_P_norm_sh
        src_h = self._swa_tail_head_sh if use_tail else self._swa_head_sh
        src_a = self._swa_tail_adam if use_tail else self._swa_adam
        if src_n < 2 or src_P is None:
            return False
        use_dist = dist.is_initialized() and self.world > 1
        if self._final_P_sh is None:
            self._final_P_sh = {k: v.clone() for k, v in self.P_sh.items()}
            self._final_head_sh = self.head_sh.clone()
            self._final_adam = [p.detach().clone() for p in self.adam_params]

        bf = float(blend_final)
        for k in self.groups:
            avg = src_P[k].clone()
            if bf > 0.0:
                avg.lerp_(self._final_P_sh[k], bf)
            if reproject_sphere:
                fin_n = torch.linalg.matrix_norm(self._final_P_sh[k], keepdim=True)
                tgt_n = torch.lerp(src_Pn[k], fin_n, bf) if src_Pn is not None else fin_n
                avg_n = torch.linalg.matrix_norm(avg, keepdim=True).clamp(min=1e-10)
                avg.mul_(tgt_n / avg_n)
            self.P_sh[k].copy_(avg)

        avg_h = src_h.clone()
        if bf > 0.0:
            avg_h.lerp_(self._final_head_sh, bf)
        if reproject_sphere and self.head_valid_rows > 0:
            vr = self.head_valid_rows
            sq_pair = torch.stack((
                self._final_head_sh[:vr].double().square().sum(),
                avg_h[:vr].double().square().sum(),
            ))
            if use_dist:
                dist.all_reduce(sq_pair, op=dist.ReduceOp.SUM)
            ratio = (sq_pair[0].clamp(min=1e-24).sqrt() / sq_pair[1].clamp(min=1e-24).sqrt()).float()
            avg_h[:vr].mul_(ratio)
        elif reproject_sphere and use_dist:
            sq_pair = torch.zeros(2, dtype=torch.float64, device=self.dev)
            dist.all_reduce(sq_pair, op=dist.ReduceOp.SUM)
        self.head_sh.copy_(avg_h)

        for s_p, f_p, p in zip(src_a, self._final_adam, self.adam_params):
            val = s_p.clone()
            if bf > 0.0:
                val.lerp_(f_p.float(), bf)
            p.copy_(val.to(p.dtype))
        self.sync_fp32_to_model()
        return True

    @torch.no_grad()
    def swa_restore_final(self):
        if self._final_P_sh is None:
            return False
        for k in self.groups:
            self.P_sh[k].copy_(self._final_P_sh[k])
        self.head_sh.copy_(self._final_head_sh)
        for f_p, p in zip(self._final_adam, self.adam_params):
            p.copy_(f_p)
        self.sync_fp32_to_model()
        return True

    @torch.no_grad()
    def step(
        self,
        lr: float,
        adam_lr: float,
        gW_full_or_pad=None,
        head_works_list=None,
        mom_cd_frac: float = 0.0,
        batch_mult: float = 1.0,
        fball_scale: float = 1.0,
        wd_emb_scale: float = 1.0,
    ):
        self.t += 1
        stats = {}
        dev = self.dev
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"

        eff_pow = max(0.25, float(batch_mult)) if self.horizon_b2 else 1.0
        b2_head_eff = self.b2 ** eff_pow
        b2_muon_eff = self.muon_b2 ** eff_pow
        self.cum_b1 *= self.b1
        self.cum_b2_head *= b2_head_eff
        self.cum_b2_muon *= b2_muon_eff

        cool_m = self.m_target - (self.m_target - 0.85) * max(0.0, min(1.0, float(mom_cd_frac)))
        w_t = min(1.0, float(self.t) / max(1.0, float(self.mom_warm_steps)))
        mom_val = (1.0 - w_t) * 0.85 + w_t * cool_m

        self._sched_cpu[0] = float(lr)
        self._sched_cpu[1] = float(mom_val)
        self._sched_cpu[2] = float(1.0 - b2_muon_eff)
        self._sched_cpu[3] = float(max(1e-8, 1.0 - self.cum_b2_muon))
        self._sched_cpu[4] = float(1.0 - b2_head_eff)
        self._sched_cpu[5] = float(max(1e-8, 1.0 - self.cum_b1))
        self._sched_cpu[6] = float(max(1e-8, 1.0 - self.cum_b2_head))
        self._sched_cpu[7] = float(adam_lr)
        self._sched_cpu[8] = float(fball_scale)
        self._sched_gpu.copy_(self._sched_cpu, non_blocking=True)
        lr_t = self._sched_gpu[0]
        mom_t = self._sched_gpu[1]
        v_alpha_muon = self._sched_gpu[2]
        bc2_muon = self._sched_gpu[3]
        one_m_b2_h = self._sched_gpu[4]
        bc1_h = self._sched_gpu[5]
        bc2_h = self._sched_gpu[6]
        fball_t = self._sched_gpu[8]

        # 1. Zero-copy flat Adam async all_reduce
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                if p.grad is not None:
                    fv.copy_(p.grad)
                p.grad = fv
        adam_work = dist.all_reduce(self.adam_flat_buf, op=dist.ReduceOp.AVG, async_op=True) if use_dist else None

        # 2. Pack 2D Muon grads into FP32 `reduce_scatter` buffers
        for key, idx in self.groups.items():
            if self.has_padding[key]:
                self.g_tot_buf[key].zero_()
            dsts, srcs = [], []
            for pos, oi in enumerate(idx):
                pg = self.muon_params[oi].grad
                if pg is not None:
                    dsts.append(self.g_tot_buf[key][pos])
                    srcs.append(pg.t() if self.is_transposed[oi] else pg)
                elif not self.has_padding[key]:
                    self.g_tot_buf[key][pos].zero_()
            if dsts:
                torch._foreach_copy_(dsts, srcs)

        # 3. Launch async FP32 Muon `reduce_scatter_tensor`
        rs_works = []
        for key in self.groups:
            if use_dist and not is_gloo:
                rs_works.append(
                    dist.reduce_scatter_tensor(
                        self.g_sh_buf[key], self.g_tot_buf[key], op=dist.ReduceOp.AVG, async_op=True
                    )
                )
            elif is_gloo:
                dist.all_reduce(self.g_tot_buf[key], op=dist.ReduceOp.AVG)
                per = self.g_sh_buf[key].shape[0]
                s0 = self.rank * per
                self.g_sh_buf[key].copy_(self.g_tot_buf[key][s0:s0 + per])
            else:
                self.g_sh_buf[key].copy_(self.g_tot_buf[key])

        # 4. Run 8x-sharded `lm_head` Global-Frobenius AdamH overlapped with Muon RS + Adam AR
        if head_works_list:
            for wk in head_works_list:
                wk.wait()
            head_works_list.clear()
        if gW_full_or_pad is None and self.head.grad is not None:
            g_src = self.head.grad.float()
            if use_dist and not is_gloo:
                g_pad = torch.zeros((self.head_vocab_pad, self.head.shape[1]), dtype=torch.float32, device=dev)
                g_pad[:self.head_vocab].copy_(g_src)
                dist.reduce_scatter_tensor(self.g_head_sh, g_pad, op=dist.ReduceOp.AVG)
            elif is_gloo:
                dist.all_reduce(g_src, op=dist.ReduceOp.AVG)
                self.g_head_sh.zero_()
                if self.head_valid_rows > 0:
                    self.g_head_sh[:self.head_valid_rows].copy_(g_src[self.head_r0:self.head_r1])
            else:
                self.g_head_sh[:self.head_vocab].copy_(g_src[:self.head_vocab])
        elif is_gloo and gW_full_or_pad is not None:
            self.g_head_sh.zero_()
            if self.head_valid_rows > 0:
                self.g_head_sh[:self.head_valid_rows].copy_(gW_full_or_pad[self.head_r0:self.head_r1])
        elif not use_dist and gW_full_or_pad is not None and gW_full_or_pad.data_ptr() != self.g_head_sh.data_ptr():
            self.g_head_sh[:self.head_vocab].copy_(gW_full_or_pad[:self.head_vocab])

        sq_head = self.g_head_sh.float().square().sum()
        if use_dist:
            dist.all_reduce(sq_head, op=dist.ReduceOp.SUM)
        gnorm_head = sq_head.sqrt()
        stats["gnorm_head"] = gnorm_head
        clip_head = torch.clamp(self.mgn / gnorm_head.clamp(min=1e-12), max=1.0)

        u_head_sh, head_scalars = _adamh_sh1_c(
            self.head_sh, self.g_head_sh, self.h_mu_sh, self.h_nu_sh,
            clip_head, self.b1, one_m_b2_h, bc1_h, bc2_h, self.eps,
        )
        head_sc_work = dist.all_reduce(head_scalars, op=dist.ReduceOp.SUM, async_op=True) if use_dist else None

        # 5. Wait for Muon RS + compute global `gnorm_muon`
        for wk in rs_works:
            wk.wait()
        sq_muon = torch.zeros((), dtype=torch.float32, device=dev)
        for key in self.groups:
            gm = self.g_sh_buf[key].float()
            if self.has_padding[key]:
                gm = gm * self.valid_mask_sh[key]
            sq_muon = sq_muon + gm.square().sum()
        if use_dist:
            dist.all_reduce(sq_muon, op=dist.ReduceOp.SUM)
        gnorm_muon = sq_muon.sqrt()
        stats["gnorm_muon"] = gnorm_muon
        clip_muon = torch.clamp(self.mgn / gnorm_muon.clamp(min=1e-12), max=1.0)

        # 6. Finish `lm_head` AdamH (`0.7x` head LR scale matching Inkling/Hyperball) + launch BF16 `all_gather`
        ag_works = []
        ag_srcs = []
        if head_sc_work is not None:
            head_sc_work.wait()
        head_lr_t = lr_t * 0.70
        head_bf16_sh = _adamh_sh2_c(self.head_sh, u_head_sh, head_scalars, head_lr_t, self.act_dtype).contiguous()
        if use_dist:
            ag_srcs.append(head_bf16_sh)
            ag_works.append(dist.all_gather_into_tensor(self.head_act_pad, head_bf16_sh, async_op=True))
        else:
            self.head_act_pad[:self.head_vocab].copy_(head_bf16_sh[:self.head_vocab])

        # 7. Compiled PolarExpress NorMuonH shard steps + async BF16 `all_gather`
        for key in self.groups:
            d_out, d_in = key
            fn = _muon_shard_c_col if d_out < d_in else _muon_shard_c_row
            newP_bf16_sh = fn(
                self.P_sh[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key], self.P_init_norm_sh[key],
                clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_t, self.act_dtype,
            ).contiguous()
            if use_dist:
                ag_srcs.append(newP_bf16_sh)
                ag_works.append(dist.all_gather_into_tensor(self.w_act_tot[key], newP_bf16_sh, async_op=True))
            else:
                self.w_act_tot[key].copy_(newP_bf16_sh)

        # 8. Overlapped 2-slice `(emb, oned)` clip + fused AdamW step
        if adam_work is not None:
            adam_work.wait()
        clip_norms = torch._foreach_norm(self._adam_clip_slices)
        for sl, n in zip(self._adam_clip_slices, clip_norms):
            sl.mul_(torch.clamp(self.mgn / n.clamp(min=1e-12), max=1.0))
        stats["gnorm_emb"] = clip_norms[0]
        stats["gnorm_adam"] = clip_norms[-1]

        if self.embed_wd > 0.0:
            self.adam.param_groups[0]["weight_decay"] = self.embed_wd * max(0.0, min(1.0, float(wd_emb_scale)))
        for grp in self.adam.param_groups:
            grp["lr"] = adam_lr * float(grp.get("lr_scale", 1.0))
            grp["betas"] = (self.b1, b2_head_eff)
        self.adam.step()

        for wk in ag_works:
            wk.wait()
        if self._param_dsts:
            torch._foreach_copy_(self._param_dsts, self._param_srcs)
        self.head.data.copy_(self.head_act[:self.head_vocab])
        return stats
