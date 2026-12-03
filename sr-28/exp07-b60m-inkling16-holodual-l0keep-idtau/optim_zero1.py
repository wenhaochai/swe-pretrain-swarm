"""8x ZeRO-1 Hopper SM90 Optimizer Engine (`ShardedInklingMuonH`) for Unlooped 24L `Inkling 2 Mini` + `DualSurface` + `Power-EMA`/`SWA`.

Follows the `10:00 UTC` controlled campaign study (norm-preserving `MuonH` + linear WSD, zero `AIR` or `MuonC`):
  1. Canonical `(min(r, c), max(r, c))` ZeRO-1 True-Axis PolarExpress-NorMuonH across all 2D `model.layers` matrices
     (`4` exact zero-padding 8-GPU buckets at `L=24, loop_num_passes=1, D=1024, I=3072, H=16, KV=4, hd=64, d_rel=16, rel_ext=1024`:
     `(1024,1024):72`, `(256,1024):72`, `(16,1024):56`, `(1024,3072):72`), with exact FP32 `reduce_scatter_tensor(..., op=AVG)`
     before PolarExpress and async BF16 `all_gather_into_tensor` copied in-place into FP32 `nn.Parameter` leaves.
  2. 8x ZeRO-1 Sharded `lm_head` Global-Frobenius `AdamH` (`[4096, 1024]`/rank, L2-resident on H100) + `RowEq-AdamH`
     radial equilibrium on the token-private slice `:D/2` + `DualSurface` `fold_surface_rows_` into `self.head_act`.
  3. Zero-Copy Flat `adam_flat_buf` (`p.grad = flat_view`) + Contiguous `(embed, non_2d_trunk, head_bias)` Global Norm
     Clip + Fused `AdamW` with schedule-scaled `AdamC` weight decay (`wd_t = wd_emb * lr_ratio` on `embed.weight`, `0.0` on 1D/3D trunk params).
  4. Zero-Collective ZeRO-1 Sharded Step-Count-Anchored `Power-EMA` (`pema_update`) + `Frobenius-Sphere SWA` (`swa_update`) +
     OOS-gated spherical chord projection (`sync_avg_to_model`, `restore_live_model`).
"""
import math
import os
import torch
import torch.distributed as dist

import lexical as LEX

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


def norm_preserving(P: torch.Tensor, U: torch.Tensor, lr: torch.Tensor) -> torch.Tensor:
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * pn


def _muon_shard_step_row(P_sh, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, act_dtype: torch.dtype):
    """True-Axis NorMuonH shard step for square/row-canonical buckets (`v_dim = -1`)."""
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-1, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = norm_preserving(P_sh, O_eq, lr)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _muon_shard_step_col(P_sh, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, act_dtype: torch.dtype):
    """True-Axis NorMuonH shard step for rectangular `r < c` canonical buckets (`v_dim = -2`)."""
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-2, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = norm_preserving(P_sh, O_eq, lr)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _adamh_sharded_part1(
    W_sh, g_sh, mu_sh, nu_sh, clip_coef, b1: float, one_m_b2_t, bc1, bc2, eps: float,
    row_eq_scale: float = 0.0, r0_priv: float = 1.0, s_eq: int = 0, valid_mask=None,
):
    """Fused sharded AdamH part 1: updates local `(mu, nu)`, applies optional RowEq-AdamH radial restoring
    term on token-private slice `:s_eq`, and computes 3 FP64 Frobenius inner products."""
    gf = g_sh.float() * clip_coef
    mu_sh.lerp_(gf, 1.0 - b1)
    nu_sh.lerp_(gf * gf, one_m_b2_t)
    u_sh = (mu_sh / bc1) / ((nu_sh / bc2).sqrt() + eps)
    if row_eq_scale > 0.0 and s_eq > 0:
        w_priv = W_sh[:, :s_eq]
        r_row = w_priv.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        coef = row_eq_scale * (1.0 - (r0_priv / r_row))
        if valid_mask is not None:
            coef = coef * valid_mask
        u_sh[:, :s_eq].add_(w_priv * coef)
    wf = W_sh.double()
    uf = u_sh.double()
    scalars = torch.stack((uf.square().sum(), (wf * uf).sum(), wf.square().sum()))
    return u_sh, scalars


def _adamh_sharded_part2(W_sh, u_sh, scalars_tot, lr, act_dtype: torch.dtype):
    """Fused sharded AdamH part 2: exact global Frobenius sphere retraction + BF16 shard cast."""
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


enable_compiled_helpers = compile_optim_helpers


def _all_gather_rows(dst: torch.Tensor, src: torch.Tensor, world: int, is_gloo: bool):
    if is_gloo:
        dist.all_gather(list(dst.chunk(world, dim=0)), src.contiguous())
    else:
        dist.all_gather_into_tensor(dst, src.contiguous())


class ShardedInklingMuonH:
    """8x ZeRO-1 Canonical-Bucket PE-NorMuonH + Sharded `lm_head` RowEq-AdamH + Flat AdamW + Sharded PEMA/SWA."""

    def __init__(
        self,
        model,
        rank: int = 0,
        world: int = 1,
        momentum: float = 0.95,
        beta1: float = 0.9,
        beta2: float = 0.98,
        muon_beta2: float = 0.95,
        horizon_b2: bool = True,
        eps: float = 1e-20,
        max_grad_norm: float = 1.0,
        mom_warm_steps: int = 200,
        head_row_eq: float = 0.0,
        head_bias_lr_scale: float = 1.0,
        head_bias_wd: float = 1.0,
        wd_emb: float = 0.04,
        emb_wd=None,
        adamc: bool = True,
        fast_gate_lr_scale: float = 1.0,
    ):
        self.model = model
        self.rank, self.world = int(rank), int(world)
        self.m_target = float(momentum)
        self.b1, self.b2, self.eps, self.mgn = float(beta1), float(beta2), float(eps), float(max_grad_norm)
        self.muon_b2 = float(muon_beta2)
        self.horizon_b2 = bool(horizon_b2)
        self.mom_warm_steps = int(mom_warm_steps)
        self.head_row_eq = max(0.0, float(head_row_eq))
        self.wd_emb = max(0.0, float(wd_emb if emb_wd is None else emb_wd))
        self.adamc = bool(adamc)
        self.bf16_layer_views = None
        self.w_ve_all_leaf = None
        dev = model.embed.weight.device
        self.dev = dev
        self.act_dtype = (
            torch.bfloat16
            if (dev.type == "cuda" or os.environ.get("NANOTB_CPU_BF16_TEST") == "1")
            else torch.float32
        )

        # Collect all 2D matrices inside `model.layers` in deterministic module order; transpose tall `r > c` into `(c, r)`
        self.muon_params = [p for blk in model.layers for _, p in blk.named_parameters() if p.ndim == 2]
        self.is_transposed = [bool(p.shape[0] > p.shape[1]) for p in self.muon_params]

        self.groups = {}
        self.param_to_slot = {}
        for i, p in enumerate(self.muon_params):
            key = (p.shape[1], p.shape[0]) if self.is_transposed[i] else tuple(p.shape)
            pos = len(self.groups.setdefault(key, []))
            self.groups[key].append(i)
            self.param_to_slot[i] = (key, pos)

        self.P_sh = {}
        self.buf_sh = {}
        self.v_bufs = {}
        self.valid_mask_sh = {}
        self.has_padding = {}
        self.w_act_tot = {}
        self.g_tot_buf = {}
        self.g_sh_buf = {}
        self.padded_idx = {}
        self._param_copy_dsts = []
        self._param_copy_srcs = []

        def _canon(orig_i: int) -> torch.Tensor:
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
            self.buf_sh[key] = torch.zeros_like(self.P_sh[key])
            self.v_bufs[key] = torch.zeros((per,) + v_shape_2d, dtype=torch.float32, device=dev)
            vm = [1.0 if (s0 + k) < cnt else 0.0 for k in range(per)]
            self.valid_mask_sh[key] = torch.tensor(vm, dtype=torch.float32, device=dev).view(per, 1, 1)

            w_tot = torch.stack(
                [_canon(p_idx[k]).detach().to(self.act_dtype) for k in range(tot)]
            ).contiguous()
            self.w_act_tot[key] = w_tot
            self.g_tot_buf[key] = torch.zeros((tot, d_out, d_in), dtype=torch.float32, device=dev)
            self.g_sh_buf[key] = torch.zeros((per, d_out, d_in), dtype=torch.float32, device=dev)

            for pos, oi in enumerate(idx):
                self._param_copy_dsts.append(self.muon_params[oi].data)
                self._param_copy_srcs.append(w_tot[pos].t() if self.is_transposed[oi] else w_tot[pos])

        # 8x ZeRO-1 Sharded `lm_head` Global-Frobenius AdamH + DualSurface `head_surface_rows` + RowEq-AdamH
        self.head = model.lm_head.weight
        V, D = self.head.shape
        self.head_vocab = V
        self.head_per_rank = (V + world - 1) // world if world > 1 else V
        self.head_vocab_pad = self.head_per_rank * world if world > 1 else V
        self.head_r0 = rank * self.head_per_rank if world > 1 else 0
        self.head_r1 = min(V, self.head_r0 + self.head_per_rank)
        self.head_valid_rows = max(0, self.head_r1 - self.head_r0)
        self.head_has_pad = (self.head_vocab_pad != V)

        hsr = getattr(model, "head_surface_rows", None)
        if hsr is not None and hsr.numel() > 0:
            self.head_surface_rows = hsr.to(device=dev)
        else:
            self.head_surface_rows = None

        self.head_act_pad = torch.zeros((self.head_vocab_pad, D), dtype=self.act_dtype, device=dev)
        self.head_act_pad[:V].copy_(self.head.detach().to(self.act_dtype))
        self.head_act = self.head_act_pad[:V]
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)

        self.head_sh = torch.zeros((self.head_per_rank, D), dtype=torch.float32, device=dev)
        if self.head_valid_rows > 0:
            self.head_sh[:self.head_valid_rows].copy_(self.head.detach()[self.head_r0:self.head_r1].float())
        self.h_mu_sh = torch.zeros_like(self.head_sh)
        self.h_nu_sh = torch.zeros_like(self.head_sh)
        self.g_head_sh = torch.zeros_like(self.head_sh)

        self.head_priv_dim = (D // 2) if self.head_surface_rows is not None else D
        r0_sq = float(self.head.detach()[:, :self.head_priv_dim].float().square().sum().item()) / max(1, V)
        self.head_r0_priv = max(1e-6, math.sqrt(r0_sq))
        self.head_row_eq_scale = self.head_row_eq
        if self.head_has_pad:
            hv = [1.0 if k < self.head_valid_rows else 0.0 for k in range(self.head_per_rank)]
            self.head_valid_mask = torch.tensor(hv, dtype=torch.float32, device=dev).view(self.head_per_rank, 1)
        else:
            self.head_valid_mask = None

        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0

        pin_sched = (dev.type == "cuda")
        self._sched_cpu = torch.zeros(8, dtype=torch.float32, pin_memory=pin_sched)
        self._sched_gpu = torch.zeros(8, dtype=torch.float32, device=dev)

        # Embed (+ optional Hydra n-gram tables) + trunk non-Muon params + optional fast_gate_params + head_bias
        self.emb = model.embed.weight
        hydra_mod = getattr(model, "hydra_mem", None)
        hydra_tbls = list(hydra_mod.tables.parameters()) if hydra_mod is not None else []
        self.emb_params = [self.emb] + hydra_tbls
        self.head_bias = [model.lm_head.bias] if model.lm_head.bias is not None else []

        muon_ids = {id(p) for p in self.muon_params}
        excl_ids = muon_ids | {id(self.head)} | {id(p) for p in self.emb_params} | {id(p) for p in self.head_bias}
        fg_scale = float(fast_gate_lr_scale)
        use_fg = abs(fg_scale - 1.0) > 1e-6
        fg_suffixes = (
            "canon_d_gate",
            "canon_d_up",
            "holo_gate",
            "smear_weight",
            "smear_bias",
            "ve_gate_1d",
            "ve_bias_1d",
        )
        self.non_2d = []
        self.fast_gate_params = []
        for n, p in model.named_parameters():
            if id(p) in excl_ids:
                continue
            if use_fg and n.endswith(fg_suffixes):
                self.fast_gate_params.append(p)
            else:
                self.non_2d.append(p)

        self._adam_groups_spec = [
            {
                "params": self.emb_params,
                "lr": 0.0,
                "lr_scale": 1.0,
                "base_wd": float(self.wd_emb),
                "weight_decay": float(self.wd_emb),
            },
        ]
        if self.non_2d:
            self._adam_groups_spec.append(
                {"params": self.non_2d, "lr": 0.0, "lr_scale": 1.0, "base_wd": 0.0, "weight_decay": 0.0}
            )
        if self.fast_gate_params:
            self._adam_groups_spec.append(
                {"params": self.fast_gate_params, "lr": 0.0, "lr_scale": fg_scale, "base_wd": 0.0, "weight_decay": 0.0}
            )
        if self.head_bias:
            self._adam_groups_spec.append(
                {
                    "params": self.head_bias,
                    "lr": 0.0,
                    "lr_scale": float(head_bias_lr_scale),
                    "base_wd": float(head_bias_wd),
                    "weight_decay": float(head_bias_wd),
                }
            )

        # Order flat buffer as `[emb_params..., non_2d..., fast_gate_params..., head_bias...]` so clip slices are contiguous
        self.adam_params = self.emb_params + self.non_2d + self.fast_gate_params + self.head_bias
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
        emb_n = sum(p.numel() for p in self.emb_params)
        non2d_n = sum(p.numel() for p in self.non_2d) + sum(p.numel() for p in self.fast_gate_params)
        self._adam_clip_slices = [self.adam_flat_buf[:emb_n]]
        if non2d_n > 0:
            self._adam_clip_slices.append(self.adam_flat_buf[emb_n:emb_n + non2d_n])
        if self.head_bias:
            self._adam_clip_slices.append(self.adam_flat_buf[emb_n + non2d_n:])

        n_all = sum(p.numel() for p in model.parameters())
        assert sum(p.numel() for p in self.muon_params + [self.head] + self.adam_params) == n_all, (
            "Parameter accounting mismatch in ShardedInklingMuonH!"
        )
        self.swa_count = 0
        self._swa_P_sh = None
        self._swa_head_sh = None
        self._swa_adam = None
        self.pema_steps = 0
        self._pema_P_sh = None
        self._pema_head_sh = None
        self._pema_adam = None
        self._init_adam()

    @property
    def pema_count(self) -> int:
        return self.pema_steps

    def _init_adam(self):
        self.adam = torch.optim.AdamW(
            [dict(g) for g in self._adam_groups_spec],
            betas=(self.b1, self.b2),
            eps=1e-8,
            weight_decay=0.0,
            fused=torch.cuda.is_available(),
        )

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
            p_tmp = self.P_sh[key].clone()
            g_tmp = torch.zeros_like(self.g_sh_buf[key])
            b_tmp = torch.zeros_like(self.buf_sh[key])
            v_tmp = torch.zeros_like(self.v_bufs[key])
            _ = fn(p_tmp, g_tmp, b_tmp, v_tmp, one, mom, zero, va, one, self.act_dtype)
        h_tmp = self.head_sh.clone()
        gh_tmp = torch.zeros_like(self.g_head_sh)
        hm_tmp = torch.zeros_like(self.h_mu_sh)
        hn_tmp = torch.zeros_like(self.h_nu_sh)
        u_tmp, sc_tmp = _adamh_sh1_c(
            h_tmp, gh_tmp, hm_tmp, hn_tmp, one, self.b1, omb2, one, one, self.eps,
            self.head_row_eq_scale, self.head_r0_priv, self.head_priv_dim, self.head_valid_mask,
        )
        _ = _adamh_sh2_c(h_tmp, u_tmp, sc_tmp, zero, self.act_dtype)

    @torch.no_grad()
    def reset_from_model(self):
        for key in self.groups:
            per = self.P_sh[key].shape[0]
            p_idx = self.padded_idx[key]
            s0 = self.rank * per if self.world > 1 else 0
            for k in range(per):
                oi = p_idx[s0 + k]
                src = self.muon_params[oi].t() if self.is_transposed[oi] else self.muon_params[oi]
                self.P_sh[key][k].copy_(src.float())
            for k, m_i in enumerate(p_idx):
                src = self.muon_params[m_i].t() if self.is_transposed[m_i] else self.muon_params[m_i]
                self.w_act_tot[key][k].copy_(src.to(self.act_dtype))
            self.buf_sh[key].zero_()
            self.v_bufs[key].zero_()

        hsr = getattr(self.model, "head_surface_rows", None)
        self.head_surface_rows = hsr.to(device=self.dev) if (hsr is not None and hsr.numel() > 0) else None
        D = self.head.shape[1]
        self.head_priv_dim = (D // 2) if self.head_surface_rows is not None else D
        r0_sq = float(self.head.detach()[:, :self.head_priv_dim].float().square().sum().item()) / max(1, self.head_vocab)
        self.head_r0_priv = max(1e-6, math.sqrt(r0_sq))

        self.head_act_pad.zero_()
        self.head_act_pad[:self.head_vocab].copy_(self.head.detach().to(self.act_dtype))
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)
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
        self.swa_count = 0
        self._swa_P_sh = None
        self._swa_head_sh = None
        self._swa_adam = None
        self.pema_steps = 0
        self._pema_P_sh = None
        self._pema_head_sh = None
        self._pema_adam = None
        self._init_adam()

    @torch.no_grad()
    def zero_grads(self):
        for p in self.muon_params:
            p.grad = None
        self.adam_flat_buf.zero_()
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                p.grad = fv

    @torch.no_grad()
    def _refresh_act_from_model_head(self):
        self.head_act_pad.zero_()
        self.head_act_pad[:self.head_vocab].copy_(self.head.detach().to(self.act_dtype))
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)

    @torch.no_grad()
    def sync_fp32_to_model(self):
        """Gathers sharded FP32 master trunk & `lm_head` weights into `model` (preserving FP32 parameter dtypes)."""
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"
        for key, idx in self.groups.items():
            cnt = len(idx)
            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                _all_gather_rows(full_fp32, self.P_sh[key], self.world, is_gloo)
                src = full_fp32[:cnt]
            else:
                src = self.P_sh[key][:cnt]
            for pos_in_grp, orig_i in enumerate(idx):
                mat = src[pos_in_grp].t() if self.is_transposed[orig_i] else src[pos_in_grp]
                self.muon_params[orig_i].copy_(mat)

        V, D = self.head_vocab, self.head.shape[1]
        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            _all_gather_rows(full_head, self.head_sh, self.world, is_gloo)
            self.head.copy_(full_head[:V])
            nu_row_sh = self.h_nu_sh.mean(dim=-1).contiguous()
            full_nu = torch.empty((self.head_vocab_pad,), dtype=torch.float32, device=self.dev)
            _all_gather_rows(full_nu, nu_row_sh, self.world, is_gloo)
            row_nu = full_nu[:V].clone()
        else:
            self.head.copy_(self.head_sh[:V])
            row_nu = self.h_nu_sh[:V].mean(dim=-1).clone()
        self._refresh_act_from_model_head()
        self.model._ws_dirty = True
        return row_nu

    @torch.no_grad()
    def swa_update(self):
        """Accumulates online Welford average over ZeRO-1 sharded FP32 master weights & Adam params."""
        self.swa_count += 1
        w = 1.0 / float(self.swa_count)
        if self._swa_P_sh is None:
            self._swa_P_sh = {k: v.detach().float().clone() for k, v in self.P_sh.items()}
            self._swa_head_sh = self.head_sh.detach().float().clone()
            self._swa_adam = [p.detach().float().clone() for p in self.adam_params]
            return
        for k, v in self.P_sh.items():
            self._swa_P_sh[k].lerp_(v.float(), w)
        self._swa_head_sh.lerp_(self.head_sh.float(), w)
        for acc, p in zip(self._swa_adam, self.adam_params):
            acc.lerp_(p.detach().float(), w)

    @torch.no_grad()
    def pema_update(self, gamma: float = 1.94):
        """Accumulates step-count-anchored EDM2 Power-EMA (`w_k = (gamma + 1) / (k + gamma)`) over post-extra cooldown."""
        self.pema_steps += 1
        if self._pema_P_sh is None:
            self._pema_P_sh = {k: v.detach().float().clone() for k, v in self.P_sh.items()}
            self._pema_head_sh = self.head_sh.detach().float().clone()
            self._pema_adam = [p.detach().float().clone() for p in self.adam_params]
            return
        w = min(1.0, (float(gamma) + 1.0) / max(1.0, float(self.pema_steps) + float(gamma)))
        for k, v in self.P_sh.items():
            self._pema_P_sh[k].lerp_(v.float(), w)
        self._pema_head_sh.lerp_(self.head_sh.float(), w)
        for acc, p in zip(self._pema_adam, self.adam_params):
            acc.lerp_(p.detach().float(), w)

    @torch.no_grad()
    def sync_avg_to_model(self, mode: str = "swa", alpha: float = 1.0, live_adam_backup=None):
        """Projects spherical/Frobenius blend `(1 - alpha) * W_live + alpha * W_avg` onto live sphere radii
        for `NorMuonH` + `AdamH` + `embed` matrices while keeping 1D/3D `AdamW` params on their Euclidean chord blend."""
        if mode == "pema":
            cnt_avg = self.pema_steps
            avg_P_map = self._pema_P_sh
            avg_h_sh = self._pema_head_sh
            avg_adam_l = self._pema_adam
        else:
            cnt_avg = self.swa_count
            avg_P_map = self._swa_P_sh
            avg_h_sh = self._swa_head_sh
            avg_adam_l = self._swa_adam
        if cnt_avg <= 0 or avg_P_map is None:
            return live_adam_backup
        a = float(alpha)
        if live_adam_backup is None:
            self.sync_fp32_to_model()
            live_adam_backup = [p.detach().clone() for p in self.adam_params]
        if a <= 0.0:
            self.restore_live_model(live_adam_backup)
            return live_adam_backup
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"

        for key, idx in self.groups.items():
            cnt = len(idx)
            live_sh = self.P_sh[key].float()
            avg_sh = avg_P_map[key].float()
            blend_sh = avg_sh if a >= 1.0 else torch.lerp(live_sh, avg_sh, a)
            r_live = live_sh.norm(dim=(-2, -1), keepdim=True)
            r_blend = blend_sh.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
            proj_sh = blend_sh * (r_live / r_blend)
            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                _all_gather_rows(full_fp32, proj_sh, self.world, is_gloo)
                src = full_fp32[:cnt]
            else:
                src = proj_sh[:cnt]
            for pos_in_grp, orig_i in enumerate(idx):
                mat = src[pos_in_grp].t() if self.is_transposed[orig_i] else src[pos_in_grp]
                self.muon_params[orig_i].copy_(mat)

        V, D = self.head_vocab, self.head.shape[1]
        blend_head_sh = avg_h_sh.float() if a >= 1.0 else torch.lerp(self.head_sh.float(), avg_h_sh.float(), a)
        if use_dist:
            full_live_h = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            _all_gather_rows(full_live_h, self.head_sh.float(), self.world, is_gloo)
            r_head_live = full_live_h[:V].norm()
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            _all_gather_rows(full_head, blend_head_sh, self.world, is_gloo)
            avg_head = full_head[:V]
        else:
            r_head_live = self.head_sh[:V].float().norm()
            avg_head = blend_head_sh[:V]
        r_head_avg = avg_head.norm().clamp_min(1e-12)
        self.head.copy_(avg_head * (r_head_live / r_head_avg))
        self._refresh_act_from_model_head()

        for p, bak, avg_p in zip(self.adam_params, live_adam_backup, avg_adam_l):
            bak_f = bak.float()
            bl_p = avg_p.float() if a >= 1.0 else torch.lerp(bak_f, avg_p.float(), a)
            if p.ndim == 2:
                r_p_live = bak_f.norm()
                r_p_avg = bl_p.norm().clamp_min(1e-12)
                p.copy_((bl_p * (r_p_live / r_p_avg)).to(p.dtype))
            else:
                p.copy_(bl_p.to(p.dtype))
        self.model._ws_dirty = True
        return live_adam_backup

    @torch.no_grad()
    def sync_swa_to_model(self, alpha: float = 1.0, live_adam_backup=None):
        return self.sync_avg_to_model(mode="swa", alpha=alpha, live_adam_backup=live_adam_backup)

    @torch.no_grad()
    def sync_pema_to_model(self, swa_blend: float = 0.0, live_adam_backup=None):
        """Projects spherical/Frobenius EDM2 Power-EMA (optionally blended with SWA) onto live sphere radii."""
        if self.pema_steps <= 0 or self._pema_P_sh is None:
            return live_adam_backup
        sb = max(0.0, min(1.0, float(swa_blend)))
        has_swa = (sb > 0.0) and (self.swa_count > 0) and (self._swa_P_sh is not None)
        if not has_swa:
            return self.sync_avg_to_model(mode="pema", alpha=1.0, live_adam_backup=live_adam_backup)
        if live_adam_backup is None:
            self.sync_fp32_to_model()
            live_adam_backup = [p.detach().clone() for p in self.adam_params]
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"

        for key, idx in self.groups.items():
            cnt = len(idx)
            live_sh = self.P_sh[key].float()
            blend_sh = torch.lerp(self._pema_P_sh[key].float(), self._swa_P_sh[key].float(), sb)
            r_live = live_sh.norm(dim=(-2, -1), keepdim=True)
            r_blend = blend_sh.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
            proj_sh = blend_sh * (r_live / r_blend)
            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                _all_gather_rows(full_fp32, proj_sh, self.world, is_gloo)
                src = full_fp32[:cnt]
            else:
                src = proj_sh[:cnt]
            for pos_in_grp, orig_i in enumerate(idx):
                mat = src[pos_in_grp].t() if self.is_transposed[orig_i] else src[pos_in_grp]
                self.muon_params[orig_i].copy_(mat)

        V, D = self.head_vocab, self.head.shape[1]
        blend_head_sh = torch.lerp(self._pema_head_sh.float(), self._swa_head_sh.float(), sb)
        if use_dist:
            full_live_h = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            _all_gather_rows(full_live_h, self.head_sh.float(), self.world, is_gloo)
            r_head_live = full_live_h[:V].norm()
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            _all_gather_rows(full_head, blend_head_sh, self.world, is_gloo)
            avg_head = full_head[:V]
        else:
            r_head_live = self.head_sh[:V].float().norm()
            avg_head = blend_head_sh[:V]
        r_head_avg = avg_head.norm().clamp_min(1e-12)
        self.head.copy_(avg_head * (r_head_live / r_head_avg))
        self._refresh_act_from_model_head()

        for p, bak, pm_p, sw_p in zip(self.adam_params, live_adam_backup, self._pema_adam, self._swa_adam):
            bak_f = bak.float()
            bl_p = torch.lerp(pm_p.float(), sw_p.float(), sb)
            if p.ndim == 2:
                r_p_live = bak_f.norm()
                r_p_avg = bl_p.norm().clamp_min(1e-12)
                p.copy_((bl_p * (r_p_live / r_p_avg)).to(p.dtype))
            else:
                p.copy_(bl_p.to(p.dtype))
        self.model._ws_dirty = True
        return live_adam_backup

    @torch.no_grad()
    def swa_free(self):
        """Releases sharded FP32 SWA and Power-EMA buffers once selection completes."""
        self._swa_P_sh = None
        self._swa_head_sh = None
        self._swa_adam = None
        self._pema_P_sh = None
        self._pema_head_sh = None
        self._pema_adam = None

    @torch.no_grad()
    def restore_live_model(self, live_adam_backup):
        """Restores live final-iterate Muon, `lm_head`, and Adam weights onto `model`."""
        if live_adam_backup is not None:
            for p, bak in zip(self.adam_params, live_adam_backup):
                p.copy_(bak.to(p.dtype))
        return self.sync_fp32_to_model()

    @torch.no_grad()
    def step(
        self,
        lr: float,
        adam_lr: float,
        gW_full_or_pad,
        head_works_list,
        mom_cd_frac: float = 0.0,
        batch_mult: float = 1.0,
        lr_ratio: float = 1.0,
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
        self._sched_gpu.copy_(self._sched_cpu, non_blocking=True)
        lr_t = self._sched_gpu[0]
        mom_t = self._sched_gpu[1]
        v_alpha_muon = self._sched_gpu[2]
        bc2_muon = self._sched_gpu[3]
        one_m_b2_h = self._sched_gpu[4]
        bc1_h = self._sched_gpu[5]
        bc2_h = self._sched_gpu[6]

        # 1. Zero-copy flat Adam async all_reduce
        adam_work = None
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                if p.grad is not None:
                    fv.copy_(p.grad)
                p.grad = fv
        if use_dist:
            adam_work = dist.all_reduce(self.adam_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        # 2. Pack FP32 trunk grads into canonical `(min(r, c), max(r, c))` `reduce_scatter` buffers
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

        # 3. Launch exact FP32 Muon `reduce_scatter_tensor` calls asynchronously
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

        # 4. Overlap Window #1: Run 8x-sharded L2-resident `lm_head` AdamH while Muon RS + Adam AR fly
        if head_works_list:
            for wk in head_works_list:
                wk.wait()
            head_works_list.clear()
        if is_gloo and gW_full_or_pad is not None:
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
            self.head_row_eq_scale, self.head_r0_priv, self.head_priv_dim, self.head_valid_mask,
        )
        head_sc_work = dist.all_reduce(head_scalars, op=dist.ReduceOp.SUM, async_op=True) if use_dist else None

        # 5. Wait for Muon `reduce_scatter` + compute exact global `gnorm_muon`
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

        # 6. Finish `lm_head` AdamH Part 2 + launch async BF16 `all_gather_into_tensor` into `head_act_pad`
        ag_works = []
        ag_srcs = []
        if head_sc_work is not None:
            head_sc_work.wait()
        head_bf16_sh = _adamh_sh2_c(self.head_sh, u_head_sh, head_scalars, lr_t, self.act_dtype).contiguous()
        if use_dist:
            if is_gloo:
                dist.all_gather(list(self.head_act_pad.chunk(self.world, dim=0)), head_bf16_sh)
            else:
                ag_srcs.append(head_bf16_sh)
                ag_works.append(dist.all_gather_into_tensor(self.head_act_pad, head_bf16_sh, async_op=True))
        else:
            self.head_act_pad[:self.head_vocab].copy_(head_bf16_sh[:self.head_vocab])

        # 7. Compiled PolarExpress True-Axis NorMuonH across canonical shape buckets + async BF16 `all_gather`
        for key in self.groups:
            d_out, d_in = key
            fn = _muon_shard_c_col if d_out < d_in else _muon_shard_c_row
            newP_bf16_sh = fn(
                self.P_sh[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key],
                clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, self.act_dtype,
            ).contiguous()
            if use_dist:
                if is_gloo:
                    dist.all_gather(list(self.w_act_tot[key].chunk(self.world, dim=0)), newP_bf16_sh)
                else:
                    ag_srcs.append(newP_bf16_sh)
                    ag_works.append(dist.all_gather_into_tensor(self.w_act_tot[key], newP_bf16_sh, async_op=True))
            else:
                self.w_act_tot[key].copy_(newP_bf16_sh)

        # 8. Overlap Window #2: Zero-copy `(emb, non_2d, head_bias)` clip + schedule-scaled AdamC overlapped with `ag_works`
        if adam_work is not None:
            adam_work.wait()
        clip_norms = torch._foreach_norm(self._adam_clip_slices)
        for sl, n in zip(self._adam_clip_slices, clip_norms):
            sl.mul_(torch.clamp(self.mgn / n.clamp(min=1e-12), max=1.0))
        stats["gnorm_emb"] = clip_norms[0]
        stats["gnorm_adam"] = clip_norms[1] if len(clip_norms) > 1 else clip_norms[0]

        lr_r = max(0.0, float(lr_ratio))
        for grp in self.adam.param_groups:
            grp["lr"] = adam_lr * float(grp.get("lr_scale", 1.0))
            grp["betas"] = (self.b1, b2_head_eff)
            bwd = float(grp.get("base_wd", grp.get("weight_decay", 0.0)))
            grp["weight_decay"] = (bwd * lr_r) if self.adamc else bwd
        self.adam.step()

        for wk in ag_works:
            wk.wait()
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)
        if self._param_copy_dsts:
            torch._foreach_copy_(self._param_copy_dsts, self._param_copy_srcs)
        if not use_dist:
            self.head.copy_(self.head_sh[:self.head_vocab])
        return stats


ShardedSplitMuonH = ShardedInklingMuonH
