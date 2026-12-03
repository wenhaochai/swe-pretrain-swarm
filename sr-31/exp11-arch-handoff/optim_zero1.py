"""Unified 8x ZeRO-1 Hopper SM90 Optimizer Engine (`ShardedInklingMuonH` + `ShardedSplitMuonH`) for `sr-31` Group B.

Supports single-trunk `Inkling2Mini`, single-trunk `MHGAU`, same-family `K=2`, and cross-architecture
`[Inkling2Mini, MHGAU]` pure-static multi-trunk schedules under identical ZeRO-1 collectives (both NCCL on 8xH100
and Gloo on multi-process CPU smoke tests):
  1. Canonical `(min(r, c), max(r, c))` ZeRO-1 True-Axis PolarExpress-NorMuonH + Horizon-Invariant `beta2 ** batch_mult`.
  2. 8x ZeRO-1 Sharded `lm_head` Global-Frobenius `AdamH` + `lr`-Proportional `RowEq-AdamH` + `DualSurface` `fold_surface_rows_`.
  3. Zero-Copy Flat `adam_flat_buf` + Contiguous Global Norm Clip + Fused `AdamW` + Optional `PairSym-ScaleWD`.
  4. Zero-Collective ZeRO-1 Sharded `Cooldown SWA` + `EDM2 Power-EMA` with configurable Frobenius sphere reprojection.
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


def norm_preserving(P: torch.Tensor, U: torch.Tensor, lr: torch.Tensor, r_target: torch.Tensor) -> torch.Tensor:
    pn = torch.linalg.matrix_norm(P, keepdim=True).clamp(min=1e-10)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * (pn / un)
    return newp * (r_target / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10))


def _muon_shard_step_row(
    P_sh, g_raw_sh, buf_sh, v_buf_sh, r0_sh, clip_coef, mom, lr, v_alpha, bc2, fball_t, act_dtype: torch.dtype
):
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-1, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = norm_preserving(P_sh, O_eq, lr, r0_sh * fball_t)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _muon_shard_step_col(
    P_sh, g_raw_sh, buf_sh, v_buf_sh, r0_sh, clip_coef, mom, lr, v_alpha, bc2, fball_t, act_dtype: torch.dtype
):
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-2, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = norm_preserving(P_sh, O_eq, lr, r0_sh * fball_t)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _adamh_sharded_part1(
    W_sh, g_sh, mu_sh, nu_sh,
    clip_coef, b1: float, one_m_b2_t, bc1, bc2, eps: float,
    row_eq_scale: float, r0_priv: float, s_eq: int, valid_mask,
):
    gf = g_sh.float() * clip_coef
    mu_sh.lerp_(gf, 1.0 - b1)
    nu_sh.lerp_(gf * gf, one_m_b2_t)
    u_sh = (mu_sh / bc1) / ((nu_sh / bc2).sqrt() + eps)
    if row_eq_scale > 0.0 and s_eq > 0:
        w_priv = W_sh[:, :s_eq]
        r_norm = w_priv.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        coef = row_eq_scale * (1.0 - r0_priv / r_norm)
        if valid_mask is not None:
            coef = coef * valid_mask
        u_sh[:, :s_eq].add_(w_priv * coef)
    wf = W_sh.double()
    uf = u_sh.double()
    scalars = torch.stack((uf.square().sum(), (wf * uf).sum(), wf.square().sum()))
    return u_sh, scalars


def _adamh_sharded_part2(W_sh, u_sh, scalars_tot, lr, r_target_head, act_dtype: torch.dtype):
    u_sq = scalars_tot[0]
    wu_dot = scalars_tot[1]
    w_sq = scalars_tot[2]
    pn = w_sq.clamp(min=1e-24).sqrt()
    un = u_sq.clamp(min=1e-20).sqrt()
    alpha = lr.double() * pn / un
    new_sq = (w_sq - 2.0 * alpha * wu_dot + alpha * alpha * u_sq).clamp(min=1e-24)
    scale = (r_target_head.double() / new_sq.sqrt()).float()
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
    backend = kw.pop("backend", os.environ.get("NANOTB_COMPILE_BACKEND", "inductor"))
    _muon_shard_c_row = torch.compile(_muon_shard_step_row, backend=backend, **kw)
    _muon_shard_c_col = torch.compile(_muon_shard_step_col, backend=backend, **kw)
    _adamh_sh1_c = torch.compile(_adamh_sharded_part1, backend=backend, **kw)
    _adamh_sh2_c = torch.compile(_adamh_sharded_part2, backend=backend, **kw)


def reset_compiled_helpers():
    global _muon_shard_c_row, _muon_shard_c_col, _adamh_sh1_c, _adamh_sh2_c
    _muon_shard_c_row = _muon_shard_step_row
    _muon_shard_c_col = _muon_shard_step_col
    _adamh_sh1_c = _adamh_sharded_part1
    _adamh_sh2_c = _adamh_sharded_part2


enable_compiled_helpers = compile_optim_helpers


def _all_gather_rows(dst: torch.Tensor, src: torch.Tensor, world: int, is_gloo: bool):
    if is_gloo:
        dist.all_gather(list(dst.chunk(world, dim=0)), src.contiguous())
    else:
        dist.all_gather_into_tensor(dst, src.contiguous())


class ShardedInklingMuonH:
    """8x ZeRO-1 Canonical-Bucket PE-NorMuonH + Sharded `lm_head` RowEq-AdamH + Flat AdamW + Sphere SWA/PEMA."""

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
        emb_wd: float = 0.04,
        norm_wd: float = 0.0,
        head_row_eq: float = 0.0,
        head_bias_lr_scale: float = 1.0,
        head_bias_wd: float = 1.0,
        canon_d_lr_scale: float = 3.0,
        head_surface_rows=None,
    ):
        self.model = model
        self.rank, self.world = int(rank), int(world)
        self.m_target = float(momentum)
        self.b1, self.b2, self.eps, self.mgn = float(beta1), float(beta2), float(eps), float(max_grad_norm)
        self.muon_b2 = float(muon_beta2)
        self.horizon_b2 = bool(horizon_b2)
        self.mom_warm_steps = int(mom_warm_steps)
        self.emb_wd = max(0.0, float(emb_wd))
        self.norm_wd = max(0.0, float(norm_wd))
        self.head_row_eq = max(0.0, float(head_row_eq))
        self.canon_d_lr_scale = max(0.0, float(canon_d_lr_scale))
        self.bf16_layer_views = None
        self.w_ve_all_leaf = None
        dev = model.embed.weight.device
        self.dev = dev
        self.act_dtype = (
            torch.bfloat16
            if (dev.type == "cuda" or os.environ.get("NANOTB_CPU_BF16_TEST") == "1")
            else torch.float32
        )

        # Collect non-gate 2D matrices inside `model.layers` in deterministic module order; transpose tall `r > c` into `(c, r)`
        fp32_param_ids = {
            id(blk.rel_proj.weight)
            for blk in model.layers
            if getattr(blk, "rel_proj", None) is not None
        }
        hydra_mod = getattr(model, "hydra_mem", None)
        hydra_proj_params = [hydra_mod.proj.weight] if hydra_mod is not None else []
        hydra_emb_params = [t.weight for t in hydra_mod.tables] if hydra_mod is not None else []
        self.muon_params = (
            [p for blk in model.layers for n, p in blk.named_parameters() if p.ndim == 2 and "ve_gate" not in n]
            + hydra_proj_params
        )
        self._muon_id_set = {id(p) for p in self.muon_params}
        self._hydra_emb_id_set = {id(p) for p in hydra_emb_params}
        self.is_transposed = [bool(p.shape[0] > p.shape[1]) for p in self.muon_params]

        self.groups = {}
        self.param_to_slot = {}
        for i, p in enumerate(self.muon_params):
            key = (p.shape[1], p.shape[0]) if self.is_transposed[i] else tuple(p.shape)
            pos = len(self.groups.setdefault(key, []))
            self.groups[key].append(i)
            self.param_to_slot[i] = (key, pos)

        self.P_sh = {}
        self.r0_sh = {}
        self.buf_sh = {}
        self.v_bufs = {}
        self.valid_mask_sh = {}
        self.has_padding = {}
        self.w_act_tot = {}
        self.key_act_dtype = {}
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
            k_dt = (
                torch.float32
                if (d_out <= 32 or any(id(self.muon_params[oi]) in fp32_param_ids for oi in idx))
                else self.act_dtype
            )
            self.key_act_dtype[key] = k_dt

            s0, s1 = (rank * per, (rank + 1) * per) if world > 1 else (0, cnt)
            self.P_sh[key] = torch.stack(
                [_canon(p_idx[k]).detach().float().clone() for k in range(s0, s1)]
            ).contiguous()
            self.r0_sh[key] = torch.linalg.matrix_norm(self.P_sh[key], keepdim=True).clamp(min=1e-10).contiguous()
            self.buf_sh[key] = torch.zeros_like(self.P_sh[key])
            self.v_bufs[key] = torch.zeros((per,) + v_shape_2d, dtype=torch.float32, device=dev)
            vm = [1.0 if (s0 + k) < cnt else 0.0 for k in range(per)]
            self.valid_mask_sh[key] = torch.tensor(vm, dtype=torch.float32, device=dev).view(per, 1, 1)

            w_tot = torch.stack(
                [_canon(p_idx[k]).detach().to(k_dt) for k in range(tot)]
            ).contiguous()
            self.w_act_tot[key] = w_tot
            self.g_tot_buf[key] = torch.zeros((tot, d_out, d_in), dtype=torch.float32, device=dev)
            self.g_sh_buf[key] = torch.zeros((per, d_out, d_in), dtype=torch.float32, device=dev)

            for pos, oi in enumerate(idx):
                self._param_copy_dsts.append(self.muon_params[oi].data)
                self._param_copy_srcs.append(w_tot[pos].t() if self.is_transposed[oi] else w_tot[pos])

        self.head = model.lm_head.weight
        V, D = self.head.shape
        self.head_vocab = V
        self.head_per_rank = (V + world - 1) // world if world > 1 else V
        self.head_vocab_pad = self.head_per_rank * world if world > 1 else V
        self.head_r0 = rank * self.head_per_rank if world > 1 else 0
        self.head_r1 = min(V, self.head_r0 + self.head_per_rank)
        self.head_valid_rows = max(0, self.head_r1 - self.head_r0)
        self.head_has_pad = (self.head_vocab_pad != V)

        hsr = head_surface_rows if head_surface_rows is not None else getattr(model, "head_surface_rows", None)
        if hsr is not None and hsr.numel() > 0:
            self.head_surface_rows = hsr.to(device=dev, dtype=torch.long).contiguous()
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
        self.head_row_eq_scale = (
            self.head_row_eq * math.sqrt(float(max(1, self.head_priv_dim))) / self.head_r0_priv
            if self.head_row_eq > 0.0
            else 0.0
        )
        self.head_valid_mask = torch.zeros((self.head_per_rank, 1), dtype=torch.float32, device=dev)
        if self.head_valid_rows > 0:
            self.head_valid_mask[:self.head_valid_rows] = 1.0

        self._init_muon_norms = [float(p.detach().float().norm().item()) for p in self.muon_params]
        self._init_head_norm = float(self.head.detach().float().norm().item())
        self.cur_fball_scale = 1.0
        self._max_lr_seen = 0.0

        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0

        pin_sched = (dev.type == "cuda")
        self._sched_cpu = torch.zeros(10, dtype=torch.float32, pin_memory=pin_sched)
        self._sched_gpu = torch.zeros(10, dtype=torch.float32, device=dev)

        self.emb = model.embed.weight
        self.emb_params = [self.emb] + hydra_emb_params
        self.head_bias = [model.lm_head.bias] if model.lm_head.bias is not None else []
        self.non_2d = []
        self.canon_d_params = []
        self._norm_1d_params = []
        for n, p in model.named_parameters():
            if (
                id(p) not in self._muon_id_set
                and id(p) not in self._hydra_emb_id_set
                and p is not self.emb
                and p is not self.head
                and n != "lm_head.bias"
            ):
                if n.endswith(("mlp_gu_sconv", "canon_a", "canon_c", "holo_gate", "hydra_mem.scale")):
                    self.canon_d_params.append(p)
                else:
                    self.non_2d.append(p)
                if "norm" in n and p.ndim == 1:
                    self._norm_1d_params.append(p)
        self._norm_1d_init = [p.detach().clone() for p in self._norm_1d_params]

        self._adam_groups_spec = [
            {"params": self.emb_params, "lr": 0.0, "lr_scale": 1.0, "weight_decay": float(self.emb_wd)},
        ]
        if self.non_2d:
            self._adam_groups_spec.append(
                {"params": self.non_2d, "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.0}
            )
        if self.canon_d_params:
            self._adam_groups_spec.append(
                {"params": self.canon_d_params, "lr": 0.0, "lr_scale": float(self.canon_d_lr_scale), "weight_decay": 0.0}
            )
        if self.head_bias:
            self._adam_groups_spec.append(
                {
                    "params": self.head_bias,
                    "lr": 0.0,
                    "lr_scale": float(head_bias_lr_scale),
                    "weight_decay": float(head_bias_wd),
                }
            )

        self.adam_params = self.emb_params + self.non_2d + self.canon_d_params + self.head_bias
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
        trunk_non2d_n = sum(p.numel() for p in self.non_2d) + sum(p.numel() for p in self.canon_d_params)
        self._adam_clip_slices = [self.adam_flat_buf[:emb_n]]
        if trunk_non2d_n > 0:
            self._adam_clip_slices.append(self.adam_flat_buf[emb_n:emb_n + trunk_non2d_n])
        if self.head_bias:
            self._adam_clip_slices.append(self.adam_flat_buf[emb_n + trunk_non2d_n:])

        n_all = sum(p.numel() for p in model.parameters())
        assert sum(p.numel() for p in self.muon_params + [self.head] + self.adam_params) == n_all, (
            "Parameter accounting mismatch in ShardedInklingMuonH!"
        )
        self._init_adam()
        self.clear_swa()

    def _init_adam(self):
        self.adam = torch.optim.AdamW(
            [dict(g) for g in self._adam_groups_spec],
            betas=(self.b1, self.b2),
            eps=1e-8,
            weight_decay=0.0,
            fused=torch.cuda.is_available(),
        )

    def _refresh_act_from_model_head(self):
        self.head_act_pad.zero_()
        self.head_act_pad[:self.head_vocab].copy_(self.head.detach().to(self.act_dtype))
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)

    @torch.no_grad()
    def warmup_compiled_helpers(self):
        one = torch.ones((), dtype=torch.float32, device=self.dev)
        zero = torch.zeros((), dtype=torch.float32, device=self.dev)
        mom = torch.tensor(0.90, dtype=torch.float32, device=self.dev)
        va = torch.tensor(0.05, dtype=torch.float32, device=self.dev)
        omb2 = torch.tensor(1.0 - self.b2, dtype=torch.float32, device=self.dev)
        r_head_t = torch.tensor(max(1e-12, self._init_head_norm), dtype=torch.float32, device=self.dev)
        for key in self.groups:
            d_out, d_in = key
            fn = _muon_shard_c_col if d_out < d_in else _muon_shard_c_row
            p_tmp = self.P_sh[key].clone()
            g_tmp = torch.zeros_like(self.g_sh_buf[key])
            b_tmp = torch.zeros_like(self.buf_sh[key])
            v_tmp = torch.zeros_like(self.v_bufs[key])
            _ = fn(p_tmp, g_tmp, b_tmp, v_tmp, self.r0_sh[key], one, mom, zero, va, one, one, self.key_act_dtype[key])
        h_tmp = self.head_sh.clone()
        gh_tmp = torch.zeros_like(self.g_head_sh)
        hm_tmp = torch.zeros_like(self.h_mu_sh)
        hn_tmp = torch.zeros_like(self.h_nu_sh)
        u_tmp, sc_tmp = _adamh_sh1_c(
            h_tmp, gh_tmp, hm_tmp, hn_tmp,
            one, self.b1, omb2, one, one, self.eps,
            self.head_row_eq_scale, self.head_r0_priv, self.head_priv_dim, self.head_valid_mask,
        )
        _ = _adamh_sh2_c(h_tmp, u_tmp, sc_tmp, zero, r_head_t, self.act_dtype)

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
            self.r0_sh[key].copy_(torch.linalg.matrix_norm(self.P_sh[key], keepdim=True).clamp(min=1e-10))
            for k, m_i in enumerate(p_idx):
                src = self.muon_params[m_i].t() if self.is_transposed[m_i] else self.muon_params[m_i]
                self.w_act_tot[key][k].copy_(src.to(self.key_act_dtype[key]))
            self.buf_sh[key].zero_()
            self.v_bufs[key].zero_()

        hsr = getattr(self.model, "head_surface_rows", None)
        if hsr is not None and hsr.numel() > 0:
            self.head_surface_rows = hsr.to(device=self.dev, dtype=torch.long).contiguous()
        D = self.head.shape[1]
        self.head_priv_dim = (D // 2) if self.head_surface_rows is not None else D
        r0_sq = float(self.head.detach()[:, :self.head_priv_dim].float().square().sum().item()) / max(1, self.head_vocab)
        self.head_r0_priv = max(1e-6, math.sqrt(r0_sq))
        self.head_row_eq_scale = (
            self.head_row_eq * math.sqrt(float(max(1, self.head_priv_dim))) / self.head_r0_priv
            if self.head_row_eq > 0.0
            else 0.0
        )

        self._refresh_act_from_model_head()
        self.head_sh.zero_()
        if self.head_valid_rows > 0:
            self.head_sh[:self.head_valid_rows].copy_(self.head.detach()[self.head_r0:self.head_r1].float())
        self.h_mu_sh.zero_()
        self.h_nu_sh.zero_()
        self.g_head_sh.zero_()
        self._init_muon_norms = [float(p.detach().float().norm().item()) for p in self.muon_params]
        self._init_head_norm = float(self.head.detach().float().norm().item())
        self._norm_1d_init = [p.detach().clone() for p in self._norm_1d_params]
        self.cur_fball_scale = 1.0
        self._max_lr_seen = 0.0
        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0
        self._init_adam()
        self.clear_swa()

    @torch.no_grad()
    def zero_grads(self):
        for p in self.muon_params:
            p.grad = None
        self.adam_flat_buf.zero_()
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                p.grad = fv

    @torch.no_grad()
    def sync_fp32_to_model(self):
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
    def update_swa(self):
        if self.swa_n == 0 or self.swa_P_sh is None:
            self.swa_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.swa_head_sh = self.head_sh.detach().clone()
            self.swa_adam = [p.detach().float().clone() for p in self.adam_params]
            self.swa_fball_acc = float(self.cur_fball_scale)
            self.swa_n = 1
            return
        self.swa_n += 1
        alpha = 1.0 / float(self.swa_n)
        self.swa_fball_acc += alpha * (float(self.cur_fball_scale) - self.swa_fball_acc)
        for k, acc in self.swa_P_sh.items():
            acc.lerp_(self.P_sh[k], alpha)
        self.swa_head_sh.lerp_(self.head_sh, alpha)
        for i, p in enumerate(self.adam_params):
            self.swa_adam[i].lerp_(p.detach().float(), alpha)

    swa_update = update_swa

    @torch.no_grad()
    def update_pema(self, u_prog: float, gamma: float = 1.94):
        u = max(1e-4, float(u_prog))
        if self.pema_n == 0 or self.pema_P_sh is None:
            self.pema_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.pema_head_sh = self.head_sh.detach().clone()
            self.pema_adam = [p.detach().float().clone() for p in self.adam_params]
            self.pema_fball_acc = float(self.cur_fball_scale)
            self.pema_last_u = u
            self.pema_n = 1
            return
        u_eff = max(self.pema_last_u + 1e-6, u)
        beta = (self.pema_last_u / u_eff) ** (float(gamma) + 1.0)
        alpha = max(0.0, min(1.0, 1.0 - beta))
        self.pema_n += 1
        self.pema_last_u = u_eff
        self.pema_fball_acc += alpha * (float(self.cur_fball_scale) - self.pema_fball_acc)
        for k, acc in self.pema_P_sh.items():
            acc.lerp_(self.P_sh[k], alpha)
        self.pema_head_sh.lerp_(self.head_sh, alpha)
        for i, p in enumerate(self.adam_params):
            self.pema_adam[i].lerp_(p.detach().float(), alpha)

    @torch.no_grad()
    def _sync_avg_shards_to_model(
        self, P_sh_dict, head_sh_t, adam_list, f_avg: float, reproject_sphere: bool = True, sphere_alpha: float = -1.0
    ):
        if P_sh_dict is None:
            return False
        if self._final_adam_backup is None:
            self._final_adam_backup = [p.detach().clone() for p in self.adam_params]
        alpha = float(sphere_alpha) if float(sphere_alpha) >= 0.0 else (1.0 if reproject_sphere else 0.0)
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"
        for key, idx in self.groups.items():
            cnt = len(idx)
            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                _all_gather_rows(full_fp32, P_sh_dict[key], self.world, is_gloo)
                src = full_fp32[:cnt]
            else:
                src = P_sh_dict[key][:cnt]
            for pos_in_grp, orig_i in enumerate(idx):
                mat = src[pos_in_grp].t() if self.is_transposed[orig_i] else src[pos_in_grp]
                if alpha > 0.0:
                    r0 = self._init_muon_norms[orig_i] * f_avg
                    if r0 > 0.0:
                        scale = r0 / mat.norm().clamp(min=1e-12)
                        mat = mat * (1.0 + alpha * (scale - 1.0))
                self.muon_params[orig_i].copy_(mat)
        V, D = self.head_vocab, self.head.shape[1]
        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            _all_gather_rows(full_head, head_sh_t, self.world, is_gloo)
            h_mat = full_head[:V]
        else:
            h_mat = head_sh_t[:V]
        if alpha > 0.0 and self._init_head_norm > 0.0:
            r_h = self._init_head_norm * f_avg
            scale_h = r_h / h_mat.norm().clamp(min=1e-12)
            h_mat = h_mat * (1.0 + alpha * (scale_h - 1.0))
        self.head.copy_(h_mat)
        self._refresh_act_from_model_head()
        for p, acc in zip(self.adam_params, adam_list):
            p.copy_(acc.to(p.dtype))
        self.model._ws_dirty = True
        return True

    @torch.no_grad()
    def sync_swa_to_model(self, reproject_sphere: bool = True, sphere_alpha: float = -1.0):
        if self.swa_n <= 0 or self.swa_P_sh is None:
            return False
        return self._sync_avg_shards_to_model(
            self.swa_P_sh, self.swa_head_sh, self.swa_adam, float(self.swa_fball_acc),
            reproject_sphere=reproject_sphere, sphere_alpha=sphere_alpha,
        )

    @torch.no_grad()
    def sync_pema_to_model(self, reproject_sphere: bool = False, sphere_alpha: float = 0.0):
        if self.pema_n <= 0 or self.pema_P_sh is None:
            return False
        return self._sync_avg_shards_to_model(
            self.pema_P_sh, self.pema_head_sh, self.pema_adam, float(self.pema_fball_acc),
            reproject_sphere=reproject_sphere, sphere_alpha=sphere_alpha,
        )

    @torch.no_grad()
    def restore_final_to_model(self):
        if self._final_adam_backup is None:
            return self.sync_fp32_to_model()
        for p, bak in zip(self.adam_params, self._final_adam_backup):
            p.copy_(bak)
        return self.sync_fp32_to_model()

    @torch.no_grad()
    def clear_swa(self):
        self.swa_n = 0
        self.swa_fball_acc = 1.0
        self.swa_P_sh = None
        self.swa_head_sh = None
        self.swa_adam = None
        self.pema_n = 0
        self.pema_last_u = 0.0
        self.pema_fball_acc = 1.0
        self.pema_P_sh = None
        self.pema_head_sh = None
        self.pema_adam = None
        self._final_adam_backup = None

    @torch.no_grad()
    def step(
        self,
        lr: float,
        adam_lr: float,
        gW_full_or_pad,
        head_works_list,
        mom_cd_frac: float = 0.0,
        batch_mult: float = 1.0,
        fball_scale: float = 1.0,
        emb_wd_mult: float = 1.0,
    ):
        self.t += 1
        stats = {}
        dev = self.dev
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"

        self._max_lr_seen = max(self._max_lr_seen, float(lr))
        lr_ratio = min(1.0, float(lr) / max(1e-12, self._max_lr_seen)) if self._max_lr_seen > 0.0 else 1.0
        row_eq_eff = self.head_row_eq_scale * lr_ratio

        eff_pow = max(0.25, float(batch_mult)) if self.horizon_b2 else 1.0
        b2_head_eff = self.b2 ** eff_pow
        b2_muon_eff = self.muon_b2 ** eff_pow
        self.cum_b1 *= self.b1
        self.cum_b2_head *= b2_head_eff
        self.cum_b2_muon *= b2_muon_eff

        cool_m = self.m_target - (self.m_target - 0.85) * max(0.0, min(1.0, float(mom_cd_frac)))
        w_t = min(1.0, float(self.t) / max(1.0, float(self.mom_warm_steps)))
        mom_val = (1.0 - w_t) * 0.85 + w_t * cool_m

        fball_f = max(0.05, float(fball_scale))
        self.cur_fball_scale = fball_f
        self._sched_cpu[0] = float(lr)
        self._sched_cpu[1] = float(mom_val)
        self._sched_cpu[2] = float(1.0 - b2_muon_eff)
        self._sched_cpu[3] = float(max(1e-8, 1.0 - self.cum_b2_muon))
        self._sched_cpu[4] = float(1.0 - b2_head_eff)
        self._sched_cpu[5] = float(max(1e-8, 1.0 - self.cum_b1))
        self._sched_cpu[6] = float(max(1e-8, 1.0 - self.cum_b2_head))
        self._sched_cpu[7] = float(adam_lr)
        self._sched_cpu[8] = fball_f
        self._sched_cpu[9] = max(1e-12, self._init_head_norm * fball_f)
        self._sched_gpu.copy_(self._sched_cpu, non_blocking=True)
        lr_t = self._sched_gpu[0]
        mom_t = self._sched_gpu[1]
        v_alpha_muon = self._sched_gpu[2]
        bc2_muon = self._sched_gpu[3]
        one_m_b2_h = self._sched_gpu[4]
        bc1_h = self._sched_gpu[5]
        bc2_h = self._sched_gpu[6]
        fball_t = self._sched_gpu[8]
        r_head_t = self._sched_gpu[9]

        adam_work = None
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                if p.grad is not None:
                    fv.copy_(p.grad)
                p.grad = fv
        if use_dist:
            adam_work = dist.all_reduce(self.adam_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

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
            row_eq_eff, self.head_r0_priv, self.head_priv_dim, self.head_valid_mask,
        )
        head_sc_work = dist.all_reduce(head_scalars, op=dist.ReduceOp.SUM, async_op=True) if use_dist else None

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

        ag_works = []
        ag_srcs = []
        if head_sc_work is not None:
            head_sc_work.wait()
        head_bf16_sh = _adamh_sh2_c(self.head_sh, u_head_sh, head_scalars, lr_t, r_head_t, self.act_dtype).contiguous()
        if use_dist:
            if is_gloo:
                dist.all_gather(list(self.head_act_pad.chunk(self.world, dim=0)), head_bf16_sh)
            else:
                ag_srcs.append(head_bf16_sh)
                ag_works.append(dist.all_gather_into_tensor(self.head_act_pad, head_bf16_sh, async_op=True))
        else:
            self.head_act_pad[:self.head_vocab].copy_(head_bf16_sh[:self.head_vocab])

        for key in self.groups:
            d_out, d_in = key
            fn = _muon_shard_c_col if d_out < d_in else _muon_shard_c_row
            newP_bf16_sh = fn(
                self.P_sh[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key], self.r0_sh[key],
                clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_t, self.key_act_dtype[key],
            ).contiguous()
            if use_dist:
                if is_gloo:
                    dist.all_gather(list(self.w_act_tot[key].chunk(self.world, dim=0)), newP_bf16_sh)
                else:
                    ag_srcs.append(newP_bf16_sh)
                    ag_works.append(dist.all_gather_into_tensor(self.w_act_tot[key], newP_bf16_sh, async_op=True))
            else:
                self.w_act_tot[key].copy_(newP_bf16_sh)

        if adam_work is not None:
            adam_work.wait()
        clip_norms = torch._foreach_norm(self._adam_clip_slices)
        for sl, n in zip(self._adam_clip_slices, clip_norms):
            sl.mul_(torch.clamp(self.mgn / n.clamp(min=1e-12), max=1.0))
        stats["gnorm_emb"] = clip_norms[0]
        stats["gnorm_adam"] = clip_norms[1] if len(clip_norms) > 1 else clip_norms[0]

        self.adam.param_groups[0]["weight_decay"] = self.emb_wd * max(0.0, float(emb_wd_mult))
        for grp in self.adam.param_groups:
            grp["lr"] = adam_lr * float(grp.get("lr_scale", 1.0))
            grp["betas"] = (self.b1, b2_head_eff)
        self.adam.step()

        if self.norm_wd > 0.0 and adam_lr > 0.0:
            shrink = min(0.05, float(adam_lr) * self.norm_wd * max(0.0, float(emb_wd_mult)))
            for p, p0 in zip(self._norm_1d_params, self._norm_1d_init):
                p.lerp_(p0, shrink)

        for wk in ag_works:
            wk.wait()
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)
        if self._param_copy_dsts:
            torch._foreach_copy_(self._param_copy_dsts, self._param_copy_srcs)
        if not use_dist:
            self.head.copy_(self.head_sh[:self.head_vocab])
        return stats


class ShardedSplitMuonH:
    """8x ZeRO-1 Zero-Padding PE-NorMuonH + Horizon-b2 + Sharded lm_head AdamH + PairSym-ScaleWD + Sphere SWA/PEMA."""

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
        emb_wd: float = 0.0,
        norm_wd: float = 0.0,
        head_row_eq: float = 0.0,
        head_surface_rows=None,
    ):
        self.model = model
        self.rank, self.world = rank, world
        self.m_target, self.b1, self.b2, self.eps, self.mgn = momentum, beta1, beta2, eps, max_grad_norm
        self.muon_b2 = float(muon_beta2)
        self.horizon_b2 = bool(horizon_b2)
        self.mom_warm_steps = int(mom_warm_steps)
        self.emb_wd = float(emb_wd)
        self.norm_wd = float(norm_wd)
        self.head_row_eq = float(head_row_eq)
        dev = model.embed.weight.device
        self.dev = dev
        self.act_dtype = (
            torch.bfloat16
            if (dev.type == "cuda" or os.environ.get("NANOTB_CPU_BF16_TEST") == "1")
            else torch.float32
        )

        L = len(model.layers)
        self.muon_params = []
        self._layer_base = []
        self._layer_has_mlp = []
        for blk in model.layers:
            self._layer_base.append(len(self.muon_params))
            self.muon_params.extend([
                blk.w_u.weight, blk.w_v.weight, blk.w_q.weight, blk.w_k.weight, blk.w_o.weight
            ])
            has_mlp = bool(getattr(blk, "mlp_dim", 0) > 0 and blk.w_gate is not None)
            self._layer_has_mlp.append(has_mlp)
            if has_mlp:
                self.muon_params.extend([blk.w_gate.weight, blk.w_up.weight, blk.w_down.weight])
        self._ve_base = len(self.muon_params)
        ve_lins = model.all_ve_linears() if hasattr(model, "all_ve_linears") else [blk.w_ve for blk in model.layers]
        for lin in ve_lins:
            self.muon_params.append(lin.weight)

        self.is_transposed = [False] * len(self.muon_params)
        for l_idx in range(L):
            b = self._layer_base[l_idx]
            wu_idx = b + 0
            wo_idx = b + 4
            if tuple(self.muon_params[wu_idx].shape) == (
                self.muon_params[wo_idx].shape[1],
                self.muon_params[wo_idx].shape[0],
            ):
                self.is_transposed[wu_idx] = True
            if self._layer_has_mlp[l_idx]:
                wg_idx, wup_idx, wd_idx = b + 5, b + 6, b + 7
                if tuple(self.muon_params[wg_idx].shape) == (
                    self.muon_params[wd_idx].shape[1],
                    self.muon_params[wd_idx].shape[0],
                ):
                    self.is_transposed[wg_idx] = True
                    self.is_transposed[wup_idx] = True

        self.groups = {}
        self.param_to_slot = {}
        for i, p in enumerate(self.muon_params):
            key = (p.shape[1], p.shape[0]) if self.is_transposed[i] else tuple(p.shape)
            pos = len(self.groups.setdefault(key, []))
            self.groups[key].append(i)
            self.param_to_slot[i] = (key, pos)

        for l_idx in range(L):
            b = self._layer_base[l_idx]
            kv, pv = self.param_to_slot[b + 1]
            kq, pq = self.param_to_slot[b + 2]
            kk, pk = self.param_to_slot[b + 3]
            assert kv == kq == kk and pq == pv + 1 and pk == pv + 2, "Expected contiguous (w_v, w_q, w_k)"

        self.n_ve = len(ve_lins)
        if self.n_ve > 0:
            kve0, pve0 = self.param_to_slot[self._ve_base]
            for j in range(self.n_ve):
                kj, pj = self.param_to_slot[self._ve_base + j]
                assert kj == kve0 and pj == pve0 + j, "Expected contiguous w_ve slots"
            self.ve_slot = (kve0, pve0, self.n_ve)
        else:
            self.ve_slot = None

        self.P_sh = {}
        self.r0_sh = {}
        self.buf_sh = {}
        self.v_bufs = {}
        self.valid_mask_sh = {}
        self.has_padding = {}
        self.w_act_tot = {}
        self.key_act_dtype = {}
        self.g_tot_buf = {}
        self.g_sh_buf = {}
        self.padded_idx = {}

        def _canon(orig_i):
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
            self.key_act_dtype[key] = self.act_dtype

            s0, s1 = (rank * per, (rank + 1) * per) if world > 1 else (0, cnt)
            self.P_sh[key] = torch.stack(
                [_canon(p_idx[k]).detach().float().clone() for k in range(s0, s1)]
            ).contiguous()
            self.r0_sh[key] = torch.linalg.matrix_norm(self.P_sh[key], keepdim=True).clamp(min=1e-10).contiguous()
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

        self.bf16_layer_views = [None] * L
        self.w_ve_all_leaf = None
        self.leaf_records = []
        self._g_dst_by_key = {key: [] for key in self.groups}
        self._uvqk_pack_dsts = []
        self._uvqk_pack_srcs = []
        self._build_persistent_leaf_views()

        self.head = model.lm_head.weight
        V, D = self.head.shape
        self.head_vocab = V
        self.head_per_rank = (V + world - 1) // world if world > 1 else V
        self.head_vocab_pad = self.head_per_rank * world if world > 1 else V
        self.head_r0 = rank * self.head_per_rank if world > 1 else 0
        self.head_r1 = min(V, self.head_r0 + self.head_per_rank)
        self.head_valid_rows = max(0, self.head_r1 - self.head_r0)
        self.head_has_pad = (self.head_vocab_pad != V)

        hsr = head_surface_rows if head_surface_rows is not None else getattr(model, "head_surface_rows", None)
        self.head_surface_rows = (
            hsr.to(device=dev, dtype=torch.long).contiguous()
            if (hsr is not None and hsr.numel() > 0)
            else None
        )
        self.head_act_pad = torch.zeros((self.head_vocab_pad, D), dtype=self.act_dtype, device=dev)
        self.head_act_pad[:V].copy_(self.head.detach().to(self.act_dtype))
        self.head_act = self.head_act_pad[:V]
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)

        self.head_sh = torch.zeros((self.head_per_rank, D), dtype=torch.float32, device=dev)
        if self.head_valid_rows > 0:
            self.head_sh[:self.head_valid_rows].copy_(self.head.detach()[self.head_r0:self.head_r1].float())
        self.head_priv_dim = (D // 2) if (self.head_surface_rows is not None) else D
        self.head_r0_priv = max(
            1e-8,
            float(self.head.detach()[:, :self.head_priv_dim].float().norm().item()) / math.sqrt(max(1, V)),
        )
        self.head_row_eq_scale = (
            self.head_row_eq * math.sqrt(float(max(1, self.head_priv_dim))) / self.head_r0_priv
            if self.head_row_eq > 0.0
            else 0.0
        )
        self.head_valid_mask = torch.zeros((self.head_per_rank, 1), dtype=torch.float32, device=dev)
        if self.head_valid_rows > 0:
            self.head_valid_mask[:self.head_valid_rows] = 1.0
        self.h_mu_sh = torch.zeros_like(self.head_sh)
        self.h_nu_sh = torch.zeros_like(self.head_sh)
        self.g_head_sh = torch.zeros_like(self.head_sh)
        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0

        self._init_muon_norms = [float(p.detach().float().norm().item()) for p in self.muon_params]
        self._init_head_norm = float(self.head.detach().float().norm().item())
        self.cur_fball_scale = 1.0
        self._max_lr_seen = 0.0

        pin_sched = (dev.type == "cuda")
        self._sched_cpu = torch.zeros(10, dtype=torch.float32, pin_memory=pin_sched)
        self._sched_gpu = torch.zeros(10, dtype=torch.float32, device=dev)

        self.emb = model.embed.weight
        fast_p, slow_p, base_1d = [], [], [model.emb_norm, model.norm]
        norm_1d = [model.emb_norm, model.norm]
        for blk in model.layers:
            fast_p.extend([blk.x0_scale, blk.ve_gate])
            if getattr(blk, "mlp_x0_scale", None) is not None:
                fast_p.append(blk.mlp_x0_scale)
            if blk.ss_gain is not None:
                fast_p.append(blk.ss_gain)
            if blk.rec_lin is not None:
                fast_p.extend([blk.rec_lin, blk.rec_log])
            if getattr(blk, "k_ro_bias", None) is not None:
                fast_p.append(blk.k_ro_bias)
            if getattr(blk, "holo_logit", None) is not None:
                fast_p.extend([blk.holo_logit, blk.atom_q, blk.atom_k])
            if blk.s_iso is not None:
                fast_p.append(blk.s_iso)
            slow_p.append(blk.resid_scale)
            if getattr(blk, "mlp_resid_scale", None) is not None:
                slow_p.append(blk.mlp_resid_scale)
            if blk.skip_scale is not None:
                slow_p.append(blk.skip_scale)
            base_1d.extend([
                blk.diag_beta, blk.q_norm, blk.k_norm, blk.input_layernorm, blk.post_gau_layernorm
            ])
            norm_1d.extend([blk.q_norm, blk.k_norm, blk.input_layernorm, blk.post_gau_layernorm])
            if getattr(blk, "mlp_layernorm", None) is not None:
                base_1d.extend([blk.mlp_layernorm, blk.post_mlp_layernorm])
                norm_1d.extend([blk.mlp_layernorm, blk.post_mlp_layernorm])
            if getattr(blk, "holo_scale_q", None) is not None:
                base_1d.extend([blk.holo_scale_q, blk.holo_scale_k])
            if blk.k_sink is not None:
                base_1d.append(blk.k_sink)
            if blk.w_ctw0 is not None:
                base_1d.extend([blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1])

        for vp in getattr(model, "extra_visits", ()):
            fast_p.append(vp.x0_scale)
            if getattr(vp, "mlp_x0_scale", None) is not None:
                fast_p.append(vp.mlp_x0_scale)
            slow_p.append(vp.resid_scale)
            if getattr(vp, "mlp_resid_scale", None) is not None:
                slow_p.append(vp.mlp_resid_scale)
            if vp.skip_scale is not None:
                slow_p.append(vp.skip_scale)
            base_1d.extend([vp.input_layernorm, vp.post_gau_layernorm])
            norm_1d.extend([vp.input_layernorm, vp.post_gau_layernorm])
            if vp.mlp_layernorm is not None:
                base_1d.extend([vp.mlp_layernorm, vp.post_mlp_layernorm])
                norm_1d.extend([vp.mlp_layernorm, vp.post_mlp_layernorm])

        self._norm_1d_params = norm_1d
        self._norm_1d_init = [p.detach().clone() for p in norm_1d]

        self.oned = fast_p + slow_p + base_1d
        self._adam_groups_spec = [
            {"params": [self.emb], "lr": 0.0, "lr_scale": 1.0, "weight_decay": self.emb_wd},
            {"params": base_1d, "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.0},
            {"params": fast_p, "lr": 0.0, "lr_scale": 3.0, "weight_decay": 0.0},
            {"params": slow_p, "lr": 0.0, "lr_scale": 0.25, "weight_decay": 0.0},
        ]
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
        self._adam_clip_slices = [self.adam_flat_buf[:emb_n], self.adam_flat_buf[emb_n:]]

        n_all = sum(p.numel() for p in model.parameters())
        assert sum(p.numel() for p in self.muon_params + [self.head] + self.adam_params) == n_all, (
            "Parameter accounting mismatch in ShardedSplitMuonH!"
        )
        self._init_adam()
        self.clear_swa()

    def _init_adam(self):
        self.adam = torch.optim.AdamW(
            [dict(g) for g in self._adam_groups_spec],
            betas=(self.b1, self.b2),
            eps=1e-8,
            weight_decay=0.0,
            fused=torch.cuda.is_available(),
        )

    def _build_persistent_leaf_views(self):
        self.leaf_records.clear()
        self._uvqk_pack_dsts.clear()
        self._uvqk_pack_srcs.clear()
        for key in self.groups:
            self._g_dst_by_key[key].clear()
        L = len(self.model.layers)
        for l_idx in range(L):
            b = self._layer_base[l_idx]
            wu_idx = b + 0
            ku, pu = self.param_to_slot[wu_idx]
            kv, pv = self.param_to_slot[b + 1]
            ko, po = self.param_to_slot[b + 4]
            is_u_tr = self.is_transposed[wu_idx]
            d_u_out = ku[1] if is_u_tr else ku[0]
            d_u_in = ku[0] if is_u_tr else ku[1]
            d_kv_out, d_kv_in = kv
            assert d_u_in == d_kv_in

            w_uvqk_leaf = torch.empty(
                (d_u_out + 3 * d_kv_out, d_u_in), dtype=self.act_dtype, device=self.dev, requires_grad=True
            )
            w_u_src = self.w_act_tot[ku][pu].t() if is_u_tr else self.w_act_tot[ku][pu]
            w_vqk_src = self.w_act_tot[kv][pv:pv + 3].view(3 * d_kv_out, d_kv_in)
            self._uvqk_pack_dsts.append(w_uvqk_leaf.data[:d_u_out])
            self._uvqk_pack_srcs.append(w_u_src)
            self._uvqk_pack_dsts.append(w_uvqk_leaf.data[d_u_out:])
            self._uvqk_pack_srcs.append(w_vqk_src)

            wo_leaf = self.w_act_tot[ko][po].detach().requires_grad_(True)

            self.leaf_records.append((ku, pu, 1, w_uvqk_leaf))
            self.leaf_records.append((ko, po, 1, wo_leaf))
            self._g_dst_by_key[ku].append((self.g_tot_buf[ku][pu], w_uvqk_leaf, 0, d_u_out, is_u_tr))
            self._g_dst_by_key[kv].append(
                (self.g_tot_buf[kv][pv:pv + 3].view(3 * d_kv_out, d_kv_in), w_uvqk_leaf, d_u_out, d_u_out + 3 * d_kv_out, False)
            )
            self._g_dst_by_key[ko].append((self.g_tot_buf[ko][po], wo_leaf, None, None, False))

            if self._layer_has_mlp[l_idx]:
                wg_idx, wup_idx, wd_idx = b + 5, b + 6, b + 7
                kg, pg = self.param_to_slot[wg_idx]
                kup, pup = self.param_to_slot[wup_idx]
                kd, pd = self.param_to_slot[wd_idx]
                is_g_tr = self.is_transposed[wg_idx]
                is_up_tr = self.is_transposed[wup_idx]
                d_ff = kg[1] if is_g_tr else kg[0]
                d_m_in = kg[0] if is_g_tr else kg[1]
                w_gu_leaf = torch.empty(
                    (2 * d_ff, d_m_in), dtype=self.act_dtype, device=self.dev, requires_grad=True
                )
                w_g_src = self.w_act_tot[kg][pg].t() if is_g_tr else self.w_act_tot[kg][pg]
                w_up_src = self.w_act_tot[kup][pup].t() if is_up_tr else self.w_act_tot[kup][pup]
                self._uvqk_pack_dsts.append(w_gu_leaf.data[:d_ff])
                self._uvqk_pack_srcs.append(w_g_src)
                self._uvqk_pack_dsts.append(w_gu_leaf.data[d_ff:])
                self._uvqk_pack_srcs.append(w_up_src)
                w_down_leaf = self.w_act_tot[kd][pd].detach().requires_grad_(True)
                self.leaf_records.append((kg, pg, 1, w_gu_leaf))
                self.leaf_records.append((kd, pd, 1, w_down_leaf))
                self._g_dst_by_key[kg].append((self.g_tot_buf[kg][pg], w_gu_leaf, 0, d_ff, is_g_tr))
                self._g_dst_by_key[kup].append((self.g_tot_buf[kup][pup], w_gu_leaf, d_ff, 2 * d_ff, is_up_tr))
                self._g_dst_by_key[kd].append((self.g_tot_buf[kd][pd], w_down_leaf, None, None, False))
                self.bf16_layer_views[l_idx] = (w_uvqk_leaf, wo_leaf, w_gu_leaf, w_down_leaf)
            else:
                self.bf16_layer_views[l_idx] = (w_uvqk_leaf, wo_leaf, None, None)

        if self.ve_slot is not None:
            kve, pve, n_ve = self.ve_slot
            d_kv_out, d_kv_in = kve
            self.w_ve_all_leaf = (
                self.w_act_tot[kve][pve:pve + n_ve]
                .view(n_ve * d_kv_out, d_kv_in)
                .detach()
                .requires_grad_(True)
            )
            self.leaf_records.append((kve, pve, n_ve, self.w_ve_all_leaf))
            self._g_dst_by_key[kve].append(
                (self.g_tot_buf[kve][pve:pve + n_ve].view(n_ve * d_kv_out, d_kv_in), self.w_ve_all_leaf, None, None, False)
            )
        else:
            self.w_ve_all_leaf = None
        self._refresh_uvqk_leaves()

    @torch.no_grad()
    def _refresh_uvqk_leaves(self):
        if self._uvqk_pack_dsts:
            torch._foreach_copy_(self._uvqk_pack_dsts, self._uvqk_pack_srcs)

    @torch.no_grad()
    def warmup_compiled_helpers(self):
        one = torch.ones((), dtype=torch.float32, device=self.dev)
        zero = torch.zeros((), dtype=torch.float32, device=self.dev)
        mom = torch.tensor(0.90, dtype=torch.float32, device=self.dev)
        va = torch.tensor(0.05, dtype=torch.float32, device=self.dev)
        omb2 = torch.tensor(1.0 - self.b2, dtype=torch.float32, device=self.dev)
        r_head_t = torch.tensor(max(1e-12, self._init_head_norm), dtype=torch.float32, device=self.dev)
        for key in self.groups:
            d_out, d_in = key
            fn = _muon_shard_c_col if d_out < d_in else _muon_shard_c_row
            p_tmp = self.P_sh[key].clone()
            g_tmp = torch.zeros_like(self.g_sh_buf[key])
            b_tmp = torch.zeros_like(self.buf_sh[key])
            v_tmp = torch.zeros_like(self.v_bufs[key])
            _ = fn(p_tmp, g_tmp, b_tmp, v_tmp, self.r0_sh[key], one, mom, zero, va, one, one, self.key_act_dtype[key])
        h_tmp = self.head_sh.clone()
        gh_tmp = torch.zeros_like(self.g_head_sh)
        hm_tmp = torch.zeros_like(self.h_mu_sh)
        hn_tmp = torch.zeros_like(self.h_nu_sh)
        u_tmp, sc_tmp = _adamh_sh1_c(
            h_tmp, gh_tmp, hm_tmp, hn_tmp,
            one, self.b1, omb2, one, one, self.eps,
            self.head_row_eq_scale, self.head_r0_priv, self.head_priv_dim, self.head_valid_mask,
        )
        _ = _adamh_sh2_c(h_tmp, u_tmp, sc_tmp, zero, r_head_t, self.act_dtype)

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
            self.r0_sh[key].copy_(torch.linalg.matrix_norm(self.P_sh[key], keepdim=True).clamp(min=1e-10))
            for k, m_i in enumerate(p_idx):
                src = self.muon_params[m_i].t() if self.is_transposed[m_i] else self.muon_params[m_i]
                self.w_act_tot[key][k].copy_(src.to(self.act_dtype))
            self.buf_sh[key].zero_()
            self.v_bufs[key].zero_()
        self._refresh_uvqk_leaves()
        hsr = getattr(self.model, "head_surface_rows", None)
        if hsr is not None and hsr.numel() > 0:
            self.head_surface_rows = hsr.to(device=self.dev, dtype=torch.long).contiguous()
        self.head_act_pad.zero_()
        self.head_act_pad[:self.head_vocab].copy_(self.head.detach().to(self.act_dtype))
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)
        self.head_sh.zero_()
        if self.head_valid_rows > 0:
            self.head_sh[:self.head_valid_rows].copy_(self.head.detach()[self.head_r0:self.head_r1].float())
        self.head_priv_dim = (self.head.shape[1] // 2) if (self.head_surface_rows is not None) else self.head.shape[1]
        self.head_r0_priv = max(
            1e-8,
            float(self.head.detach()[:, :self.head_priv_dim].float().norm().item()) / math.sqrt(max(1, self.head_vocab)),
        )
        self.head_row_eq_scale = (
            self.head_row_eq * math.sqrt(float(max(1, self.head_priv_dim))) / self.head_r0_priv
            if self.head_row_eq > 0.0
            else 0.0
        )
        self.h_mu_sh.zero_()
        self.h_nu_sh.zero_()
        self.g_head_sh.zero_()
        self._init_muon_norms = [float(p.detach().float().norm().item()) for p in self.muon_params]
        self._init_head_norm = float(self.head.detach().float().norm().item())
        self._norm_1d_init = [p.detach().clone() for p in self._norm_1d_params]
        self.cur_fball_scale = 1.0
        self._max_lr_seen = 0.0
        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0
        self._init_adam()
        self.clear_swa()

    @torch.no_grad()
    def zero_grads(self):
        for _, _, _, v_leaf in self.leaf_records:
            v_leaf.grad = None
        if self.dev.type != "cuda":
            for p in self.muon_params:
                p.grad = None
        self.adam_flat_buf.zero_()
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                p.grad = fv

    @torch.no_grad()
    def sync_fp32_to_model(self):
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
        self.head_act_pad.zero_()
        self.head_act_pad[:V].copy_(self.head.detach().to(self.act_dtype))
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)
        self.model._ws_dirty = True
        return row_nu

    @torch.no_grad()
    def update_swa(self):
        if self.swa_n == 0 or self.swa_P_sh is None:
            self.swa_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.swa_head_sh = self.head_sh.detach().clone()
            self.swa_adam = [p.detach().float().clone() for p in self.adam_params]
            self.swa_fball_acc = float(self.cur_fball_scale)
            self.swa_n = 1
            return
        self.swa_n += 1
        alpha = 1.0 / float(self.swa_n)
        self.swa_fball_acc += alpha * (float(self.cur_fball_scale) - self.swa_fball_acc)
        for k, acc in self.swa_P_sh.items():
            acc.lerp_(self.P_sh[k], alpha)
        self.swa_head_sh.lerp_(self.head_sh, alpha)
        for i, p in enumerate(self.adam_params):
            self.swa_adam[i].lerp_(p.detach().float(), alpha)

    swa_update = update_swa

    @torch.no_grad()
    def update_pema(self, u_prog: float, gamma: float = 1.94):
        u = max(1e-4, float(u_prog))
        if self.pema_n == 0 or self.pema_P_sh is None:
            self.pema_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.pema_head_sh = self.head_sh.detach().clone()
            self.pema_adam = [p.detach().float().clone() for p in self.adam_params]
            self.pema_fball_acc = float(self.cur_fball_scale)
            self.pema_last_u = u
            self.pema_n = 1
            return
        u_eff = max(self.pema_last_u + 1e-6, u)
        beta = (self.pema_last_u / u_eff) ** (float(gamma) + 1.0)
        alpha = max(0.0, min(1.0, 1.0 - beta))
        self.pema_n += 1
        self.pema_last_u = u_eff
        self.pema_fball_acc += alpha * (float(self.cur_fball_scale) - self.pema_fball_acc)
        for k, acc in self.pema_P_sh.items():
            acc.lerp_(self.P_sh[k], alpha)
        self.pema_head_sh.lerp_(self.head_sh, alpha)
        for i, p in enumerate(self.adam_params):
            self.pema_adam[i].lerp_(p.detach().float(), alpha)

    @torch.no_grad()
    def _sync_avg_shards_to_model(
        self, P_sh_dict, head_sh_t, adam_list, f_avg: float, reproject_sphere: bool = True, sphere_alpha: float = -1.0
    ):
        if P_sh_dict is None:
            return False
        if self._final_adam_backup is None:
            self._final_adam_backup = [p.detach().clone() for p in self.adam_params]
        alpha = float(sphere_alpha) if float(sphere_alpha) >= 0.0 else (1.0 if reproject_sphere else 0.0)
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"
        for key, idx in self.groups.items():
            cnt = len(idx)
            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                _all_gather_rows(full_fp32, P_sh_dict[key], self.world, is_gloo)
                src = full_fp32[:cnt]
            else:
                src = P_sh_dict[key][:cnt]
            for pos_in_grp, orig_i in enumerate(idx):
                mat = src[pos_in_grp].t() if self.is_transposed[orig_i] else src[pos_in_grp]
                if alpha > 0.0:
                    r0 = self._init_muon_norms[orig_i] * f_avg
                    if r0 > 0.0:
                        scale = r0 / mat.norm().clamp(min=1e-12)
                        mat = mat * (1.0 + alpha * (scale - 1.0))
                self.muon_params[orig_i].copy_(mat)
        V, D = self.head_vocab, self.head.shape[1]
        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            _all_gather_rows(full_head, head_sh_t, self.world, is_gloo)
            h_mat = full_head[:V]
        else:
            h_mat = head_sh_t[:V]
        if alpha > 0.0 and self._init_head_norm > 0.0:
            r_h = self._init_head_norm * f_avg
            scale_h = r_h / h_mat.norm().clamp(min=1e-12)
            h_mat = h_mat * (1.0 + alpha * (scale_h - 1.0))
        self.head.copy_(h_mat)
        self.head_act_pad.zero_()
        self.head_act_pad[:V].copy_(self.head.detach().to(self.act_dtype))
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)
        for p, acc in zip(self.adam_params, adam_list):
            p.copy_(acc.to(p.dtype))
        self.model._ws_dirty = True
        return True

    @torch.no_grad()
    def sync_swa_to_model(self, reproject_sphere: bool = True, sphere_alpha: float = -1.0):
        if self.swa_n <= 0 or self.swa_P_sh is None:
            return False
        return self._sync_avg_shards_to_model(
            self.swa_P_sh, self.swa_head_sh, self.swa_adam, float(self.swa_fball_acc),
            reproject_sphere=reproject_sphere, sphere_alpha=sphere_alpha,
        )

    @torch.no_grad()
    def sync_pema_to_model(self, reproject_sphere: bool = False, sphere_alpha: float = 0.0):
        if self.pema_n <= 0 or self.pema_P_sh is None:
            return False
        return self._sync_avg_shards_to_model(
            self.pema_P_sh, self.pema_head_sh, self.pema_adam, float(self.pema_fball_acc),
            reproject_sphere=reproject_sphere, sphere_alpha=sphere_alpha,
        )

    @torch.no_grad()
    def restore_final_to_model(self):
        if self._final_adam_backup is None:
            return self.sync_fp32_to_model()
        for p, bak in zip(self.adam_params, self._final_adam_backup):
            p.copy_(bak)
        return self.sync_fp32_to_model()

    @torch.no_grad()
    def clear_swa(self):
        self.swa_n = 0
        self.swa_fball_acc = 1.0
        self.swa_P_sh = None
        self.swa_head_sh = None
        self.swa_adam = None
        self.pema_n = 0
        self.pema_last_u = 0.0
        self.pema_fball_acc = 1.0
        self.pema_P_sh = None
        self.pema_head_sh = None
        self.pema_adam = None
        self._final_adam_backup = None

    @torch.no_grad()
    def step(
        self,
        lr: float,
        adam_lr: float,
        gW_full_or_pad,
        head_works_list,
        mom_cd_frac: float = 0.0,
        batch_mult: float = 1.0,
        fball_scale: float = 1.0,
        emb_wd_mult: float = 1.0,
    ):
        self.t += 1
        stats = {}
        dev = self.dev
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"

        self._max_lr_seen = max(self._max_lr_seen, float(lr))
        lr_ratio = min(1.0, float(lr) / max(1e-12, self._max_lr_seen)) if self._max_lr_seen > 0.0 else 1.0
        row_eq_eff = self.head_row_eq_scale * lr_ratio

        eff_pow = max(0.25, float(batch_mult)) if self.horizon_b2 else 1.0
        b2_head_eff = self.b2 ** eff_pow
        b2_muon_eff = self.muon_b2 ** eff_pow
        self.cum_b1 *= self.b1
        self.cum_b2_head *= b2_head_eff
        self.cum_b2_muon *= b2_muon_eff

        cool_m = self.m_target - (self.m_target - 0.85) * max(0.0, min(1.0, float(mom_cd_frac)))
        w_t = min(1.0, float(self.t) / max(1.0, float(self.mom_warm_steps)))
        mom_val = (1.0 - w_t) * 0.85 + w_t * cool_m

        fball_f = max(0.05, float(fball_scale))
        self.cur_fball_scale = fball_f
        self._sched_cpu[0] = float(lr)
        self._sched_cpu[1] = float(mom_val)
        self._sched_cpu[2] = float(1.0 - b2_muon_eff)
        self._sched_cpu[3] = float(max(1e-8, 1.0 - self.cum_b2_muon))
        self._sched_cpu[4] = float(1.0 - b2_head_eff)
        self._sched_cpu[5] = float(max(1e-8, 1.0 - self.cum_b1))
        self._sched_cpu[6] = float(max(1e-8, 1.0 - self.cum_b2_head))
        self._sched_cpu[7] = float(adam_lr)
        self._sched_cpu[8] = fball_f
        self._sched_cpu[9] = max(1e-12, self._init_head_norm * fball_f)
        self._sched_gpu.copy_(self._sched_cpu, non_blocking=True)
        lr_t = self._sched_gpu[0]
        mom_t = self._sched_gpu[1]
        v_alpha_muon = self._sched_gpu[2]
        bc2_muon = self._sched_gpu[3]
        one_m_b2_h = self._sched_gpu[4]
        bc1_h = self._sched_gpu[5]
        bc2_h = self._sched_gpu[6]
        fball_t = self._sched_gpu[8]
        r_head_t = self._sched_gpu[9]

        adam_work = None
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                if p.grad is not None:
                    fv.copy_(p.grad)
                p.grad = fv
        if use_dist:
            adam_work = dist.all_reduce(self.adam_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        used_direct_leaf = bool(self.leaf_records and self.leaf_records[0][3].grad is not None)
        if used_direct_leaf:
            for key, pairs in self._g_dst_by_key.items():
                if self.has_padding[key]:
                    self.g_tot_buf[key].zero_()
                dsts, srcs = [], []
                for dst_v, leaf_v, r0, r1, is_tr in pairs:
                    if leaf_v.grad is not None:
                        g = leaf_v.grad
                        if r0 is not None:
                            g = g[r0:r1]
                        if is_tr:
                            g = g.t()
                        dsts.append(dst_v)
                        srcs.append(g)
                    elif not self.has_padding[key]:
                        dst_v.zero_()
                if dsts:
                    torch._foreach_copy_(dsts, srcs)
        else:
            for key, idx in self.groups.items():
                self.g_tot_buf[key].zero_()
                for pos, oi in enumerate(idx):
                    pg = self.muon_params[oi].grad
                    if pg is not None:
                        self.g_tot_buf[key][pos].copy_(pg.t() if self.is_transposed[oi] else pg)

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
            row_eq_eff, self.head_r0_priv, self.head_priv_dim, self.head_valid_mask,
        )
        head_sc_work = dist.all_reduce(head_scalars, op=dist.ReduceOp.SUM, async_op=True) if use_dist else None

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

        ag_works = []
        ag_srcs = []
        if head_sc_work is not None:
            head_sc_work.wait()
        head_bf16_sh = _adamh_sh2_c(self.head_sh, u_head_sh, head_scalars, lr_t, r_head_t, self.act_dtype).contiguous()
        if use_dist:
            if is_gloo:
                dist.all_gather(list(self.head_act_pad.chunk(self.world, dim=0)), head_bf16_sh)
            else:
                ag_srcs.append(head_bf16_sh)
                ag_works.append(dist.all_gather_into_tensor(self.head_act_pad, head_bf16_sh, async_op=True))
        else:
            self.head_act_pad[:self.head_vocab].copy_(head_bf16_sh[:self.head_vocab])

        for key in self.groups:
            d_out, d_in = key
            fn = _muon_shard_c_col if d_out < d_in else _muon_shard_c_row
            newP_bf16_sh = fn(
                self.P_sh[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key], self.r0_sh[key],
                clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_t, self.key_act_dtype[key],
            ).contiguous()
            if use_dist:
                if is_gloo:
                    dist.all_gather(list(self.w_act_tot[key].chunk(self.world, dim=0)), newP_bf16_sh)
                else:
                    ag_srcs.append(newP_bf16_sh)
                    ag_works.append(dist.all_gather_into_tensor(self.w_act_tot[key], newP_bf16_sh, async_op=True))
            else:
                self.w_act_tot[key].copy_(newP_bf16_sh)

        if adam_work is not None:
            adam_work.wait()
        clip_norms = torch._foreach_norm(self._adam_clip_slices)
        for sl, n in zip(self._adam_clip_slices, clip_norms):
            sl.mul_(torch.clamp(self.mgn / n.clamp(min=1e-12), max=1.0))
        stats["gnorm_emb"] = clip_norms[0]
        stats["gnorm_adam"] = clip_norms[1]

        self.adam.param_groups[0]["weight_decay"] = self.emb_wd * max(0.0, float(emb_wd_mult))
        for grp in self.adam.param_groups:
            grp["lr"] = adam_lr * float(grp.get("lr_scale", 1.0))
            grp["betas"] = (self.b1, b2_head_eff)
        self.adam.step()

        if self.norm_wd > 0.0 and adam_lr > 0.0:
            shrink = min(0.05, float(adam_lr) * self.norm_wd * max(0.0, float(emb_wd_mult)))
            for p, p0 in zip(self._norm_1d_params, self._norm_1d_init):
                p.lerp_(p0, shrink)

        for wk in ag_works:
            wk.wait()
        self._refresh_uvqk_leaves()
        if not used_direct_leaf:
            for key, idx in self.groups.items():
                for pos, oi in enumerate(idx):
                    w = self.w_act_tot[key][pos]
                    self.muon_params[oi].copy_(w.t() if self.is_transposed[oi] else w)
            self.head.copy_(self.head_act[:self.head_vocab])
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)
        return stats


def make_sharded_optimizer(model, **kwargs):
    arch = str(getattr(model, "c", {}).get("arch", "inkling2"))
    if arch in ("inkling2", "inkling_2_mini"):
        return ShardedInklingMuonH(model, **kwargs)
    for k in ("head_bias_lr_scale", "head_bias_wd", "canon_d_lr_scale"):
        kwargs.pop(k, None)
    return ShardedSplitMuonH(model, **kwargs)
