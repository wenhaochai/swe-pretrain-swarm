"""8x ZeRO-1 Hopper SM90 Optimizer Engine (`ShardedInklingMuonH`) for Unlooped 24L Inkling 2 + FA3-CarrierRelLag.

Combines:
  1. Canonical `(min(r, c), max(r, c))` ZeRO-1 True-Axis PolarExpress-NorMuonH across all non-zero-initialized
     2D linear trunk weights (`wq, wk, wv, wo, wg_wu, wd, w_rel`, plus optional `ve_projs`), while routing
     zero-initialized / low-rank 2D & 1D fast adapters (`k_carrier`, `rel_to_q`, `smear_*`, `ve_gate_*`, `lex_alpha`)
     to a dedicated `lr_scale=3.0, weight_decay=0.0` fused Adam group (`fast_p`) so `norm_preserving` never traps
     zero-initialized 2D adapters at `||P||_F = 0`.
  2. 8x ZeRO-1 Sharded `lm_head` Global-Frobenius `RowEq-AdamH` (`head_row_eq`) + `DualSurface` (`fold_surface_rows_`),
     overlapped with Muon `reduce_scatter` + flat Adam `all_reduce`.
  3. Zero-Copy Flat `adam_flat_buf` + 2-Slice `(emb_params, other_adam)` Global Norm Clip + Fused `Adam`/`AdamW`.
  4. Online ZeRO-1 `Sphere-SWA` & Continuous-Time EDM2 `Sphere-PEMA` (`swa_update`, `pema_update`,
     `sync_swa_to_model`, `restore_live_model`, `swa_free`).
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

_FAST_ADAPTER_KEYS = (
    "k_carrier", "rel_to_q", "smear_", "ve_gate_", "lex_alpha",
    "hydra_ms_gates", "mlp_x0_gate", "canon_d_", "holo_gate", "q_sconv",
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
    """Fused sharded RowEq-AdamH part 1: updates local `(mu, nu)`, applies optional RowEq radial restoring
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


class ShardedInklingMuonH:
    """8x ZeRO-1 Canonical-Bucket PE-NorMuonH + Sharded `lm_head` AdamH + Fast-Adapter Adam + Sphere-SWA/PEMA."""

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
        head_row_eq: float = 0.0,
        fast_lr_scale: float = 3.0,
        head_bias_wd: float = 0.02,
        head_bias_lr_scale: float = 1.0,
        muon_hydra_proj: bool = True,
    ):
        self.model = model
        self.rank, self.world = int(rank), int(world)
        self.m_target = float(momentum)
        self.b1, self.b2, self.eps, self.mgn = float(beta1), float(beta2), float(eps), float(max_grad_norm)
        self.muon_b2 = float(muon_beta2)
        self.horizon_b2 = bool(horizon_b2)
        self.mom_warm_steps = int(mom_warm_steps)
        self.emb_wd = float(emb_wd)
        self.head_row_eq = float(head_row_eq)
        self.fast_lr_scale = float(fast_lr_scale)
        self.head_bias_wd = float(head_bias_wd)
        self.head_bias_lr_scale = float(head_bias_lr_scale)
        dev = model.embed.weight.device
        self.dev = dev
        self.act_dtype = (
            torch.bfloat16
            if (dev.type == "cuda" or os.environ.get("NANOTB_CPU_BF16_TEST") == "1")
            else torch.float32
        )

        # Collect token-lookup embedding tables so Muon never orthogonalizes vocab tables
        self.emb_tables = [model.embed.weight]
        for m in model.modules():
            if isinstance(m, torch.nn.Embedding) and m.weight is not model.embed.weight:
                self.emb_tables.append(m.weight)
        emb_id_set = {id(p) for p in self.emb_tables}
        head_id = id(model.lm_head.weight)

        # Identify zero-init / small fast-adapter parameters so `norm_preserving` never freezes `||P||_F = 0`
        fast_id_set = set()
        for name, p in model.named_parameters():
            if any(k in name for k in _FAST_ADAPTER_KEYS):
                fast_id_set.add(id(p))

        # Collect all non-zero-initialized 2D linear/projection matrices (`wq, wk, wv, wo, wg_wu, wd, w_rel, ve_projs`)
        self.muon_params = []
        seen_muon = set()
        for blk in model.layers:
            for _, p in blk.named_parameters():
                pid = id(p)
                if (
                    p.ndim == 2
                    and pid not in emb_id_set
                    and pid != head_id
                    and pid not in fast_id_set
                    and pid not in seen_muon
                    and float(p.detach().float().norm().item()) > 0.0
                ):
                    self.muon_params.append(p)
                    seen_muon.add(pid)
        for name, p in model.named_parameters():
            pid = id(p)
            is_excluded_hydra = (
                (name.startswith("hydra_mem.tables.") or name.startswith("hydra_ms_w."))
                if muon_hydra_proj
                else name.startswith("hydra_")
            )
            if (
                p.ndim == 2
                and not is_excluded_hydra
                and pid not in emb_id_set
                and pid != head_id
                and pid not in fast_id_set
                and pid not in seen_muon
                and float(p.detach().float().norm().item()) > 0.0
            ):
                self.muon_params.append(p)
                seen_muon.add(pid)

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
        self.bucket_dtype = {}
        self.g_tot_buf = {}
        self.g_sh_buf = {}
        self.padded_idx = {}
        self._param_copy_dsts = []
        self._param_copy_srcs = []
        self._param_copy_fp32 = ([], [])
        self._param_copy_act = ([], [])

        def _canon(orig_i: int) -> torch.Tensor:
            p = self.muon_params[orig_i]
            return p.t() if self.is_transposed[orig_i] else p

        for key, idx in self.groups.items():
            d_out, d_in = key
            b_dt = torch.float32 if d_out <= 16 else self.act_dtype
            self.bucket_dtype[key] = b_dt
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
                [_canon(p_idx[k]).detach().to(b_dt) for k in range(tot)]
            ).contiguous()
            self.w_act_tot[key] = w_tot
            self.g_tot_buf[key] = torch.zeros((tot, d_out, d_in), dtype=torch.float32, device=dev)
            self.g_sh_buf[key] = torch.zeros((per, d_out, d_in), dtype=torch.float32, device=dev)

            for pos, oi in enumerate(idx):
                dst_p = self.muon_params[oi].data
                src_p = w_tot[pos].t() if self.is_transposed[oi] else w_tot[pos]
                self._param_copy_dsts.append(dst_p)
                self._param_copy_srcs.append(src_p)
                if b_dt == torch.float32:
                    self._param_copy_fp32[0].append(dst_p)
                    self._param_copy_fp32[1].append(src_p)
                else:
                    self._param_copy_act[0].append(dst_p)
                    self._param_copy_act[1].append(src_p)

        # 8x ZeRO-1 Sharded `lm_head` Global-Frobenius RowEq-AdamH + DualSurface
        self.head = model.lm_head.weight
        V, D = self.head.shape
        self.head_vocab = V
        self.head_per_rank = (V + world - 1) // world if world > 1 else V
        self.head_vocab_pad = self.head_per_rank * world if world > 1 else V
        self.head_r0 = rank * self.head_per_rank if world > 1 else 0
        self.head_r1 = min(V, self.head_r0 + self.head_per_rank)
        self.head_valid_rows = max(0, self.head_r1 - self.head_r0)
        self.head_has_pad = (self.head_vocab_pad != V)

        self.head_act_pad = torch.zeros((self.head_vocab_pad, D), dtype=self.act_dtype, device=dev)
        self.head_act_pad[:V].copy_(self.head.detach().to(self.act_dtype))
        self.head_act = self.head_act_pad[:V]
        self.head_surface_rows = getattr(model, "head_surface_rows", None)
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)
        self.head_valid_mask = torch.zeros((self.head_per_rank, 1), dtype=torch.float32, device=dev)
        if self.head_valid_rows > 0:
            self.head_valid_mask[:self.head_valid_rows] = 1.0
        self._recompute_head_row_eq()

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
        self._sched_cpu = torch.zeros(8, dtype=torch.float32, pin_memory=pin_sched)
        self._sched_gpu = torch.zeros(8, dtype=torch.float32, device=dev)

        # Embed tables + base non-Muon parameters + fast-adapter parameters (`lr_scale=fast_lr_scale`) + optional `b_delta`
        self.emb = model.embed.weight
        b_delta_param = getattr(model, "b_delta", None)
        b_delta_id = id(b_delta_param) if isinstance(b_delta_param, torch.nn.Parameter) else None
        self.head_bias_params = [b_delta_param] if b_delta_id is not None else []
        self.base_non_2d = []
        self.fast_p = []
        for p in model.parameters():
            pid = id(p)
            if pid in seen_muon or pid == head_id or pid in emb_id_set or pid == b_delta_id:
                continue
            if pid in fast_id_set:
                self.fast_p.append(p)
            else:
                self.base_non_2d.append(p)
        self.non_2d = self.base_non_2d + self.fast_p

        self._adam_groups_spec = []
        if self.emb_wd > 0.0:
            self._adam_groups_spec.append(
                {"params": list(self.emb_tables), "lr": 0.0, "lr_scale": 1.0, "weight_decay": self.emb_wd}
            )
            if self.base_non_2d:
                self._adam_groups_spec.append(
                    {"params": list(self.base_non_2d), "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.0}
                )
        else:
            self._adam_groups_spec.append(
                {"params": list(self.emb_tables) + list(self.base_non_2d), "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.0}
            )
        if self.fast_p:
            self._adam_groups_spec.append(
                {"params": list(self.fast_p), "lr": 0.0, "lr_scale": self.fast_lr_scale, "weight_decay": 0.0}
            )
        if self.head_bias_params:
            self._adam_groups_spec.append(
                {
                    "params": list(self.head_bias_params),
                    "lr": 0.0,
                    "lr_scale": self.head_bias_lr_scale,
                    "weight_decay": self.head_bias_wd,
                }
            )

        self.adam_params = list(self.emb_tables) + self.non_2d + self.head_bias_params
        self.adam_flat_numel = sum(p.numel() for p in self.adam_params)
        self.adam_flat_buf = torch.zeros(self.adam_flat_numel, dtype=torch.float32, device=dev)
        self._adam_flat_views = []
        off = 0
        for p in self.adam_params:
            n = p.numel()
            fv = self.adam_flat_buf[off : off + n].view_as(p)
            self._adam_flat_views.append(fv)
            p.grad = fv
            off += n
        emb_tot_n = sum(p.numel() for p in self.emb_tables)
        non2d_tot_n = sum(p.numel() for p in self.non_2d)
        self._adam_clip_slices = [self.adam_flat_buf[:emb_tot_n]]
        if non2d_tot_n > 0:
            self._adam_clip_slices.append(self.adam_flat_buf[emb_tot_n : emb_tot_n + non2d_tot_n])
        if self.head_bias_params:
            self._adam_clip_slices.append(self.adam_flat_buf[emb_tot_n + non2d_tot_n :])
        self._emb_surf_tmp = None

        n_all = sum(p.numel() for p in model.parameters())
        assert sum(p.numel() for p in self.muon_params + [self.head] + self.adam_params) == n_all, (
            "Parameter accounting mismatch in ShardedInklingMuonH!"
        )
        self.swa_count = 0
        self._swa_P_sh = None
        self._swa_head_sh = None
        self._swa_adam = None
        self.pema_count = 0
        self._pema_last_t = 0.0
        self._pema_P_sh = None
        self._pema_head_sh = None
        self._pema_adam = None
        self._init_adam()

    def _recompute_head_row_eq(self):
        V, D = self.head.shape
        self.head_surface_rows = getattr(self.model, "head_surface_rows", None)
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

    def _init_adam(self):
        use_adamw = (self.emb_wd > 0.0) or (bool(self.head_bias_params) and self.head_bias_wd > 0.0)
        opt_cls = torch.optim.AdamW if use_adamw else torch.optim.Adam
        self.adam = opt_cls(
            [dict(g) for g in self._adam_groups_spec],
            betas=(self.b1, self.b2),
            eps=1e-8,
            weight_decay=0.0,
            fused=torch.cuda.is_available() and (self.dev.type == "cuda"),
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
            _ = fn(p_tmp, g_tmp, b_tmp, v_tmp, one, mom, zero, va, one, self.bucket_dtype[key])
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
                self.w_act_tot[key][k].copy_(src.to(self.bucket_dtype[key]))
            self.buf_sh[key].zero_()
            self.v_bufs[key].zero_()
        self._recompute_head_row_eq()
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
        self.pema_count = 0
        self._pema_last_t = 0.0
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
    def sync_act_to_model(self):
        """Copies gathered live weights into `model` parameters using dtype-homogeneous `multi_tensor_apply` batches."""
        if self._param_copy_fp32[0]:
            torch._foreach_copy_(self._param_copy_fp32[0], self._param_copy_fp32[1])
        if self._param_copy_act[0]:
            torch._foreach_copy_(self._param_copy_act[0], self._param_copy_act[1])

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
                if is_gloo:
                    dist.all_gather(list(full_fp32.chunk(self.world, dim=0)), self.P_sh[key])
                else:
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
            if is_gloo:
                dist.all_gather(list(full_head.chunk(self.world, dim=0)), self.head_sh)
            else:
                dist.all_gather_into_tensor(full_head, self.head_sh)
            self.head.copy_(full_head[:V])
        else:
            self.head.copy_(self.head_sh[:V])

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
    def pema_update(self, t_frac: float, gamma: float = 6.94):
        """Continuous-time EDM2 Power-EMA (`Karras et al. 2024`, `gamma=6.94`) on ZeRO-1 FP32 shards (`0` comm)."""
        t_cur = max(1e-5, float(t_frac))
        if self.pema_count == 0 or self._pema_P_sh is None:
            self._pema_P_sh = {k: v.detach().float().clone() for k, v in self.P_sh.items()}
            self._pema_head_sh = self.head_sh.detach().float().clone()
            self._pema_adam = [p.detach().float().clone() for p in self.adam_params]
            self.pema_count = 1
            self._pema_last_t = t_cur
            return
        t_prev = min(float(self._pema_last_t), t_cur)
        beta = (t_prev / t_cur) ** (float(gamma) + 1.0)
        w = max(0.0, min(1.0, 1.0 - beta))
        self.pema_count += 1
        self._pema_last_t = t_cur
        if w <= 0.0:
            return
        torch._foreach_lerp_(
            [self._pema_P_sh[k] for k in self.groups] + [self._pema_head_sh],
            [self.P_sh[k] for k in self.groups] + [self.head_sh],
            w,
        )
        for acc, p in zip(self._pema_adam, self.adam_params):
            acc.lerp_(p.detach().float(), w)

    @torch.no_grad()
    def sync_swa_to_model(
        self, alpha: float = 1.0, live_adam_backup=None, sphere_reproject: bool = True, source: str = "swa"
    ):
        """Projects `(1 - alpha) * W_live + alpha * W_avg` onto live sphere radii for sphere-constrained matrices."""
        if source == "pema":
            cnt_ok = self.pema_count > 0 and self._pema_P_sh is not None
            src_P, src_h, src_adam = self._pema_P_sh, self._pema_head_sh, self._pema_adam
        else:
            cnt_ok = self.swa_count > 0 and self._swa_P_sh is not None
            src_P, src_h, src_adam = self._swa_P_sh, self._swa_head_sh, self._swa_adam
        if not cnt_ok:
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
            avg_sh = src_P[key].float()
            blend_sh = avg_sh if a >= 1.0 else torch.lerp(live_sh, avg_sh, a)
            if sphere_reproject:
                r_live = live_sh.norm(dim=(-2, -1), keepdim=True)
                r_blend = blend_sh.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
                proj_sh = (blend_sh * (r_live / r_blend)).contiguous()
            else:
                proj_sh = blend_sh.contiguous()
            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                if is_gloo:
                    dist.all_gather(list(full_fp32.chunk(self.world, dim=0)), proj_sh)
                else:
                    dist.all_gather_into_tensor(full_fp32, proj_sh)
                src = full_fp32[:cnt]
            else:
                src = proj_sh[:cnt]
            for pos_in_grp, orig_i in enumerate(idx):
                mat = src[pos_in_grp].t() if self.is_transposed[orig_i] else src[pos_in_grp]
                self.muon_params[orig_i].copy_(mat)

        V, D = self.head_vocab, self.head.shape[1]
        blend_head_sh = (
            src_h.float()
            if a >= 1.0
            else torch.lerp(self.head_sh.float(), src_h.float(), a)
        ).contiguous()
        if use_dist:
            full_live_h = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            live_h_c = self.head_sh.float().contiguous()
            if is_gloo:
                dist.all_gather(list(full_live_h.chunk(self.world, dim=0)), live_h_c)
            else:
                dist.all_gather_into_tensor(full_live_h, live_h_c)
            r_head_live = full_live_h[:V].norm()
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            if is_gloo:
                dist.all_gather(list(full_head.chunk(self.world, dim=0)), blend_head_sh)
            else:
                dist.all_gather_into_tensor(full_head, blend_head_sh)
            avg_head = full_head[:V]
        else:
            r_head_live = self.head_sh[:V].float().norm()
            avg_head = blend_head_sh[:V]
        if sphere_reproject:
            r_head_avg = avg_head.norm().clamp_min(1e-12)
            self.head.copy_(avg_head * (r_head_live / r_head_avg))
        else:
            self.head.copy_(avg_head)

        # Unconstrained Adam parameters (`embed` + norms + fast adapters) use exact Euclidean iterate averaging
        for p, bak, avg_p in zip(self.adam_params, live_adam_backup, src_adam):
            bak_f = bak.float()
            bl_p = avg_p.float() if a >= 1.0 else torch.lerp(bak_f, avg_p.float(), a)
            p.copy_(bl_p.to(p.dtype))
        return live_adam_backup

    @torch.no_grad()
    def restore_live_model(self, live_adam_backup):
        """Restores live final-iterate Muon, `lm_head`, and Adam weights onto `model`."""
        if live_adam_backup is not None:
            for p, bak in zip(self.adam_params, live_adam_backup):
                p.copy_(bak.to(p.dtype))
        self.sync_fp32_to_model()

    @torch.no_grad()
    def swa_free(self):
        """Releases sharded FP32 SWA & Power-EMA buffers once selection completes."""
        self._swa_P_sh = None
        self._swa_head_sh = None
        self._swa_adam = None
        self._pema_P_sh = None
        self._pema_head_sh = None
        self._pema_adam = None

    @torch.no_grad()
    def step(
        self,
        lr: float,
        adam_lr: float,
        gW_full_or_pad,
        head_works_list,
        mom_cd_frac: float = 0.0,
        batch_mult: float = 1.0,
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
                self.g_sh_buf[key].copy_(self.g_tot_buf[key][s0 : s0 + per])
            else:
                self.g_sh_buf[key].copy_(self.g_tot_buf[key])

        # 4. Overlap Window #1: Run 8x-sharded L2-resident `lm_head` RowEq-AdamH while Muon RS + Adam AR fly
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

        # 6. Finish `lm_head` RowEq-AdamH Part 2 + launch async BF16 `all_gather_into_tensor` into `head_act_pad`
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

        # 7. Compiled PolarExpress True-Axis NorMuonH across canonical shape buckets + async BF16/FP32 `all_gather`
        for key in self.groups:
            d_out, d_in = key
            fn = _muon_shard_c_col if d_out < d_in else _muon_shard_c_row
            newP_bf16_sh = fn(
                self.P_sh[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key],
                clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, self.bucket_dtype[key],
            ).contiguous()
            if use_dist:
                if is_gloo:
                    dist.all_gather(list(self.w_act_tot[key].chunk(self.world, dim=0)), newP_bf16_sh)
                else:
                    ag_srcs.append(newP_bf16_sh)
                    ag_works.append(dist.all_gather_into_tensor(self.w_act_tot[key], newP_bf16_sh, async_op=True))
            else:
                self.w_act_tot[key].copy_(newP_bf16_sh)

        # 8. Overlap Window #2: 2-slice clip + fused Adam/AdamW (`lr_scale=3.0` on fast adapters)
        if adam_work is not None:
            adam_work.wait()
        clip_norms = torch._foreach_norm(self._adam_clip_slices)
        for sl, n in zip(self._adam_clip_slices, clip_norms):
            sl.mul_(torch.clamp(self.mgn / n.clamp(min=1e-12), max=1.0))
        stats["gnorm_emb"] = clip_norms[0]
        stats["gnorm_adam"] = clip_norms[1]

        for grp in self.adam.param_groups:
            grp["lr"] = adam_lr * float(grp.get("lr_scale", 1.0))
            grp["betas"] = (self.b1, b2_head_eff)
        self.adam.step()

        for wk in ag_works:
            wk.wait()
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)
        self.sync_act_to_model()
        return stats
