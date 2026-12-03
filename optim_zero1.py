"""8x ZeRO-1 Hopper SM90 Optimizer Engine for Pure-Static `Inkling 2 Mini` (`sr-36/exp09`).

Combines:
  1. Zero-Padding 4-Bucket Canonical ZeRO-1 True-Axis PE-NorMuonH (`24L x 1-pass D=1024`:
     `72 x (1024,1024)`, `72 x (256,1024)`, `56 x (16,1024)`, `72 x (1024,3072)` -> `0.0%` padding on 8 GPUs!)
     with exact FP32 `reduce_scatter_tensor`, Horizon-Invariant `beta2_eff = beta2 ** batch_mult`, and FBall `r_mult`.
  2. 8x ZeRO-1 Sharded `lm_head` Global-Frobenius RowEq-AdamH (`[4096, 1024]`/rank) + Bilateral `DualSurface`
     (`LEX.fold_surface_rows_` after every `all_gather_into_tensor`), overlapped with Muon RS + Flat Adam AR.
  3. Zero-Copy Flat `adam_flat_buf` + 2-Slice Exact `(emb, oned)` Clip + Fused Adam (`AdamW` on `embed` with `emb_wd`,
     plus `QuietAdam` `lr_scale = 2.0 / loop_gate_rank` on `MessageGate.{forget,message}_gate_proj` when `loop_num_passes > 1`).
  4. Zero-communication ZeRO-1 shard-local FP32 post-extra averaging:
     - `swa` (late-cooldown window, live-sphere retraction)
     - `swa2` (tight final-cooldown window, completely independent `swa2_adam` buffer)
     - `pema` (EDM2 continuous-time Power-EMA across multiple gammas, live-sphere retraction).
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


def norm_preserving(P: torch.Tensor, U: torch.Tensor, lr: torch.Tensor, r_mult: torch.Tensor) -> torch.Tensor:
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * (pn * r_mult)


def _muon_shard_step_row(
    P_sh, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, r_mult, act_dtype: torch.dtype
):
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-1, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = norm_preserving(P_sh, O_eq, lr, r_mult)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _muon_shard_step_col(
    P_sh, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, r_mult, act_dtype: torch.dtype
):
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-2, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = norm_preserving(P_sh, O_eq, lr, r_mult)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _adamh_sharded_part1(
    W_sh, g_sh, mu_sh, nu_sh, clip_coef, b1: float, one_m_b2_t, bc1, bc2, eps: float,
    row_eq_scale: float = 0.0, r0_priv: float = 1.0, s_eq: int = 0, valid_mask=None,
):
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
    """8x ZeRO-1 Canonical-Bucket PE-NorMuonH + Sharded `lm_head` RowEq-AdamH + Flat Adam for `Inkling2Mini`."""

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
        head_bias_lr_scale: float = 0.35,
        hydra_wd: float = 0.15,
        hydra_lr_scale: float = 1.0,
        hydra_proj_lr_scale: float = 1.0,
        canon_d_lr_scale: float = 3.0,
    ):
        self.model = model
        self.rank, self.world = int(rank), int(world)
        self.m_target = float(momentum)
        self.b1, self.b2, self.eps, self.mgn = float(beta1), float(beta2), float(eps), float(max_grad_norm)
        self.head_row_eq = max(0.0, float(head_row_eq))
        self.head_bias_lr_scale = max(0.0, float(head_bias_lr_scale))
        self.hydra_wd = max(0.0, float(hydra_wd))
        self.hydra_lr_scale = max(0.0, float(hydra_lr_scale))
        self.hydra_proj_lr_scale = max(0.0, float(hydra_proj_lr_scale))
        self.canon_d_lr_scale = max(0.0, float(canon_d_lr_scale))
        self.muon_b2 = float(muon_beta2)
        self.horizon_b2 = bool(horizon_b2)
        self.mom_warm_steps = int(mom_warm_steps)
        self.emb_wd = float(emb_wd)
        dev = model.embed.weight.device
        self.dev = dev
        self.act_dtype = (
            torch.bfloat16
            if (dev.type == "cuda" or os.environ.get("NANOTB_CPU_BF16_TEST") == "1")
            else torch.float32
        )

        # NextTransformer Hydra hashed n-gram tables (AdamW with dedicated WD=0.15) & zero-init proj (AdamW, NEVER MuonH)
        hydra_mod = getattr(model, "hydra_ngram", None)
        self._hydra_tbl_params = list(hydra_mod.tables.parameters()) if hydra_mod is not None else []
        self._hydra_proj_params = [hydra_mod.proj.weight] if hydra_mod is not None else []
        hydra_tbl_ids = {id(p) for p in self._hydra_tbl_params}
        hydra_proj_ids = {id(p) for p in self._hydra_proj_params}
        hydra_all_ids = hydra_tbl_ids | hydra_proj_ids

        self.emb_tables = [model.embed.weight]
        for m in model.modules():
            if (
                isinstance(m, torch.nn.Embedding)
                and m.weight is not model.embed.weight
                and id(m.weight) not in hydra_tbl_ids
            ):
                self.emb_tables.append(m.weight)
        emb_id_set = {id(p) for p in self.emb_tables}
        head_id = id(model.lm_head.weight)

        # Route QuietAdam MessageGate output projections (`forget_gate_proj`, `message_gate_proj`) to unconstrained Adam
        # when `loop_num_passes > 1` so zero-init cross-pass gates are never frozen/blown up by sphere-retracting MuonH.
        quiet_msg_params = []
        quiet_msg_ids = set()
        quiet_msg_lr_scale = 2.0 / float(max(1, int(model.c.get("loop_gate_rank", 32))))
        if bool(model.c.get("quiet_msg_gate", True)):
            for blk in model.layers:
                if getattr(blk, "is_loop_layer", False):
                    for mg in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate):
                        for p in (mg.forget_gate_proj.weight, mg.message_gate_proj.weight):
                            if id(p) not in quiet_msg_ids:
                                quiet_msg_params.append(p)
                                quiet_msg_ids.add(id(p))

        # Collect all remaining 2D trunk weight matrices for canonical zero-padding ZeRO-1 PE-NorMuonH
        self.muon_params = []
        seen_muon = set()
        for blk in model.layers:
            for _, p in blk.named_parameters():
                if (
                    p.ndim == 2
                    and min(p.shape) >= 8
                    and not getattr(p, "_force_adam", False)
                    and id(p) not in emb_id_set
                    and id(p) != head_id
                    and id(p) not in quiet_msg_ids
                    and id(p) not in hydra_all_ids
                    and id(p) not in seen_muon
                ):
                    self.muon_params.append(p)
                    seen_muon.add(id(p))
        for _, p in model.named_parameters():
            if (
                p.ndim == 2
                and min(p.shape) >= 8
                and not getattr(p, "_force_adam", False)
                and id(p) not in emb_id_set
                and id(p) != head_id
                and id(p) not in quiet_msg_ids
                and id(p) not in hydra_all_ids
                and id(p) not in seen_muon
            ):
                self.muon_params.append(p)
                seen_muon.add(id(p))

        # Canonical wide orientation `(min(r, c), max(r, c))` so `(d_in, d_out)` and `(d_out, d_in)` fuse into one bucket!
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
        self.bucket_act_dtype = {}
        self.g_tot_buf = {}
        self.g_sh_buf = {}
        self.padded_idx = {}
        self._param_copy_groups = {}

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

            # Exact FP32 ZeRO-1 all-gather & writeback for skinny `min(d_out, d_in) <= 16` buckets
            # (`rel_proj.weight`, `sink_proj.weight`, `*_sconv_proj.weight`) to prevent BF16 quantization drift.
            b_dt = torch.float32 if min(d_out, d_in) <= 16 else self.act_dtype
            self.bucket_act_dtype[key] = b_dt
            w_tot = torch.stack(
                [_canon(p_idx[k]).detach().to(b_dt) for k in range(tot)]
            ).contiguous()
            self.w_act_tot[key] = w_tot
            self.g_tot_buf[key] = torch.zeros((tot, d_out, d_in), dtype=torch.float32, device=dev)
            self.g_sh_buf[key] = torch.zeros((per, d_out, d_in), dtype=torch.float32, device=dev)

            for pos, oi in enumerate(idx):
                dst_t = self.muon_params[oi].data
                src_t = w_tot[pos].t() if self.is_transposed[oi] else w_tot[pos]
                dt_pair = (dst_t.dtype, src_t.dtype)
                grp_pair = self._param_copy_groups.setdefault(dt_pair, ([], []))
                grp_pair[0].append(dst_t)
                grp_pair[1].append(src_t)

        # 8x ZeRO-1 Sharded `lm_head` Global-Frobenius RowEq-AdamH + Bilateral DualSurface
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
        if self.head_surface_rows is not None and self.head_surface_rows.numel() > 0:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)
        else:
            self.head_surface_rows = None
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

        # Single 36-byte non-blocking H2D schedule buffer:
        # [lr, mom, v_alpha_muon, bc2_muon, one_m_b2_head, bc1_h, bc2_h, adam_lr, r_mult]
        pin_sched = (dev.type == "cuda")
        self._sched_cpu = torch.zeros(9, dtype=torch.float32, pin_memory=pin_sched)
        self._sched_gpu = torch.zeros(9, dtype=torch.float32, device=dev)

        # Embed tables + all remaining non-Muon parameters (1D norms/scales, sconv taps, AttnRes queries, QuietAdam gates, head_bias)
        self.emb = model.embed.weight
        hb_param = getattr(model, "head_bias", None)
        hb_params = [hb_param] if isinstance(hb_param, torch.nn.Parameter) else []
        hb_id_set = {id(p) for p in hb_params}
        x0_gate_params = [
            blk.x0_mlp_gate for blk in getattr(model, "layers", [])
            if getattr(blk, "x0_mlp_gate", None) is not None
        ]
        if getattr(model, "holo_gate", None) is not None:
            x0_gate_params.append(model.holo_gate)
        x0_gate_id_set = {id(p) for p in x0_gate_params}
        canon_d_params = [
            blk.mlp_gu_sconv for blk in getattr(model, "layers", [])
            if getattr(blk, "mlp_gu_sconv", None) is not None
        ]
        canon_d_id_set = {id(p) for p in canon_d_params}
        self.non_2d = [
            p for p in model.parameters()
            if id(p) not in seen_muon
            and id(p) != head_id
            and id(p) not in emb_id_set
            and id(p) not in quiet_msg_ids
            and id(p) not in hb_id_set
            and id(p) not in x0_gate_id_set
            and id(p) not in canon_d_id_set
            and id(p) not in hydra_all_ids
        ]
        self._adam_groups_spec = [
            {"params": list(self.emb_tables), "lr": 0.0, "lr_scale": 1.0, "weight_decay": self.emb_wd},
            {"params": self.non_2d, "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.0},
        ]
        if self._hydra_proj_params:
            self._adam_groups_spec.append(
                {"params": list(self._hydra_proj_params), "lr": 0.0, "lr_scale": self.hydra_proj_lr_scale, "weight_decay": 0.0}
            )
        if x0_gate_params:
            self._adam_groups_spec.append(
                {"params": x0_gate_params, "lr": 0.0, "lr_scale": 3.0, "weight_decay": 0.0}
            )
        if canon_d_params:
            self._adam_groups_spec.append(
                {"params": canon_d_params, "lr": 0.0, "lr_scale": self.canon_d_lr_scale, "weight_decay": 0.0}
            )
        if quiet_msg_params:
            self._adam_groups_spec.append(
                {"params": quiet_msg_params, "lr": 0.0, "lr_scale": quiet_msg_lr_scale, "weight_decay": 0.0}
            )
        if self._hydra_tbl_params:
            self._adam_groups_spec.append(
                {"params": list(self._hydra_tbl_params), "lr": 0.0, "lr_scale": self.hydra_lr_scale, "weight_decay": self.hydra_wd}
            )
        if hb_params:
            self._adam_groups_spec.append(
                {"params": hb_params, "lr": 0.0, "lr_scale": self.head_bias_lr_scale, "weight_decay": 0.0}
            )

        self.adam_params = (
            list(self.emb_tables)
            + self.non_2d
            + list(self._hydra_proj_params)
            + x0_gate_params
            + canon_d_params
            + quiet_msg_params
            + list(self._hydra_tbl_params)
            + hb_params
        )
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
        emb_tot_n = sum(p.numel() for p in self.emb_tables)
        mid_tot_n = sum(p.numel() for p in (self.non_2d + list(self._hydra_proj_params) + x0_gate_params + canon_d_params + quiet_msg_params))
        htbl_tot_n = sum(p.numel() for p in self._hydra_tbl_params)
        hb_tot_n = sum(p.numel() for p in hb_params)
        self._adam_clip_slices = []
        c_off = 0
        for seg_n in (emb_tot_n, mid_tot_n, htbl_tot_n, hb_tot_n):
            if seg_n > 0:
                self._adam_clip_slices.append(self.adam_flat_buf[c_off:c_off + seg_n])
                c_off += seg_n
        self.head_bias_grad_buf = hb_params[0].grad if hb_params else None

        n_all = sum(p.numel() for p in model.parameters())
        assert sum(p.numel() for p in self.muon_params + [self.head] + self.adam_params) == n_all, (
            "Parameter accounting mismatch in ShardedInklingMuonH!"
        )
        self._init_adam()
        self.swa_n = 0
        self.swa_P_sh = None
        self.swa_R_sh = None
        self.swa_head_sh = None
        self.swa_head_r2_sh = None
        self.swa_adam = None
        self.swa2_n = 0
        self.swa2_P_sh = None
        self.swa2_R_sh = None
        self.swa2_head_sh = None
        self.swa2_head_r2_sh = None
        self.swa2_adam = None
        self.pema_states = {}
        self._final_adam_backup = None

    def _recompute_head_row_eq(self):
        V, D = self.head_vocab, self.head.shape[1]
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
        use_adamw = (self.emb_wd > 0.0) or (self.hydra_wd > 0.0 and bool(self._hydra_tbl_params))
        opt_cls = torch.optim.AdamW if use_adamw else torch.optim.Adam
        self.adam = opt_cls(
            [dict(g) for g in self._adam_groups_spec],
            betas=(self.b1, self.b2),
            eps=1e-8,
            weight_decay=0.0,
            fused=torch.cuda.is_available(),
        )

    def bucket_summary(self) -> str:
        parts = []
        for k, idx in self.groups.items():
            cnt = len(idx)
            tot = len(self.padded_idx[k])
            pad = tot - cnt
            parts.append(f"{k[0]}x{k[1]}:{cnt}(pad={pad})")
        return ", ".join(parts)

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
            _ = fn(p_tmp, g_tmp, b_tmp, v_tmp, one, mom, zero, va, one, one, self.bucket_act_dtype[key])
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
                self.w_act_tot[key][k].copy_(src.to(self.bucket_act_dtype[key]))
            self.buf_sh[key].zero_()
            self.v_bufs[key].zero_()
        self.head_act_pad.zero_()
        self.head_act_pad[:self.head_vocab].copy_(self.head.detach().to(self.act_dtype))
        self.head_surface_rows = getattr(self.model, "head_surface_rows", None)
        if self.head_surface_rows is not None and self.head_surface_rows.numel() > 0:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)
        else:
            self.head_surface_rows = None
        self._recompute_head_row_eq()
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
            nu_row_sh = self.h_nu_sh.mean(dim=-1).contiguous()
            full_nu = torch.empty((self.head_vocab_pad,), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_nu, nu_row_sh)
            row_nu = full_nu[:V].clone()
        else:
            self.head.copy_(self.head_sh[:V])
            row_nu = self.h_nu_sh[:V].mean(dim=-1).clone()
        self.model._ws_dirty = True
        return row_nu

    @torch.no_grad()
    def update_swa(self):
        head_r2 = float(self.head_sh[:self.head_valid_rows].double().pow(2).sum().item()) if self.head_valid_rows > 0 else 0.0
        if self.swa_n == 0 or self.swa_P_sh is None:
            self.swa_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.swa_R_sh = {
                k: v.detach().flatten(1).norm(dim=1, keepdim=True).clone()
                for k, v in self.P_sh.items()
            }
            self.swa_head_sh = self.head_sh.detach().clone()
            self.swa_head_r2_sh = head_r2
            self.swa_adam = [p.detach().float().clone() for p in self.adam_params]
            self.swa_n = 1
            return
        self.swa_n += 1
        alpha = 1.0 / float(self.swa_n)
        for k, acc in self.swa_P_sh.items():
            acc.lerp_(self.P_sh[k], alpha)
            self.swa_R_sh[k].lerp_(self.P_sh[k].detach().flatten(1).norm(dim=1, keepdim=True), alpha)
        self.swa_head_sh.lerp_(self.head_sh, alpha)
        self.swa_head_r2_sh = (1.0 - alpha) * float(self.swa_head_r2_sh) + alpha * head_r2
        for acc, p in zip(self.swa_adam, self.adam_params):
            acc.lerp_(p.detach().float(), alpha)

    @torch.no_grad()
    def _sync_avg_to_model(self, avg_P_sh, avg_head_sh, avg_adam, sphere_project: bool, blend_final: float):
        if self._final_adam_backup is None:
            self._final_adam_backup = [p.detach().clone() for p in self.adam_params]
        bf = max(0.0, min(1.0, float(blend_final)))
        use_dist = dist.is_initialized() and self.world > 1
        for key, idx in self.groups.items():
            cnt = len(idx)
            loc = avg_P_sh[key] if bf == 0.0 else avg_P_sh[key].mul(1.0 - bf).add(self.P_sh[key], alpha=bf)
            if sphere_project:
                if bf == 0.0:
                    loc = loc.clone()
                # Retract onto LIVE final Frobenius sphere radius (preserves FBall contraction!)
                r_tgt = self.P_sh[key].detach().flatten(1).norm(dim=1, keepdim=True)
                r_cur = loc.flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-12)
                loc.mul_((r_tgt / r_cur).view(-1, 1, 1))
            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(full_fp32, loc.contiguous())
                src = full_fp32[:cnt]
            else:
                src = loc[:cnt]
            for pos_in_grp, orig_i in enumerate(idx):
                mat = src[pos_in_grp].t() if self.is_transposed[orig_i] else src[pos_in_grp]
                self.muon_params[orig_i].copy_(mat)

        V, D = self.head_vocab, self.head.shape[1]
        loc_h = avg_head_sh if bf == 0.0 else avg_head_sh.mul(1.0 - bf).add(self.head_sh, alpha=bf)
        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_head, loc_h.contiguous())
            head_v = full_head[:V]
        else:
            head_v = loc_h[:V].clone()
        if sphere_project:
            fin_r2 = float(self.head_sh[:self.head_valid_rows].double().pow(2).sum().item()) if self.head_valid_rows > 0 else 0.0
            r2_vec = torch.tensor([fin_r2], dtype=torch.float64, device=self.dev)
            if use_dist:
                dist.all_reduce(r2_vec, op=dist.ReduceOp.SUM)
            r_tgt_h = math.sqrt(max(1e-24, float(r2_vec[0].item())))
            r_cur_h = max(1e-12, float(head_v.double().norm().item()))
            head_v.mul_(r_tgt_h / r_cur_h)
        self.head.copy_(head_v)

        for idx_p, (p, acc, bak) in enumerate(zip(self.adam_params, avg_adam, self._final_adam_backup)):
            cand = acc if bf == 0.0 else acc.mul(1.0 - bf).add(bak.float(), alpha=bf)
            if sphere_project and idx_p == 0 and p.ndim == 2:
                r_tgt_e = max(1e-12, float(bak.double().norm().item()))
                r_cur_e = max(1e-12, float(cand.double().norm().item()))
                cand = cand * (r_tgt_e / r_cur_e)
            p.copy_(cand.to(p.dtype))
        self.model._ws_dirty = True
        return True

    @torch.no_grad()
    def sync_swa_to_model(self, sphere_project: bool = False, blend_final: float = 0.0):
        if self.swa_n <= 0 or self.swa_P_sh is None:
            return False
        return self._sync_avg_to_model(self.swa_P_sh, self.swa_head_sh, self.swa_adam, sphere_project, blend_final)

    @torch.no_grad()
    def update_swa2(self):
        head_r2 = float(self.head_sh[:self.head_valid_rows].double().pow(2).sum().item()) if self.head_valid_rows > 0 else 0.0
        if self.swa2_n == 0 or self.swa2_P_sh is None:
            self.swa2_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.swa2_R_sh = {
                k: v.detach().flatten(1).norm(dim=1, keepdim=True).clone()
                for k, v in self.P_sh.items()
            }
            self.swa2_head_sh = self.head_sh.detach().clone()
            self.swa2_head_r2_sh = head_r2
            self.swa2_adam = [p.detach().float().clone() for p in self.adam_params]
            self.swa2_n = 1
            return
        self.swa2_n += 1
        alpha = 1.0 / float(self.swa2_n)
        for k, acc in self.swa2_P_sh.items():
            acc.lerp_(self.P_sh[k], alpha)
            self.swa2_R_sh[k].lerp_(self.P_sh[k].detach().flatten(1).norm(dim=1, keepdim=True), alpha)
        self.swa2_head_sh.lerp_(self.head_sh, alpha)
        self.swa2_head_r2_sh = (1.0 - alpha) * float(self.swa2_head_r2_sh) + alpha * head_r2
        for acc, p in zip(self.swa2_adam, self.adam_params):
            acc.lerp_(p.detach().float(), alpha)

    @torch.no_grad()
    def sync_swa2_to_model(self, sphere_project: bool = False, blend_final: float = 0.0):
        if self.swa2_n <= 0 or self.swa2_P_sh is None:
            return False
        return self._sync_avg_to_model(self.swa2_P_sh, self.swa2_head_sh, self.swa2_adam, sphere_project, blend_final)

    @torch.no_grad()
    def update_pema(self, t_frac: float, gammas=(3.5, 6.94)):
        t_cur = max(1e-4, float(t_frac))
        head_r2 = float(self.head_sh[:self.head_valid_rows].double().pow(2).sum().item()) if self.head_valid_rows > 0 else 0.0
        cur_R = {k: v.detach().flatten(1).norm(dim=1, keepdim=True) for k, v in self.P_sh.items()}
        for g in gammas:
            g_f = float(g)
            st = self.pema_states.get(g_f)
            if st is None:
                self.pema_states[g_f] = {
                    "n": 1,
                    "t_first": t_cur,
                    "t_origin": None,
                    "last_t": t_cur,
                    "P_sh": {k: v.detach().clone() for k, v in self.P_sh.items()},
                    "R_sh": {k: r.clone() for k, r in cur_R.items()},
                    "head_sh": self.head_sh.detach().clone(),
                    "head_r2_sh": head_r2,
                    "adam": [p.detach().float().clone() for p in self.adam_params],
                }
                continue
            prev_t = float(st["last_t"])
            if t_cur <= prev_t:
                beta = (float(st["n"]) / float(st["n"] + 1)) ** (g_f + 1.0)
            else:
                if st["t_origin"] is None:
                    dt = max(1e-5, t_cur - float(st["t_first"]))
                    st["t_origin"] = float(st["t_first"]) - dt
                t0 = float(st["t_origin"])
                prev_s = max(1e-6, prev_t - t0)
                cur_s = max(prev_s, t_cur - t0)
                beta = (prev_s / cur_s) ** (g_f + 1.0)
            w_new = max(0.0, min(1.0, 1.0 - beta))
            for k, acc in st["P_sh"].items():
                acc.lerp_(self.P_sh[k], w_new)
                st["R_sh"][k].lerp_(cur_R[k], w_new)
            st["head_sh"].lerp_(self.head_sh, w_new)
            st["head_r2_sh"] = (1.0 - w_new) * float(st["head_r2_sh"]) + w_new * head_r2
            for acc, p in zip(st["adam"], self.adam_params):
                acc.lerp_(p.detach().float(), w_new)
            st["n"] += 1
            st["last_t"] = max(prev_t, t_cur)

    @torch.no_grad()
    def sync_pema_to_model(self, gamma: float, sphere_project: bool = False, blend_final: float = 0.0):
        st = self.pema_states.get(float(gamma))
        if st is None or st["n"] <= 0:
            return False
        return self._sync_avg_to_model(st["P_sh"], st["head_sh"], st["adam"], sphere_project, blend_final)

    @torch.no_grad()
    def restore_final_to_model(self):
        if self._final_adam_backup is not None:
            for p, bak in zip(self.adam_params, self._final_adam_backup):
                p.copy_(bak)
        return self.sync_fp32_to_model()

    @torch.no_grad()
    def clear_swa(self):
        self.swa_n = 0
        self.swa_P_sh = None
        self.swa_R_sh = None
        self.swa_head_sh = None
        self.swa_head_r2_sh = None
        self.swa_adam = None
        self.swa2_n = 0
        self.swa2_P_sh = None
        self.swa2_R_sh = None
        self.swa2_head_sh = None
        self.swa2_head_r2_sh = None
        self.swa2_adam = None
        self.pema_states.clear()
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
        b2_override: float = 0.0,
        r_mult: float = 1.0,
        wd_emb_scale: float = 1.0,
    ):
        self.t += 1
        stats = {}
        dev = self.dev
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"

        eff_pow = max(0.25, float(batch_mult)) if self.horizon_b2 else 1.0
        b2_cur = float(b2_override) if (b2_override is not None and float(b2_override) > 0.0) else self.b2
        b2_head_eff = b2_cur ** eff_pow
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
        self._sched_cpu[8] = float(r_mult)
        self._sched_gpu.copy_(self._sched_cpu, non_blocking=True)
        lr_t = self._sched_gpu[0]
        mom_t = self._sched_gpu[1]
        v_alpha_muon = self._sched_gpu[2]
        bc2_muon = self._sched_gpu[3]
        one_m_b2_h = self._sched_gpu[4]
        bc1_h = self._sched_gpu[5]
        bc2_h = self._sched_gpu[6]
        r_mult_t = self._sched_gpu[8]

        # 1. Zero-copy flat Adam async all_reduce
        adam_work = None
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                if p.grad is not None:
                    fv.copy_(p.grad)
                p.grad = fv
        if use_dist:
            adam_work = dist.all_reduce(self.adam_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        # 2. Pack 2D Muon grads into canonical FP32 `reduce_scatter` buffers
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

        # 3. Launch exact-FP32 Muon `reduce_scatter_tensor` calls async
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

        # 4. OVERLAP WINDOW #1: 8x-sharded `lm_head` RowEq-AdamH while Muon RS + Adam AR fly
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

        # 5. Wait for Muon RS + compute exact global `gnorm_muon`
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
            ag_srcs.append(head_bf16_sh)
            ag_works.append(dist.all_gather_into_tensor(self.head_act_pad, head_bf16_sh, async_op=True))
        else:
            self.head_act_pad[:self.head_vocab].copy_(head_bf16_sh[:self.head_vocab])

        # 7. Canonical PolarExpress True-Axis NorMuonH buckets + async BF16/FP32 `all_gather_into_tensor`
        for key in self.groups:
            d_out, d_in = key
            fn = _muon_shard_c_col if d_out < d_in else _muon_shard_c_row
            b_dt = self.bucket_act_dtype[key]
            newP_act_sh = fn(
                self.P_sh[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key],
                clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, r_mult_t, b_dt,
            ).contiguous()
            if use_dist:
                ag_srcs.append(newP_act_sh)
                ag_works.append(dist.all_gather_into_tensor(self.w_act_tot[key], newP_act_sh, async_op=True))
            else:
                self.w_act_tot[key].copy_(newP_act_sh)

        # 8. OVERLAP WINDOW #2: Zero-copy 2-slice `(emb, oned)` clip + fused Adam overlapped with `ag_works`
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
        if self.emb_wd > 0.0:
            self.adam.param_groups[0]["weight_decay"] = self.emb_wd * float(wd_emb_scale)
        self.adam.step()

        for wk in ag_works:
            wk.wait()
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)
        for dsts, srcs in self._param_copy_groups.values():
            if dsts:
                torch._foreach_copy_(dsts, srcs)
        return stats


ShardedSplitMuonH = ShardedInklingMuonH
