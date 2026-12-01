"""8x ZeRO-1 Hopper SM90 Optimizer Engine for `DeltaPKM-CopyFormer` (`sr-19/exp01`):
  1. 100% Zero-Padding 2-Bucket Canonical ZeRO-1 True-Axis PE-NorMuonH:
       - Bucket `(768, 2048)`: `8 x w_u^T + 8 x w_o + 8 x (w_gate^T, w_up^T, w_down)` = `40` matrices (`5/rank`, `0%` pad).
       - Bucket `(1024, 768)`: `8 x (w_v, w_q, w_k, w_ve) + 4 x (w_q_d, w_k_d, w_v_d, w_g_d, w_o_d^T) + 4 x w_pkm_o^T`
         = `56` matrices (`7/rank`, `0%` pad).
  2. 8x ZeRO-1 Sharded `lm_head` Global-Frobenius `AdamH` (`[4096, 768]`/rank) overlapped with Muon `reduce_scatter`.
  3. 8x ZeRO-1 Sharded `pkm_values` Decoupled `AdamW` (`[32768, 256]`/rank = `33.5 MB` FP32/GPU, `0%` pad) with
     async BF16 `reduce_scatter_tensor` + async BF16 `all_gather_into_tensor` into persistent `pkm_values_leaf`.
  4. Persistent BF16 forward leaf views (`bf16_layer_views`, `w_ve_all_leaf`, `pkm_values_leaf`) + zero-copy flat Adam.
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


def norm_preserving(P, U, lr):
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * pn


def _muon_shard_step_row(P_sh, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, act_dtype: torch.dtype):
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


def _pkm_adamw_sharded_step(
    P_sh, g_sh, mu_sh, nu_sh, clip_coef, b1: float, one_m_b2_t, bc1, bc2, lr, wd: float, act_dtype: torch.dtype
):
    """Fused sharded decoupled AdamW step for `pkm_values` (`[32768, 256]`/rank)."""
    gf = g_sh.float() * clip_coef
    mu_sh.lerp_(gf, 1.0 - b1)
    nu_sh.lerp_(gf * gf, one_m_b2_t)
    step_dir = (mu_sh / bc1) / ((nu_sh / bc2).sqrt() + 1e-8)
    newP = P_sh * (1.0 - lr * wd) - lr * step_dir
    P_sh.copy_(newP)
    return newP.to(act_dtype)


_muon_shard_c_row = _muon_shard_step_row
_muon_shard_c_col = _muon_shard_step_col
_adamh_sh1_c = _adamh_sharded_part1
_adamh_sh2_c = _adamh_sharded_part2
_pkm_adamw_c = _pkm_adamw_sharded_step


def compile_optim_helpers(**kw):
    global _muon_shard_c_row, _muon_shard_c_col, _adamh_sh1_c, _adamh_sh2_c, _pkm_adamw_c
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
        torch._dynamo.config.recompile_limit = max(int(getattr(torch._dynamo.config, "recompile_limit", 8)), 64)
        if hasattr(torch._dynamo.config, "cache_size_limit"):
            torch._dynamo.config.cache_size_limit = max(int(getattr(torch._dynamo.config, "cache_size_limit", 8)), 128)
    _muon_shard_c_row = torch.compile(_muon_shard_step_row, **kw)
    _muon_shard_c_col = torch.compile(_muon_shard_step_col, **kw)
    _adamh_sh1_c = torch.compile(_adamh_sharded_part1, **kw)
    _adamh_sh2_c = torch.compile(_adamh_sharded_part2, **kw)
    _pkm_adamw_c = torch.compile(_pkm_adamw_sharded_step, **kw)


enable_compiled_helpers = compile_optim_helpers


class ShardedSplitMuonH:
    """8x ZeRO-1 Zero-Padding 2-Bucket PE-NorMuonH + Sharded `lm_head` AdamH + Sharded `pkm_values` AdamW."""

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
        mom_warm_steps: int = 150,
        pkm_lr_scale: float = 2.0,
        pkm_wd: float = 0.04,
        embed_wd: float = 0.03,
    ):
        self.model = model
        self.rank, self.world = rank, world
        self.m_target, self.b1, self.b2, self.eps, self.mgn = momentum, beta1, beta2, eps, max_grad_norm
        self.muon_b2 = float(muon_beta2)
        self.horizon_b2 = bool(horizon_b2)
        self.mom_warm_steps = int(mom_warm_steps)
        self.pkm_lr_scale = float(pkm_lr_scale)
        self.pkm_wd = float(pkm_wd)
        self.embed_wd = float(embed_wd)
        dev = model.embed.weight.device
        self.dev = dev
        self.act_dtype = (
            torch.bfloat16
            if (dev.type == "cuda" or os.environ.get("NANOTB_CPU_BF16_TEST") == "1")
            else torch.float32
        )

        # Build canonical 2-bucket Muon parameter table:
        #   - `(D, I) = (768, 2048)`: w_u^T, w_o, w_gate^T, w_up^T, w_down -> 40 matrices (5/rank, 0 pad)
        #   - `(E, D) = (1024, 768)`: w_v, w_q, w_k, w_qkvg_delta, w_o_delta^T, w_pkm_o^T, w_ve -> 56 matrices (7/rank, 0 pad)
        D = int(model.c["hidden"])
        I = int(model.c["inter"])
        L = len(model.layers)
        self.muon_params = []
        self.is_transposed = []
        self._layer_muon_idx = []

        def _reg_muon(p: torch.Tensor, target_shape: tuple) -> int:
            idx = len(self.muon_params)
            if tuple(p.shape) == target_shape:
                tr = False
            elif (p.shape[1], p.shape[0]) == target_shape:
                tr = True
            else:
                raise ValueError(f"Unexpected Muon param shape {tuple(p.shape)} for target {target_shape}")
            self.muon_params.append(p)
            self.is_transposed.append(tr)
            return idx

        for blk in model.layers:
            d_rec = {}
            if blk.mixer_type == "gau":
                m = blk.mixer
                EU, EKV = m.EU, m.EKV
                d_rec["w_u"] = _reg_muon(m.w_u.weight, (D, EU))
                d_rec["w_v"] = _reg_muon(m.w_v.weight, (EKV, D))
                d_rec["w_q"] = _reg_muon(m.w_q.weight, (EKV, D))
                d_rec["w_k"] = _reg_muon(m.w_k.weight, (EKV, D))
                d_rec["w_o"] = _reg_muon(m.w_o.weight, (D, EU))
            else:
                m = blk.mixer
                E = m.E
                d_rec["w_q"] = _reg_muon(m.w_q.weight, (E, D))
                d_rec["w_k"] = _reg_muon(m.w_k.weight, (E, D))
                d_rec["w_v"] = _reg_muon(m.w_v.weight, (E, D))
                d_rec["w_g"] = _reg_muon(m.w_g.weight, (E, D))
                d_rec["w_o"] = _reg_muon(m.w_o.weight, (E, D))
            if blk.mlp is not None:
                d_rec["w_gate"] = _reg_muon(blk.mlp.w_gate.weight, (D, I))
                d_rec["w_up"] = _reg_muon(blk.mlp.w_up.weight, (D, I))
                d_rec["w_down"] = _reg_muon(blk.mlp.w_down.weight, (D, I))
            if blk.pkm is not None:
                E_pkm = blk.pkm.w_o.weight.shape[1]
                d_rec["w_pkm_o"] = _reg_muon(blk.pkm.w_o.weight, (E_pkm, D))
            self._layer_muon_idx.append(d_rec)

        # Register all CopyGAU `w_ve` contiguously at the end so `w_ve_all_leaf` is a zero-copy slice!
        ve_indices = []
        for blk in model.layers:
            if blk.mixer_type == "gau":
                ve_indices.append(_reg_muon(blk.mixer.w_ve.weight, (blk.mixer.EKV, D)))
        self.n_ve = len(ve_indices)

        self.groups = {}
        self.param_to_slot = {}
        for i, p in enumerate(self.muon_params):
            key = (p.shape[1], p.shape[0]) if self.is_transposed[i] else tuple(p.shape)
            pos = len(self.groups.setdefault(key, []))
            self.groups[key].append(i)
            self.param_to_slot[i] = (key, pos)

        if self.n_ve > 0:
            kve0, pve0 = self.param_to_slot[ve_indices[0]]
            for j, vi in enumerate(ve_indices):
                kj, pj = self.param_to_slot[vi]
                assert kj == kve0 and pj == pve0 + j, "Expected contiguous w_ve slots"
            self.ve_slot = (kve0, pve0, self.n_ve)
        else:
            self.ve_slot = None

        self.P_sh = {}
        self.buf_sh = {}
        self.v_bufs = {}
        self.valid_mask_sh = {}
        self.has_padding = {}
        self.w_act_tot = {}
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
            self.has_padding[key] = tot != cnt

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

        # Persistent BF16 forward leaf views per layer + `w_ve_all_leaf`
        self.bf16_layer_views = [None] * L
        self.w_ve_all_leaf = None
        self.leaf_records = []
        self._g_dst_by_key = {key: [] for key in self.groups}
        self._pack_dsts = []
        self._pack_srcs = []
        self._build_persistent_leaf_views()

        # 8x ZeRO-1 Sharded `lm_head` Global-Frobenius AdamH
        self.head = model.lm_head.weight
        V, D_h = self.head.shape
        self.head_vocab = V
        self.head_per_rank = (V + world - 1) // world if world > 1 else V
        self.head_vocab_pad = self.head_per_rank * world if world > 1 else V
        self.head_r0 = rank * self.head_per_rank if world > 1 else 0
        self.head_r1 = min(V, self.head_r0 + self.head_per_rank)
        self.head_valid_rows = max(0, self.head_r1 - self.head_r0)
        self.head_has_pad = self.head_vocab_pad != V

        self.head_act_pad = torch.zeros((self.head_vocab_pad, D_h), dtype=self.act_dtype, device=dev)
        self.head_act_pad[:V].copy_(self.head.detach().to(self.act_dtype))
        self.head_act = self.head_act_pad[:V]

        self.head_sh = torch.zeros((self.head_per_rank, D_h), dtype=torch.float32, device=dev)
        if self.head_valid_rows > 0:
            self.head_sh[: self.head_valid_rows].copy_(self.head.detach()[self.head_r0 : self.head_r1].float())
        self.h_mu_sh = torch.zeros_like(self.head_sh)
        self.h_nu_sh = torch.zeros_like(self.head_sh)
        self.g_head_sh = torch.zeros_like(self.head_sh)

        # 8x ZeRO-1 Sharded `pkm_values` Decoupled AdamW (`[32768, 256]`/rank = `33.5 MB` FP32/GPU, `0%` pad)
        self.pkm = getattr(model, "pkm_values", None)
        if self.pkm is not None:
            P_rows, P_dim = self.pkm.shape
            self.pkm_rows = P_rows
            self.pkm_dim = P_dim
            self.pkm_per_rank = (P_rows + world - 1) // world if world > 1 else P_rows
            self.pkm_rows_pad = self.pkm_per_rank * world if world > 1 else P_rows
            self.pkm_r0 = rank * self.pkm_per_rank if world > 1 else 0
            self.pkm_r1 = min(P_rows, self.pkm_r0 + self.pkm_per_rank)
            self.pkm_valid_rows = max(0, self.pkm_r1 - self.pkm_r0)
            self.pkm_has_pad = self.pkm_rows_pad != P_rows

            self.pkm_act_pad = torch.zeros((self.pkm_rows_pad, P_dim), dtype=self.act_dtype, device=dev)
            self.pkm_act_pad[:P_rows].copy_(self.pkm.detach().to(self.act_dtype))
            self.pkm_values_leaf = self.pkm_act_pad[:P_rows].detach().requires_grad_(True)

            self.pkm_sh = torch.zeros((self.pkm_per_rank, P_dim), dtype=torch.float32, device=dev)
            if self.pkm_valid_rows > 0:
                self.pkm_sh[: self.pkm_valid_rows].copy_(self.pkm.detach()[self.pkm_r0 : self.pkm_r1].float())
            self.pkm_mu_sh = torch.zeros_like(self.pkm_sh)
            self.pkm_nu_sh = torch.zeros_like(self.pkm_sh)
            self.g_pkm_pad_bf16 = (
                torch.zeros((self.pkm_rows_pad, P_dim), dtype=self.act_dtype, device=dev)
                if self.pkm_has_pad else None
            )
            self.g_pkm_sh = torch.zeros((self.pkm_per_rank, P_dim), dtype=self.act_dtype, device=dev)
        else:
            self.pkm_values_leaf = None

        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0

        pin_sched = dev.type == "cuda"
        self._sched_cpu = torch.zeros(9, dtype=torch.float32, pin_memory=pin_sched)
        self._sched_gpu = torch.zeros(9, dtype=torch.float32, device=dev)

        # Replicated 3-subgroup Adam (`emb` + `base_1d` at `1.0x`, `fast_p` at `3.0x`, `slow_p` at `0.25x`)
        self.emb = model.embed.weight
        fast_p, slow_p, base_1d = [], [], [model.emb_norm, model.norm]
        for blk in model.layers:
            fast_p.append(blk.x0_scale)
            slow_p.append(blk.resid_scale)
            if blk.skip_scale is not None:
                slow_p.append(blk.skip_scale)
            base_1d.append(blk.input_layernorm)

            if blk.mixer_type == "gau":
                m = blk.mixer
                fast_p.append(m.ve_gate)
                if m.ss_gain is not None:
                    fast_p.append(m.ss_gain)
                if m.rec_lin is not None:
                    fast_p.extend([m.rec_lin, m.rec_log])
                if m.holo_logit is not None:
                    fast_p.extend([m.holo_logit, m.atom_q, m.atom_k])
                if m.s_iso is not None:
                    fast_p.append(m.s_iso)
                base_1d.extend([m.diag_beta, m.q_norm, m.k_norm, m.post_layernorm])
                if m.holo_scale_q is not None:
                    base_1d.extend([m.holo_scale_q, m.holo_scale_k])
                if m.k_sink is not None:
                    base_1d.append(m.k_sink)
                if m.w_ctw0 is not None:
                    base_1d.extend([m.w_ctw0, m.b_ctw0, m.w_ctw1, m.b_ctw1])
            else:
                m = blk.mixer
                fast_p.extend([m.b_beta, m.b_decay, m.a_log, m.q_scale])
                base_1d.extend([m.w_bg.weight, m.conv_weight, m.out_norm, m.post_layernorm])

            if blk.mlp is not None:
                base_1d.extend([blk.mlp.pre_layernorm, blk.mlp.post_layernorm])

            if blk.pkm is not None:
                p = blk.pkm
                fast_p.append(p.keys)
                base_1d.extend([p.pre_layernorm, p.w_q.weight, p.q_norm, p.post_layernorm])

        self.oned = fast_p + slow_p + base_1d
        self._adam_groups_spec = [
            {"params": [self.emb], "lr": 0.0, "lr_scale": 1.0, "weight_decay": self.embed_wd},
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
            fv = self.adam_flat_buf[off : off + n].view_as(p)
            self._adam_flat_views.append(fv)
            p.grad = fv
            off += n
        emb_n = self.emb.numel()
        self._adam_clip_slices = [self.adam_flat_buf[:emb_n], self.adam_flat_buf[emb_n:]]

        n_all = sum(p.numel() for p in model.parameters())
        accounted = self.muon_params + [self.head] + ([self.pkm] if self.pkm is not None else []) + self.adam_params
        assert sum(p.numel() for p in accounted) == n_all and len(set(id(p) for p in accounted)) == len(accounted), (
            f"Parameter accounting mismatch in ShardedSplitMuonH: {sum(p.numel() for p in accounted)} vs {n_all}"
        )
        self._init_adam()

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
        self._pack_dsts.clear()
        self._pack_srcs.clear()
        for key in self.groups:
            self._g_dst_by_key[key].clear()

        L = len(self.model.layers)
        D = int(self.model.c["hidden"])
        I = int(self.model.c["inter"])

        for l_idx, blk in enumerate(self.model.layers):
            d_rec = self._layer_muon_idx[l_idx]
            lv = {}
            if blk.mixer_type == "gau":
                m = blk.mixer
                EU, EKV = m.EU, m.EKV
                ku, pu = self.param_to_slot[d_rec["w_u"]]
                kv, pv = self.param_to_slot[d_rec["w_v"]]
                kq, pq = self.param_to_slot[d_rec["w_q"]]
                kk, pk = self.param_to_slot[d_rec["w_k"]]
                ko, po = self.param_to_slot[d_rec["w_o"]]
                assert kv == kq == kk and pq == pv + 1 and pk == pv + 2

                w_uvqk_leaf = torch.empty((EU + 3 * EKV, D), dtype=self.act_dtype, device=self.dev, requires_grad=True)
                is_u_tr = self.is_transposed[d_rec["w_u"]]
                w_u_src = self.w_act_tot[ku][pu].t() if is_u_tr else self.w_act_tot[ku][pu]
                w_vqk_src = self.w_act_tot[kv][pv : pv + 3].view(3 * EKV, D)
                self._pack_dsts.append(w_uvqk_leaf.data[:EU])
                self._pack_srcs.append(w_u_src)
                self._pack_dsts.append(w_uvqk_leaf.data[EU:])
                self._pack_srcs.append(w_vqk_src)

                wo_leaf = self.w_act_tot[ko][po].detach().requires_grad_(True)
                self.leaf_records.append(w_uvqk_leaf)
                self.leaf_records.append(wo_leaf)
                self._g_dst_by_key[ku].append((self.g_tot_buf[ku][pu], w_uvqk_leaf, 0, EU, is_u_tr))
                self._g_dst_by_key[kv].append(
                    (self.g_tot_buf[kv][pv : pv + 3].view(3 * EKV, D), w_uvqk_leaf, EU, EU + 3 * EKV, False)
                )
                self._g_dst_by_key[ko].append((self.g_tot_buf[ko][po], wo_leaf, None, None, False))
                lv["w_uvqk"] = w_uvqk_leaf
                lv["w_o"] = wo_leaf
            else:
                m = blk.mixer
                E = m.E
                kq, pq = self.param_to_slot[d_rec["w_q"]]
                kk, pk = self.param_to_slot[d_rec["w_k"]]
                kv, pv = self.param_to_slot[d_rec["w_v"]]
                kg, pg = self.param_to_slot[d_rec["w_g"]]
                ko, po = self.param_to_slot[d_rec["w_o"]]
                assert kq == kk == kv == kg and pk == pq + 1 and pv == pq + 2 and pg == pq + 3

                # Zero-copy `[4 * E, D]` view directly into `w_act_tot`!
                w_qkvg_leaf = self.w_act_tot[kq][pq : pq + 4].view(4 * E, D).detach().requires_grad_(True)
                is_o_tr = self.is_transposed[d_rec["w_o"]]
                if is_o_tr:
                    wo_leaf = torch.empty((D, E), dtype=self.act_dtype, device=self.dev, requires_grad=True)
                    self._pack_dsts.append(wo_leaf.data)
                    self._pack_srcs.append(self.w_act_tot[ko][po].t())
                else:
                    wo_leaf = self.w_act_tot[ko][po].detach().requires_grad_(True)

                self.leaf_records.append(w_qkvg_leaf)
                self.leaf_records.append(wo_leaf)
                self._g_dst_by_key[kq].append(
                    (self.g_tot_buf[kq][pq : pq + 4].view(4 * E, D), w_qkvg_leaf, None, None, False)
                )
                self._g_dst_by_key[ko].append((self.g_tot_buf[ko][po], wo_leaf, None, None, is_o_tr))
                lv["w_qkvg"] = w_qkvg_leaf
                lv["w_o"] = wo_leaf

            if blk.mlp is not None:
                kg, pg = self.param_to_slot[d_rec["w_gate"]]
                ku, pu = self.param_to_slot[d_rec["w_up"]]
                kd, pd = self.param_to_slot[d_rec["w_down"]]
                is_g_tr = self.is_transposed[d_rec["w_gate"]]
                is_u_tr = self.is_transposed[d_rec["w_up"]]

                w_gu_leaf = torch.empty((2 * I, D), dtype=self.act_dtype, device=self.dev, requires_grad=True)
                self._pack_dsts.append(w_gu_leaf.data[:I])
                self._pack_srcs.append(self.w_act_tot[kg][pg].t() if is_g_tr else self.w_act_tot[kg][pg])
                self._pack_dsts.append(w_gu_leaf.data[I:])
                self._pack_srcs.append(self.w_act_tot[ku][pu].t() if is_u_tr else self.w_act_tot[ku][pu])

                w_down_leaf = self.w_act_tot[kd][pd].detach().requires_grad_(True)
                self.leaf_records.append(w_gu_leaf)
                self.leaf_records.append(w_down_leaf)
                self._g_dst_by_key[kg].append((self.g_tot_buf[kg][pg], w_gu_leaf, 0, I, is_g_tr))
                self._g_dst_by_key[ku].append((self.g_tot_buf[ku][pu], w_gu_leaf, I, 2 * I, is_u_tr))
                self._g_dst_by_key[kd].append((self.g_tot_buf[kd][pd], w_down_leaf, None, None, False))
                lv["w_gu"] = w_gu_leaf
                lv["w_down"] = w_down_leaf

            if blk.pkm is not None:
                kp, pp = self.param_to_slot[d_rec["w_pkm_o"]]
                is_p_tr = self.is_transposed[d_rec["w_pkm_o"]]
                E_pkm = blk.pkm.w_o.weight.shape[1]
                if is_p_tr:
                    wp_leaf = torch.empty((D, E_pkm), dtype=self.act_dtype, device=self.dev, requires_grad=True)
                    self._pack_dsts.append(wp_leaf.data)
                    self._pack_srcs.append(self.w_act_tot[kp][pp].t())
                else:
                    wp_leaf = self.w_act_tot[kp][pp].detach().requires_grad_(True)
                self.leaf_records.append(wp_leaf)
                self._g_dst_by_key[kp].append((self.g_tot_buf[kp][pp], wp_leaf, None, None, is_p_tr))
                lv["w_pkm_o"] = wp_leaf

            self.bf16_layer_views[l_idx] = lv

        if self.ve_slot is not None:
            kve, pve, n_ve = self.ve_slot
            d_kv_out, d_kv_in = kve
            self.w_ve_all_leaf = (
                self.w_act_tot[kve][pve : pve + n_ve]
                .view(n_ve * d_kv_out, d_kv_in)
                .detach()
                .requires_grad_(True)
            )
            self.leaf_records.append(self.w_ve_all_leaf)
            self._g_dst_by_key[kve].append(
                (self.g_tot_buf[kve][pve : pve + n_ve].view(n_ve * d_kv_out, d_kv_in), self.w_ve_all_leaf, None, None, False)
            )
        else:
            self.w_ve_all_leaf = None
        self._refresh_packed_leaves()

    @torch.no_grad()
    def _refresh_packed_leaves(self):
        if self._pack_dsts:
            torch._foreach_copy_(self._pack_dsts, self._pack_srcs)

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
        u_tmp, sc_tmp = _adamh_sh1_c(h_tmp, gh_tmp, hm_tmp, hn_tmp, one, self.b1, omb2, one, one, self.eps)
        _ = _adamh_sh2_c(h_tmp, u_tmp, sc_tmp, zero, self.act_dtype)
        if self.pkm is not None:
            pk_tmp = self.pkm_sh.clone()
            gpk_tmp = torch.zeros_like(self.g_pkm_sh)
            pm_tmp = torch.zeros_like(self.pkm_mu_sh)
            pn_tmp = torch.zeros_like(self.pkm_nu_sh)
            _ = _pkm_adamw_c(pk_tmp, gpk_tmp, pm_tmp, pn_tmp, one, self.b1, omb2, one, one, zero, self.pkm_wd, self.act_dtype)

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
        self._refresh_packed_leaves()
        self.head_act_pad.zero_()
        self.head_act_pad[: self.head_vocab].copy_(self.head.detach().to(self.act_dtype))
        self.head_sh.zero_()
        if self.head_valid_rows > 0:
            self.head_sh[: self.head_valid_rows].copy_(self.head.detach()[self.head_r0 : self.head_r1].float())
        self.h_mu_sh.zero_()
        self.h_nu_sh.zero_()
        self.g_head_sh.zero_()
        if self.pkm is not None:
            self.pkm_act_pad.zero_()
            self.pkm_act_pad[: self.pkm_rows].copy_(self.pkm.detach().to(self.act_dtype))
            self.pkm_sh.zero_()
            if self.pkm_valid_rows > 0:
                self.pkm_sh[: self.pkm_valid_rows].copy_(self.pkm.detach()[self.pkm_r0 : self.pkm_r1].float())
            self.pkm_mu_sh.zero_()
            self.pkm_nu_sh.zero_()
            self.g_pkm_sh.zero_()
        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0
        self._init_adam()

    @torch.no_grad()
    def zero_grads(self):
        for v_leaf in self.leaf_records:
            v_leaf.grad = None
        if self.pkm_values_leaf is not None:
            self.pkm_values_leaf.grad = None
        if self.pkm is not None:
            self.pkm.grad = None
        if self.dev.type != "cuda":
            for p in self.muon_params:
                p.grad = None
        self.adam_flat_buf.zero_()
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                p.grad = fv

    @torch.no_grad()
    def sync_fp32_to_model(self):
        """Gathers sharded FP32 Muon matrices, `lm_head`, `pkm_values`, and returns gathered per-row Fisher `row_nu`."""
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

        V, D_h = self.head_vocab, self.head.shape[1]
        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D_h), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_head, self.head_sh)
            self.head.copy_(full_head[:V])
            nu_row_sh = self.h_nu_sh.mean(dim=-1).contiguous()
            full_nu = torch.empty((self.head_vocab_pad,), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_nu, nu_row_sh)
            row_nu = full_nu[:V].clone()
        else:
            self.head.copy_(self.head_sh[:V])
            row_nu = self.h_nu_sh[:V].mean(dim=-1).clone()

        if self.pkm is not None:
            if use_dist:
                full_pkm = torch.empty((self.pkm_rows_pad, self.pkm_dim), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(full_pkm, self.pkm_sh)
                self.pkm.copy_(full_pkm[: self.pkm_rows])
            else:
                self.pkm.copy_(self.pkm_sh[: self.pkm_rows])

        self.model._ws_dirty = True
        return row_nu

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
        self._sched_cpu[8] = float(adam_lr * self.pkm_lr_scale)
        self._sched_gpu.copy_(self._sched_cpu, non_blocking=True)
        lr_t = self._sched_gpu[0]
        mom_t = self._sched_gpu[1]
        v_alpha_muon = self._sched_gpu[2]
        bc2_muon = self._sched_gpu[3]
        one_m_b2_h = self._sched_gpu[4]
        bc1_h = self._sched_gpu[5]
        bc2_h = self._sched_gpu[6]
        lr_pkm_t = self._sched_gpu[8]

        # 1. Zero-copy flat Adam async all_reduce
        adam_work = None
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                if p.grad is not None:
                    fv.copy_(p.grad)
                p.grad = fv
        if use_dist:
            adam_work = dist.all_reduce(self.adam_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        # 2. Pack BF16 leaf grads into FP32 `reduce_scatter` buffers
        used_direct_leaf = bool(self.leaf_records and self.leaf_records[0].grad is not None)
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

        # 3. Launch async Muon FP32 `reduce_scatter` + async `pkm_values` BF16 `reduce_scatter`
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

        pkm_rs_work = None
        if self.pkm is not None:
            g_pkm_raw = (
                self.pkm_values_leaf.grad
                if (self.pkm_values_leaf is not None and self.pkm_values_leaf.grad is not None)
                else self.pkm.grad
            )
            if g_pkm_raw is None:
                self.g_pkm_sh.zero_()
            else:
                if self.pkm_has_pad:
                    self.g_pkm_pad_bf16.zero_()
                    self.g_pkm_pad_bf16[: self.pkm_rows].copy_(g_pkm_raw.to(self.act_dtype))
                    g_pkm_src = self.g_pkm_pad_bf16
                else:
                    g_pkm_src = g_pkm_raw.to(self.act_dtype).contiguous()
                if use_dist and not is_gloo:
                    pkm_rs_work = dist.reduce_scatter_tensor(
                        self.g_pkm_sh, g_pkm_src, op=dist.ReduceOp.AVG, async_op=True
                    )
                elif is_gloo:
                    g_fp = g_pkm_src.float()
                    dist.all_reduce(g_fp, op=dist.ReduceOp.AVG)
                    self.g_pkm_sh.copy_(g_fp[self.pkm_r0 : self.pkm_r0 + self.pkm_per_rank].to(self.act_dtype))
                else:
                    self.g_pkm_sh.copy_(g_pkm_src)

        # 4. OVERLAP WINDOW #1: 8x-sharded `lm_head` AdamH FIRST while Muon + PKM RS + Adam AR fly!
        if head_works_list:
            for wk in head_works_list:
                wk.wait()
            head_works_list.clear()
        if is_gloo and gW_full_or_pad is not None:
            self.g_head_sh.zero_()
            if self.head_valid_rows > 0:
                self.g_head_sh[: self.head_valid_rows].copy_(gW_full_or_pad[self.head_r0 : self.head_r1])
        elif not use_dist and gW_full_or_pad is not None and gW_full_or_pad.data_ptr() != self.g_head_sh.data_ptr():
            self.g_head_sh[: self.head_vocab].copy_(gW_full_or_pad[: self.head_vocab])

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

        # 5. Wait for Muon + PKM `reduce_scatter` & compute global norms in a single 2-scalar `all_reduce`
        for wk in rs_works:
            wk.wait()
        if pkm_rs_work is not None:
            pkm_rs_work.wait()

        sq_muon = torch.zeros((), dtype=torch.float32, device=dev)
        for key in self.groups:
            gm = self.g_sh_buf[key].float()
            if self.has_padding[key]:
                gm = gm * self.valid_mask_sh[key]
            sq_muon = sq_muon + gm.square().sum()
        sq_pkm = self.g_pkm_sh.float().square().sum() if self.pkm is not None else torch.zeros((), dtype=torch.float32, device=dev)
        sq_pair = torch.stack((sq_muon, sq_pkm))
        if use_dist:
            dist.all_reduce(sq_pair, op=dist.ReduceOp.SUM)
        gnorm_muon = sq_pair[0].sqrt()
        gnorm_pkm = sq_pair[1].sqrt()
        stats["gnorm_muon"] = gnorm_muon
        stats["gnorm_pkm"] = gnorm_pkm
        clip_muon = torch.clamp(self.mgn / gnorm_muon.clamp(min=1e-12), max=1.0)
        clip_pkm = torch.clamp(self.mgn / gnorm_pkm.clamp(min=1e-12), max=1.0)

        # 6. Finish `lm_head` AdamH + `pkm_values` AdamW + 2-Bucket Muon & launch async BF16 `all_gather`s
        ag_works = []
        ag_srcs = []
        if head_sc_work is not None:
            head_sc_work.wait()
        head_bf16_sh = _adamh_sh2_c(self.head_sh, u_head_sh, head_scalars, lr_t, self.act_dtype).contiguous()
        if use_dist:
            ag_srcs.append(head_bf16_sh)
            ag_works.append(dist.all_gather_into_tensor(self.head_act_pad, head_bf16_sh, async_op=True))
        else:
            self.head_act_pad[: self.head_vocab].copy_(head_bf16_sh[: self.head_vocab])

        if self.pkm is not None:
            pkm_bf16_sh = _pkm_adamw_c(
                self.pkm_sh, self.g_pkm_sh, self.pkm_mu_sh, self.pkm_nu_sh,
                clip_pkm, self.b1, one_m_b2_h, bc1_h, bc2_h, lr_pkm_t, self.pkm_wd, self.act_dtype,
            ).contiguous()
            if use_dist:
                ag_srcs.append(pkm_bf16_sh)
                ag_works.append(dist.all_gather_into_tensor(self.pkm_act_pad, pkm_bf16_sh, async_op=True))
            else:
                self.pkm_act_pad[: self.pkm_rows].copy_(pkm_bf16_sh[: self.pkm_rows])

        for key in self.groups:
            d_out, d_in = key
            fn = _muon_shard_c_col if d_out < d_in else _muon_shard_c_row
            newP_bf16_sh = fn(
                self.P_sh[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key],
                clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, self.act_dtype,
            ).contiguous()
            if use_dist:
                ag_srcs.append(newP_bf16_sh)
                ag_works.append(dist.all_gather_into_tensor(self.w_act_tot[key], newP_bf16_sh, async_op=True))
            else:
                self.w_act_tot[key].copy_(newP_bf16_sh)

        # 7. OVERLAP WINDOW #2: Zero-copy 2-slice `(emb, oned)` clip + fused 3-group Adam overlapped with `ag_works`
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
        self._refresh_packed_leaves()
        if not used_direct_leaf:
            for key, idx in self.groups.items():
                for pos, oi in enumerate(idx):
                    w = self.w_act_tot[key][pos]
                    self.muon_params[oi].copy_(w.t() if self.is_transposed[oi] else w)
            self.head.copy_(self.head_act[: self.head_vocab])
            if self.pkm is not None:
                self.pkm.copy_(self.pkm_act_pad[: self.pkm_rows])
        return stats
