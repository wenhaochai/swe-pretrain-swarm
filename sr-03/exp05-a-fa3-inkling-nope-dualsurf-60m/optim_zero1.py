"""8x ZeRO-1 Hopper SM90 Optimizer + 3-Way Cooldown SWA + Aux-Loss-Free MoE Balancer for `Inkling2Mini`.

Designed for both Dense `Inkling 2 Mini` (`moe_scope="none"`) and `Pass-Conditioned Core-MoE Inkling 2 Mini`
(`moe_scope="core"` / `"all"`):
  1. ZeRO-1 True-Axis Polar-Express `NorMuonH` across all 2-D matrices in `model.layers` (`lr_mult=1.0`) AND all
     per-expert 2-D slices of 3-D routed expert stacks `w_routed_gate_up: [E, 2*I_e, D]` and
     `w_routed_down: [E, D, I_e]` (`routed_lr_mult=0.85`, `6 * 8 = 48` slices -> `6/rank`, `0%` padding on 8 GPUs!).
     - Tall projection pairs (`down_proj: [D, 3072]`) are auto-transposed into matching wide `[3072, D]` buckets.
     - Exact FP32 `reduce_scatter_tensor(..., op=AVG)` -> sharded Polar-Express NorMuonH -> async BF16
       `all_gather_into_tensor` -> batched `torch._foreach_copy_` back into `model.layers` parameters (which remain
       `float32` containers so 3-pass looped-core backward gradients accumulate in exact FP32!).
  2. 8x ZeRO-1 Sharded `lm_head` Global-Frobenius `AdamH` (`[4096, 1024]`/rank, L2-resident on H100), overlapped with
     Muon `reduce_scatter` and zero-copy flat `Adam`/`AdamW` `all_reduce`.
  3. Zero-copy flat `adam_flat_buf` covering `embed.weight`, `router_weight` (`AdamW` with `router_lr_scale` and
     `router_wd`), 1-D/3-D `Inkling2Mini` norms/scales/queries/short-convs, and optional `ToolCallMTPAdapter` params.
  4. Zero-communication sharded FP32 Cooldown SWA supporting 3-way holdout tournament selection:
     `"final"` vs `"plain_swa"` (unretracted Euclidean average) vs `"sphere_swa"` (Frobenius-sphere-retracted average).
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
    """True-Axis NorMuonH shard step for `d_out >= d_in` (`v_dim = -1`)."""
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
    """True-Axis NorMuonH shard step for `d_out < d_in` (`v_dim = -2`)."""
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
    row_eq: float = 0.0, priv_cols: int = 0, valid_rows: int = 0,
):
    gf = g_sh.float() * clip_coef
    mu_sh.lerp_(gf, 1.0 - b1)
    nu_sh.lerp_(gf * gf, one_m_b2_t)
    u_sh = (mu_sh / bc1) / ((nu_sh / bc2).sqrt() + eps)
    if row_eq > 0.0:
        u_priv = u_sh[:, :priv_cols] if priv_cols > 0 else u_sh
        row_rms = u_priv.square().mean(dim=-1, keepdim=True).clamp(min=1e-20).sqrt()
        vr = valid_rows if (valid_rows > 0 and valid_rows < row_rms.shape[0]) else row_rms.shape[0]
        mean_rms = row_rms[:vr].mean().clamp(min=1e-20)
        eq = (mean_rms / row_rms).pow(row_eq).clamp(min=0.5, max=2.0)
        if priv_cols > 0 and priv_cols < u_sh.shape[1]:
            u_sh = torch.cat((u_priv * eq, u_sh[:, priv_cols:]), dim=-1)
        else:
            u_sh = u_sh * eq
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


@torch.no_grad()
def update_moe_expert_biases(
    model,
    gamma_sign: float = 0.003,
    gamma_prop: float = 0.036,
    max_bias: float = 2.0,
):
    """Single-collective aux-loss-free `expert_bias` update across all active `(layer, pass)` MoE routers."""
    moes = model.moe_modules() if hasattr(model, "moe_modules") else []
    if not moes:
        return None
    entries = []
    tensors = []
    for moe in moes:
        for p_idx, cnt in enumerate(moe._last_counts):
            if cnt is not None:
                entries.append((moe, p_idx))
                tensors.append(cnt)
    if not tensors:
        return None

    counts_mat = torch.stack(tensors, dim=0)  # [M, E] float32 on device
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(counts_mat, op=dist.ReduceOp.SUM)

    mean_c = counts_mat.mean(dim=-1, keepdim=True).clamp(min=1.0)
    ratios = counts_mat / mean_c
    max_over_mean = ratios.max()
    min_over_mean = ratios.min()

    if gamma_sign > 0.0 or gamma_prop > 0.0:
        rel_err = (mean_c - counts_mat) / mean_c
        deltas = float(gamma_sign) * rel_err.sign() + float(gamma_prop) * rel_err.clamp(-1.0, 1.0)
        for row, (moe, p_idx) in enumerate(entries):
            b = moe.expert_bias[p_idx]
            b.add_(deltas[row]).clamp_(-float(max_bias), float(max_bias))
            b.sub_(b.mean())

    for moe in moes:
        moe.reset_last_counts()
    return {"moe_max_load": max_over_mean, "moe_min_load": min_over_mean}


class ShardedSplitMuonH:
    """8x ZeRO-1 PE-NorMuonH (2D + 3D routed expert slices) + Sharded `lm_head` AdamH + Flat AdamW + 3-Way SWA."""

    def __init__(
        self,
        model,
        extra_modules=(),
        rank: int = 0,
        world: int = 1,
        momentum: float = 0.95,
        beta1: float = 0.9,
        beta2: float = 0.98,
        muon_beta2: float = 0.95,
        horizon_b2: bool = True,
        eps: float = 1e-20,
        adam_eps: float = 1e-15,
        max_grad_norm: float = 1.0,
        mom_warm_steps: int = 100,
        routed_lr_mult: float = 0.85,
        router_lr_scale: float = 0.05,
        router_wd: float = 1e-2,
        head_row_eq: float = 0.15,
        emb_wd: float = 0.04,
        fast_lr_scale: float = 3.0,
    ):
        self.model = model
        self.extra_modules = list(extra_modules)
        self.rank, self.world = int(rank), int(world)
        self.m_target = float(momentum)
        self.b1 = float(beta1)
        self.b2 = float(beta2)
        self.muon_b2 = float(muon_beta2)
        self.horizon_b2 = bool(horizon_b2)
        self.eps = float(eps)
        self.adam_eps = float(adam_eps)
        self.mgn = float(max_grad_norm)
        self.mom_warm_steps = int(mom_warm_steps)
        self.routed_lr_mult = float(routed_lr_mult)
        self.router_lr_scale = float(router_lr_scale)
        self.router_wd = float(router_wd)
        self.head_row_eq = float(head_row_eq)
        self.emb_wd = float(emb_wd)
        self.fast_lr_scale = float(fast_lr_scale)

        dev = model.embed.weight.device
        self.dev = dev
        self.act_dtype = (
            torch.bfloat16
            if (dev.type == "cuda" or os.environ.get("NANOTB_CPU_BF16_TEST") == "1")
            else torch.float32
        )

        # 1. Partition `model.layers` parameters into Muon items (2D matrices + 3D routed expert slices),
        #    router parameters (`AdamW`), and remaining non-2D parameters (`Adam`).
        self.muon_items: list[tuple[torch.nn.Parameter, int | None, float]] = []
        self._muon_param_ids = set()
        for blk in model.layers:
            for name, p in blk.named_parameters():
                if "ve_gate" in name or "atom_" in name:
                    continue
                if name.endswith("w_routed_gate_up") or name.endswith("w_routed_down"):
                    assert p.ndim == 3, f"Expected 3D routed stack for {name}, got {p.shape}"
                    self._muon_param_ids.add(id(p))
                    for e in range(p.shape[0]):
                        self.muon_items.append((p, e, self.routed_lr_mult))
                elif p.ndim == 2:
                    self._muon_param_ids.add(id(p))
                    self.muon_items.append((p, None, 1.0))

        # Auto-transpose `[D, inter]` (`down_proj`) into `[inter, D]` when `[inter, D]` (`gate_proj`/`up_proj`) exists
        raw_shapes_by_mult = {}
        for p, sl, mult in self.muon_items:
            sh = tuple(p.shape[1:]) if sl is not None else tuple(p.shape)
            raw_shapes_by_mult.setdefault(round(mult, 6), set()).add(sh)

        self.is_transposed = []
        self.groups: dict[tuple[int, int, float], list[int]] = {}
        for i, (p, sl, mult) in enumerate(self.muon_items):
            sh = tuple(p.shape[1:]) if sl is not None else tuple(p.shape)
            m_key = round(mult, 6)
            tr = (sh[0] < sh[1]) and ((sh[1], sh[0]) in raw_shapes_by_mult[m_key])
            self.is_transposed.append(tr)
            canon_sh = (sh[1], sh[0]) if tr else sh
            key = (canon_sh[0], canon_sh[1], m_key)
            self.groups.setdefault(key, []).append(i)

        def _item_view(idx_i: int) -> torch.Tensor:
            p, sl, _ = self.muon_items[idx_i]
            mat = p if sl is None else p[sl]
            return mat.t() if self.is_transposed[idx_i] else mat

        self.P_sh = {}
        self.buf_sh = {}
        self.v_bufs = {}
        self.valid_mask_sh = {}
        self.has_padding = {}
        self.w_act_tot = {}
        self.g_tot_buf = {}
        self.g_sh_buf = {}
        self.padded_idx = {}
        self._wb_dsts = []
        self._wb_srcs = []

        for key, idx in self.groups.items():
            d_out, d_in, _ = key
            v_shape_2d = (1, d_in) if d_out < d_in else (d_out, 1)
            cnt = len(idx)
            per = (cnt + world - 1) // world if world > 1 else cnt
            tot = per * world if world > 1 else cnt
            p_idx = idx + [idx[0]] * (tot - cnt)
            self.padded_idx[key] = p_idx
            self.has_padding[key] = (tot != cnt)

            s0, s1 = (rank * per, (rank + 1) * per) if world > 1 else (0, cnt)
            self.P_sh[key] = torch.stack(
                [_item_view(p_idx[k]).detach().float().clone() for k in range(s0, s1)]
            ).contiguous()
            self.buf_sh[key] = torch.zeros_like(self.P_sh[key])
            self.v_bufs[key] = torch.zeros((per,) + v_shape_2d, dtype=torch.float32, device=dev)
            vm = [1.0 if (s0 + k) < cnt else 0.0 for k in range(per)]
            self.valid_mask_sh[key] = torch.tensor(vm, dtype=torch.float32, device=dev).view(per, 1, 1)

            w_tot = torch.stack(
                [_item_view(p_idx[k]).detach().to(self.act_dtype) for k in range(tot)]
            ).contiguous()
            self.w_act_tot[key] = w_tot
            self.g_tot_buf[key] = torch.zeros((tot, d_out, d_in), dtype=torch.float32, device=dev)
            self.g_sh_buf[key] = torch.zeros((per, d_out, d_in), dtype=torch.float32, device=dev)

            for pos, oi in enumerate(idx):
                p, sl, _ = self.muon_items[oi]
                dst = p.data if sl is None else p.data[sl]
                src = w_tot[pos].t() if self.is_transposed[oi] else w_tot[pos]
                self._wb_dsts.append(dst)
                self._wb_srcs.append(src)

        # Quantize initial forward weights to match `w_act_tot` (`bfloat16` values inside `float32` containers)
        if self._wb_dsts:
            torch._foreach_copy_(self._wb_dsts, self._wb_srcs)

        # 2. 8x ZeRO-1 Sharded `lm_head` Global-Frobenius AdamH
        self.head = model.lm_head.weight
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
        self.head_surf_rows = getattr(model, "head_surface_rows", None)
        self.head_priv_cols = (D // 2) if self.head_surf_rows is not None else 0
        if self.head_surf_rows is not None:
            import lexical as LEX
            LEX.fold_surface_rows_(self.head_act, self.head_surf_rows)

        # 3. Flat Zero-Copy Adam / AdamW / AdamC (`embed`, `ve_embed`, fast gates/queries, `router_weight`, norms/sconvs, `extra_modules`)
        self.emb = model.embed.weight
        ve_mod = getattr(model, "ve_embed", None)
        ve_p = [ve_mod.weight] if ve_mod is not None else []
        excluded_ids = self._muon_param_ids | {id(self.head), id(self.emb)} | {id(p) for p in ve_p}
        router_p = []
        fast_p = []
        other_model_p = []
        _fast_suffixes = (
            "ve_gate_w", "ve_gate_b", "atom_q", "atom_k",
            "attn_res_query", "mlp_res_query", "message_queries", "final_input_query",
        )
        for name, p in model.named_parameters():
            if id(p) in excluded_ids:
                continue
            if name.endswith("router_weight"):
                router_p.append(p)
            elif name.endswith(_fast_suffixes):
                fast_p.append(p)
            else:
                other_model_p.append(p)

        extra_p = []
        seen_extra = set()
        for mod in self.extra_modules:
            if mod is None:
                continue
            for p in mod.parameters():
                if id(p) not in excluded_ids and id(p) not in seen_extra:
                    seen_extra.add(id(p))
                    extra_p.append(p)

        self.ve_params = ve_p
        self.router_params = router_p
        self.fast_params = fast_p
        self.other_model_params = other_model_p
        self.extra_params = extra_p
        self.n_model_adam = 1 + len(ve_p) + len(router_p) + len(fast_p) + len(other_model_p)

        self._adam_groups_spec = [
            {
                "params": [self.emb] + ve_p,
                "lr": 0.0,
                "lr_scale": 1.0,
                "weight_decay": 0.0,
                "is_emb_adamc": True,
                "base_wd": self.emb_wd,
            },
        ]
        if fast_p:
            self._adam_groups_spec.append(
                {"params": fast_p, "lr": 0.0, "lr_scale": self.fast_lr_scale, "weight_decay": 0.0}
            )
        if other_model_p or extra_p:
            self._adam_groups_spec.append(
                {"params": other_model_p + extra_p, "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.0}
            )
        if router_p:
            self._adam_groups_spec.append(
                {
                    "params": router_p,
                    "lr": 0.0,
                    "lr_scale": self.router_lr_scale,
                    "weight_decay": self.router_wd,
                }
            )

        self.adam_params = [self.emb] + ve_p + router_p + fast_p + other_model_p + extra_p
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
        ve_n = sum(p.numel() for p in ve_p)
        if ve_n > 0:
            self._adam_clip_slices = [
                self.adam_flat_buf[:emb_n],
                self.adam_flat_buf[emb_n:emb_n + ve_n],
                self.adam_flat_buf[emb_n + ve_n:],
            ]
        else:
            self._adam_clip_slices = [self.adam_flat_buf[:emb_n], self.adam_flat_buf[emb_n:]]

        # Accounting assertion over all model + extra parameters
        muon_numel = sum((p.numel() // p.shape[0] if sl is not None else p.numel()) for p, sl, _ in self.muon_items)
        expected_numel = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in extra_p)
        actual_numel = muon_numel + self.head.numel() + self.adam_flat_numel
        assert actual_numel == expected_numel, f"Optimizer param mismatch: {actual_numel} != {expected_numel}"

        # Distinct LR multipliers for schedule buffer
        self._unique_mults = sorted({key[2] for key in self.groups})
        self._mult_to_slot = {m: 8 + j for j, m in enumerate(self._unique_mults)}
        n_sched = 8 + len(self._unique_mults)
        pin_sched = (dev.type == "cuda")
        self._sched_cpu = torch.zeros(n_sched, dtype=torch.float32, pin_memory=pin_sched)
        self._sched_gpu = torch.zeros(n_sched, dtype=torch.float32, device=dev)

        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0

        # Cooldown SWA state (rank-local sharded FP32 accumulators -> zero NCCL cost during training!)
        self.swa_count = 0
        self._swa_P_sh = None
        self._swa_head_sh = None
        self._swa_model_adam = None
        self._swa_expert_biases = None
        self._raw_model_adam_backup = None
        self._raw_expert_biases_backup = None

        self._init_adam()

    def _init_adam(self):
        self.adam = torch.optim.AdamW(
            [dict(g) for g in self._adam_groups_spec],
            betas=(self.b1, self.b2),
            eps=self.adam_eps,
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
            d_out, d_in, _ = key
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
            self.head_row_eq, self.head_priv_cols, self.head_valid_rows,
        )
        _ = _adamh_sh2_c(h_tmp, u_tmp, sc_tmp, zero, self.act_dtype)

    @torch.no_grad()
    def reset_from_model(self):
        for key, idx in self.groups.items():
            per = self.P_sh[key].shape[0]
            p_idx = self.padded_idx[key]
            s0 = self.rank * per if self.world > 1 else 0
            for k in range(per):
                oi = p_idx[s0 + k]
                p, sl, _ = self.muon_items[oi]
                mat = p if sl is None else p[sl]
                src = mat.t() if self.is_transposed[oi] else mat
                self.P_sh[key][k].copy_(src.float())
            for k, oi in enumerate(p_idx):
                p, sl, _ = self.muon_items[oi]
                mat = p if sl is None else p[sl]
                src = mat.t() if self.is_transposed[oi] else mat
                self.w_act_tot[key][k].copy_(src.to(self.act_dtype))
            self.buf_sh[key].zero_()
            self.v_bufs[key].zero_()
        if self._wb_dsts:
            torch._foreach_copy_(self._wb_dsts, self._wb_srcs)

        self.head_act_pad.zero_()
        self.head_act_pad[:self.head_vocab].copy_(self.head.detach().to(self.act_dtype))
        self.head_surf_rows = getattr(self.model, "head_surface_rows", None)
        self.head_priv_cols = (self.head.shape[1] // 2) if self.head_surf_rows is not None else 0
        if self.head_surf_rows is not None and not getattr(self.model, "_head_surface_folded", False):
            import lexical as LEX
            LEX.fold_surface_rows_(self.head_act, self.head_surf_rows)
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
        self._swa_model_adam = None
        self._swa_expert_biases = None
        self._raw_model_adam_backup = None
        self._raw_expert_biases_backup = None
        self._init_adam()

    @torch.no_grad()
    def zero_grads(self):
        seen = set()
        for p, _, _ in self.muon_items:
            if id(p) not in seen:
                seen.add(id(p))
                p.grad = None
        self.adam_flat_buf.zero_()
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                p.grad = fv

    @torch.no_grad()
    def accumulate_swa(self):
        """Zero-communication rank-local FP32 SWA snapshot accumulation during WSD cooldown."""
        moes = self.model.moe_modules() if hasattr(self.model, "moe_modules") else []
        model_adam = self.adam_params[:self.n_model_adam]
        if self.swa_count == 0 or self._swa_P_sh is None:
            self._swa_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self._swa_head_sh = self.head_sh.detach().clone()
            self._swa_model_adam = [p.detach().float().clone() for p in model_adam]
            self._swa_expert_biases = [m.expert_bias.detach().float().clone() for m in moes]
            self.swa_count = 1
            return
        self.swa_count += 1
        dsts = [self._swa_P_sh[k] for k in self.groups] + [self._swa_head_sh]
        srcs = [self.P_sh[k] for k in self.groups] + [self.head_sh]
        torch._foreach_add_(dsts, srcs)
        for sp, p in zip(self._swa_model_adam, model_adam):
            sp.add_(p.detach().float())
        for sb, m in zip(self._swa_expert_biases, moes):
            sb.add_(m.expert_bias.detach().float())

    @torch.no_grad()
    def sync_candidate_to_model(self, mode: str = "final"):
        """Materialize `"final"`, `"plain_swa"`, `"sphere_swa"`, or `"half_sphere_swa"` FP32 master weights into `self.model`."""
        assert mode in ("final", "plain_swa", "sphere_swa", "half_sphere_swa"), f"Unknown candidate mode: {mode}"
        use_dist = dist.is_initialized() and self.world > 1
        moes = self.model.moe_modules() if hasattr(self.model, "moe_modules") else []
        model_adam = self.adam_params[:self.n_model_adam]

        has_swa = (self.swa_count > 0 and self._swa_P_sh is not None)
        use_swa = (mode in ("plain_swa", "sphere_swa", "half_sphere_swa")) and has_swa
        retract = mode in ("sphere_swa", "half_sphere_swa")
        alpha_swa = 0.5 if mode == "half_sphere_swa" else 1.0

        # Save raw non-sharded backup on first SWA swap so `"final"` can always be restored losslessly
        if use_swa:
            if self._raw_model_adam_backup is None:
                self._raw_model_adam_backup = [p.detach().clone() for p in model_adam]
                self._raw_expert_biases_backup = [m.expert_bias.detach().clone() for m in moes]
            inv_n = 1.0 / float(self.swa_count)
            for sp, rp, p in zip(self._swa_model_adam, self._raw_model_adam_backup, model_adam):
                blended = alpha_swa * (sp * inv_n) + (1.0 - alpha_swa) * rp.float()
                p.copy_(blended.to(p.dtype))
            for sb, rb, m in zip(self._swa_expert_biases, self._raw_expert_biases_backup, moes):
                blended_b = alpha_swa * (sb * inv_n) + (1.0 - alpha_swa) * rb.float()
                m.expert_bias.copy_(blended_b.to(m.expert_bias.dtype))
        elif self._raw_model_adam_backup is not None:
            for rp, p in zip(self._raw_model_adam_backup, model_adam):
                p.copy_(rp.to(p.dtype))
            for rb, m in zip(self._raw_expert_biases_backup, moes):
                m.expert_bias.copy_(rb.to(m.expert_bias.dtype))

        inv_n = (1.0 / float(self.swa_count)) if use_swa else 1.0
        for key, idx in self.groups.items():
            cnt = len(idx)
            if use_swa:
                sh_swa = self._swa_P_sh[key] * inv_n
                sh = sh_swa if alpha_swa == 1.0 else (alpha_swa * sh_swa + (1.0 - alpha_swa) * self.P_sh[key])
                if retract:
                    ref_n = torch.linalg.matrix_norm(self.P_sh[key], keepdim=True)
                    cur_n = torch.linalg.matrix_norm(sh, keepdim=True).clamp(min=1e-12)
                    sh = sh * (ref_n / cur_n)
            else:
                sh = self.P_sh[key]

            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in, _ = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(full_fp32, sh.contiguous())
                src = full_fp32[:cnt]
            else:
                src = sh[:cnt]

            for pos, oi in enumerate(idx):
                p, sl, _ = self.muon_items[oi]
                mat = src[pos].t() if self.is_transposed[oi] else src[pos]
                if sl is None:
                    p.copy_(mat.to(p.dtype))
                else:
                    p[sl].copy_(mat.to(p.dtype))

        V, D = self.head_vocab, self.head.shape[1]
        if use_swa:
            h_swa = self._swa_head_sh * inv_n
            h_sh = h_swa if alpha_swa == 1.0 else (alpha_swa * h_swa + (1.0 - alpha_swa) * self.head_sh)
        else:
            h_sh = self.head_sh

        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_head, h_sh.contiguous())
            head_fp32 = full_head[:V]
        else:
            head_fp32 = h_sh[:V].clone()

        if use_swa and retract:
            # Retract SWA `lm_head` onto exact global Frobenius norm of current `head_sh`
            ref_sq = self.head_sh[:self.head_valid_rows].double().square().sum()
            if use_dist:
                dist.all_reduce(ref_sq, op=dist.ReduceOp.SUM)
            ref_hn = ref_sq.clamp(min=1e-24).sqrt().float()
            cur_hn = torch.linalg.matrix_norm(head_fp32).clamp(min=1e-12)
            head_fp32 = head_fp32 * (ref_hn / cur_hn)

        if self.head_surf_rows is not None and not getattr(self.model, "_head_surface_folded", False):
            import lexical as LEX
            LEX.fold_surface_rows_(head_fp32, self.head_surf_rows)
        self.head.copy_(head_fp32.to(self.head.dtype))

    @torch.no_grad()
    def restore_training_weights(self):
        """Restore `bfloat16`-quantized `w_act_tot` & raw non-sharded params into `self.model` after mid-run eval."""
        if self._raw_model_adam_backup is not None:
            model_adam = self.adam_params[:self.n_model_adam]
            moes = self.model.moe_modules() if hasattr(self.model, "moe_modules") else []
            for rp, p in zip(self._raw_model_adam_backup, model_adam):
                p.copy_(rp.to(p.dtype))
            for rb, m in zip(self._raw_expert_biases_backup, moes):
                m.expert_bias.copy_(rb.to(m.expert_bias.dtype))
            self._raw_model_adam_backup = None
            self._raw_expert_biases_backup = None
        if self._wb_dsts:
            torch._foreach_copy_(self._wb_dsts, self._wb_srcs)
        self.head.copy_(self.head_act[:self.head_vocab].to(self.head.dtype))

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
        for mult_val, slot in self._mult_to_slot.items():
            self._sched_cpu[slot] = float(lr) * float(mult_val)
        self._sched_gpu.copy_(self._sched_cpu, non_blocking=True)

        lr_head_t = self._sched_gpu[0]
        mom_t = self._sched_gpu[1]
        v_alpha_muon = self._sched_gpu[2]
        bc2_muon = self._sched_gpu[3]
        one_m_b2_h = self._sched_gpu[4]
        bc1_h = self._sched_gpu[5]
        bc2_h = self._sched_gpu[6]

        # 1. Zero-copy flat Adam/AdamW async all_reduce
        adam_work = None
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                if p.grad is not None:
                    fv.copy_(p.grad)
                p.grad = fv
        if use_dist:
            adam_work = dist.all_reduce(self.adam_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        # 2. Pack Muon FP32 grads into `g_tot_buf` using batched `torch._foreach_copy_`
        for key, idx in self.groups.items():
            if self.has_padding[key]:
                self.g_tot_buf[key].zero_()
            dsts, srcs = [], []
            for pos, oi in enumerate(idx):
                p, sl, _ = self.muon_items[oi]
                pg = p.grad
                if pg is not None:
                    g = pg if sl is None else pg[sl]
                    dsts.append(self.g_tot_buf[key][pos])
                    srcs.append(g.t() if self.is_transposed[oi] else g)
                elif not self.has_padding[key]:
                    self.g_tot_buf[key][pos].zero_()
            if dsts:
                torch._foreach_copy_(dsts, srcs)

        # 3. Launch async FP32 `reduce_scatter_tensor` for every Muon shape bucket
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

        # 4. Run 8x-sharded `lm_head` AdamH Part 1 overlapped with Muon RS + Adam AR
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
            self.head_row_eq, self.head_priv_cols, self.head_valid_rows,
        )
        head_sc_work = dist.all_reduce(head_scalars, op=dist.ReduceOp.SUM, async_op=True) if use_dist else None

        # 5. Wait for Muon `reduce_scatter` + compute global `gnorm_muon`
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

        # 6. Finish `lm_head` AdamH Part 2 + launch async BF16 `all_gather_into_tensor`
        ag_works = []
        ag_srcs = []
        if head_sc_work is not None:
            head_sc_work.wait()
        head_bf16_sh = _adamh_sh2_c(self.head_sh, u_head_sh, head_scalars, lr_head_t, self.act_dtype).contiguous()
        if use_dist:
            ag_srcs.append(head_bf16_sh)
            ag_works.append(dist.all_gather_into_tensor(self.head_act_pad, head_bf16_sh, async_op=True))
        else:
            self.head_act_pad[:self.head_vocab].copy_(head_bf16_sh[:self.head_vocab])

        # 7. Run Polar-Express NorMuonH per bucket + launch async BF16 `all_gather_into_tensor`
        for key in self.groups:
            d_out, d_in, mult_val = key
            lr_grp_t = self._sched_gpu[self._mult_to_slot[mult_val]]
            fn = _muon_shard_c_col if d_out < d_in else _muon_shard_c_row
            newP_bf16_sh = fn(
                self.P_sh[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key],
                clip_muon, mom_t, lr_grp_t, v_alpha_muon, bc2_muon, self.act_dtype,
            ).contiguous()
            if use_dist:
                ag_srcs.append(newP_bf16_sh)
                ag_works.append(dist.all_gather_into_tensor(self.w_act_tot[key], newP_bf16_sh, async_op=True))
            else:
                self.w_act_tot[key].copy_(newP_bf16_sh)

        # 8. Clip `(emb, [ve], other_adam)` + step fused `AdamW` overlapped with `ag_works`
        if adam_work is not None:
            adam_work.wait()
        clip_norms = torch._foreach_norm(self._adam_clip_slices)
        for sl, n in zip(self._adam_clip_slices, clip_norms):
            sl.mul_(torch.clamp(self.mgn / n.clamp(min=1e-12), max=1.0))
        stats["gnorm_emb"] = clip_norms[0]
        if len(clip_norms) == 3:
            stats["gnorm_ve"] = clip_norms[1]
        stats["gnorm_adam"] = clip_norms[-1]

        lr_rat_clamped = max(0.0, min(1.0, float(lr_ratio)))
        for grp in self.adam.param_groups:
            grp["lr"] = float(adam_lr) * float(grp.get("lr_scale", 1.0))
            grp["betas"] = (self.b1, b2_head_eff)
            if grp.get("is_emb_adamc", False):
                grp["weight_decay"] = float(grp.get("base_wd", 0.0)) * lr_rat_clamped
        self.adam.step()

        for wk in ag_works:
            wk.wait()
        if self.head_surf_rows is not None and not getattr(self.model, "_head_surface_folded", False):
            import lexical as LEX
            LEX.fold_surface_rows_(self.head_act, self.head_surf_rows)
        if self._wb_dsts:
            torch._foreach_copy_(self._wb_dsts, self._wb_srcs)
        return stats
