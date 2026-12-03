"""8x ZeRO-1 Hopper SM90 Optimizer Engine (`InklingZero1MuonH`) for `Inkling2MoE` & Dense `Inkling 2 Mini`.

Combines the official `Inkling 2 Mini` Hyperball `MuonH` / `AdamH` / `Adam` parameter partition with the `#1`
speedrun ZeRO-1 SM90 engine:
  1. Canonical-Shape ZeRO-1 True-Axis PolarExpress `NorMuonH` across all 2D `Block` matrices AND all `216`
     individual 2D MoE expert slices (`w_gate_exp[e]`, `w_up_exp[e]`, `w_down_exp[e]`, `216 / 8 = 27` slices/GPU,
     `0` shard padding on the `(768, 1024)` expert bucket!).
  2. 8x ZeRO-1 Sharded `lm_head` Global-Frobenius `AdamH` (`[4096, 1024]`/rank, L2-resident on H100), consuming
     pre-backward async FP32 `reduce_scatter_tensor` launched inside `FusedDenseBF16CE.forward`.
  3. Zero-Copy Flat `adam_flat_buf` (`p.grad = flat_view`) + 2-Slice `(emb, trunk_adam)` Global-Norm Clip + Fused
     `AdamW` over `embed.weight` (`embed_wd`), 1D RMSNorm/L2-clip scales, BlockAttnRes/MessageGate queries, 4-tap
     causal `sconv` weights, and per-pass MoE `router_weight`.
  4. Decoupled `(alpha_trunk, alpha_head)` Spherical-Reprojected Cooldown SWA (`update_swa`, `sync_swa_to_model`,
     `restore_final_to_model`).
"""
import math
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


def norm_preserving(P: torch.Tensor, U: torch.Tensor, lr, r_mult) -> torch.Tensor:
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * (pn * r_mult)


def _muon_shard_step_row(
    P_sh, g_raw_sh, buf_sh, v_buf_sh, lr_mult_sh, clip_coef, mom, lr, r_mult, v_alpha, bc2, act_dtype: torch.dtype
):
    """True-Axis NorMuonH shard step for `d_out >= d_in` (`v_dim = -1`) with Krajewski LR mult & radius schedule."""
    g_sh = g_raw_sh.float() * clip_coef
    has_g = g_sh.square().sum(dim=(-2, -1), keepdim=True) > 0.0
    buf_cand = buf_sh * mom + g_sh
    buf_sh.copy_(torch.where(has_g, buf_cand, buf_sh))
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-1, keepdim=True)
    v_cand = torch.lerp(v_buf_sh, v_mean, v_alpha)
    v_buf_sh.copy_(torch.where(has_g, v_cand, v_buf_sh))
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = torch.where(has_g, norm_preserving(P_sh, O_eq, lr * lr_mult_sh, r_mult), P_sh)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _muon_shard_step_col(
    P_sh, g_raw_sh, buf_sh, v_buf_sh, lr_mult_sh, clip_coef, mom, lr, r_mult, v_alpha, bc2, act_dtype: torch.dtype
):
    """True-Axis NorMuonH shard step for `d_out < d_in` (`v_dim = -2`) with Krajewski LR mult & radius schedule."""
    g_sh = g_raw_sh.float() * clip_coef
    has_g = g_sh.square().sum(dim=(-2, -1), keepdim=True) > 0.0
    buf_cand = buf_sh * mom + g_sh
    buf_sh.copy_(torch.where(has_g, buf_cand, buf_sh))
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-2, keepdim=True)
    v_cand = torch.lerp(v_buf_sh, v_mean, v_alpha)
    v_buf_sh.copy_(torch.where(has_g, v_cand, v_buf_sh))
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = torch.where(has_g, norm_preserving(P_sh, O_eq, lr * lr_mult_sh, r_mult), P_sh)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _adamh_sharded_part1(
    W_sh, g_sh, mu_sh, nu_sh, clip_coef, b1: float, one_m_b2_t, bc1, bc2, eps: float,
    row_eq_pow: float = 0.0, row_eq_dim: int = 0,
):
    gf = g_sh.float() * clip_coef
    mu_sh.lerp_(gf, 1.0 - b1)
    nu_sh.lerp_(gf * gf, one_m_b2_t)
    u_sh = (mu_sh / bc1) / ((nu_sh / bc2).sqrt() + eps)
    if row_eq_pow > 0.0 and row_eq_dim > 0:
        u_priv = u_sh[:, :row_eq_dim]
        has_priv = u_priv.square().sum(dim=-1, keepdim=True) > 0.0
        r_rms = W_sh[:, :row_eq_dim].square().mean(dim=-1, keepdim=True).clamp(min=1e-12).sqrt()
        mean_r = r_rms.mean().clamp(min=1e-12)
        eq = torch.where(has_priv, (mean_r / r_rms).pow(row_eq_pow).clamp(0.5, 2.5), torch.ones_like(r_rms))
        u_sh = torch.cat((u_priv * eq, u_sh[:, row_eq_dim:]), dim=-1) if row_eq_dim < W_sh.shape[1] else (u_priv * eq)
    wf = W_sh.double()
    uf = u_sh.double()
    scalars = torch.stack((uf.square().sum(), (wf * uf).sum(), wf.square().sum()))
    return u_sh, scalars


def _adamh_sharded_part2(W_sh, u_sh, scalars_tot, lr, r_mult, act_dtype: torch.dtype):
    u_sq = scalars_tot[0]
    wu_dot = scalars_tot[1]
    w_sq = scalars_tot[2]
    pn = w_sq.clamp(min=1e-24).sqrt()
    un = u_sq.clamp(min=1e-20).sqrt()
    alpha = lr.double() * pn / un
    new_sq = (w_sq - 2.0 * alpha * wu_dot + alpha * alpha * u_sq).clamp(min=1e-24)
    scale = ((pn * r_mult.double()) / new_sq.sqrt()).float()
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
    try:
        torch._dynamo.config.recompile_limit = max(64, int(torch._dynamo.config.recompile_limit))
    except Exception:
        pass
    _muon_shard_c_row = torch.compile(_muon_shard_step_row, **kw)
    _muon_shard_c_col = torch.compile(_muon_shard_step_col, **kw)
    _adamh_sh1_c = torch.compile(_adamh_sharded_part1, **kw)
    _adamh_sh2_c = torch.compile(_adamh_sharded_part2, **kw)


enable_compiled_helpers = compile_optim_helpers


class InklingZero1MuonH:
    """8x ZeRO-1 Canonical-Bucket PE-NorMuonH + Sharded `lm_head` AdamH + Flat AdamW + Spherical Cooldown SWA."""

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
        embed_wd: float = 0.0,
        head_row_eq: float = 0.0,
    ):
        self.model = model
        self.rank, self.world = int(rank), int(world)
        self.m_target = float(momentum)
        self.b1 = float(beta1)
        self.b2 = float(beta2)
        self.muon_b2 = float(muon_beta2)
        self.horizon_b2 = bool(horizon_b2)
        self.eps = float(eps)
        self.mgn = float(max_grad_norm)
        self.mom_warm_steps = int(mom_warm_steps)
        self.embed_wd = float(embed_wd)
        self.head_row_eq = max(0.0, float(head_row_eq))

        dev = model.embed.weight.device
        self.dev = dev
        self.act_dtype = (
            torch.bfloat16
            if (dev.type == "cuda" or os.environ.get("NANOTB_CPU_BF16_TEST") == "1")
            else torch.float32
        )

        # ------------------------------------------------------------------ 1. Partition model parameters cleanly
        # Every 2D matrix inside `model.layers` + every 2D expert slice in `(w_gate_exp, w_up_exp, w_down_exp)` -> MuonH
        # `model.lm_head.weight` -> 8x ZeRO-1 Sharded AdamH
        # `model.embed.weight` + 1D norms/scales/queries + 3D sconv/queries + MoE `router_weight` -> Flat AdamW
        #
        # `muon_slices`: list of `(param, expert_idx_or_None, is_transposed)`
        # `batch_transfers`: per-group list of `(param, start_pos_in_group, count_or_None, is_transposed_last2)`
        # so 3D expert stacks `[E, I_e, D]` / `[E, D, I_e]` copy in ONE batched op per layer instead of E loops!
        self.muon_param_objs = []
        muon_param_ids = set()
        self.muon_slices = []
        self.muon_slice_lr_mult = []
        self.groups = {}
        self.batch_transfers = {}

        def _register_2d_param(p: torch.nn.Parameter, lr_mult: float = 1.0):
            assert p.ndim == 2
            r, c = int(p.shape[0]), int(p.shape[1])
            is_tr = r > c
            key = (c, r) if is_tr else (r, c)
            idx = len(self.muon_slices)
            self.muon_slices.append((p, None, is_tr))
            self.muon_slice_lr_mult.append(float(lr_mult))
            grp = self.groups.setdefault(key, [])
            pos = len(grp)
            grp.append(idx)
            self.batch_transfers.setdefault(key, []).append((p, pos, None, is_tr))
            if id(p) not in muon_param_ids:
                muon_param_ids.add(id(p))
                self.muon_param_objs.append(p)

        def _register_3d_expert_stack(p: torch.nn.Parameter, lr_mult: float = 1.0):
            assert p.ndim == 3
            E_cnt, r, c = int(p.shape[0]), int(p.shape[1]), int(p.shape[2])
            is_tr = r > c
            key = (c, r) if is_tr else (r, c)
            grp = self.groups.setdefault(key, [])
            pos0 = len(grp)
            for e in range(E_cnt):
                idx = len(self.muon_slices)
                self.muon_slices.append((p, e, is_tr))
                self.muon_slice_lr_mult.append(float(lr_mult))
                grp.append(idx)
            self.batch_transfers.setdefault(key, []).append((p, pos0, E_cnt, is_tr))
            if id(p) not in muon_param_ids:
                muon_param_ids.add(id(p))
                self.muon_param_objs.append(p)

        for blk in model.layers:
            for name, p in blk.named_parameters():
                if p.ndim == 2 and not getattr(p, "_no_muon", False):
                    _register_2d_param(p, lr_mult=1.0)
            if getattr(blk, "use_moe", False) and getattr(blk, "moe", None) is not None:
                moe = blk.moe
                # Krajewski et al. ICML 2024 / `sr-20@174e8480`: scale routed-expert Muon step by `(visits_per_tok)**0.30`
                # (`0.75**0.30 = 0.917x` on 3-pass Core experts, `0.25**0.30 = 0.660x` on 1-pass Coda experts)
                visit_frac = min(1.0, float(moe.n_router_passes * moe.K) / max(1.0, float(moe.E)))
                exp_lr_mult = visit_frac ** 0.30
                _register_3d_expert_stack(moe.w_gate_exp, lr_mult=exp_lr_mult)
                _register_3d_expert_stack(moe.w_up_exp, lr_mult=exp_lr_mult)
                _register_3d_expert_stack(moe.w_down_exp, lr_mult=exp_lr_mult)

        self.P_sh = {}
        self.buf_sh = {}
        self.v_bufs = {}
        self.valid_mask_sh = {}
        self.lr_mult_sh = {}
        self.has_padding = {}
        self.w_act_tot = {}
        self.g_tot_buf = {}
        self.g_sh_buf = {}
        self.padded_idx = {}

        for key, idx in self.groups.items():
            d_out, d_in = key
            v_shape_2d = (1, d_in) if d_out < d_in else (d_out, 1)
            cnt = len(idx)
            per = (cnt + self.world - 1) // self.world if self.world > 1 else cnt
            tot = per * self.world if self.world > 1 else cnt
            p_idx = idx + [idx[0]] * (tot - cnt)
            self.padded_idx[key] = p_idx
            self.has_padding[key] = (tot != cnt)

            s0, s1 = (self.rank * per, (self.rank + 1) * per) if self.world > 1 else (0, cnt)
            self.P_sh[key] = torch.stack(
                [self._canon_slice_fp32(p_idx[k]) for k in range(s0, s1)]
            ).contiguous()
            self.buf_sh[key] = torch.zeros_like(self.P_sh[key])
            self.v_bufs[key] = torch.zeros((per,) + v_shape_2d, dtype=torch.float32, device=dev)
            vm = [1.0 if (s0 + k) < cnt else 0.0 for k in range(per)]
            lm = [self.muon_slice_lr_mult[p_idx[k]] if (s0 + k) < cnt else 0.0 for k in range(per)]
            self.valid_mask_sh[key] = torch.tensor(vm, dtype=torch.float32, device=dev).view(per, 1, 1)
            self.lr_mult_sh[key] = torch.tensor(lm, dtype=torch.float32, device=dev).view(per, 1, 1)

            self.w_act_tot[key] = torch.stack(
                [self._canon_slice_fp32(p_idx[k]).to(self.act_dtype) for k in range(tot)]
            ).contiguous()
            self.g_tot_buf[key] = torch.zeros((tot, d_out, d_in), dtype=torch.float32, device=dev)
            self.g_sh_buf[key] = torch.zeros((per, d_out, d_in), dtype=torch.float32, device=dev)

        # ------------------------------------------------------------------ 2. 8x Sharded `lm_head` Global-Frob AdamH
        self.head = model.lm_head.weight
        V, D = self.head.shape
        self.head_vocab = int(V)
        self.head_per_rank = (V + self.world - 1) // self.world if self.world > 1 else V
        self.head_vocab_pad = self.head_per_rank * self.world if self.world > 1 else V
        self.head_r0 = self.rank * self.head_per_rank if self.world > 1 else 0
        self.head_r1 = min(V, self.head_r0 + self.head_per_rank)
        self.head_valid_rows = max(0, self.head_r1 - self.head_r0)
        self.head_has_pad = (self.head_vocab_pad != V)

        self.head_act_pad = torch.zeros((self.head_vocab_pad, D), dtype=self.act_dtype, device=dev)
        self.head_act_pad[:V].copy_(self.head.detach().to(self.act_dtype))
        self.head_act = self.head_act_pad[:V]
        hsr_init = getattr(model, "head_surface_rows", None)
        if hsr_init is not None:
            import lexical as LEX
            LEX.zero_non_owner_(self.head, hsr_init)
            LEX.fold_surface_rows_(self.head_act, hsr_init)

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

        # ------------------------------------------------------------------ 3. Flat AdamW (`emb` + trunk 1D/3D + two-timescale `router_weight`)
        self.emb = model.embed.weight
        router_params = [
            blk.moe.router_weight
            for blk in model.layers
            if getattr(blk, "use_moe", False) and getattr(blk, "moe", None) is not None
        ]
        router_ids = {id(p) for p in router_params}
        special_ids = muon_param_ids | {id(self.head), id(self.emb)} | router_ids
        trunk_adam = [p for p in model.parameters() if id(p) not in special_ids]

        # Borkar two-timescale MoE router LR (`sr-20@174e8480` / `#c932312`): `router_weight` has row RMS `0.01/sqrt(D)`
        # so unscaled `adam_lr = 0.008` jumps `0.256 rad/step` (`32x` faster than `router_bias`!). Scaling by
        # `1.25 / sqrt(D)` (`0.0391x` at `D=1024`) keeps angular step matched to loss-free `router_bias` tracking.
        router_lr_scale = 1.25 / math.sqrt(max(1.0, float(D)))
        self._adam_groups_spec = [
            {"params": [self.emb], "lr": 0.0, "lr_scale": 1.0, "base_wd": self.embed_wd, "weight_decay": self.embed_wd},
            {"params": trunk_adam, "lr": 0.0, "lr_scale": 1.0, "base_wd": 0.0, "weight_decay": 0.0},
        ]
        if router_params:
            self._adam_groups_spec.append(
                {"params": router_params, "lr": 0.0, "lr_scale": router_lr_scale, "base_wd": 0.0, "weight_decay": 0.0}
            )
        self.adam_params = [self.emb] + trunk_adam + router_params
        self.adam_flat_numel = sum(p.numel() for p in self.adam_params)
        self.adam_flat_buf = torch.zeros(self.adam_flat_numel, dtype=torch.float32, device=dev)
        self._adam_flat_views = []
        off = 0
        for p in self.adam_params:
            assert p.dtype == torch.float32, f"Expected float32 Adam param, got {p.dtype}"
            n = p.numel()
            fv = self.adam_flat_buf[off:off + n].view_as(p)
            self._adam_flat_views.append(fv)
            p.grad = fv
            off += n
        emb_n = self.emb.numel()
        trunk_n = sum(p.numel() for p in trunk_adam)
        self._adam_clip_slices = [self.adam_flat_buf[:emb_n], self.adam_flat_buf[emb_n:emb_n + trunk_n]]
        if router_params:
            self._adam_clip_slices.append(self.adam_flat_buf[emb_n + trunk_n:])

        n_all = sum(p.numel() for p in model.parameters())
        n_part = (
            sum(p.numel() for p in self.muon_param_objs)
            + self.head.numel()
            + sum(p.numel() for p in self.adam_params)
        )
        assert n_part == n_all, f"Parameter accounting mismatch in InklingZero1MuonH: {n_part} != {n_all}"

        # Keep forward Muon + lm_head weights in `act_dtype` during training so `.to(dt)` in Block/MoE is a 0-byte no-op!
        self._demote_muon_and_head_to_act_dtype()
        self._init_adam()

        self.swa_n = 0
        self.swa_P_sh = None
        self.swa_head_sh = None
        self.swa_adam = None
        self.swa_late_n = 0
        self.swa_late_P_sh = None
        self.swa_late_head_sh = None
        self.swa_late_adam = None
        self.anchor_P_sh = None
        self.anchor_head_sh = None
        self.anchor_adam = None
        self.pema_n = 0
        self.pema_P_sh = None
        self.pema_head_sh = None
        self.pema_adam = None
        self._final_adam_backup = None

    def _row_eq_dim(self) -> int:
        if self.head_row_eq <= 0.0:
            return 0
        D = int(self.head.shape[1])
        return (D // 2) if getattr(self.model, "head_surface_rows", None) is not None else D

    @torch.no_grad()
    def _fold_head_if_dual_surface(self, mat: torch.Tensor):
        hsr = getattr(self.model, "head_surface_rows", None)
        if hsr is not None:
            import lexical as LEX
            LEX.fold_surface_rows_(mat, hsr)

    def _canon_slice_fp32(self, slice_idx: int) -> torch.Tensor:
        p, e_idx, is_tr = self.muon_slices[slice_idx]
        t = p.detach() if e_idx is None else p.detach()[e_idx]
        t = t.t() if is_tr else t
        return t.float().clone()

    @torch.no_grad()
    def _demote_muon_and_head_to_act_dtype(self):
        if self.act_dtype == torch.float32:
            return
        for key, transfers in self.batch_transfers.items():
            w_tot = self.w_act_tot[key]
            for p, pos0, cnt, is_tr in transfers:
                if cnt is None:
                    src = w_tot[pos0].t() if is_tr else w_tot[pos0]
                else:
                    seg = w_tot[pos0:pos0 + cnt]
                    src = seg.transpose(-2, -1) if is_tr else seg
                p.grad = None
                p.data = src.contiguous().clone()
        self.head.grad = None
        self.head.data = self.head_act[:self.head_vocab].contiguous().clone()

    @torch.no_grad()
    def promote_model_to_fp32(self):
        for p in self.muon_param_objs:
            if p.dtype != torch.float32:
                p.grad = None
                p.data = p.data.float()
        if self.head.dtype != torch.float32:
            self.head.grad = None
            self.head.data = self.head.data.float()

    def _init_adam(self):
        self.adam = torch.optim.AdamW(
            [dict(g) for g in self._adam_groups_spec],
            betas=(self.b1, self.b2),
            eps=1e-8,
            weight_decay=0.0,
            fused=torch.cuda.is_available() and self.dev.type == "cuda",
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
            _ = fn(p_tmp, g_tmp, b_tmp, v_tmp, self.lr_mult_sh[key], one, mom, zero, one, va, one, self.act_dtype)
        h_tmp = self.head_sh.clone()
        gh_tmp = torch.zeros_like(self.g_head_sh)
        hm_tmp = torch.zeros_like(self.h_mu_sh)
        hn_tmp = torch.zeros_like(self.h_nu_sh)
        u_tmp, sc_tmp = _adamh_sh1_c(
            h_tmp, gh_tmp, hm_tmp, hn_tmp, one, self.b1, omb2, one, one, self.eps, self.head_row_eq, self._row_eq_dim()
        )
        _ = _adamh_sh2_c(h_tmp, u_tmp, sc_tmp, zero, one, self.act_dtype)

    @torch.no_grad()
    def reset_from_model(self):
        """Re-captures exact FP32 master weights from `model` (used right after 1-step synthetic OOM preflight)."""
        hsr = getattr(self.model, "head_surface_rows", None)
        if hsr is not None:
            import lexical as LEX
            LEX.zero_non_owner_(self.head, hsr)
        for key in self.groups:
            per = self.P_sh[key].shape[0]
            p_idx = self.padded_idx[key]
            s0 = self.rank * per if self.world > 1 else 0
            for k in range(per):
                self.P_sh[key][k].copy_(self._canon_slice_fp32(p_idx[s0 + k]))
            for k, sl_i in enumerate(p_idx):
                self.w_act_tot[key][k].copy_(self._canon_slice_fp32(sl_i).to(self.act_dtype))
            self.buf_sh[key].zero_()
            self.v_bufs[key].zero_()
            self.g_tot_buf[key].zero_()
            self.g_sh_buf[key].zero_()

        self.head_act_pad.zero_()
        self.head_act_pad[:self.head_vocab].copy_(self.head.detach().to(self.act_dtype))
        self._fold_head_if_dual_surface(self.head_act)
        self.head_sh.zero_()
        if self.head_valid_rows > 0:
            self.head_sh[:self.head_valid_rows].copy_(self.head.detach()[self.head_r0:self.head_r1].float())
        self.h_mu_sh.zero_()
        self.h_nu_sh.zero_()
        self.g_head_sh.zero_()

        self._demote_muon_and_head_to_act_dtype()
        self.adam_flat_buf.zero_()
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            p.grad = fv
        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0
        self._init_adam()
        self.clear_swa()

    @torch.no_grad()
    def zero_grads(self):
        for p in self.muon_param_objs:
            p.grad = None
        self.head.grad = None
        self.adam_flat_buf.zero_()
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                p.grad = fv

    def _write_canonical_tensor_to_model(self, key, src_tensor: torch.Tensor):
        for p, pos0, cnt, is_tr in self.batch_transfers[key]:
            if cnt is None:
                mat = src_tensor[pos0].t() if is_tr else src_tensor[pos0]
                p.copy_(mat)
            else:
                seg = src_tensor[pos0:pos0 + cnt]
                p.copy_(seg.transpose(-2, -1) if is_tr else seg)

    @torch.no_grad()
    def sync_fp32_to_model(self):
        """Promotes `model` to FP32 and gathers sharded FP32 master trunk, MoE experts, and `lm_head`."""
        self.promote_model_to_fp32()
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
            self._write_canonical_tensor_to_model(key, src)

        V, D = self.head_vocab, self.head.shape[1]
        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_head, self.head_sh)
            self.head.copy_(full_head[:V])
        else:
            self.head.copy_(self.head_sh[:V])
        self._fold_head_if_dual_surface(self.head)
        self.model.mark_weights_dirty()

    @torch.no_grad()
    def update_pema(self, gamma: float = 6.94):
        """Zero-communication shard-local FP32 Continuous-Time EDM2 Power-EMA (`Karras et al. 2024`)."""
        if self.pema_n == 0 or self.pema_P_sh is None:
            self.pema_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.pema_head_sh = self.head_sh.detach().clone()
            self.pema_adam = [p.detach().float().clone() for p in self.adam_params]
            self.pema_n = 1
        else:
            self.pema_n += 1
            beta_p = (1.0 - 1.0 / float(self.pema_n)) ** (float(gamma) + 1.0)
            alpha_p = max(0.0, min(1.0, 1.0 - beta_p))
            for k, acc in self.pema_P_sh.items():
                acc.lerp_(self.P_sh[k], alpha_p)
            self.pema_head_sh.lerp_(self.head_sh, alpha_p)
            for acc, p in zip(self.pema_adam, self.adam_params):
                acc.lerp_(p.detach().float(), alpha_p)

    @torch.no_grad()
    def sync_pema_to_model(self, alpha_trunk: float = 1.0, alpha_head: float = 1.0) -> bool:
        """Gathers `(1 - alpha) * final + alpha * PEMA` with exact Frobenius reprojection onto final norms."""
        if self.pema_n <= 0 or self.pema_P_sh is None:
            return False
        a_tr, a_hd = float(alpha_trunk), float(alpha_head)
        self.promote_model_to_fp32()
        if self._final_adam_backup is None:
            self._final_adam_backup = [p.detach().clone() for p in self.adam_params]
        use_dist = dist.is_initialized() and self.world > 1

        for key, idx in self.groups.items():
            cnt = len(idx)
            fin_sh = self.P_sh[key]
            if abs(a_tr) < 1e-7:
                proj_sh = fin_sh
            else:
                mix_sh = fin_sh * (1.0 - a_tr) + self.pema_P_sh[key] * a_tr
                fin_n = fin_sh.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1)
                mix_n = mix_sh.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1e-12)
                proj_sh = mix_sh * (fin_n / mix_n)
            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(full_fp32, proj_sh)
                src = full_fp32[:cnt]
            else:
                src = proj_sh[:cnt]
            self._write_canonical_tensor_to_model(key, src)

        V, D = self.head_vocab, self.head.shape[1]
        if abs(a_hd) < 1e-7:
            proj_head_sh = self.head_sh
        else:
            mix_h = self.head_sh * (1.0 - a_hd) + self.pema_head_sh * a_hd
            sq_pair = torch.stack((self.head_sh.double().square().sum(), mix_h.double().square().sum()))
            if use_dist:
                dist.all_reduce(sq_pair, op=dist.ReduceOp.SUM)
            h_scale = (sq_pair[0].clamp(min=1e-24).sqrt() / sq_pair[1].clamp(min=1e-24).sqrt()).float()
            proj_head_sh = mix_h * h_scale

        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_head, proj_head_sh)
            self.head.copy_(full_head[:V])
        else:
            self.head.copy_(proj_head_sh[:V])
        self._fold_head_if_dual_surface(self.head)

        for p_i, (p, acc_p, bak) in enumerate(zip(self.adam_params, self.pema_adam, self._final_adam_backup)):
            a_cur = a_hd if p_i == 0 else a_tr
            if abs(a_cur) < 1e-7:
                p.copy_(bak)
            else:
                p.copy_((bak.float() * (1.0 - a_cur) + acc_p * a_cur).to(p.dtype))
        self.model.mark_weights_dirty()
        return True

    @torch.no_grad()
    def update_swa(self, update_late: bool = False):
        """Zero-communication ZeRO-1 shard-local FP32 Dual-Horizon Cooldown SWA + BEMA Anchor."""
        if self.swa_n == 0 or self.swa_P_sh is None:
            self.anchor_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.anchor_head_sh = self.head_sh.detach().clone()
            self.anchor_adam = [p.detach().float().clone() for p in self.adam_params]
            self.swa_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.swa_head_sh = self.head_sh.detach().clone()
            self.swa_adam = [p.detach().float().clone() for p in self.adam_params]
            self.swa_n = 1
        else:
            self.swa_n += 1
            alpha = 1.0 / float(self.swa_n)
            for k, acc in self.swa_P_sh.items():
                acc.lerp_(self.P_sh[k], alpha)
            self.swa_head_sh.lerp_(self.head_sh, alpha)
            for acc, p in zip(self.swa_adam, self.adam_params):
                acc.lerp_(p.detach().float(), alpha)

        if update_late:
            if self.swa_late_n == 0 or self.swa_late_P_sh is None:
                self.swa_late_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
                self.swa_late_head_sh = self.head_sh.detach().clone()
                self.swa_late_adam = [p.detach().float().clone() for p in self.adam_params]
                self.swa_late_n = 1
            else:
                self.swa_late_n += 1
                alpha_l = 1.0 / float(self.swa_late_n)
                for k, acc in self.swa_late_P_sh.items():
                    acc.lerp_(self.P_sh[k], alpha_l)
                self.swa_late_head_sh.lerp_(self.head_sh, alpha_l)
                for acc, p in zip(self.swa_late_adam, self.adam_params):
                    acc.lerp_(p.detach().float(), alpha_l)

    @torch.no_grad()
    def sync_blend_to_model(
        self,
        trunk_w: tuple = (1.0, 0.0, 0.0, 0.0),
        head_w: tuple = (1.0, 0.0, 0.0, 0.0),
    ) -> bool:
        """Gathers general `(w_final, w_broad, w_late, w_anchor)` SWA/BEMA weights with exact Frobenius reprojection."""
        if self.swa_n <= 0 or self.swa_P_sh is None:
            return False
        wf_t, wb_t, wl_t, wa_t = (float(x) for x in trunk_w)
        wf_h, wb_h, wl_h, wa_h = (float(x) for x in head_w)
        if abs(wl_t) > 0.0 and self.swa_late_P_sh is None:
            wb_t += wl_t
            wl_t = 0.0
        if abs(wl_h) > 0.0 and self.swa_late_head_sh is None:
            wb_h += wl_h
            wl_h = 0.0

        self.promote_model_to_fp32()
        if self._final_adam_backup is None:
            self._final_adam_backup = [p.detach().clone() for p in self.adam_params]
        use_dist = dist.is_initialized() and self.world > 1

        is_pure_final_t = (abs(wf_t - 1.0) < 1e-7 and abs(wb_t) < 1e-7 and abs(wl_t) < 1e-7 and abs(wa_t) < 1e-7)
        for key, idx in self.groups.items():
            cnt = len(idx)
            fin_sh = self.P_sh[key]
            if is_pure_final_t:
                proj_sh = fin_sh
            else:
                mix_sh = fin_sh * wf_t + self.swa_P_sh[key] * wb_t
                if abs(wl_t) > 0.0:
                    mix_sh = mix_sh + self.swa_late_P_sh[key] * wl_t
                if abs(wa_t) > 0.0 and self.anchor_P_sh is not None:
                    mix_sh = mix_sh + self.anchor_P_sh[key] * wa_t
                fin_n = fin_sh.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1)
                mix_n = mix_sh.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1e-12)
                proj_sh = mix_sh * (fin_n / mix_n)
            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(full_fp32, proj_sh)
                src = full_fp32[:cnt]
            else:
                src = proj_sh[:cnt]
            self._write_canonical_tensor_to_model(key, src)

        V, D = self.head_vocab, self.head.shape[1]
        is_pure_final_h = (abs(wf_h - 1.0) < 1e-7 and abs(wb_h) < 1e-7 and abs(wl_h) < 1e-7 and abs(wa_h) < 1e-7)
        if is_pure_final_h:
            proj_head_sh = self.head_sh
        else:
            mix_h = self.head_sh * wf_h + self.swa_head_sh * wb_h
            if abs(wl_h) > 0.0:
                mix_h = mix_h + self.swa_late_head_sh * wl_h
            if abs(wa_h) > 0.0 and self.anchor_head_sh is not None:
                mix_h = mix_h + self.anchor_head_sh * wa_h
            sq_pair = torch.stack((self.head_sh.double().square().sum(), mix_h.double().square().sum()))
            if use_dist:
                dist.all_reduce(sq_pair, op=dist.ReduceOp.SUM)
            h_scale = (sq_pair[0].clamp(min=1e-24).sqrt() / sq_pair[1].clamp(min=1e-24).sqrt()).float()
            proj_head_sh = mix_h * h_scale

        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_head, proj_head_sh)
            self.head.copy_(full_head[:V])
        else:
            self.head.copy_(proj_head_sh[:V])
        self._fold_head_if_dual_surface(self.head)

        for p_i, (p, acc_b, bak) in enumerate(zip(self.adam_params, self.swa_adam, self._final_adam_backup)):
            wf, wb, wl, wa = (wf_h, wb_h, wl_h, wa_h) if p_i == 0 else (wf_t, wb_t, wl_t, wa_t)
            if abs(wf - 1.0) < 1e-7 and abs(wb) < 1e-7 and abs(wl) < 1e-7 and abs(wa) < 1e-7:
                p.copy_(bak)
            else:
                mix_a = bak.float() * wf + acc_b * wb
                if abs(wl) > 0.0 and self.swa_late_adam is not None:
                    mix_a = mix_a + self.swa_late_adam[p_i] * wl
                if abs(wa) > 0.0 and self.anchor_adam is not None:
                    mix_a = mix_a + self.anchor_adam[p_i] * wa
                p.copy_(mix_a.to(p.dtype))
        self.model.mark_weights_dirty()
        return True

    @torch.no_grad()
    def sync_swa_to_model(self, alpha_trunk: float = 1.0, alpha_head: float = 1.0) -> bool:
        a_tr, a_hd = float(alpha_trunk), float(alpha_head)
        return self.sync_blend_to_model(
            trunk_w=(1.0 - a_tr, a_tr, 0.0, 0.0),
            head_w=(1.0 - a_hd, a_hd, 0.0, 0.0),
        )

    @torch.no_grad()
    def restore_final_to_model(self):
        if self._final_adam_backup is not None:
            for p, bak in zip(self.adam_params, self._final_adam_backup):
                p.copy_(bak)
        self.sync_fp32_to_model()

    @torch.no_grad()
    def clear_swa(self):
        self.swa_n = 0
        self.swa_P_sh = None
        self.swa_head_sh = None
        self.swa_adam = None
        self.swa_late_n = 0
        self.swa_late_P_sh = None
        self.swa_late_head_sh = None
        self.swa_late_adam = None
        self.anchor_P_sh = None
        self.anchor_head_sh = None
        self.anchor_adam = None
        self.pema_n = 0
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
        b2_cd_frac: float = 0.0,
        batch_mult: float = 1.0,
        wd_emb_scale: float = 1.0,
        r_mult: float = 1.0,
    ):
        self.t += 1
        stats = {}
        dev = self.dev
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"

        # 0. Momentum warmup/cooldown + second-moment beta2 cooldown (`Dremov et al. 2025`) + horizon-invariant b2
        eff_pow = max(0.25, float(batch_mult)) if self.horizon_b2 else 1.0
        c_b2 = max(0.0, min(1.0, float(b2_cd_frac)))
        cur_b2_head = self.b2 + (0.992 - self.b2) * c_b2
        cur_b2_muon = self.muon_b2 + (0.985 - self.muon_b2) * c_b2
        b2_head_eff = cur_b2_head ** eff_pow
        b2_muon_eff = cur_b2_muon ** eff_pow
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

        # 1. Zero-copy flat AdamW async all_reduce
        adam_work = None
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                if p.grad is not None:
                    fv.copy_(p.grad)
                p.grad = fv
        if use_dist:
            adam_work = dist.all_reduce(self.adam_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        # 2. Pack Muon 2D + batched 3D expert grads into exact FP32 `g_tot_buf`
        for key, transfers in self.batch_transfers.items():
            g_tot = self.g_tot_buf[key]
            if self.has_padding[key]:
                g_tot.zero_()
            dsts, srcs = [], []
            for p, pos0, cnt, is_tr in transfers:
                pg = p.grad
                if pg is not None:
                    if cnt is None:
                        dsts.append(g_tot[pos0])
                        srcs.append(pg.t() if is_tr else pg)
                    else:
                        dsts.append(g_tot[pos0:pos0 + cnt])
                        srcs.append(pg.transpose(-2, -1) if is_tr else pg)
                elif not self.has_padding[key]:
                    if cnt is None:
                        g_tot[pos0].zero_()
                    else:
                        g_tot[pos0:pos0 + cnt].zero_()
            if dsts:
                torch._foreach_copy_(dsts, srcs)

        # 3. Launch async FP32 Muon `reduce_scatter_tensor` per canonical shape bucket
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

        # 4. Overlap Window #1: Run 8x-sharded `lm_head` AdamH FIRST while Muon RS + Adam AR fly!
        if head_works_list:
            for wk in head_works_list:
                wk.wait()
            head_works_list.clear()
        if is_gloo and gW_full_or_pad is not None:
            self.g_head_sh.zero_()
            if self.head_valid_rows > 0:
                self.g_head_sh[:self.head_valid_rows].copy_(gW_full_or_pad[self.head_r0:self.head_r1])
        elif not use_dist and gW_full_or_pad is not None:
            if gW_full_or_pad.data_ptr() != self.g_head_sh.data_ptr():
                self.g_head_sh[:self.head_vocab].copy_(gW_full_or_pad[:self.head_vocab])
        elif gW_full_or_pad is None and self.head.grad is not None:
            # Fallback when standard PyTorch CE is used instead of `FusedDenseBF16CE` (e.g. CPU smoke test)
            gf = self.head.grad.float()
            hsr_fb = getattr(self.model, "head_surface_rows", None)
            if hsr_fb is not None:
                import lexical as LEX
                LEX.scatter_surface_grad_(gf, hsr_fb)
            if use_dist:
                dist.all_reduce(gf, op=dist.ReduceOp.AVG)
            self.g_head_sh.zero_()
            if self.head_valid_rows > 0:
                self.g_head_sh[:self.head_valid_rows].copy_(gf[self.head_r0:self.head_r1])

        sq_head = self.g_head_sh.float().square().sum()
        if use_dist:
            dist.all_reduce(sq_head, op=dist.ReduceOp.SUM)
        gnorm_head = sq_head.sqrt()
        stats["gnorm_head"] = gnorm_head
        clip_head = torch.clamp(self.mgn / gnorm_head.clamp(min=1e-12), max=1.0)

        u_head_sh, head_scalars = _adamh_sh1_c(
            self.head_sh, self.g_head_sh, self.h_mu_sh, self.h_nu_sh,
            clip_head, self.b1, one_m_b2_h, bc1_h, bc2_h, self.eps,
            self.head_row_eq, self._row_eq_dim(),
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

        # 6. Finish `lm_head` AdamH Part 2 + launch async `all_gather_into_tensor`
        ag_works = []
        ag_srcs = []
        if head_sc_work is not None:
            head_sc_work.wait()
        head_bf16_sh = _adamh_sh2_c(self.head_sh, u_head_sh, head_scalars, lr_t, r_mult_t, self.act_dtype).contiguous()
        if use_dist:
            ag_srcs.append(head_bf16_sh)
            ag_works.append(dist.all_gather_into_tensor(self.head_act_pad, head_bf16_sh, async_op=True))
        else:
            self.head_act_pad[:self.head_vocab].copy_(head_bf16_sh[:self.head_vocab])

        # 7. Run PolarExpress True-Axis NorMuonH per canonical bucket + async `all_gather_into_tensor`
        for key in self.groups:
            d_out, d_in = key
            fn = _muon_shard_c_col if d_out < d_in else _muon_shard_c_row
            newP_sh = fn(
                self.P_sh[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key], self.lr_mult_sh[key],
                clip_muon, mom_t, lr_t, r_mult_t, v_alpha_muon, bc2_muon, self.act_dtype,
            ).contiguous()
            if use_dist:
                ag_srcs.append(newP_sh)
                ag_works.append(dist.all_gather_into_tensor(self.w_act_tot[key], newP_sh, async_op=True))
            else:
                self.w_act_tot[key].copy_(newP_sh)

        # 8. Overlap Window #2: 2-slice `(emb, trunk_adam)` clip + fused AdamW overlapped with `ag_works`!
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
            grp["weight_decay"] = float(grp.get("base_wd", 0.0)) * float(wd_emb_scale)
        self.adam.step()

        # 9. Wait for `all_gather` + fold composite `SurfHead` on `head_act` + batched writeback into `model`
        for wk in ag_works:
            wk.wait()
        self._fold_head_if_dual_surface(self.head_act)
        wb_dsts, wb_srcs = [self.head], [self.head_act[:self.head_vocab]]
        for key, transfers in self.batch_transfers.items():
            w_tot = self.w_act_tot[key]
            for p, pos0, cnt, is_tr in transfers:
                wb_dsts.append(p)
                if cnt is None:
                    wb_srcs.append(w_tot[pos0].t() if is_tr else w_tot[pos0])
                else:
                    seg = w_tot[pos0:pos0 + cnt]
                    wb_srcs.append(seg.transpose(-2, -1) if is_tr else seg)
        torch._foreach_copy_(wb_dsts, wb_srcs)
        self.model.mark_weights_dirty()
        return stats
