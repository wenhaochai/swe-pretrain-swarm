"""8x ZeRO-1 Hopper SM90 Optimizer Engine (`ShardedInklingMuonH`) for Scaled Inkling 2 Mini + Group B Averaging.

Unified Area A9 Optimizer Stack (`#07bb46e`, `v9.2`):
  - **Part A v4 (`sr-54`, `sr54_comm_rs.py`)**: Reverse-layer bucketed FP32 `reduce_scatter_tensor` overlapped with
    `tot_m.backward()`, LPT bucket-balanced `8/8`-rank ZeRO-1 ownership (`5.07x -> 1.03x` RS bytes at `1.2B`, `0.0`-ULP
    Stock `rank_state_dict` bijection), single-layer `L0` tail bucket, and SM90 `64x64` `v4.b32` + `L1::evict_first` pack.
  - **Part B v7.3 (`sr-27`, `sr27_comm_ag.py`)**: EDF `Head-Last`/`Head-First` placement, shape-adaptive `Largest-First`
    (`< 384 MiB`) / `Attention-First` (`>= 384 MiB`), pre-`_MLP_POST` wait + split `bucket0_l0`/`bucket0_rest` SM90
    `v4.b32` unpack, coalesced `w_act_b2_slab`, lazy zero-allocation `ag_overlap=False` init, `TensorImpl::_version`
    C++ bump (`_bump_param_versions`), and cross-area `A6` (`sr41_mlp_packed`), `A7` (`mtp_kernels`), `A8`
    (`sr52_muon_ns` + `sr26_optim_elem`), `A10` (`sr43_sac_ckpt`), `A11` (`sr63_cuda_graphs`), and `A12` hooks.
  - **Part C v3.1 (`sr-36`, `sr36_zero1_adam.py`)**: 8x ZeRO-1 sharded `embed.weight` + `non_2d` AdamW/Adam (`-1.54 GB`/GPU
    at `1.2B`) on a dedicated `self._adam_stream` parallel to `PolarExpress` (`0` `main_stream` wait), 64B-aligned zero-copy
    `non_2d` `p.data` slab views (`300 -> 0` `_foreach_copy_`/step) with `_bump_adam_param_versions()`, SM90 Triton 2-group
    FP64 norm + fused clipped `AdamW`, coalesced `pg_adam` backward RS + AG, and isolated `pg_ctrl` scalar reductions.
"""
import gc
import math
import os
import torch
import torch.distributed as dist

import lexical as LEX
import sr54_comm_rs
from sr27_comm_ag import SR27AsyncAllGatherEngine, _bump_param_versions
from sr36_zero1_adam import ZeRO1AdamController, get_a9_process_groups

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


def norm_preserving(P: torch.Tensor, U: torch.Tensor, lr: torch.Tensor, pn_target=None) -> torch.Tensor:
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    tgt = pn if pn_target is None else pn_target
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * tgt


def _muon_shard_step_row(
    P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, fball_scale, act_dtype: torch.dtype
):
    """True-Axis NorMuonH shard step for `d_out >= d_in` (`v_dim = -1`) with FBall radius `pn_init * fball_scale`."""
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-1, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = norm_preserving(P_sh, O_eq, lr, pn_target=pn_init * fball_scale)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _muon_shard_step_col(
    P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, fball_scale, act_dtype: torch.dtype
):
    """True-Axis NorMuonH shard step for `d_out < d_in` (`v_dim = -2`) with FBall radius `pn_init * fball_scale`."""
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-2, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = norm_preserving(P_sh, O_eq, lr, pn_target=pn_init * fball_scale)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _muon_shard_step_row_wd(
    P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, wd: float, v_alpha, bc2, fball_scale, act_dtype: torch.dtype
):
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-1, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    un = torch.linalg.matrix_norm(O_eq, keepdim=True).clamp(min=1e-10)
    cap_n = pn_init * fball_scale
    newP = P_sh * (1.0 - lr * wd) - lr * O_eq * (cap_n / un)
    new_n = torch.linalg.matrix_norm(newP, keepdim=True).clamp(min=1e-10)
    scale = torch.clamp(cap_n / new_n, max=1.0) * torch.clamp((0.25 * pn_init) / new_n, min=1.0)
    newP = newP * scale
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _muon_shard_step_col_wd(
    P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, wd: float, v_alpha, bc2, fball_scale, act_dtype: torch.dtype
):
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-2, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    un = torch.linalg.matrix_norm(O_eq, keepdim=True).clamp(min=1e-10)
    cap_n = pn_init * fball_scale
    newP = P_sh * (1.0 - lr * wd) - lr * O_eq * (cap_n / un)
    new_n = torch.linalg.matrix_norm(newP, keepdim=True).clamp(min=1e-10)
    scale = torch.clamp(cap_n / new_n, max=1.0) * torch.clamp((0.25 * pn_init) / new_n, min=1.0)
    newP = newP * scale
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _adamh_sharded_part1(
    W_sh, g_sh, mu_sh, nu_sh, clip_coef, b1: float, one_m_b2_t, bc1, bc2, eps: float,
    row_eq_scale: float = 0.0, r0_priv: float = 1.0, s_eq: int = 0, valid_mask=None,
):
    """Fused sharded AdamH part 1: updates local `(mu, nu)` + optional RowEq-AdamH + 3 FP64 scalars."""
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


def _adamh_sharded_part2_wd(W_sh, u_sh, scalars_tot, lr, head_pn_init: float, head_wd: float, act_dtype: torch.dtype):
    u_sq = scalars_tot[0]
    wu_dot = scalars_tot[1]
    w_sq = scalars_tot[2]
    un = u_sq.clamp(min=1e-20).sqrt()
    lr_d = lr.double()
    decay = 1.0 - lr_d * float(head_wd)
    alpha = lr_d * float(head_pn_init) / un
    new_sq = (decay * decay * w_sq - 2.0 * decay * alpha * wu_dot + alpha * alpha * u_sq).clamp(min=1e-24)
    new_n = new_sq.sqrt()
    cap_sc = torch.clamp(float(head_pn_init) / new_n, max=1.0)
    flr_sc = torch.clamp((0.25 * float(head_pn_init)) / new_n, min=1.0)
    scale_f = (cap_sc * flr_sc).float()
    decay_f = float(decay)
    alpha_f = alpha.float()
    newW = (W_sh * decay_f - alpha_f * u_sh) * scale_f
    W_sh.copy_(newW)
    return newW.to(act_dtype)


_muon_shard_c_row = _muon_shard_step_row
_muon_shard_c_col = _muon_shard_step_col
_muon_shard_c_row_wd = _muon_shard_step_row_wd
_muon_shard_c_col_wd = _muon_shard_step_col_wd
_adamh_sh1_c = _adamh_sharded_part1
_adamh_sh2_c = _adamh_sharded_part2
_adamh_sh2_wd_c = _adamh_sharded_part2_wd


def compile_optim_helpers(**kw):
    global _muon_shard_c_row, _muon_shard_c_col, _muon_shard_c_row_wd, _muon_shard_c_col_wd
    global _adamh_sh1_c, _adamh_sh2_c, _adamh_sh2_wd_c
    _muon_shard_c_row = torch.compile(_muon_shard_step_row, **kw)
    _muon_shard_c_col = torch.compile(_muon_shard_step_col, **kw)
    _muon_shard_c_row_wd = torch.compile(_muon_shard_step_row_wd, **kw)
    _muon_shard_c_col_wd = torch.compile(_muon_shard_step_col_wd, **kw)
    _adamh_sh1_c = torch.compile(_adamh_sharded_part1, **kw)
    _adamh_sh2_c = torch.compile(_adamh_sharded_part2, **kw)
    _adamh_sh2_wd_c = torch.compile(_adamh_sharded_part2_wd, **kw)


enable_compiled_helpers = compile_optim_helpers


class _Zero1GradBufProxy:
    """Zero-allocation grad-buffer proxy so Area A11 (`GraphedTrunkEngine`) composes seamlessly with Part C."""

    __slots__ = ("_z1",)

    def __init__(self, z1: ZeRO1AdamController):
        self._z1 = z1

    def zero_(self):
        self._z1.zero_grads()
        return self


class ShardedInklingMuonH:
    """8x ZeRO-1 Canonical-Bucket PE-NorMuonH + Sharded `lm_head` RowEq-AdamH + ZeRO-1 Adam/AdamW + SWA/EMA."""

    TAIL_ONLY_ZERO: bool = True
    RS_OVERLAP: bool = True
    RS_BUCKET_BALANCE: bool = True
    AG_OVERLAP: bool = True
    ZERO1_ADAM: bool = True
    DUAL_PG: bool = True
    W2_FUSED_SCATTER: bool = True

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
        muon_wd: float = 0.0,
        head_wd: float = 0.0,
        head_row_eq: float = 0.0,
        tail_only_zero: bool | None = None,
        rs_overlap: bool | None = None,
        rs_bucket_balance: bool | None = None,
        ag_overlap: bool | None = None,
        rs_layers_per_bucket: int | None = None,
        zero1_adam: bool | None = None,
        dual_pg: bool | None = None,
        w2_fused_scatter: bool | None = None,
        act_dtype: torch.dtype | None = None,
    ):
        self.model = model
        self.tail_only_zero = ShardedInklingMuonH.TAIL_ONLY_ZERO if tail_only_zero is None else bool(tail_only_zero)
        if rs_overlap is None:
            env_rs = os.environ.get("OTINK_A9_RS_OVERLAP", "").strip()
            self.use_rs_overlap = (
                (env_rs.lower() not in ("0", "false", "no", "off"))
                if env_rs
                else bool(ShardedInklingMuonH.RS_OVERLAP)
            )
        else:
            self.use_rs_overlap = bool(rs_overlap)

        if rs_bucket_balance is None:
            env_bal = os.environ.get("OTINK_A9_RS_BUCKET_BALANCE", "").strip()
            bal_flag = (
                (env_bal.lower() not in ("0", "false", "no", "off"))
                if env_bal
                else bool(self.use_rs_overlap and ShardedInklingMuonH.RS_BUCKET_BALANCE)
            )
        else:
            bal_flag = bool(rs_bucket_balance)
        self.use_rs_bucket_balance = bool(int(world) > 1 and len(list(model.layers)) > 0 and bal_flag)

        if zero1_adam is None:
            env_z1 = os.environ.get("OTINK_ZERO1_ADAM", "").strip()
            self.use_zero1_adam = (
                (env_z1.lower() not in ("0", "false", "no", "off"))
                if env_z1
                else bool(ShardedInklingMuonH.ZERO1_ADAM)
            )
        else:
            self.use_zero1_adam = bool(zero1_adam)

        if ag_overlap is None:
            env_ag = os.environ.get("OTINK_A9_AG_OVERLAP", "").strip()
            if env_ag:
                self.use_ag_overlap = env_ag.lower() not in ("0", "false", "no", "off")
            elif os.environ.get("SR27_DISABLE_AG_OVERLAP", "0") == "1":
                self.use_ag_overlap = False
            else:
                self.use_ag_overlap = bool(ShardedInklingMuonH.AG_OVERLAP)
        else:
            self.use_ag_overlap = bool(ag_overlap)

        if w2_fused_scatter is None:
            env_w2 = os.environ.get("OTINK_A9_W2_SCATTER", "").strip()
            self.use_w2_fused_scatter = (
                (env_w2.lower() not in ("0", "false", "no", "off"))
                if env_w2
                else bool(ShardedInklingMuonH.W2_FUSED_SCATTER)
            )
        else:
            self.use_w2_fused_scatter = bool(w2_fused_scatter)

        self.rank, self.world = int(rank), int(world)
        self.m_target = float(momentum)
        self.b1, self.b2, self.eps, self.mgn = float(beta1), float(beta2), float(eps), float(max_grad_norm)
        self.muon_b2 = float(muon_beta2)
        self.horizon_b2 = bool(horizon_b2)
        self.mom_warm_steps = int(mom_warm_steps)
        self.emb_wd = float(emb_wd)
        self.muon_wd = float(muon_wd)
        self.head_wd = float(head_wd)
        self.head_row_eq = float(head_row_eq)
        dev = model.embed.weight.device
        self.dev = dev
        if act_dtype is not None:
            self.act_dtype = act_dtype
        else:
            self.act_dtype = (
                torch.bfloat16
                if (dev.type == "cuda" or os.environ.get("NANOTB_CPU_BF16_TEST") == "1")
                else torch.float32
            )

        # Dedicated NCCL sub-groups (`pg_adam`, `pg_ctrl`) for Part C ZeRO-1 Adam + scalar control plane
        self._pg_adam_raw, self._pg_ctrl_raw = get_a9_process_groups(self.world)
        if dual_pg is None:
            env_dpg = os.environ.get("OTINK_DUAL_PG", "").strip()
            use_dpg = (
                (env_dpg.lower() not in ("0", "false", "no", "off"))
                if env_dpg
                else bool(self.use_zero1_adam and ShardedInklingMuonH.DUAL_PG)
            )
        else:
            use_dpg = bool(dual_pg)
        self._use_dual_pg = use_dpg
        self.pg_adam = self._pg_adam_raw if use_dpg else None
        self.pg_ctrl = self._pg_ctrl_raw if use_dpg else None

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

        self._pad_slots: dict[tuple[int, int], list[int]] = {}
        self._stock_to_bal_cpu: dict[tuple[int, int], torch.Tensor] = {}
        self._bal_to_stock_cpu: dict[tuple[int, int], torch.Tensor] = {}
        self._bal_to_stock_sh_dev: dict[tuple[int, int], torch.Tensor] = {}
        if self.use_rs_bucket_balance and len(self.muon_params) > 0:
            bal_layout = sr54_comm_rs.compute_bucket_balanced_layout(
                model=model,
                muon_params=self.muon_params,
                groups=self.groups,
                world=world,
                layers_per_bucket=rs_layers_per_bucket,
            )
            self.param_to_slot = bal_layout["param_to_slot"]
            bal_padded_idx = bal_layout["padded_idx"]
            bal_real_slots = bal_layout["real_slots"]
            self._pad_slots = bal_layout["pad_slots"]
            for key in self.groups:
                per_k = len(bal_padded_idx[key]) // world
                s2b_t = torch.tensor(bal_layout["stock_to_bal"][key], dtype=torch.long)
                b2s_t = torch.tensor(bal_layout["bal_to_stock"][key], dtype=torch.long)
                self._stock_to_bal_cpu[key] = s2b_t
                self._bal_to_stock_cpu[key] = b2s_t
                self._bal_to_stock_sh_dev[key] = b2s_t[rank * per_k : (rank + 1) * per_k].to(dev).contiguous()
        else:
            bal_padded_idx = None
            bal_real_slots = None

        self.P_sh = {}
        self.pn_init = {}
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
            if bal_padded_idx is not None:
                p_idx = bal_padded_idx[key]
                r_slots = bal_real_slots[key]
            else:
                p_idx = idx + [idx[0]] * (tot - cnt)
                r_slots = None
                self._pad_slots[key] = list(range(cnt, tot))
            self.padded_idx[key] = p_idx
            self.has_padding[key] = (tot != cnt)

            s0, s1 = (rank * per, (rank + 1) * per) if world > 1 else (0, cnt)
            self.P_sh[key] = torch.stack(
                [_canon(p_idx[k]).detach().float().clone() for k in range(s0, s1)]
            ).contiguous()
            self.pn_init[key] = torch.linalg.matrix_norm(self.P_sh[key], keepdim=True).clamp(min=1e-10)
            self.buf_sh[key] = torch.zeros_like(self.P_sh[key])
            self.v_bufs[key] = torch.zeros((per,) + v_shape_2d, dtype=torch.float32, device=dev)
            if r_slots is not None:
                vm = [1.0 if (s0 + k) in r_slots else 0.0 for k in range(per)]
            else:
                vm = [1.0 if (s0 + k) < cnt else 0.0 for k in range(per)]
            self.valid_mask_sh[key] = torch.tensor(vm, dtype=torch.float32, device=dev).view(per, 1, 1)

            w_tot = torch.stack(
                [_canon(p_idx[k]).detach().to(self.act_dtype) for k in range(tot)]
            ).contiguous()
            self.w_act_tot[key] = w_tot
            if not self.use_rs_overlap:
                self.g_tot_buf[key] = torch.zeros((tot, d_out, d_in), dtype=torch.float32, device=dev)
            self.g_sh_buf[key] = torch.zeros((per, d_out, d_in), dtype=torch.float32, device=dev)

            for oi in idx:
                slot = self.param_to_slot[oi][1]
                self._param_copy_dsts.append(self.muon_params[oi].data)
                self._param_copy_srcs.append(w_tot[slot].t() if self.is_transposed[oi] else w_tot[slot])

        self._rs_layers_per_bucket = rs_layers_per_bucket
        self._rs_mgr = (
            sr54_comm_rs.ReverseLayerBucketedRS(
                self,
                layers_per_bucket=rs_layers_per_bucket,
                w2_fused_scatter=self.use_w2_fused_scatter,
            )
            if (self.use_rs_overlap and len(self.muon_params) > 0)
            else None
        )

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

        hsr = getattr(model, "head_surface_rows", None)
        self.head_surface_rows = (
            hsr.to(device=dev, dtype=torch.long) if (hsr is not None and hsr.numel() > 0) else None
        )
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)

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
        if self.head_has_pad:
            hvm = torch.zeros((self.head_per_rank, 1), dtype=torch.float32, device=dev)
            if self.head_valid_rows > 0:
                hvm[:self.head_valid_rows].fill_(1.0)
            self.head_valid_mask = hvm
        else:
            self.head_valid_mask = None

        self.head_sh = torch.zeros((self.head_per_rank, D), dtype=torch.float32, device=dev)
        if self.head_valid_rows > 0:
            self.head_sh[:self.head_valid_rows].copy_(self.head.detach()[self.head_r0:self.head_r1].float())
        self.h_mu_sh = torch.zeros_like(self.head_sh)
        self.h_nu_sh = torch.zeros_like(self.head_sh)
        self.g_head_sh = torch.zeros_like(self.head_sh)
        self.head_pn_init = max(1e-10, float(self.head.detach().double().norm().item()))
        self.head_act_pn_init = max(1e-10, float(self.head_act.detach().float().norm().item()))
        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0

        pin_sched = (dev.type == "cuda")
        self._sched_cpu = torch.zeros(8, dtype=torch.float32, pin_memory=pin_sched)
        self._sched_gpu = torch.zeros(8, dtype=torch.float32, device=dev)

        # Embed + all non-2D trunk parameters (`Part C` 8x ZeRO-1 AdamW/Adam or fallback flat Adam)
        self.emb = model.embed.weight
        self.emb_pn_init = max(1e-10, float(self.emb.detach().double().norm().item()))
        self.non_2d = [p for p in model.parameters() if p.ndim != 2]
        self.adam_params = [self.emb] + self.non_2d
        self.adam_flat_numel = sum(p.numel() for p in self.adam_params)

        self.zero1_adam: ZeRO1AdamController | None = None
        self._unsharded_adam = None
        self._adam_groups_spec = []
        self.adam_flat_buf = None
        self._adam_flat_views = []
        self._adam_clip_slices = []

        n_all = sum(p.numel() for p in model.parameters())
        assert sum(p.numel() for p in self.muon_params + [self.head] + self.adam_params) == n_all, (
            "Parameter accounting mismatch in ShardedInklingMuonH!"
        )

        if self.use_zero1_adam:
            self._ensure_zero1_adam()
            self.adam = self.zero1_adam.adam
        else:
            self._ensure_unsharded_adam()
            self.adam = self._unsharded_adam

        self.clear_avgs()
        self._ag_engine = SR27AsyncAllGatherEngine(self, enable_async_overlap=self.use_ag_overlap)

    def _ensure_zero1_adam(self):
        if self.zero1_adam is None:
            self._pg_adam_raw, self._pg_ctrl_raw = get_a9_process_groups(self.world)
            self.zero1_adam = ZeRO1AdamController(
                emb=self.emb,
                non_2d=self.non_2d,
                rank=self.rank,
                world=self.world,
                dev=self.dev,
                emb_wd=self.emb_wd,
                b1=self.b1,
                b2=self.b2,
                mgn=self.mgn,
                pg_adam=(self._pg_adam_raw if self._use_dual_pg else None),
            )
        self.adam_flat_buf = None
        self._adam_flat_views = [self.zero1_adam.emb_g_view, *self.zero1_adam._non2d_grad_views]

    def _ensure_unsharded_adam(self):
        if not isinstance(self.adam_flat_buf, torch.Tensor):
            if self.emb_wd > 0.0:
                self._adam_groups_spec = [
                    {"params": [self.emb], "lr": 0.0, "lr_scale": 1.0, "weight_decay": self.emb_wd},
                    {"params": self.non_2d, "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.0},
                ]
            else:
                self._adam_groups_spec = [
                    {"params": [self.emb] + self.non_2d, "lr": 0.0, "lr_scale": 1.0},
                ]
            self.adam_flat_buf = torch.zeros(self.adam_flat_numel, dtype=torch.float32, device=self.dev)
            self._adam_flat_views = []
            off = 0
            for p in self.adam_params:
                n = p.numel()
                fv = self.adam_flat_buf[off : off + n].view_as(p)
                self._adam_flat_views.append(fv)
                off += n
            emb_n = self.emb.numel()
            self._adam_clip_slices = [self.adam_flat_buf[:emb_n], self.adam_flat_buf[emb_n:]]
        if self._unsharded_adam is None:
            self._init_adam()

    def _init_adam(self):
        opt_cls = torch.optim.AdamW if self.emb_wd > 0.0 else torch.optim.Adam
        self._unsharded_adam = opt_cls(
            [dict(g) for g in self._adam_groups_spec],
            betas=(self.b1, self.b2),
            eps=1e-8,
            weight_decay=0.0,
            fused=torch.cuda.is_available() and self.dev.type == "cuda",
        )

    @torch.no_grad()
    def set_a9_mode(
        self,
        *,
        rs_overlap: bool,
        ag_overlap: bool,
        zero1_adam: bool,
        rs_layers_per_bucket: int | None = None,
        rs_tail_l0: bool | None = None,
        part_c_v2: bool = True,
        w2_fused_scatter: bool | None = None,
    ):
        """Switch `(Part A RS, Part B AG, Part C ZeRO-1 Adam)` cleanly on a single `(model, opt)` instance
        while strictly freeing the inactive mode's gradient/Adam slabs (`-4.5 to -5.8 GiB` HBM at `1.2B`).
        """
        self._ag_engine.finish_all()
        if not ag_overlap:
            self._ag_engine.sync_b2_slab_to_w_act_tot()
        if self.zero1_adam is not None:
            self.zero1_adam.wait_all_gather()
        if self._rs_mgr is not None:
            self._rs_mgr.reset_state()

        rs_cfg_changed = False
        if rs_layers_per_bucket is not None:
            new_lpb = None if int(rs_layers_per_bucket) <= 0 else int(rs_layers_per_bucket)
            if new_lpb != self._rs_layers_per_bucket:
                self._rs_layers_per_bucket = new_lpb
                rs_cfg_changed = True
        if rs_tail_l0 is not None:
            new_tail = "1" if rs_tail_l0 else "0"
            if os.environ.get("OTINK_RS_TAIL_L0", "1") != new_tail:
                os.environ["OTINK_RS_TAIL_L0"] = new_tail
                rs_cfg_changed = True
        if w2_fused_scatter is not None and bool(w2_fused_scatter) != self.use_w2_fused_scatter:
            self.use_w2_fused_scatter = bool(w2_fused_scatter)

        self.use_rs_overlap = bool(rs_overlap)
        self.use_ag_overlap = bool(ag_overlap)
        self._ag_engine.set_async_overlap(self.use_ag_overlap)

        if self.use_rs_overlap:
            self.g_tot_buf.clear()
            if rs_cfg_changed and self._rs_mgr is not None:
                self._rs_mgr.close()
                self._rs_mgr = None
            if self._rs_mgr is None and len(self.muon_params) > 0:
                self._rs_mgr = sr54_comm_rs.ReverseLayerBucketedRS(
                    self,
                    layers_per_bucket=self._rs_layers_per_bucket,
                    w2_fused_scatter=self.use_w2_fused_scatter,
                )
            elif self._rs_mgr is not None:
                self._rs_mgr.w2_fused_scatter = self.use_w2_fused_scatter
        else:
            if self._rs_mgr is not None:
                self._rs_mgr.close()
                self._rs_mgr = None

        if zero1_adam:
            self._unsharded_adam = None
            self.adam_flat_buf = None
            self._adam_flat_views = []
            self._adam_clip_slices = []
            for p in self.adam_params:
                p.grad = None
            self._ensure_zero1_adam()
            self.zero1_adam.set_v2_mode(part_c_v2)
            self.zero1_adam.reset_from_model()
            self._adam_flat_views = [self.zero1_adam.emb_g_view, *self.zero1_adam._non2d_grad_views]
            self.use_zero1_adam = True
            self.adam = self.zero1_adam.adam
            self.pg_adam = self._pg_adam_raw if self._use_dual_pg else None
            self.pg_ctrl = self._pg_ctrl_raw if self._use_dual_pg else None
        else:
            if self.zero1_adam is not None:
                self.zero1_adam.close()
                self.zero1_adam = None
            self.adam_flat_buf = None
            self._adam_flat_views = []
            self._ensure_unsharded_adam()
            self._init_adam()
            self.use_zero1_adam = False
            self.adam = self._unsharded_adam
            self.pg_adam = None
            self.pg_ctrl = None

        self.clear_avgs()
        self.zero_grads()
        gc.collect()
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()

    def wait_head_ready(self):
        self._ag_engine.wait_head()

    def finish_async_ag(self):
        self._ag_engine.finish_all()
        if self.use_zero1_adam and self.zero1_adam is not None:
            self.zero1_adam.wait_all_gather()

    @torch.no_grad()
    def warmup_compiled_helpers(self):
        one = torch.ones((), dtype=torch.float32, device=self.dev)
        zero = torch.zeros((), dtype=torch.float32, device=self.dev)
        mom = torch.tensor(0.90, dtype=torch.float32, device=self.dev)
        va = torch.tensor(0.05, dtype=torch.float32, device=self.dev)
        omb2 = torch.tensor(1.0 - self.b2, dtype=torch.float32, device=self.dev)
        for key in self.groups:
            d_out, d_in = key
            p_tmp = self.P_sh[key].clone()
            g_tmp = torch.zeros_like(self.g_sh_buf[key])
            b_tmp = torch.zeros_like(self.buf_sh[key])
            v_tmp = torch.zeros_like(self.v_bufs[key])
            if self.muon_wd > 0.0:
                fn = _muon_shard_c_col_wd if d_out < d_in else _muon_shard_c_row_wd
                _ = fn(p_tmp, self.pn_init[key], g_tmp, b_tmp, v_tmp, one, mom, zero, self.muon_wd, va, one, one, self.act_dtype)
            else:
                fn = _muon_shard_c_col if d_out < d_in else _muon_shard_c_row
                _ = fn(p_tmp, self.pn_init[key], g_tmp, b_tmp, v_tmp, one, mom, zero, va, one, one, self.act_dtype)
        h_tmp = self.head_sh.clone()
        gh_tmp = torch.zeros_like(self.g_head_sh)
        hm_tmp = torch.zeros_like(self.h_mu_sh)
        hn_tmp = torch.zeros_like(self.h_nu_sh)
        u_tmp, sc_tmp = _adamh_sh1_c(
            h_tmp, gh_tmp, hm_tmp, hn_tmp, one, self.b1, omb2, one, one, self.eps,
            self.head_row_eq_scale, self.head_r0_priv, self.head_priv_dim, self.head_valid_mask,
        )
        if self.head_wd > 0.0:
            _ = _adamh_sh2_wd_c(h_tmp, u_tmp, sc_tmp, zero, self.head_pn_init, self.head_wd, self.act_dtype)
        else:
            _ = _adamh_sh2_c(h_tmp, u_tmp, sc_tmp, zero, self.act_dtype)
        if self._rs_mgr is not None:
            self._rs_mgr.warmup_kernels()
        if self.zero1_adam is not None:
            self.zero1_adam.warmup_kernels()
        self._ag_engine.warmup()

    def begin_backward_comm(self):
        """Arm reverse-layer Muon RS (`Part A`) + `embed` ZeRO-1 RS (`Part C`) hooks for final microbatch backward.
        If Area A7 `LEX._DIRECT_EMBED_STATE` is active, defer `embed` RS until `LEX.finish_step_embed_grad()` applies
        `scatter_surface_grad_` (`P^T`), after which `opt.step()` launches coalesced `(non2d, emb)` RS on `_adam_stream`.
        """
        if self.use_rs_overlap and self._rs_mgr is not None:
            self._rs_mgr.begin_backward()
        if self.use_zero1_adam and self.zero1_adam is not None:
            if getattr(LEX, "_DIRECT_EMBED_STATE", None) is None:
                self.zero1_adam.begin_backward_comm()

    arm_backward_rs = begin_backward_comm

    @torch.no_grad()
    def reset_from_model(self):
        self._ag_engine.finish_all()
        for key in self.groups:
            per = self.P_sh[key].shape[0]
            p_idx = self.padded_idx[key]
            s0 = self.rank * per if self.world > 1 else 0
            for k in range(per):
                oi = p_idx[s0 + k]
                src = self.muon_params[oi].t() if self.is_transposed[oi] else self.muon_params[oi]
                self.P_sh[key][k].copy_(src.float())
            self.pn_init[key].copy_(torch.linalg.matrix_norm(self.P_sh[key], keepdim=True).clamp(min=1e-10))
            for k, m_i in enumerate(p_idx):
                src = self.muon_params[m_i].t() if self.is_transposed[m_i] else self.muon_params[m_i]
                self.w_act_tot[key][k].copy_(src.to(self.act_dtype))
            self.buf_sh[key].zero_()
            self.v_bufs[key].zero_()
            self.g_sh_buf[key].zero_()
        if self._rs_mgr is not None:
            self._rs_mgr.reset_state()

        self.head_act_pad.zero_()
        self.head_act_pad[:self.head_vocab].copy_(self.head.detach().to(self.act_dtype))
        hsr = getattr(self.model, "head_surface_rows", None)
        self.head_surface_rows = (
            hsr.to(device=self.dev, dtype=torch.long) if (hsr is not None and hsr.numel() > 0) else None
        )
        self._ag_engine.refresh_metadata()
        if self.head_surface_rows is not None:
            self._ag_engine.fold_head_surface_inplace()
        else:
            _bump_param_versions([self.head_act, self.head])
        _bump_param_versions(self.muon_params)
        self._ag_engine._mark_model_weights_dirty()
        D = self.head.shape[1]
        self.head_priv_dim = (D // 2) if (self.head_surface_rows is not None) else D
        self.head_r0_priv = max(
            1e-8,
            float(self.head.detach()[:, :self.head_priv_dim].float().norm().item()) / math.sqrt(max(1, self.head_vocab)),
        )
        self.head_row_eq_scale = (
            self.head_row_eq * math.sqrt(float(max(1, self.head_priv_dim))) / self.head_r0_priv
            if self.head_row_eq > 0.0
            else 0.0
        )
        self.head_sh.zero_()
        if self.head_valid_rows > 0:
            self.head_sh[:self.head_valid_rows].copy_(self.head.detach()[self.head_r0:self.head_r1].float())
        self.head_pn_init = max(1e-10, float(self.head.detach().double().norm().item()))
        self.head_act_pn_init = max(1e-10, float(self.head_act.detach().float().norm().item()))
        self.emb_pn_init = max(1e-10, float(self.emb.detach().double().norm().item()))
        self.h_mu_sh.zero_()
        self.h_nu_sh.zero_()
        self.g_head_sh.zero_()
        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0
        if self.use_zero1_adam and self.zero1_adam is not None:
            self.zero1_adam.reset_from_model()
            self.adam = self.zero1_adam.adam
        else:
            self._ensure_unsharded_adam()
            self._init_adam()
            self.adam = self._unsharded_adam
        self.clear_avgs()

    @torch.no_grad()
    def clear_avgs(self):
        self.swa_n = 0
        self.swa_P_sh = self.swa_head_sh = self.swa_adam = None
        self.swa_late_n = 0
        self.swa_late_P_sh = self.swa_late_head_sh = self.swa_late_adam = None
        self.ema_n = 0
        self.pema_w_sum = 0.0
        self.ema_fast_P_sh = self.ema_fast_head_sh = self.ema_fast_adam = None
        self.ema_slow_P_sh = self.ema_slow_head_sh = self.ema_slow_adam = None
        self._final_adam_backup = None

    @torch.no_grad()
    def close(self):
        self._ag_engine.close()
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)
        if self._rs_mgr is not None:
            self._rs_mgr.close()
            self._rs_mgr = None
        if self.zero1_adam is not None:
            self.zero1_adam.close()
            self.zero1_adam = None
        self._unsharded_adam = None
        self.adam = None
        self.adam_flat_buf = None
        self._adam_flat_views = []
        self._adam_clip_slices = []
        self.g_tot_buf.clear()
        for p in self.adam_params:
            p.grad = None
        for p in self.muon_params:
            p.grad = None
        self.clear_avgs()

    @torch.no_grad()
    def _ensure_final_adam_backup(self):
        if self._final_adam_backup is None:
            if self.use_zero1_adam and self.zero1_adam is not None:
                self.zero1_adam.wait_all_gather()
                self._final_adam_backup = self.zero1_adam.clone_sh_pair()
            else:
                self._final_adam_backup = [p.detach().clone() for p in self.adam_params]

    @torch.no_grad()
    def update_swa(self, include_late: bool = False):
        use_z1 = self.use_zero1_adam and (self.zero1_adam is not None)
        if self.swa_n == 0 or self.swa_P_sh is None:
            self.swa_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.swa_head_sh = self.head_sh.detach().clone()
            self.swa_adam = (
                self.zero1_adam.clone_sh_pair()
                if use_z1
                else [p.detach().float().clone() for p in self.adam_params]
            )
            self.swa_n = 1
        else:
            self.swa_n += 1
            alpha = 1.0 / float(self.swa_n)
            for k, acc in self.swa_P_sh.items():
                acc.lerp_(self.P_sh[k], alpha)
            self.swa_head_sh.lerp_(self.head_sh, alpha)
            if use_z1:
                self.zero1_adam.lerp_sh_pair_(self.swa_adam, alpha)
            else:
                for acc, p in zip(self.swa_adam, self.adam_params):
                    acc.lerp_(p.detach().float(), alpha)
        if include_late:
            if self.swa_late_n == 0 or self.swa_late_P_sh is None:
                self.swa_late_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
                self.swa_late_head_sh = self.head_sh.detach().clone()
                self.swa_late_adam = (
                    self.zero1_adam.clone_sh_pair()
                    if use_z1
                    else [p.detach().float().clone() for p in self.adam_params]
                )
                self.swa_late_n = 1
            else:
                self.swa_late_n += 1
                alpha_l = 1.0 / float(self.swa_late_n)
                for k, acc in self.swa_late_P_sh.items():
                    acc.lerp_(self.P_sh[k], alpha_l)
                self.swa_late_head_sh.lerp_(self.head_sh, alpha_l)
                if use_z1:
                    self.zero1_adam.lerp_sh_pair_(self.swa_late_adam, alpha_l)
                else:
                    for acc, p in zip(self.swa_late_adam, self.adam_params):
                        acc.lerp_(p.detach().float(), alpha_l)

    @torch.no_grad()
    def update_ema(self, beta_fast: float = 0.94, beta_slow: float = 0.98, pema_gamma: float = 0.0):
        use_z1 = self.use_zero1_adam and (self.zero1_adam is not None)
        if self.ema_n == 0 or self.ema_fast_P_sh is None:
            self.ema_fast_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.ema_fast_head_sh = self.head_sh.detach().clone()
            self.ema_fast_adam = (
                self.zero1_adam.clone_sh_pair()
                if use_z1
                else [p.detach().float().clone() for p in self.adam_params]
            )
            self.ema_slow_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.ema_slow_head_sh = self.head_sh.detach().clone()
            self.ema_slow_adam = (
                self.zero1_adam.clone_sh_pair()
                if use_z1
                else [p.detach().float().clone() for p in self.adam_params]
            )
            self.ema_n = 1
            self.pema_w_sum = 1.0
            return
        self.ema_n += 1
        af = 1.0 - float(beta_fast)
        if pema_gamma > 0.0:
            w_m = float(self.ema_n) ** float(pema_gamma)
            self.pema_w_sum += w_m
            as_ = min(1.0, max(0.0, w_m / max(1e-30, self.pema_w_sum)))
        else:
            as_ = 1.0 - float(beta_slow)
        for k in self.P_sh:
            cur = self.P_sh[k]
            self.ema_fast_P_sh[k].lerp_(cur, af)
            self.ema_slow_P_sh[k].lerp_(cur, as_)
        self.ema_fast_head_sh.lerp_(self.head_sh, af)
        self.ema_slow_head_sh.lerp_(self.head_sh, as_)
        if use_z1:
            self.zero1_adam.lerp_sh_pair_(self.ema_fast_adam, af)
            self.zero1_adam.lerp_sh_pair_(self.ema_slow_adam, as_)
        else:
            for af_a, as_a, p in zip(self.ema_fast_adam, self.ema_slow_adam, self.adam_params):
                pf = p.detach().float()
                af_a.lerp_(pf, af)
                as_a.lerp_(pf, as_)

    @torch.no_grad()
    def _gather_sharded_into_model(self, P_src, head_src, adam_src, spherical_ref=None, head_spherical_ref=None):
        self._ag_engine.finish_all()
        self._ensure_final_adam_backup()
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"
        for key, idx in self.groups.items():
            sh_t = P_src[key]
            if spherical_ref is not None:
                n_ref = torch.linalg.matrix_norm(spherical_ref[key], keepdim=True).clamp(min=1e-10)
                n_cur = torch.linalg.matrix_norm(sh_t, keepdim=True).clamp(min=1e-10)
                sh_t = sh_t * (n_ref / n_cur)
            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                if is_gloo:
                    dist.all_gather(list(full_fp32.chunk(self.world, dim=0)), sh_t.contiguous())
                else:
                    dist.all_gather_into_tensor(full_fp32, sh_t.contiguous())
                src = full_fp32
            else:
                src = sh_t
            for orig_i in idx:
                slot = self.param_to_slot[orig_i][1]
                mat = src[slot].t() if self.is_transposed[orig_i] else src[slot]
                self.muon_params[orig_i].copy_(mat)
        V, D = self.head_vocab, self.head.shape[1]
        h_sh = head_src
        if head_spherical_ref is not None:
            sq = torch.stack((
                head_spherical_ref.double().square().sum(),
                h_sh.double().square().sum(),
            ))
            if use_dist:
                dist.all_reduce(sq, op=dist.ReduceOp.SUM, group=self.pg_ctrl)
            h_scale = (sq[0].clamp(min=1e-24).sqrt() / sq[1].clamp(min=1e-24).sqrt()).float()
            h_sh = h_sh * h_scale
        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            if is_gloo:
                dist.all_gather(list(full_head.chunk(self.world, dim=0)), h_sh.contiguous())
            else:
                dist.all_gather_into_tensor(full_head, h_sh.contiguous())
            self.head.copy_(full_head[:V])
        else:
            self.head.copy_(h_sh[:V])
        if self.use_zero1_adam and self.zero1_adam is not None:
            full_adam = self.zero1_adam.gather_sh_pair_to_full_list(adam_src, cpu_rank0_only=False)
            for p, acc in zip(self.adam_params, full_adam):
                p.copy_(acc.to(p.dtype))
        else:
            for p, acc in zip(self.adam_params, adam_src):
                p.copy_(acc.to(p.dtype))
        _bump_param_versions([self.head_act, self.head])
        self._ag_engine._mark_model_weights_dirty()
        return True

    @torch.no_grad()
    def sync_avg_to_model(self, kind: str) -> bool:
        self._ag_engine.finish_all()
        if kind == "swa" and self.swa_n >= 1 and self.swa_P_sh is not None:
            return self._gather_sharded_into_model(self.swa_P_sh, self.swa_head_sh, self.swa_adam)
        if kind == "swa_sph" and self.swa_n >= 1 and self.swa_P_sh is not None:
            return self._gather_sharded_into_model(
                self.swa_P_sh, self.swa_head_sh, self.swa_adam,
                spherical_ref=self.P_sh, head_spherical_ref=self.head_sh,
            )
        if kind in ("swa_sph07", "swa_sph05") and self.swa_n >= 1 and self.swa_P_sh is not None:
            self._ensure_final_adam_backup()
            alpha = 0.7 if kind == "swa_sph07" else 0.5
            oma = 1.0 - alpha
            b_P = {k: alpha * self.swa_P_sh[k] + oma * self.P_sh[k] for k in self.P_sh}
            b_h = alpha * self.swa_head_sh + oma * self.head_sh
            b_a = [alpha * a + oma * b.float() for a, b in zip(self.swa_adam, self._final_adam_backup)]
            return self._gather_sharded_into_model(
                b_P, b_h, b_a, spherical_ref=self.P_sh, head_spherical_ref=self.head_sh,
            )
        if kind == "swa_late" and self.swa_late_n >= 1 and self.swa_late_P_sh is not None:
            return self._gather_sharded_into_model(self.swa_late_P_sh, self.swa_late_head_sh, self.swa_late_adam)
        if kind == "swa_late_sph" and self.swa_late_n >= 1 and self.swa_late_P_sh is not None:
            return self._gather_sharded_into_model(
                self.swa_late_P_sh, self.swa_late_head_sh, self.swa_late_adam,
                spherical_ref=self.P_sh, head_spherical_ref=self.head_sh,
            )
        if kind == "ema_fast" and self.ema_n >= 1 and self.ema_fast_P_sh is not None:
            return self._gather_sharded_into_model(self.ema_fast_P_sh, self.ema_fast_head_sh, self.ema_fast_adam)
        if kind == "ema_slow" and self.ema_n >= 1 and self.ema_slow_P_sh is not None:
            return self._gather_sharded_into_model(self.ema_slow_P_sh, self.ema_slow_head_sh, self.ema_slow_adam)
        if kind == "ema_slow_sph" and self.ema_n >= 1 and self.ema_slow_P_sh is not None:
            return self._gather_sharded_into_model(
                self.ema_slow_P_sh, self.ema_slow_head_sh, self.ema_slow_adam,
                spherical_ref=self.P_sh, head_spherical_ref=self.head_sh,
            )
        if kind == "ema_slow_sph075" and self.ema_n >= 1 and self.ema_slow_P_sh is not None:
            self._ensure_final_adam_backup()
            b_P = {k: 0.75 * self.ema_slow_P_sh[k] + 0.25 * self.P_sh[k] for k in self.P_sh}
            b_h = 0.75 * self.ema_slow_head_sh + 0.25 * self.head_sh
            b_a = [0.75 * a + 0.25 * b.float() for a, b in zip(self.ema_slow_adam, self._final_adam_backup)]
            return self._gather_sharded_into_model(
                b_P, b_h, b_a, spherical_ref=self.P_sh, head_spherical_ref=self.head_sh,
            )
        if kind == "blend_swa_ema" and self.swa_n >= 1 and self.ema_n >= 1 and self.swa_P_sh is not None and self.ema_slow_P_sh is not None:
            b_P = {k: 0.5 * (self.swa_P_sh[k] + self.ema_slow_P_sh[k]) for k in self.P_sh}
            b_h = 0.5 * (self.swa_head_sh + self.ema_slow_head_sh)
            b_a = [0.5 * (a + b) for a, b in zip(self.swa_adam, self.ema_slow_adam)]
            return self._gather_sharded_into_model(b_P, b_h, b_a)
        if kind == "blend_swa_ema_sph" and self.swa_n >= 1 and self.ema_n >= 1 and self.swa_P_sh is not None and self.ema_slow_P_sh is not None:
            b_P = {k: 0.5 * (self.swa_P_sh[k] + self.ema_slow_P_sh[k]) for k in self.P_sh}
            b_h = 0.5 * (self.swa_head_sh + self.ema_slow_head_sh)
            b_a = [0.5 * (a + b) for a, b in zip(self.swa_adam, self.ema_slow_adam)]
            return self._gather_sharded_into_model(
                b_P, b_h, b_a, spherical_ref=self.P_sh, head_spherical_ref=self.head_sh,
            )
        if kind == "blend_swa_final" and self.swa_n >= 1 and self.swa_P_sh is not None:
            self._ensure_final_adam_backup()
            b_P = {k: 0.5 * (self.swa_P_sh[k] + self.P_sh[k]) for k in self.P_sh}
            b_h = 0.5 * (self.swa_head_sh + self.head_sh)
            b_a = [0.5 * (a + b.float()) for a, b in zip(self.swa_adam, self._final_adam_backup)]
            return self._gather_sharded_into_model(b_P, b_h, b_a)
        return False

    @torch.no_grad()
    def restore_final_to_model(self):
        if self._final_adam_backup is not None:
            if self.use_zero1_adam and self.zero1_adam is not None:
                self.zero1_adam.wait_all_gather()
                self.zero1_adam.emb_sh_param.data.copy_(self._final_adam_backup[0])
                if self.zero1_adam.has_non2d:
                    self.zero1_adam.non2d_sh_param.data.copy_(self._final_adam_backup[1])
                full_adam = self.zero1_adam.gather_sh_pair_to_full_list(self._final_adam_backup, cpu_rank0_only=False)
                for p, bak in zip(self.adam_params, full_adam):
                    p.copy_(bak.to(p.dtype))
            else:
                for p, bak in zip(self.adam_params, self._final_adam_backup):
                    p.copy_(bak)
        return self.sync_fp32_to_model()

    @torch.no_grad()
    def norm_ratios(self):
        self._ag_engine.wait_head()
        if self.use_zero1_adam and self.zero1_adam is not None:
            self.zero1_adam.wait_all_gather()
        m_ratios = []
        for key in self.groups:
            cur = torch.linalg.matrix_norm(self.P_sh[key], keepdim=True)
            m_ratios.append(float((cur / self.pn_init[key]).mean().item()))
        muon_r = sum(m_ratios) / max(1, len(m_ratios))
        head_r = float(self.head_act.detach().float().norm().item()) / self.head_act_pn_init
        emb_r = float(self.emb.detach().float().norm().item()) / self.emb_pn_init
        return muon_r, head_r, emb_r

    @torch.no_grad()
    def zero_grads(self):
        for p in self.muon_params:
            p.grad = None
        if self.use_zero1_adam and self.zero1_adam is not None:
            self.zero1_adam.zero_grads()
        else:
            self._ensure_unsharded_adam()
            self.adam_flat_buf.zero_()
            for fv, p in zip(self._adam_flat_views, self.adam_params):
                if p.grad is not fv:
                    p.grad = fv

    @torch.no_grad()
    def sync_fp32_to_model(self):
        """Gathers sharded FP32 master trunk & `lm_head` weights into `model` and returns gathered `row_nu` (`[V]`)."""
        self._ag_engine.finish_all()
        if self.use_zero1_adam and self.zero1_adam is not None:
            self.zero1_adam.wait_all_gather()
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"
        for key, idx in self.groups.items():
            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                if is_gloo:
                    dist.all_gather(list(full_fp32.chunk(self.world, dim=0)), self.P_sh[key])
                else:
                    dist.all_gather_into_tensor(full_fp32, self.P_sh[key])
                src = full_fp32
            else:
                src = self.P_sh[key]
            for orig_i in idx:
                slot = self.param_to_slot[orig_i][1]
                mat = src[slot].t() if self.is_transposed[orig_i] else src[slot]
                self.muon_params[orig_i].copy_(mat)

        V, D = self.head_vocab, self.head.shape[1]
        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            nu_row_sh = self.h_nu_sh.mean(dim=-1).contiguous()
            full_nu = torch.empty((self.head_vocab_pad,), dtype=torch.float32, device=self.dev)
            if is_gloo:
                dist.all_gather(list(full_head.chunk(self.world, dim=0)), self.head_sh)
                dist.all_gather(list(full_nu.chunk(self.world, dim=0)), nu_row_sh)
            else:
                dist.all_gather_into_tensor(full_head, self.head_sh)
                dist.all_gather_into_tensor(full_nu, nu_row_sh)
            self.head.copy_(full_head[:V])
            row_nu = full_nu[:V].clone()
        else:
            self.head.copy_(self.head_sh[:V])
            row_nu = self.h_nu_sh[:V].mean(dim=-1).clone()
        _bump_param_versions([self.head_act, self.head])
        self._ag_engine._mark_model_weights_dirty()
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
        fball_radius_scale: float = 1.0,
        aux_ar_buf: torch.Tensor | None = None,
    ):
        if self._ag_engine.has_pending():
            self._ag_engine.finish_all()
        self.t += 1
        self._final_adam_backup = None
        stats = {}
        dev = self.dev
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"
        use_z1 = self.use_zero1_adam and (self.zero1_adam is not None)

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
        self._sched_cpu[7] = float(max(0.25, min(1.0, float(fball_radius_scale))))
        self._sched_gpu.copy_(self._sched_cpu, non_blocking=True)
        lr_t = self._sched_gpu[0]
        mom_t = self._sched_gpu[1]
        v_alpha_muon = self._sched_gpu[2]
        bc2_muon = self._sched_gpu[3]
        one_m_b2_h = self._sched_gpu[4]
        bc1_h = self._sched_gpu[5]
        bc2_h = self._sched_gpu[6]
        fball_scale_t = self._sched_gpu[7]

        adam_work = None
        aux_ar_work = None
        prebuilt_head_bf16_sh = None
        zero1_adam_stepped = False
        head_prelaunched = False

        # 1. Launch remaining Part C ZeRO-1 Adam RS on `pg_adam` (or bind flat fallback views)
        if use_z1:
            self.zero1_adam.launch_remaining_rs()
        else:
            self._ensure_unsharded_adam()
            for fv, p in zip(self._adam_flat_views, self.adam_params):
                if p.grad is not fv:
                    if p.grad is not None:
                        fv.copy_(p.grad)
                    p.grad = fv

        if self.use_rs_overlap and self._rs_mgr is not None:
            # Area A9 Part A v2 (`sr-54`) + Part C (`sr-36`):
            # `head_works` finished at start of `tot_m.backward()`; when `use_z1` (`pg_ctrl` + `pg_adam` isolated)
            # and all Muon RS buckets already launched in backward, run `lm_head` AdamH + `1/8`-shard ZeRO-1 AdamW
            # WHILE `L0` tail Muon RS finishes on `default_pg` (`WORLD`)!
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

            all_rs_in_flight = (self._rs_mgr._next_bucket >= self._rs_mgr.num_buckets)
            if use_z1 and all_rs_in_flight and self.use_w2_fused_scatter:
                # Area A9 Part C v3.1 (`sr-36`): Launch `_adam_stream` IMMEDIATELY ahead of `lm_head` AdamH & `sq_muon` AR
                # so `pg_adam` norm + SM90 Triton AdamW + coalesced AG get a head start before Stage-0 `PolarExpress` & Muon AG!
                self.zero1_adam.step_and_launch_ag(
                    adam_lr=adam_lr, b1=self.b1, b2_eff=b2_head_eff, stats=stats
                )
                zero1_adam_stepped = True

                sq_head = self.g_head_sh.float().square().sum()
                sq_head_work = (
                    dist.all_reduce(sq_head, op=dist.ReduceOp.SUM, group=self.pg_ctrl, async_op=True)
                    if use_dist
                    else None
                )
                # Area A9 Wave-2 (`sr-54`): Stage-1 overlap — scatter+norm prefix buckets `0..num_buckets-2` (`~90.4%` of
                # Muon bytes) concurrently with `sq_head` async AR (`pg_ctrl`) + `L0` tail RS (`rs_pg`) + `_adam_stream`!
                self._rs_mgr.scatter_prefix_buckets(use_dist=use_dist, is_gloo=is_gloo)
                if sq_head_work is not None:
                    sq_head_work.wait()
                gnorm_head = sq_head.sqrt()
                stats["gnorm_head"] = gnorm_head
                clip_head = torch.clamp(self.mgn / gnorm_head.clamp(min=1e-12), max=1.0)

                u_head_sh, head_scalars = _adamh_sh1_c(
                    self.head_sh, self.g_head_sh, self.h_mu_sh, self.h_nu_sh,
                    clip_head, self.b1, one_m_b2_h, bc1_h, bc2_h, self.eps,
                    self.head_row_eq_scale, self.head_r0_priv, self.head_priv_dim, self.head_valid_mask,
                )
                head_sc_work = (
                    dist.all_reduce(head_scalars, op=dist.ReduceOp.SUM, group=self.pg_ctrl, async_op=True)
                    if use_dist
                    else None
                )
                # Stage-2 overlap — finish `L0` tail RS + fused scatter+norm (`~9.6%` of Muon bytes) concurrently with
                # `head_scalars` async AR (`pg_ctrl`), then immediately enqueue `sq_muon` async AR!
                sq_muon = self._rs_mgr.finish_tail_and_sq_muon(use_dist=use_dist, is_gloo=is_gloo)
                sq_muon_work = (
                    dist.all_reduce(sq_muon, op=dist.ReduceOp.SUM, group=self.pg_ctrl, async_op=True)
                    if use_dist
                    else None
                )
                if use_dist and aux_ar_buf is not None:
                    aux_ar_work = dist.all_reduce(aux_ar_buf, op=dist.ReduceOp.AVG, group=self.pg_ctrl, async_op=True)

                if head_sc_work is not None:
                    head_sc_work.wait()
                    head_sc_work = None
                # Stage-3 overlap — finish `lm_head` sphere retraction + BF16 cast + `Head-First` AG prelaunch
                # concurrently with `sq_muon` async AR (`pg_ctrl`)!
                if self.head_wd > 0.0:
                    prebuilt_head_bf16_sh = _adamh_sh2_wd_c(
                        self.head_sh, u_head_sh, head_scalars, lr_t, self.head_pn_init, self.head_wd, self.act_dtype
                    ).contiguous()
                else:
                    prebuilt_head_bf16_sh = _adamh_sh2_c(
                        self.head_sh, u_head_sh, head_scalars, lr_t, self.act_dtype
                    ).contiguous()
                head_prelaunched = self._ag_engine.prelaunch_head_ag_and_fold(
                    prebuilt_head_bf16_sh, use_dist=use_dist, is_gloo=is_gloo
                )
                if sq_muon_work is not None:
                    sq_muon_work.wait()
                gnorm_muon = sq_muon.sqrt()
                stats["gnorm_muon"] = gnorm_muon
                clip_muon = torch.clamp(self.mgn / gnorm_muon.clamp(min=1e-12), max=1.0)
            elif use_z1 and all_rs_in_flight:
                # Wave-1 `Unified v10.3` reference path (`w2_fused_scatter=False`)
                self.zero1_adam.step_and_launch_ag(
                    adam_lr=adam_lr, b1=self.b1, b2_eff=b2_head_eff, stats=stats
                )
                zero1_adam_stepped = True

                sq_head = self.g_head_sh.float().square().sum()
                if use_dist:
                    dist.all_reduce(sq_head, op=dist.ReduceOp.SUM, group=self.pg_ctrl)
                gnorm_head = sq_head.sqrt()
                stats["gnorm_head"] = gnorm_head
                clip_head = torch.clamp(self.mgn / gnorm_head.clamp(min=1e-12), max=1.0)

                u_head_sh, head_scalars = _adamh_sh1_c(
                    self.head_sh, self.g_head_sh, self.h_mu_sh, self.h_nu_sh,
                    clip_head, self.b1, one_m_b2_h, bc1_h, bc2_h, self.eps,
                    self.head_row_eq_scale, self.head_r0_priv, self.head_priv_dim, self.head_valid_mask,
                )
                head_sc_work = (
                    dist.all_reduce(head_scalars, op=dist.ReduceOp.SUM, group=self.pg_ctrl, async_op=True)
                    if use_dist
                    else None
                )

                if head_sc_work is not None:
                    head_sc_work.wait()
                    head_sc_work = None
                if self.head_wd > 0.0:
                    prebuilt_head_bf16_sh = _adamh_sh2_wd_c(
                        self.head_sh, u_head_sh, head_scalars, lr_t, self.head_pn_init, self.head_wd, self.act_dtype
                    ).contiguous()
                else:
                    prebuilt_head_bf16_sh = _adamh_sh2_c(
                        self.head_sh, u_head_sh, head_scalars, lr_t, self.act_dtype
                    ).contiguous()

                sq_muon = self._rs_mgr.finish_and_scatter_to_g_sh(use_dist=use_dist, is_gloo=is_gloo)
                head_prelaunched = self._ag_engine.prelaunch_head_ag_and_fold(
                    prebuilt_head_bf16_sh, use_dist=use_dist, is_gloo=is_gloo
                )
                if use_dist:
                    dist.all_reduce(sq_muon, op=dist.ReduceOp.SUM, group=self.pg_ctrl)
                    if aux_ar_buf is not None:
                        aux_ar_work = dist.all_reduce(aux_ar_buf, op=dist.ReduceOp.AVG, group=self.pg_ctrl, async_op=True)
                gnorm_muon = sq_muon.sqrt()
                stats["gnorm_muon"] = gnorm_muon
                clip_muon = torch.clamp(self.mgn / gnorm_muon.clamp(min=1e-12), max=1.0)
            else:
                sq_muon = self._rs_mgr.finish_and_scatter_to_g_sh(use_dist=use_dist, is_gloo=is_gloo)
                sq_head = self.g_head_sh.float().square().sum()
                sq_both = torch.stack((sq_head, sq_muon))
                if use_dist:
                    dist.all_reduce(sq_both, op=dist.ReduceOp.SUM, group=self.pg_ctrl)
                gnorm_head = sq_both[0].sqrt()
                gnorm_muon = sq_both[1].sqrt()
                stats["gnorm_head"] = gnorm_head
                stats["gnorm_muon"] = gnorm_muon
                clip_head = torch.clamp(self.mgn / gnorm_head.clamp(min=1e-12), max=1.0)
                clip_muon = torch.clamp(self.mgn / gnorm_muon.clamp(min=1e-12), max=1.0)

                u_head_sh, head_scalars = _adamh_sh1_c(
                    self.head_sh, self.g_head_sh, self.h_mu_sh, self.h_nu_sh,
                    clip_head, self.b1, one_m_b2_h, bc1_h, bc2_h, self.eps,
                    self.head_row_eq_scale, self.head_r0_priv, self.head_priv_dim, self.head_valid_mask,
                )
                if use_dist:
                    dist.all_reduce(head_scalars, op=dist.ReduceOp.SUM, group=self.pg_ctrl)
                head_sc_work = None

                if use_dist:
                    if not use_z1:
                        adam_work = dist.all_reduce(self.adam_flat_buf, op=dist.ReduceOp.AVG, group=self.pg_adam, async_op=True)
                    if aux_ar_buf is not None:
                        aux_ar_work = dist.all_reduce(aux_ar_buf, op=dist.ReduceOp.AVG, group=self.pg_ctrl, async_op=True)
        else:
            for key in self.groups:
                if key not in self.g_tot_buf:
                    tot = len(self.padded_idx[key])
                    self.g_tot_buf[key] = torch.zeros((tot, key[0], key[1]), dtype=torch.float32, device=dev)

            if use_dist:
                if aux_ar_buf is not None:
                    aux_ar_work = dist.all_reduce(aux_ar_buf, op=dist.ReduceOp.AVG, group=self.pg_ctrl, async_op=True)
                if not use_z1:
                    adam_work = dist.all_reduce(self.adam_flat_buf, op=dist.ReduceOp.AVG, group=self.pg_adam, async_op=True)

            # 2. Pack FP32 trunk grads into canonical `(min(r, c), max(r, c))` `reduce_scatter` buffers
            for key, idx in self.groups.items():
                if self.tail_only_zero:
                    if self.has_padding[key]:
                        for p_slot in self._pad_slots[key]:
                            self.g_tot_buf[key][p_slot].zero_()
                    dsts, srcs = [], []
                    for oi in idx:
                        slot = self.param_to_slot[oi][1]
                        pg = self.muon_params[oi].grad
                        if pg is not None:
                            dsts.append(self.g_tot_buf[key][slot])
                            srcs.append(pg.t() if self.is_transposed[oi] else pg)
                        else:
                            self.g_tot_buf[key][slot].zero_()
                else:
                    if self.has_padding[key]:
                        self.g_tot_buf[key].zero_()
                    dsts, srcs = [], []
                    for oi in idx:
                        slot = self.param_to_slot[oi][1]
                        pg = self.muon_params[oi].grad
                        if pg is not None:
                            dsts.append(self.g_tot_buf[key][slot])
                            srcs.append(pg.t() if self.is_transposed[oi] else pg)
                        elif not self.has_padding[key]:
                            self.g_tot_buf[key][slot].zero_()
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

            # 4. Overlap Window #1: Run 8x-sharded L2-resident `lm_head` AdamH (+ Part C Adam) while Muon RS flies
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
                dist.all_reduce(sq_head, op=dist.ReduceOp.SUM, group=self.pg_ctrl)
            gnorm_head = sq_head.sqrt()
            stats["gnorm_head"] = gnorm_head
            clip_head = torch.clamp(self.mgn / gnorm_head.clamp(min=1e-12), max=1.0)

            u_head_sh, head_scalars = _adamh_sh1_c(
                self.head_sh, self.g_head_sh, self.h_mu_sh, self.h_nu_sh,
                clip_head, self.b1, one_m_b2_h, bc1_h, bc2_h, self.eps,
                self.head_row_eq_scale, self.head_r0_priv, self.head_priv_dim, self.head_valid_mask,
            )
            head_sc_work = (
                dist.all_reduce(head_scalars, op=dist.ReduceOp.SUM, group=self.pg_ctrl, async_op=True)
                if use_dist
                else None
            )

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
                dist.all_reduce(sq_muon, op=dist.ReduceOp.SUM, group=self.pg_ctrl)
            gnorm_muon = sq_muon.sqrt()
            stats["gnorm_muon"] = gnorm_muon
            clip_muon = torch.clamp(self.mgn / gnorm_muon.clamp(min=1e-12), max=1.0)

        # 5b. Area A9 Part C v3.1 (`sr-36`): Fallback async `_adam_stream` launch when `not (use_rs_overlap and all_rs_in_flight)`
        if use_z1 and not zero1_adam_stepped:
            self.zero1_adam.step_and_launch_ag(
                adam_lr=adam_lr, b1=self.b1, b2_eff=b2_head_eff, stats=stats
            )
            zero1_adam_stepped = True

        # 6-8. Area A9 Part B v7.2 (`sr-27`): EDF `Head-Last`/`Head-First` + shape-adaptive `AllGather` & SM90 Triton unpack
        self._ag_engine.run_post_rs_phase(
            use_dist=use_dist,
            is_gloo=is_gloo,
            muon_fn_col=(_muon_shard_c_col_wd if self.muon_wd > 0.0 else _muon_shard_c_col),
            muon_fn_row=(_muon_shard_c_row_wd if self.muon_wd > 0.0 else _muon_shard_c_row),
            adamh_sh2_fn=_adamh_sh2_c,
            adamh_sh2_wd_fn=_adamh_sh2_wd_c,
            u_head_sh=u_head_sh,
            head_scalars=head_scalars,
            head_sc_work=head_sc_work,
            adam_work=adam_work,
            clip_muon=clip_muon,
            mom_t=mom_t,
            lr_t=lr_t,
            v_alpha_muon=v_alpha_muon,
            bc2_muon=bc2_muon,
            fball_scale_t=fball_scale_t,
            adam_lr=adam_lr,
            b2_head_eff=b2_head_eff,
            stats=stats,
            aux_ar_work=aux_ar_work,
            prebuilt_head_bf16_sh=prebuilt_head_bf16_sh,
            zero1_adam_stepped=zero1_adam_stepped,
            head_prelaunched=head_prelaunched,
        )
        return stats

    @torch.no_grad()
    def to_stock_shard(self, sh_v: torch.Tensor, key: tuple[int, int]) -> torch.Tensor:
        """Convert a per-rank `(per, ...)` Muon shard from bucket-balanced slot order to canonical Stock slot order."""
        use_dist = dist.is_initialized() and self.world > 1
        if not (self.use_rs_bucket_balance and use_dist and self._stock_to_bal_cpu):
            return sh_v
        per = sh_v.shape[0]
        tot = per * self.world
        full_v = torch.empty((tot, *sh_v.shape[1:]), dtype=sh_v.dtype, device=self.dev)
        if dist.get_backend() == "gloo":
            dist.all_gather(list(full_v.chunk(self.world, dim=0)), sh_v.contiguous())
        else:
            dist.all_gather_into_tensor(full_v, sh_v.contiguous())
        s2b = self._stock_to_bal_cpu[key]
        if full_v.device.type != "cpu":
            s2b = s2b.to(full_v.device)
        full_stock = full_v[s2b]
        return full_stock[self.rank * per : (self.rank + 1) * per].contiguous()

    @torch.no_grad()
    def rank_state_dict(self) -> dict:
        """Exact per-rank optimizer state for bit-identical multi-segment resume (`wq --partial`)."""
        self._ag_engine.finish_all()
        self._ag_engine.sync_b2_slab_to_w_act_tot()
        if self.use_zero1_adam and self.zero1_adam is not None:
            self.zero1_adam.wait_all_gather()

        def _clone_sh_dict(d):
            if d is None:
                return None
            return {k: self.to_stock_shard(sh_v, k).detach().cpu().clone() for k, sh_v in d.items()}

        def _clone_w_act_tot(d):
            if d is None:
                return None
            if not (self.use_rs_bucket_balance and self.world > 1 and self._stock_to_bal_cpu):
                return {k: v.detach().cpu().clone() for k, v in d.items()}
            return {
                k: v.detach().cpu()[self._stock_to_bal_cpu[k]].contiguous().clone()
                for k, v in d.items()
            }

        def _clone_list(lst):
            if lst is None:
                return None
            return [x.detach().cpu().clone() for x in lst]

        sd = {
            "rank": self.rank,
            "world": self.world,
            "t": int(self.t),
            "cum_b1": float(self.cum_b1),
            "cum_b2_head": float(self.cum_b2_head),
            "cum_b2_muon": float(self.cum_b2_muon),
            "head_pn_init": float(self.head_pn_init),
            "head_act_pn_init": float(self.head_act_pn_init),
            "emb_pn_init": float(self.emb_pn_init),
            "head_r0_priv": float(self.head_r0_priv),
            "head_row_eq_scale": float(self.head_row_eq_scale),
            "P_sh": _clone_sh_dict(self.P_sh),
            "pn_init": _clone_sh_dict(self.pn_init),
            "buf_sh": _clone_sh_dict(self.buf_sh),
            "v_bufs": _clone_sh_dict(self.v_bufs),
            "head_sh": self.head_sh.detach().cpu().clone(),
            "h_mu_sh": self.h_mu_sh.detach().cpu().clone(),
            "h_nu_sh": self.h_nu_sh.detach().cpu().clone(),
            "swa_n": int(self.swa_n),
            "swa_P_sh": _clone_sh_dict(self.swa_P_sh),
            "swa_head_sh": None if self.swa_head_sh is None else self.swa_head_sh.detach().cpu().clone(),
            "swa_late_n": int(self.swa_late_n),
            "swa_late_P_sh": _clone_sh_dict(self.swa_late_P_sh),
            "swa_late_head_sh": None if self.swa_late_head_sh is None else self.swa_late_head_sh.detach().cpu().clone(),
            "ema_n": int(self.ema_n),
            "pema_w_sum": float(self.pema_w_sum),
            "ema_fast_P_sh": _clone_sh_dict(self.ema_fast_P_sh),
            "ema_fast_head_sh": None if self.ema_fast_head_sh is None else self.ema_fast_head_sh.detach().cpu().clone(),
            "ema_slow_P_sh": _clone_sh_dict(self.ema_slow_P_sh),
            "ema_slow_head_sh": None if self.ema_slow_head_sh is None else self.ema_slow_head_sh.detach().cpu().clone(),
        }
        if self.use_zero1_adam and self.zero1_adam is not None:
            adam_s = self.zero1_adam.export_full_adam_state_dict()
            swa_s = self.zero1_adam.gather_sh_pair_to_full_list(self.swa_adam, cpu_rank0_only=True)
            swa_l_s = self.zero1_adam.gather_sh_pair_to_full_list(self.swa_late_adam, cpu_rank0_only=True)
            ef_s = self.zero1_adam.gather_sh_pair_to_full_list(self.ema_fast_adam, cpu_rank0_only=True)
            es_s = self.zero1_adam.gather_sh_pair_to_full_list(self.ema_slow_adam, cpu_rank0_only=True)
            if self.rank == 0:
                sd["w_act_tot"] = _clone_w_act_tot(self.w_act_tot)
                sd["head_act_pad"] = self.head_act_pad.detach().cpu().clone()
                sd["adam_state"] = adam_s
                sd["swa_adam"] = swa_s
                sd["swa_late_adam"] = swa_l_s
                sd["ema_fast_adam"] = ef_s
                sd["ema_slow_adam"] = es_s
        elif self.rank == 0:
            raw_asd = self.adam.state_dict()
            cpu_state = {}
            for pid, st_v in raw_asd.get("state", {}).items():
                cpu_state[pid] = {
                    sk: (sv.detach().cpu().clone() if torch.is_tensor(sv) else sv)
                    for sk, sv in st_v.items()
                }
            sd["w_act_tot"] = _clone_w_act_tot(self.w_act_tot)
            sd["head_act_pad"] = self.head_act_pad.detach().cpu().clone()
            sd["adam_state"] = {
                "state": cpu_state,
                "param_groups": [dict(g) for g in raw_asd.get("param_groups", [])],
            }
            sd["swa_adam"] = _clone_list(self.swa_adam)
            sd["swa_late_adam"] = _clone_list(self.swa_late_adam)
            sd["ema_fast_adam"] = _clone_list(self.ema_fast_adam)
            sd["ema_slow_adam"] = _clone_list(self.ema_slow_adam)
        return sd

    @torch.no_grad()
    def load_rank_state_dict(self, rank_sd: dict, shared_sd: dict):
        """Restores exact per-rank + rank-0-shared optimizer state onto `self.dev` without perturbing BF16 buffers."""
        self._ag_engine.finish_all()
        if self.use_zero1_adam and self.zero1_adam is not None:
            self.zero1_adam.wait_all_gather()
        assert int(rank_sd["rank"]) == self.rank and int(rank_sd["world"]) == self.world, (
            f"Topology mismatch on resume: saved ({rank_sd['rank']},{rank_sd['world']}) vs ({self.rank},{self.world})"
        )
        self.t = int(rank_sd["t"])
        self.cum_b1 = float(rank_sd["cum_b1"])
        self.cum_b2_head = float(rank_sd["cum_b2_head"])
        self.cum_b2_muon = float(rank_sd["cum_b2_muon"])
        self.head_pn_init = float(rank_sd["head_pn_init"])
        self.head_act_pn_init = float(rank_sd["head_act_pn_init"])
        self.emb_pn_init = float(rank_sd["emb_pn_init"])
        self.head_r0_priv = float(rank_sd["head_r0_priv"])
        self.head_row_eq_scale = float(rank_sd["head_row_eq_scale"])

        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"
        permute_bal = bool(self.use_rs_bucket_balance and use_dist and self._bal_to_stock_sh_dev)

        def _load_sh_tensor(stock_sh_cpu: torch.Tensor, key) -> torch.Tensor:
            sh_dev = stock_sh_cpu.to(self.dev).contiguous()
            if not permute_bal:
                return sh_dev
            per = sh_dev.shape[0]
            tot = per * self.world
            full_stock = torch.empty((tot, *sh_dev.shape[1:]), dtype=sh_dev.dtype, device=self.dev)
            if is_gloo:
                dist.all_gather(list(full_stock.chunk(self.world, dim=0)), sh_dev)
            else:
                dist.all_gather_into_tensor(full_stock, sh_dev)
            return full_stock[self._bal_to_stock_sh_dev[key]].contiguous()

        def _to_dev_sh_dict(d):
            if d is None:
                return None
            return {k: _load_sh_tensor(v, k).clone() for k, v in d.items()}

        def _to_dev_list(lst):
            if lst is None:
                return None
            return [x.to(self.dev).clone() for x in lst]

        for key in self.groups:
            self.P_sh[key].copy_(_load_sh_tensor(rank_sd["P_sh"][key], key))
            self.pn_init[key].copy_(_load_sh_tensor(rank_sd["pn_init"][key], key))
            self.buf_sh[key].copy_(_load_sh_tensor(rank_sd["buf_sh"][key], key))
            self.v_bufs[key].copy_(_load_sh_tensor(rank_sd["v_bufs"][key], key))
            w_src = shared_sd["w_act_tot"][key]
            if self.use_rs_bucket_balance and self.world > 1 and self._bal_to_stock_cpu:
                w_src = w_src[self._bal_to_stock_cpu[key]]
            self.w_act_tot[key].copy_(w_src.to(device=self.dev, dtype=self.act_dtype))

        self.head_sh.copy_(rank_sd["head_sh"].to(self.dev))
        self.h_mu_sh.copy_(rank_sd["h_mu_sh"].to(self.dev))
        self.h_nu_sh.copy_(rank_sd["h_nu_sh"].to(self.dev))
        self.head_act_pad.copy_(shared_sd["head_act_pad"].to(device=self.dev, dtype=self.act_dtype))

        use_z1 = self.use_zero1_adam and (self.zero1_adam is not None)
        if use_z1:
            self.zero1_adam.load_full_adam_state_dict(shared_sd["adam_state"])
            self.adam = self.zero1_adam.adam
        else:
            self._ensure_unsharded_adam()
            self.adam.load_state_dict(shared_sd["adam_state"])
            is_fused = bool(self.adam.param_groups[0].get("fused", False)) if self.adam.param_groups else False
            for st_val in self.adam.state.values():
                for k, v in list(st_val.items()):
                    if torch.is_tensor(v):
                        if k == "step" and not is_fused:
                            st_val[k] = v.detach().cpu().clone()
                        elif k == "step":
                            st_val[k] = v.detach().to(device=self.dev, dtype=torch.float32).clone()
                        else:
                            st_val[k] = v.to(self.dev).clone()

        self.swa_n = int(rank_sd.get("swa_n", 0))
        self.swa_P_sh = _to_dev_sh_dict(rank_sd.get("swa_P_sh"))
        sh_s = rank_sd.get("swa_head_sh")
        self.swa_head_sh = None if sh_s is None else sh_s.to(self.dev).clone()
        self.swa_adam = (
            self.zero1_adam.slice_full_list_to_sh_pair(shared_sd.get("swa_adam"))
            if use_z1
            else _to_dev_list(shared_sd.get("swa_adam"))
        )

        self.swa_late_n = int(rank_sd.get("swa_late_n", 0))
        self.swa_late_P_sh = _to_dev_sh_dict(rank_sd.get("swa_late_P_sh"))
        sh_sl = rank_sd.get("swa_late_head_sh")
        self.swa_late_head_sh = None if sh_sl is None else sh_sl.to(self.dev).clone()
        self.swa_late_adam = (
            self.zero1_adam.slice_full_list_to_sh_pair(shared_sd.get("swa_late_adam"))
            if use_z1
            else _to_dev_list(shared_sd.get("swa_late_adam"))
        )

        self.ema_n = int(rank_sd.get("ema_n", 0))
        self.pema_w_sum = float(rank_sd.get("pema_w_sum", 0.0))
        self.ema_fast_P_sh = _to_dev_sh_dict(rank_sd.get("ema_fast_P_sh"))
        sh_ef = rank_sd.get("ema_fast_head_sh")
        self.ema_fast_head_sh = None if sh_ef is None else sh_ef.to(self.dev).clone()
        self.ema_fast_adam = (
            self.zero1_adam.slice_full_list_to_sh_pair(shared_sd.get("ema_fast_adam"))
            if use_z1
            else _to_dev_list(shared_sd.get("ema_fast_adam"))
        )
        self.ema_slow_P_sh = _to_dev_sh_dict(rank_sd.get("ema_slow_P_sh"))
        sh_es = rank_sd.get("ema_slow_head_sh")
        self.ema_slow_head_sh = None if sh_es is None else sh_es.to(self.dev).clone()
        self.ema_slow_adam = (
            self.zero1_adam.slice_full_list_to_sh_pair(shared_sd.get("ema_slow_adam"))
            if use_z1
            else _to_dev_list(shared_sd.get("ema_slow_adam"))
        )

        if self._ag_engine.enable_async_overlap:
            self._ag_engine.unpack_all_sync()
        elif self._param_copy_dsts:
            torch._foreach_copy_(self._param_copy_dsts, self._param_copy_srcs)
            _bump_param_versions(self.muon_params)
            self._ag_engine._mark_model_weights_dirty()
        if self.head_surface_rows is None:
            self.head.copy_(self.head_act[:self.head_vocab])
        elif self.world == 1:
            self.head.copy_(self.head_sh[:self.head_vocab])
        _bump_param_versions([self.head_act, self.head])
        if not use_z1:
            _bump_param_versions(self.adam_params)
        self._final_adam_backup = None

    @torch.no_grad()
    def export_folded_eval_state_dict(self, use_ema_slow: bool = False) -> dict | None:
        """Gathers FP32 master weights (or `ema_slow` if requested & available) into a rank-0 CPU `state_dict`
        with `DualSurface` folded into cloned `embed.weight` and `lm_head.weight`, WITHOUT mutating live training state!
        """
        self._ag_engine.finish_all()
        use_z1 = self.use_zero1_adam and (self.zero1_adam is not None)
        if use_z1:
            self.zero1_adam.wait_all_gather()
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"

        use_ema = bool(use_ema_slow and self.ema_n >= 1 and self.ema_slow_P_sh is not None)
        P_src = self.ema_slow_P_sh if use_ema else self.P_sh
        head_src = self.ema_slow_head_sh if use_ema else self.head_sh
        if use_ema and use_z1:
            adam_src = self.zero1_adam.gather_sh_pair_to_full_list(self.ema_slow_adam, cpu_rank0_only=True)
        else:
            adam_src = self.ema_slow_adam if use_ema else [p.detach().float() for p in self.adam_params]

        gathered_muon = {}
        for key, idx in self.groups.items():
            sh_t = P_src[key].contiguous()
            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                if is_gloo:
                    dist.all_gather(list(full_fp32.chunk(self.world, dim=0)), sh_t)
                else:
                    dist.all_gather_into_tensor(full_fp32, sh_t)
                src = full_fp32
            else:
                src = sh_t
            if self.rank == 0:
                for orig_i in idx:
                    slot = self.param_to_slot[orig_i][1]
                    mat = src[slot].t() if self.is_transposed[orig_i] else src[slot]
                    gathered_muon[id(self.muon_params[orig_i])] = mat.detach().cpu().clone()

        V, D = self.head_vocab, self.head.shape[1]
        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            if is_gloo:
                dist.all_gather(list(full_head.chunk(self.world, dim=0)), head_src.contiguous())
            else:
                dist.all_gather_into_tensor(full_head, head_src.contiguous())
            head_cpu = full_head[:V].detach().cpu().clone() if self.rank == 0 else None
        else:
            head_cpu = head_src[:V].detach().cpu().clone() if self.rank == 0 else None

        if self.rank != 0:
            return None

        assert adam_src is not None
        adam_map = {id(p): a.detach().float().cpu().clone() for p, a in zip(self.adam_params, adam_src)}
        out_sd = {}
        for name, p in self.model.named_parameters():
            pid = id(p)
            if pid == id(self.head):
                t_out = head_cpu
                assert t_out is not None
                if self.head_surface_rows is not None and self.head_surface_rows.numel() > 0:
                    LEX.fold_surface_rows_(t_out, self.head_surface_rows.detach().cpu())
                out_sd[name] = t_out
            elif pid == id(self.emb):
                t_out = adam_map[pid]
                sr = getattr(self.model, "surface_rows", None)
                if sr is not None and sr.numel() > 0:
                    LEX.fold_surface_rows_(t_out, sr.detach().cpu())
                out_sd[name] = t_out
            elif pid in gathered_muon:
                out_sd[name] = gathered_muon[pid]
            elif pid in adam_map:
                out_sd[name] = adam_map[pid]
            else:
                out_sd[name] = p.detach().float().cpu().clone()
        return out_sd


ShardedSplitMuonH = ShardedInklingMuonH
