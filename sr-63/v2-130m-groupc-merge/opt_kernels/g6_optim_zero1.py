"""8x ZeRO-1 Hopper SM90 Optimizer Engine (`ShardedInklingMuonH`) for Scaled Inkling 2 Mini + Group B Averaging.

Combines `ShardedInklingMuonH` canonical `(min(r, c), max(r, c))` ZeRO-1 PolarExpress-NorMuonH for Inkling 2 Mini's
looped hybrid trunk with Group B's `FBall` radius contraction, `RowEq-AdamH` + `DualSurface` `lm_head` folding, and
zero-communication shard-local FP32 `SWA / Sphere-SWA / Dual-EMA / Power-EMA` weight averaging.
"""
import array
import math
import os
import torch
import torch.distributed as dist

import lexical as LEX

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

_MUON_TILE_M = 32
_MUON_TILE_N = 64

if _HAS_TRITON:

    @triton.jit
    def _muon_pack_grads_kernel(
        TILE_MAP_ptr,      # int32[N_tiles, 2]: (slot_idx, tile_idx)
        SLOT_META_ptr,     # int64[N_slots, 4]: (slab_off, d_out, d_in, _pad)
        GRAD_INFO_ptr,     # int64[N_slots, 4]: (grad_ptr, cs0, cs1, flags: bit0=is_bf16, bit1=trans_load)
        SLAB_ptr,          # float32[world * total_sh_numel]
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        slot = tl.load(TILE_MAP_ptr + pid * 2 + 0)
        tile_id = tl.load(TILE_MAP_ptr + pid * 2 + 1)

        slab_off = tl.load(SLOT_META_ptr + slot * 4 + 0)
        d_out = tl.load(SLOT_META_ptr + slot * 4 + 1)
        d_in = tl.load(SLOT_META_ptr + slot * 4 + 2)

        g_ptr_i64 = tl.load(GRAD_INFO_ptr + slot * 4 + 0)
        cs0 = tl.load(GRAD_INFO_ptr + slot * 4 + 1)
        cs1 = tl.load(GRAD_INFO_ptr + slot * 4 + 2)
        flags = tl.load(GRAD_INFO_ptr + slot * 4 + 3)

        n_tn = tl.cdiv(d_in, BLOCK_N)
        tm = tile_id // n_tn
        tn = tile_id - tm * n_tn

        rm = tm * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = tn * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_dst = (rm[:, None] < d_out) & (rn[None, :] < d_in)

        if g_ptr_i64 == 0:
            val = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        elif (flags & 2) != 0:
            mask_src = (rn[:, None] < d_in) & (rm[None, :] < d_out)
            src_off_t = rn[:, None].to(tl.int64) * cs1 + rm[None, :].to(tl.int64)
            if (flags & 1) != 0:
                p_bf = g_ptr_i64.to(tl.pointer_type(tl.bfloat16))
                tile_s = tl.load(p_bf + src_off_t, mask=mask_src, other=0.0).to(tl.float32)
            else:
                p_fp = g_ptr_i64.to(tl.pointer_type(tl.float32))
                tile_s = tl.load(p_fp + src_off_t, mask=mask_src, other=0.0)
            val = tl.trans(tile_s)
        else:
            src_off = rm[:, None].to(tl.int64) * cs0 + rn[None, :].to(tl.int64) * cs1
            if (flags & 1) != 0:
                p_bf2 = g_ptr_i64.to(tl.pointer_type(tl.bfloat16))
                val = tl.load(p_bf2 + src_off, mask=mask_dst, other=0.0).to(tl.float32)
            else:
                p_fp2 = g_ptr_i64.to(tl.pointer_type(tl.float32))
                val = tl.load(p_fp2 + src_off, mask=mask_dst, other=0.0)

        dst_off = slab_off + rm[:, None].to(tl.int64) * d_in + rn[None, :].to(tl.int64)
        tl.store(SLAB_ptr + dst_off, val, mask=mask_dst)

    @triton.jit
    def _muon_unpack_params_kernel(
        TILE_MAP_ptr,      # int32[N_tiles, 2]: (param_idx, tile_idx)
        PARAM_META_ptr,    # int64[N_params, 6]: (dst_ptr, dst_s0, dst_s1, slab_off, p_r, p_c)
        FLAGS_ptr,         # int32[N_params]: bit0=is_tr, bit1=dst_is_bf16
        SLAB_ptr,          # act_dtype [world * total_sh_numel]
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        pi = tl.load(TILE_MAP_ptr + pid * 2 + 0)
        tile_id = tl.load(TILE_MAP_ptr + pid * 2 + 1)

        dst_ptr_i64 = tl.load(PARAM_META_ptr + pi * 6 + 0)
        dst_s0 = tl.load(PARAM_META_ptr + pi * 6 + 1)
        dst_s1 = tl.load(PARAM_META_ptr + pi * 6 + 2)
        slab_off = tl.load(PARAM_META_ptr + pi * 6 + 3)
        p_r = tl.load(PARAM_META_ptr + pi * 6 + 4)
        p_c = tl.load(PARAM_META_ptr + pi * 6 + 5)
        flags = tl.load(FLAGS_ptr + pi)

        n_tn = tl.cdiv(p_c, BLOCK_N)
        tm = tile_id // n_tn
        tn = tile_id - tm * n_tn

        rm = tm * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = tn * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_dst = (rm[:, None] < p_r) & (rn[None, :] < p_c)

        if (flags & 1) != 0:
            mask_src = (rn[:, None] < p_c) & (rm[None, :] < p_r)
            src_off_t = slab_off + rn[:, None].to(tl.int64) * p_r + rm[None, :].to(tl.int64)
            tile_s = tl.load(SLAB_ptr + src_off_t, mask=mask_src, other=0.0)
            val = tl.trans(tile_s).to(tl.float32)
        else:
            src_off = slab_off + rm[:, None].to(tl.int64) * p_c + rn[None, :].to(tl.int64)
            val = tl.load(SLAB_ptr + src_off, mask=mask_dst, other=0.0).to(tl.float32)

        dst_off = rm[:, None].to(tl.int64) * dst_s0 + rn[None, :].to(tl.int64) * dst_s1
        if (flags & 2) != 0:
            dp_bf = dst_ptr_i64.to(tl.pointer_type(tl.bfloat16))
            tl.store(dp_bf + dst_off, val.to(tl.bfloat16), mask=mask_dst)
        else:
            dp_fp = dst_ptr_i64.to(tl.pointer_type(tl.float32))
            tl.store(dp_fp + dst_off, val, mask=mask_dst)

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


def _emb_slice_adamh_step(
    emb: torch.Tensor,
    g_emb: torch.Tensor,
    emb_mu: torch.Tensor,
    emb_nu: torch.Tensor,
    owner_mask: torch.Tensor,
    b1: float,
    one_m_b2_t: torch.Tensor,
    bc1_t: torch.Tensor,
    bc2_t: torch.Tensor,
    lr_t: torch.Tensor,
    eps: float,
    s_bounds: tuple,
    pn_tuple: tuple,
    r0_tuple: tuple,
    req_scale_tuple: tuple,
):
    """Fused 4-channel DualSurface SliceRowEq-AdamH on `model.embed.weight` (zero dynamic indexing / zero syncs)."""
    gf = g_emb.float() * owner_mask
    emb_mu.lerp_(gf, 1.0 - b1)
    emb_nu.lerp_(gf * gf, one_m_b2_t)
    u_all = (emb_mu / bc1_t) / ((emb_nu / bc2_t).sqrt() + eps)
    lr_d = lr_t.double()
    for (lo, hi), pn_s, r0_s, req_s in zip(s_bounds, pn_tuple, r0_tuple, req_scale_tuple):
        m_col = owner_mask[:, lo : lo + 1]
        w_sl = emb[:, lo:hi].float() * m_col
        u_sl = u_all[:, lo:hi] * m_col
        if req_s > 0.0:
            r_row = w_sl.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            coef = torch.where(m_col > 0.5, float(req_s) * (1.0 - (float(r0_s) / r_row)), 0.0)
            u_sl = u_sl + w_sl * coef
        wf = w_sl.double()
        uf = u_sl.double()
        w_sq = wf.square().sum().clamp(min=1e-24)
        u_sq = uf.square().sum().clamp(min=1e-20)
        wu_dot = (wf * uf).sum()
        pn = float(pn_s)
        un = u_sq.sqrt()
        alpha = lr_d * pn / un
        new_sq = (w_sq - 2.0 * alpha * wu_dot + alpha * alpha * u_sq).clamp(min=1e-24)
        scale = (pn / new_sq.sqrt()).float()
        alpha_f = alpha.float()
        new_sl = ((w_sl - alpha_f * u_sl) * scale) * m_col
        emb[:, lo:hi].copy_(new_sl.to(emb.dtype))


_muon_shard_c_row = _muon_shard_step_row
_muon_shard_c_col = _muon_shard_step_col
_muon_shard_c_row_wd = _muon_shard_step_row_wd
_muon_shard_c_col_wd = _muon_shard_step_col_wd
_adamh_sh1_c = _adamh_sharded_part1
_adamh_sh2_c = _adamh_sharded_part2
_adamh_sh2_wd_c = _adamh_sharded_part2_wd
_emb_slice_adamh_c = _emb_slice_adamh_step


def compile_optim_helpers(**kw):
    global _muon_shard_c_row, _muon_shard_c_col, _muon_shard_c_row_wd, _muon_shard_c_col_wd
    global _adamh_sh1_c, _adamh_sh2_c, _adamh_sh2_wd_c, _emb_slice_adamh_c
    _muon_shard_c_row = torch.compile(_muon_shard_step_row, **kw)
    _muon_shard_c_col = torch.compile(_muon_shard_step_col, **kw)
    _muon_shard_c_row_wd = torch.compile(_muon_shard_step_row_wd, **kw)
    _muon_shard_c_col_wd = torch.compile(_muon_shard_step_col_wd, **kw)
    _adamh_sh1_c = torch.compile(_adamh_sharded_part1, **kw)
    _adamh_sh2_c = torch.compile(_adamh_sharded_part2, **kw)
    _adamh_sh2_wd_c = torch.compile(_adamh_sharded_part2_wd, **kw)
    _emb_slice_adamh_c = torch.compile(_emb_slice_adamh_step, **kw)


enable_compiled_helpers = compile_optim_helpers


class ShardedInklingMuonH:
    """8x ZeRO-1 Canonical-Bucket PE-NorMuonH + Sharded `lm_head` RowEq-AdamH + Flat Adam/AdamW + SWA/EMA."""

    TAIL_ONLY_ZERO: bool = True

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
        emb_slice_adamh: bool = False,
        emb_slice_row_eq: float = 0.0,
        tail_only_zero: bool | None = None,
    ):
        self.model = model
        self.tail_only_zero = ShardedInklingMuonH.TAIL_ONLY_ZERO if tail_only_zero is None else bool(tail_only_zero)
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
        self.emb_slice_adamh = bool(emb_slice_adamh)
        self.emb_slice_row_eq = float(emb_slice_row_eq)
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

        total_sh_numel = 0
        for (d_out, d_in), idx in self.groups.items():
            cnt = len(idx)
            per = (cnt + world - 1) // world if world > 1 else cnt
            total_sh_numel += per * d_out * d_in

        self._total_sh_numel = total_sh_numel
        self._use_flat_slab = bool(self.tail_only_zero and total_sh_numel > 0)
        self._use_triton_slab = bool(
            self._use_flat_slab
            and _HAS_TRITON
            and (dev.type == "cuda" or os.environ.get("NANOTB_TEST_OPTIM_TRITON") == "1")
        )
        self._sh_off = {}
        self._newP_sh_views = {}
        self._slab_grad_views = {}
        self._slab_pad_grad_views = []

        if self._use_flat_slab:
            self._g_tot_slab = torch.zeros((world, total_sh_numel), dtype=torch.float32, device=dev)
            self._g_sh_slab = torch.zeros((total_sh_numel,), dtype=torch.float32, device=dev)
            self._w_act_slab = torch.zeros((world, total_sh_numel), dtype=self.act_dtype, device=dev)
            self._newP_sh_slab = torch.zeros((total_sh_numel,), dtype=self.act_dtype, device=dev)
        else:
            self._g_tot_slab = None
            self._g_sh_slab = None
            self._w_act_slab = None
            self._newP_sh_slab = None

        cur_sh_off = 0
        pack_slot_specs = []
        pack_slot_meta = []
        pack_tile_map = []
        param_slab_offs = [0] * len(self.muon_params)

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
            self.pn_init[key] = torch.linalg.matrix_norm(self.P_sh[key], keepdim=True).clamp(min=1e-10)
            self.buf_sh[key] = torch.zeros_like(self.P_sh[key])
            self.v_bufs[key] = torch.zeros((per,) + v_shape_2d, dtype=torch.float32, device=dev)
            vm = [1.0 if (s0 + k) < cnt else 0.0 for k in range(per)]
            self.valid_mask_sh[key] = torch.tensor(vm, dtype=torch.float32, device=dev).view(per, 1, 1)

            if self._use_flat_slab:
                mat_n = d_out * d_in
                sh_n = per * mat_n
                sh_off = cur_sh_off
                cur_sh_off += sh_n
                self._sh_off[key] = sh_off
                self.g_sh_buf[key] = self._g_sh_slab[sh_off : sh_off + sh_n].view(per, d_out, d_in)
                self._newP_sh_views[key] = self._newP_sh_slab[sh_off : sh_off + sh_n].view(per, d_out, d_in)

                grp_g_views = []
                nt_pack = ((d_out + _MUON_TILE_M - 1) // _MUON_TILE_M) * ((d_in + _MUON_TILE_N - 1) // _MUON_TILE_N)
                for pos in range(tot):
                    r_own = (pos // per) if world > 1 else 0
                    lk = (pos % per) if world > 1 else pos
                    col0 = sh_off + lk * mat_n
                    flat_off = r_own * total_sh_numel + col0
                    w_slot = self._w_act_slab[r_own, col0 : col0 + mat_n].view(d_out, d_in)
                    w_slot.copy_(_canon(p_idx[pos]).detach().to(self.act_dtype))
                    g_slot = self._g_tot_slab[r_own, col0 : col0 + mat_n].view(d_out, d_in)
                    if pos < cnt:
                        oi = idx[pos]
                        grp_g_views.append(g_slot)
                        param_slab_offs[oi] = flat_off
                        self._param_copy_dsts.append(self.muon_params[oi].data)
                        self._param_copy_srcs.append(w_slot.t() if self.is_transposed[oi] else w_slot)
                        slot_i = len(pack_slot_specs)
                        pack_slot_specs.append((self.muon_params[oi], self.is_transposed[oi]))
                    else:
                        self._slab_pad_grad_views.append(g_slot)
                        slot_i = len(pack_slot_specs)
                        pack_slot_specs.append((None, False))
                    pack_slot_meta.append([flat_off, d_out, d_in, 0])
                    for ti in range(nt_pack):
                        pack_tile_map.append([slot_i, ti])
                self._slab_grad_views[key] = grp_g_views
            else:
                w_tot = torch.stack(
                    [_canon(p_idx[k]).detach().to(self.act_dtype) for k in range(tot)]
                ).contiguous()
                self.w_act_tot[key] = w_tot
                self.g_tot_buf[key] = torch.zeros((tot, d_out, d_in), dtype=torch.float32, device=dev)
                self.g_sh_buf[key] = torch.zeros((per, d_out, d_in), dtype=torch.float32, device=dev)

                for pos, oi in enumerate(idx):
                    self._param_copy_dsts.append(self.muon_params[oi].data)
                    self._param_copy_srcs.append(w_tot[pos].t() if self.is_transposed[oi] else w_tot[pos])

        if self._use_triton_slab:
            pin_meta = (dev.type == "cuda")
            n_slots = len(pack_slot_specs)
            self._pack_slot_specs = pack_slot_specs
            self._pack_slot_meta_gpu = torch.tensor(pack_slot_meta, dtype=torch.int64, device=dev)
            self._pack_tile_map_gpu = torch.tensor(pack_tile_map, dtype=torch.int32, device=dev)
            self._n_pack_tiles = len(pack_tile_map)
            self._grad_info_cpu = torch.zeros(n_slots * 4, dtype=torch.int64, pin_memory=pin_meta)
            self._grad_info_mv = memoryview(self._grad_info_cpu.numpy()).cast("B").cast("q")
            self._grad_info_gpu = torch.zeros(n_slots * 4, dtype=torch.int64, device=dev)

            unpack_tile_map = []
            unpack_flags = []
            for pi, p in enumerate(self.muon_params):
                r, c = p.shape
                fl = (1 if self.is_transposed[pi] else 0) | (2 if p.dtype == torch.bfloat16 else 0)
                unpack_flags.append(fl)
                nt_u = ((r + _MUON_TILE_M - 1) // _MUON_TILE_M) * ((c + _MUON_TILE_N - 1) // _MUON_TILE_N)
                for ti in range(nt_u):
                    unpack_tile_map.append([pi, ti])
            self._unpack_slab_offs = param_slab_offs
            self._unpack_tile_map_gpu = torch.tensor(unpack_tile_map, dtype=torch.int32, device=dev)
            self._unpack_flags_gpu = torch.tensor(unpack_flags, dtype=torch.int32, device=dev)
            self._n_unpack_tiles = len(unpack_tile_map)
            self._param_meta_gpu = torch.zeros((len(self.muon_params), 6), dtype=torch.int64, device=dev)
            self._cached_param_ptrs = None
            self._refresh_param_meta()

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

        # Embed + all non-2D trunk parameters
        self.emb = model.embed.weight
        self.emb_pn_init = max(1e-10, float(self.emb.detach().double().norm().item()))
        self.non_2d = [p for p in model.parameters() if p.ndim != 2]
        self.emb_mu = None
        self.emb_nu = None
        self.emb_owner_mask = None
        self.emb_slice_bounds = ()
        self.emb_slice_pn = ()
        self.emb_slice_r0 = ()
        self.emb_slice_req_scale = ()
        if self.emb_slice_adamh:
            self.emb_mu = torch.zeros_like(self.emb, dtype=torch.float32)
            self.emb_nu = torch.zeros_like(self.emb, dtype=torch.float32)
            self._adam_groups_spec = [
                {"params": self.non_2d, "lr": 0.0, "lr_scale": 1.0},
            ]
            self._init_emb_slice_meta()
        elif self.emb_wd > 0.0:
            self._adam_groups_spec = [
                {"params": [self.emb], "lr": 0.0, "lr_scale": 1.0, "weight_decay": self.emb_wd},
                {"params": self.non_2d, "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.0},
            ]
        else:
            self._adam_groups_spec = [
                {"params": [self.emb] + self.non_2d, "lr": 0.0, "lr_scale": 1.0},
            ]

        self.adam_params = [self.emb] + self.non_2d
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
            "Parameter accounting mismatch in ShardedInklingMuonH!"
        )
        self._init_adam()
        self.clear_avgs()

    @torch.no_grad()
    def _init_emb_slice_meta(self):
        V_e, D_e = self.emb.shape
        sr = getattr(self.model, "surface_rows", None)
        mask = torch.ones((V_e, D_e), dtype=torch.float32, device=self.dev)
        if sr is not None and sr.numel() > 0 and D_e >= 8:
            sr_d = sr.to(device=self.dev, dtype=torch.long)
            s1, s2, s3 = D_e // 2, (3 * D_e) // 4, (7 * D_e) // 8
            idx_v = torch.arange(V_e, device=self.dev, dtype=torch.long)
            mask[:, s1:s2] = (idx_v == sr_d[:, 0]).float().unsqueeze(1)
            mask[:, s2:s3] = (idx_v == sr_d[:, 1]).float().unsqueeze(1)
            mask[:, s3:] = (idx_v == sr_d[:, 2]).float().unsqueeze(1)
            bounds = ((0, s1), (s1, s2), (s2, s3), (s3, D_e))
        else:
            bounds = ((0, D_e),)
        self.emb_owner_mask = mask
        self.emb_slice_bounds = bounds
        pns, r0s, reqs = [], [], []
        w_init = self.emb.detach().float()
        for lo, hi in bounds:
            d_s = max(1, hi - lo)
            m_col = mask[:, lo : lo + 1]
            n_act = max(1.0, float(m_col.sum().item()))
            w_sl = w_init[:, lo:hi] * m_col
            pn_s = max(1e-10, float(w_sl.double().norm().item()))
            r0_s = max(1e-10, pn_s / math.sqrt(n_act))
            req_s = (
                float(self.emb_slice_row_eq) * math.sqrt(float(d_s)) / r0_s
                if self.emb_slice_row_eq > 0.0
                else 0.0
            )
            pns.append(pn_s)
            r0s.append(r0_s)
            reqs.append(req_s)
        self.emb_slice_pn = tuple(pns)
        self.emb_slice_r0 = tuple(r0s)
        self.emb_slice_req_scale = tuple(reqs)
        if self.emb_mu is not None:
            self.emb_mu.zero_()
        if self.emb_nu is not None:
            self.emb_nu.zero_()

    def _init_adam(self):
        opt_cls = torch.optim.AdamW if (self.emb_wd > 0.0 and not self.emb_slice_adamh) else torch.optim.Adam
        self.adam = opt_cls(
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
        if self.emb_slice_adamh and self.emb_owner_mask is not None:
            e_tmp = self.emb.detach().clone()
            ge_tmp = torch.zeros_like(self.emb, dtype=torch.float32)
            em_tmp = torch.zeros_like(self.emb_mu)
            en_tmp = torch.zeros_like(self.emb_nu)
            _emb_slice_adamh_c(
                e_tmp, ge_tmp, em_tmp, en_tmp, self.emb_owner_mask,
                self.b1, omb2, one, one, zero, self.eps,
                self.emb_slice_bounds, self.emb_slice_pn, self.emb_slice_r0, self.emb_slice_req_scale,
            )
        if self._use_triton_slab:
            tm_w = torch.zeros((1, 2), dtype=torch.int32, device=self.dev)
            sm_w = torch.tensor([[0, 1, 1, 0]], dtype=torch.int64, device=self.dev)
            gi_w = torch.zeros((1, 4), dtype=torch.int64, device=self.dev)
            sl_fp_w = torch.zeros((1,), dtype=torch.float32, device=self.dev)
            _muon_pack_grads_kernel[(1,)](
                tm_w, sm_w, gi_w, sl_fp_w, BLOCK_M=_MUON_TILE_M, BLOCK_N=_MUON_TILE_N, num_warps=4, num_stages=1
            )
            dst_w = torch.zeros((1, 1), dtype=self.muon_params[0].dtype, device=self.dev)
            pm_w = torch.tensor([[dst_w.data_ptr(), 1, 1, 0, 1, 1]], dtype=torch.int64, device=self.dev)
            fl_w = torch.tensor([2 if dst_w.dtype == torch.bfloat16 else 0], dtype=torch.int32, device=self.dev)
            sl_act_w = torch.zeros((1,), dtype=self.act_dtype, device=self.dev)
            _muon_unpack_params_kernel[(1,)](
                tm_w, pm_w, fl_w, sl_act_w, BLOCK_M=_MUON_TILE_M, BLOCK_N=_MUON_TILE_N, num_warps=4, num_stages=1
            )

    def _refresh_param_meta(self):
        ptrs = [p.data_ptr() for p in self.muon_params]
        if ptrs == self._cached_param_ptrs:
            return
        rows = []
        for pi, p in enumerate(self.muon_params):
            r, c = p.shape
            rows.append([ptrs[pi], p.stride(0), p.stride(1), self._unpack_slab_offs[pi], r, c])
        self._param_meta_gpu.copy_(torch.tensor(rows, dtype=torch.int64), non_blocking=(self.dev.type == "cuda"))
        self._cached_param_ptrs = ptrs

    def _pack_muon_grads(self):
        if self._use_triton_slab:
            bf16_dt = torch.bfloat16
            n_s = len(self._pack_slot_specs)
            flat = [0] * (n_s * 4)
            j = 0
            for p, is_tr in self._pack_slot_specs:
                if p is not None:
                    pg = p.grad
                    if pg is not None:
                        s0, s1 = pg.stride()
                        if is_tr:
                            s0, s1 = s1, s0
                        flat[j] = pg.data_ptr()
                        flat[j + 1] = s0
                        flat[j + 2] = s1
                        flat[j + 3] = (1 if pg.dtype is bf16_dt else 0) | (2 if (s0 == 1 and s1 != 1) else 0)
                j += 4
            self._grad_info_mv[:] = array.array("q", flat)
            self._grad_info_gpu.copy_(self._grad_info_cpu, non_blocking=(self.dev.type == "cuda"))
            _muon_pack_grads_kernel[(self._n_pack_tiles,)](
                self._pack_tile_map_gpu,
                self._pack_slot_meta_gpu,
                self._grad_info_gpu,
                self._g_tot_slab,
                BLOCK_M=_MUON_TILE_M,
                BLOCK_N=_MUON_TILE_N,
                num_warps=4,
                num_stages=1,
            )
            return

        for gv in self._slab_pad_grad_views:
            gv.zero_()
        dsts, srcs = [], []
        for key, idx in self.groups.items():
            g_views = self._slab_grad_views[key]
            for pos, oi in enumerate(idx):
                pg = self.muon_params[oi].grad
                if pg is not None:
                    dsts.append(g_views[pos])
                    srcs.append(pg.t() if self.is_transposed[oi] else pg)
                else:
                    g_views[pos].zero_()
        if dsts:
            torch._foreach_copy_(dsts, srcs)

    def _unpack_muon_params(self):
        if self._use_triton_slab:
            self._refresh_param_meta()
            _muon_unpack_params_kernel[(self._n_unpack_tiles,)](
                self._unpack_tile_map_gpu,
                self._param_meta_gpu,
                self._unpack_flags_gpu,
                self._w_act_slab,
                BLOCK_M=_MUON_TILE_M,
                BLOCK_N=_MUON_TILE_N,
                num_warps=4,
                num_stages=1,
            )
        elif self._param_copy_dsts:
            torch._foreach_copy_(self._param_copy_dsts, self._param_copy_srcs)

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
            self.pn_init[key].copy_(torch.linalg.matrix_norm(self.P_sh[key], keepdim=True).clamp(min=1e-10))
            if self._use_flat_slab:
                d_out, d_in = key
                mat_n = d_out * d_in
                sh_off = self._sh_off[key]
                for k, m_i in enumerate(p_idx):
                    r_own = (k // per) if self.world > 1 else 0
                    lk = (k % per) if self.world > 1 else k
                    col0 = sh_off + lk * mat_n
                    src = self.muon_params[m_i].t() if self.is_transposed[m_i] else self.muon_params[m_i]
                    self._w_act_slab[r_own, col0 : col0 + mat_n].view(d_out, d_in).copy_(src.to(self.act_dtype))
            else:
                for k, m_i in enumerate(p_idx):
                    src = self.muon_params[m_i].t() if self.is_transposed[m_i] else self.muon_params[m_i]
                    self.w_act_tot[key][k].copy_(src.to(self.act_dtype))
            self.buf_sh[key].zero_()
            self.v_bufs[key].zero_()

        self.head_act_pad.zero_()
        self.head_act_pad[:self.head_vocab].copy_(self.head.detach().to(self.act_dtype))
        hsr = getattr(self.model, "head_surface_rows", None)
        self.head_surface_rows = (
            hsr.to(device=self.dev, dtype=torch.long) if (hsr is not None and hsr.numel() > 0) else None
        )
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)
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
        if self.emb_slice_adamh:
            self._init_emb_slice_meta()
        self.h_mu_sh.zero_()
        self.h_nu_sh.zero_()
        self.g_head_sh.zero_()
        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0
        self._init_adam()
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
    def update_swa(self, include_late: bool = False):
        if self.swa_n == 0 or self.swa_P_sh is None:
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
        if include_late:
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
    def update_ema(self, beta_fast: float = 0.94, beta_slow: float = 0.98, pema_gamma: float = 0.0):
        if self.ema_n == 0 or self.ema_fast_P_sh is None:
            self.ema_fast_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.ema_fast_head_sh = self.head_sh.detach().clone()
            self.ema_fast_adam = [p.detach().float().clone() for p in self.adam_params]
            self.ema_slow_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.ema_slow_head_sh = self.head_sh.detach().clone()
            self.ema_slow_adam = [p.detach().float().clone() for p in self.adam_params]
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
        for af_a, as_a, p in zip(self.ema_fast_adam, self.ema_slow_adam, self.adam_params):
            pf = p.detach().float()
            af_a.lerp_(pf, af)
            as_a.lerp_(pf, as_)

    @torch.no_grad()
    def _gather_sharded_into_model(self, P_src, head_src, adam_src, spherical_ref=None, head_spherical_ref=None):
        if self._final_adam_backup is None:
            self._final_adam_backup = [p.detach().clone() for p in self.adam_params]
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"
        for key, idx in self.groups.items():
            cnt = len(idx)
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
                src = full_fp32[:cnt]
            else:
                src = sh_t[:cnt]
            for pos_in_grp, orig_i in enumerate(idx):
                mat = src[pos_in_grp].t() if self.is_transposed[orig_i] else src[pos_in_grp]
                self.muon_params[orig_i].copy_(mat)
        V, D = self.head_vocab, self.head.shape[1]
        h_sh = head_src
        if head_spherical_ref is not None:
            sq = torch.stack((
                head_spherical_ref.double().square().sum(),
                h_sh.double().square().sum(),
            ))
            if use_dist:
                dist.all_reduce(sq, op=dist.ReduceOp.SUM)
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
        for p, acc in zip(self.adam_params, adam_src):
            p.copy_(acc.to(p.dtype))
        self.model._ws_dirty = True
        return True

    @torch.no_grad()
    def sync_avg_to_model(self, kind: str) -> bool:
        if kind == "swa" and self.swa_n >= 1 and self.swa_P_sh is not None:
            return self._gather_sharded_into_model(self.swa_P_sh, self.swa_head_sh, self.swa_adam)
        if kind == "swa_sph" and self.swa_n >= 1 and self.swa_P_sh is not None:
            return self._gather_sharded_into_model(
                self.swa_P_sh, self.swa_head_sh, self.swa_adam,
                spherical_ref=self.P_sh, head_spherical_ref=self.head_sh,
            )
        if kind in ("swa_sph07", "swa_sph05") and self.swa_n >= 1 and self.swa_P_sh is not None:
            if self._final_adam_backup is None:
                self._final_adam_backup = [p.detach().clone() for p in self.adam_params]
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
            if self._final_adam_backup is None:
                self._final_adam_backup = [p.detach().clone() for p in self.adam_params]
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
            if self._final_adam_backup is None:
                self._final_adam_backup = [p.detach().clone() for p in self.adam_params]
            b_P = {k: 0.5 * (self.swa_P_sh[k] + self.P_sh[k]) for k in self.P_sh}
            b_h = 0.5 * (self.swa_head_sh + self.head_sh)
            b_a = [0.5 * (a + b.float()) for a, b in zip(self.swa_adam, self._final_adam_backup)]
            return self._gather_sharded_into_model(b_P, b_h, b_a)
        return False

    @torch.no_grad()
    def restore_final_to_model(self):
        if self._final_adam_backup is not None:
            for p, bak in zip(self.adam_params, self._final_adam_backup):
                p.copy_(bak)
        return self.sync_fp32_to_model()

    @torch.no_grad()
    def norm_ratios(self):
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
        self.adam_flat_buf.zero_()
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                p.grad = fv

    @torch.no_grad()
    def sync_fp32_to_model(self):
        """Gathers sharded FP32 master trunk & `lm_head` weights into `model` and returns gathered `row_nu` (`[V]`)."""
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
        fball_radius_scale: float = 1.0,
    ):
        self.t += 1
        self._final_adam_backup = None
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
        rs_works = []
        if self._use_flat_slab:
            self._pack_muon_grads()
            # 3. Single fused FP32 Muon `reduce_scatter_tensor` across all shape buckets
            if use_dist and not is_gloo:
                rs_works.append(
                    dist.reduce_scatter_tensor(
                        self._g_sh_slab, self._g_tot_slab, op=dist.ReduceOp.AVG, async_op=True
                    )
                )
            elif is_gloo:
                dist.all_reduce(self._g_tot_slab, op=dist.ReduceOp.AVG)
                self._g_sh_slab.copy_(self._g_tot_slab[self.rank])
            else:
                self._g_sh_slab.copy_(self._g_tot_slab[self.rank])
        else:
            for key, idx in self.groups.items():
                if self.tail_only_zero:
                    if self.has_padding[key]:
                        self.g_tot_buf[key][len(idx):].zero_()
                    dsts, srcs = [], []
                    for pos, oi in enumerate(idx):
                        pg = self.muon_params[oi].grad
                        if pg is not None:
                            dsts.append(self.g_tot_buf[key][pos])
                            srcs.append(pg.t() if self.is_transposed[oi] else pg)
                        else:
                            self.g_tot_buf[key][pos].zero_()
                else:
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
        if self._use_flat_slab:
            sq_muon = self._g_sh_slab.square().sum()
        else:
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
        if self.head_wd > 0.0:
            head_bf16_sh = _adamh_sh2_wd_c(
                self.head_sh, u_head_sh, head_scalars, lr_t, self.head_pn_init, self.head_wd, self.act_dtype
            ).contiguous()
        else:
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
        if self._use_flat_slab:
            for key in self.groups:
                d_out, d_in = key
                if self.muon_wd > 0.0:
                    fn = _muon_shard_c_col_wd if d_out < d_in else _muon_shard_c_row_wd
                    newP_bf16_sh = fn(
                        self.P_sh[key], self.pn_init[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key],
                        clip_muon, mom_t, lr_t, self.muon_wd, v_alpha_muon, bc2_muon, fball_scale_t, self.act_dtype,
                    )
                else:
                    fn = _muon_shard_c_col if d_out < d_in else _muon_shard_c_row
                    newP_bf16_sh = fn(
                        self.P_sh[key], self.pn_init[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key],
                        clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_scale_t, self.act_dtype,
                    )
                self._newP_sh_views[key].copy_(newP_bf16_sh)
            if use_dist:
                if is_gloo:
                    dist.all_gather(list(self._w_act_slab.unbind(0)), self._newP_sh_slab)
                else:
                    ag_srcs.append(self._newP_sh_slab)
                    ag_works.append(dist.all_gather_into_tensor(self._w_act_slab, self._newP_sh_slab, async_op=True))
            else:
                self._w_act_slab[self.rank].copy_(self._newP_sh_slab)
        else:
            for key in self.groups:
                d_out, d_in = key
                if self.muon_wd > 0.0:
                    fn = _muon_shard_c_col_wd if d_out < d_in else _muon_shard_c_row_wd
                    newP_bf16_sh = fn(
                        self.P_sh[key], self.pn_init[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key],
                        clip_muon, mom_t, lr_t, self.muon_wd, v_alpha_muon, bc2_muon, fball_scale_t, self.act_dtype,
                    ).contiguous()
                else:
                    fn = _muon_shard_c_col if d_out < d_in else _muon_shard_c_row
                    newP_bf16_sh = fn(
                        self.P_sh[key], self.pn_init[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key],
                        clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_scale_t, self.act_dtype,
                    ).contiguous()
                if use_dist:
                    if is_gloo:
                        dist.all_gather(list(self.w_act_tot[key].chunk(self.world, dim=0)), newP_bf16_sh)
                    else:
                        ag_srcs.append(newP_bf16_sh)
                        ag_works.append(dist.all_gather_into_tensor(self.w_act_tot[key], newP_bf16_sh, async_op=True))
                else:
                    self.w_act_tot[key].copy_(newP_bf16_sh)

        # 8. Overlap Window #2: Zero-copy 2-slice `(emb, non_2d)` clip + fused Adam/AdamW overlapped with `ag_works`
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
        if self.emb_slice_adamh and self.emb_owner_mask is not None:
            _emb_slice_adamh_c(
                self.emb,
                self._adam_clip_slices[0].view_as(self.emb),
                self.emb_mu,
                self.emb_nu,
                self.emb_owner_mask,
                self.b1,
                one_m_b2_h,
                bc1_h,
                bc2_h,
                lr_t,
                self.eps,
                self.emb_slice_bounds,
                self.emb_slice_pn,
                self.emb_slice_r0,
                self.emb_slice_req_scale,
            )

        for wk in ag_works:
            wk.wait()
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)
        if self._use_flat_slab:
            self._unpack_muon_params()
        elif self._param_copy_dsts:
            torch._foreach_copy_(self._param_copy_dsts, self._param_copy_srcs)
        if self.head_surface_rows is None:
            self.head.copy_(self.head_act[:self.head_vocab])
        elif self.world == 1:
            self.head.copy_(self.head_sh[:self.head_vocab])
        return stats

    @torch.no_grad()
    def rank_state_dict(self) -> dict:
        """Exact per-rank optimizer state for bit-identical multi-segment resume (`wq --partial`)."""
        def _clone_dict(d):
            if d is None:
                return None
            return {k: v.detach().cpu().clone() for k, v in d.items()}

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
            "P_sh": _clone_dict(self.P_sh),
            "pn_init": _clone_dict(self.pn_init),
            "buf_sh": _clone_dict(self.buf_sh),
            "v_bufs": _clone_dict(self.v_bufs),
            "head_sh": self.head_sh.detach().cpu().clone(),
            "h_mu_sh": self.h_mu_sh.detach().cpu().clone(),
            "h_nu_sh": self.h_nu_sh.detach().cpu().clone(),
            "swa_n": int(self.swa_n),
            "swa_P_sh": _clone_dict(self.swa_P_sh),
            "swa_head_sh": None if self.swa_head_sh is None else self.swa_head_sh.detach().cpu().clone(),
            "swa_late_n": int(self.swa_late_n),
            "swa_late_P_sh": _clone_dict(self.swa_late_P_sh),
            "swa_late_head_sh": None if self.swa_late_head_sh is None else self.swa_late_head_sh.detach().cpu().clone(),
            "ema_n": int(self.ema_n),
            "pema_w_sum": float(self.pema_w_sum),
            "ema_fast_P_sh": _clone_dict(self.ema_fast_P_sh),
            "ema_fast_head_sh": None if self.ema_fast_head_sh is None else self.ema_fast_head_sh.detach().cpu().clone(),
            "ema_slow_P_sh": _clone_dict(self.ema_slow_P_sh),
            "ema_slow_head_sh": None if self.ema_slow_head_sh is None else self.ema_slow_head_sh.detach().cpu().clone(),
        }
        if self.rank == 0:
            if self._use_flat_slab:
                w_tot_cpu = {}
                for key in self.groups:
                    d_out, d_in = key
                    per = self.P_sh[key].shape[0]
                    tot = len(self.padded_idx[key])
                    sh_off = self._sh_off[key]
                    sh_n = per * d_out * d_in
                    w_tot_cpu[key] = (
                        self._w_act_slab[:, sh_off : sh_off + sh_n]
                        .contiguous()
                        .view(tot, d_out, d_in)
                        .detach()
                        .cpu()
                        .clone()
                    )
                sd["w_act_tot"] = w_tot_cpu
            else:
                sd["w_act_tot"] = _clone_dict(self.w_act_tot)
            sd["head_act_pad"] = self.head_act_pad.detach().cpu().clone()
            sd["adam_state"] = self.adam.state_dict()
            if self.emb_slice_adamh:
                sd["emb_master"] = self.emb.detach().cpu().clone()
                sd["emb_mu"] = None if self.emb_mu is None else self.emb_mu.detach().cpu().clone()
                sd["emb_nu"] = None if self.emb_nu is None else self.emb_nu.detach().cpu().clone()
                sd["emb_slice_pn"] = tuple(self.emb_slice_pn)
                sd["emb_slice_r0"] = tuple(self.emb_slice_r0)
                sd["emb_slice_req_scale"] = tuple(self.emb_slice_req_scale)
            sd["swa_adam"] = _clone_list(self.swa_adam)
            sd["swa_late_adam"] = _clone_list(self.swa_late_adam)
            sd["ema_fast_adam"] = _clone_list(self.ema_fast_adam)
            sd["ema_slow_adam"] = _clone_list(self.ema_slow_adam)
        return sd

    @torch.no_grad()
    def load_rank_state_dict(self, rank_sd: dict, shared_sd: dict):
        """Restores exact per-rank + rank-0-shared optimizer state onto `self.dev` without perturbing BF16 buffers."""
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

        for key in self.groups:
            self.P_sh[key].copy_(rank_sd["P_sh"][key].to(self.dev))
            self.pn_init[key].copy_(rank_sd["pn_init"][key].to(self.dev))
            self.buf_sh[key].copy_(rank_sd["buf_sh"][key].to(self.dev))
            self.v_bufs[key].copy_(rank_sd["v_bufs"][key].to(self.dev))
            w_src = shared_sd["w_act_tot"][key].to(device=self.dev, dtype=self.act_dtype)
            if self._use_flat_slab:
                d_out, d_in = key
                per = self.P_sh[key].shape[0]
                sh_off = self._sh_off[key]
                sh_n = per * d_out * d_in
                self._w_act_slab[:, sh_off : sh_off + sh_n].copy_(w_src.contiguous().view(self.world, sh_n))
            else:
                self.w_act_tot[key].copy_(w_src)

        self.head_sh.copy_(rank_sd["head_sh"].to(self.dev))
        self.h_mu_sh.copy_(rank_sd["h_mu_sh"].to(self.dev))
        self.h_nu_sh.copy_(rank_sd["h_nu_sh"].to(self.dev))
        self.head_act_pad.copy_(shared_sd["head_act_pad"].to(device=self.dev, dtype=self.act_dtype))

        self.adam.load_state_dict(shared_sd["adam_state"])
        for st_val in self.adam.state.values():
            for k, v in list(st_val.items()):
                if torch.is_tensor(v):
                    st_val[k] = v.to(self.dev)
        if self.emb_slice_adamh:
            if "emb_master" in shared_sd and shared_sd["emb_master"] is not None:
                self.emb.copy_(shared_sd["emb_master"].to(device=self.dev, dtype=self.emb.dtype))
            if self.emb_mu is not None and shared_sd.get("emb_mu") is not None:
                self.emb_mu.copy_(shared_sd["emb_mu"].to(device=self.dev, dtype=torch.float32))
            if self.emb_nu is not None and shared_sd.get("emb_nu") is not None:
                self.emb_nu.copy_(shared_sd["emb_nu"].to(device=self.dev, dtype=torch.float32))
            if "emb_slice_pn" in shared_sd:
                self.emb_slice_pn = tuple(shared_sd["emb_slice_pn"])
                self.emb_slice_r0 = tuple(shared_sd["emb_slice_r0"])
                self.emb_slice_req_scale = tuple(shared_sd["emb_slice_req_scale"])

        def _to_dev_dict(d):
            if d is None:
                return None
            return {k: v.to(self.dev) for k, v in d.items()}

        def _to_dev_list(lst):
            if lst is None:
                return None
            return [x.to(self.dev) for x in lst]

        self.swa_n = int(rank_sd.get("swa_n", 0))
        self.swa_P_sh = _to_dev_dict(rank_sd.get("swa_P_sh"))
        sh_s = rank_sd.get("swa_head_sh")
        self.swa_head_sh = None if sh_s is None else sh_s.to(self.dev)
        self.swa_adam = _to_dev_list(shared_sd.get("swa_adam"))

        self.swa_late_n = int(rank_sd.get("swa_late_n", 0))
        self.swa_late_P_sh = _to_dev_dict(rank_sd.get("swa_late_P_sh"))
        sh_sl = rank_sd.get("swa_late_head_sh")
        self.swa_late_head_sh = None if sh_sl is None else sh_sl.to(self.dev)
        self.swa_late_adam = _to_dev_list(shared_sd.get("swa_late_adam"))

        self.ema_n = int(rank_sd.get("ema_n", 0))
        self.pema_w_sum = float(rank_sd.get("pema_w_sum", 0.0))
        self.ema_fast_P_sh = _to_dev_dict(rank_sd.get("ema_fast_P_sh"))
        sh_ef = rank_sd.get("ema_fast_head_sh")
        self.ema_fast_head_sh = None if sh_ef is None else sh_ef.to(self.dev)
        self.ema_fast_adam = _to_dev_list(shared_sd.get("ema_fast_adam"))
        self.ema_slow_P_sh = _to_dev_dict(rank_sd.get("ema_slow_P_sh"))
        sh_es = rank_sd.get("ema_slow_head_sh")
        self.ema_slow_head_sh = None if sh_es is None else sh_es.to(self.dev)
        self.ema_slow_adam = _to_dev_list(shared_sd.get("ema_slow_adam"))

        if self._use_flat_slab:
            self._unpack_muon_params()
        elif self._param_copy_dsts:
            torch._foreach_copy_(self._param_copy_dsts, self._param_copy_srcs)
        if self.head_surface_rows is None:
            self.head.copy_(self.head_act[:self.head_vocab])
        elif self.world == 1:
            self.head.copy_(self.head_sh[:self.head_vocab])
        self._final_adam_backup = None

    @torch.no_grad()
    def export_folded_eval_state_dict(self, use_ema_slow: bool = False, avg_kind: str = "final") -> dict | None:
        """Gathers FP32 master weights (or `swa_sph05` / `ema_slow_sph075` / `ema_slow`) into a rank-0 CPU `state_dict`
        with `DualSurface` folded into cloned `embed.weight` and `lm_head.weight`, WITHOUT mutating live training state!
        """
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"

        use_swa_sph05 = bool(avg_kind == "swa_sph05" and self.swa_n >= 1 and self.swa_P_sh is not None)
        use_ema = bool(
            (not use_swa_sph05)
            and (use_ema_slow or avg_kind in ("ema_slow", "ema_slow_sph075"))
            and self.ema_n >= 1
            and self.ema_slow_P_sh is not None
        )
        use_ema_sph075 = bool(use_ema and avg_kind == "ema_slow_sph075")

        if use_swa_sph05:
            P_src = {}
            for key in self.groups:
                b_sh = 0.5 * self.swa_P_sh[key] + 0.5 * self.P_sh[key]
                n_ref = torch.linalg.matrix_norm(self.P_sh[key], keepdim=True).clamp(min=1e-10)
                n_cur = torch.linalg.matrix_norm(b_sh, keepdim=True).clamp(min=1e-10)
                P_src[key] = b_sh * (n_ref / n_cur)
            b_h = 0.5 * self.swa_head_sh + 0.5 * self.head_sh
            sq = torch.stack((
                self.head_sh.double().square().sum(),
                b_h.double().square().sum(),
            ))
            if use_dist:
                dist.all_reduce(sq, op=dist.ReduceOp.SUM)
            h_scale = (sq[0].clamp(min=1e-24).sqrt() / sq[1].clamp(min=1e-24).sqrt()).float()
            head_src = b_h * h_scale
            adam_src = [0.5 * a + 0.5 * p.detach().float() for a, p in zip(self.swa_adam, self.adam_params)]
        elif use_ema_sph075:
            P_src = {}
            for key in self.groups:
                b_sh = 0.75 * self.ema_slow_P_sh[key] + 0.25 * self.P_sh[key]
                n_ref = torch.linalg.matrix_norm(self.P_sh[key], keepdim=True).clamp(min=1e-10)
                n_cur = torch.linalg.matrix_norm(b_sh, keepdim=True).clamp(min=1e-10)
                P_src[key] = b_sh * (n_ref / n_cur)
            b_h = 0.75 * self.ema_slow_head_sh + 0.25 * self.head_sh
            sq = torch.stack((
                self.head_sh.double().square().sum(),
                b_h.double().square().sum(),
            ))
            if use_dist:
                dist.all_reduce(sq, op=dist.ReduceOp.SUM)
            h_scale = (sq[0].clamp(min=1e-24).sqrt() / sq[1].clamp(min=1e-24).sqrt()).float()
            head_src = b_h * h_scale
            adam_src = [0.75 * a + 0.25 * p.detach().float() for a, p in zip(self.ema_slow_adam, self.adam_params)]
        else:
            P_src = self.ema_slow_P_sh if use_ema else self.P_sh
            head_src = self.ema_slow_head_sh if use_ema else self.head_sh
            adam_src = self.ema_slow_adam if use_ema else [p.detach().float() for p in self.adam_params]

        gathered_muon = {}
        for key, idx in self.groups.items():
            cnt = len(idx)
            sh_t = P_src[key].contiguous()
            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                if is_gloo:
                    dist.all_gather(list(full_fp32.chunk(self.world, dim=0)), sh_t)
                else:
                    dist.all_gather_into_tensor(full_fp32, sh_t)
                src = full_fp32[:cnt]
            else:
                src = sh_t[:cnt]
            if self.rank == 0:
                for pos_in_grp, orig_i in enumerate(idx):
                    mat = src[pos_in_grp].t() if self.is_transposed[orig_i] else src[pos_in_grp]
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
                if self.emb_slice_adamh and self.emb_slice_bounds and (use_swa_sph05 or use_ema_sph075):
                    emb_live_cpu = self.emb.detach().float().cpu()
                    for lo, hi in self.emb_slice_bounds:
                        ref_sq = emb_live_cpu[:, lo:hi].double().square().sum()
                        cur_sq = t_out[:, lo:hi].double().square().sum()
                        if ref_sq > 0.0 and cur_sq > 0.0:
                            s_f = (ref_sq.clamp(min=1e-24).sqrt() / cur_sq.clamp(min=1e-24).sqrt()).float()
                            t_out[:, lo:hi].mul_(s_f)
                elif use_ema_sph075:
                    emb_live_cpu = self.emb.detach().float().cpu()
                    ref_sq = emb_live_cpu.double().square().sum()
                    cur_sq = t_out.double().square().sum()
                    if ref_sq > 0.0 and cur_sq > 0.0:
                        t_out.mul_((ref_sq.clamp(min=1e-24).sqrt() / cur_sq.clamp(min=1e-24).sqrt()).float())
                sr = getattr(self.model, "surface_rows", None)
                if sr is not None and sr.numel() > 0:
                    LEX.fold_surface_rows_(t_out, sr.detach().cpu())
                out_sd[name] = t_out
            elif pid in gathered_muon:
                out_sd[name] = gathered_muon[pid]
            elif pid in adam_map:
                t_out = adam_map[pid]
                if use_ema_sph075 and p.ndim >= 2:
                    p_live_cpu = p.detach().float().cpu()
                    ref_sq = p_live_cpu.double().square().sum()
                    cur_sq = t_out.double().square().sum()
                    if ref_sq > 0.0 and cur_sq > 0.0:
                        t_out.mul_((ref_sq.clamp(min=1e-24).sqrt() / cur_sq.clamp(min=1e-24).sqrt()).float())
                out_sd[name] = t_out
            else:
                out_sd[name] = p.detach().float().cpu().clone()
        return out_sd


ShardedSplitMuonH = ShardedInklingMuonH
