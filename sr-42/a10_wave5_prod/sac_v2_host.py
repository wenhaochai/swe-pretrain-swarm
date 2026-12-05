"""Minimal Fixed-Mode Wave-5 Selective Activation Checkpointing (`sac_v2*`) for Live `1.2B` Ladder (Area A10, sr-42).

Self-contained fixed-mode host drop-in tailored to `@nanotb-host`'s stripped live-ladder checkpointing
(`#8ed854e #32`, `#aad67c1 #32/#33/#36`, `#dbc99fe #25`):
  - Zero import-time `os.environ` or `torch._dynamo.config` mutations (`python3 -I` clean).
  - Zero `INKLING_CKPT_MODE` / `VRAM_UTIL_CAP` auto-planners, zero `sr63` / `A9` hooks, zero custom C++ ops.
  - Zero changes to `model.py`, `130M`/`300M`/`520M` (`checkpoint_loop=False`), prior kernel sets, or checkpoint keys.
  - `torch.inference_mode()` / `torch.no_grad()` safe (`0.0` diff across `inference_mode`, `no_grad`, `default`).
  - Natively composes with Area `A4` (`Part A` `static_sconv_scale`/`static_sconv_res`/`sconv_res3_bwd_op`,
    `Part B` `M._FULL_PRE`/`sr71::dyn_sconv`, `Part C` `static_sconv_kv`), Area `A5` (`inkling_attnres_v2` /
    `sr37_attnres_fwd_smear` / `sr38_qk_clip_norm`), and Area `A6` (`_A6_MLP`).

Orthogonal HBM & Traffic Stack on `1.2B` (`18L, D=2048, I=5696, N=32,768`):
  1. `A4 Part A` (`69.10 -> 64.73 GiB` on live `gd_a2 + sac_full`) eliminates `sc_attn` + `sc_mlp` (`-4.38 GiB`).
  2. `A10 Wave-5` (`sac_v2_exact` / `sac_v2` / `sac_v2_pre`) eliminates `_BlockAttnRes1Fn`'s saved `p_c`
     (`[32768, 2048]` FP32 = `-4.50 GiB` across 18 layers) via `saved_tensors_hooks`, routes transient `residual`
     through `_TransientResSourceFn` (`0` bytes in `AccumulateGrad`, `0` FP32 `d_res` write via `sconv_res3_bwd_op`,
     fused `g_f = dp.float() + d_out.float()`), caches step-versioned BF16 weights (`+1.45/+1.69 GiB` persistent ->
     net `-3.3 to -3.5 GiB` below `A4`, `~61.2-61.5 GiB` reserved), uses `torch.mm(..., out_dtype=torch.float32)`
     single-rounding wgrads (`sac_v2*`), and fuses 5-way sliding pre-attention GEMMs (`sac_v2_pre`).
"""
from __future__ import annotations

import sys
import weakref
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_ckpt

DEFAULT_MODE: str = "sac_v2_pre"
FORCE_FP32_MLP: bool = False

_BF16_WEIGHT_CACHE: dict[int, tuple] = {}
_PACKED_RES_SENTINEL = object()


def clear_sac_weight_cache() -> None:
    """Clear step-versioned BF16 weight cache (call on kernel-set / mode switch if needed)."""
    _BF16_WEIGHT_CACHE.clear()


def _weight_as_dt(w: torch.Tensor, dt: torch.dtype, use_cache: bool) -> torch.Tensor:
    if w.dtype == dt:
        return w
    if (
        not use_cache
        or not w.is_cuda
        or dt != torch.bfloat16
        or torch.cuda.is_current_stream_capturing()
    ):
        return w.to(dt)
    wid = id(w)
    ver = w._version
    ptr = w.data_ptr()
    entry = _BF16_WEIGHT_CACHE.get(wid)
    if entry is not None:
        w_ref, cached_ver, cached_ptr, buf = entry
        if w_ref() is w and buf.device == w.device and buf.shape == w.shape:
            if cached_ver != ver or cached_ptr != ptr:
                buf.copy_(w)
                _BF16_WEIGHT_CACHE[wid] = (w_ref, ver, ptr, buf)
            return buf
    buf = w.to(dt)

    def _cleanup(_ref, k=wid):
        cur = _BF16_WEIGHT_CACHE.get(k)
        if cur is not None and cur[0] is _ref:
            _BF16_WEIGHT_CACHE.pop(k, None)

    _BF16_WEIGHT_CACHE[wid] = (weakref.ref(w, _cleanup), ver, ptr, buf)
    return buf


def _mm_wgrad(grad_t: torch.Tensor, act_2d: torch.Tensor, w_dtype: torch.dtype, fast_bwd: bool) -> torch.Tensor:
    if fast_bwd and grad_t.is_cuda and grad_t.dtype == torch.bfloat16 and w_dtype == torch.float32:
        return torch.mm(grad_t, act_2d, out_dtype=torch.float32)
    return torch.mm(grad_t, act_2d).to(w_dtype)


# ------------------------------------------------------------------------------
# Inductor-Compiled Elementwise Helpers
# ------------------------------------------------------------------------------
def _attn_gate_fwd_eager(attn_2d: torch.Tensor, gate_raw: torch.Tensor) -> torch.Tensor:
    return (attn_2d.float() * torch.sigmoid(gate_raw.float())).to(gate_raw.dtype)


def _attn_gate_bwd_eager(attn_2d: torch.Tensor, gate_raw: torch.Tensor, d_gated: torch.Tensor):
    dt = gate_raw.dtype
    af = attn_2d.float()
    sig = torch.sigmoid(gate_raw.float())
    dg = d_gated.float()
    gated = (af * sig).to(dt)
    d_attn_2d = (dg * sig).to(attn_2d.dtype)
    d_gate_raw = (torch.ops.aten.sigmoid_backward.default(dg * af, sig)).to(dt)
    return gated, d_attn_2d, d_gate_raw


def _swiglu_fwd_eager(gate_dt: torch.Tensor, up_dt: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    gf = gate_dt.float()
    uf = up_dt.float()
    tg = torch.tanh(gf / gate_cap)
    tu = torch.tanh(uf / up_cap)
    sig = torch.sigmoid(gf)
    return (tg * gate_cap * sig * (tu * up_cap)).to(gate_dt.dtype)


def _swiglu_bwd_and_act_eager(
    gate_dt: torch.Tensor, up_dt: torch.Tensor, d_act_dt: torch.Tensor, gate_cap: float, up_cap: float
):
    dt = gate_dt.dtype
    gf = gate_dt.float()
    uf = up_dt.float()
    da = d_act_dt.float()
    tg = torch.tanh(gf / gate_cap)
    tu = torch.tanh(uf / up_cap)
    sig = torch.sigmoid(gf)
    gc = tg * gate_cap
    gs = gc * sig
    uc = tu * up_cap
    act = (gs * uc).to(dt)
    d_up = (torch.ops.aten.tanh_backward.default(da * gs * up_cap, tu) / up_cap).to(dt)
    d_gs = da * uc
    d_sig = torch.ops.aten.sigmoid_backward.default(d_gs * gc, sig)
    d_tg = torch.ops.aten.tanh_backward.default(d_gs * sig * gate_cap, tg) / gate_cap
    d_gate = (d_sig + d_tg).to(dt)
    return act, d_gate, d_up


def _post_attn_scale_eager(sc_out: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
    sf = sc_out.float()
    return sf * scale.float() if scale is not None else sf


def _post_attn_scale_add_eager(
    sc_out: torch.Tensor, scale: torch.Tensor | None, block_residual: torch.Tensor
) -> torch.Tensor:
    sf = sc_out.float()
    a_f32 = sf * scale.float() if scale is not None else sf
    return block_residual.float() + a_f32


def _post_mlp_tail_eager(
    sc_out: torch.Tensor, scale: torch.Tensor | None, residual: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    sf = sc_out.float()
    m_f32 = sf * scale.float() if scale is not None else sf
    return (residual + m_f32).to(out_dtype)


def _post_mlp_tail_bwd_eager(
    d_out: torch.Tensor, sc_out: torch.Tensor, scale: torch.Tensor, res_dtype: torch.dtype
):
    g_f = d_out.float()
    sc_f = sc_out.float()
    d_scale = (g_f * sc_f).sum(dim=0).to(scale.dtype).reshape(scale.shape)
    d_sc = (g_f * scale.float()).to(sc_out.dtype)
    d_res = g_f.to(res_dtype)
    return d_sc, d_scale, d_res


def _attn_tail_v2_bwd_boundary_eager(
    dp: torch.Tensor, d_out: torch.Tensor, sc_out: torch.Tensor, scale: torch.Tensor
):
    g_f = dp.float() + d_out.float()
    sc_f = sc_out.float()
    d_scale = (g_f * sc_f).sum(dim=0).to(scale.dtype).reshape(scale.shape)
    d_sc = (g_f * scale.float()).to(sc_out.dtype)
    return d_sc, d_scale


def _attn_tail_v2_bwd_add_eager(
    dp: torch.Tensor, d_out: torch.Tensor, sc_out: torch.Tensor, scale: torch.Tensor, br_dtype: torch.dtype
):
    g_f = dp.float() + d_out.float()
    sc_f = sc_out.float()
    d_scale = (g_f * sc_f).sum(dim=0).to(scale.dtype).reshape(scale.shape)
    d_sc = (g_f * scale.float()).to(sc_out.dtype)
    d_br = g_f.to(br_dtype)
    return d_sc, d_scale, d_br


def _attn_tail_v2_g2_sum_eager(dp: torch.Tensor, d_out: torch.Tensor) -> torch.Tensor:
    return dp.float() + d_out.float()


def _attn_tail_v2_g2_sum_add_eager(dp: torch.Tensor, d_out: torch.Tensor, br_dtype: torch.dtype):
    g_f = dp.float() + d_out.float()
    return g_f, g_f.to(br_dtype)


def _slide_pre_clips_eager(
    q_3d: torch.Tensor,
    q_scale_2d: torch.Tensor,
    k_3d: torch.Tensor,
    v_3d: torch.Tensor,
    sinks_dt: torch.Tensor,
    rel_3d: torch.Tensor,
    rel_scale_2d: torch.Tensor,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    dt = q_3d.dtype
    qf = q_3d.float() * q_scale_2d.float()
    qn = qf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    q = (qf * (qk_clip / qn).clamp(max=1.0)).to(dt)

    kf = k_3d.float()
    kn = kf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    k = (kf * (qk_clip / kn).clamp(max=1.0)).to(dt)

    vf = v_3d.float()
    v = (vf * torch.rsqrt(vf.pow(2).mean(-1, keepdim=True) + eps)).to(dt)

    sinks = sinks_dt.float()
    rf = rel_3d.float() * rel_scale_2d.float()
    rn = rf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    rel_states = (rf * (rel_clip / rn).clamp(max=1.0)).to(dt)
    return q, k, v, rel_states, sinks


_ATTN_GATE_FWD = _attn_gate_fwd_eager
_ATTN_GATE_BWD = _attn_gate_bwd_eager
_SWIGLU_FWD = _swiglu_fwd_eager
_SWIGLU_BWD_ACT = _swiglu_bwd_and_act_eager
_POST_ATTN_SCALE = _post_attn_scale_eager
_POST_ATTN_SCALE_ADD = _post_attn_scale_add_eager
_POST_MLP_TAIL = _post_mlp_tail_eager
_POST_MLP_TAIL_BWD = _post_mlp_tail_bwd_eager
_ATTN_TAIL_V2_BWD_BOUNDARY = _attn_tail_v2_bwd_boundary_eager
_ATTN_TAIL_V2_BWD_ADD = _attn_tail_v2_bwd_add_eager
_ATTN_TAIL_V2_G2_SUM = _attn_tail_v2_g2_sum_eager
_ATTN_TAIL_V2_G2_SUM_ADD = _attn_tail_v2_g2_sum_add_eager
_SLIDE_PRE_CLIPS = _slide_pre_clips_eager
_COMPILED = False


def compile_sac_v2_helpers(**kw) -> None:
    """Compile elementwise SAC v2 helpers with TorchInductor on CUDA (call once alongside `M.compile_blocks()`)."""
    global _ATTN_GATE_FWD, _ATTN_GATE_BWD, _SWIGLU_FWD, _SWIGLU_BWD_ACT
    global _POST_ATTN_SCALE, _POST_ATTN_SCALE_ADD, _POST_MLP_TAIL, _POST_MLP_TAIL_BWD
    global _ATTN_TAIL_V2_BWD_BOUNDARY, _ATTN_TAIL_V2_BWD_ADD
    global _ATTN_TAIL_V2_G2_SUM, _ATTN_TAIL_V2_G2_SUM_ADD
    global _SLIDE_PRE_CLIPS, _COMPILED
    if _COMPILED or not torch.cuda.is_available():
        return
    ckw = dict(kw)
    _ATTN_GATE_FWD = torch.compile(_attn_gate_fwd_eager, **ckw)
    _ATTN_GATE_BWD = torch.compile(_attn_gate_bwd_eager, **ckw)
    _SWIGLU_FWD = torch.compile(_swiglu_fwd_eager, **ckw)
    _SWIGLU_BWD_ACT = torch.compile(_swiglu_bwd_and_act_eager, **ckw)
    _POST_ATTN_SCALE = torch.compile(_post_attn_scale_eager, **ckw)
    _POST_ATTN_SCALE_ADD = torch.compile(_post_attn_scale_add_eager, **ckw)
    _POST_MLP_TAIL = torch.compile(_post_mlp_tail_eager, **ckw)
    _POST_MLP_TAIL_BWD = torch.compile(_post_mlp_tail_bwd_eager, **ckw)
    _ATTN_TAIL_V2_BWD_BOUNDARY = torch.compile(_attn_tail_v2_bwd_boundary_eager, **ckw)
    _ATTN_TAIL_V2_BWD_ADD = torch.compile(_attn_tail_v2_bwd_add_eager, **ckw)
    _ATTN_TAIL_V2_G2_SUM = torch.compile(_attn_tail_v2_g2_sum_eager, **ckw)
    _ATTN_TAIL_V2_G2_SUM_ADD = torch.compile(_attn_tail_v2_g2_sum_add_eager, **ckw)
    _SLIDE_PRE_CLIPS = torch.compile(_slide_pre_clips_eager, **ckw)
    _COMPILED = True


def _use_compiled_helper(t: torch.Tensor) -> bool:
    return _COMPILED and t.is_cuda and t.dtype == torch.bfloat16 and int(t.shape[0]) >= 2048


# ------------------------------------------------------------------------------
# Area A4 Short-Conv Resolution Helpers (Zero Eager Import Side Effects)
# ------------------------------------------------------------------------------
def _get_isc(M=None):
    if M is not None:
        isc = getattr(M, "inkling_static_sconv", None)
        if isc is not None:
            return isc
    return sys.modules.get("inkling_static_sconv")


def _resolve_g2k_ops(M, x: torch.Tensor, scale: torch.Tensor | None, out_dtype: torch.dtype):
    if scale is None or out_dtype not in (torch.bfloat16, torch.float32):
        return None
    if not (getattr(M, "G2_EPILOGUE", False) and getattr(M, "G2_KERNEL", False)):
        return None
    if (not x.is_cuda) and (not getattr(M, "G2_ALLOW_CPU", False)):
        return None
    isc = _get_isc(M)
    sconv_res_fn = getattr(M, "static_sconv_res", None) or (getattr(isc, "static_sconv_res", None) if isc else None)
    sconv_scale_fn = getattr(M, "static_sconv_scale", None) or (
        getattr(isc, "static_sconv_scale", None) if isc else None
    )
    sconv_res3_bwd_fn = getattr(M, "sconv_res3_bwd_op", None) or (
        getattr(isc, "sconv_res3_bwd_op", None) if isc else None
    )
    if sconv_res_fn is None or sconv_scale_fn is None or sconv_res3_bwd_fn is None:
        return None
    return sconv_res_fn, sconv_scale_fn, sconv_res3_bwd_fn, max(int(getattr(M, "G2_BWD2", 2)), 2)


def _sconv_bwd_dispatch(M, gy: torch.Tensor, x: torch.Tensor, w3: torch.Tensor, same1, same2, same3, need_dx: bool, need_dw: bool):
    if not need_dx and not need_dw:
        return None, None
    isc = _get_isc(M)
    if isc is not None and getattr(M, "static_sconv", None) is getattr(isc, "static_sconv", None):
        dx, dw = isc.static_sconv_bwd_op(gy, x, w3, same1, same2, same3)
        return (dx if need_dx else None), (dw if need_dw else None)
    with torch.enable_grad():
        x_d = x.detach().requires_grad_(need_dx)
        w_d = w3.detach().requires_grad_(need_dw)
        sc = M.static_sconv(x_d, w_d, same1, same2, same3)
        inputs = ([x_d] if need_dx else []) + ([w_d] if need_dw else [])
        grads = torch.autograd.grad(sc, inputs, gy)
    dx = grads[0] if need_dx else None
    dw = grads[1 if need_dx else 0] if need_dw else None
    return dx, dw


# ------------------------------------------------------------------------------
# Wave-5 Operator-Selective Autograd Functions
# ------------------------------------------------------------------------------
class _TransientResSourceFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dummy_leaf: torch.Tensor, res_in_box: list, dp_out_box: list) -> torch.Tensor:
        ctx.dp_out_box = dp_out_box
        return res_in_box.pop()

    @staticmethod
    def backward(ctx, dp: torch.Tensor):
        ctx.dp_out_box.append(dp)
        return dp.new_empty(0), None, None


class _SacMmAttnPostV2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_out: torch.Tensor, q_in: torch.Tensor, wo_gate: torch.Tensor, wo: torch.Tensor, fast_bwd: bool):
        N = q_in.shape[0]
        dt = q_in.dtype
        q_c = q_in.contiguous()
        attn_2d = attn_out.reshape(N, -1)
        gate_raw_dt = F.linear(q_c, _weight_as_dt(wo_gate, dt, True))
        fwd_fn = _ATTN_GATE_FWD if _use_compiled_helper(gate_raw_dt) else _attn_gate_fwd_eager
        gated = fwd_fn(attn_2d, gate_raw_dt)
        proj = F.linear(gated, _weight_as_dt(wo, dt, True))
        ctx.orig_attn_shape = attn_out.shape
        ctx.fast_bwd = bool(fast_bwd)
        ctx.save_for_backward(attn_2d, q_c, gate_raw_dt, wo_gate, wo)
        return proj

    @staticmethod
    def backward(ctx, d_proj: torch.Tensor):
        attn_2d, q_c, gate_raw_dt, wo_gate, wo = ctx.saved_tensors
        dt = q_c.dtype
        fb = ctx.fast_bwd
        d_proj_c = d_proj.contiguous()
        d_gated_dt = torch.mm(d_proj_c, _weight_as_dt(wo, dt, True))
        bwd_fn = _ATTN_GATE_BWD if _use_compiled_helper(gate_raw_dt) else _attn_gate_bwd_eager
        gated, d_attn_2d, d_gate_raw = bwd_fn(attn_2d, gate_raw_dt, d_gated_dt)
        d_wo = _mm_wgrad(d_proj_c.t(), gated, wo.dtype, fb) if ctx.needs_input_grad[3] else None
        d_wo_gate = _mm_wgrad(d_gate_raw.t(), q_c, wo_gate.dtype, fb) if ctx.needs_input_grad[2] else None
        d_q_in = torch.mm(d_gate_raw, _weight_as_dt(wo_gate, dt, True)) if ctx.needs_input_grad[1] else None
        d_attn = d_attn_2d.reshape(ctx.orig_attn_shape) if ctx.needs_input_grad[0] else None
        return d_attn, d_q_in, d_wo_gate, d_wo, None


class _SacMmLinearSwigluV2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor, wd: torch.Tensor, gate_cap: float, up_cap: float, fast_bwd: bool):
        dt = h.dtype
        h_c = h.contiguous()
        gate_dt = F.linear(h_c, _weight_as_dt(wg, dt, True))
        up_dt = F.linear(h_c, _weight_as_dt(wu, dt, True))
        fwd_fn = _SWIGLU_FWD if _use_compiled_helper(gate_dt) else _swiglu_fwd_eager
        act = fwd_fn(gate_dt, up_dt, gate_cap, up_cap)
        out = F.linear(act, _weight_as_dt(wd, dt, True))
        ctx.gate_cap = gate_cap
        ctx.up_cap = up_cap
        ctx.fast_bwd = bool(fast_bwd)
        ctx.save_for_backward(h_c, gate_dt, up_dt, wg, wu, wd)
        return out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        h_c, gate_dt, up_dt, wg, wu, wd = ctx.saved_tensors
        dt = h_c.dtype
        fb = ctx.fast_bwd
        d_out_c = d_out.contiguous()
        d_act_dt = torch.mm(d_out_c, _weight_as_dt(wd, dt, True))
        bwd_fn = _SWIGLU_BWD_ACT if _use_compiled_helper(gate_dt) else _swiglu_bwd_and_act_eager
        act, d_gate, d_up = bwd_fn(gate_dt, up_dt, d_act_dt, ctx.gate_cap, ctx.up_cap)
        d_wd = _mm_wgrad(d_out_c.t(), act, wd.dtype, fb) if ctx.needs_input_grad[3] else None
        d_wu = _mm_wgrad(d_up.t(), h_c, wu.dtype, fb) if ctx.needs_input_grad[2] else None
        d_wg = _mm_wgrad(d_gate.t(), h_c, wg.dtype, fb) if ctx.needs_input_grad[1] else None
        if ctx.needs_input_grad[0]:
            wu_dt = _weight_as_dt(wu, dt, True)
            wg_dt = _weight_as_dt(wg, dt, True)
            d_h = torch.mm(d_up, wu_dt)
            if fb:
                d_h.addmm_(d_gate, wg_dt)
            else:
                d_h = d_h + torch.mm(d_gate, wg_dt)
        else:
            d_h = None
        return d_h, d_wg, d_wu, d_wd, None, None, None


class _SacSlidePreMmFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q_in: torch.Tensor, wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor, wsink: torch.Tensor, wrel: torch.Tensor, fast_bwd: bool):
        dt = q_in.dtype
        q_c = q_in.contiguous()
        q_raw = F.linear(q_c, _weight_as_dt(wq, dt, True))
        k_raw = F.linear(q_c, _weight_as_dt(wk, dt, True))
        v_raw = F.linear(q_c, _weight_as_dt(wv, dt, True))
        sinks_dt = F.linear(q_c, _weight_as_dt(wsink, dt, True))
        rel_raw = F.linear(q_c, _weight_as_dt(wrel, dt, True))
        ctx.fast_bwd = bool(fast_bwd)
        ctx.save_for_backward(q_c, wq, wk, wv, wsink, wrel)
        return q_raw, k_raw, v_raw, sinks_dt, rel_raw

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor, dsink: torch.Tensor, drel: torch.Tensor):
        q_c, wq, wk, wv, wsink, wrel = ctx.saved_tensors
        dt = q_c.dtype
        fb = ctx.fast_bwd
        dq_c = dq.contiguous()
        dk_c = dk.contiguous()
        dv_c = dv.contiguous()
        ds_c = dsink.contiguous()
        dr_c = drel.contiguous()
        dwq = _mm_wgrad(dq_c.t(), q_c, wq.dtype, fb) if ctx.needs_input_grad[1] else None
        dwk = _mm_wgrad(dk_c.t(), q_c, wk.dtype, fb) if ctx.needs_input_grad[2] else None
        dwv = _mm_wgrad(dv_c.t(), q_c, wv.dtype, fb) if ctx.needs_input_grad[3] else None
        dwsink = _mm_wgrad(ds_c.t(), q_c, wsink.dtype, fb) if ctx.needs_input_grad[4] else None
        dwrel = _mm_wgrad(dr_c.t(), q_c, wrel.dtype, fb) if ctx.needs_input_grad[5] else None
        if ctx.needs_input_grad[0]:
            dq_in = torch.mm(dq_c, _weight_as_dt(wq, dt, True))
            if fb:
                dq_in.addmm_(dk_c, _weight_as_dt(wk, dt, True))
                dq_in.addmm_(dv_c, _weight_as_dt(wv, dt, True))
                dq_in.addmm_(ds_c, _weight_as_dt(wsink, dt, True))
                dq_in.addmm_(dr_c, _weight_as_dt(wrel, dt, True))
            else:
                dq_in = dq_in + torch.mm(dk_c, _weight_as_dt(wk, dt, True))
                dq_in = dq_in + torch.mm(dv_c, _weight_as_dt(wv, dt, True))
                dq_in = dq_in + torch.mm(ds_c, _weight_as_dt(wsink, dt, True))
                dq_in = dq_in + torch.mm(dr_c, _weight_as_dt(wrel, dt, True))
        else:
            dq_in = None
        return dq_in, dwq, dwk, dwv, dwsink, dwrel, None


class _SacAttnTailMlpNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        M,
        blk,
        proj: torch.Tensor,
        pa_sconv_w: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        pa_scale: torch.Tensor | None,
        block_residual: torch.Tensor | None,
        mlp_res_query: torch.Tensor,
        post_attn_ln: torch.Tensor,
        dtype: torch.dtype,
        fused: bool,
        res_box: list,
        d_out_box: list,
        *mlp_blocks: torch.Tensor,
    ):
        ctx.set_materialize_grads(False)
        is_boundary = block_residual is None
        g2_ops = _resolve_g2k_ops(M, proj, pa_scale, dtype)
        if g2_ops is not None:
            sconv_res_fn, sconv_scale_fn, sconv_res3_bwd_fn, bwd2_mode = g2_ops
            sc_attn = None
            if is_boundary:
                residual = sconv_scale_fn(proj, pa_sconv_w, same1, same2, same3, pa_scale).contiguous()
            else:
                residual = sconv_res_fn(
                    proj, pa_sconv_w, same1, same2, same3, pa_scale, block_residual, False, bwd2_mode
                ).contiguous()
            proj_d = proj.detach()
            sw_d = pa_sconv_w.detach()
            s1_d = same1.detach()
            s2_d = same2.detach()
            s3_d = same3.detach()
            sc_d = None
        else:
            sconv_res_fn = sconv_scale_fn = sconv_res3_bwd_fn = None
            bwd2_mode = 0
            sc_attn = M.static_sconv(proj, pa_sconv_w, same1, same2, same3)
            use_c = (pa_scale is not None) and _use_compiled_helper(sc_attn)
            if is_boundary:
                residual = (_POST_ATTN_SCALE if use_c else _post_attn_scale_eager)(sc_attn, pa_scale).contiguous()
            else:
                residual = (_POST_ATTN_SCALE_ADD if use_c else _post_attn_scale_add_eager)(
                    sc_attn, pa_scale, block_residual
                ).contiguous()
            proj_d = sw_d = s1_d = s2_d = s3_d = None
            sc_d = sc_attn.detach()

        res_ptr = residual.data_ptr()
        res_shape = residual.shape
        pa_d = pa_scale.detach() if pa_scale is not None else None
        br_d = block_residual.detach() if block_residual is not None else None
        res_box.append(residual)

        def _pack_res(t: torch.Tensor):
            if t.dtype == torch.float32 and t.data_ptr() == res_ptr and t.shape == res_shape:
                return _PACKED_RES_SENTINEL
            return t

        def _unpack_res(x):
            if x is _PACKED_RES_SENTINEL:
                if g2_ops is not None:
                    with torch.no_grad():
                        if is_boundary:
                            return sconv_scale_fn(proj_d, sw_d, s1_d, s2_d, s3_d, pa_d).contiguous()
                        return sconv_res_fn(
                            proj_d, sw_d, s1_d, s2_d, s3_d, pa_d, br_d, False, bwd2_mode
                        ).contiguous()
                uc = (pa_d is not None) and _use_compiled_helper(sc_d)
                if is_boundary:
                    return (_POST_ATTN_SCALE if uc else _post_attn_scale_eager)(sc_d, pa_d).contiguous()
                return (_POST_ATTN_SCALE_ADD if uc else _post_attn_scale_add_eager)(sc_d, pa_d, br_d).contiguous()
            return x

        dummy_res_leaf = proj.new_empty(0, dtype=torch.float32).requires_grad_(True)
        dp_box: list = []
        mlp_dt = dtype if (FORCE_FP32_MLP or not residual.is_cuda) else torch.bfloat16
        with torch.enable_grad():
            res_node = _TransientResSourceFn.apply(dummy_res_leaf, [residual], dp_box)
            del residual
            q_leaf = mlp_res_query.detach().requires_grad_(True)
            ln_leaf = post_attn_ln.detach().requires_grad_(True)
            b_leaves = [b.detach().requires_grad_(True) for b in mlp_blocks]
            with torch.autograd.graph.saved_tensors_hooks(_pack_res, _unpack_res):
                if fused:
                    m_h_sub = M._IAR2.block_attn_res_rms_norm(
                        b_leaves, res_node, q_leaf, ln_leaf, blk.eps, mlp_dt
                    )
                else:
                    m_in = M._BLOCK_AR(b_leaves, res_node, q_leaf, blk.eps)
                    m_h_sub = M.rms_norm_f32(m_in, ln_leaf, blk.eps).to(mlp_dt)
            del res_node

        ctx.M = M
        ctx.is_boundary = is_boundary
        ctx.has_scale = pa_scale is not None
        ctx.proj_dtype = proj.dtype
        ctx.proj_shape = proj.shape
        ctx.proj_device = proj.device
        ctx.br_dtype = block_residual.dtype if not is_boundary else None
        ctx.d_out_box = d_out_box
        ctx.dp_box = dp_box
        ctx.m_h_sub = m_h_sub
        ctx.dummy_res_leaf = dummy_res_leaf
        ctx.q_leaf = q_leaf
        ctx.ln_leaf = ln_leaf
        ctx.b_leaves = b_leaves
        ctx.nb = len(mlp_blocks)
        ctx.sconv_res3_bwd_fn = sconv_res3_bwd_fn
        tensors = [proj, pa_sconv_w, same1, same2, same3]
        if sconv_res3_bwd_fn is None:
            tensors.append(sc_attn)
        if pa_scale is not None:
            tensors.append(pa_scale)
        ctx.save_for_backward(*tensors)
        return m_h_sub.detach(), proj.new_empty(0, dtype=torch.float32)

    @staticmethod
    def backward(ctx, d_mh: torch.Tensor | None, _d_res_edge: torch.Tensor | None):
        saved = ctx.saved_tensors
        proj, pa_sconv_w, same1, same2, same3 = saved[:5]
        sconv_res3_bwd_fn = ctx.sconv_res3_bwd_fn
        if sconv_res3_bwd_fn is not None:
            sc_attn = None
            pa_scale = saved[5] if ctx.has_scale else None
        else:
            sc_attn = saved[5]
            pa_scale = saved[6] if ctx.has_scale else None
        d_out = ctx.d_out_box.pop() if ctx.d_out_box else None

        need_q = bool(ctx.needs_input_grad[9])
        need_ln = bool(ctx.needs_input_grad[10])
        b_needs = [bool(ctx.needs_input_grad[15 + i]) for i in range(ctx.nb)]

        if d_mh is not None:
            inputs = [ctx.dummy_res_leaf]
            if need_q:
                inputs.append(ctx.q_leaf)
            if need_ln:
                inputs.append(ctx.ln_leaf)
            for i, nd in enumerate(b_needs):
                if nd:
                    inputs.append(ctx.b_leaves[i])
            with torch.enable_grad():
                grads = torch.autograd.grad(ctx.m_h_sub, inputs, d_mh)
            dp = ctx.dp_box.pop()
            idx = 1
            d_q = grads[idx] if need_q else None
            if need_q:
                idx += 1
            d_ln = grads[idx] if need_ln else None
            if need_ln:
                idx += 1
            d_blocks = []
            for nd in b_needs:
                if nd:
                    d_blocks.append(grads[idx])
                    idx += 1
                else:
                    d_blocks.append(None)
        else:
            dp = None
            d_q = None
            d_ln = None
            d_blocks = [None] * ctx.nb

        ctx.m_h_sub = None
        ctx.dummy_res_leaf = None
        ctx.q_leaf = None
        ctx.ln_leaf = None
        ctx.b_leaves = None

        need_dproj = bool(ctx.needs_input_grad[2])
        need_dw = bool(ctx.needs_input_grad[3])
        need_dscale = bool(ctx.has_scale and ctx.needs_input_grad[7])
        need_dbr = bool((not ctx.is_boundary) and ctx.needs_input_grad[8])

        if dp is None and d_out is None:
            return (None, None, None, None, None, None, None, None, None, d_q, d_ln, None, None, None, None, *d_blocks)

        if sconv_res3_bwd_fn is not None and pa_scale is not None:
            if dp is not None and d_out is not None:
                use_c = _use_compiled_helper(proj)
                if ctx.is_boundary or not need_dbr:
                    g_f = (_ATTN_TAIL_V2_G2_SUM if use_c else _attn_tail_v2_g2_sum_eager)(dp, d_out)
                    d_br = None
                else:
                    g_f, d_br = (_ATTN_TAIL_V2_G2_SUM_ADD if use_c else _attn_tail_v2_g2_sum_add_eager)(
                        dp, d_out, ctx.br_dtype
                    )
            else:
                g_f = dp.float() if dp is not None else d_out.float()
                d_br = g_f.to(ctx.br_dtype) if need_dbr else None
            if need_dproj or need_dw or need_dscale:
                dx_raw, dw_raw, dsc_raw = sconv_res3_bwd_fn(g_f, proj, pa_sconv_w, same1, same2, same3, pa_scale)
                d_proj = dx_raw if need_dproj else None
                d_w = dw_raw if need_dw else None
                d_scale = dsc_raw.to(pa_scale.dtype).reshape(pa_scale.shape) if need_dscale else None
            else:
                d_proj = d_w = d_scale = None
            return (
                None, None, d_proj, d_w, None, None, None, d_scale, d_br, d_q, d_ln, None, None, None, None, *d_blocks
            )

        if dp is not None and d_out is not None and pa_scale is not None and need_dscale:
            use_c = _use_compiled_helper(sc_attn)
            if ctx.is_boundary or not need_dbr:
                bwd_fn = _ATTN_TAIL_V2_BWD_BOUNDARY if use_c else _attn_tail_v2_bwd_boundary_eager
                d_sc, d_scale = bwd_fn(dp, d_out, sc_attn, pa_scale)
                d_br = None
            else:
                bwd_fn = _ATTN_TAIL_V2_BWD_ADD if use_c else _attn_tail_v2_bwd_add_eager
                d_sc, d_scale, d_br = bwd_fn(dp, d_out, sc_attn, pa_scale, ctx.br_dtype)
        else:
            g_f = (
                (dp.float() + d_out.float())
                if (dp is not None and d_out is not None)
                else (dp.float() if dp is not None else d_out.float())
            )
            d_scale = (
                (g_f * sc_attn.float()).sum(dim=0).to(pa_scale.dtype).reshape(pa_scale.shape)
                if (pa_scale is not None and need_dscale)
                else None
            )
            d_sc = (g_f * pa_scale.float()).to(ctx.proj_dtype) if pa_scale is not None else g_f.to(ctx.proj_dtype)
            d_br = g_f.to(ctx.br_dtype) if need_dbr else None

        d_proj, d_w = _sconv_bwd_dispatch(ctx.M, d_sc, proj, pa_sconv_w, same1, same2, same3, need_dproj, need_dw)
        return (None, None, d_proj, d_w, None, None, None, d_scale, d_br, d_q, d_ln, None, None, None, None, *d_blocks)


class _SacMlpTailV2Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        M,
        x: torch.Tensor,
        w: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        scale: torch.Tensor | None,
        res_edge: torch.Tensor,
        res_box: list,
        d_out_box: list,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        residual = res_box.pop()
        g2_ops = _resolve_g2k_ops(M, x, scale, out_dtype)
        if g2_ops is not None:
            sconv_res_fn, _sconv_scale_fn, sconv_res3_bwd_fn, bwd2_mode = g2_ops
            out = sconv_res_fn(x, w, same1, same2, same3, scale, residual, (out_dtype == torch.bfloat16), bwd2_mode)
            sc_out = None
        else:
            sconv_res3_bwd_fn = None
            sc_out = M.static_sconv(x, w, same1, same2, same3)
            use_c = (scale is not None) and _use_compiled_helper(sc_out)
            out = (_POST_MLP_TAIL if use_c else _post_mlp_tail_eager)(sc_out, scale, residual, out_dtype)
        del residual
        ctx.M = M
        ctx.has_scale = scale is not None
        ctx.x_dtype = x.dtype
        ctx.d_out_box = d_out_box
        ctx.sconv_res3_bwd_fn = sconv_res3_bwd_fn
        tensors = [x, w, same1, same2, same3]
        if sconv_res3_bwd_fn is None:
            tensors.append(sc_out)
        if scale is not None:
            tensors.append(scale)
        ctx.save_for_backward(*tensors)
        return out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        saved = ctx.saved_tensors
        x, w, same1, same2, same3 = saved[:5]
        sconv_res3_bwd_fn = ctx.sconv_res3_bwd_fn
        if sconv_res3_bwd_fn is not None:
            sc_out = None
            scale = saved[5] if ctx.has_scale else None
        else:
            sc_out = saved[5]
            scale = saved[6] if ctx.has_scale else None

        need_dx = bool(ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])
        need_dscale = bool(ctx.has_scale and ctx.needs_input_grad[6])
        need_dres = bool(ctx.needs_input_grad[7])
        if need_dres:
            ctx.d_out_box.append(d_out)

        if sconv_res3_bwd_fn is not None and scale is not None:
            if need_dx or need_dw or need_dscale:
                dx_raw, dw_raw, dsc_raw = sconv_res3_bwd_fn(d_out, x, w, same1, same2, same3, scale)
                dx = dx_raw if need_dx else None
                dw = dw_raw if need_dw else None
                d_scale = dsc_raw.to(scale.dtype).reshape(scale.shape) if need_dscale else None
            else:
                dx = dw = d_scale = None
            d_edge = d_out.new_empty(0, dtype=torch.float32) if need_dres else None
            return None, dx, dw, None, None, None, d_scale, d_edge, None, None, None

        if scale is not None and need_dscale:
            bwd_fn = _POST_MLP_TAIL_BWD if _use_compiled_helper(sc_out) else _post_mlp_tail_bwd_eager
            d_sc, d_scale, _ = bwd_fn(d_out, sc_out, scale, torch.float32)
        else:
            g_f = d_out.float()
            d_sc = (g_f * scale.float()).to(ctx.x_dtype) if scale is not None else g_f.to(ctx.x_dtype)
            d_scale = None

        dx, dw = _sconv_bwd_dispatch(ctx.M, d_sc, x, w, same1, same2, same3, need_dx, need_dw)
        d_edge = d_out.new_empty(0, dtype=torch.float32) if need_dres else None
        return None, dx, dw, None, None, None, d_scale, d_edge, None, None, None


# ------------------------------------------------------------------------------
# Sub-Block Pre & Post Dispatch (`sac_v2_exact`, `sac_v2`, `sac_v2_pre`)
# ------------------------------------------------------------------------------
def _pre_default(M, blk, hidden_states, normed_blocks, messages, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    fused = M._fused_ar(hidden_states)
    if blk.is_sliding:
        if messages is None and fused:
            q_in = k_in = v_in = M._IAR2.block_attn_res_rms_norm(
                normed_blocks, hidden_states, blk.attn_res_query, blk.input_layernorm, blk.eps, dtype
            )
        else:
            h_in = hidden_states if blk.attn_res_query is None else M._BLOCK_AR(
                normed_blocks, hidden_states, blk.attn_res_query, blk.eps
            )
            if messages is None:
                q_in = k_in = v_in = M.rms_norm_f32(h_in, blk.input_layernorm, blk.eps).to(dtype)
            else:
                qm, km, vm, _ = messages
                q_in = M.rms_norm_f32(blk.q_msg_gate(h_in, qm), blk.input_layernorm, blk.eps).to(dtype)
                k_in = M.rms_norm_f32(blk.k_msg_gate(h_in, km), blk.input_layernorm, blk.eps).to(dtype)
                v_in = M.rms_norm_f32(blk.v_msg_gate(h_in, vm), blk.input_layernorm, blk.eps).to(dtype)
        q, k, v, rel_states, sinks = M._SLIDE_PRE(
            q_in, k_in, v_in,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv,
            blk.v_proj.weight, blk.v_sconv,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
        )
    else:
        if messages is None and fused:
            q_in, k_in, v_in = M._IAR2.block_attn_res_rms_norm_3way(
                normed_blocks, hidden_states, blk.attn_res_query,
                blk.q_input_layernorm, blk.k_input_layernorm, blk.v_input_layernorm, blk.eps, dtype,
            )
        else:
            if blk.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = M._BLOCK_AR(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
            if messages is not None:
                qm, km, vm, _ = messages
                qh = blk.q_msg_gate(qh, qm)
                kh = blk.k_msg_gate(kh, km)
                vh = blk.v_msg_gate(vh, vm)
            q_in = M.rms_norm_f32(qh, blk.q_input_layernorm, blk.eps).to(dtype)
            k_in = M.rms_norm_f32(kh, blk.k_input_layernorm, blk.eps).to(dtype)
            v_in = M.rms_norm_f32(vh, blk.v_input_layernorm, blk.eps).to(dtype)
        q, k, v, rel_states, sinks = M._FULL_PRE(
            q_in, k_in, v_in,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
            blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            log_scale, same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
        )
    return q, k, v, rel_states, sinks, q_in


def _sac_slide_pre_v2(M, blk, q_in: torch.Tensor, same1, same2, same3, *, fast_bwd: bool):
    N = q_in.shape[0]
    H, KV, hd, d_rel = blk.H, blk.KV, blk.hd, blk.d_rel
    q_raw, k_raw, v_raw, sinks_dt, rel_raw = _SacSlidePreMmFn.apply(
        q_in, blk.q_proj.weight, blk.k_proj.weight, blk.v_proj.weight, blk.sink_proj.weight, blk.rel_linear.weight, fast_bwd
    )
    kv_on = bool(getattr(M, "_KV_SCONV_ON", False) or getattr(M, "USE_KV_SCONV", False))
    kv_fn = getattr(M, "static_sconv_kv", None) if kv_on else None
    if kv_fn is not None:
        k_2d, v_2d = kv_fn(k_raw, v_raw, blk.k_sconv, blk.v_sconv, same1, same2, same3)
        k_conv = k_2d.view(N, KV, hd)
        v_conv = v_2d.view(N, KV, hd)
    else:
        k_conv = M.static_sconv(k_raw, blk.k_sconv, same1, same2, same3).view(N, KV, hd)
        v_conv = M.static_sconv(v_raw, blk.v_sconv, same1, same2, same3).view(N, KV, hd)
    sr38 = getattr(M, "sr38_qk_clip_norm", None) or sys.modules.get("sr38_qk_clip_norm")
    if sr38 is not None and callable(getattr(sr38, "is_enabled", None)) and sr38.is_enabled():
        q, k, v, rel_states = sr38.fused_qkv_rel_clip_norm(
            q_raw.view(N, H, hd), blk.q_scale, rel_raw.view(N, H, d_rel), blk.rel_scale,
            k_conv, v_conv, blk.qk_clip, blk.rel_clip, blk.eps,
        )
        return q, k, v, rel_states, sinks_dt.float()
    clips_fn = _SLIDE_PRE_CLIPS if _use_compiled_helper(q_raw) else _slide_pre_clips_eager
    return clips_fn(
        q_raw.view(N, H, hd), blk.q_scale.view(H, hd), k_conv, v_conv, sinks_dt,
        rel_raw.view(N, H, d_rel), blk.rel_scale.view(H, d_rel), blk.qk_clip, blk.rel_clip, blk.eps,
    )


def _sac_v2_impl_block(M, blk, hidden_states, normed_blocks, messages, meta, *, fast_bwd: bool, fast_slide_pre: bool):
    if not torch.is_grad_enabled():
        return blk(hidden_states, normed_blocks, messages, meta)
    if messages is not None:
        return _torch_ckpt(blk, hidden_states, normed_blocks, messages, meta, use_reentrant=False, preserve_rng_state=False)

    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    fused = M._fused_ar(hidden_states)

    if fast_slide_pre and blk.is_sliding:
        if fused:
            q_in = M._IAR2.block_attn_res_rms_norm(
                normed_blocks, hidden_states, blk.attn_res_query, blk.input_layernorm, blk.eps, dtype
            )
        else:
            h_in = hidden_states if blk.attn_res_query is None else M._BLOCK_AR(
                normed_blocks, hidden_states, blk.attn_res_query, blk.eps
            )
            q_in = M.rms_norm_f32(h_in, blk.input_layernorm, blk.eps).to(dtype)
        q, k, v, rel_states, sinks = _sac_slide_pre_v2(M, blk, q_in, same1, same2, same3, fast_bwd=fast_bwd)
    else:
        q, k, v, rel_states, sinks, q_in = _pre_default(M, blk, hidden_states, normed_blocks, messages, meta)

    attn_out = M._attn_call(blk, q, k, v, rel_states, sinks, meta)
    proj = _SacMmAttnPostV2Fn.apply(attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight, fast_bwd)

    if blk.is_block_boundary:
        normed_br = (
            M._IAR2.unweighted_rms_norm_bf16(hidden_states, blk.eps, dtype)
            if fused
            else M.unweighted_rms_norm_f32(hidden_states, blk.eps).to(dtype)
        )
        mlp_blocks = [*normed_blocks, normed_br]
        br_arg = None
    else:
        normed_br = None
        mlp_blocks = normed_blocks
        br_arg = hidden_states

    res_box: list = []
    d_out_box: list = []
    m_h, res_edge = _SacAttnTailMlpNormFn.apply(
        M, blk, proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale,
        br_arg, blk.mlp_res_query, blk.post_attention_layernorm, dtype, fused, res_box, d_out_box, *mlp_blocks,
    )

    a6 = getattr(M, "_A6_MLP", None)
    fn_a6 = (getattr(a6, "mlp_core_sac_mm", None) or getattr(a6, "mlp_core", None)) if (
        a6 is not None and getattr(M, "USE_A6_MLP", True)
    ) else None
    if fn_a6 is not None:
        mlp_out = fn_a6(m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight, blk.gate_cap, blk.up_cap)
    else:
        mlp_out = _SacMmLinearSwigluV2Fn.apply(
            m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
            float(blk.gate_cap), float(blk.up_cap), fast_bwd,
        )

    out = _SacMlpTailV2Fn.apply(
        M, mlp_out, blk.post_mlp_sconv, same1, same2, same3, blk.post_mlp_scale, res_edge, res_box, d_out_box, dtype
    )
    return out, normed_br


def sac_v2_exact_block(M, blk, hidden_states, normed_blocks, messages, meta):
    """Fixed-mode Wave-5 exact (`-4.50 GiB` saved FP32 `p_c` + BF16 weight cache + fused residual backward)."""
    return _sac_v2_impl_block(M, blk, hidden_states, normed_blocks, messages, meta, fast_bwd=False, fast_slide_pre=False)


def sac_v2_block(M, blk, hidden_states, normed_blocks, messages, meta):
    """Fixed-mode Wave-5 (`sac_v2_exact` + `out_dtype=fp32` single-rounding wgrads + `addmm_` dgrads)."""
    return _sac_v2_impl_block(M, blk, hidden_states, normed_blocks, messages, meta, fast_bwd=True, fast_slide_pre=False)


def sac_v2_pre_block(M, blk, hidden_states, normed_blocks, messages, meta):
    """Fixed-mode Wave-5 (`sac_v2` + `_SacSlidePreMmFn` 5-way sliding pre-attention GEMMs)."""
    return _sac_v2_impl_block(M, blk, hidden_states, normed_blocks, messages, meta, fast_bwd=True, fast_slide_pre=True)


MODE_FNS = {
    "sac_v2_exact": sac_v2_exact_block,
    "sac_v2": sac_v2_block,
    "sac_v2_pre": sac_v2_pre_block,
}


def patch_host(M, *, mode: str = DEFAULT_MODE, compile_helpers: bool = True):
    """Minimal fixed-mode `M.grad_ckpt` patch for stripped live-ladder trees."""
    block_fn = MODE_FNS[mode]
    if compile_helpers and torch.cuda.is_available():
        compile_sac_v2_helpers()

    def grad_ckpt(fn, *args, use_reentrant=False, **kw):
        if isinstance(fn, M.Block) and not kw:
            return block_fn(M, fn, *args)
        return _torch_ckpt(fn, *args, use_reentrant=use_reentrant, **kw)

    M.grad_ckpt = grad_ckpt
    return M
