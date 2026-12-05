"""Zero-Replay Selective Activation Checkpointing (`sac_plus` / `sac_full`) for Inkling 2 Mini (Area A10, #aad67c1).

Implements deterministic operator-level selective activation checkpointing for `1.2B` (`checkpoint_loop=True`)
with `0`-byte diff to `model.py`, `100%` untouched `130M`/`300M`/`520M` (`checkpoint_loop=False`), bitwise-exact
`0.0`-ULP parity vs `sac_full`, `torch.inference_mode()` safety, and unchanged checkpoint keys:

  1. `"sac_full"` (live step-`29,986` baseline):
     Saves `(attn_2d, q_c, gate_raw_dt)` in `_SacMmAttnPostFn`, `(h_c, gate_dt, up_dt)` in `_SacMmLinearSwigluFn`,
     and BF16 `sc_out` in `_SacSconvScale*Fn` + `_SacMlpTailFn` (`0` GEMM and `0` `static_sconv` replay).

  2. `"sac_plus"` (Wave-4 default) & `"sac_plus_keepres"`:
     Adds three pure-`A10` `0.0`-ULP HBM-bandwidth and peak-VRAM optimizations on top of `"sac_full"`:
       a) Step-scoped BF16 weight cache (`_get_cached_weight` + `_Bf16WeightViewFn`) + direct in-place FP32
          `w.grad` accumulation (`_accum_or_return_grad` + dynamic 1D `_ACCUM_BF16_TO_FP32_1D`):
          eliminates `7/8` of `.to(bf16)` casts on `781.0M` MLP/AttnPost params and `3/4` on `121.7M` `_pre`
          params plus `3.36 GiB/microbatch` temporary FP32 `d_w` buffers (`-62.8 GiB/step`, `-954` launches/step).
       b) Fused backward `d_out.float() + dp` via per-layer `_ResBridge` (`_SacMlpTailBridgeFn` ->
          `_SacSconvScale{,Add}BridgeFn`): eliminates `256 MiB` FP32 `d_res_raw` write + `768 MiB` C++
          `AddBackward0` per layer (`-63.0 GiB/step`, `-108` launches/step).
       c) Scoped `torch.autograd.graph.saved_tensors_hooks` around `_sac_mlp_norm` (`"sac_plus"` only; disabled in
          `"sac_plus_keepres"`): avoids saving `256 MiB/layer` FP32 `residual` in `_BlockAttnRes1Fn` (`-4.50 GiB`
          saved peak HBM across 18 layers -> `~65.6 GiB` peak reserved vs `68.84 GiB` `sac_full`) and reconstructs
          `residual` once on backward unpack from already-live `(sc_out, hidden_states)` (`0` GEMMs, `0` `sconv`).
"""
from __future__ import annotations

import weakref
import torch
import torch.nn.functional as F

try:
    import inkling_static_sconv as _ISC
except ImportError:
    _ISC = None

ENABLE_DIRECT_WGRAD: bool = True

SAC_STATS = {
    "sac_plus_visits": 0,
    "sac_plus_keepres_visits": 0,
    "sac_full_visits": 0,
}


def reset_sac_stats() -> None:
    for k in SAC_STATS:
        SAC_STATS[k] = 0


# ------------------------------------------------------------------------------
# Step-scoped BF16 weight cache & direct in-place FP32 `w.grad` accumulation
# ------------------------------------------------------------------------------
# Entry layout: [weakref(w), data_ptr, version, dtype, had_grad_since_refresh, cached_dt_buf]
_W_CACHE: dict[int, list] = {}


def clear_weight_cache() -> None:
    _W_CACHE.clear()


def _get_cached_weight(w: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    if w.dtype == dt:
        return w
    if (
        torch.is_inference_mode_enabled()
        or w.is_inference()
        or not w.requires_grad
    ):
        return w.to(dt)
    wid = id(w)
    ptr = w.data_ptr()
    ver = w._version
    ent = _W_CACHE.get(wid)
    if ent is not None and ent[0]() is w:
        if ent[1] == ptr and ent[2] == ver and ent[3] == dt and not (w.grad is None and ent[4]):
            return ent[5]
        buf = ent[5]
        if (
            w.grad is None
            and ent[4]
            and ent[3] == dt
            and buf.shape == w.shape
            and buf.device == w.device
        ):
            with torch.no_grad():
                buf.copy_(w)
            ent[1] = ptr
            ent[2] = ver
            ent[4] = False
            return buf
    buf = w.detach().to(dt)

    def _cleanup(_ref, _wid=wid):
        cur = _W_CACHE.get(_wid)
        if cur is not None and cur[0] is _ref:
            _W_CACHE.pop(_wid, None)

    _W_CACHE[wid] = [weakref.ref(w, _cleanup), ptr, ver, dt, False, buf]
    return buf


def _accum_bf16_to_fp32_1d_eager(g_1d: torch.Tensor, dw_1d: torch.Tensor) -> None:
    g_1d.add_(dw_1d.to(torch.float32))


_ACCUM_BF16_TO_FP32_1D = _accum_bf16_to_fp32_1d_eager


def _can_direct_accum(w: torch.Tensor) -> bool:
    return (
        ENABLE_DIRECT_WGRAD
        and isinstance(w, torch.Tensor)
        and w.is_leaf
        and w.requires_grad
        and w.dtype == torch.float32
        and not getattr(w, "_post_accumulate_grad_hooks", None)
        and not getattr(w, "_hooks", None)
        and not torch._C._functorch.is_functorch_wrapped_tensor(w)
    )


def _accum_or_return_grad(w: torch.Tensor, dw_dt: torch.Tensor) -> torch.Tensor | None:
    ent = _W_CACHE.get(id(w))
    if ent is not None and ent[0]() is w:
        ent[4] = True
    if _can_direct_accum(w):
        dw_d = dw_dt.detach()
        if w.grad is None:
            w.grad = dw_d.to(torch.float32)
        elif (
            _COMPILED
            and dw_d.is_cuda
            and dw_d.dtype == torch.bfloat16
            and w.grad.is_contiguous()
            and dw_d.is_contiguous()
        ):
            _ACCUM_BF16_TO_FP32_1D(w.grad.view(-1), dw_d.view(-1))
        else:
            w.grad.add_(dw_d.to(torch.float32))
        return None
    return dw_dt.to(w.dtype)


class _Bf16WeightViewFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        ctx.w = w
        if w.dtype == dt:
            return w.clone()
        return _get_cached_weight(w, dt)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        w = ctx.w
        if not ctx.needs_input_grad[0]:
            return None, None
        return _accum_or_return_grad(w, grad_out), None


def _bf16_weight_view(w: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    if w.dtype == dt or not torch.is_grad_enabled() or torch.is_inference_mode_enabled() or not w.requires_grad:
        return w
    return _Bf16WeightViewFn.apply(w, dt)


# ------------------------------------------------------------------------------
# Exact-math elementwise forward/backward helpers (compiled on CUDA via Inductor)
# ------------------------------------------------------------------------------
def _attn_gate_fwd_eager(attn_out_2d: torch.Tensor, gate_raw_dt: torch.Tensor) -> torch.Tensor:
    dt = gate_raw_dt.dtype
    gate = torch.sigmoid(gate_raw_dt.float())
    return (attn_out_2d.float() * gate).to(dt)


def _attn_gate_bwd_eager(
    attn_out_2d: torch.Tensor, gate_raw_dt: torch.Tensor, d_gated_dt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = gate_raw_dt.dtype
    a_f = attn_out_2d.float()
    sig = torch.sigmoid(gate_raw_dt.float())
    gated = (a_f * sig).to(dt)
    dg_f = d_gated_dt.float()
    d_attn_2d = (dg_f * sig).to(attn_out_2d.dtype)
    d_gate_raw = torch.ops.aten.sigmoid_backward(dg_f * a_f, sig).to(dt)
    return gated, d_attn_2d, d_gate_raw


def _swiglu_fwd_eager(
    gate_dt: torch.Tensor, up_dt: torch.Tensor, gate_cap: float, up_cap: float
) -> torch.Tensor:
    gate = gate_dt.float()
    up = up_dt.float()
    return (
        torch.tanh(gate / gate_cap)
        * gate_cap
        * torch.sigmoid(gate)
        * (torch.tanh(up / up_cap) * up_cap)
    ).to(gate_dt.dtype)


def _swiglu_bwd_and_act_eager(
    gate_dt: torch.Tensor,
    up_dt: torch.Tensor,
    d_act_dt: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = gate_dt.dtype
    gate = gate_dt.float()
    up = up_dt.float()
    d_act = d_act_dt.float()

    th_g = torch.tanh(gate / gate_cap)
    sc_g = th_g * gate_cap
    sig_g = torch.sigmoid(gate)
    gs = sc_g * sig_g

    th_u = torch.tanh(up / up_cap)
    u_c = th_u * up_cap

    act_dt = (gs * u_c).to(dt)

    d_gs = d_act * u_c
    d_u_c = d_act * gs
    d_up = torch.ops.aten.tanh_backward(d_u_c * up_cap, th_u) / up_cap

    d_sc_g = d_gs * sig_g
    d_sig_g = d_gs * sc_g
    d_gate = (
        torch.ops.aten.sigmoid_backward(d_sig_g, sig_g)
        + torch.ops.aten.tanh_backward(d_sc_g * gate_cap, th_g) / gate_cap
    )
    return act_dt, d_gate.to(dt), d_up.to(dt)


def _post_attn_scale_eager(sconv_out: torch.Tensor, pa_scale: torch.Tensor | None) -> torch.Tensor:
    res = sconv_out.float()
    if pa_scale is not None:
        res = res * pa_scale.float()
    return res


def _post_attn_scale_add_eager(
    sconv_out: torch.Tensor, pa_scale: torch.Tensor | None, block_residual: torch.Tensor
) -> torch.Tensor:
    res = sconv_out.float()
    if pa_scale is not None:
        res = res * pa_scale.float()
    return block_residual.float() + res


def _post_mlp_tail_eager(
    sconv_out: torch.Tensor,
    pm_scale: torch.Tensor | None,
    residual: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    res = sconv_out.float()
    if pm_scale is not None:
        res = res * pm_scale.float()
    return (residual + res).to(out_dtype)


def _sconv_scale_bwd_eager(
    d_out: torch.Tensor, sc_out: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    g_f = d_out.float()
    d_sc = (g_f * scale.float()).to(sc_out.dtype)
    d_scale = (g_f * sc_out.float()).sum(dim=0).to(scale.dtype)
    return d_sc, d_scale


def _sconv_scale_with_dout_bwd_eager(
    dp: torch.Tensor, d_out: torch.Tensor, sc_out: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    g_f = d_out.float() + dp.float()
    d_sc = (g_f * scale.float()).to(sc_out.dtype)
    d_scale = (g_f * sc_out.float()).sum(dim=0).to(scale.dtype)
    return d_sc, d_scale


def _post_attn_scale_add_bwd_eager(
    d_res: torch.Tensor,
    sc_out: torch.Tensor,
    scale: torch.Tensor,
    br_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g_f = d_res.float()
    d_sc = (g_f * scale.float()).to(sc_out.dtype)
    d_scale = (g_f * sc_out.float()).sum(dim=0).to(scale.dtype)
    d_br = g_f.to(br_dtype)
    return d_sc, d_scale, d_br


def _post_attn_scale_add_with_dout_bwd_eager(
    dp: torch.Tensor,
    d_out: torch.Tensor,
    sc_out: torch.Tensor,
    scale: torch.Tensor,
    br_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g_f = d_out.float() + dp.float()
    d_sc = (g_f * scale.float()).to(sc_out.dtype)
    d_scale = (g_f * sc_out.float()).sum(dim=0).to(scale.dtype)
    d_br = g_f.to(br_dtype)
    return d_sc, d_scale, d_br


def _post_mlp_tail_bwd_eager(
    d_out: torch.Tensor,
    sc_out: torch.Tensor,
    scale: torch.Tensor,
    res_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g_f = d_out.float()
    d_sc = (g_f * scale.float()).to(sc_out.dtype)
    d_scale = (g_f * sc_out.float()).sum(dim=0).to(scale.dtype)
    d_res = g_f.to(res_dtype)
    return d_sc, d_scale, d_res


_ATTN_GATE_FWD = _attn_gate_fwd_eager
_ATTN_GATE_BWD = _attn_gate_bwd_eager
_SWIGLU_FWD = _swiglu_fwd_eager
_SWIGLU_BWD_ACT = _swiglu_bwd_and_act_eager
_POST_ATTN_SCALE = _post_attn_scale_eager
_POST_ATTN_SCALE_ADD = _post_attn_scale_add_eager
_POST_MLP_TAIL = _post_mlp_tail_eager
_SCONV_SCALE_BWD = _sconv_scale_bwd_eager
_SCONV_SCALE_WITH_DOUT_BWD = _sconv_scale_with_dout_bwd_eager
_POST_ATTN_SCALE_ADD_BWD = _post_attn_scale_add_bwd_eager
_POST_ATTN_SCALE_ADD_WITH_DOUT_BWD = _post_attn_scale_add_with_dout_bwd_eager
_POST_MLP_TAIL_BWD = _post_mlp_tail_bwd_eager
_COMPILED = False


def compile_sac_helpers(**kw) -> None:
    """Compile elementwise SAC helpers with TorchInductor on CUDA."""
    global _ATTN_GATE_FWD, _ATTN_GATE_BWD, _SWIGLU_FWD, _SWIGLU_BWD_ACT
    global _POST_ATTN_SCALE, _POST_ATTN_SCALE_ADD, _POST_MLP_TAIL
    global _SCONV_SCALE_BWD, _SCONV_SCALE_WITH_DOUT_BWD
    global _POST_ATTN_SCALE_ADD_BWD, _POST_ATTN_SCALE_ADD_WITH_DOUT_BWD
    global _POST_MLP_TAIL_BWD, _ACCUM_BF16_TO_FP32_1D, _COMPILED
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
    _SCONV_SCALE_BWD = torch.compile(_sconv_scale_bwd_eager, **ckw)
    _SCONV_SCALE_WITH_DOUT_BWD = torch.compile(_sconv_scale_with_dout_bwd_eager, **ckw)
    _POST_ATTN_SCALE_ADD_BWD = torch.compile(_post_attn_scale_add_bwd_eager, **ckw)
    _POST_ATTN_SCALE_ADD_WITH_DOUT_BWD = torch.compile(_post_attn_scale_add_with_dout_bwd_eager, **ckw)
    _POST_MLP_TAIL_BWD = torch.compile(_post_mlp_tail_bwd_eager, **ckw)
    _ACCUM_BF16_TO_FP32_1D = torch.compile(_accum_bf16_to_fp32_1d_eager, dynamic=True)
    _COMPILED = True


def reset_sac_compiled_helpers() -> None:
    """Reset compiled Inductor SAC helpers between multi-shape benchmark sweeps."""
    global _ATTN_GATE_FWD, _ATTN_GATE_BWD, _SWIGLU_FWD, _SWIGLU_BWD_ACT
    global _POST_ATTN_SCALE, _POST_ATTN_SCALE_ADD, _POST_MLP_TAIL
    global _SCONV_SCALE_BWD, _SCONV_SCALE_WITH_DOUT_BWD
    global _POST_ATTN_SCALE_ADD_BWD, _POST_ATTN_SCALE_ADD_WITH_DOUT_BWD
    global _POST_MLP_TAIL_BWD, _ACCUM_BF16_TO_FP32_1D, _COMPILED
    _ATTN_GATE_FWD = _attn_gate_fwd_eager
    _ATTN_GATE_BWD = _attn_gate_bwd_eager
    _SWIGLU_FWD = _swiglu_fwd_eager
    _SWIGLU_BWD_ACT = _swiglu_bwd_and_act_eager
    _POST_ATTN_SCALE = _post_attn_scale_eager
    _POST_ATTN_SCALE_ADD = _post_attn_scale_add_eager
    _POST_MLP_TAIL = _post_mlp_tail_eager
    _SCONV_SCALE_BWD = _sconv_scale_bwd_eager
    _SCONV_SCALE_WITH_DOUT_BWD = _sconv_scale_with_dout_bwd_eager
    _POST_ATTN_SCALE_ADD_BWD = _post_attn_scale_add_bwd_eager
    _POST_ATTN_SCALE_ADD_WITH_DOUT_BWD = _post_attn_scale_add_with_dout_bwd_eager
    _POST_MLP_TAIL_BWD = _post_mlp_tail_bwd_eager
    _ACCUM_BF16_TO_FP32_1D = _accum_bf16_to_fp32_1d_eager
    _COMPILED = False


def _use_compiled_helper(t: torch.Tensor) -> bool:
    return _COMPILED and t.is_cuda and t.dtype == torch.bfloat16 and int(t.shape[0]) >= 2048


# ------------------------------------------------------------------------------
# `sac_full` Baseline Custom Autograd Functions (`w7880` step `29,986` reference)
# ------------------------------------------------------------------------------
class _SacMmAttnPostFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_out: torch.Tensor, q_in: torch.Tensor, wo_gate: torch.Tensor, wo: torch.Tensor) -> torch.Tensor:
        N = q_in.shape[0]
        dt = q_in.dtype
        q_c = q_in.contiguous()
        attn_2d = attn_out.reshape(N, -1)
        gate_raw_dt = F.linear(q_c, wo_gate.to(dt))
        fwd_fn = _ATTN_GATE_FWD if _use_compiled_helper(gate_raw_dt) else _attn_gate_fwd_eager
        gated = fwd_fn(attn_2d, gate_raw_dt)
        proj = F.linear(gated, wo.to(dt))
        ctx.orig_attn_shape = attn_out.shape
        ctx.save_for_backward(attn_2d, q_c, gate_raw_dt, wo_gate, wo)
        return proj

    @staticmethod
    def backward(ctx, d_proj: torch.Tensor):
        attn_2d, q_c, gate_raw_dt, wo_gate, wo = ctx.saved_tensors
        dt = q_c.dtype
        d_proj_c = d_proj.contiguous()
        wo_dt = wo.to(dt)
        d_gated_dt = torch.mm(d_proj_c, wo_dt)
        bwd_fn = _ATTN_GATE_BWD if _use_compiled_helper(gate_raw_dt) else _attn_gate_bwd_eager
        gated, d_attn_2d, d_gate_raw = bwd_fn(attn_2d, gate_raw_dt, d_gated_dt)

        d_wo = torch.mm(d_proj_c.t(), gated).to(wo.dtype) if ctx.needs_input_grad[3] else None
        d_wo_gate = torch.mm(d_gate_raw.t(), q_c).to(wo_gate.dtype) if ctx.needs_input_grad[2] else None
        d_q_in = torch.mm(d_gate_raw, wo_gate.to(dt)) if ctx.needs_input_grad[1] else None
        d_attn = d_attn_2d.reshape(ctx.orig_attn_shape) if ctx.needs_input_grad[0] else None
        return d_attn, d_q_in, d_wo_gate, d_wo


class _SacMmLinearSwigluFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        wg: torch.Tensor,
        wu: torch.Tensor,
        wd: torch.Tensor,
        gate_cap: float,
        up_cap: float,
    ) -> torch.Tensor:
        dt = h.dtype
        h_c = h.contiguous()
        gate_dt = F.linear(h_c, wg.to(dt))
        up_dt = F.linear(h_c, wu.to(dt))
        fwd_fn = _SWIGLU_FWD if _use_compiled_helper(gate_dt) else _swiglu_fwd_eager
        act = fwd_fn(gate_dt, up_dt, gate_cap, up_cap)
        out = F.linear(act, wd.to(dt))
        ctx.gate_cap = float(gate_cap)
        ctx.up_cap = float(up_cap)
        ctx.save_for_backward(h_c, gate_dt, up_dt, wg, wu, wd)
        return out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        h_c, gate_dt, up_dt, wg, wu, wd = ctx.saved_tensors
        dt = h_c.dtype
        d_out_c = d_out.contiguous()
        wd_dt = wd.to(dt)
        d_act_dt = torch.mm(d_out_c, wd_dt)
        bwd_fn = _SWIGLU_BWD_ACT if _use_compiled_helper(gate_dt) else _swiglu_bwd_and_act_eager
        act_dt, d_gate, d_up = bwd_fn(gate_dt, up_dt, d_act_dt, ctx.gate_cap, ctx.up_cap)

        d_wd = torch.mm(d_out_c.t(), act_dt).to(wd.dtype) if ctx.needs_input_grad[3] else None
        d_wu = torch.mm(d_up.t(), h_c).to(wu.dtype) if ctx.needs_input_grad[2] else None
        d_wg = torch.mm(d_gate.t(), h_c).to(wg.dtype) if ctx.needs_input_grad[1] else None
        if ctx.needs_input_grad[0]:
            d_h = torch.mm(d_up, wu.to(dt)) + torch.mm(d_gate, wg.to(dt))
        else:
            d_h = None
        return d_h, d_wg, d_wu, d_wd, None, None


# ------------------------------------------------------------------------------
# `sac_plus` Custom Autograd Functions (cached BF16 weights + direct `w.grad`)
# ------------------------------------------------------------------------------
class _SacPlusAttnPostFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_out: torch.Tensor, q_in: torch.Tensor, wo_gate: torch.Tensor, wo: torch.Tensor) -> torch.Tensor:
        N = q_in.shape[0]
        dt = q_in.dtype
        q_c = q_in.contiguous()
        attn_2d = attn_out.reshape(N, -1)
        wog_dt = _get_cached_weight(wo_gate, dt)
        wo_dt = _get_cached_weight(wo, dt)
        gate_raw_dt = F.linear(q_c, wog_dt)
        fwd_fn = _ATTN_GATE_FWD if _use_compiled_helper(gate_raw_dt) else _attn_gate_fwd_eager
        gated = fwd_fn(attn_2d, gate_raw_dt)
        proj = F.linear(gated, wo_dt)
        ctx.orig_attn_shape = attn_out.shape
        ctx.wo_gate = wo_gate
        ctx.wo = wo
        ctx.save_for_backward(attn_2d, q_c, gate_raw_dt, wog_dt, wo_dt)
        return proj

    @staticmethod
    def backward(ctx, d_proj: torch.Tensor):
        attn_2d, q_c, gate_raw_dt, wog_dt, wo_dt = ctx.saved_tensors
        d_proj_c = d_proj.contiguous()
        d_gated_dt = torch.mm(d_proj_c, wo_dt)
        bwd_fn = _ATTN_GATE_BWD if _use_compiled_helper(gate_raw_dt) else _attn_gate_bwd_eager
        gated, d_attn_2d, d_gate_raw = bwd_fn(attn_2d, gate_raw_dt, d_gated_dt)

        d_wo = _accum_or_return_grad(ctx.wo, torch.mm(d_proj_c.t(), gated)) if ctx.needs_input_grad[3] else None
        d_wo_gate = _accum_or_return_grad(ctx.wo_gate, torch.mm(d_gate_raw.t(), q_c)) if ctx.needs_input_grad[2] else None
        d_q_in = torch.mm(d_gate_raw, wog_dt) if ctx.needs_input_grad[1] else None
        d_attn = d_attn_2d.reshape(ctx.orig_attn_shape) if ctx.needs_input_grad[0] else None
        return d_attn, d_q_in, d_wo_gate, d_wo


class _SacPlusLinearSwigluFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        wg: torch.Tensor,
        wu: torch.Tensor,
        wd: torch.Tensor,
        gate_cap: float,
        up_cap: float,
    ) -> torch.Tensor:
        dt = h.dtype
        h_c = h.contiguous()
        wg_dt = _get_cached_weight(wg, dt)
        wu_dt = _get_cached_weight(wu, dt)
        wd_dt = _get_cached_weight(wd, dt)
        gate_dt = F.linear(h_c, wg_dt)
        up_dt = F.linear(h_c, wu_dt)
        fwd_fn = _SWIGLU_FWD if _use_compiled_helper(gate_dt) else _swiglu_fwd_eager
        act = fwd_fn(gate_dt, up_dt, gate_cap, up_cap)
        out = F.linear(act, wd_dt)
        ctx.gate_cap = float(gate_cap)
        ctx.up_cap = float(up_cap)
        ctx.wg = wg
        ctx.wu = wu
        ctx.wd = wd
        ctx.save_for_backward(h_c, gate_dt, up_dt, wg_dt, wu_dt, wd_dt)
        return out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        h_c, gate_dt, up_dt, wg_dt, wu_dt, wd_dt = ctx.saved_tensors
        d_out_c = d_out.contiguous()
        d_act_dt = torch.mm(d_out_c, wd_dt)
        bwd_fn = _SWIGLU_BWD_ACT if _use_compiled_helper(gate_dt) else _swiglu_bwd_and_act_eager
        act_dt, d_gate, d_up = bwd_fn(gate_dt, up_dt, d_act_dt, ctx.gate_cap, ctx.up_cap)

        d_wd = _accum_or_return_grad(ctx.wd, torch.mm(d_out_c.t(), act_dt)) if ctx.needs_input_grad[3] else None
        d_wu = _accum_or_return_grad(ctx.wu, torch.mm(d_up.t(), h_c)) if ctx.needs_input_grad[2] else None
        d_wg = _accum_or_return_grad(ctx.wg, torch.mm(d_gate.t(), h_c)) if ctx.needs_input_grad[1] else None
        if ctx.needs_input_grad[0]:
            d_h = torch.mm(d_up, wu_dt)
            d_h.add_(torch.mm(d_gate, wg_dt))
        else:
            d_h = None
        return d_h, d_wg, d_wu, d_wd, None, None


# ------------------------------------------------------------------------------
# `static_sconv` + SublayerScale + Residual Epilogues (with `_ResBridge` fusion)
# ------------------------------------------------------------------------------
def _sconv_bwd_dispatch(
    M,
    gy: torch.Tensor,
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    need_dx: bool,
    need_dw: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if not need_dx and not need_dw:
        return None, None
    if _ISC is not None and getattr(M, "static_sconv", None) is _ISC.static_sconv:
        dx, dw = _ISC.static_sconv_bwd_op(gy, x, w3, same1, same2, same3)
        return (dx if need_dx else None), (dw if need_dw else None)
    with torch.enable_grad():
        x_d = x.detach().requires_grad_(need_dx)
        w_d = w3.detach().requires_grad_(need_dw)
        sc = M.static_sconv(x_d, w_d, same1, same2, same3)
        inputs = []
        if need_dx:
            inputs.append(x_d)
        if need_dw:
            inputs.append(w_d)
        grads = torch.autograd.grad(sc, inputs, gy)
    g_idx = 0
    dx = grads[g_idx] if need_dx else None
    if need_dx:
        g_idx += 1
    dw = grads[g_idx] if need_dw else None
    return dx, dw


class _ResBridge:
    __slots__ = ("d_out", "sc_out")

    def __init__(self) -> None:
        self.d_out: torch.Tensor | None = None
        self.sc_out: torch.Tensor | None = None


class _SacSconvScaleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, M, x, w, same1, same2, same3, scale, save_sc: bool):
        sc_out = M.static_sconv(x, w, same1, same2, same3)
        use_c = (scale is not None) and _use_compiled_helper(sc_out)
        out = (_POST_ATTN_SCALE if use_c else _post_attn_scale_eager)(sc_out, scale)
        ctx.M = M
        ctx.has_scale = scale is not None
        ctx.save_sc = bool(save_sc)
        ctx.x_dtype = x.dtype
        tensors = [x, w, same1, same2, same3]
        if scale is not None:
            tensors.append(scale)
        if save_sc:
            tensors.append(sc_out)
        ctx.save_for_backward(*tensors)
        return out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        saved = ctx.saved_tensors
        x, w, same1, same2, same3 = saved[:5]
        idx = 5
        scale = saved[idx] if ctx.has_scale else None
        if ctx.has_scale:
            idx += 1
        need_dx = bool(ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])
        need_dscale = bool(ctx.has_scale and ctx.needs_input_grad[6])
        if scale is not None and need_dscale:
            sc_out = saved[idx] if ctx.save_sc else ctx.M.static_sconv(x, w, same1, same2, same3)
            bwd_fn = _SCONV_SCALE_BWD if _use_compiled_helper(sc_out) else _sconv_scale_bwd_eager
            d_sc, d_scale = bwd_fn(d_out, sc_out, scale)
        else:
            d_sc = (d_out.float() * scale.float()).to(ctx.x_dtype) if scale is not None else d_out.to(ctx.x_dtype)
            d_scale = None
        dx, dw = _sconv_bwd_dispatch(ctx.M, d_sc, x, w, same1, same2, same3, need_dx, need_dw)
        return None, dx, dw, None, None, None, d_scale, None


class _SacSconvScaleAddFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, M, x, w, same1, same2, same3, scale, block_residual, save_sc: bool):
        sc_out = M.static_sconv(x, w, same1, same2, same3)
        use_c = (scale is not None) and _use_compiled_helper(sc_out)
        out = (_POST_ATTN_SCALE_ADD if use_c else _post_attn_scale_add_eager)(sc_out, scale, block_residual)
        ctx.M = M
        ctx.has_scale = scale is not None
        ctx.save_sc = bool(save_sc)
        ctx.x_dtype = x.dtype
        ctx.br_dtype = block_residual.dtype
        tensors = [x, w, same1, same2, same3]
        if scale is not None:
            tensors.append(scale)
        if save_sc:
            tensors.append(sc_out)
        ctx.save_for_backward(*tensors)
        return out

    @staticmethod
    def backward(ctx, d_res: torch.Tensor):
        saved = ctx.saved_tensors
        x, w, same1, same2, same3 = saved[:5]
        idx = 5
        scale = saved[idx] if ctx.has_scale else None
        if ctx.has_scale:
            idx += 1
        need_dx = bool(ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])
        need_dscale = bool(ctx.has_scale and ctx.needs_input_grad[6])
        need_dbr = bool(ctx.needs_input_grad[7])
        if scale is not None and need_dscale:
            sc_out = saved[idx] if ctx.save_sc else ctx.M.static_sconv(x, w, same1, same2, same3)
            bwd_fn = _POST_ATTN_SCALE_ADD_BWD if _use_compiled_helper(sc_out) else _post_attn_scale_add_bwd_eager
            d_sc, d_scale, d_br_raw = bwd_fn(d_res, sc_out, scale, ctx.br_dtype)
            d_br = d_br_raw if need_dbr else None
        else:
            g_f = d_res.float()
            d_sc = (g_f * scale.float()).to(ctx.x_dtype) if scale is not None else g_f.to(ctx.x_dtype)
            d_scale = None
            d_br = g_f.to(ctx.br_dtype) if need_dbr else None
        dx, dw = _sconv_bwd_dispatch(ctx.M, d_sc, x, w, same1, same2, same3, need_dx, need_dw)
        return None, dx, dw, None, None, None, d_scale, d_br, None


class _SacMlpTailFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, M, x, w, same1, same2, same3, scale, residual, out_dtype: torch.dtype, save_sc: bool):
        sc_out = M.static_sconv(x, w, same1, same2, same3)
        use_c = (scale is not None) and _use_compiled_helper(sc_out)
        out = (_POST_MLP_TAIL if use_c else _post_mlp_tail_eager)(sc_out, scale, residual, out_dtype)
        ctx.M = M
        ctx.has_scale = scale is not None
        ctx.save_sc = bool(save_sc)
        ctx.x_dtype = x.dtype
        ctx.res_dtype = residual.dtype
        tensors = [x, w, same1, same2, same3]
        if scale is not None:
            tensors.append(scale)
        if save_sc:
            tensors.append(sc_out)
        ctx.save_for_backward(*tensors)
        return out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        saved = ctx.saved_tensors
        x, w, same1, same2, same3 = saved[:5]
        idx = 5
        scale = saved[idx] if ctx.has_scale else None
        if ctx.has_scale:
            idx += 1
        need_dx = bool(ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])
        need_dscale = bool(ctx.has_scale and ctx.needs_input_grad[6])
        need_dres = bool(ctx.needs_input_grad[7])
        if scale is not None and need_dscale:
            sc_out = saved[idx] if ctx.save_sc else ctx.M.static_sconv(x, w, same1, same2, same3)
            bwd_fn = _POST_MLP_TAIL_BWD if _use_compiled_helper(sc_out) else _post_mlp_tail_bwd_eager
            d_sc, d_scale, d_res_raw = bwd_fn(d_out, sc_out, scale, ctx.res_dtype)
            d_res = d_res_raw if need_dres else None
        else:
            g_f = d_out.float()
            d_sc = (g_f * scale.float()).to(ctx.x_dtype) if scale is not None else g_f.to(ctx.x_dtype)
            d_scale = None
            d_res = g_f.to(ctx.res_dtype) if need_dres else None
        dx, dw = _sconv_bwd_dispatch(ctx.M, d_sc, x, w, same1, same2, same3, need_dx, need_dw)
        return None, dx, dw, None, None, None, d_scale, d_res, None, None


class _SacSconvScaleBridgeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, M, x, w, same1, same2, same3, scale, bridge: _ResBridge):
        sc_out = M.static_sconv(x, w, same1, same2, same3)
        bridge.sc_out = sc_out.detach()
        use_c = (scale is not None) and _use_compiled_helper(sc_out)
        out = (_POST_ATTN_SCALE if use_c else _post_attn_scale_eager)(sc_out, scale)
        ctx.M = M
        ctx.bridge = bridge
        ctx.has_scale = scale is not None
        ctx.x_dtype = x.dtype
        tensors = [x, w, same1, same2, same3]
        if scale is not None:
            tensors.append(scale)
        tensors.append(sc_out)
        ctx.save_for_backward(*tensors)
        return out

    @staticmethod
    def backward(ctx, dp: torch.Tensor):
        d_out = ctx.bridge.d_out
        ctx.bridge.d_out = None
        saved = ctx.saved_tensors
        x, w, same1, same2, same3 = saved[:5]
        idx = 5
        scale = saved[idx] if ctx.has_scale else None
        if ctx.has_scale:
            idx += 1
        sc_out = saved[idx]
        need_dx = bool(ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])
        need_dscale = bool(ctx.has_scale and ctx.needs_input_grad[6])
        if scale is not None and need_dscale:
            if d_out is not None:
                bwd_fn = (
                    _SCONV_SCALE_WITH_DOUT_BWD
                    if _use_compiled_helper(sc_out)
                    else _sconv_scale_with_dout_bwd_eager
                )
                d_sc, d_scale = bwd_fn(dp, d_out, sc_out, scale)
            else:
                bwd_fn = _SCONV_SCALE_BWD if _use_compiled_helper(sc_out) else _sconv_scale_bwd_eager
                d_sc, d_scale = bwd_fn(dp, sc_out, scale)
        else:
            g_f = (d_out.float() + dp.float()) if d_out is not None else dp.float()
            d_sc = (g_f * scale.float()).to(ctx.x_dtype) if scale is not None else g_f.to(ctx.x_dtype)
            d_scale = None
        dx, dw = _sconv_bwd_dispatch(ctx.M, d_sc, x, w, same1, same2, same3, need_dx, need_dw)
        return None, dx, dw, None, None, None, d_scale, None


class _SacSconvScaleAddBridgeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, M, x, w, same1, same2, same3, scale, block_residual, bridge: _ResBridge):
        sc_out = M.static_sconv(x, w, same1, same2, same3)
        bridge.sc_out = sc_out.detach()
        use_c = (scale is not None) and _use_compiled_helper(sc_out)
        out = (_POST_ATTN_SCALE_ADD if use_c else _post_attn_scale_add_eager)(sc_out, scale, block_residual)
        ctx.M = M
        ctx.bridge = bridge
        ctx.has_scale = scale is not None
        ctx.x_dtype = x.dtype
        ctx.br_dtype = block_residual.dtype
        tensors = [x, w, same1, same2, same3]
        if scale is not None:
            tensors.append(scale)
        tensors.append(sc_out)
        ctx.save_for_backward(*tensors)
        return out

    @staticmethod
    def backward(ctx, dp: torch.Tensor):
        d_out = ctx.bridge.d_out
        ctx.bridge.d_out = None
        saved = ctx.saved_tensors
        x, w, same1, same2, same3 = saved[:5]
        idx = 5
        scale = saved[idx] if ctx.has_scale else None
        if ctx.has_scale:
            idx += 1
        sc_out = saved[idx]
        need_dx = bool(ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])
        need_dscale = bool(ctx.has_scale and ctx.needs_input_grad[6])
        need_dbr = bool(ctx.needs_input_grad[7])
        if scale is not None and need_dscale:
            if d_out is not None:
                bwd_fn = (
                    _POST_ATTN_SCALE_ADD_WITH_DOUT_BWD
                    if _use_compiled_helper(sc_out)
                    else _post_attn_scale_add_with_dout_bwd_eager
                )
                d_sc, d_scale, d_br_raw = bwd_fn(dp, d_out, sc_out, scale, ctx.br_dtype)
            else:
                bwd_fn = (
                    _POST_ATTN_SCALE_ADD_BWD
                    if _use_compiled_helper(sc_out)
                    else _post_attn_scale_add_bwd_eager
                )
                d_sc, d_scale, d_br_raw = bwd_fn(dp, sc_out, scale, ctx.br_dtype)
            d_br = d_br_raw if need_dbr else None
        else:
            g_f = (d_out.float() + dp.float()) if d_out is not None else dp.float()
            d_sc = (g_f * scale.float()).to(ctx.x_dtype) if scale is not None else g_f.to(ctx.x_dtype)
            d_scale = None
            d_br = g_f.to(ctx.br_dtype) if need_dbr else None
        dx, dw = _sconv_bwd_dispatch(ctx.M, d_sc, x, w, same1, same2, same3, need_dx, need_dw)
        return None, dx, dw, None, None, None, d_scale, d_br, None


class _SacMlpTailBridgeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        M,
        x,
        w,
        same1,
        same2,
        same3,
        scale,
        residual,
        out_dtype: torch.dtype,
        bridge: _ResBridge,
    ):
        sc_out = M.static_sconv(x, w, same1, same2, same3)
        use_c = (scale is not None) and _use_compiled_helper(sc_out)
        out = (_POST_MLP_TAIL if use_c else _post_mlp_tail_eager)(sc_out, scale, residual, out_dtype)
        ctx.M = M
        ctx.bridge = bridge
        ctx.has_scale = scale is not None
        ctx.x_dtype = x.dtype
        tensors = [x, w, same1, same2, same3]
        if scale is not None:
            tensors.append(scale)
        tensors.append(sc_out)
        ctx.save_for_backward(*tensors)
        return out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        saved = ctx.saved_tensors
        x, w, same1, same2, same3 = saved[:5]
        idx = 5
        scale = saved[idx] if ctx.has_scale else None
        if ctx.has_scale:
            idx += 1
        sc_out = saved[idx]
        need_dx = bool(ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])
        need_dscale = bool(ctx.has_scale and ctx.needs_input_grad[6])
        if bool(ctx.needs_input_grad[7]):
            ctx.bridge.d_out = d_out
        if scale is not None and need_dscale:
            bwd_fn = _SCONV_SCALE_BWD if _use_compiled_helper(sc_out) else _sconv_scale_bwd_eager
            d_sc, d_scale = bwd_fn(d_out, sc_out, scale)
        else:
            d_sc = (d_out.float() * scale.float()).to(ctx.x_dtype) if scale is not None else d_out.to(ctx.x_dtype)
            d_scale = None
        dx, dw = _sconv_bwd_dispatch(ctx.M, d_sc, x, w, same1, same2, same3, need_dx, need_dw)
        return None, dx, dw, None, None, None, d_scale, None, None, None


# ------------------------------------------------------------------------------
# Scoped `saved_tensors_hooks` zero-GEMM/zero-`sconv` `residual` reconstruction
# ------------------------------------------------------------------------------
_RES_SENTINEL = object()


def _sac_mlp_norm_core(M, blk, mlp_blocks, residual, messages, dtype: torch.dtype, fused: bool) -> torch.Tensor:
    import inkling_ckpt as IC
    force_fp32 = bool(getattr(IC, "FORCE_FP32_MLP", False))
    mlp_dt = dtype if (force_fp32 or not residual.is_cuda) else torch.bfloat16
    if messages is None and fused:
        return M._IAR2.block_attn_res_rms_norm(
            mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, mlp_dt
        )
    m_in = M._BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
    if messages is not None:
        m_in = blk.mlp_msg_gate(m_in, messages[3])
    return M.rms_norm_f32(m_in, blk.post_attention_layernorm, blk.eps).to(mlp_dt)


def _sac_mlp_norm_with_res_recompute(
    M,
    blk,
    mlp_blocks,
    residual: torch.Tensor,
    messages,
    dtype: torch.dtype,
    fused: bool,
    sc_det: torch.Tensor,
    scale_det: torch.Tensor | None,
    br_det: torch.Tensor | None,
) -> torch.Tensor:
    res_storage_ptr = residual.untyped_storage().data_ptr()
    packs = [0]
    holder: list = [[sc_det, scale_det, br_det, None]]

    def _pack(t: torch.Tensor):
        if t.untyped_storage().data_ptr() == res_storage_ptr:
            packs[0] += 1
            return (_RES_SENTINEL, tuple(t.shape), tuple(t.stride()), int(t.storage_offset()))
        return t

    def _unpack(packed):
        if isinstance(packed, tuple) and len(packed) == 4 and packed[0] is _RES_SENTINEL:
            _, shape, stride, offset = packed
            st = holder[0]
            res = st[3]
            if res is None:
                sc_d, sc_scale, br_d = st[0], st[1], st[2]
                with torch.no_grad():
                    use_c = (sc_scale is not None) and _use_compiled_helper(sc_d)
                    if br_d is None:
                        res = (_POST_ATTN_SCALE if use_c else _post_attn_scale_eager)(sc_d, sc_scale)
                    else:
                        res = (_POST_ATTN_SCALE_ADD if use_c else _post_attn_scale_add_eager)(sc_d, sc_scale, br_d)
                st[3] = res
            packs[0] -= 1
            if packs[0] <= 0:
                holder[0] = [None, None, None, None]
            if (tuple(res.shape), tuple(res.stride()), int(res.storage_offset())) != (shape, stride, offset):
                return torch.as_strided(res, shape, stride, offset)
            return res
        return packed

    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        out = _sac_mlp_norm_core(M, blk, mlp_blocks, residual, messages, dtype, fused)
    if packs[0] == 0:
        holder[0] = [None, None, None, None]
    return out


def _has_a4_part_a(M) -> bool:
    return bool(
        getattr(M, "G2_EPILOGUE", False)
        and getattr(M, "G2_KERNEL", True)
        and callable(getattr(M, "static_sconv_scale", None))
        and callable(getattr(M, "static_sconv_res", None))
    )


def _sac_mlp_norm_with_a4_res_recompute(
    M,
    blk,
    mlp_blocks,
    residual: torch.Tensor,
    messages,
    dtype: torch.dtype,
    fused: bool,
    proj_det: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    br_det: torch.Tensor | None,
    bwd2: int,
) -> torch.Tensor:
    res_storage_ptr = residual.untyped_storage().data_ptr()
    packs = [0]
    w_det = blk.post_attn_sconv.detach()
    sc_det = blk.post_attn_scale.detach() if blk.post_attn_scale is not None else None
    holder: list = [[proj_det, w_det, same1, same2, same3, sc_det, br_det, None]]

    def _pack(t: torch.Tensor):
        if t.untyped_storage().data_ptr() == res_storage_ptr:
            packs[0] += 1
            return (_RES_SENTINEL, tuple(t.shape), tuple(t.stride()), int(t.storage_offset()))
        return t

    def _unpack(packed):
        if isinstance(packed, tuple) and len(packed) == 4 and packed[0] is _RES_SENTINEL:
            _, shape, stride, offset = packed
            st = holder[0]
            res = st[7]
            if res is None:
                p_d, w_d, s1, s2, s3, scale_d, br_d = st[:7]
                with torch.no_grad():
                    if br_d is None:
                        res = M.static_sconv_scale(p_d, w_d, s1, s2, s3, scale_d)
                    else:
                        res = M.static_sconv_res(p_d, w_d, s1, s2, s3, scale_d, br_d, False, bwd2)
                st[7] = res
            packs[0] -= 1
            if packs[0] <= 0:
                holder[0] = [None] * 8
            if (tuple(res.shape), tuple(res.stride()), int(res.storage_offset())) != (shape, stride, offset):
                return torch.as_strided(res, shape, stride, offset)
            return res
        return packed

    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        out = _sac_mlp_norm_core(M, blk, mlp_blocks, residual, messages, dtype, fused)
    if packs[0] == 0:
        holder[0] = [None] * 8
    return out


# ------------------------------------------------------------------------------
# Per-Block Deterministic Entrypoints (`sac_full`, `sac_plus`, `sac_plus_keepres`)
# ------------------------------------------------------------------------------
def sac_full_block(M, blk, hidden_states, normed_blocks, messages, meta):
    """Live step-`29,986` `sac_full` baseline (`0` GEMMs and `0` `static_sconv` replayed; A4-aware)."""
    if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
        return blk(hidden_states, normed_blocks, messages, meta)
    import inkling_ckpt as IC
    SAC_STATS["sac_full_visits"] += 1
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    block_residual = hidden_states
    fused = M._fused_ar(hidden_states)
    use_a4 = _has_a4_part_a(M) and blk.post_attn_scale is not None and blk.post_mlp_scale is not None
    bwd2 = int(getattr(M, "G2_BWD2", 3))

    q, k, v, rel_states, sinks, q_in = IC._pre(M, blk, hidden_states, normed_blocks, messages, meta)
    attn_out = IC._attn(M, blk, q, k, v, rel_states, sinks, meta)

    proj = _SacMmAttnPostFn.apply(attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight)
    if blk.is_block_boundary:
        if use_a4:
            residual = M.static_sconv_scale(proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale)
        else:
            residual = _SacSconvScaleFn.apply(
                M, proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale, True
            )
        if fused:
            normed_br = M._IAR2.unweighted_rms_norm_bf16(block_residual, blk.eps, dtype)
        else:
            normed_br = M.unweighted_rms_norm_f32(block_residual, blk.eps).to(dtype)
        mlp_blocks = [*normed_blocks, normed_br]
    else:
        if use_a4:
            residual = M.static_sconv_res(
                proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale, block_residual, False, bwd2
            )
        else:
            residual = _SacSconvScaleAddFn.apply(
                M, proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale, block_residual, True
            )
        normed_br = None
        mlp_blocks = normed_blocks

    m_h = _sac_mlp_norm_core(M, blk, mlp_blocks, residual, messages, dtype, fused)
    mlp_out = _SacMmLinearSwigluFn.apply(
        m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight, blk.gate_cap, blk.up_cap
    )
    if use_a4:
        out = M.static_sconv_res(
            mlp_out, blk.post_mlp_sconv, same1, same2, same3, blk.post_mlp_scale, residual, (dtype == torch.bfloat16), bwd2
        )
    else:
        out = _SacMlpTailFn.apply(
            M, mlp_out, blk.post_mlp_sconv, same1, same2, same3, blk.post_mlp_scale, residual, dtype, True
        )
    return out, normed_br


def _sac_plus_impl(M, blk, hidden_states, normed_blocks, messages, meta, *, recompute_res: bool):
    if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
        return blk(hidden_states, normed_blocks, messages, meta)
    import inkling_ckpt as IC
    SAC_STATS["sac_plus_visits" if recompute_res else "sac_plus_keepres_visits"] += 1
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    block_residual = hidden_states
    fused = M._fused_ar(hidden_states)
    use_a4 = _has_a4_part_a(M) and blk.post_attn_scale is not None and blk.post_mlp_scale is not None
    bwd2 = int(getattr(M, "G2_BWD2", 3))

    use_wcache = (dtype == torch.bfloat16)
    q, k, v, rel_states, sinks, q_in = IC._pre(
        M,
        blk,
        hidden_states,
        normed_blocks,
        messages,
        meta,
        weight_view_fn=_bf16_weight_view if use_wcache else None,
    )
    attn_out = IC._attn(M, blk, q, k, v, rel_states, sinks, meta)

    proj = (
        _SacPlusAttnPostFn.apply(attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight)
        if use_wcache
        else _SacMmAttnPostFn.apply(attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight)
    )

    if use_a4:
        if blk.is_block_boundary:
            residual = M.static_sconv_scale(proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale)
            if fused:
                normed_br = M._IAR2.unweighted_rms_norm_bf16(block_residual, blk.eps, dtype)
            else:
                normed_br = M.unweighted_rms_norm_f32(block_residual, blk.eps).to(dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            br_det = None
        else:
            residual = M.static_sconv_res(
                proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale, block_residual, False, bwd2
            )
            normed_br = None
            mlp_blocks = normed_blocks
            br_det = block_residual.detach()

        if recompute_res and messages is None and blk.mlp_res_query is not None:
            m_h = _sac_mlp_norm_with_a4_res_recompute(
                M, blk, mlp_blocks, residual, messages, dtype, fused, proj.detach(), same1, same2, same3, br_det, bwd2
            )
        else:
            m_h = _sac_mlp_norm_core(M, blk, mlp_blocks, residual, messages, dtype, fused)

        mlp_out = (
            _SacPlusLinearSwigluFn.apply(
                m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight, blk.gate_cap, blk.up_cap
            )
            if m_h.dtype == torch.bfloat16
            else _SacMmLinearSwigluFn.apply(
                m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight, blk.gate_cap, blk.up_cap
            )
        )
        out = M.static_sconv_res(
            mlp_out, blk.post_mlp_sconv, same1, same2, same3, blk.post_mlp_scale, residual, (dtype == torch.bfloat16), bwd2
        )
        return out, normed_br

    nb_after = len(normed_blocks) + (1 if blk.is_block_boundary else 0)
    use_triton_ar = bool(
        messages is None
        and fused
        and blk.mlp_res_query is not None
        and getattr(M, "_IAR2", None) is not None
        and M._IAR2._use_triton(hidden_states, nb_after)
    )

    if use_triton_ar:
        bridge = _ResBridge()
        if blk.is_block_boundary:
            residual = _SacSconvScaleBridgeFn.apply(
                M, proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale, bridge
            )
            normed_br = M._IAR2.unweighted_rms_norm_bf16(block_residual, blk.eps, dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            br_det = None
        else:
            residual = _SacSconvScaleAddBridgeFn.apply(
                M, proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale, block_residual, bridge
            )
            normed_br = None
            mlp_blocks = normed_blocks
            br_det = block_residual.detach()
        sc_det = bridge.sc_out
        bridge.sc_out = None

        if recompute_res and sc_det is not None:
            scale_det = blk.post_attn_scale.detach() if blk.post_attn_scale is not None else None
            m_h = _sac_mlp_norm_with_res_recompute(
                M, blk, mlp_blocks, residual, messages, dtype, fused, sc_det, scale_det, br_det
            )
        else:
            m_h = _sac_mlp_norm_core(M, blk, mlp_blocks, residual, messages, dtype, fused)

        mlp_out = (
            _SacPlusLinearSwigluFn.apply(
                m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight, blk.gate_cap, blk.up_cap
            )
            if m_h.dtype == torch.bfloat16
            else _SacMmLinearSwigluFn.apply(
                m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight, blk.gate_cap, blk.up_cap
            )
        )
        out = _SacMlpTailBridgeFn.apply(
            M, mlp_out, blk.post_mlp_sconv, same1, same2, same3, blk.post_mlp_scale, residual, dtype, bridge
        )
        return out, normed_br

    # Non-Triton / CPU / `messages is not None` exact fallback
    if blk.is_block_boundary:
        residual = _SacSconvScaleFn.apply(
            M, proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale, True
        )
        if fused:
            normed_br = M._IAR2.unweighted_rms_norm_bf16(block_residual, blk.eps, dtype)
        else:
            normed_br = M.unweighted_rms_norm_f32(block_residual, blk.eps).to(dtype)
        mlp_blocks = [*normed_blocks, normed_br]
    else:
        residual = _SacSconvScaleAddFn.apply(
            M, proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale, block_residual, True
        )
        normed_br = None
        mlp_blocks = normed_blocks

    m_h = _sac_mlp_norm_core(M, blk, mlp_blocks, residual, messages, dtype, fused)
    mlp_out = (
        _SacPlusLinearSwigluFn.apply(
            m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight, blk.gate_cap, blk.up_cap
        )
        if m_h.dtype == torch.bfloat16
        else _SacMmLinearSwigluFn.apply(
            m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight, blk.gate_cap, blk.up_cap
        )
    )
    out = _SacMlpTailFn.apply(
        M, mlp_out, blk.post_mlp_sconv, same1, same2, same3, blk.post_mlp_scale, residual, dtype, True
    )
    return out, normed_br


def sac_plus_block(M, blk, hidden_states, normed_blocks, messages, meta):
    return _sac_plus_impl(M, blk, hidden_states, normed_blocks, messages, meta, recompute_res=True)


def sac_plus_keepres_block(M, blk, hidden_states, normed_blocks, messages, meta):
    return _sac_plus_impl(M, blk, hidden_states, normed_blocks, messages, meta, recompute_res=False)


def install(inkling_ckpt_mod) -> None:
    inkling_ckpt_mod.register_layer_fn("sac_plus", sac_plus_block)
    inkling_ckpt_mod.register_layer_fn("sac_plus_keepres", sac_plus_keepres_block)
    inkling_ckpt_mod.register_layer_fn("sac_full", sac_full_block)
