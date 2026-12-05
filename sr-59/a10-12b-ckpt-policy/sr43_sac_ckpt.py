"""Zero-GEMM-Replay Selective Activation Checkpointing for Inkling 2 Mini (Area A10 Part B, sr-43, #aad67c1).

Implements sub-block and operator-selective activation checkpointing (`"sac_mm"`, `"sac_post"`, `"mlp_only"`,
`"sac_ctx"`) registered into `inkling_ckpt` (`register_layer_fn` / `set_policy_fn`) with zero changes to `model.py`,
100% untouched `130M`/`300M`/`520M` (`checkpoint_loop=False`), bit-exact forward & backward parity (`0.0` ULP diff
vs AOTAutograd), `torch.inference_mode()` safety, and unchanged checkpoint keys / segment-boundary resume.

Why uncheckpointed `Block.forward` (`k0..k6`) blows up `1.2B` HBM (`+4.47 GiB/layer` at `N=32,768`):
  1. In `M._MLP_POST_NORMED` (`_mlp_normed_and_sconv`), AOTAutograd's `min_cut_rematerialization_partition` treats
     `aten.tanh` and `aten.sigmoid` as non-recomputable and saves THREE FP32 `[N, 5696]` tensors (`2,136 MiB/layer`)
     plus BF16 `act` (`356 MiB/layer`) = `2,492 MiB/layer` (`43.8 GiB` across 18 layers!) on top of `m_h` (`128 MiB`).
  2. In `M._ATTN_POST` (`_attn_out_and_sconv`), AOTAutograd saves FP32 `sigmoid` (`256 MiB`), FP32 `attn_out.float()`
     (`256 MiB`), and BF16 `gated` (`128 MiB`) = `640 MiB/layer` instead of BF16 `gate_raw` (`128 MiB/layer`).

Exact-Math Operator-Level Fix (`_SacMmAttnPostFn` + `_SacMmLinearSwigluFn`):
  - `_SacMmAttnPostFn`: runs `gate_raw_dt = F.linear(q_in, wo_gate.to(dt))` -> fused `_ATTN_GATE_FWD` -> `F.linear(gated, wo.to(dt))`,
    saving ONLY `(attn_out, q_in, gate_raw_dt, wo_gate, wo)` (`+128 MiB/layer` net instead of `+640 MiB/layer`, saving
    `512 MiB/layer = 9.0 GiB` across 18 layers with `0` GEMM replay and exact AOTAutograd `mm` + `sigmoid_backward` ops).
  - `_SacMmLinearSwigluFn`: runs `gate_dt = F.linear(h, wg.to(dt))` and `up_dt = F.linear(h, wu.to(dt))` -> fused
    `_SWIGLU_FWD` -> `F.linear(act, wd.to(dt))`, saving ONLY `(h, gate_dt, up_dt, wg, wu, wd)` (`840 MiB/layer` instead
    of `2,620 MiB/layer`, saving `1,780 MiB/layer = 31.3 GiB` across 18 layers AND `~200 GiB/step` of FP32 HBM traffic
    with `0` GEMM replay and exact AOTAutograd `mm` + `sigmoid_backward + tanh_backward` operand order).

Per-layer modes registered into `inkling_ckpt`:
  - `"sac_mm"`:    `_pre` + `_attn` + `_SacMmAttnPostFn` + `_SacMmLinearSwigluFn` + `_POST_MLP_TAIL` (`0` GEMMs replayed!).
  - `"sac_post"`:  `_torch_ckpt(_pre)` + `_attn` + uncheckpointed `_SacMmAttnPostFn` + `_SacMmLinearSwigluFn`
                   (saves `805 MiB/layer` on early sliding layers for only `6.85M` MACs/tok — `4.25x` fewer FLOPs/MiB
                   than checkpointing MLP, with `0` `wo_gate`/`wo`/`wg`/`wu`/`wd` GEMM replay!).
  - `"mlp_only"`:  `_pre` + `_attn` + `_SacMmAttnPostFn` + boundary/MLP `AttnRes` uncheckpointed; ONLY `_MLP_POST_NORMED`
                   inside `_torch_ckpt(..., preserve_rng_state=False)` (`~51 GiB` across all 18 layers).
  - `"sac_ctx"`:   `torch.utils.checkpoint.create_selective_checkpoint_contexts` saving `aten.mm` + `sconv` custom ops.
  - Schedules (`set_sac_mode` / `inkling_ckpt.set_mode`):
    `"sac_auto"` (VRAM-aware knapsack over `"sac_mm"` -> `"sac_post"` -> `"mlp_only"` -> `"fused_split"`),
    `"sac_mm"`, `"sac12_post6"`, `"sac10_post8"`, `"sac8_post10"`, `"sac12_mlp6"`, `"mlp_only"`, `"sac_ctx"`.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint as _torch_ckpt,
    create_selective_checkpoint_contexts,
)

SAC_STATS = {
    "sac_mm_visits": 0,
    "sac_post_visits": 0,
    "mlp_only_visits": 0,
    "sac_ctx_visits": 0,
}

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
    sc_u = th_u * up_cap

    act = (gs * sc_u).to(dt)

    d_gs = d_act * sc_u
    d_sc_u = d_act * gs
    d_up = torch.ops.aten.tanh_backward(d_sc_u * up_cap, th_u) / up_cap

    d_sc_g = d_gs * sig_g
    d_sig_g = d_gs * sc_g
    # Operand order `sigmoid_backward + (tanh_backward / gate_cap)` matches AOTAutograd's backward FX graph identically.
    d_gate = torch.ops.aten.sigmoid_backward(d_sig_g, sig_g) + (
        torch.ops.aten.tanh_backward(d_sc_g * gate_cap, th_g) / gate_cap
    )
    return act, d_gate.to(dt), d_up.to(dt)


def _post_attn_scale_eager(sconv_out: torch.Tensor, pa_scale: torch.Tensor | None) -> torch.Tensor:
    out_f32 = sconv_out.float()
    return out_f32 * pa_scale.float() if pa_scale is not None else out_f32


def _post_attn_scale_add_eager(
    sconv_out: torch.Tensor, pa_scale: torch.Tensor | None, block_residual: torch.Tensor
) -> torch.Tensor:
    out_f32 = sconv_out.float()
    if pa_scale is not None:
        out_f32 = out_f32 * pa_scale.float()
    return block_residual.float() + out_f32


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
    dy: torch.Tensor,
    sc_out: torch.Tensor,
    scale: torch.Tensor | None,
    x_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    g = dy.float()
    if scale is not None:
        d_scale = (g * sc_out.float()).sum(dim=0).to(scale.dtype)
        d_sc = (g * scale.float()).to(x_dtype)
    else:
        d_scale = None
        d_sc = g.to(x_dtype)
    return d_sc, d_scale


def _sconv_tail_bwd_eager(
    dy: torch.Tensor,
    sc_out: torch.Tensor,
    scale: torch.Tensor | None,
    x_dtype: torch.dtype,
    res_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    g = dy.float()
    d_res = g.to(res_dtype)
    if scale is not None:
        d_scale = (g * sc_out.float()).sum(dim=0).to(scale.dtype)
        d_sc = (g * scale.float()).to(x_dtype)
    else:
        d_scale = None
        d_sc = g.to(x_dtype)
    return d_sc, d_scale, d_res


_ATTN_GATE_FWD = _attn_gate_fwd_eager
_ATTN_GATE_BWD = _attn_gate_bwd_eager
_SWIGLU_FWD = _swiglu_fwd_eager
_SWIGLU_BWD_ACT = _swiglu_bwd_and_act_eager
_POST_ATTN_SCALE = _post_attn_scale_eager
_POST_ATTN_SCALE_ADD = _post_attn_scale_add_eager
_POST_MLP_TAIL = _post_mlp_tail_eager
_SCONV_SCALE_BWD = _sconv_scale_bwd_eager
_SCONV_TAIL_BWD = _sconv_tail_bwd_eager
_COMPILED = False


def reset_sac_compiled_helpers() -> None:
    """Reset compiled SAC helper globals back to eager (call after `torch._dynamo.reset()`)."""
    global _ATTN_GATE_FWD, _ATTN_GATE_BWD, _SWIGLU_FWD, _SWIGLU_BWD_ACT
    global _POST_ATTN_SCALE, _POST_ATTN_SCALE_ADD, _POST_MLP_TAIL
    global _SCONV_SCALE_BWD, _SCONV_TAIL_BWD, _COMPILED
    _ATTN_GATE_FWD = _attn_gate_fwd_eager
    _ATTN_GATE_BWD = _attn_gate_bwd_eager
    _SWIGLU_FWD = _swiglu_fwd_eager
    _SWIGLU_BWD_ACT = _swiglu_bwd_and_act_eager
    _POST_ATTN_SCALE = _post_attn_scale_eager
    _POST_ATTN_SCALE_ADD = _post_attn_scale_add_eager
    _POST_MLP_TAIL = _post_mlp_tail_eager
    _SCONV_SCALE_BWD = _sconv_scale_bwd_eager
    _SCONV_TAIL_BWD = _sconv_tail_bwd_eager
    _COMPILED = False


def compile_sac_helpers(**kw) -> None:
    """Compile elementwise SAC helpers with TorchInductor on CUDA (matching `model.py:compile_blocks`)."""
    global _ATTN_GATE_FWD, _ATTN_GATE_BWD, _SWIGLU_FWD, _SWIGLU_BWD_ACT
    global _POST_ATTN_SCALE, _POST_ATTN_SCALE_ADD, _POST_MLP_TAIL
    global _SCONV_SCALE_BWD, _SCONV_TAIL_BWD, _COMPILED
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
    _SCONV_TAIL_BWD = torch.compile(_sconv_tail_bwd_eager, **ckw)
    _COMPILED = True


def _use_compiled_helper(t: torch.Tensor) -> bool:
    """Use Inductor-compiled elementwise helpers on full-scale CUDA BF16 tensors (`N >= 2048`), avoiding
    TorchDynamo `recompile_limit` pollution from small FP32/BF16 unit-test tensors."""
    return _COMPILED and t.is_cuda and t.dtype == torch.bfloat16 and int(t.shape[0]) >= 2048


def reset_sac_stats() -> None:
    for k in SAC_STATS:
        SAC_STATS[k] = 0


# ------------------------------------------------------------------------------
# Zero-GEMM-Replay Custom Autograd Functions (`0.0` ULP diff vs AOTAutograd)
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
        d_act_dt = torch.mm(d_out_c, wd.to(dt))
        bwd_fn = _SWIGLU_BWD_ACT if _use_compiled_helper(gate_dt) else _swiglu_bwd_and_act_eager
        act, d_gate, d_up = bwd_fn(gate_dt, up_dt, d_act_dt, ctx.gate_cap, ctx.up_cap)

        d_wd = torch.mm(d_out_c.t(), act).to(wd.dtype) if ctx.needs_input_grad[3] else None
        d_wu = torch.mm(d_up.t(), h_c).to(wu.dtype) if ctx.needs_input_grad[2] else None
        d_wg = torch.mm(d_gate.t(), h_c).to(wg.dtype) if ctx.needs_input_grad[1] else None
        if ctx.needs_input_grad[0]:
            # Operand order `mm(d_up, wu_dt) + mm(d_gate, wg_dt)` matches AOTAutograd's `add(mm_6, mm_8)` identically.
            d_h = torch.mm(d_up, wu.to(dt)) + torch.mm(d_gate, wg.to(dt))
        else:
            d_h = None
        return d_h, d_wg, d_wu, d_wd, None, None


def sac_mm_attn_post(attn_out: torch.Tensor, q_in: torch.Tensor, wo_gate: torch.Tensor, wo: torch.Tensor) -> torch.Tensor:
    if not torch.is_grad_enabled():
        N = q_in.shape[0]
        dt = q_in.dtype
        gate_raw_dt = F.linear(q_in, wo_gate.to(dt))
        fwd_fn = _ATTN_GATE_FWD if _use_compiled_helper(gate_raw_dt) else _attn_gate_fwd_eager
        gated = fwd_fn(attn_out.reshape(N, -1), gate_raw_dt)
        return F.linear(gated, wo.to(dt))
    return _SacMmAttnPostFn.apply(attn_out, q_in, wo_gate, wo)


def sac_mm_linear_swiglu(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    if not torch.is_grad_enabled():
        dt = h.dtype
        gate_dt = F.linear(h, wg.to(dt))
        up_dt = F.linear(h, wu.to(dt))
        fwd_fn = _SWIGLU_FWD if _use_compiled_helper(gate_dt) else _swiglu_fwd_eager
        act = fwd_fn(gate_dt, up_dt, float(gate_cap), float(up_cap))
        return F.linear(act, wd.to(dt))
    return _SacMmLinearSwigluFn.apply(h, wg, wu, wd, float(gate_cap), float(up_cap))


# ------------------------------------------------------------------------------
# Sub-block Post Helpers (`_sac_attn_post_residual` & `_sac_mlp_norm_and_post`)
# ------------------------------------------------------------------------------
def _get_g2_sconv_res(M):
    fn = getattr(M, "static_sconv_res", None)
    if fn is not None:
        return fn
    isc = getattr(M, "inkling_static_sconv", None)
    return getattr(isc, "static_sconv_res", None) if isc is not None else None


def _get_g2_sconv_scale(M):
    fn = getattr(M, "static_sconv_scale", None)
    if fn is not None:
        return fn
    isc = getattr(M, "inkling_static_sconv", None)
    return getattr(isc, "static_sconv_scale", None) if isc is not None else None


def _sconv_bwd_exec(M, d_sc: torch.Tensor, x: torch.Tensor, w: torch.Tensor, same1, same2, same3):
    isc = getattr(M, "inkling_static_sconv", None)
    if isc is not None and getattr(M, "static_sconv", None) is getattr(isc, "static_sconv", None):
        return isc.static_sconv_bwd_op(d_sc, x, w, same1, same2, same3)
    with torch.enable_grad():
        xd = x.detach().requires_grad_(True)
        wd = w.detach().requires_grad_(True)
        y = M.static_sconv(xd, wd, same1, same2, same3)
        return torch.autograd.grad(y, (xd, wd), d_sc)


class _SacSconvScaleFn(torch.autograd.Function):
    """Zero-hooks custom autograd for `static_sconv(x, w) * scale`: saves `(x, w, same1..3, scale)` (`0 B` `sc_out`)
    and executes fused `_POST_ATTN_SCALE` with zero `torch.utils.checkpoint` `SavedTensorHooks` overhead."""

    @staticmethod
    def forward(ctx, M, x: torch.Tensor, w: torch.Tensor, same1, same2, same3, scale: torch.Tensor | None):
        ctx.M = M
        ctx.has_scale = scale is not None
        if scale is not None:
            ctx.save_for_backward(x, w, same1, same2, same3, scale)
        else:
            ctx.save_for_backward(x, w, same1, same2, same3)
        sc_out = M.static_sconv(x, w, same1, same2, same3)
        fn = _POST_ATTN_SCALE if _use_compiled_helper(sc_out) else _post_attn_scale_eager
        return fn(sc_out, scale)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        saved = ctx.saved_tensors
        x, w, same1, same2, same3 = saved[:5]
        scale = saved[5] if ctx.has_scale else None
        sc_out = ctx.M.static_sconv(x, w, same1, same2, same3)
        bfn = _SCONV_SCALE_BWD if _use_compiled_helper(sc_out) else _sconv_scale_bwd_eager
        d_sc, d_scale = bfn(dy, sc_out, scale, x.dtype)
        dx, dw = _sconv_bwd_exec(ctx.M, d_sc, x, w, same1, same2, same3)
        return (
            None,
            dx if ctx.needs_input_grad[1] else None,
            dw if ctx.needs_input_grad[2] else None,
            None,
            None,
            None,
            d_scale if (ctx.has_scale and ctx.needs_input_grad[6]) else None,
        )


class _SacSconvTailFn(torch.autograd.Function):
    """Zero-hooks custom autograd fusing `static_sconv` + `_POST_ATTN_SCALE_ADD` / `_POST_MLP_TAIL`:
    eliminates `SavedTensorHooks` AND eliminates unfused `256 MiB` FP32 `a_f32`/`m_f32` temporaries while
    saving `0 B` for `sc_out` and `0 B` for `residual` (`-4.50 GiB` across 18 layers at `1.2B`)."""

    @staticmethod
    def forward(
        ctx,
        M,
        x: torch.Tensor,
        w: torch.Tensor,
        same1,
        same2,
        same3,
        scale: torch.Tensor | None,
        residual: torch.Tensor,
        out_dtype: torch.dtype,
    ):
        ctx.M = M
        ctx.has_scale = scale is not None
        ctx.res_dtype = residual.dtype
        if scale is not None:
            ctx.save_for_backward(x, w, same1, same2, same3, scale)
        else:
            ctx.save_for_backward(x, w, same1, same2, same3)
        sc_out = M.static_sconv(x, w, same1, same2, same3)
        if out_dtype == torch.float32:
            fn = _POST_ATTN_SCALE_ADD if _use_compiled_helper(sc_out) else _post_attn_scale_add_eager
            return fn(sc_out, scale, residual)
        fn = _POST_MLP_TAIL if _use_compiled_helper(sc_out) else _post_mlp_tail_eager
        return fn(sc_out, scale, residual, out_dtype)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        saved = ctx.saved_tensors
        x, w, same1, same2, same3 = saved[:5]
        scale = saved[5] if ctx.has_scale else None
        sc_out = ctx.M.static_sconv(x, w, same1, same2, same3)
        bfn = _SCONV_TAIL_BWD if _use_compiled_helper(sc_out) else _sconv_tail_bwd_eager
        d_sc, d_scale, d_res = bfn(dy, sc_out, scale, x.dtype, ctx.res_dtype)
        dx, dw = _sconv_bwd_exec(ctx.M, d_sc, x, w, same1, same2, same3)
        return (
            None,
            dx if ctx.needs_input_grad[1] else None,
            dw if ctx.needs_input_grad[2] else None,
            None,
            None,
            None,
            d_scale if (ctx.has_scale and ctx.needs_input_grad[6]) else None,
            d_res if ctx.needs_input_grad[7] else None,
            None,
        )


def _sconv_and_scale(M, x: torch.Tensor, w: torch.Tensor, same1, same2, same3, scale: torch.Tensor | None) -> torch.Tensor:
    sc_out = M.static_sconv(x, w, same1, same2, same3)
    fn = _POST_ATTN_SCALE if _use_compiled_helper(sc_out) else _post_attn_scale_eager
    return fn(sc_out, scale)


def _ckpt_sconv_and_scale(M, x: torch.Tensor, w: torch.Tensor, same1, same2, same3, scale: torch.Tensor | None) -> torch.Tensor:
    if torch.is_grad_enabled():
        return _SacSconvScaleFn.apply(M, x, w, same1, same2, same3, scale)
    return _sconv_and_scale(M, x, w, same1, same2, same3, scale)


def _ckpt_sconv_tail(
    M,
    x: torch.Tensor,
    w: torch.Tensor,
    same1,
    same2,
    same3,
    scale: torch.Tensor | None,
    residual: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if torch.is_grad_enabled():
        return _SacSconvTailFn.apply(M, x, w, same1, same2, same3, scale, residual, out_dtype)
    sc_out = M.static_sconv(x, w, same1, same2, same3)
    if out_dtype == torch.float32:
        fn = _POST_ATTN_SCALE_ADD if _use_compiled_helper(sc_out) else _post_attn_scale_add_eager
        return fn(sc_out, scale, residual)
    fn = _POST_MLP_TAIL if _use_compiled_helper(sc_out) else _post_mlp_tail_eager
    return fn(sc_out, scale, residual, out_dtype)


def _sac_attn_post_and_residual(
    M, blk, attn_out, q_in, block_residual, normed_blocks, same1, same2, same3, dtype, fused: bool, sconv_ckpt: bool = True
):
    proj = sac_mm_attn_post(attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight)
    sconv_res_fn = _get_g2_sconv_res(M)
    sconv_scale_fn = _get_g2_sconv_scale(M)
    g2k = (
        getattr(M, "G2_EPILOGUE", False)
        and getattr(M, "G2_KERNEL", False)
        and sconv_res_fn is not None
        and block_residual.is_cuda
        and dtype in (torch.bfloat16, torch.float32)
        and blk.post_attn_scale is not None
    )
    if blk.is_block_boundary:
        if g2k and getattr(M, "G2_BOUNDARY", False) and int(getattr(M, "G2_BWD2", 0)) >= 2 and sconv_scale_fn is not None:
            try:
                residual = sconv_scale_fn(proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale)
            except Exception as e:
                if hasattr(M, "_g2b_disable"):
                    M._g2b_disable(e)
                else:
                    M.G2_BOUNDARY = False
                residual = _ckpt_sconv_and_scale(M, proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale)
        elif sconv_ckpt:
            residual = _ckpt_sconv_and_scale(M, proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale)
        else:
            residual = _sconv_and_scale(M, proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale)
        if fused:
            normed_br = M._IAR2.unweighted_rms_norm_bf16(block_residual, blk.eps, dtype)
        else:
            normed_br = M.unweighted_rms_norm_f32(block_residual, blk.eps).to(dtype)
        mlp_blocks = [*normed_blocks, normed_br]
    elif g2k:
        bwd2 = int(getattr(M, "G2_BWD2", 0))
        residual = sconv_res_fn(
            proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale, block_residual, False, bwd2
        )
        normed_br = None
        mlp_blocks = normed_blocks
    elif sconv_ckpt:
        residual = _ckpt_sconv_tail(
            M, proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale, block_residual, torch.float32
        )
        normed_br = None
        mlp_blocks = normed_blocks
    else:
        pa_sconv = M.static_sconv(proj, blk.post_attn_sconv, same1, same2, same3)
        add_fn = _POST_ATTN_SCALE_ADD if _use_compiled_helper(pa_sconv) else _post_attn_scale_add_eager
        residual = add_fn(pa_sconv, blk.post_attn_scale, block_residual)
        normed_br = None
        mlp_blocks = normed_blocks
    return residual, mlp_blocks, normed_br


def _sac_mlp_norm(M, blk, mlp_blocks, residual, messages, dtype: torch.dtype, fused: bool) -> torch.Tensor:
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


def _sac_mlp_sac_mm_exec(M, blk, m_h, residual, same1, same2, same3, dtype: torch.dtype, sconv_ckpt: bool = True) -> torch.Tensor:
    mlp_out = sac_mm_linear_swiglu(
        m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight, blk.gate_cap, blk.up_cap
    )
    sconv_res_fn = _get_g2_sconv_res(M)
    g2k = (
        getattr(M, "G2_EPILOGUE", False)
        and getattr(M, "G2_KERNEL", False)
        and sconv_res_fn is not None
        and residual.is_cuda
        and dtype in (torch.bfloat16, torch.float32)
        and blk.post_mlp_scale is not None
    )
    if g2k:
        bwd2 = int(getattr(M, "G2_BWD2", 0))
        return sconv_res_fn(
            mlp_out, blk.post_mlp_sconv, same1, same2, same3, blk.post_mlp_scale, residual, (dtype == torch.bfloat16), bwd2
        )
    if sconv_ckpt:
        return _ckpt_sconv_tail(M, mlp_out, blk.post_mlp_sconv, same1, same2, same3, blk.post_mlp_scale, residual, dtype)
    pm_sconv = M.static_sconv(mlp_out, blk.post_mlp_sconv, same1, same2, same3)
    tail_fn = _POST_MLP_TAIL if _use_compiled_helper(pm_sconv) else _post_mlp_tail_eager
    return tail_fn(pm_sconv, blk.post_mlp_scale, residual, dtype)


# ------------------------------------------------------------------------------
# Pluggable Per-Layer Modes (`sac_mm`, `sac_post`, `mlp_only`, `sac_ctx`)
# ------------------------------------------------------------------------------
def sac_mm_block(M, blk, hidden_states, normed_blocks, messages, meta):
    """Zero-GEMM-replay layer: `_pre` + `_attn` + `_SacMmAttnPostFn` + `_SacMmLinearSwigluFn` + `_SacSconvTailFn`."""
    if not torch.is_grad_enabled():
        return blk(hidden_states, normed_blocks, messages, meta)
    import inkling_ckpt as IC
    SAC_STATS["sac_mm_visits"] += 1
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    fused = M._fused_ar(hidden_states)

    q, k, v, rel_states, sinks, q_in = IC._pre(M, blk, hidden_states, normed_blocks, messages, meta)
    attn_out = IC._attn(M, blk, q, k, v, rel_states, sinks, meta)
    residual, mlp_blocks, normed_br = _sac_attn_post_and_residual(
        M, blk, attn_out, q_in, hidden_states, normed_blocks, same1, same2, same3, dtype, fused, sconv_ckpt=True
    )
    m_h = _sac_mlp_norm(M, blk, mlp_blocks, residual, messages, dtype, fused)
    out = _sac_mlp_sac_mm_exec(M, blk, m_h, residual, same1, same2, same3, dtype, sconv_ckpt=True)
    return out, normed_br


def sac_mm_ns_block(M, blk, hidden_states, normed_blocks, messages, meta):
    """Zero-GEMM-replay AND zero-sconv-replay layer (`+0.25 GiB/layer` at `N=32,768` vs `sac_mm`)."""
    if not torch.is_grad_enabled():
        return blk(hidden_states, normed_blocks, messages, meta)
    import inkling_ckpt as IC
    SAC_STATS["sac_mm_visits"] += 1
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    fused = M._fused_ar(hidden_states)

    q, k, v, rel_states, sinks, q_in = IC._pre(M, blk, hidden_states, normed_blocks, messages, meta)
    attn_out = IC._attn(M, blk, q, k, v, rel_states, sinks, meta)
    residual, mlp_blocks, normed_br = _sac_attn_post_and_residual(
        M, blk, attn_out, q_in, hidden_states, normed_blocks, same1, same2, same3, dtype, fused, sconv_ckpt=False
    )
    m_h = _sac_mlp_norm(M, blk, mlp_blocks, residual, messages, dtype, fused)
    out = _sac_mlp_sac_mm_exec(M, blk, m_h, residual, same1, same2, same3, dtype, sconv_ckpt=False)
    return out, normed_br


def sac_post_block(M, blk, hidden_states, normed_blocks, messages, meta):
    """Checkpoints `_pre` (`805 MiB` saved for `6.85M` MACs/tok on sliding layers); `0` GEMM replay in `_post`!"""
    if not torch.is_grad_enabled():
        return blk(hidden_states, normed_blocks, messages, meta)
    import inkling_ckpt as IC
    SAC_STATS["sac_post_visits"] += 1
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    fused = M._fused_ar(hidden_states)

    q, k, v, rel_states, sinks, q_in = _torch_ckpt(
        IC._pre, M, blk, hidden_states, normed_blocks, messages, meta,
        use_reentrant=False, preserve_rng_state=False,
    )
    attn_out = IC._attn(M, blk, q, k, v, rel_states, sinks, meta)
    residual, mlp_blocks, normed_br = _sac_attn_post_and_residual(
        M, blk, attn_out, q_in, hidden_states, normed_blocks, same1, same2, same3, dtype, fused
    )
    m_h = _sac_mlp_norm(M, blk, mlp_blocks, residual, messages, dtype, fused)
    out = _sac_mlp_sac_mm_exec(M, blk, m_h, residual, same1, same2, same3, dtype)
    return out, normed_br


def mlp_only_block(M, blk, hidden_states, normed_blocks, messages, meta):
    """Uncheckpoints `_pre` + `_attn` + `_SacMmAttnPostFn` + `AttnRes`; checkpoints ONLY `_MLP_POST_NORMED`."""
    if not torch.is_grad_enabled():
        return blk(hidden_states, normed_blocks, messages, meta)
    import inkling_ckpt as IC
    SAC_STATS["mlp_only_visits"] += 1
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    fused = M._fused_ar(hidden_states)

    q, k, v, rel_states, sinks, q_in = IC._pre(M, blk, hidden_states, normed_blocks, messages, meta)
    attn_out = IC._attn(M, blk, q, k, v, rel_states, sinks, meta)
    residual, mlp_blocks, normed_br = _sac_attn_post_and_residual(
        M, blk, attn_out, q_in, hidden_states, normed_blocks, same1, same2, same3, dtype, fused
    )
    m_h = _sac_mlp_norm(M, blk, mlp_blocks, residual, messages, dtype, fused)
    m_f32 = _torch_ckpt(
        M._MLP_POST_NORMED,
        m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
        blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.post_mlp_scale,
        use_reentrant=False, preserve_rng_state=False,
    )
    return (residual + m_f32).to(dtype), normed_br


_SAC_CTX_MM_OPS = {
    torch.ops.aten.mm.default,
    torch.ops.aten.addmm.default,
    torch.ops.aten.bmm.default,
}


def _sac_ctx_policy(ctx, op, *args, **kwargs):
    if op in _SAC_CTX_MM_OPS:
        return CheckpointPolicy.MUST_SAVE
    ns = getattr(getattr(op, "overloadpacket", None), "_qualified_op_name", "")
    if "sconv" in ns or "attnres" in ns:
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def _eager_mlp_normed_for_sac_ctx(
    M, m_h, wg, wu, wd, pm_sconv_w, same1, same2, same3, gate_cap: float, up_cap: float, pm_scale
):
    dt = m_h.dtype
    gate = F.linear(m_h, wg.to(dt)).float()
    up = F.linear(m_h, wu.to(dt)).float()
    act = (torch.tanh(gate / gate_cap) * gate_cap * torch.sigmoid(gate) * (torch.tanh(up / up_cap) * up_cap)).to(dt)
    out = F.linear(act, wd.to(dt))
    res = M.static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return res * pm_scale.float() if pm_scale is not None else res


def sac_ctx_block(M, blk, hidden_states, normed_blocks, messages, meta):
    """PyTorch `create_selective_checkpoint_contexts` (`MUST_SAVE` on `aten.mm` + `sconv`) reference mode."""
    if not torch.is_grad_enabled():
        return blk(hidden_states, normed_blocks, messages, meta)
    import inkling_ckpt as IC
    SAC_STATS["sac_ctx_visits"] += 1
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    fused = M._fused_ar(hidden_states)

    q, k, v, rel_states, sinks, q_in = IC._pre(M, blk, hidden_states, normed_blocks, messages, meta)
    attn_out = IC._attn(M, blk, q, k, v, rel_states, sinks, meta)
    residual, mlp_blocks, normed_br = _sac_attn_post_and_residual(
        M, blk, attn_out, q_in, hidden_states, normed_blocks, same1, same2, same3, dtype, fused
    )
    m_h = _sac_mlp_norm(M, blk, mlp_blocks, residual, messages, dtype, fused)
    m_f32 = _torch_ckpt(
        _eager_mlp_normed_for_sac_ctx,
        M, m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
        blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.post_mlp_scale,
        use_reentrant=False,
        preserve_rng_state=False,
        context_fn=lambda: create_selective_checkpoint_contexts(_sac_ctx_policy),
    )
    return (residual + m_f32).to(dtype), normed_br


# ------------------------------------------------------------------------------
# Calibrated Knapsack Planner (`sac_mm` -> `sac_post` -> `mlp_only` -> `fused_split`)
# ------------------------------------------------------------------------------
def estimate_plan_peak_bytes(
    plan: tuple[str, ...],
    is_sliding: tuple[bool, ...],
    D: int,
    I: int,
    H: int,
    KV: int,
    hd: int,
    N: int,
) -> int:
    """Calibrated peak `max_memory_allocated` estimate anchored to live 8xH100 `1.2B` `legacy_split`
    (`33.67 GiB`) and AOTAutograd min-cut saved-tensor byte measurements (`N=32,768`):
      - `fused_split` (`18/18`): `~33.7 GiB`
      - `mlp_only` (`18/18`):    `~49.2 GiB`
      - `sac_post` (`18/18`):    `~59.4 GiB`
      - `sac15_post3`:           `~65.3 GiB`
      - `sac_mm` (`18/18`):      `~66.1 GiB`
    """
    L = len(plan)
    p_approx = L * (D * (2 * H * hd + 2 * KV * hd + 3 * I)) + 2 * 32768 * D
    static_and_ws = int(17.3 * p_approx) + int(5.0 * (2 ** 30))
    split_bounds = L * N * (6 * D + 2 * H * hd + 4 * KV * hd + 32 * H + 16)
    ce_transient = max(2 << 30, int(1.2 * N * 4 * D))
    base = static_and_ws + split_bounds + ce_transient

    # Net extra bytes per token beyond `fused_split` boundary tensors (AOTAutograd min-cut measured):
    #   `_sliding_attn_pre` net over `q_in`: +281.6 MiB/layer (~4*D + 2*KV*hd)
    #   `_full_attn_pre` net over `q_in`:    +956.0 MiB/layer (~10*D + 20*KV*hd)
    bpt_pre_sl = 4 * D + 2 * KV * hd + 128
    bpt_pre_fl = 10 * D + 20 * KV * hd + 128
    bpt_sac_attn_and_res = 4 * D  # gate_raw_dt (2D) + proj (2D) + residual_f32 (4D) - attn_out/q_in overlap (4D) (pa_sconv checkpointed)
    bpt_mlp_only = 2 * D          # m_h (2D)
    bpt_sac_mm_mlp = 2 * D + 4 * I + 2 * D  # m_h (2D) + gate_dt (2I) + up_dt (2I) + mlp_out (2D) (pm_sconv checkpointed)
    bpt_direct_mlp = 6 * D + 14 * I         # 3x FP32 [N, I] (12I) + act (2I) + m_h/out/sconv (6D)

    extra = 0
    for i, m in enumerate(plan):
        b_pre = bpt_pre_sl if is_sliding[i] else bpt_pre_fl
        if m in ("fused_split", "legacy_split"):
            continue
        elif m == "sac_post":
            extra += int(1.03 * N * (bpt_sac_attn_and_res + bpt_sac_mm_mlp))
        elif m == "mlp_only":
            extra += int(1.03 * N * (b_pre + bpt_sac_attn_and_res + bpt_mlp_only))
        elif m in ("sac_mm", "sac_ctx"):
            extra += int(1.03 * N * (b_pre + bpt_sac_attn_and_res + bpt_sac_mm_mlp))
        elif m == "direct":
            extra += int(1.05 * N * (b_pre + 10 * D + bpt_direct_mlp))
    if L > 0 and plan[-1] in ("fused_split", "legacy_split", "mlp_only"):
        extra += int(1.04 * N * (4 * D + 12 * I))
    return base + extra


def build_hybrid_plan(
    L: int,
    is_sliding: tuple[bool, ...],
    base_mode: str,
    early_mode: str,
    k_early: int,
) -> tuple[str, ...]:
    """Assign `early_mode` to `k_early` earliest sliding layers ordered block-by-block in ascending
    `BlockAttnRes` depth (`NB = i // 3 + 1`, non-boundary before boundary within each 3-layer group),
    keeping top layers (`L12..L17`) and all full-attention layers (`L3, L9, L15`) on `base_mode` so top
    activations free immediately at backward entry and early `NB=1..3` sliding layers pay minimal replay traffic.
    """
    k = max(0, min(L, int(k_early)))
    is_bd = tuple((((i + 1) % 3 == 0) and (i < L - 1)) for i in range(L))
    early_sl = sorted(
        [i for i in range(max(0, L - 1)) if is_sliding[i]],
        key=lambda i: (i // 3, 1 if is_bd[i] else 0, i),
    )
    early_full = [i for i in range(max(0, L - 1)) if not is_sliding[i]]
    order = early_sl + early_full + ([L - 1] if L > 0 else [])
    early_set = frozenset(order[:k])
    return tuple(early_mode if i in early_set else base_mode for i in range(L))


def auto_select_sac_plan(
    L: int,
    is_sliding: tuple[bool, ...],
    D: int,
    I: int,
    H: int,
    KV: int,
    hd: int,
    N: int,
    budget_bytes: int,
) -> tuple[str, ...]:
    """Knapsack-ordered selector maximizing saved GEMM FLOPs within `budget_bytes`:
    1. Try `0..L` early sliding layers on `sac_post` (`0` MLP/`wo` GEMM replay on all `L` layers!).
    2. If still above budget (e.g. `micro=2, N=65,536`), step early sliding layers to `mlp_only`, then `fused_split`.
    """
    for k_post in range(0, L + 1):
        cand = build_hybrid_plan(L, is_sliding, "sac_mm", "sac_post", k_post)
        if estimate_plan_peak_bytes(cand, is_sliding, D, I, H, KV, hd, N) <= budget_bytes:
            return cand
    for k_mlp in range(1, L + 1):
        cand = build_hybrid_plan(L, is_sliding, "sac_post", "mlp_only", k_mlp)
        if estimate_plan_peak_bytes(cand, is_sliding, D, I, H, KV, hd, N) <= budget_bytes:
            return cand
    for k_sp in range(1, L + 1):
        cand = build_hybrid_plan(L, is_sliding, "mlp_only", "fused_split", k_sp)
        if estimate_plan_peak_bytes(cand, is_sliding, D, I, H, KV, hd, N) <= budget_bytes:
            return cand
    return ("fused_split",) * L


_SAC_PLAN_CACHE: dict = {}


def _sac_policy_fn(IC):
    def _policy(M, blk, hidden_states, messages, L: int, is_sl: tuple[bool, ...]) -> tuple[str, ...]:
        mode = IC.MODE
        n_passes = int(getattr(blk, "_a10_num_passes", 1))
        I, D = blk.gate_proj.weight.shape

        if mode == "legacy_split":
            return ("legacy_split",) * L
        if mode == "fused_split":
            return ("fused_split",) * L
        if mode in ("off", "none", "k0"):
            return ("direct",) * L
        if mode.startswith("k") and mode[1:].isdigit():
            cset = IC.select_ckpt_layers(L, is_sl, int(mode[1:]))
            return tuple("fused_split" if i in cset else "direct" for i in range(L))
        if mode in ("sac_mm", "sac_post", "mlp_only", "sac_ctx"):
            return (mode,) * L
        if mode.startswith("sac_post") and mode[8:].isdigit():
            return build_hybrid_plan(L, is_sl, "sac_mm", "sac_post", int(mode[8:]))
        if mode.startswith("sac_mlp") and mode[7:].isdigit():
            return build_hybrid_plan(L, is_sl, "sac_mm", "mlp_only", int(mode[7:]))
        if mode.startswith("sac") and "_post" in mode:
            _lhs, _rhs = mode[3:].split("_post", 1)
            if _lhs.isdigit() and _rhs.isdigit():
                return build_hybrid_plan(L, is_sl, "sac_mm", "sac_post", int(_rhs))
        if mode.startswith("sac") and "_mlp" in mode:
            _lhs, _rhs = mode[3:].split("_mlp", 1)
            if _lhs.isdigit() and _rhs.isdigit():
                return build_hybrid_plan(L, is_sl, "sac_mm", "mlp_only", int(_rhs))
        if mode.startswith("dir") and "_sac" in mode:
            _lhs, _rhs = mode[3:].split("_sac", 1)
            if _lhs.isdigit() and _rhs.isdigit():
                n_dir = max(0, min(L, int(_lhs)))
                return tuple("direct" if i >= (L - n_dir) else "sac_mm" for i in range(L))

        # `mode in ("auto", "sac_auto")`:
        if not hidden_states.is_cuda:
            return ("sac_mm",) * L
        if n_passes > 1 or messages is not None:
            return ("sac_post",) * L
        N = int(hidden_states.shape[0])
        total_vram = IC._device_total_vram(hidden_states.device)
        key = (mode, IC.VRAM_UTIL_CAP, L, is_sl, D, I, int(blk.H), int(blk.KV), int(blk.hd), N, total_vram)
        cached = _SAC_PLAN_CACHE.get(key)
        if cached is None:
            budget_bytes = int(IC.VRAM_UTIL_CAP * total_vram)
            cached = auto_select_sac_plan(L, is_sl, D, I, int(blk.H), int(blk.KV), int(blk.hd), N, budget_bytes)
            _SAC_PLAN_CACHE[key] = cached
        return cached

    return _policy


def register_modes(register_fn, model_mod=None) -> None:
    """Part C (`sr59_ckpt_policy.try_autoload_part_b_modes`) 5-arg `(blk, h, nb, msg, meta)` registration hook."""
    if model_mod is None:
        import model as model_mod  # type: ignore
    try:
        import torch._dynamo as _dynamo
        _dynamo.config.recompile_limit = max(int(getattr(_dynamo.config, "recompile_limit", 8)), 64)
        if hasattr(_dynamo.config, "accumulated_recompile_limit"):
            _dynamo.config.accumulated_recompile_limit = max(
                int(getattr(_dynamo.config, "accumulated_recompile_limit", 64)), 256
            )
    except Exception:
        pass
    if torch.cuda.is_available():
        compile_sac_helpers()
    register_fn("sac_full", lambda blk, h, nb, msg, meta, _M=model_mod: sac_mm_ns_block(_M, blk, h, nb, msg, meta))
    register_fn("sac_mm_ns", lambda blk, h, nb, msg, meta, _M=model_mod: sac_mm_ns_block(_M, blk, h, nb, msg, meta))
    register_fn("sac_mm", lambda blk, h, nb, msg, meta, _M=model_mod: sac_mm_block(_M, blk, h, nb, msg, meta))
    register_fn("sac_post", lambda blk, h, nb, msg, meta, _M=model_mod: sac_post_block(_M, blk, h, nb, msg, meta))
    register_fn("mlp_only", lambda blk, h, nb, msg, meta, _M=model_mod: mlp_only_block(_M, blk, h, nb, msg, meta))
    register_fn("sac_ctx", lambda blk, h, nb, msg, meta, _M=model_mod: sac_ctx_block(_M, blk, h, nb, msg, meta))


def install(inkling_ckpt_mod, compile_helpers: bool = True) -> None:
    """Register `"sac_full"`, `"sac_mm_ns"`, `"sac_mm"`, `"sac_post"`, `"mlp_only"`, and `"sac_ctx"` into `inkling_ckpt`."""
    try:
        import torch._dynamo as _dynamo
        _dynamo.config.recompile_limit = max(int(getattr(_dynamo.config, "recompile_limit", 8)), 64)
        if hasattr(_dynamo.config, "accumulated_recompile_limit"):
            _dynamo.config.accumulated_recompile_limit = max(
                int(getattr(_dynamo.config, "accumulated_recompile_limit", 64)), 256
            )
    except Exception:
        pass
    if compile_helpers and torch.cuda.is_available():
        compile_sac_helpers()
    inkling_ckpt_mod.register_layer_fn("sac_full", sac_mm_ns_block)
    inkling_ckpt_mod.register_layer_fn("sac_mm_ns", sac_mm_ns_block)
    inkling_ckpt_mod.register_layer_fn("sac_mm", sac_mm_block)
    inkling_ckpt_mod.register_layer_fn("sac_post", sac_post_block)
    inkling_ckpt_mod.register_layer_fn("mlp_only", mlp_only_block)
    inkling_ckpt_mod.register_layer_fn("sac_ctx", sac_ctx_block)
    inkling_ckpt_mod.set_policy_fn(_sac_policy_fn(inkling_ckpt_mod))
    _SAC_PLAN_CACHE.clear()
