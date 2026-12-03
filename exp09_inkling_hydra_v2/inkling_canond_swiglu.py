"""Exact zero-extra-VRAM fused Canon-D + Softcap-SwiGLU + down_proj custom op for Inkling 2 Mini.

Drops intermediate `[N, I]` tensors (`gate_conv`, `up_conv`, `act`) from the autograd graph by
recomputing the 4-tap `<eos>`-isolated unit-anchor short-conv + softcap-SwiGLU on-the-fly in
backward, saving `3 * N * I * 2 B` (~1.11 GB/layer -> ~20 GB on 18L, ~26.6 GB on 24L at
`N=65,536, I=2,816`) so 1-pass Inkling runs uncheckpointed (`checkpoint_loop=False`) on H100.
"""
import torch
import torch.nn.functional as F

import inkling_static_sconv as ISS


def _swiglu_act_f32(gc: torch.Tensor, uc: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    g = gc.float()
    u = uc.float()
    sg = gate_cap * torch.tanh(g / gate_cap)
    su = up_cap * torch.tanh(u / up_cap)
    return sg * torch.sigmoid(g) * su


def _swiglu_bwd_f32(
    d_act: torch.Tensor, gc: torch.Tensor, uc: torch.Tensor, gate_cap: float, up_cap: float
) -> tuple[torch.Tensor, torch.Tensor]:
    g = gc.float()
    u = uc.float()
    da = d_act.float()
    tg = torch.tanh(g / gate_cap)
    tu = torch.tanh(u / up_cap)
    sg = gate_cap * tg
    su = up_cap * tu
    sig = torch.sigmoid(g)
    dsg_dg = 1.0 - tg * tg
    dsu_du = 1.0 - tu * tu
    d_gc = da * su * (dsg_dg * sig + sg * sig * (1.0 - sig))
    d_uc = da * (sg * sig) * dsu_du
    return d_gc, d_uc


if not hasattr(getattr(torch.ops, "sr63", None), "canond_swiglu_down"):
    @torch.library.custom_op("sr63::canond_swiglu_down", mutates_args=())
    def _canond_swiglu_down_fwd_op(
        gate_raw: torch.Tensor,
        up_raw: torch.Tensor,
        wd: torch.Tensor,
        w_g: torch.Tensor,
        w_u: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        gate_cap: float,
        up_cap: float,
        use_canon: bool,
    ) -> torch.Tensor:
        if gate_raw.shape[0] == 0:
            return torch.empty((0, wd.shape[0]), dtype=gate_raw.dtype, device=gate_raw.device)
        if use_canon:
            gc = ISS.static_sconv_fwd_op(gate_raw, w_g, same1, same2, same3, 1.0)
            uc = ISS.static_sconv_fwd_op(up_raw, w_u, same1, same2, same3, 1.0)
        else:
            gc = gate_raw
            uc = up_raw
        act = _swiglu_act_f32(gc, uc, gate_cap, up_cap).to(gate_raw.dtype)
        return F.linear(act, wd.to(gate_raw.dtype)).contiguous()

    @_canond_swiglu_down_fwd_op.register_fake
    def _(gate_raw, up_raw, wd, w_g, w_u, same1, same2, same3, gate_cap, up_cap, use_canon):
        return torch.empty((gate_raw.shape[0], wd.shape[0]), dtype=gate_raw.dtype, device=gate_raw.device)

    @torch.library.custom_op("sr63::canond_swiglu_down_bwd", mutates_args=())
    def _canond_swiglu_down_bwd_op(
        dout: torch.Tensor,
        gate_raw: torch.Tensor,
        up_raw: torch.Tensor,
        wd: torch.Tensor,
        w_g: torch.Tensor,
        w_u: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        gate_cap: float,
        up_cap: float,
        use_canon: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if gate_raw.shape[0] == 0:
            return (
                torch.zeros(gate_raw.shape, dtype=gate_raw.dtype, device=gate_raw.device),
                torch.zeros(up_raw.shape, dtype=up_raw.dtype, device=up_raw.device),
                torch.zeros(wd.shape, dtype=wd.dtype, device=wd.device),
                torch.zeros(w_g.shape, dtype=w_g.dtype, device=w_g.device),
                torch.zeros(w_u.shape, dtype=w_u.dtype, device=w_u.device),
            )
        dt = gate_raw.dtype
        do = dout.to(dt)
        if use_canon:
            gc = ISS.static_sconv_fwd_op(gate_raw, w_g, same1, same2, same3, 1.0)
            uc = ISS.static_sconv_fwd_op(up_raw, w_u, same1, same2, same3, 1.0)
        else:
            gc = gate_raw
            uc = up_raw
        act = _swiglu_act_f32(gc, uc, gate_cap, up_cap).to(dt)
        d_wd = torch.mm(do.t(), act).to(wd.dtype).contiguous()
        d_act = torch.mm(do, wd.to(dt))
        d_gc, d_uc = _swiglu_bwd_f32(d_act, gc, uc, gate_cap, up_cap)
        if use_canon:
            d_gate_raw, d_w_g = ISS.static_sconv_bwd_op(d_gc.to(dt), gate_raw, w_g, same1, same2, same3, 1.0)
            d_up_raw, d_w_u = ISS.static_sconv_bwd_op(d_uc.to(dt), up_raw, w_u, same1, same2, same3, 1.0)
        else:
            d_gate_raw = d_gc.to(dt).contiguous()
            d_up_raw = d_uc.to(dt).contiguous()
            d_w_g = torch.zeros(w_g.shape, dtype=w_g.dtype, device=w_g.device)
            d_w_u = torch.zeros(w_u.shape, dtype=w_u.dtype, device=w_u.device)
        return d_gate_raw, d_up_raw, d_wd, d_w_g, d_w_u

    @_canond_swiglu_down_bwd_op.register_fake
    def _(dout, gate_raw, up_raw, wd, w_g, w_u, same1, same2, same3, gate_cap, up_cap, use_canon):
        return (
            torch.empty(gate_raw.shape, dtype=gate_raw.dtype, device=gate_raw.device),
            torch.empty(up_raw.shape, dtype=up_raw.dtype, device=up_raw.device),
            torch.empty(wd.shape, dtype=wd.dtype, device=wd.device),
            torch.empty(w_g.shape, dtype=w_g.dtype, device=w_g.device),
            torch.empty(w_u.shape, dtype=w_u.dtype, device=w_u.device),
        )

    def _setup_ctx(ctx, inputs, output):
        gate_raw, up_raw, wd, w_g, w_u, same1, same2, same3, gate_cap, up_cap, use_canon = inputs
        ctx.save_for_backward(gate_raw, up_raw, wd, w_g, w_u, same1, same2, same3)
        ctx.gate_cap = float(gate_cap)
        ctx.up_cap = float(up_cap)
        ctx.use_canon = bool(use_canon)

    def _backward(ctx, dout):
        gate_raw, up_raw, wd, w_g, w_u, same1, same2, same3 = ctx.saved_tensors
        d_gr, d_ur, d_wd, d_wg, d_wu = torch.ops.sr63.canond_swiglu_down_bwd(
            dout, gate_raw, up_raw, wd, w_g, w_u, same1, same2, same3,
            ctx.gate_cap, ctx.up_cap, ctx.use_canon,
        )
        if not ctx.use_canon:
            return d_gr, d_ur, d_wd, None, None, None, None, None, None, None, None
        return d_gr, d_ur, d_wd, d_wg, d_wu, None, None, None, None, None, None

    _canond_swiglu_down_fwd_op.register_autograd(_backward, setup_context=_setup_ctx)


def canond_swiglu_down(
    gate_raw: torch.Tensor,
    up_raw: torch.Tensor,
    wd: torch.Tensor,
    canon_d_gate_w: torch.Tensor,
    canon_d_up_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    use_canon = (canon_d_gate_w is not None) and (canon_d_up_w is not None)
    if not use_canon:
        dummy = gate_raw.new_empty((0,))
        return torch.ops.sr63.canond_swiglu_down(
            gate_raw, up_raw, wd, dummy, dummy, same1, same2, same3, float(gate_cap), float(up_cap), False
        )
    return torch.ops.sr63.canond_swiglu_down(
        gate_raw, up_raw, wd, canon_d_gate_w, canon_d_up_w, same1, same2, same3, float(gate_cap), float(up_cap), True
    )
