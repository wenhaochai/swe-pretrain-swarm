"""Fused Canon-D 4-tap causal depthwise conv + softcapped SwiGLU for Inkling 2 Mini.

Fuses:
  gate = unit_sconv_4tap(gate_raw, w_g, doc_start)
  up   = unit_sconv_4tap(up_raw,   w_u, doc_start)
  act  = (softcap(gate, gate_cap) * sigmoid(gate) * softcap(up, up_cap)).to(dtype)

Recomputes the 4-tap conv from saved `gu_raw` in backward so peak saved activation
memory is ZERO bytes above plain `gate_proj` + `up_proj` (`0.00 GiB` extra VRAM).
Registered via `torch.library.custom_op` for zero `torch.compile` graph breaks.
"""
from __future__ import annotations

import os
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


def _use_triton(t: torch.Tensor) -> bool:
    return _HAS_TRITON and (t.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")


def _softcap_f32(x: torch.Tensor, cap: float) -> torch.Tensor:
    return cap * torch.tanh(x / cap)


def canond_swiglu_packed_ref(
    gu_raw: torch.Tensor,
    gu_sconv_w: torch.Tensor,
    doc_start: torch.Tensor,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    squeeze_b = (gu_raw.ndim == 2)
    if squeeze_b:
        gu_raw = gu_raw.unsqueeze(0)
        doc_start = doc_start.unsqueeze(0)
    B, T, two_I = gu_raw.shape
    I = two_I // 2
    if B == 0 or T == 0:
        out = gu_raw.new_empty((B, T, I))
        return out.squeeze(0) if squeeze_b else out
    orig_dt = gu_raw.dtype
    w2d = gu_sconv_w.reshape(4, two_I).float()
    wg = w2d[:, :I]
    wu = w2d[:, I:]
    pos = torch.arange(T, device=gu_raw.device).unsqueeze(0)
    s1 = (pos - 1 >= doc_start).unsqueeze(-1)
    s2 = (pos - 2 >= doc_start).unsqueeze(-1)
    s3 = (pos - 3 >= doc_start).unsqueeze(-1)

    g0 = gu_raw[:, :, :I].float()
    u0 = gu_raw[:, :, I:].float()

    def _conv4(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        y = (1.0 + w[0]) * x
        if T > 1:
            p1 = torch.cat((x.new_zeros(B, 1, I), x[:, :-1]), dim=1)
            y = y + torch.where(s1, w[1] * p1, 0.0)
        if T > 2:
            p2 = torch.cat((x.new_zeros(B, 2, I), x[:, :-2]), dim=1)
            y = y + torch.where(s2, w[2] * p2, 0.0)
        if T > 3:
            p3 = torch.cat((x.new_zeros(B, 3, I), x[:, :-3]), dim=1)
            y = y + torch.where(s3, w[3] * p3, 0.0)
        return y

    gate = _conv4(g0, wg)
    up = _conv4(u0, wu)
    act = (_softcap_f32(gate, gate_cap) * torch.sigmoid(gate) * _softcap_f32(up, up_cap)).to(orig_dt)
    return act.squeeze(0) if squeeze_b else act


if _HAS_TRITON:
    @triton.jit
    def _packed_fwd_kernel(
        GU_ptr, WG_ptr, WU_ptr, DS_ptr, Out_ptr,
        stride_gu_b, stride_gu_t,
        stride_ds_b,
        stride_ob, stride_ot,
        T, I,
        gate_cap, inv_gate_cap, up_cap, inv_up_cap,
        BT: tl.constexpr, BD: tl.constexpr,
    ):
        pid_d = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_b = tl.program_id(2)

        offs_d = pid_d * BD + tl.arange(0, BD)
        mask_d = offs_d < I
        t0 = pid_t * BT
        offs_t = t0 + tl.arange(0, BT)
        mask_t = offs_t < T
        mask = mask_t[:, None] & mask_d[None, :]

        ds = tl.load(DS_ptr + pid_b * stride_ds_b + offs_t, mask=mask_t, other=T + 4).to(tl.int32)
        s1 = (offs_t - 1) >= ds
        s2 = (offs_t - 2) >= ds
        s3 = (offs_t - 3) >= ds

        wg0 = 1.0 + tl.load(WG_ptr + 0 * I + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        wg1 = tl.load(WG_ptr + 1 * I + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        wg2 = tl.load(WG_ptr + 2 * I + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        wg3 = tl.load(WG_ptr + 3 * I + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        wu0 = 1.0 + tl.load(WU_ptr + 0 * I + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        wu1 = tl.load(WU_ptr + 1 * I + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        wu2 = tl.load(WU_ptr + 2 * I + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        wu3 = tl.load(WU_ptr + 3 * I + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        base_g = GU_ptr + pid_b * stride_gu_b + offs_d[None, :]
        base_u = base_g + I

        t_m0 = offs_t
        t_m1 = offs_t - 1
        t_m2 = offs_t - 2
        t_m3 = offs_t - 3
        m0 = mask_t[:, None] & mask_d[None, :]
        m1 = (mask_t & (t_m1 >= 0) & s1)[:, None] & mask_d[None, :]
        m2 = (mask_t & (t_m2 >= 0) & s2)[:, None] & mask_d[None, :]
        m3 = (mask_t & (t_m3 >= 0) & s3)[:, None] & mask_d[None, :]

        g0 = tl.load(base_g + t_m0[:, None] * stride_gu_t, mask=m0, other=0.0).to(tl.float32)
        g1 = tl.load(base_g + t_m1[:, None] * stride_gu_t, mask=m1, other=0.0).to(tl.float32)
        g2 = tl.load(base_g + t_m2[:, None] * stride_gu_t, mask=m2, other=0.0).to(tl.float32)
        g3 = tl.load(base_g + t_m3[:, None] * stride_gu_t, mask=m3, other=0.0).to(tl.float32)
        gate = g0 * wg0[None, :] + g1 * wg1[None, :] + g2 * wg2[None, :] + g3 * wg3[None, :]

        u0 = tl.load(base_u + t_m0[:, None] * stride_gu_t, mask=m0, other=0.0).to(tl.float32)
        u1 = tl.load(base_u + t_m1[:, None] * stride_gu_t, mask=m1, other=0.0).to(tl.float32)
        u2 = tl.load(base_u + t_m2[:, None] * stride_gu_t, mask=m2, other=0.0).to(tl.float32)
        u3 = tl.load(base_u + t_m3[:, None] * stride_gu_t, mask=m3, other=0.0).to(tl.float32)
        up = u0 * wu0[None, :] + u1 * wu1[None, :] + u2 * wu2[None, :] + u3 * wu3[None, :]

        eg = tl.exp(-2.0 * tl.abs(gate * inv_gate_cap))
        th_g = tl.where(gate >= 0.0, 1.0, -1.0) * (1.0 - eg) / (1.0 + eg)
        sc_g = gate_cap * th_g
        sig_g = tl.sigmoid(gate)

        eu = tl.exp(-2.0 * tl.abs(up * inv_up_cap))
        th_u = tl.where(up >= 0.0, 1.0, -1.0) * (1.0 - eu) / (1.0 + eu)
        sc_u = up_cap * th_u

        act = sc_g * sig_g * sc_u
        tl.store(Out_ptr + pid_b * stride_ob + offs_t[:, None] * stride_ot + offs_d[None, :], act, mask=mask)

    @triton.jit
    def _eval_dgate_dup_block(
        base_g, base_u, base_do, DS_ptr, stride_ds_b, pid_b,
        offs_r, mask_d, stride_gu_t, stride_dot, T,
        wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3,
        gate_cap, inv_gate_cap, up_cap, inv_up_cap,
    ):
        valid_r = (offs_r >= 0) & (offs_r < T)
        ds_r = tl.load(DS_ptr + pid_b * stride_ds_b + offs_r, mask=valid_r, other=T + 8).to(tl.int32)
        sr1 = valid_r & ((offs_r - 1) >= ds_r) & ((offs_r - 1) >= 0)
        sr2 = valid_r & ((offs_r - 2) >= ds_r) & ((offs_r - 2) >= 0)
        sr3 = valid_r & ((offs_r - 3) >= ds_r) & ((offs_r - 3) >= 0)

        mr0 = valid_r[:, None] & mask_d[None, :]
        mr1 = sr1[:, None] & mask_d[None, :]
        mr2 = sr2[:, None] & mask_d[None, :]
        mr3 = sr3[:, None] & mask_d[None, :]

        gr0 = tl.load(base_g + offs_r[:, None] * stride_gu_t, mask=mr0, other=0.0).to(tl.float32)
        gr1 = tl.load(base_g + (offs_r - 1)[:, None] * stride_gu_t, mask=mr1, other=0.0).to(tl.float32)
        gr2 = tl.load(base_g + (offs_r - 2)[:, None] * stride_gu_t, mask=mr2, other=0.0).to(tl.float32)
        gr3 = tl.load(base_g + (offs_r - 3)[:, None] * stride_gu_t, mask=mr3, other=0.0).to(tl.float32)
        gate_r = gr0 * wg0[None, :] + gr1 * wg1[None, :] + gr2 * wg2[None, :] + gr3 * wg3[None, :]

        ur0 = tl.load(base_u + offs_r[:, None] * stride_gu_t, mask=mr0, other=0.0).to(tl.float32)
        ur1 = tl.load(base_u + (offs_r - 1)[:, None] * stride_gu_t, mask=mr1, other=0.0).to(tl.float32)
        ur2 = tl.load(base_u + (offs_r - 2)[:, None] * stride_gu_t, mask=mr2, other=0.0).to(tl.float32)
        ur3 = tl.load(base_u + (offs_r - 3)[:, None] * stride_gu_t, mask=mr3, other=0.0).to(tl.float32)
        up_r = ur0 * wu0[None, :] + ur1 * wu1[None, :] + ur2 * wu2[None, :] + ur3 * wu3[None, :]

        do_r = tl.load(base_do + offs_r[:, None] * stride_dot, mask=mr0, other=0.0).to(tl.float32)

        eg = tl.exp(-2.0 * tl.abs(gate_r * inv_gate_cap))
        th_g = tl.where(gate_r >= 0.0, 1.0, -1.0) * (1.0 - eg) / (1.0 + eg)
        sc_g = gate_cap * th_g
        dsc_g = 1.0 - th_g * th_g
        sig_g = tl.sigmoid(gate_r)
        dsilu_sc = sig_g * (dsc_g + sc_g * (1.0 - sig_g))

        eu = tl.exp(-2.0 * tl.abs(up_r * inv_up_cap))
        th_u = tl.where(up_r >= 0.0, 1.0, -1.0) * (1.0 - eu) / (1.0 + eu)
        sc_u = up_cap * th_u
        dsc_u = 1.0 - th_u * th_u

        dgate_r = tl.where(mr0, do_r * sc_u * dsilu_sc, 0.0)
        dup_r = tl.where(mr0, do_r * (sc_g * sig_g) * dsc_u, 0.0)
        return dgate_r, dup_r, gr0, gr1, gr2, gr3, ur0, ur1, ur2, ur3

    @triton.jit
    def _packed_bwd_kernel(
        DOut_ptr, GU_ptr, WG_ptr, WU_ptr, DS_ptr,
        DGU_ptr, DWG_part_ptr, DWU_part_ptr,
        stride_dob, stride_dot,
        stride_gu_b, stride_gu_t,
        stride_ds_b,
        stride_dgub, stride_dgut,
        stride_wp_tb, stride_wp_k,
        T, I,
        gate_cap, inv_gate_cap, up_cap, inv_up_cap,
        BT: tl.constexpr, BD: tl.constexpr, BH: tl.constexpr,
    ):
        pid_d = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_b = tl.program_id(2)
        n_tb = tl.num_programs(1)

        offs_d = pid_d * BD + tl.arange(0, BD)
        mask_d = offs_d < I
        t0 = pid_t * BT

        wg0 = 1.0 + tl.load(WG_ptr + 0 * I + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        wg1 = tl.load(WG_ptr + 1 * I + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        wg2 = tl.load(WG_ptr + 2 * I + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        wg3 = tl.load(WG_ptr + 3 * I + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        wu0 = 1.0 + tl.load(WU_ptr + 0 * I + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        wu1 = tl.load(WU_ptr + 1 * I + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        wu2 = tl.load(WU_ptr + 2 * I + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        wu3 = tl.load(WU_ptr + 3 * I + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        base_g = GU_ptr + pid_b * stride_gu_b + offs_d[None, :]
        base_u = base_g + I
        base_do = DOut_ptr + pid_b * stride_dob + offs_d[None, :]

        offs_t = t0 + tl.arange(0, BT)
        dgate_0, dup_0, gc0, gc1, gc2, gc3, uc0, uc1, uc2, uc3 = _eval_dgate_dup_block(
            base_g, base_u, base_do, DS_ptr, stride_ds_b, pid_b,
            offs_t, mask_d, stride_gu_t, stride_dot, T,
            wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3,
            gate_cap, inv_gate_cap, up_cap, inv_up_cap,
        )

        dwg0 = tl.sum(dgate_0 * gc0, axis=0)
        dwg1 = tl.sum(dgate_0 * gc1, axis=0)
        dwg2 = tl.sum(dgate_0 * gc2, axis=0)
        dwg3 = tl.sum(dgate_0 * gc3, axis=0)

        dwu0 = tl.sum(dup_0 * uc0, axis=0)
        dwu1 = tl.sum(dup_0 * uc1, axis=0)
        dwu2 = tl.sum(dup_0 * uc2, axis=0)
        dwu3 = tl.sum(dup_0 * uc3, axis=0)

        tb_idx = pid_b * n_tb + pid_t
        wp_off = tb_idx * stride_wp_tb + offs_d
        tl.store(DWG_part_ptr + wp_off + 0 * stride_wp_k, dwg0, mask=mask_d)
        tl.store(DWG_part_ptr + wp_off + 1 * stride_wp_k, dwg1, mask=mask_d)
        tl.store(DWG_part_ptr + wp_off + 2 * stride_wp_k, dwg2, mask=mask_d)
        tl.store(DWG_part_ptr + wp_off + 3 * stride_wp_k, dwg3, mask=mask_d)
        tl.store(DWU_part_ptr + wp_off + 0 * stride_wp_k, dwu0, mask=mask_d)
        tl.store(DWU_part_ptr + wp_off + 1 * stride_wp_k, dwu1, mask=mask_d)
        tl.store(DWU_part_ptr + wp_off + 2 * stride_wp_k, dwu2, mask=mask_d)
        tl.store(DWU_part_ptr + wp_off + 3 * stride_wp_k, dwu3, mask=mask_d)

        # Power-of-2 halo block (BH=16, only first 3 rows active) for cross-tile backward taps 1..3.
        h_idx = tl.arange(0, BH)
        offs_h = tl.where(h_idx < 3, t0 + BT + h_idx, T + 8)
        dgate_h, dup_h, _, _, _, _, _, _, _, _ = _eval_dgate_dup_block(
            base_g, base_u, base_do, DS_ptr, stride_ds_b, pid_b,
            offs_h, mask_d, stride_gu_t, stride_dot, T,
            wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3,
            gate_cap, inv_gate_cap, up_cap, inv_up_cap,
        )

        mask_t = offs_t < T
        mask_out = mask_t[:, None] & mask_d[None, :]
        i_row = tl.arange(0, BT)[:, None]
        j_col = tl.arange(0, BT)[None, :]
        jh_col = tl.arange(0, BH)[None, :]

        # Keep separate tl.zeros tensors per variable (never chain `a = b = tl.zeros(...)`).
        dgr = dgate_0 * wg0[None, :]
        dur = dup_0 * wu0[None, :]

        for lag in tl.static_range(1, 4):
            sel0 = (j_col == (i_row + lag)).to(tl.float32)
            selh = (jh_col == (i_row + lag - BT)).to(tl.float32)
            dg_shift = tl.dot(sel0, dgate_0, allow_tf32=False) + tl.dot(selh, dgate_h, allow_tf32=False)
            du_shift = tl.dot(sel0, dup_0, allow_tf32=False) + tl.dot(selh, dup_h, allow_tf32=False)
            t_pk = offs_t + lag
            ds_pk = tl.load(DS_ptr + pid_b * stride_ds_b + t_pk, mask=t_pk < T, other=T + 8).to(tl.int32)
            vk = (t_pk < T) & ((t_pk - lag) >= ds_pk)
            if lag == 1:
                dgr += tl.where(vk[:, None], dg_shift * wg1[None, :], 0.0)
                dur += tl.where(vk[:, None], du_shift * wu1[None, :], 0.0)
            elif lag == 2:
                dgr += tl.where(vk[:, None], dg_shift * wg2[None, :], 0.0)
                dur += tl.where(vk[:, None], du_shift * wu2[None, :], 0.0)
            else:
                dgr += tl.where(vk[:, None], dg_shift * wg3[None, :], 0.0)
                dur += tl.where(vk[:, None], du_shift * wu3[None, :], 0.0)

        base_dg = DGU_ptr + pid_b * stride_dgub + offs_t[:, None] * stride_dgut + offs_d[None, :]
        tl.store(base_dg, dgr, mask=mask_out)
        tl.store(base_dg + I, dur, mask=mask_out)

    _BT = 64
    _BD = 128
    _BH = 16

    def _packed_fwd_launch(
        gu_raw: torch.Tensor,
        gu_sconv_w: torch.Tensor,
        doc_start: torch.Tensor,
        gate_cap: float,
        up_cap: float,
    ) -> torch.Tensor:
        gu_c = gu_raw.contiguous()
        B, T, two_I = gu_c.shape
        I = two_I // 2
        w2d = gu_sconv_w.reshape(4, two_I)
        wg_c = w2d[:, :I].contiguous()
        wu_c = w2d[:, I:].contiguous()
        ds_c = doc_start.contiguous()
        out = torch.empty((B, T, I), device=gu_c.device, dtype=gu_c.dtype)
        grid = (triton.cdiv(I, _BD), triton.cdiv(T, _BT), B)
        _packed_fwd_kernel[grid](
            gu_c, wg_c, wu_c, ds_c, out,
            gu_c.stride(0), gu_c.stride(1),
            ds_c.stride(0),
            out.stride(0), out.stride(1),
            T, I,
            float(gate_cap), 1.0 / float(gate_cap), float(up_cap), 1.0 / float(up_cap),
            BT=_BT, BD=_BD,
            num_warps=4, num_stages=2,
        )
        return out

    def _packed_bwd_launch(
        dout: torch.Tensor,
        gu_raw: torch.Tensor,
        gu_sconv_w: torch.Tensor,
        doc_start: torch.Tensor,
        gate_cap: float,
        up_cap: float,
    ):
        do_c = dout.contiguous()
        gu_c = gu_raw.contiguous()
        B, T, two_I = gu_c.shape
        I = two_I // 2
        w2d = gu_sconv_w.reshape(4, two_I)
        wg_c = w2d[:, :I].contiguous()
        wu_c = w2d[:, I:].contiguous()
        ds_c = doc_start.contiguous()
        dgu = torch.empty_like(gu_c)
        n_tb = triton.cdiv(T, _BT)
        dwg_part = torch.zeros((B * n_tb, 4, I), device=gu_c.device, dtype=torch.float32)
        dwu_part = torch.zeros((B * n_tb, 4, I), device=gu_c.device, dtype=torch.float32)
        grid = (triton.cdiv(I, _BD), n_tb, B)
        _packed_bwd_kernel[grid](
            do_c, gu_c, wg_c, wu_c, ds_c,
            dgu, dwg_part, dwu_part,
            do_c.stride(0), do_c.stride(1),
            gu_c.stride(0), gu_c.stride(1),
            ds_c.stride(0),
            dgu.stride(0), dgu.stride(1),
            dwg_part.stride(0), dwg_part.stride(1),
            T, I,
            float(gate_cap), 1.0 / float(gate_cap), float(up_cap), 1.0 / float(up_cap),
            BT=_BT, BD=_BD, BH=_BH,
            num_warps=4, num_stages=2,
        )
        dw2d = torch.cat((dwg_part.sum(dim=0), dwu_part.sum(dim=0)), dim=-1)
        dw = dw2d.reshape(gu_sconv_w.shape).to(gu_sconv_w.dtype)
        return dgu, dw

    @torch.library.custom_op("nanotb_inkling::canond_swiglu_packed_fwd", mutates_args=())
    def _packed_fwd_op(
        gu_raw: torch.Tensor,
        gu_sconv_w: torch.Tensor,
        doc_start: torch.Tensor,
        gate_cap: float,
        up_cap: float,
    ) -> torch.Tensor:
        return _packed_fwd_launch(gu_raw, gu_sconv_w, doc_start, gate_cap, up_cap)

    @_packed_fwd_op.register_fake
    def _(gu_raw, gu_sconv_w, doc_start, gate_cap, up_cap):
        B, T, two_I = gu_raw.shape
        return gu_raw.new_empty((B, T, two_I // 2))

    @torch.library.custom_op("nanotb_inkling::canond_swiglu_packed_bwd", mutates_args=())
    def _packed_bwd_op(
        dout: torch.Tensor,
        gu_raw: torch.Tensor,
        gu_sconv_w: torch.Tensor,
        doc_start: torch.Tensor,
        gate_cap: float,
        up_cap: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _packed_bwd_launch(dout, gu_raw, gu_sconv_w, doc_start, gate_cap, up_cap)

    @_packed_bwd_op.register_fake
    def _(dout, gu_raw, gu_sconv_w, doc_start, gate_cap, up_cap):
        return torch.empty_like(gu_raw), torch.empty_like(gu_sconv_w)

    def _setup_packed_ctx(ctx, inputs, output):
        if torch.is_inference_mode_enabled():
            return
        gu_raw, gu_sconv_w, doc_start, gate_cap, up_cap = inputs
        ctx.save_for_backward(gu_raw, gu_sconv_w, doc_start)
        ctx.gate_cap = float(gate_cap)
        ctx.up_cap = float(up_cap)

    def _packed_bwd_bridge(ctx, dout):
        gu_raw, gu_sconv_w, doc_start = ctx.saved_tensors
        dgu, dw = _packed_bwd_op(dout, gu_raw, gu_sconv_w, doc_start, ctx.gate_cap, ctx.up_cap)
        return dgu, dw, None, None, None

    _packed_fwd_op.register_autograd(_packed_bwd_bridge, setup_context=_setup_packed_ctx)


def canond_swiglu_packed(
    gu_raw: torch.Tensor,
    gu_sconv_w: torch.Tensor,
    doc_start: torch.Tensor,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    squeeze_b = (gu_raw.ndim == 2)
    if squeeze_b:
        N, two_I = gu_raw.shape
        assert two_I % 2 == 0 and gu_sconv_w.numel() == 4 * two_I
        if N == 0:
            return gu_raw.new_empty((0, two_I // 2))
        if _use_triton(gu_raw):
            return _packed_fwd_op(
                gu_raw.unsqueeze(0), gu_sconv_w, doc_start.unsqueeze(0), float(gate_cap), float(up_cap)
            ).squeeze(0)
        return canond_swiglu_packed_ref(gu_raw, gu_sconv_w, doc_start, gate_cap, up_cap)
    B, T, two_I = gu_raw.shape
    assert two_I % 2 == 0 and gu_sconv_w.numel() == 4 * two_I
    if B == 0 or T == 0:
        return gu_raw.new_empty((B, T, two_I // 2))
    if _use_triton(gu_raw):
        return _packed_fwd_op(gu_raw, gu_sconv_w, doc_start, float(gate_cap), float(up_cap))
    return canond_swiglu_packed_ref(gu_raw, gu_sconv_w, doc_start, gate_cap, up_cap)


def self_check(device: str | torch.device = "cpu"):
    dev = torch.device(device)
    with torch.inference_mode(False):
        g = torch.Generator(device="cpu").manual_seed(20261203)
        B, T, I = 2, 137, 256
        dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
        gu0 = (torch.randn(B, T, 2 * I, generator=g) * 1.4).to(device=dev, dtype=dt)
        w0 = (torch.randn(4, 1, 2 * I, generator=g) * 0.25).to(device=dev, dtype=torch.float32)
        ds = torch.zeros(B, T, dtype=torch.int32, device=dev)
        ds[0, 31:] = 31
        ds[0, 32:] = 32
        ds[0, 95:] = 95
        ds[1, 17:] = 17
        ds[1, 88:] = 88
        go = torch.randn(B, T, I, generator=g).to(device=dev, dtype=dt)
        ds_flat = torch.cat([ds[0], ds[1] + T], dim=0).to(torch.int32)
        go_flat = go.reshape(B * T, I)

        with torch.enable_grad():
            gu_ref = gu0.reshape(B * T, 2 * I).detach().float().clone().requires_grad_(True)
            w_ref = w0.detach().float().clone().requires_grad_(True)
            y_ref = canond_swiglu_packed_ref(gu_ref, w_ref, ds_flat, 4.0, 25.0)
            (y_ref * go_flat.float()).sum().backward()

            gu_tri = gu0.reshape(B * T, 2 * I).detach().clone().requires_grad_(True)
            w_tri = w0.detach().clone().requires_grad_(True)
            y_tri = canond_swiglu_packed(gu_tri, w_tri, ds_flat, 4.0, 25.0)
            (y_tri.float() * go_flat.float()).sum().backward()

        w_param = torch.nn.Parameter(w0.detach().clone())
        with torch.inference_mode():
            y_inf = canond_swiglu_packed(gu0.reshape(B * T, 2 * I), w_param, ds_flat, 4.0, 25.0)

        ref_norm = y_ref.detach().float().norm().clamp(min=1e-8).item()
        fwd_rel = float((y_tri.detach().float() - y_ref.detach().float()).norm().item() / ref_norm)
        inf_rel = float((y_inf.detach().float() - y_ref.detach().float()).norm().item() / ref_norm)
        dgu_rel = float((gu_tri.grad.detach().float() - gu_ref.grad.detach().float()).norm().item() / gu_ref.grad.detach().float().norm().clamp(min=1e-8).item())
        dw_rel = float((w_tri.grad.detach().float() - w_ref.grad.detach().float()).norm().item() / w_ref.grad.detach().float().norm().clamp(min=1e-8).item())
        rtol = 5e-3 if dt == torch.bfloat16 else 2e-5
        ok = (fwd_rel <= rtol) and (inf_rel <= rtol) and (dgu_rel <= rtol) and (dw_rel <= rtol)
        return bool(ok), {
            "ok": bool(ok),
            "fwd_rel": max(fwd_rel, inf_rel),
            "dgu_rel": dgu_rel,
            "dw_rel": dw_rel,
        }
