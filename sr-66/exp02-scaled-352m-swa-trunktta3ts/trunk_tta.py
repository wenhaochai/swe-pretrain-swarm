"""Boundary-Triggered Non-Stale Upper-Trunk Causal Dynamic Evaluation (TrunkTTA).

Key design (grounded in Krause et al. 2018/2019, Sun et al. 2024, sr-38 #5f4b2b5, sr-44 #ef92280):
1. Frozen lower encoder (`0 .. split_layer - 1`) runs ONCE with `no_grad()`, producing exact
   `x_split`, `x0`, and U-Net encoder skips `skip_for_upper[split_layer .. L-1]`.
2. Upper decoder (`split_layer .. L-1`) runs exact KV-cached + Kogge-Stone parallel-scan Holo-PPM*
   chunked forward/backward.
3. Strictly causal boundary triggers at `<tool_call>` (absorbing `<think>` right before predicting
   scored JSON arguments) and `</tool_response>` (absorbing file/test output right before `<think>`),
   bounded by `[min_chunk, chunk_max]`.
4. Explosion-proof scalar per-tensor global-RMS preconditioning (immune to rare-row Fisher division
   spikes on `lm_head`), length-damped elastic decay toward base weights `W_0`, and Frobenius trust
   region projection (`max_rel <= 0.05` trunk, `<= 0.15` head).
5. Always restores base weights in `finally:` so windows have zero cross-call state bleed.
"""
import math
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M


# Backend selection cache for cross-length causal attention (`L_q <= L_k`)
# None = untested, "fa3" = flash_attn_interface, "fa2" = aten._flash_attention, "sdpa" = fallback
_CROSS_ATTN_BACKEND = {}


class _FA2CrossVarlenFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_q, cu_k, max_q: int, max_k: int, window: int):
        wl = int(window) if window > 0 else None
        wr = 0 if window > 0 else None
        out, lse, rng_state, _, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu_q, cu_k, max_q, max_k,
            0.0, True, False, window_size_left=wl, window_size_right=wr,
        )
        ctx.save_for_backward(q, k, v, out, lse, cu_q, cu_k, rng_state)
        ctx.max_q = max_q
        ctx.max_k = max_k
        ctx.wl = wl
        ctx.wr = wr
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse, cu_q, cu_k, rng_state = ctx.saved_tensors
        unused = torch.empty(0, device=q.device)
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            grad_out.contiguous(), q, k, v, out, lse,
            cu_q, cu_k, ctx.max_q, ctx.max_k,
            0.0, True, rng_state, unused,
            window_size_left=ctx.wl, window_size_right=ctx.wr,
        )
        return dq, dk, dv, None, None, None, None, None


def _sdpa_cross_causal(q, k, v, window: int):
    """Exact eager reference for bottom-right-aligned causal (+window) attention."""
    L_q = q.shape[0]
    L_k = k.shape[0]
    if L_q == 0:
        return q.new_empty((0, q.shape[1], q.shape[2]))
    qi = q.transpose(0, 1).unsqueeze(0).float()
    ki = k.transpose(0, 1).unsqueeze(0).float()
    vi = v.transpose(0, 1).unsqueeze(0).float()
    enable_gqa = q.shape[1] != k.shape[1]
    shift = L_k - L_q
    q_pos = torch.arange(L_q, device=q.device)[:, None] + shift
    k_pos = torch.arange(L_k, device=q.device)[None, :]
    mask = k_pos <= q_pos
    if window > 0:
        mask = mask & ((q_pos - k_pos) <= window)
    yi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=mask, enable_gqa=enable_gqa)
    return yi.squeeze(0).transpose(0, 1).to(q.dtype)


def _cross_causal_attn_single(q, k, v, window: int):
    """Single-segment bottom-right-aligned causal attention: q [L_q, H, hd], k/v [L_k, KV, hd], L_k >= L_q."""
    L_q = q.shape[0]
    L_k = k.shape[0]
    if L_q == 0:
        return q.new_empty((0, q.shape[1], q.shape[2]))
    if not q.is_cuda:
        return _sdpa_cross_causal(q, k, v, window)

    key = (q.shape[1], k.shape[1], q.shape[2], window > 0)
    backend = _CROSS_ATTN_BACKEND.get(key)
    cu_q = torch.tensor([0, L_q], dtype=torch.int32, device=q.device)
    cu_k = torch.tensor([0, L_k], dtype=torch.int32, device=q.device)

    if backend is None:
        # Runtime self-check (BOTH forward AND backward) against exact SDPA on asymmetric probe (`L_q=32, L_k=96`)
        H, KV, hd = q.shape[1], k.shape[1], q.shape[2]
        w_test = min(window, 48) if window > 0 else -1
        pcu_q = torch.tensor([0, 32], dtype=torch.int32, device=q.device)
        pcu_k = torch.tensor([0, 96], dtype=torch.int32, device=q.device)
        g_probe = torch.Generator(device=q.device).manual_seed(7)
        pq0 = torch.randn((32, H, hd), device=q.device, dtype=q.dtype, generator=g_probe)
        pk0 = torch.randn((96, KV, hd), device=q.device, dtype=k.dtype, generator=g_probe)
        pv0 = torch.randn((96, KV, hd), device=q.device, dtype=v.dtype, generator=g_probe)
        go0 = torch.randn((32, H, hd), device=q.device, dtype=q.dtype, generator=g_probe)

        with torch.enable_grad():
            rq = pq0.clone().requires_grad_(True)
            rk = pk0.clone().requires_grad_(True)
            rv = pv0.clone().requires_grad_(True)
            ref = _sdpa_cross_causal(rq, rk, rv, w_test)
            (ref * go0).sum().backward()
            ref_dq, ref_dk, ref_dv = rq.grad.detach().float(), rk.grad.detach().float(), rv.grad.detach().float()
            ref_o = ref.detach().float()

            chosen = "sdpa"
            fa3, glob_ok, win_ok = M.get_fa3_caps(H, KV, hd)
            if fa3 is not None and ((w_test < 0 and glob_ok) or (w_test > 0 and win_ok)):
                try:
                    tq = pq0.clone().requires_grad_(True)
                    tk = pk0.clone().requires_grad_(True)
                    tv = pv0.clone().requires_grad_(True)
                    if w_test > 0:
                        o = fa3.flash_attn_varlen_func(tq, tk, tv, pcu_q, pcu_k, 32, 96, causal=True, window_size=(w_test, 0))
                    else:
                        o = fa3.flash_attn_varlen_func(tq, tk, tv, pcu_q, pcu_k, 32, 96, causal=True)
                    o = o[0] if isinstance(o, tuple) else o
                    (o * go0).sum().backward()
                    if (
                        float((o.detach().float() - ref_o).abs().max().item()) < 0.03
                        and float((tq.grad.float() - ref_dq).abs().max().item()) < 0.08
                        and float((tk.grad.float() - ref_dk).abs().max().item()) < 0.08
                        and float((tv.grad.float() - ref_dv).abs().max().item()) < 0.08
                    ):
                        chosen = "fa3"
                except Exception:
                    pass
            if chosen == "sdpa":
                try:
                    tq = pq0.clone().requires_grad_(True)
                    tk = pk0.clone().requires_grad_(True)
                    tv = pv0.clone().requires_grad_(True)
                    o = _FA2CrossVarlenFn.apply(tq, tk, tv, pcu_q, pcu_k, 32, 96, w_test)
                    (o * go0).sum().backward()
                    if (
                        float((o.detach().float() - ref_o).abs().max().item()) < 0.03
                        and float((tq.grad.float() - ref_dq).abs().max().item()) < 0.08
                        and float((tk.grad.float() - ref_dk).abs().max().item()) < 0.08
                        and float((tv.grad.float() - ref_dv).abs().max().item()) < 0.08
                    ):
                        chosen = "fa2"
                except Exception:
                    pass
        _CROSS_ATTN_BACKEND[key] = chosen
        backend = chosen

    if backend == "fa3":
        fa3, _, _ = M.get_fa3_caps(q.shape[1], k.shape[1], q.shape[2])
        if window > 0:
            o = fa3.flash_attn_varlen_func(q, k, v, cu_q, cu_k, L_q, L_k, causal=True, window_size=(window, 0))
        else:
            o = fa3.flash_attn_varlen_func(q, k, v, cu_q, cu_k, L_q, L_k, causal=True)
        return M._EnsureContigGrad.apply(o[0] if isinstance(o, tuple) else o)
    if backend == "fa2":
        return _FA2CrossVarlenFn.apply(q, k, v, cu_q, cu_k, L_q, L_k, window)
    return _sdpa_cross_causal(q, k, v, window)


def _holo_chunk_scan(
    qf: torch.Tensor,
    kf: torch.Tensor,
    ve_f: torch.Tensor,
    dk_c: torch.Tensor,
    lp_c: torch.Tensor,
    ss_gain,
    holo_logit,
    holo_scale_q,
    holo_scale_k,
    atom_q,
    atom_k,
    state_in,
):
    """Exact Kogge-Stone parallel-scan Holo-PPM* + AtomBridge over chunk [C, H, 64].

    `state_in`: None (start of sequence) or `(sqr, sqi, skr, ski, yk_last)` from position `s-1`.
    Matches `model._apply_holo_ref` to ~1e-5 with O(log C) parallel ops and full autograd.
    """
    C, H, _ = qf.shape
    if C == 0:
        return qf, kf, state_in
    q_sz = H // 4
    dk = dk_c.reshape(C).bool()
    has_ss = (ss_gain is not None) and (lp_c is not None)
    lp = lp_c.reshape(C).float() if has_ss else None

    # Quarter 0: unshifted semantic + AtomBridge
    aq0 = atom_q[:q_sz].float().view(1, q_sz, 1)
    ak0 = atom_k[:q_sz].float().view(1, q_sz, 1)
    q0_hi = qf[:, :q_sz, 32:] + aq0 * ve_f[:, :q_sz, 32:]
    if has_ss:
        ss0 = 1.0 + lp.view(C, 1, 1) * ss_gain[:q_sz].float().view(1, q_sz, 1)
        q0_hi = q0_hi * ss0
    k0_hi = kf[:, :q_sz, 32:] + ak0 * ve_f[:, :q_sz, 32:]
    q_q0 = torch.cat([qf[:, :q_sz, :32], q0_hi], dim=-1)
    k_q0 = torch.cat([kf[:, :q_sz, :32], k0_hi], dim=-1)

    # Quarters 1..3: Multi-scale Spectral Negacyclic Holo-PPM*
    H_holo = H - q_sz
    th = (2.0 * torch.arange(16, dtype=torch.float32, device=qf.device) + 1.0) * (math.pi / 32.0)
    cr, ci = torch.cos(th).view(1, 16), torch.sin(th).view(1, 16)
    g = (0.90 * torch.sigmoid(holo_logit[q_sz:].float())).view(H_holo, 1)
    ar, ai = g * cr, g * ci  # [H_holo, 16]

    aq_h = atom_q[q_sz:].float().view(1, H_holo, 1)
    ak_h = atom_k[q_sz:].float().view(1, H_holo, 1)
    xq = qf[:, q_sz:, 32:] + aq_h * ve_f[:, q_sz:, 32:]
    xk = kf[:, q_sz:, 32:] + ak_h * ve_f[:, q_sz:, 32:]

    # Stack q and k along head dim [C, 2*H_holo, 16] to run a single Kogge-Stone scan
    Br = torch.cat([xq[:, :, :16], xk[:, :, :16]], dim=1)
    Bi = torch.cat([xq[:, :, 16:], xk[:, :, 16:]], dim=1)
    ar2 = torch.cat([ar, ar], dim=0)  # [2*H_holo, 16]
    ai2 = torch.cat([ai, ai], dim=0)

    if state_in is not None and bool(dk[0].item()):
        sqr_0, sqi_0, skr_0, ski_0, yk_last_in = state_in
        sr0 = torch.cat([sqr_0, skr_0], dim=0)
        si0 = torch.cat([sqi_0, ski_0], dim=0)
        c0_r = ar2 * sr0 - ai2 * si0
        c0_i = ai2 * sr0 + ar2 * si0
        Br = torch.cat([Br[:1] + c0_r.unsqueeze(0), Br[1:]], dim=0)
        Bi = torch.cat([Bi[:1] + c0_i.unsqueeze(0), Bi[1:]], dim=0)
    else:
        yk_last_in = state_in[4] if state_in is not None else None

    keep_loc = dk.clone()
    keep_loc[0] = False
    kf32 = keep_loc.float().view(C, 1, 1)
    Ar = ar2.unsqueeze(0) * kf32
    Ai = ai2.unsqueeze(0) * kf32

    d = 1
    while d < C:
        ar_hi, ai_hi = Ar[d:], Ai[d:]
        br_lo, bi_lo = Br[:-d], Bi[:-d]
        ar_lo, ai_lo = Ar[:-d], Ai[:-d]
        new_br = Br[d:] + (ar_hi * br_lo - ai_hi * bi_lo)
        new_bi = Bi[d:] + (ai_hi * br_lo + ar_hi * bi_lo)
        new_ar = ar_hi * ar_lo - ai_hi * ai_lo
        new_ai = ai_hi * ar_lo + ar_hi * ai_lo
        Br = torch.cat([Br[:d], new_br], dim=0)
        Bi = torch.cat([Bi[:d], new_bi], dim=0)
        Ar = torch.cat([Ar[:d], new_ar], dim=0)
        Ai = torch.cat([Ai[:d], new_ai], dim=0)
        d <<= 1

    sqr, skr = Br[:, :H_holo, :], Br[:, H_holo:, :]
    sqi, ski = Bi[:, :H_holo, :], Bi[:, H_holo:, :]

    rsq = torch.rsqrt(((sqr * sqr).sum(dim=-1, keepdim=True) + (sqi * sqi).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
    rsk = torch.rsqrt(((skr * skr).sum(dim=-1, keepdim=True) + (ski * ski).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
    yq = torch.cat([sqr * rsq, sqi * rsq], dim=-1)  # [C, H_holo, 32]
    yk = torch.cat([skr * rsk, ski * rsk], dim=-1)  # [C, H_holo, 32]

    sq_sc = holo_scale_q[q_sz:].float().view(1, H_holo, 1)
    sk_sc = holo_scale_k[q_sz:].float().view(1, H_holo, 1)
    q_hi_out = yq * sq_sc
    if has_ss:
        ss_h = 1.0 + lp.view(C, 1, 1) * ss_gain[q_sz:].float().view(1, H_holo, 1)
        q_hi_out = q_hi_out * ss_h

    # 1-hop KeyShift on K with exact boundary carry
    if yk_last_in is None:
        yk_first = torch.zeros_like(yk[:1])
    else:
        yk_first = yk_last_in.unsqueeze(0)
    yk_prev = torch.cat([yk_first, yk[:-1]], dim=0) if C > 1 else yk_first
    k_hi_out = torch.where(dk.view(C, 1, 1), yk_prev * sk_sc, torch.zeros_like(yk))

    q_out = torch.cat([q_q0, torch.cat([qf[:, q_sz:, :32], q_hi_out], dim=-1)], dim=1)
    k_out = torch.cat([k_q0, torch.cat([kf[:, q_sz:, :32], k_hi_out], dim=-1)], dim=1)
    state_out = (
        sqr[-1].detach(),
        sqi[-1].detach(),
        skr[-1].detach(),
        ski[-1].detach(),
        yk[-1].detach(),
    )
    return q_out, k_out, state_out


def layer_chunk_forward(
    blk,
    x_c: torch.Tensor,
    x0_c: torch.Tensor,
    skip_c,
    cos_c: torch.Tensor,
    sin_c: torch.Tensor,
    dk_c: torch.Tensor,
    lp_c: torch.Tensor,
    sk_mask_c: torch.Tensor,
    s: int,
    e: int,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    holo_state_in,
    shift_state_in,
    doc_start_before_s: int,
    resets_local=None,
):
    """Exact causal KV-cached chunk forward for one MHGAULayer on slice [s:e]."""
    C = e - s
    dt = x_c.dtype
    x_in = x_c * blk.resid_scale.to(dt) + x0_c * blk.x0_scale.to(dt)
    if skip_c is not None and blk.skip_scale is not None:
        x_in = x_in + skip_c * blk.skip_scale.to(dt)
    h = F.rms_norm(x_in.float(), (x_in.shape[-1],), weight=blk.input_layernorm, eps=blk.eps).to(dt)

    u = F.silu(F.linear(h, blk.w_u.weight.to(dt)))
    v_raw = F.linear(h, blk.w_v.weight.to(dt))
    q_raw = F.linear(h, blk.w_q.weight.to(dt))
    k_raw = F.linear(h, blk.w_k.weight.to(dt))
    ve = F.linear(x0_c, blk.w_ve.weight.to(dt))

    sig = torch.sigmoid(F.linear(h[:, :blk.veg_dim].float(), blk.ve_gate.view(blk.KV, blk.veg_dim)))
    g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
    if blk.use_lexmix_v:
        g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
        v = (g_vr * v_raw.view(C, blk.KV, blk.hd) + g_ve * ve.view(C, blk.KV, blk.hd)).contiguous()
    else:
        v = (v_raw.view(C, blk.KV, blk.hd) + g_ve * ve.view(C, blk.KV, blk.hd)).contiguous()

    qf = F.rms_norm(q_raw.view(C, blk.H, blk.hd).float(), (blk.hd,), eps=blk.eps) * blk.q_norm.view(1, blk.H, blk.hd)
    kf = F.rms_norm(k_raw.view(C, blk.KV, blk.hd).float(), (blk.hd,), eps=blk.eps) * blk.k_norm.view(1, blk.KV, blk.hd)

    has_holo = bool(blk.use_holo and (blk.holo_logit is not None) and blk.r_dim == 32 and blk.H == blk.KV and blk.H >= 4)
    if blk.ss_gain is not None and lp_c is not None:
        ss_scale = 1.0 + lp_c.view(C, 1, 1) * blk.ss_gain.view(1, blk.H, 1).float()
        if has_holo:
            qf = torch.cat([qf[:, :, :32] * ss_scale, qf[:, :, 32:]], dim=-1)
        else:
            qf = qf * ss_scale
    qf = M.apply_partial_rope_f32(qf, cos_c, sin_c, blk.r_dim)
    kf = M.apply_partial_rope_f32(kf, cos_c, sin_c, blk.r_dim)

    has_rec = (blk.rec_lin is not None) and (blk.rec_log is not None) and (lp_c is not None) and (blk.r_dim == 32) and (C > 0)
    if has_rec:
        lp_1d = lp_c.reshape(C).float()
        t_lin = (torch.exp(lp_1d) - 1.0) * (16.0 / 65536.0)
        t_log = lp_1d * (1.0 / 8.31801025)
        qf = qf.clone()
        kf = kf.clone()
        qf[:, :, 15] = 8.0 * blk.rec_lin.float().view(1, blk.H)
        qf[:, :, 31] = 8.0 * blk.rec_log.float().view(1, blk.H)
        kf[:, :, 15] = t_lin.view(C, 1)
        kf[:, :, 31] = t_log.view(C, 1)

    holo_state_out = holo_state_in
    shift_state_out = shift_state_in
    if has_holo:
        qf, kf, holo_state_out = _holo_chunk_scan(
            qf, kf, ve.view(C, blk.KV, blk.hd).float(), dk_c, lp_c,
            blk.ss_gain, blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k,
            holo_state_in,
        )
    elif blk.do_shift and blk.r_dim < blk.hd and C > 0:
        k_hi = kf[:, :, blk.r_dim:]
        first = shift_state_in if shift_state_in is not None else torch.zeros_like(k_hi[:1])
        k_prev = torch.cat([first, k_hi[:-1]], dim=0) if C > 1 else first
        k_sh = torch.where(dk_c.view(C, 1, 1), k_prev, torch.zeros_like(k_hi))
        kf = torch.cat([kf[:, :, :blk.r_dim], k_sh], dim=-1)
        shift_state_out = k_hi[-1:].detach()

    q_out = qf.to(dt).contiguous()
    if blk.k_sink is not None and sk_mask_c is not None and C > 0:
        sm = sk_mask_c.view(C, 1, 1)
        ks_f = blk.k_sink.view(1, blk.KV, blk.hd).float().expand(C, blk.KV, blk.hd)
        if has_rec:
            ks_f = ks_f.clone()
            ks_f[:, :, 15] = ks_f[:, :, 15] + t_lin.view(C, 1)
            ks_f[:, :, 31] = ks_f[:, :, 31] + t_log.view(C, 1)
        k_out = torch.where(sm, ks_f.to(dt), kf.to(dt)).contiguous()
        v = torch.where(sm, torch.zeros_like(v), v).contiguous()
    else:
        k_out = kf.to(dt).contiguous()

    # Exact KV-cached causal attention, respecting any mid-chunk eos_id doc boundaries
    resets = resets_local if resets_local is not None else torch.nonzero(~dk_c, as_tuple=False).reshape(-1).tolist()
    win = blk.window
    if not resets or (len(resets) == 1 and resets[0] == 0):
        cur_doc_start = s if (resets and resets[0] == 0) else doc_start_before_s
        k_start = max(cur_doc_start, s - win) if win > 0 else cur_doc_start
        if k_start < s:
            k_ctx = torch.cat([k_buf[k_start:s], k_out], dim=0)
            v_ctx = torch.cat([v_buf[k_start:s], v], dim=0)
        else:
            k_ctx = k_out
            v_ctx = v
        av = _cross_causal_attn_single(q_out, k_ctx, v_ctx, win)
        doc_start_after = cur_doc_start
    else:
        # Rare case (e.g. causal_check with random eos_id inside chunk): split per doc segment
        seg_pts = sorted(set([0] + resets + [C]))
        av_parts = []
        cur_doc_start = doc_start_before_s
        for a_loc, b_loc in zip(seg_pts[:-1], seg_pts[1:]):
            if a_loc in resets:
                cur_doc_start = s + a_loc
            g_a = s + a_loc
            k_start = max(cur_doc_start, g_a - win) if win > 0 else cur_doc_start
            pieces_k = []
            pieces_v = []
            if k_start < s:
                pieces_k.append(k_buf[k_start:s])
                pieces_v.append(v_buf[k_start:s])
            loc_lo = max(0, k_start - s)
            pieces_k.append(k_out[loc_lo:b_loc])
            pieces_v.append(v[loc_lo:b_loc])
            k_ctx = torch.cat(pieces_k, dim=0) if len(pieces_k) > 1 else pieces_k[0]
            v_ctx = torch.cat(pieces_v, dim=0) if len(pieces_v) > 1 else pieces_v[0]
            av_parts.append(_cross_causal_attn_single(q_out[a_loc:b_loc], k_ctx, v_ctx, win))
        av = torch.cat(av_parts, dim=0)
        doc_start_after = cur_doc_start

    # Write detached K, V into cache for subsequent chunks
    k_buf[s:e].copy_(k_out.detach())
    v_buf[s:e].copy_(v.detach())

    x_mid = M.gau_post(
        x_c, u, av, v, blk.diag_beta, blk.w_o.weight,
        blk.post_gau_layernorm, blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps,
        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
    )
    if blk.mlp_dim > 0:
        h_mlp = F.rms_norm(x_mid.float(), (x_mid.shape[-1],), weight=blk.mlp_layernorm, eps=blk.eps).to(dt)
        g_m = F.linear(h_mlp, blk.w_gate.weight.to(dt))
        up_m = F.linear(h_mlp, blk.w_up.weight.to(dt))
        act_m = (F.silu(g_m.float()) * up_m.float()).to(dt)
        o_mlp = F.linear(act_m, blk.w_down.weight.to(dt))
        x_out = x_mid + F.rms_norm(o_mlp.float(), (o_mlp.shape[-1],), weight=blk.post_mlp_layernorm, eps=blk.eps).to(dt)
    else:
        x_out = x_mid
    return x_out, holo_state_out, shift_state_out, doc_start_after


@torch.no_grad()
def run_frozen_prefix(
    model,
    ids_1d: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    dk_flat: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    split_layer: int,
    log_pos: torch.Tensor,
    sink_local: torch.Tensor,
):
    """Run layers `0 .. split_layer - 1` once with no_grad.

    Returns dict with `(x_split, x0, skip_for_upper, dk_flat, lp_flat, sink_global, sink_loc)`.
    Requires `split_layer >= len(model.layers) // 2` (or `split_layer == 0`).
    """
    L = len(model.layers)
    use_bf16 = ids_1d.is_cuda
    dt = torch.bfloat16 if use_bf16 else torch.float32
    raw = model.embed_tokens(ids_1d).to(dt)
    dk_flat, lp_flat, sink_global, sink_loc = model._resolve_aux_masks(ids_1d, dk_flat, log_pos, sink_local)
    x0 = F.rms_norm(raw.float(), (raw.shape[-1],), weight=model.emb_norm, eps=model.c["eps"]).to(dt)

    n_enc = L // 2
    skips = []
    x = raw
    for i in range(split_layer):
        blk = model.layers[i]
        sk = skips.pop() if (blk.use_skip and skips) else None
        sk_mask = sink_global if blk.window < 0 else sink_loc
        x = blk(x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen)
        if i < n_enc:
            skips.append(x)

    # Map remaining encoder skips to upper layers `split_layer .. L-1`
    skip_for_upper = {}
    if split_layer >= n_enc:
        sk_copy = list(skips)
        for j in range(split_layer, L):
            if model.layers[j].use_skip and sk_copy:
                skip_for_upper[j] = sk_copy.pop()
            else:
                skip_for_upper[j] = None

    return {
        "x_split": x,
        "x0": x0,
        "skip_for_upper": skip_for_upper,
        "dk_flat": dk_flat,
        "lp_flat": lp_flat,
        "sink_global": sink_global,
        "sink_loc": sink_loc,
        "split_layer": split_layer,
        "dt": dt,
    }


def advance_frozen_prefix(model, prefix_state: dict, cos, sin, cu_seqlens, max_seqlen: int, target_split: int):
    """Advance an already-computed prefix from `split_layer` to `target_split >= split_layer` (reused in calibration)."""
    cur = prefix_state["split_layer"]
    if target_split == cur:
        return prefix_state
    assert target_split > cur and cur >= len(model.layers) // 2
    with torch.no_grad():
        x = prefix_state["x_split"]
        x0 = prefix_state["x0"]
        dk_flat = prefix_state["dk_flat"]
        lp_flat = prefix_state["lp_flat"]
        sink_global = prefix_state["sink_global"]
        sink_loc = prefix_state["sink_loc"]
        skip_for_upper = dict(prefix_state["skip_for_upper"])
        for i in range(cur, target_split):
            blk = model.layers[i]
            sk = skip_for_upper.pop(i, None)
            sk_mask = sink_global if blk.window < 0 else sink_loc
            x = blk(x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen)
    return {
        "x_split": x,
        "x0": x0,
        "skip_for_upper": skip_for_upper,
        "dk_flat": dk_flat,
        "lp_flat": lp_flat,
        "sink_global": sink_global,
        "sink_loc": sink_loc,
        "split_layer": target_split,
        "dt": prefix_state["dt"],
    }


def build_causal_chunks(
    ids_np: np.ndarray,
    chunk_max: int = 1024,
    min_chunk: int = 64,
    min_tc_chunk: int = 16,
    boundary_mode: str = "boundary",
    tc_enter_id: int = -1,
    tr_exit_id: int = -1,
):
    """Strictly causal left-to-right chunk partitioning of `[0, T)`.

    In `"boundary"` mode, closes chunk `[s, t)` whenever:
    - `t - s >= chunk_max`, OR
    - `ids[t] == tc_enter_id` (`<tool_call>`) and `t - s >= min_tc_chunk`, OR
    - `ids[t] == tr_exit_id` (`</tool_response>`) and `t - s >= min_chunk`.
    Notice that for any prefix cut `p`, whether any boundary `e <= p` occurred depends ONLY on `ids[0..p]`.
    """
    T = int(len(ids_np))
    if T == 0:
        return []
    if boundary_mode != "boundary" or (tc_enter_id < 0 and tr_exit_id < 0):
        return [(s, min(s + chunk_max, T)) for s in range(0, T, chunk_max)]

    # Fast numpy scan over boundary candidate positions only
    bmask = np.zeros(T, dtype=np.uint8)
    if tc_enter_id >= 0:
        bmask[ids_np == tc_enter_id] = 2
    if tr_exit_id >= 0:
        bmask[ids_np == tr_exit_id] = np.maximum(bmask[ids_np == tr_exit_id], 1)
    bpos = np.flatnonzero(bmask)

    chunks = []
    s = 0
    bi = 0
    nb = len(bpos)
    while s < T:
        hard_e = min(s + chunk_max, T)
        while bi < nb and int(bpos[bi]) <= s:
            bi += 1
        chosen_e = hard_e
        k = bi
        while k < nb:
            t = int(bpos[k])
            if t >= hard_e:
                break
            btype = int(bmask[t])
            if (btype == 2 and (t - s) >= min_tc_chunk) or (btype == 1 and (t - s) >= min_chunk):
                chosen_e = t
                bi = k + 1
                break
            k += 1
        chunks.append((s, chosen_e))
        s = chosen_e
    return chunks


def build_causal_tta_weights(
    ids_np: np.ndarray,
    eos_id: int,
    tc_enter_id: int,
    tc_exit_id: int,
    eot_id: int,
    w_call: float = 2.0,
) -> np.ndarray:
    """Strictly causal per-position TTA loss weight for predicting `ids[t+1]` from `t`.

    Depends ONLY on `ids[0..t]`. Positions inside `<tool_call>...</tool_call>` get `w_call`;
    all other non-eos positions get `1.0`. Position `t` with `ids[t] == eos_id` gets `0.0`.
    """
    T = int(len(ids_np))
    w = np.ones(T, dtype=np.float32)
    if eos_id >= 0:
        w[ids_np == eos_id] = 0.0
    if w_call != 1.0 and tc_enter_id >= 0:
        in_call = False
        for t in range(T):
            tok = int(ids_np[t])
            if tok == tc_enter_id:
                in_call = True
            elif tok == tc_exit_id or tok == eot_id or tok == eos_id:
                in_call = False
            if in_call and w[t] > 0.0:
                w[t] = float(w_call)
    return w


def select_adapted_params(model, split_layer: int, adapt_mode: str = "nonstale"):
    """Return list of `(name, param, is_head)` to adapt during TrunkTTA."""
    params = []
    if adapt_mode != "head_only":
        for i in range(split_layer, len(model.layers)):
            blk = model.layers[i]
            if adapt_mode == "full_upper":
                names = ("w_q", "w_k", "w_v", "w_u", "w_o", "w_gate", "w_up", "w_down")
            elif adapt_mode == "mlp_only":
                names = ("w_gate", "w_up", "w_down")
            else:  # "nonstale": zero KV-writing staleness!
                names = ("w_q", "w_u", "w_o", "w_gate", "w_up", "w_down")
            for nm in names:
                mod = getattr(blk, nm, None)
                if mod is not None and hasattr(mod, "weight"):
                    params.append((f"layers.{i}.{nm}.weight", mod.weight, False))
    params.append(("lm_head.weight", model.lm_head.weight, True))
    return params


def run_trunk_tta_window(
    model,
    ids_1d: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    dk_flat: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    log_pos: torch.Tensor,
    sink_local: torch.Tensor,
    tta_cfg: dict,
    special_ids: dict,
    prefix_cache: dict = None,
    head_fisher: torch.Tensor = None,
    role_tbl=None,
    bij_lut: torch.Tensor = None,
):
    """Run Boundary-Triggered Upper-Trunk Causal Dynamic Evaluation (optionally stacked with
    zero-autograd 2TS/3TS Spherical Head Dynamic Evaluation `head_dyn`) on a single window `[T]`.

    Returns `(logits [T, V] float32, h_final [T, D] bf16/fp32)`.
    Restores all adapted weights cleanly in `finally:`.
    """
    T = int(ids_1d.shape[0])
    L = len(model.layers)
    split_layer = int(tta_cfg.get("split_layer", max(L // 2, L - 4)))
    adapt_mode = str(tta_cfg.get("adapt_mode", "nonstale"))
    eta_trunk = float(tta_cfg.get("eta_trunk", 0.0))
    eta_head = float(tta_cfg.get("eta_head", 0.0))
    decay = float(tta_cfg.get("decay", 0.015))
    alpha_g = float(tta_cfg.get("alpha_g", 1.0))
    max_rel_trunk = float(tta_cfg.get("max_rel_trunk", 0.05))
    max_rel_head = float(tta_cfg.get("max_rel_head", 0.15))
    chunk_max = int(tta_cfg.get("chunk_max", 1024))
    min_chunk = int(tta_cfg.get("min_chunk", 64))
    min_tc_chunk = int(tta_cfg.get("min_tc_chunk", 16))
    boundary_mode = str(tta_cfg.get("boundary_mode", "boundary"))
    w_call = float(tta_cfg.get("w_call", 2.0))
    grms_map = tta_cfg.get("grms", {}) or {}
    head_dyn = tta_cfg.get("head_dyn") or None
    use_head_dyn = bool(head_dyn and head_dyn.get("enabled", False) and role_tbl is not None)
    enabled = bool(tta_cfg.get("enabled", False)) and (eta_trunk > 0.0 or eta_head > 0.0 or use_head_dyn)

    def _apply_head_dyn_if_enabled(h_fin: torch.Tensor, ids_np_arr: np.ndarray, lg_fallback: torch.Tensor):
        if not use_head_dyn or T <= int(head_dyn.get("chunk", 128)):
            return lg_fallback
        w_ti = float(head_dyn.get("w_think_ident", 0.12))
        w_np_d, reset_np_d = M.compute_causal_role_and_reset(ids_np_arr.tolist(), role_tbl, w_think_ident=w_ti)
        w_tgt_d = torch.from_numpy(w_np_d).to(device=ids_1d.device, dtype=torch.float32)
        Wh0 = model.lm_head.weight.detach().float()
        return M.dyn_logits_from_h_static(
            Wh0, h_fin, ids_1d, w_tgt_d, w_np_d, reset_np_d, head_fisher, head_dyn, bij_lut=bij_lut,
        )

    if prefix_cache is None or prefix_cache["split_layer"] > split_layer:
        pref = run_frozen_prefix(
            model, ids_1d, cos, sin, dk_flat, cu_seqlens, max_seqlen,
            split_layer, log_pos, sink_local,
        )
    elif prefix_cache["split_layer"] < split_layer:
        pref = advance_frozen_prefix(model, prefix_cache, cos, sin, cu_seqlens, max_seqlen, split_layer)
    else:
        pref = prefix_cache

    x_split = pref["x_split"]
    x0 = pref["x0"]
    skip_for_upper = pref["skip_for_upper"]
    dk_f = pref["dk_flat"]
    lp_f = pref["lp_flat"]
    sink_global = pref["sink_global"]
    sink_loc = pref["sink_loc"]
    dt = pref["dt"]

    ids_np = ids_1d.detach().cpu().numpy()
    chunks = build_causal_chunks(
        ids_np,
        chunk_max=chunk_max,
        min_chunk=min_chunk,
        min_tc_chunk=min_tc_chunk,
        boundary_mode=boundary_mode,
        tc_enter_id=special_ids.get("tc_enter", -1),
        tr_exit_id=special_ids.get("tr_exit", -1),
    )
    w_np = build_causal_tta_weights(
        ids_np,
        eos_id=special_ids.get("eos", -1),
        tc_enter_id=special_ids.get("tc_enter", -1),
        tc_exit_id=special_ids.get("tc_exit", -1),
        eot_id=special_ids.get("eot", -1),
        w_call=w_call,
    )
    w_t = torch.from_numpy(w_np).to(device=ids_1d.device, dtype=torch.float32)
    eos_id_val = special_ids.get("eos", -1)
    # Precompute doc-reset positions on CPU (`t==0` or `ids[t-1]==eos_id`) -> ZERO GPU->CPU syncs per chunk!
    reset_all = np.zeros(T, dtype=bool)
    if T > 0:
        reset_all[0] = True
        if eos_id_val >= 0 and T > 1:
            reset_all[1:] = (ids_np[:-1] == eos_id_val)
    reset_positions = np.flatnonzero(reset_all)

    # Fast path for head_only (or zero-trunk-eta + head_dyn): run upper trunk once with no_grad!
    if adapt_mode == "head_only" or split_layer >= L or (eta_trunk <= 0.0 and use_head_dyn):
        if prefix_cache is not None and prefix_cache.get("h_static") is not None:
            h_final = prefix_cache["h_static"]
        else:
            with torch.no_grad():
                x = x_split
                for j in range(split_layer, L):
                    blk = model.layers[j]
                    sk_mask = sink_global if blk.window < 0 else sink_loc
                    x = blk(x, x0, skip_for_upper.get(j), cos, sin, dk_f, lp_f, sk_mask, cu_seqlens, max_seqlen)
                h_final = F.rms_norm(x.float(), (x.shape[-1],), weight=model.norm, eps=model.c["eps"]).to(dt)
        if use_head_dyn:
            with torch.no_grad():
                lg_d = _apply_head_dyn_if_enabled(h_final, ids_np, None)
                if lg_d is None:
                    lg_d = F.linear(h_final, model.lm_head.weight.to(dt)).float()
            return lg_d, h_final
        if not enabled or eta_head <= 0.0:
            with torch.no_grad():
                logits = F.linear(h_final, model.lm_head.weight.to(dt)).float()
            return logits, h_final

        W_orig = model.lm_head.weight.data.detach().clone()
        W_cur = W_orig.float().clone()
        W0 = W_orig.float()
        w_rms = float(torch.sqrt(W0.pow(2).mean() + 1e-12).item())
        g_rms0 = float(grms_map.get("lm_head.weight", 1e-4))
        logits_chunks = []
        for c_i, (s, e) in enumerate(chunks):
            h_c = h_final[s:e].detach().float()
            lg_c = F.linear(h_c, W_cur)
            logits_chunks.append(lg_c.detach())
            if e < T:
                # Targets ids[s+1 : e+1] are all <= e (strictly causal for predicting >= e)
                tgt = ids_1d[s + 1 : e + 1]
                om_sum_cpu = float(w_np[s:e].sum())
                if om_sum_cpu > 0.0:
                    om = w_t[s:e]
                    probs = F.softmax(lg_c, dim=-1)
                    probs.scatter_add_(1, tgt.unsqueeze(1), -torch.ones((e - s, 1), device=probs.device, dtype=probs.dtype))
                    probs.mul_(om.unsqueeze(1) * (1.0 / om_sum_cpu))
                    g = probs.T @ h_c  # [V, D] exact CE grad wrt W_cur
                    g_cur_rms = torch.sqrt(g.pow(2).mean() + 1e-12)
                    denom = torch.sqrt(g_cur_rms * g_cur_rms + alpha_g * g_rms0 * g_rms0 + 1e-12)
                    step = (g / denom).clamp_(-6.0, 6.0)
                    len_sc = min(1.0, math.sqrt(float(e - s) / 512.0))
                    W_cur = W_cur - (eta_head * w_rms * len_sc) * step - (decay * len_sc) * (W_cur - W0)
                    delta = W_cur - W0
                    d_rms = torch.sqrt(delta.pow(2).mean() + 1e-12)
                    scale = torch.clamp((max_rel_head * w_rms) / d_rms, max=1.0)
                    W_cur = W0 + delta * scale
        return torch.cat(logits_chunks, dim=0), h_final

    # Ultra-fast zero-attention-recompute path: adapt ONLY final layer's dense SwiGLU MLP!
    # Runs all L attention blocks (including layer L-1 attention) ONCE in no_grad -> zero KV staleness,
    # zero FlashAttention backward, ~120ms/win on H100, and optionally stacks cleanly with 3TS Head DynEval.
    if adapt_mode == "last_mlp":
        blk_last = model.layers[L - 1]
        if blk_last.mlp_dim <= 0 or eta_trunk <= 0.0:
            with torch.no_grad():
                x = x_split
                for j in range(split_layer, L):
                    blk = model.layers[j]
                    sk_mask = sink_global if blk.window < 0 else sink_loc
                    x = blk(x, x0, skip_for_upper.get(j), cos, sin, dk_f, lp_f, sk_mask, cu_seqlens, max_seqlen)
                h_final = F.rms_norm(x.float(), (x.shape[-1],), weight=model.norm, eps=model.c["eps"]).to(dt)
                lg_d = _apply_head_dyn_if_enabled(h_final, ids_np, None)
                if lg_d is None:
                    lg_d = F.linear(h_final, model.lm_head.weight.to(dt)).float()
            return lg_d, h_final

        if prefix_cache is not None and prefix_cache.get("x_mid_last") is not None:
            x_mid = prefix_cache["x_mid_last"]
        else:
            with torch.no_grad():
                x = x_split
                for j in range(split_layer, L - 1):
                    blk = model.layers[j]
                    sk_mask = sink_global if blk.window < 0 else sink_loc
                    x = blk(x, x0, skip_for_upper.get(j), cos, sin, dk_f, lp_f, sk_mask, cu_seqlens, max_seqlen)
                sk_last = skip_for_upper.get(L - 1)
                sk_mask_last = sink_global if blk_last.window < 0 else sink_loc
                u_l, v_l, q_l, k_l = M._PRE(
                    x, x0, sk_last,
                    blk_last.resid_scale, blk_last.x0_scale, blk_last.skip_scale, blk_last.input_layernorm,
                    blk_last.w_u.weight, blk_last.w_v.weight, blk_last.w_q.weight, blk_last.w_k.weight, blk_last.w_ve.weight,
                    blk_last.ve_gate, blk_last.q_norm, blk_last.k_norm,
                    blk_last.ss_gain, blk_last.rec_lin, blk_last.rec_log,
                    blk_last.holo_logit, blk_last.holo_scale_q, blk_last.holo_scale_k, blk_last.atom_q, blk_last.atom_k, blk_last.k_sink,
                    cos, sin, dk_f, lp_f, sk_mask_last,
                    blk_last.H, blk_last.KV, blk_last.hd, blk_last.r_dim, blk_last.veg_dim,
                    blk_last.do_shift, blk_last.use_holo, blk_last.use_lexmix_v, blk_last.eps,
                )
                av_l = M.gau_varlen_attn(q_l, k_l, v_l, cu_seqlens, max_seqlen, blk_last.window)
                x_mid = M._POST(
                    x, u_l, av_l, v_l, blk_last.diag_beta, blk_last.w_o.weight,
                    blk_last.post_gau_layernorm, blk_last.KV, blk_last.G_q, blk_last.g_u, blk_last.hd, blk_last.eps,
                    blk_last.w_ctw0, blk_last.b_ctw0, blk_last.w_ctw1, blk_last.b_ctw1, blk_last.s_iso,
                )

        eps_m = blk_last.eps
        eps_f = model.c["eps"]
        mlp_ln = blk_last.mlp_layernorm.detach()
        post_mlp_ln = blk_last.post_mlp_layernorm.detach()
        fin_norm = model.norm.detach()
        W_head_dt = model.lm_head.weight.detach().to(dt)

        p_names = (
            f"layers.{L - 1}.w_gate.weight",
            f"layers.{L - 1}.w_up.weight",
            f"layers.{L - 1}.w_down.weight",
        )
        p0_list = [
            blk_last.w_gate.weight.detach().float(),
            blk_last.w_up.weight.detach().float(),
            blk_last.w_down.weight.detach().float(),
        ]
        p_cur = [p.clone() for p in p0_list]
        w_rms_l = [float(torch.sqrt(p.pow(2).mean() + 1e-12).item()) for p in p0_list]
        g0_l = [float(grms_map.get(nm, 1e-4)) for nm in p_names]

        logits_chunks = []
        h_chunks = []
        prev_e = 0
        for (s, e) in chunks:
            if s > 0 and eos_id_val >= 0 and np.any(ids_np[prev_e:s] == eos_id_val):
                p_cur = [p.clone() for p in p0_list]
            prev_e = s
            need_grad = enabled and (e < T)
            om_sum_cpu = float(w_np[s:e].sum()) if need_grad else 0.0
            do_bwd = need_grad and (om_sum_cpu > 0.0)
            xm_c = x_mid[s:e].detach()
            with torch.set_grad_enabled(do_bwd):
                wg = p_cur[0].to(dt).detach().requires_grad_(do_bwd)
                wu = p_cur[1].to(dt).detach().requires_grad_(do_bwd)
                wd = p_cur[2].to(dt).detach().requires_grad_(do_bwd)
                h_mlp = M.rms_norm(xm_c, mlp_ln, eps_m)
                g_m = F.linear(h_mlp, wg)
                u_m = F.linear(h_mlp, wu)
                act = (F.silu(g_m.float()) * u_m.float()).to(dt)
                o_mlp = F.linear(act, wd)
                x_out = xm_c + M.rms_norm(o_mlp, post_mlp_ln, eps_m)
                h_c = F.rms_norm(x_out.float(), (x_out.shape[-1],), weight=fin_norm, eps=eps_f).to(dt)
                lg_c = F.linear(h_c, W_head_dt).float()
                logits_chunks.append(lg_c.detach())
                h_chunks.append(h_c.detach())
                if do_bwd:
                    tgt = ids_1d[s + 1 : e + 1]
                    om = w_t[s:e]
                    ce = F.cross_entropy(lg_c, tgt, reduction="none")
                    loss = (ce * om).sum() * (1.0 / om_sum_cpu)
                    grads = torch.autograd.grad(loss, (wg, wu, wd), retain_graph=False)
                    len_sc = min(1.0, math.sqrt(float(e - s) / 512.0))
                    with torch.no_grad():
                        for idx, g_t in enumerate(grads):
                            gf = g_t.float()
                            g_cur_rms = torch.sqrt(gf.pow(2).mean() + 1e-12)
                            g0 = g0_l[idx]
                            denom = torch.sqrt(g_cur_rms * g_cur_rms + alpha_g * g0 * g0 + 1e-12)
                            step = (gf / denom).clamp_(-6.0, 6.0)
                            p0 = p0_list[idx]
                            w_rms = w_rms_l[idx]
                            pf = p_cur[idx]
                            p_new = pf - (eta_trunk * w_rms * len_sc) * step - (decay * len_sc) * (pf - p0)
                            delta = p_new - p0
                            d_rms = torch.sqrt(delta.pow(2).mean() + 1e-12)
                            scale = torch.clamp((max_rel_trunk * w_rms) / d_rms, max=1.0)
                            p_cur[idx] = p0 + delta * scale
        lg_out = torch.cat(logits_chunks, dim=0)
        h_out = torch.cat(h_chunks, dim=0)
        if use_head_dyn:
            with torch.no_grad():
                lg_out = _apply_head_dyn_if_enabled(h_out, ids_np, lg_out)
        return lg_out, h_out

    # Upper-trunk KV-cached chunked execution (`split_layer .. L-1`)
    adapted = select_adapted_params(model, split_layer, adapt_mode=adapt_mode)
    saved_orig = []
    p0_f32 = []
    w_rms_list = []
    g_rms0_list = []
    eta_list = []
    max_rel_list = []
    orig_req_grad = [p.requires_grad for p in model.parameters()]

    try:
        for p in model.parameters():
            p.requires_grad_(False)
        for nm, p, is_head in adapted:
            saved_orig.append((p, p.data.detach().clone()))
            p0 = p.data.detach().float().clone()
            p0_f32.append(p0)
            w_rms_list.append(float(torch.sqrt(p0.pow(2).mean() + 1e-12).item()))
            g_rms0_list.append(float(grms_map.get(nm, 1e-4)))
            eta_list.append(eta_head if is_head else eta_trunk)
            max_rel_list.append(max_rel_head if is_head else max_rel_trunk)
            if enabled:
                p.requires_grad_(True)

        n_up = L - split_layer
        KV = model.layers[split_layer].KV
        hd = model.layers[split_layer].hd
        k_bufs = [torch.empty((T, KV, hd), dtype=dt, device=ids_1d.device) for _ in range(n_up)]
        v_bufs = [torch.empty((T, KV, hd), dtype=dt, device=ids_1d.device) for _ in range(n_up)]
        holo_states = [None] * n_up
        shift_states = [None] * n_up
        doc_start = 0

        logits_chunks = []
        h_chunks = []

        for (s, e) in chunks:
            need_grad = enabled and (e < T)
            r_lo = int(np.searchsorted(reset_positions, s, side="left"))
            r_hi = int(np.searchsorted(reset_positions, e, side="left"))
            chunk_resets = [int(p) - s for p in reset_positions[r_lo:r_hi]]
            with torch.set_grad_enabled(need_grad):
                x_c = x_split[s:e].detach()
                x0_c = x0[s:e].detach()
                cos_c = cos[s:e]
                sin_c = sin[s:e]
                dk_c = dk_f[s:e]
                lp_c = lp_f[s:e]
                sg_c = sink_global[s:e]
                sl_c = sink_loc[s:e]
                next_doc_start = doc_start
                for u_i, j in enumerate(range(split_layer, L)):
                    blk = model.layers[j]
                    sk_j = skip_for_upper.get(j)
                    sk_c = sk_j[s:e].detach() if sk_j is not None else None
                    sk_m = sg_c if blk.window < 0 else sl_c
                    x_c, holo_states[u_i], shift_states[u_i], ds_after = layer_chunk_forward(
                        blk, x_c, x0_c, sk_c, cos_c, sin_c, dk_c, lp_c, sk_m,
                        s, e, k_bufs[u_i], v_bufs[u_i],
                        holo_states[u_i], shift_states[u_i], doc_start,
                        resets_local=chunk_resets,
                    )
                    next_doc_start = ds_after
                doc_start = next_doc_start
                h_c = F.rms_norm(x_c.float(), (x_c.shape[-1],), weight=model.norm, eps=model.c["eps"]).to(dt)
                lg_c = F.linear(h_c, model.lm_head.weight.to(dt)).float()
                logits_chunks.append(lg_c.detach())
                h_chunks.append(h_c.detach())

                if need_grad:
                    om_sum_cpu = float(w_np[s:e].sum())
                    if om_sum_cpu > 0.0:
                        tgt = ids_1d[s + 1 : e + 1]
                        om = w_t[s:e]
                        ce = F.cross_entropy(lg_c, tgt, reduction="none")
                        loss = (ce * om).sum() * (1.0 / om_sum_cpu)
                        loss.backward()
                        len_sc = min(1.0, math.sqrt(float(e - s) / 512.0))
                        with torch.no_grad():
                            for idx, (nm, p, is_head) in enumerate(adapted):
                                g = p.grad
                                if g is None:
                                    continue
                                eta = eta_list[idx]
                                if eta <= 0.0:
                                    p.grad = None
                                    continue
                                gf = g.float()
                                g_cur_rms = torch.sqrt(gf.pow(2).mean() + 1e-12)
                                g0 = g_rms0_list[idx]
                                denom = torch.sqrt(g_cur_rms * g_cur_rms + alpha_g * g0 * g0 + 1e-12)
                                step = (gf / denom).clamp_(-6.0, 6.0)
                                p0 = p0_f32[idx]
                                w_rms = w_rms_list[idx]
                                pf = p.data.float()
                                p_new = pf - (eta * w_rms * len_sc) * step - (decay * len_sc) * (pf - p0)
                                delta = p_new - p0
                                d_rms = torch.sqrt(delta.pow(2).mean() + 1e-12)
                                mrel = max_rel_list[idx]
                                scale = torch.clamp((mrel * w_rms) / d_rms, max=1.0)
                                p_new = p0 + delta * scale
                                p.data.copy_(p_new.to(p.dtype))
                                p.grad = None
        lg_out = torch.cat(logits_chunks, dim=0)
        h_out = torch.cat(h_chunks, dim=0)
        if use_head_dyn:
            # Restore lm_head before running Spherical 2TS/3TS Head DynEval from clean Wh0 on adapted h_out!
            with torch.no_grad():
                for p, orig in saved_orig:
                    p.data.copy_(orig)
                lg_out = _apply_head_dyn_if_enabled(h_out, ids_np, lg_out)
        return lg_out, h_out
    finally:
        with torch.no_grad():
            for p, orig in saved_orig:
                p.data.copy_(orig)
                p.grad = None
        for p, rg in zip(model.parameters(), orig_req_grad):
            p.requires_grad_(rg)
        model.mark_weights_dirty()


def verify_kv_chunk_equivalence(model, ctok, device, seq_len: int, split_layer: int, chunk_sz: int = 128):
    """Verify exact equivalence (`eta = 0`) between chunked KV+Holo upper-trunk and full `model.hidden()`."""
    T_chk = min(int(seq_len), max(chunk_sz * 3 + 37, 384))
    g = torch.Generator(device="cpu").manual_seed(2026)
    V = int(model.c["vocab"])
    ids_2d = torch.randint(0, max(2, V - 8), (1, T_chk), generator=g, dtype=torch.long).to(device)
    if T_chk > 96:
        ids_2d[0, T_chk // 3] = int(model.c["eos_id"])
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(T_chk, r_dim, model.c["rope_theta"], device)
    cu, max_len, pos, dk = M.doc_boundaries_and_pos(ids_2d, eos_id=int(model.c["eos_id"]))
    cos_r = rope_cos.index_select(0, pos)
    sin_r = rope_sin.index_select(0, pos)
    ids_1d = ids_2d.reshape(-1)
    log_pos = torch.log1p(pos.to(torch.float32) * (1.0 / 16.0))
    eot_id = int(model.c.get("eot_id", -1))
    sink_loc = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)

    with torch.no_grad():
        h_ref = model.hidden(ids_1d, cos_r, sin_r, dk, cu, max_len, log_pos=log_pos, sink_local=sink_loc)
        lg_ref = F.linear(h_ref, model.lm_head.weight.to(h_ref.dtype)).float()

    special_ids = {"eos": int(model.c["eos_id"]), "eot": eot_id, "tc_enter": -1, "tc_exit": -1, "tr_exit": -1}
    tta_zero = {
        "enabled": False,
        "split_layer": split_layer,
        "adapt_mode": "nonstale",
        "eta_trunk": 0.0,
        "eta_head": 0.0,
        "chunk_max": chunk_sz,
        "boundary_mode": "fixed",
    }
    lg_chk, _ = run_trunk_tta_window(
        model, ids_1d, cos_r, sin_r, dk, cu, max_len, log_pos, sink_loc, tta_zero, special_ids,
    )
    diff = (lg_ref - lg_chk).abs()
    return float(diff.max().item()), float(diff.mean().item())


def verify_trunk_tta_causality(
    model, ctok, device, seq_len: int, tta_cfg: dict, special_ids: dict,
    head_fisher=None, role_tbl=None, bij_lut=None,
) -> float:
    """Prefix-perturbation causality check matching judge `causal_check` (`tol=1e-3`)."""
    c_sz = min(256, max(64, int(tta_cfg.get("chunk_max", 256))))
    T_chk = min(int(seq_len), max(c_sz * 3 + 53, 512))
    g = torch.Generator(device="cpu").manual_seed(9191)
    V = int(model.c["vocab"])
    x = torch.randint(0, max(2, V - 8), (1, T_chk), generator=g, dtype=torch.long).to(device)
    tc_enter = special_ids.get("tc_enter", -1)
    tr_exit = special_ids.get("tr_exit", -1)
    if tc_enter >= 0 and T_chk > 150:
        x[0, 80] = tc_enter
        x[0, T_chk // 2 - 20] = tc_enter
        x[0, T_chk // 2 + 40] = tc_enter
    if tr_exit >= 0 and T_chk > 150:
        x[0, 140] = tr_exit
    y = x.clone()
    cut = T_chk // 2 + 11
    y[:, cut:] = torch.randint(0, max(2, V - 8), (1, T_chk - cut), generator=g, dtype=torch.long).to(device)

    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(T_chk, r_dim, model.c["rope_theta"], device)
    eot_id = int(model.c.get("eot_id", -1))

    cfg_test = dict(tta_cfg, chunk_max=min(c_sz, int(tta_cfg.get("chunk_max", c_sz))))

    def _eval(seq_2d):
        cu, max_len, pos, dk = M.doc_boundaries_and_pos(seq_2d, eos_id=int(model.c["eos_id"]))
        ids_1d = seq_2d.reshape(-1)
        log_pos = torch.log1p(pos.to(torch.float32) * (1.0 / 16.0))
        sink_loc = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)
        lg, _ = run_trunk_tta_window(
            model, ids_1d, rope_cos.index_select(0, pos), rope_sin.index_select(0, pos),
            dk, cu, max_len, log_pos, sink_loc, cfg_test, special_ids,
            head_fisher=head_fisher, role_tbl=role_tbl, bij_lut=bij_lut,
        )
        return lg

    lx = _eval(x)[:cut]
    ly = _eval(y)[:cut]
    return float((lx - ly).abs().max().item())


def measure_global_grad_rms(
    model,
    ctok,
    holdout_texts: list,
    seq_len: int,
    split_layer: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    special_ids: dict,
    max_docs: int = 8,
):
    """Measure baseline scalar per-tensor gradient RMS on train docs (`<2s` on 8 GPUs)."""
    adapted = select_adapted_params(model, split_layer, adapt_mode="full_upper")
    names = [nm for nm, _, _ in adapted]
    acc_sq = torch.zeros((len(names),), dtype=torch.float64, device=device)
    acc_cnt = torch.zeros((1,), dtype=torch.float64, device=device)

    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id = int(model.c.get("eot_id", -1))

    docs_use = holdout_texts[:min(max_docs, len(holdout_texts))]
    my_docs = list(range(rank, len(docs_use), world))

    orig_req_grad = [p.requires_grad for p in model.parameters()]
    try:
        for p in model.parameters():
            p.requires_grad_(False)
        for _, p, _ in adapted:
            p.requires_grad_(True)

        for d_i in my_docs:
            ids = ctok.encode(docs_use[d_i])
            if len(ids) < 256:
                continue
            win = ids[:min(len(ids), min(seq_len, 4096))]
            ids_2d = torch.tensor([win], dtype=torch.long, device=device)
            cu, max_len, pos, dk = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
            ids_1d = ids_2d.reshape(-1)
            cos_r = rope_cos.index_select(0, pos)
            sin_r = rope_sin.index_select(0, pos)
            lp_r = torch.log1p(pos.to(torch.float32) * (1.0 / 16.0))
            sk_r = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)

            pref = run_frozen_prefix(model, ids_1d, cos_r, sin_r, dk, cu, max_len, split_layer, lp_r, sk_r)
            L = len(model.layers)
            n_up = L - split_layer
            KV = model.layers[split_layer].KV
            hd = model.layers[split_layer].hd
            k_bufs = [torch.empty((len(win), KV, hd), dtype=pref["dt"], device=device) for _ in range(n_up)]
            v_bufs = [torch.empty((len(win), KV, hd), dtype=pref["dt"], device=device) for _ in range(n_up)]
            holo_states = [None] * n_up
            shift_states = [None] * n_up
            doc_start = 0
            c_sz = min(512, len(win) - 1)
            for s in range(0, min(len(win) - 1, 2048), c_sz):
                e = min(s + c_sz, len(win) - 1)
                if e <= s:
                    break
                with torch.enable_grad():
                    x_c = pref["x_split"][s:e].detach()
                    x0_c = pref["x0"][s:e].detach()
                    for u_i, j in enumerate(range(split_layer, L)):
                        blk = model.layers[j]
                        sk_j = pref["skip_for_upper"].get(j)
                        sk_c = sk_j[s:e].detach() if sk_j is not None else None
                        sk_m = pref["sink_global"][s:e] if blk.window < 0 else pref["sink_loc"][s:e]
                        x_c, holo_states[u_i], shift_states[u_i], doc_start = layer_chunk_forward(
                            blk, x_c, x0_c, sk_c, cos_r[s:e], sin_r[s:e], pref["dk_flat"][s:e],
                            pref["lp_flat"][s:e], sk_m, s, e, k_bufs[u_i], v_bufs[u_i],
                            holo_states[u_i], shift_states[u_i], doc_start,
                        )
                    h_c = F.rms_norm(x_c.float(), (x_c.shape[-1],), weight=model.norm, eps=model.c["eps"]).to(pref["dt"])
                    lg_c = F.linear(h_c, model.lm_head.weight.to(pref["dt"])).float()
                    loss = F.cross_entropy(lg_c, ids_1d[s + 1 : e + 1])
                    loss.backward()
                with torch.no_grad():
                    for k_i, (_, p, _) in enumerate(adapted):
                        if p.grad is not None:
                            acc_sq[k_i] += float(p.grad.float().pow(2).mean().item())
                            p.grad = None
                    acc_cnt[0] += 1.0
    finally:
        for _, p, _ in adapted:
            p.grad = None
        for p, rg in zip(model.parameters(), orig_req_grad):
            p.requires_grad_(rg)

    if use_ddp:
        dist.all_reduce(acc_sq, op=dist.ReduceOp.SUM)
        dist.all_reduce(acc_cnt, op=dist.ReduceOp.SUM)
    cnt = max(1.0, float(acc_cnt.item()))
    grms = {nm: max(1e-6, math.sqrt(float(acc_sq[i].item()) / cnt)) for i, nm in enumerate(names)}
    return grms


def calibrate_trunk_tta(
    model,
    ctok,
    pointer,
    holdout_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
    head_fisher: torch.Tensor = None,
):
    """Window-balanced 8-GPU parallel calibration of Boundary-Triggered Upper-Trunk Dynamic Evaluation
    + zero-autograd 2TS/3TS Spherical Head Dynamic Evaluation, stacked with SessionPointer V2 on unseen repos.
    """
    from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes
    import pointer as PTR

    t0 = time.perf_counter()
    L = len(model.layers)
    n_enc = L // 2
    s_last = max(n_enc, L - 1)
    blk_last = model.layers[L - 1]
    has_last_mlp = (blk_last.mlp_dim > 0)

    w_helper = M._M(model, ctok, device, seq_len, head_fisher=head_fisher)
    role_tbl = w_helper._role_tbl
    bij_lut = w_helper._bij_lut

    tc_enter = ctok.token_to_id("<tool_call>")
    tc_exit = ctok.token_to_id("</tool_call>")
    tr_exit = ctok.token_to_id("</tool_response>")
    eot_id = int(model.c.get("eot_id", -1))
    special_ids = {
        "eos": int(model.c["eos_id"]),
        "eot": eot_id,
        "tc_enter": -1 if tc_enter is None else int(tc_enter),
        "tc_exit": -1 if tc_exit is None else int(tc_exit),
        "tr_exit": -1 if tr_exit is None else int(tr_exit),
    }

    static_cfg = {
        "name": "static",
        "enabled": False,
        "split_layer": s_last,
        "adapt_mode": "head_only",
        "eta_trunk": 0.0,
        "eta_head": 0.0,
        "decay": 0.015,
        "alpha_g": 1.0,
        "max_rel_trunk": 0.05,
        "max_rel_head": 0.15,
        "chunk_max": 512,
        "min_chunk": 64,
        "min_tc_chunk": 16,
        "boundary_mode": "boundary",
        "w_call": 2.0,
        "grms": {},
        "head_dyn": None,
    }

    if not holdout_texts:
        return static_cfg, {"status": "no_holdout_docs", "cal_s": 0.0}

    # Window-balanced sharding across all ranks (zero long-doc rank stall!)
    cal_texts = holdout_texts[:min(16, len(holdout_texts))]
    n_docs = len(cal_texts)

    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    ln2 = math.log(2.0)

    all_win_specs = []
    doc_bytes = torch.zeros((n_docs,), dtype=torch.float64, device=device)
    for d_idx, text in enumerate(cal_texts):
        if not text:
            continue
        if smoke_mode and len(text) > seq_len * 24:
            text = text[:seq_len * 24]
        ids_list = ctok.encode(text)
        if len(ids_list) <= 128:
            continue
        offs_list = ctok.token_offsets(text)
        asst_sp = assistant_spans(text)
        tc_sp = tool_call_spans(text, asst_sp)
        a_spans = tool_args_spans(text, tc_sp)
        a_bytes = span_bytes(text, a_spans)
        if a_bytes <= 0 or not offs_list:
            continue
        offs_np = np.asarray(offs_list, dtype=np.int64)
        a_mask = model_output_mask(text, offs_np, a_spans)
        if rank == 0:
            doc_bytes[d_idx] = float(a_bytes)
        S = max(1, seq_len // 2)
        lo, prev = 0, 0
        n_tok = len(ids_list)
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_ids_list = ids_list[lo:hi]
            win_mask_np = a_mask[lo:hi]
            if len(win_ids_list) > sf and bool(win_mask_np[sf:].any()):
                all_win_specs.append((len(win_ids_list), d_idx, sf, win_ids_list, win_mask_np))
            if hi == n_tok:
                break
            prev = hi
            lo += S

    # Sort descending by window length so `all_win_specs[rank::world]` balances GPU work nearly identically!
    all_win_specs.sort(key=lambda x: -x[0])
    my_win_specs = all_win_specs[rank::world]

    # Single shared no_grad trunk pass per window: caches x_mid_last (post-attn of layer L-1) + h_static!
    cached_windows = []
    for (_, d_idx, sf, win_ids_list, win_mask_np) in my_win_specs:
        ids_2d = torch.tensor([win_ids_list], dtype=torch.long, device=device)
        cu_r, max_len_r, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
        cos_r = rope_cos.index_select(0, pos_r)
        sin_r = rope_sin.index_select(0, pos_r)
        ids_1d = ids_2d.reshape(-1)
        lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
        sk_r = (~dk_r) | (ids_1d == eot_id) if eot_id >= 0 else (~dk_r)
        with torch.no_grad():
            pref_last = run_frozen_prefix(
                model, ids_1d, cos_r, sin_r, dk_r, cu_r, max_len_r, s_last, lp_r, sk_r,
            )
            dt = pref_last["dt"]
            x_in = pref_last["x_split"]
            x0_in = pref_last["x0"]
            sk_last = pref_last["skip_for_upper"].get(L - 1)
            sk_mask_last = pref_last["sink_global"] if blk_last.window < 0 else pref_last["sink_loc"]
            u_l, v_l, q_l, k_l = M._PRE(
                x_in, x0_in, sk_last,
                blk_last.resid_scale, blk_last.x0_scale, blk_last.skip_scale, blk_last.input_layernorm,
                blk_last.w_u.weight, blk_last.w_v.weight, blk_last.w_q.weight, blk_last.w_k.weight, blk_last.w_ve.weight,
                blk_last.ve_gate, blk_last.q_norm, blk_last.k_norm,
                blk_last.ss_gain, blk_last.rec_lin, blk_last.rec_log,
                blk_last.holo_logit, blk_last.holo_scale_q, blk_last.holo_scale_k, blk_last.atom_q, blk_last.atom_k, blk_last.k_sink,
                cos_r, sin_r, pref_last["dk_flat"], pref_last["lp_flat"], sk_mask_last,
                blk_last.H, blk_last.KV, blk_last.hd, blk_last.r_dim, blk_last.veg_dim,
                blk_last.do_shift, blk_last.use_holo, blk_last.use_lexmix_v, blk_last.eps,
            )
            av_l = M.gau_varlen_attn(q_l, k_l, v_l, cu_r, max_len_r, blk_last.window)
            x_mid_last = M._POST(
                x_in, u_l, av_l, v_l, blk_last.diag_beta, blk_last.w_o.weight,
                blk_last.post_gau_layernorm, blk_last.KV, blk_last.G_q, blk_last.g_u, blk_last.hd, blk_last.eps,
                blk_last.w_ctw0, blk_last.b_ctw0, blk_last.w_ctw1, blk_last.b_ctw1, blk_last.s_iso,
            )
            if has_last_mlp:
                h_mlp_s = M.rms_norm(x_mid_last, blk_last.mlp_layernorm, blk_last.eps)
                g_s = F.linear(h_mlp_s, blk_last.w_gate.weight.to(dt))
                u_s = F.linear(h_mlp_s, blk_last.w_up.weight.to(dt))
                act_s = (F.silu(g_s.float()) * u_s.float()).to(dt)
                o_s = F.linear(act_s, blk_last.w_down.weight.to(dt))
                x_out_s = x_mid_last + M.rms_norm(o_s, blk_last.post_mlp_layernorm, blk_last.eps)
            else:
                x_out_s = x_mid_last
            h_static = F.rms_norm(x_out_s.float(), (x_out_s.shape[-1],), weight=model.norm, eps=model.c["eps"]).to(dt)
            pref_last["x_mid_last"] = x_mid_last
            pref_last["h_static"] = h_static
        sel_mask = torch.from_numpy(win_mask_np[sf:len(win_ids_list)]).to(device=device, dtype=torch.bool)
        pos_call = PTR.call_positions(
            ids_1d, special_ids["tc_enter"], special_ids["tc_exit"], special_ids["eot"]
        ) if (pointer is not None and special_ids["tc_enter"] >= 0) else None
        cached_windows.append((d_idx, sf, ids_1d, cos_r, sin_r, dk_r, cu_r, max_len_r, lp_r, sk_r, pref_last, sel_mask, pos_call))

    # Measure dense Krause gradient RMS ONLY on final SwiGLU (`w_gate, w_up, w_down`) from cached x_mid_last (<0.5s!)
    grms = {}
    if has_last_mlp:
        p_names = (
            f"layers.{L - 1}.w_gate.weight",
            f"layers.{L - 1}.w_up.weight",
            f"layers.{L - 1}.w_down.weight",
        )
        acc_sq = torch.zeros(3, dtype=torch.float64, device=device)
        acc_cnt = torch.zeros(1, dtype=torch.float64, device=device)
        dt_g = torch.bfloat16 if device.type == "cuda" else torch.float32
        W_head_g = model.lm_head.weight.detach().to(dt_g)
        mlp_ln_g = blk_last.mlp_layernorm.detach()
        post_ln_g = blk_last.post_mlp_layernorm.detach()
        fin_ln_g = model.norm.detach()
        for w_i, (_, _, ids_1d, _, _, _, _, _, _, _, pref_last, _, _) in enumerate(cached_windows[:2]):
            xm = pref_last["x_mid_last"]
            Tw = int(ids_1d.shape[0])
            for s_g in range(0, min(Tw - 1, 2048), 512):
                e_g = min(s_g + 512, Tw - 1)
                if e_g <= s_g:
                    break
                with torch.enable_grad():
                    wg = blk_last.w_gate.weight.detach().to(dt_g).requires_grad_(True)
                    wu = blk_last.w_up.weight.detach().to(dt_g).requires_grad_(True)
                    wd = blk_last.w_down.weight.detach().to(dt_g).requires_grad_(True)
                    hm = M.rms_norm(xm[s_g:e_g].detach(), mlp_ln_g, blk_last.eps)
                    act = (F.silu(F.linear(hm, wg).float()) * F.linear(hm, wu).float()).to(dt_g)
                    xo = xm[s_g:e_g].detach() + M.rms_norm(F.linear(act, wd), post_ln_g, blk_last.eps)
                    hc = F.rms_norm(xo.float(), (xo.shape[-1],), weight=fin_ln_g, eps=model.c["eps"]).to(dt_g)
                    lgc = F.linear(hc, W_head_g).float()
                    loss_g = F.cross_entropy(lgc, ids_1d[s_g + 1 : e_g + 1])
                    gs = torch.autograd.grad(loss_g, (wg, wu, wd))
                with torch.no_grad():
                    for k_i, gt in enumerate(gs):
                        acc_sq[k_i] += float(gt.float().pow(2).mean().item())
                    acc_cnt[0] += 1.0
        if use_ddp:
            dist.all_reduce(acc_sq, op=dist.ReduceOp.SUM)
            dist.all_reduce(acc_cnt, op=dist.ReduceOp.SUM)
        cnt_g = max(1.0, float(acc_cnt.item()))
        grms = {nm: max(1e-6, math.sqrt(float(acc_sq[i].item()) / cnt_g)) for i, nm in enumerate(p_names)}
    kv_eq = 0.0

    # Dominating 8-arm ZERO-ATTENTION-RECOMPUTE grid:
    # static vs 5x Spherical 2TS/3TS Head DynEval (C=64/128/256) vs 2x Zero-KV-Staleness last_mlp+3TS!
    hd_2ts_128 = {
        "enabled": True, "head_mode": "sph_multits", "chunk": 128,
        "eta_ultra": 0.0, "eta_fast": 0.36, "eta_slow": 0.12,
        "dec_fast": 0.085, "dec_slow": 0.006, "max_rel_tan": 0.28,
        "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0,
    }
    hd_3ts_128 = {
        "enabled": True, "head_mode": "sph_multits", "chunk": 128,
        "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14,
        "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30,
        "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0,
    }
    hd_3ts_128_hi = {
        "enabled": True, "head_mode": "sph_multits", "chunk": 128,
        "eta_ultra": 0.46, "eta_fast": 0.44, "eta_slow": 0.18,
        "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.34,
        "gamma_conj": 0.18, "gamma_neg": 1.0, "r0_pow": 1.0,
    }
    hd_3ts_256 = {
        "enabled": True, "head_mode": "sph_multits", "chunk": 256,
        "eta_ultra": 0.42, "eta_fast": 0.40, "eta_slow": 0.16,
        "dec_ultra": 0.30, "dec_fast": 0.075, "dec_slow": 0.006, "max_rel_tan": 0.32,
        "gamma_conj": 0.15, "gamma_neg": 1.0, "r0_pow": 1.0,
    }
    hd_3ts_64 = {
        "enabled": True, "head_mode": "sph_multits", "chunk": 64,
        "eta_ultra": 0.28, "eta_fast": 0.28, "eta_slow": 0.11,
        "dec_ultra": 0.24, "dec_fast": 0.055, "dec_slow": 0.004, "max_rel_tan": 0.28,
        "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0,
    }

    def _mk(name, mode, et, dec, bmode="boundary", cmax=512, wc=2.0, head_dyn=None):
        return {
            "name": name,
            "enabled": True,
            "split_layer": int(s_last),
            "adapt_mode": mode,
            "eta_trunk": float(et),
            "eta_head": 0.0,
            "decay": float(dec),
            "alpha_g": 1.0,
            "max_rel_trunk": 0.05,
            "max_rel_head": 0.15,
            "chunk_max": int(cmax),
            "min_chunk": 64,
            "min_tc_chunk": 16,
            "boundary_mode": bmode,
            "w_call": float(wc),
            "grms": grms,
            "head_dyn": dict(head_dyn) if head_dyn else None,
        }

    candidates = [
        dict(static_cfg, grms=grms),
        _mk("head_2ts_128", "head_only", 0.0, 0.015, head_dyn=hd_2ts_128),
        _mk("head_3ts_128", "head_only", 0.0, 0.015, head_dyn=hd_3ts_128),
        _mk("head_3ts_128_hi", "head_only", 0.0, 0.015, head_dyn=hd_3ts_128_hi),
        _mk("head_3ts_256", "head_only", 0.0, 0.015, head_dyn=hd_3ts_256),
        _mk("head_3ts_64", "head_only", 0.0, 0.015, head_dyn=hd_3ts_64),
    ]
    if has_last_mlp:
        candidates.append(_mk("last_mlp_3e4_3ts", "last_mlp", 3e-4, 0.015, "boundary", 512, 2.0, head_dyn=hd_3ts_128))
        candidates.append(_mk("last_mlp_6e4_3ts", "last_mlp", 6e-4, 0.015, "boundary", 512, 2.0, head_dyn=hd_3ts_128))
    if smoke_mode:
        candidates = [candidates[0], candidates[2], candidates[-1]]

    n_cand = len(candidates)
    doc_bits_raw = torch.zeros((n_cand, n_docs), dtype=torch.float64, device=device)
    doc_bits_ptr = torch.zeros((n_cand, n_docs), dtype=torch.float64, device=device)
    cand_time_t = torch.zeros((n_cand,), dtype=torch.float64, device=device)

    for c_idx, c_cfg in enumerate(candidates):
        if device.type == "cuda":
            torch.cuda.synchronize()
        tc0 = time.perf_counter()
        for (d_idx, sf, ids_1d, cos_r, sin_r, dk_r, cu_r, max_len_r, lp_r, sk_r, pref_last, sel_mask, pos_call) in cached_windows:
            T_w = ids_1d.shape[0]
            if not c_cfg["enabled"]:
                with torch.no_grad():
                    h_full = pref_last["h_static"]
                    lg_raw = F.linear(h_full, model.lm_head.weight.to(h_full.dtype)).float()
            else:
                lg_raw, h_full = run_trunk_tta_window(
                    model, ids_1d, cos_r, sin_r, dk_r, cu_r, max_len_r, lp_r, sk_r,
                    c_cfg, special_ids, prefix_cache=pref_last,
                    head_fisher=head_fisher, role_tbl=role_tbl, bij_lut=bij_lut,
                )
            with torch.no_grad():
                nll_raw = F.cross_entropy(lg_raw[sf - 1 : T_w - 1], ids_1d[sf:T_w], reduction="none") / ln2
                doc_bits_raw[c_idx, d_idx] += float(nll_raw[sel_mask].double().sum().item())
                if pointer is not None and pos_call is not None and len(pos_call) > 0:
                    lg_ptr = lg_raw.clone()
                    st = pointer.prepare(ids_1d, h_full)
                    lg_ptr[pos_call] = pointer(ids_1d, h_full, pos_call, lg_ptr[pos_call], st)
                    nll_ptr = F.cross_entropy(lg_ptr[sf - 1 : T_w - 1], ids_1d[sf:T_w], reduction="none") / ln2
                    doc_bits_ptr[c_idx, d_idx] += float(nll_ptr[sel_mask].double().sum().item())
                    del lg_ptr
                else:
                    doc_bits_ptr[c_idx, d_idx] += float(nll_raw[sel_mask].double().sum().item())
            del lg_raw, h_full
        if device.type == "cuda":
            torch.cuda.synchronize()
        cand_time_t[c_idx] = time.perf_counter() - tc0

    del cached_windows
    if use_ddp:
        dist.all_reduce(doc_bits_raw, op=dist.ReduceOp.SUM)
        dist.all_reduce(doc_bits_ptr, op=dist.ReduceOp.SUM)
        dist.all_reduce(doc_bytes, op=dist.ReduceOp.SUM)
        dist.all_reduce(cand_time_t, op=dist.ReduceOp.MAX)
    cand_time_max = [round(float(x), 2) for x in cand_time_t.cpu().tolist()]
    n_wins_per_gpu = max(1.0, float(len(all_win_specs)) / float(max(1, world)))

    valid_d = doc_bytes > 0
    n_valid = int(valid_d.sum().item())
    total_bytes = float(doc_bytes[valid_d].sum().item())
    if n_valid == 0 or total_bytes <= 0:
        return static_cfg, {"status": "zero_arg_bytes", "cal_s": round(time.perf_counter() - t0, 2)}

    raw_bpb = (doc_bits_raw[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
    ptr_bpb = (doc_bits_ptr[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
    per_doc_ptr = (doc_bits_ptr[:, valid_d] / doc_bytes[valid_d].unsqueeze(0)).cpu().numpy()
    base_ptr_bpb = ptr_bpb[0]

    max_ms_per_win = 1500.0 if device.type == "cuda" else 1e9
    best_idx = 0
    best_gain = 0.0
    best_win_rate = 0.0
    rows = []
    for c_idx, c_cfg in enumerate(candidates):
        gain_ptr = base_ptr_bpb - ptr_bpb[c_idx]
        gain_raw = raw_bpb[0] - raw_bpb[c_idx]
        wins = float(np.mean(per_doc_ptr[c_idx] < per_doc_ptr[0] - 1e-6)) if c_idx > 0 else 0.0
        ms_win = (cand_time_max[c_idx] / n_wins_per_gpu) * 1000.0
        rows.append({
            "name": c_cfg["name"],
            "raw_bpb": round(raw_bpb[c_idx], 6),
            "ptr_bpb": round(ptr_bpb[c_idx], 6),
            "gain_raw": round(gain_raw, 6),
            "gain_ptr": round(gain_ptr, 6),
            "win_rate": round(wins, 3),
            "r0_s": cand_time_max[c_idx],
            "ms_win": round(ms_win, 1),
        })
        if c_idx > 0 and ms_win <= max_ms_per_win and gain_ptr >= 0.00025 and wins >= 0.56 and gain_ptr > best_gain:
            best_idx = c_idx
            best_gain = gain_ptr
            best_win_rate = wins

    chosen = dict(candidates[best_idx])
    if best_idx > 0:
        # Mild shrinkage for generalization to unseen dev repos
        chosen["eta_trunk"] = round(float(chosen["eta_trunk"]) * 0.94, 7)
        chosen["eta_head"] = round(float(chosen["eta_head"]) * 0.94, 7)
        if chosen.get("head_dyn"):
            hd = dict(chosen["head_dyn"])
            for k_lr in ("eta_ultra", "eta_fast", "eta_slow"):
                if k_lr in hd and float(hd[k_lr]) > 0.0:
                    hd[k_lr] = round(float(hd[k_lr]) * 0.94, 6)
            chosen["head_dyn"] = hd
        cau_diff = verify_trunk_tta_causality(
            model, ctok, device, seq_len, chosen, special_ids,
            head_fisher=head_fisher, role_tbl=role_tbl, bij_lut=bij_lut,
        )
        if cau_diff > 8e-4:
            if rank == 0:
                print(f"[trunk_tta] WARNING causal_diff={cau_diff:.3e} > 8e-4; reverting to static", flush=True)
            chosen = dict(static_cfg)
            best_idx = 0
            best_gain = 0.0
    else:
        cau_diff = 0.0

    info = {
        "status": "enabled" if best_idx > 0 else "static_fallback",
        "chosen": chosen["name"],
        "n_docs": n_valid,
        "n_windows": len(all_win_specs),
        "total_bytes": int(round(total_bytes)),
        "kv_eq": round(kv_eq, 6),
        "causal_diff": round(cau_diff, 6),
        "static_raw_bpb": round(raw_bpb[0], 6),
        "static_ptr_bpb": round(base_ptr_bpb, 6),
        "best_ptr_bpb": round(ptr_bpb[best_idx], 6),
        "gain_ptr_bpb": round(best_gain, 6),
        "win_rate": round(best_win_rate, 3),
        "cal_s": round(time.perf_counter() - t0, 2),
        "table": rows,
    }
    if rank == 0:
        print(f"[trunk_tta] cal_s={info['cal_s']}s n_docs={n_valid} n_wins={len(all_win_specs)} kv_eq={kv_eq:.2e} cau={cau_diff:.2e} chosen={chosen['name']}", flush=True)
        for r in rows:
            print(
                f"  [tta_arm] {r['name']:18s} raw={r['raw_bpb']:.5f}({r['gain_raw']:+.5f}) "
                f"ptr={r['ptr_bpb']:.5f}({r['gain_ptr']:+.5f}) wins={r['win_rate']:.2f} r0_s={r['r0_s']:.2f}s ms_win={r['ms_win']:.1f}",
                flush=True,
            )
    return chosen, info
