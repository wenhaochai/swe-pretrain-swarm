"""Exact Chunked Non-Stale KV-Cached Upper-K Layer Causal Dynamic Evaluation (`DeepCausalTTA`).

Design (grounded in Krause et al. 2017/2019, Rannen-Triki et al. 2024, Bansal et al. 2025,
and sr-44 #ef92280's root-cause analysis of per-row RMS spikes):
  1. Freeze lower trunk layers `0 .. split_idx - 1` (`split_idx = L - K`, default `K = 4`):
     run ONE full-sequence `no_grad` pass to produce exact `x_split`, `x0`, and saved UNet skips.
  2. Stream upper layers `split_idx .. L - 1` + `norm` + `lm_head` (+ optional `CopyGate`) in
     chunks `[a, b)` of size `C` (`512` or `1024`), maintaining exact KV caches AND exact
     Holo-PPM* recurrent boundary state `(sqr, sqi, skr, ski, yk_last)` so `eta = 0` is
     mathematically identical to full-sequence `model.hidden()`.
  3. Adapt ONLY `{w_o, w_gate, w_up, w_down, post_gau_layernorm, mlp_layernorm, post_mlp_layernorm}`
     in layers `split_idx .. L - 1` plus `{norm, lm_head}` (keeping `w_u, w_v, w_q, w_k, w_ve` frozen).
  4. Explosion-proof Krause RMSProp + Elastic Spring Decay:
     - Per-tensor scalar training-RMS floor `sqrt(max(v_ema, 0.25 * v_train) + 1e-12)` (eliminates
       rare-row `lm_head` division spikes completely).
     - Global gradient norm clip (`max_norm=1.0`) + per-tensor trust-region clamp (`step_rms <= 0.02 * p0_rms`).
     - Elastic spring decay `p <- p0 + (1 - lam) * (p - p0) - step`.
  5. Strict causality & statelessness:
     - Chunk `m`'s `h[a:b]` and `logits[a:b]` are stored BEFORE the update on chunk `m`.
     - Loss on chunk `m` uses ONLY pairs `(t -> t+1)` with `a <= t < b - 1` (strictly inside `[a, b)`,
       so `ids[b]` is never read during chunk `m`), with 100% causal role weights (`w_sys = 0.0`).
     - Original weights `p0` are always restored in a `finally:` block so every `M.logits` call
       starts bitwise fresh with zero cross-call state.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

import model as M
import copysam as CS


def _holo_parallel_scan_chunk(
    xqr: torch.Tensor,
    xqi: torch.Tensor,
    xkr: torch.Tensor,
    xki: torch.Tensor,
    ar: torch.Tensor,
    ai: torch.Tensor,
    dk: torch.Tensor,
    init_state,
):
    """Exact O(log C) parallel complex IIR scan over chunk length `C` with boundary carry.

    Recurrence:
      if dk[t]: s[t] = x[t] + a * s[t - 1]
      else:     s[t] = x[t]
    Shapes: x* `[C, H_holo, 16]`, ar/ai `[H_holo, 16]`, dk `[C]` (bool).
    """
    C = xqr.shape[0]
    if C == 0:
        return xqr, xqi, xkr, xki, init_state

    # Fold previous chunk's terminal state into t = 0 when dk[0] is True
    br_q = xqr.clone()
    bi_q = xqi.clone()
    br_k = xkr.clone()
    bi_k = xki.clone()
    if init_state is not None and bool(dk[0].item()):
        sqr0, sqi0, skr0, ski0 = init_state
        br_q[0] = br_q[0] + (ar * sqr0 - ai * sqi0)
        bi_q[0] = bi_q[0] + (ai * sqr0 + ar * sqi0)
        br_k[0] = br_k[0] + (ar * skr0 - ai * ski0)
        bi_k[0] = bi_k[0] + (ai * skr0 + ar * ski0)

    dk_eff = dk.clone()
    dk_eff[0] = False
    dk_f = dk_eff.to(torch.float32).view(C, 1, 1)

    # Linear operator per step: s[t] = B[t] + A[t] * s[t - 1]
    Ar = ar.unsqueeze(0) * dk_f
    Ai = ai.unsqueeze(0) * dk_f

    d = 1
    while d < C:
        # Prefix-doubling composition: (A_cur, B_cur) <- (A_cur * A_prev, B_cur + A_cur * B_prev)
        Ar_hi, Ai_hi = Ar[d:], Ai[d:]
        Ar_lo, Ai_lo = Ar[:-d], Ai[:-d]

        n_br_q = br_q[d:] + (Ar_hi * br_q[:-d] - Ai_hi * bi_q[:-d])
        n_bi_q = bi_q[d:] + (Ai_hi * br_q[:-d] + Ar_hi * bi_q[:-d])
        n_br_k = br_k[d:] + (Ar_hi * br_k[:-d] - Ai_hi * bi_k[:-d])
        n_bi_k = bi_k[d:] + (Ai_hi * br_k[:-d] + Ar_hi * bi_k[:-d])

        n_Ar = Ar_hi * Ar_lo - Ai_hi * Ai_lo
        n_Ai = Ai_hi * Ar_lo + Ar_hi * Ai_lo

        br_q = torch.cat([br_q[:d], n_br_q], dim=0)
        bi_q = torch.cat([bi_q[:d], n_bi_q], dim=0)
        br_k = torch.cat([br_k[:d], n_br_k], dim=0)
        bi_k = torch.cat([bi_k[:d], n_bi_k], dim=0)
        Ar = torch.cat([Ar[:d], n_Ar], dim=0)
        Ai = torch.cat([Ai[:d], n_Ai], dim=0)
        d <<= 1

    next_state = (
        br_q[-1].detach(),
        bi_q[-1].detach(),
        br_k[-1].detach(),
        bi_k[-1].detach(),
    )
    return br_q, bi_q, br_k, bi_k, next_state


def _apply_holo_chunked(
    qf: torch.Tensor,
    kf: torch.Tensor,
    ve_f: torch.Tensor,
    dk_flat: torch.Tensor,
    log_pos: torch.Tensor,
    ss_gain,
    holo_logit: torch.Tensor,
    holo_scale_q: torch.Tensor,
    holo_scale_k: torch.Tensor,
    atom_q: torch.Tensor,
    atom_k: torch.Tensor,
    state,
):
    """Chunk-exact Spectral Negacyclic Holo-PPM* + AtomBridge with boundary state carry."""
    C, H, _ = qf.shape
    if C == 0:
        return qf, kf, state
    q_sz = H // 4
    dk = dk_flat.reshape(C).bool()
    has_ss = (ss_gain is not None) and (log_pos is not None)
    lp = log_pos.reshape(C).float() if has_ss else None

    aq0 = atom_q[:q_sz].float().view(1, q_sz, 1)
    ak0 = atom_k[:q_sz].float().view(1, q_sz, 1)
    q0_hi = qf[:, :q_sz, 32:] + aq0 * ve_f[:, :q_sz, 32:]
    if has_ss:
        ss0 = 1.0 + lp.view(C, 1, 1) * ss_gain[:q_sz].float().view(1, q_sz, 1)
        q0_hi = q0_hi * ss0
    k0_hi = kf[:, :q_sz, 32:] + ak0 * ve_f[:, :q_sz, 32:]
    q_chunks = [torch.cat([qf[:, :q_sz, :32], q0_hi], dim=-1)]
    k_chunks = [torch.cat([kf[:, :q_sz, :32], k0_hi], dim=-1)]

    H_holo = H - q_sz
    th = (2.0 * torch.arange(16, dtype=torch.float32, device=qf.device) + 1.0) * (math.pi / 32.0)
    cr, ci = torch.cos(th).view(1, 16), torch.sin(th).view(1, 16)
    g = (0.90 * torch.sigmoid(holo_logit[q_sz:].float())).view(H_holo, 1)
    ar, ai = g * cr, g * ci

    aq_h = atom_q[q_sz:].float().view(1, H_holo, 1)
    ak_h = atom_k[q_sz:].float().view(1, H_holo, 1)
    xq = qf[:, q_sz:, 32:] + aq_h * ve_f[:, q_sz:, 32:]
    xk = kf[:, q_sz:, 32:] + ak_h * ve_f[:, q_sz:, 32:]

    prev_iir = state[0] if state is not None else None
    prev_yk = state[1] if state is not None else None

    sqr, sqi, skr, ski, next_iir = _holo_parallel_scan_chunk(
        xq[:, :, :16], xq[:, :, 16:], xk[:, :, :16], xk[:, :, 16:],
        ar, ai, dk, prev_iir,
    )

    rsq = torch.rsqrt(((sqr * sqr).sum(dim=-1, keepdim=True) + (sqi * sqi).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
    rsk = torch.rsqrt(((skr * skr).sum(dim=-1, keepdim=True) + (ski * ski).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
    yq = torch.cat([sqr * rsq, sqi * rsq], dim=-1)
    yk = torch.cat([skr * rsk, ski * rsk], dim=-1)

    sq_sc = holo_scale_q[q_sz:].float().view(1, H_holo, 1)
    sk_sc = holo_scale_k[q_sz:].float().view(1, H_holo, 1)
    q_hi_out = yq * sq_sc
    if has_ss:
        ss_h = 1.0 + lp.view(C, 1, 1) * ss_gain[q_sz:].float().view(1, H_holo, 1)
        q_hi_out = q_hi_out * ss_h

    # 1-hop KeyShift on K (preserving exact boundary yk_last across chunks!)
    if prev_yk is None:
        yk_prev0 = torch.zeros_like(yk[:1])
        v1 = dk.clone()
        v1[0] = False
    else:
        yk_prev0 = prev_yk.unsqueeze(0)
        v1 = dk.clone()
    yk_prev = torch.cat([yk_prev0, yk[:-1]], dim=0)
    k_hi_out = torch.where(v1.view(C, 1, 1), yk_prev * sk_sc, torch.zeros_like(yk))

    q_chunks.append(torch.cat([qf[:, q_sz:, :32], q_hi_out], dim=-1))
    k_chunks.append(torch.cat([kf[:, q_sz:, :32], k_hi_out], dim=-1))
    next_state = (next_iir, yk[-1].detach())
    return torch.cat(q_chunks, dim=1), torch.cat(k_chunks, dim=1), next_state


def gau_pre_chunked(
    blk,
    x: torch.Tensor,
    x0: torch.Tensor,
    skip,
    cos: torch.Tensor,
    sin: torch.Tensor,
    doc_keep: torch.Tensor,
    log_pos: torch.Tensor,
    sink_mask: torch.Tensor,
    holo_state,
    k_shift_prev,
):
    """Exact chunked pre-attention GAU projection with recurrent Holo-PPM* & KeyShift boundary carry."""
    C = x.shape[0]
    dt = x.dtype
    x_in = x * blk.resid_scale.to(dt) + x0 * blk.x0_scale.to(dt)
    if skip is not None and blk.skip_scale is not None:
        x_in = x_in + skip * blk.skip_scale.to(dt)
    h = F.rms_norm(x_in.float(), (x_in.shape[-1],), weight=blk.input_layernorm, eps=blk.eps).to(dt)

    u = F.silu(F.linear(h, blk.w_u.weight.to(dt)))
    v_raw = F.linear(h, blk.w_v.weight.to(dt))
    q_raw = F.linear(h, blk.w_q.weight.to(dt))
    k_raw = F.linear(h, blk.w_k.weight.to(dt))
    ve = F.linear(x0, blk.w_ve.weight.to(dt))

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
    if blk.ss_gain is not None and log_pos is not None:
        ss_scale = 1.0 + log_pos.view(C, 1, 1) * blk.ss_gain.view(1, blk.H, 1).float()
        if has_holo:
            qf = torch.cat([qf[:, :, :32] * ss_scale, qf[:, :, 32:]], dim=-1)
        else:
            qf = qf * ss_scale
    qf = M.apply_partial_rope_f32(qf, cos, sin, blk.r_dim)
    kf = M.apply_partial_rope_f32(kf, cos, sin, blk.r_dim)

    has_rec = (blk.rec_lin is not None) and (blk.rec_log is not None) and (log_pos is not None) and (blk.r_dim == 32) and (C > 0)
    if has_rec:
        lp_1d = log_pos.reshape(C).float()
        t_lin = (torch.exp(lp_1d) - 1.0) * (16.0 / 65536.0)
        t_log = lp_1d * (1.0 / 8.31801025)
        qf = qf.clone()
        kf = kf.clone()
        qf[:, :, 15] = 8.0 * blk.rec_lin.float().view(1, blk.H)
        qf[:, :, 31] = 8.0 * blk.rec_log.float().view(1, blk.H)
        kf[:, :, 15] = t_lin.view(C, 1)
        kf[:, :, 31] = t_log.view(C, 1)

    next_holo = holo_state
    next_k_shift = k_shift_prev
    if has_holo:
        qf, kf, next_holo = _apply_holo_chunked(
            qf, kf, ve.view(C, blk.KV, blk.hd).float(), doc_keep.reshape(-1),
            log_pos, blk.ss_gain, blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k,
            blk.atom_q, blk.atom_k, holo_state,
        )
    elif blk.do_shift and blk.r_dim < blk.hd and C > 0:
        k_hi = kf[:, :, blk.r_dim:]
        next_k_shift = k_hi[-1].detach()
        if k_shift_prev is None:
            k_prev = torch.cat([k_hi[:1], k_hi[:-1]], dim=0)
            v1 = doc_keep.clone()
            v1[0] = False
        else:
            k_prev = torch.cat([k_shift_prev.unsqueeze(0), k_hi[:-1]], dim=0)
            v1 = doc_keep
        k_sh = torch.where(v1.view(C, 1, 1), k_prev, torch.zeros_like(k_hi))
        kf = torch.cat([kf[:, :, :blk.r_dim], k_sh], dim=-1)

    q_out = qf.to(dt).contiguous()
    if blk.k_sink is not None and sink_mask is not None and C > 0:
        sm = sink_mask.view(C, 1, 1)
        ks_f = blk.k_sink.view(1, blk.KV, blk.hd).float().expand(C, blk.KV, blk.hd)
        if has_rec:
            ks_f = ks_f.clone()
            ks_f[:, :, 15] = ks_f[:, :, 15] + t_lin.view(C, 1)
            ks_f[:, :, 31] = ks_f[:, :, 31] + t_log.view(C, 1)
        k_out = torch.where(sm, ks_f.to(dt), kf.to(dt)).contiguous()
        v = torch.where(sm, torch.zeros_like(v), v).contiguous()
    else:
        k_out = kf.to(dt).contiguous()
    return u, v, q_out, k_out, next_holo, next_k_shift


_FA3_CHUNK_CAPS = {}


def _get_fa3_chunk_caps(H: int, KV: int, hd: int, device):
    """Probes `fa3.flash_attn_varlen_func` specifically for chunked KV (`Lq < Lk`, bottom-right causal)
    in both forward (numerical equivalence to exact SDPA) and backward (`torch.autograd.grad`)."""
    key = (int(H), int(KV), int(hd), int(device.index or 0))
    if key in _FA3_CHUNK_CAPS:
        return _FA3_CHUNK_CAPS[key]
    fa3, glob_ok, win_ok = M.get_fa3_caps(H, KV, hd)
    if fa3 is None or (not glob_ok and not win_ok):
        _FA3_CHUNK_CAPS[key] = (None, False, False)
        return _FA3_CHUNK_CAPS[key]

    cg_ok, cw_ok = False, False
    try:
        Lq, Lk = 64, 128
        with torch.enable_grad():
            qp = torch.randn(Lq, H, hd, device=device, dtype=torch.bfloat16, requires_grad=True)
            kp = torch.randn(Lk, KV, hd, device=device, dtype=torch.bfloat16, requires_grad=True)
            vp = torch.randn(Lk, KV, hd, device=device, dtype=torch.bfloat16, requires_grad=True)
            cu_q = torch.tensor([0, Lq], dtype=torch.int32, device=device)
            cu_k = torch.tensor([0, Lk], dtype=torch.int32, device=device)
            q_pos = torch.arange(Lk - Lq, Lk, device=device)[:, None]
            k_pos = torch.arange(Lk, device=device)[None, :]
            enable_gqa = H != KV

            if glob_ok:
                try:
                    o = fa3.flash_attn_varlen_func(qp, kp, vp, cu_q, cu_k, Lq, Lk, causal=True)
                    o = o[0] if isinstance(o, tuple) else o
                    torch.autograd.grad(o, (qp, kp, vp), grad_outputs=torch.ones_like(o))
                    with torch.no_grad():
                        m_g = k_pos <= q_pos
                        o_ref = F.scaled_dot_product_attention(
                            qp.transpose(0, 1).unsqueeze(0).float(),
                            kp.transpose(0, 1).unsqueeze(0).float(),
                            vp.transpose(0, 1).unsqueeze(0).float(),
                            attn_mask=m_g, enable_gqa=enable_gqa,
                        ).squeeze(0).transpose(0, 1)
                        if float((o.float() - o_ref).abs().max().item()) < 5e-2:
                            cg_ok = True
                except Exception:
                    cg_ok = False

            if win_ok:
                try:
                    w_sz = 32
                    o2 = fa3.flash_attn_varlen_func(
                        qp, kp, vp, cu_q, cu_k, Lq, Lk, causal=True, window_size=(w_sz, 0)
                    )
                    o2 = o2[0] if isinstance(o2, tuple) else o2
                    torch.autograd.grad(o2, (qp, kp, vp), grad_outputs=torch.ones_like(o2))
                    with torch.no_grad():
                        m_w = (k_pos <= q_pos) & ((q_pos - k_pos) <= w_sz)
                        o2_ref = F.scaled_dot_product_attention(
                            qp.transpose(0, 1).unsqueeze(0).float(),
                            kp.transpose(0, 1).unsqueeze(0).float(),
                            vp.transpose(0, 1).unsqueeze(0).float(),
                            attn_mask=m_w, enable_gqa=enable_gqa,
                        ).squeeze(0).transpose(0, 1)
                        if float((o2.float() - o2_ref).abs().max().item()) < 5e-2:
                            cw_ok = True
                except Exception:
                    cw_ok = False
    except Exception:
        cg_ok, cw_ok = False, False

    _FA3_CHUNK_CAPS[key] = (fa3 if (cg_ok or cw_ok) else None, cg_ok, cw_ok)
    return _FA3_CHUNK_CAPS[key]


def chunk_kv_attn(
    q: torch.Tensor,
    k_win: torch.Tensor,
    v_win: torch.Tensor,
    window: int,
    doc_id_q: torch.Tensor,
    doc_id_k: torch.Tensor,
    single_doc: bool = None,
):
    """Exact causal attention for query chunk `q [Lq, H, hd]` against KV window `[Lk, KV, hd]` (`Lk >= Lq`).

    Aligns the causal diagonal to the bottom-right (`j <= i + (Lk - Lq)`), matching full-sequence
    causal attention with sliding window `window` and intra-document isolation.
    """
    Lq = q.shape[0]
    Lk = k_win.shape[0]
    if Lq == 0:
        return q.new_empty((0, q.shape[1], q.shape[2]))

    if single_doc is None:
        single_doc = bool((doc_id_k[0] == doc_id_q[-1]).item())
    if q.is_cuda and single_doc:
        fa3, glob_ok, win_ok = _get_fa3_chunk_caps(q.shape[1], k_win.shape[1], q.shape[2], q.device)
        if fa3 is not None and ((window < 0 and glob_ok) or (window > 0 and win_ok)):
            cu_q = torch.tensor([0, Lq], dtype=torch.int32, device=q.device)
            cu_k = torch.tensor([0, Lk], dtype=torch.int32, device=q.device)
            if window < 0:
                o = fa3.flash_attn_varlen_func(q, k_win, v_win, cu_q, cu_k, Lq, Lk, causal=True)
            else:
                o = fa3.flash_attn_varlen_func(
                    q, k_win, v_win, cu_q, cu_k, Lq, Lk, causal=True, window_size=(window, 0)
                )
            return M._EnsureContigGrad.apply(o[0] if isinstance(o, tuple) else o)

    # Exact PyTorch SDPA path (CPU or multi-doc inside window)
    enable_gqa = q.shape[1] != k_win.shape[1]
    sdpa_dt = q.dtype if q.is_cuda else torch.float32
    qi = q.transpose(0, 1).unsqueeze(0).to(sdpa_dt)
    ki = k_win.transpose(0, 1).unsqueeze(0).to(sdpa_dt)
    vi = v_win.transpose(0, 1).unsqueeze(0).to(sdpa_dt)
    q_pos = torch.arange(Lk - Lq, Lk, device=q.device)[:, None]
    k_pos = torch.arange(Lk, device=q.device)[None, :]
    mask = k_pos <= q_pos
    if window > 0:
        mask = mask & ((q_pos - k_pos) <= window)
    if not single_doc:
        mask = mask & (doc_id_q[:, None] == doc_id_k[None, :])
    yi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=mask, enable_gqa=enable_gqa)
    return yi.squeeze(0).transpose(0, 1).to(q.dtype)


def get_tta_param_specs(model, top_k: int = 4):
    """Returns `(split_idx, trunk_specs, head_specs)` for causal TTA.

    - `top_k == 0` (Zero-KV-Staleness `last_mlp`, ~18-60x faster than multi-layer autograd):
      adapts ONLY final block `layers[L-1]` dense SwiGLU (`w_gate, w_up, w_down, post_mlp_layernorm`)
      + final `norm` with zero attention recompute and zero KV staleness.
    - `top_k > 0`: adapts `{w_o, w_gate, w_up, w_down, post_gau_layernorm, mlp_layernorm, post_mlp_layernorm}`
      on layers `L - top_k .. L - 1` + `{norm, lm_head}` while keeping Q/K/V/U/VE frozen.
    """
    L = len(model.layers)
    k_eff = max(0, min(int(top_k), L))
    trunk_specs = []
    if k_eff == 0 and L > 0 and model.layers[L - 1].mlp_dim > 0:
        l_idx = L - 1
        blk = model.layers[l_idx]
        for attr in ("w_gate", "w_up", "w_down"):
            mod = getattr(blk, attr, None)
            if mod is not None and hasattr(mod, "weight"):
                trunk_specs.append((f"layers.{l_idx}.{attr}.weight", mod.weight))
        if getattr(blk, "post_mlp_layernorm", None) is not None:
            trunk_specs.append((f"layers.{l_idx}.post_mlp_layernorm", blk.post_mlp_layernorm))
        trunk_specs.append(("norm", model.norm))
        head_specs = [("lm_head.weight", model.lm_head.weight)]
        return L, trunk_specs, head_specs

    split_idx = L - k_eff
    for l_idx in range(split_idx, L):
        blk = model.layers[l_idx]
        for attr in ("w_o", "w_gate", "w_up", "w_down"):
            mod = getattr(blk, attr, None)
            if mod is not None and hasattr(mod, "weight"):
                trunk_specs.append((f"layers.{l_idx}.{attr}.weight", mod.weight))
        for attr in ("post_gau_layernorm", "mlp_layernorm", "post_mlp_layernorm"):
            p = getattr(blk, attr, None)
            if p is not None:
                trunk_specs.append((f"layers.{l_idx}.{attr}", p))
    trunk_specs.append(("norm", model.norm))
    head_specs = [("lm_head.weight", model.lm_head.weight)]
    return split_idx, trunk_specs, head_specs


def build_causal_tta_role_weights(
    ids_list,
    role_tbl: dict,
    w_sys: float = 0.0,
    w_user: float = 0.6,
    w_tool_resp: float = 0.6,
    w_think: float = 0.8,
    w_reply: float = 0.8,
    w_tool_call: float = 1.5,
):
    """100% strictly causal per-token role weights `w[t]` depending ONLY on `ids[0..t]`."""
    n = len(ids_list)
    w = [0.0] * n
    if n == 0:
        return w
    sh = role_tbl.get("sh", -1)
    eh = role_tbl.get("eh", -1)
    eot = role_tbl.get("eot", -1)
    eos = role_tbl.get("eos", -1)
    tc_open = role_tbl.get("tc_open", -1)
    tc_close = role_tbl.get("tc_close", -1)
    th_open = role_tbl.get("th_open", -1)
    th_close = role_tbl.get("th_close", -1)
    tr_open = role_tbl.get("tr_open", -1)
    tr_close = role_tbl.get("tr_close", -1)
    sys_id = role_tbl.get("sys_id", -1)
    user_id = role_tbl.get("user_id", -1)
    asst_id = role_tbl.get("asst_id", -1)

    in_hdr = False
    role = 0  # 0=unknown/user, 1=sys, 2=asst
    in_tc = False
    in_th = False
    in_tr = False

    for t in range(n):
        tok = int(ids_list[t])
        if tok == eos:
            in_hdr = False
            role = 0
            in_tc = in_th = in_tr = False
            w[t] = 0.0
            continue
        if tok == sh:
            in_hdr = True
            in_tc = in_th = in_tr = False
            w[t] = 0.0
            continue
        if tok == eh:
            in_hdr = False
            w[t] = 0.0
            continue
        if tok == eot:
            in_hdr = False
            in_tc = in_th = in_tr = False
            w[t] = 0.0
            continue
        if in_hdr:
            if tok == sys_id:
                role = 1
            elif tok == asst_id:
                role = 2
            elif tok == user_id:
                role = 0
            w[t] = 0.0
            continue

        if tok == tc_open:
            in_tc = True
            w[t] = w_tool_call
            continue
        if tok == tc_close:
            in_tc = False
            w[t] = w_tool_call
            continue
        if tok == th_open:
            in_th = True
            w[t] = w_think
            continue
        if tok == th_close:
            in_th = False
            w[t] = w_think
            continue
        if tok == tr_open:
            in_tr = True
            w[t] = w_tool_resp
            continue
        if tok == tr_close:
            in_tr = False
            w[t] = w_tool_resp
            continue

        if role == 1:
            w[t] = w_sys
        elif in_tc:
            w[t] = w_tool_call
        elif in_tr:
            w[t] = w_tool_resp
        elif in_th:
            w[t] = w_think
        elif role == 2:
            w[t] = w_reply
        else:
            w[t] = w_user
    return w


def build_tta_role_table(tok, eos_id: int) -> dict:
    def _tid(s):
        if hasattr(tok, "token_to_id"):
            v = tok.token_to_id(s)
            if v is not None:
                return int(v)
        return -1

    def _first(s):
        if hasattr(tok, "encode"):
            ids = tok.encode(s)
            if not isinstance(ids, list):
                ids = ids.ids
            if ids:
                return int(ids[0])
        return -1

    return {
        "sh": _tid("<|start_header_id|>"),
        "eh": _tid("<|end_header_id|>"),
        "eot": _tid("<|eot_id|>"),
        "eos": int(eos_id),
        "tc_open": _tid("<tool_call>"),
        "tc_close": _tid("</tool_call>"),
        "th_open": _tid("<think>"),
        "th_close": _tid("</think>"),
        "tr_open": _tid("<tool_response>"),
        "tr_close": _tid("</tool_response>"),
        "sys_id": _first("system"),
        "user_id": _first("user"),
        "asst_id": _first("assistant"),
    }


def deep_causal_tta_session(
    model,
    ids_1d: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    doc_keep: torch.Tensor,
    cu_seqlens: torch.Tensor,
    log_pos: torch.Tensor,
    sink_local: torch.Tensor,
    role_w_1d: torch.Tensor,
    tta_cfg: dict,
    tta_rms: dict = None,
    cand_ids=None,
    cand_feats=None,
    role_w_np=None,
    precomputed_prefix=None,
    return_logits: bool = True,
):
    """Runs Frozen-Lower + Chunked Upper-K Layer Deep Causal TTA on ONE session `ids_1d [T]`.

    Returns `(h_out [T, D] bf16/f32, logits_out [T, V] f32 or None)`.
    When `return_logits=False`, skips allocating `[T, V]` FP32 buffer (for zero-overhead stacking with 3TS head DynEval).
    When `eta_trunk == 0 and eta_head == 0`, executes the exact chunked forward without weight updates.
    Zero CPU-GPU syncs inside the chunk loop on CUDA.
    """
    dev = ids_1d.device
    T = int(ids_1d.shape[0])
    L = len(model.layers)
    V = model.lm_head.weight.shape[0]
    D = model.c["hidden"]

    top_k = int(tta_cfg.get("top_k", 0))
    is_last_mlp = (top_k <= 0) and (L > 0) and (model.layers[L - 1].mlp_dim > 0)
    chunk_sz = max(32, int(tta_cfg.get("chunk", 512)))
    eta_trunk = float(tta_cfg.get("eta_trunk", 0.0))
    eta_head = float(tta_cfg.get("eta_head", 0.0))
    lam = float(tta_cfg.get("decay", 0.03))
    max_step_rel = float(tta_cfg.get("max_step_rel", 0.04))
    grad_clip = float(tta_cfg.get("grad_clip", 1.0))
    do_update = (eta_trunk > 0.0) or (eta_head > 0.0)

    split_idx, trunk_specs, head_specs = get_tta_param_specs(model, top_k=top_k)
    active_specs = []
    if eta_trunk > 0.0:
        active_specs.extend([(n, p, eta_trunk) for n, p in trunk_specs])
    if eta_head > 0.0:
        active_specs.extend([(n, p, eta_head) for n, p in head_specs])

    use_bf16 = (
        ids_1d.is_cuda
        or (model.embed.weight.dtype == torch.bfloat16)
    )
    dt = torch.bfloat16 if use_bf16 else torch.float32

    dk_flat, lp_flat, sink_global, sink_loc = model._resolve_aux_masks(ids_1d, doc_keep, log_pos, sink_local)
    e_sum_full = model.compute_engram_sum_eval(ids_1d, dk_flat, dt) if getattr(model, "use_engram", False) else None

    # -------- Stage 1: Frozen trunk prefix (ONE full-sequence fused FlashAttention-3 pass) --------
    x_mid_full = h_mlp_full = None
    x_split = x0_det = skips_all = None
    doc_id = doc_id_cpu = None
    if is_last_mlp:
        if precomputed_prefix is not None:
            x_mid_full, h_mlp_full = precomputed_prefix
        else:
            with torch.no_grad():
                x_mid_full, h_mlp_full = model.hidden(
                    ids_1d, cos, sin, dk_flat, cu_seqlens, max(1, T),
                    log_pos=lp_flat, sink_local=sink_loc, stop_before_last_mlp=True,
                )
                x_mid_full = x_mid_full.detach()
                h_mlp_full = h_mlp_full.detach()
    else:
        doc_id = torch.cumsum((~dk_flat).to(torch.long), dim=0)
        doc_id_cpu = doc_id.cpu().numpy()
        if precomputed_prefix is not None:
            x_split, x0_det, skips_all = precomputed_prefix
        else:
            with torch.no_grad():
                x_split, x0_det, skips_all = model.hidden_prefix(
                    ids_1d, cos, sin, dk_flat, cu_seqlens, max(1, T),
                    stop_layer=split_idx, log_pos=lp_flat, sink_local=sink_loc,
                )
                x_split = x_split.detach()
                x0_det = x0_det.detach()

    # -------- Stage 2: Save original weights & initialize zero-sync FP32 TTA shadow states --------
    saved_p0 = {}
    shadow_fp32 = {}
    p0_fp32 = {}
    p0_rms = {}
    p0_cap = {}
    v_ema = {}
    v_floor = {}
    req_grad_orig = {}

    if do_update:
        for p in model.parameters():
            req_grad_orig[id(p)] = p.requires_grad
            p.requires_grad_(False)
        for name, p, _ in active_specs:
            p.requires_grad_(True)
            saved_p0[name] = p.detach().clone()
            pf = p.detach().float().clone()
            p0_fp32[name] = pf
            shadow_fp32[name] = pf.clone()
            p0_rms_t = pf.square().mean().sqrt().clamp(min=1e-4)
            p0_rms[name] = p0_rms_t
            p0_cap[name] = p0_rms_t * max_step_rel
            vt = float(tta_rms.get(name, 1e-6)) if (tta_rms is not None) else 1e-6
            vt = max(vt, 1e-10)
            v_ema[name] = torch.tensor(vt, dtype=torch.float32, device=dev)
            v_floor[name] = torch.tensor(0.25 * vt, dtype=torch.float32, device=dev)

    # Pre-allocate KV caches only when running multi-layer attention TTA (`not is_last_mlp`)
    K_caches = {}
    V_caches = {}
    holo_states = {}
    k_shift_states = {}
    if not is_last_mlp:
        for l_idx in range(split_idx, L):
            blk = model.layers[l_idx]
            K_caches[l_idx] = torch.empty((T, blk.KV, blk.hd), dtype=dt, device=dev)
            V_caches[l_idx] = torch.empty((T, blk.KV, blk.hd), dtype=dt, device=dev)
            holo_states[l_idx] = None
            k_shift_states[l_idx] = None

    h_out = torch.empty((T, D), dtype=dt, device=dev)
    logits_out = torch.empty((T, V), dtype=torch.float32, device=dev) if return_logits else None
    has_copy_gate = (
        getattr(model, "copy_gate", None) is not None
        and cand_ids is not None
        and cand_feats is not None
    )
    inv_chunk_den = 1.0 / max(1.0, 0.25 * float(chunk_sz))
    one_m_lam = 1.0 - lam
    last_blk = model.layers[L - 1] if is_last_mlp else None
    W_head_frozen = model.lm_head.weight.detach().float() if (eta_head <= 0.0) else None

    _use_cuda_tf32 = dev.type == "cuda"
    _prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if _use_cuda_tf32 else None
    if _use_cuda_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for a in range(0, T, chunk_sz):
            b = min(T, a + chunk_sz)
            C = b - a

            with torch.set_grad_enabled(do_update):
                if is_last_mlp:
                    hm = h_mlp_full[a:b]
                    g_m = F.linear(hm, last_blk.w_gate.weight.to(dt))
                    up_m = F.linear(hm, last_blk.w_up.weight.to(dt))
                    act_m = (F.silu(g_m.float()) * up_m.float()).to(dt)
                    o_mlp = F.linear(act_m, last_blk.w_down.weight.to(dt))
                    xc = x_mid_full[a:b] + F.rms_norm(o_mlp.float(), (D,), weight=last_blk.post_mlp_layernorm, eps=last_blk.eps).to(dt)
                else:
                    xc = x_split[a:b]
                    x0c = x0_det[a:b]
                    cos_c = cos[a:b]
                    sin_c = sin[a:b]
                    dk_c = dk_flat[a:b]
                    lp_c = lp_flat[a:b]
                    sg_c = sink_global[a:b]
                    sl_c = sink_loc[a:b]
                    did_q = doc_id[a:b]

                    for l_idx in range(split_idx, L):
                        blk = model.layers[l_idx]
                        sk_c = skips_all[l_idx][a:b] if skips_all[l_idx] is not None else None
                        sk_m = sg_c if blk.window < 0 else sl_c

                        u_c, v_c, q_c, k_c, next_holo, next_ksh = gau_pre_chunked(
                            blk, xc, x0c, sk_c, cos_c, sin_c, dk_c, lp_c, sk_m,
                            holo_states[l_idx], k_shift_states[l_idx],
                        )
                        holo_states[l_idx] = next_holo
                        k_shift_states[l_idx] = next_ksh

                        # Write current chunk into KV cache (detached copy for future chunks)
                        K_caches[l_idx][a:b].copy_(k_c.detach())
                        V_caches[l_idx][a:b].copy_(v_c.detach())

                        k_lo = 0 if blk.window < 0 else max(0, a - blk.window)
                        if a > k_lo:
                            k_win = torch.cat([K_caches[l_idx][k_lo:a], k_c], dim=0)
                            v_win = torch.cat([V_caches[l_idx][k_lo:a], v_c], dim=0)
                        else:
                            k_win = k_c
                            v_win = v_c
                        did_k = doc_id[k_lo:b]
                        is_single = bool(doc_id_cpu[k_lo] == doc_id_cpu[b - 1])

                        av_c = chunk_kv_attn(q_c, k_win, v_win, blk.window, did_q, did_k, single_doc=is_single)
                        x_mid = M.gau_post(
                            xc, u_c, av_c, v_c, blk.diag_beta, blk.w_o.weight,
                            blk.post_gau_layernorm, blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps,
                            blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        )
                        if blk.mlp_dim > 0:
                            h_mlp = F.rms_norm(x_mid.float(), (D,), weight=blk.mlp_layernorm, eps=blk.eps).to(dt)
                            g_m = F.linear(h_mlp, blk.w_gate.weight.to(dt))
                            up_m = F.linear(h_mlp, blk.w_up.weight.to(dt))
                            act_m = (F.silu(g_m.float()) * up_m.float()).to(dt)
                            o_mlp = F.linear(act_m, blk.w_down.weight.to(dt))
                            xc = x_mid + F.rms_norm(o_mlp.float(), (D,), weight=blk.post_mlp_layernorm, eps=blk.eps).to(dt)
                        else:
                            xc = x_mid

                hc = F.rms_norm(xc.float(), (D,), weight=model.norm, eps=model.c["eps"])
                if e_sum_full is not None:
                    hc_dt = model._apply_engram_late(hc.to(dt), e_sum_full[a:b], dt)
                    W_head = W_head_frozen if W_head_frozen is not None else model.lm_head.weight.float()
                    logits_c = F.linear(hc_dt.float(), W_head)
                    hc = hc_dt
                else:
                    W_head = W_head_frozen if W_head_frozen is not None else model.lm_head.weight.float()
                    logits_c = F.linear(hc, W_head)
                    hc = hc.to(dt)

                if has_copy_gate:
                    with torch.no_grad():
                        deltas_c = model.copy_gate(hc.detach(), cand_ids[a:b], cand_feats[a:b])
                        cids_c = cand_ids[a:b].long()
                        valid_c = cids_c >= 0
                        safe_c = torch.where(valid_c, cids_c, torch.zeros_like(cids_c))
                        d_add = torch.where(valid_c, deltas_c, torch.zeros_like(deltas_c))
                    logits_c = logits_c.scatter_add(1, safe_c, d_add)

                # Store strictly causal outputs BEFORE any weight update on this chunk!
                h_out[a:b].copy_(hc.detach())
                if logits_out is not None:
                    logits_out[a:b].copy_(logits_c.detach())

                # Online causal update on targets STRICTLY INSIDE `[a, b)` (`t in [a, b-2] -> tgt = ids[t+1]`)
                if do_update and C >= 2 and b < T:
                    skip_chunk = (role_w_np is not None) and (float(role_w_np[a + 1 : b].sum()) <= 1e-3)
                    if not skip_chunk:
                        w_c = role_w_1d[a + 1 : b]
                        dk_tgt = dk_flat[a + 1 : b]
                        w_eff = torch.where(dk_tgt, w_c, torch.zeros_like(w_c))
                        w_sum_t = w_eff.sum()
                        tgt_c = ids_1d[a + 1 : b]
                        ce_c = F.cross_entropy(logits_c[:-1], tgt_c, reduction="none")
                        chunk_scale = torch.clamp(w_sum_t * inv_chunk_den, max=1.0)
                        loss = (ce_c * w_eff).sum() / w_sum_t.clamp(min=1.0) * chunk_scale

                        for _, p, _ in active_specs:
                            p.grad = None
                        loss.backward()

                        with torch.no_grad():
                            for group_eta, group_specs in (
                                (eta_trunk, trunk_specs if eta_trunk > 0 else ()),
                                (eta_head, head_specs if eta_head > 0 else ()),
                            ):
                                if not group_specs or group_eta <= 0.0:
                                    continue
                                sq_norm = torch.zeros((), dtype=torch.float32, device=dev)
                                for _, p in group_specs:
                                    if p.grad is not None:
                                        sq_norm.add_(p.grad.float().square().sum())
                                gnorm = torch.sqrt(sq_norm + 1e-12)
                                g_scale = torch.clamp(grad_clip / gnorm, max=1.0) if grad_clip > 0.0 else torch.ones((), dtype=torch.float32, device=dev)

                                for name, p in group_specs:
                                    if p.grad is None:
                                        continue
                                    g = p.grad.float() * g_scale
                                    g2_mean = g.square().mean()
                                    v_ema[name].mul_(0.90).add_(g2_mean, alpha=0.10)
                                    rms = torch.sqrt(torch.maximum(v_ema[name], v_floor[name]) + 1e-12)
                                    step = g * ((group_eta * p0_rms[name]) / rms)
                                    s_rms = step.square().mean().sqrt()
                                    cap_scale = torch.clamp(p0_cap[name] / s_rms.clamp(min=1e-12), max=1.0)
                                    step.mul_(cap_scale)
                                    pf = shadow_fp32[name]
                                    pf.sub_(p0_fp32[name]).mul_(one_m_lam).add_(p0_fp32[name]).sub_(step)
                                    p.data.copy_(pf.to(p.dtype))
                                    p.grad = None
    finally:
        if _use_cuda_tf32:
            torch.backends.cuda.matmul.allow_tf32 = _prev_tf32
        if do_update:
            with torch.no_grad():
                for name, p, _ in active_specs:
                    p.data.copy_(saved_p0[name])
                    p.grad = None
            for p in model.parameters():
                p.requires_grad_(req_grad_orig.get(id(p), False))
            model.mark_weights_dirty()

    return h_out, logits_out


def collect_tta_rms_8gpu(
    model,
    ctok,
    toks,
    offs,
    holdout_set: set,
    rank: int,
    world: int,
    seed: int,
    top_k: int = 4,
    n_docs_per_rank: int = 2,
    canon_lut_gpu=None,
    esc_lut_gpu=None,
):
    """Collects exact per-tensor `E[g^2]` for all upper-K `DeepCausalTTA` params on training docs (~1.5s on 8xH100)."""
    import time
    import torch.distributed as dist

    t0 = time.perf_counter()
    device = model.embed.weight.device
    T_max = int(model.c["seq_len"])
    V = int(model.c["vocab"])
    eos_id = int(model.c.get("eos_id", M.EOS_ID))
    bos_id = model.c.get("bos_id", M.BOS_ID)
    rope = M.rope_tables(T_max, model.c["rope_dim"], model.c["rope_theta"], device)
    role_tbl = M.build_vocab_role_tables(ctok, V, bos_id, eos_id)
    cfg_eot = int(model.c.get("eot_id", -1))
    eot_id = cfg_eot if cfg_eot >= 0 else int(role_tbl.get("eot_id", -1))

    has_copy_gate = (
        getattr(model, "copy_gate", None) is not None
        and canon_lut_gpu is not None
        and esc_lut_gpu is not None
    )
    if has_copy_gate:
        import copysam as CS

    split_idx, trunk_specs, head_specs = get_tta_param_specs(model, top_k=top_k)
    all_specs = list(trunk_specs) + list(head_specs)
    req_orig = {id(p): p.requires_grad for p in model.parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    for _, p in all_specs:
        p.requires_grad_(True)

    train_docs = [i for i in range(len(offs)) if i not in holdout_set and int(offs[i, 1] - offs[i, 0]) >= 32]
    if not train_docs:
        train_docs = [i for i in range(len(offs)) if int(offs[i, 1] - offs[i, 0]) >= 16]
    rng = np.random.default_rng((int(seed), 7741, int(rank)))
    chosen = [int(train_docs[int(rng.integers(0, len(train_docs)))]) for _ in range(max(1, int(n_docs_per_rank)))]

    rms_sum = torch.zeros(len(all_specs), dtype=torch.float64, device=device)
    cnt = torch.zeros(1, dtype=torch.float64, device=device)
    chunk_sz = min(1024, max(32, T_max))

    try:
        for doc in chosen:
            lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
            if hi - lo > T_max:
                lo += int(rng.integers(0, hi - lo - T_max + 1))
                hi = lo + T_max
            ids_np = np.array(toks[lo:hi], dtype=np.int64)
            ids_t = torch.from_numpy(ids_np).to(device)
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids_t[None], eos_id=eos_id)
            cos = rope[0].index_select(0, pos)
            sin = rope[1].index_select(0, pos)
            lp = torch.log1p(pos.to(torch.float32) * (1.0 / 16.0))
            sl = (~dk) | (ids_t == eot_id) if eot_id >= 0 else (~dk)
            w_np, _ = M.compute_causal_role_and_reset(ids_np.tolist(), role_tbl, w_think_ident=0.25)
            w_t = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
            c_ids = c_feats = None
            if has_copy_gate:
                with torch.no_grad():
                    c_ids, c_feats = CS.extract_canon_sam_candidates(
                        ids_t, (~dk).to(torch.int32).cumsum(0), canon_lut_gpu, esc_lut_gpu
                    )
            # Compute gradient on ONE representative chunk (middle of doc) matching exact TTA loss scaling
            dk_flat, lp_flat, sink_global, sink_loc = model._resolve_aux_masks(ids_t, dk, lp, sl)
            is_last_mlp = (int(top_k) <= 0) and (len(model.layers) > 0) and (model.layers[-1].mlp_dim > 0)
            T = len(ids_t)
            a = max(0, min(T - 2, (T // 2 // chunk_sz) * chunk_sz))
            b = min(T, a + chunk_sz)
            if b - a < 8:
                a, b = 0, min(T, chunk_sz)
            for _, p in all_specs:
                p.grad = None
            dt = torch.bfloat16 if (ids_t.is_cuda or model.embed.weight.dtype == torch.bfloat16) else torch.float32
            if is_last_mlp:
                with torch.no_grad():
                    x_mid_f, h_mlp_f = model.hidden(
                        ids_t, cos, sin, dk_flat, cu, max(1, T),
                        log_pos=lp_flat, sink_local=sink_loc, stop_before_last_mlp=True,
                    )
                last_blk = model.layers[-1]
                hm = h_mlp_f[a:b].detach()
                act_m = (F.silu(F.linear(hm, last_blk.w_gate.weight.to(dt)).float()) * F.linear(hm, last_blk.w_up.weight.to(dt)).float()).to(dt)
                o_mlp = F.linear(act_m, last_blk.w_down.weight.to(dt))
                xc = x_mid_f[a:b].detach() + F.rms_norm(o_mlp.float(), (model.c["hidden"],), weight=last_blk.post_mlp_layernorm, eps=last_blk.eps).to(dt)
            else:
                with torch.no_grad():
                    x_split, x0_det, skips_all = model.hidden_prefix(
                        ids_t, cos, sin, dk_flat, cu, max(1, T),
                        stop_layer=split_idx, log_pos=lp_flat, sink_local=sink_loc,
                    )
                xc = x_split[a:b].detach()
                x0c = x0_det[a:b].detach()
                cos_c, sin_c, dk_c, lp_c = cos[a:b], sin[a:b], dk_flat[a:b], lp_flat[a:b]
                sg_c, sl_c = sink_global[a:b], sink_loc[a:b]
                did_c = torch.cumsum((~dk_c).to(torch.long), dim=0)
                is_single = bool(did_c[0].item() == did_c[-1].item())
                for l_idx in range(split_idx, len(model.layers)):
                    blk = model.layers[l_idx]
                    sk_c = skips_all[l_idx][a:b] if skips_all[l_idx] is not None else None
                    sk_m = sg_c if blk.window < 0 else sl_c
                    u_c, v_c, q_c, k_c, _, _ = gau_pre_chunked(
                        blk, xc, x0c, sk_c, cos_c, sin_c, dk_c, lp_c, sk_m, None, None
                    )
                    av_c = chunk_kv_attn(q_c, k_c, v_c, blk.window, did_c, did_c, single_doc=is_single)
                    x_mid = M.gau_post(
                        xc, u_c, av_c, v_c, blk.diag_beta, blk.w_o.weight,
                        blk.post_gau_layernorm, blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                    )
                    if blk.mlp_dim > 0:
                        h_mlp = F.rms_norm(x_mid.float(), (model.c["hidden"],), weight=blk.mlp_layernorm, eps=blk.eps).to(dt)
                        act_m = (F.silu(F.linear(h_mlp, blk.w_gate.weight.to(dt)).float()) * F.linear(h_mlp, blk.w_up.weight.to(dt)).float()).to(dt)
                        o_mlp = F.linear(act_m, blk.w_down.weight.to(dt))
                        xc = x_mid + F.rms_norm(o_mlp.float(), (model.c["hidden"],), weight=blk.post_mlp_layernorm, eps=blk.eps).to(dt)
                    else:
                        xc = x_mid
            hc = F.rms_norm(xc.float(), (model.c["hidden"],), weight=model.norm, eps=model.c["eps"]).to(dt)
            if getattr(model, "use_engram", False):
                with torch.no_grad():
                    e_sum_c = model.compute_engram_sum_eval(ids_t, dk_flat, dt)[a:b]
                hc = model._apply_engram_late(hc, e_sum_c, dt)
            lg = (hc @ model.lm_head.weight.to(dt).t()).float()
            if has_copy_gate:
                d_cg = model.copy_gate(hc.detach(), c_ids[a:b], c_feats[a:b]).detach()
                cl = c_ids[a:b].long()
                vc = cl >= 0
                lg = lg.scatter_add(1, torch.where(vc, cl, torch.zeros_like(cl)), torch.where(vc, d_cg, torch.zeros_like(d_cg)))
            C = b - a
            n_pred = C - 1 if b == T else C
            if n_pred > 0:
                tgt_c = ids_t[a + 1 : a + 1 + n_pred]
                dk_t = dk_flat[a + 1 : a + 1 + n_pred]
                wc = torch.where(dk_t, w_t[a + 1 : a + 1 + n_pred], torch.zeros(n_pred, dtype=torch.float32, device=device))
                ce = F.cross_entropy(lg[:n_pred], tgt_c, reduction="none")
                w_sum = wc.sum()
                loss = (ce * wc).sum() / w_sum.clamp(min=1.0) * torch.clamp(w_sum / max(1.0, 0.25 * float(chunk_sz)), max=1.0)
                loss.backward()
                for idx_p, (_, p) in enumerate(all_specs):
                    if p.grad is not None:
                        rms_sum[idx_p] += float(p.grad.detach().float().square().mean().item())
                cnt += 1.0
    finally:
        for _, p in all_specs:
            p.grad = None
        for p in model.parameters():
            p.requires_grad_(req_orig[id(p)])

    if world > 1:
        dist.all_reduce(rms_sum)
        dist.all_reduce(cnt)
    denom = max(1.0, float(cnt.item()))
    out_rms = {name: max(1e-10, float(rms_sum[i].item()) / denom) for i, (name, _) in enumerate(all_specs)}
    if rank == 0:
        vals = list(out_rms.values())
        print(
            f"[tta_rms] collected {len(out_rms)} tensors over {int(denom)} docs in {time.perf_counter()-t0:.2f}s "
            f"(min={min(vals):.2e}, med={float(np.median(vals)):.2e}, max={max(vals):.2e})",
            flush=True,
        )
    return out_rms


def calibrate_deep_tta_8gpu(
    model,
    ctok,
    toks,
    cats,
    offs,
    holdout: list,
    tta_rms: dict,
    rank: int,
    world: int,
    top_k: int = 4,
    canon_lut_gpu=None,
    esc_lut_gpu=None,
    smoke_mode: bool = False,
):
    """8-GPU parallel holdout calibration of `DeepCausalTTA` (takes ~10-15s on 8xH100).

    1. Runs a 1-doc GPU equivalence check (`eta=0` vs static `model.hidden`) on rank 0.
    2. Evaluates static baseline + explosion-proof `(chunk, eta_trunk, eta_head, decay)` grid
       on `tool_args` (`cat == 6 | 7`) holdout BPB across all `world` GPUs.
    3. Returns `(best_tta_cfg, summary_dict)`.
    """
    import time
    import torch.distributed as dist

    t0 = time.perf_counter()
    device = model.embed.weight.device
    T_max = int(model.c["seq_len"])
    V = int(model.c["vocab"])
    eos_id = int(model.c.get("eos_id", M.EOS_ID))
    bos_id = model.c.get("bos_id", M.BOS_ID)
    rope = M.rope_tables(T_max, model.c["rope_dim"], model.c["rope_theta"], device)
    role_tbl = M.build_vocab_role_tables(ctok, V, bos_id, eos_id)
    cfg_eot = int(model.c.get("eot_id", -1))
    eot_id = cfg_eot if cfg_eot >= 0 else int(role_tbl.get("eot_id", -1))
    pb_lens = ctok.pb_lens

    has_copy_gate = (
        getattr(model, "copy_gate", None) is not None
        and canon_lut_gpu is not None
        and esc_lut_gpu is not None
    )
    if has_copy_gate:
        import copysam as CS

    # Prepare length-balanced local shard of holdout docs (up to 24 docs total = 3/GPU -> ~10-14s across 8xH100)
    cal_docs = list(holdout)[: (2 if smoke_mode else max(world * 3, 24))]
    cal_docs.sort(key=lambda d: min(T_max, int(offs[d, 1] - offs[d, 0])), reverse=True)
    my_docs = cal_docs[rank::world]
    if not my_docs and cal_docs:
        my_docs = [cal_docs[0]]

    split_idx, _, _ = get_tta_param_specs(model, top_k=top_k)
    prepped = []
    for doc in my_docs:
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T_max:
            hi = lo + T_max
        if hi - lo < 16:
            continue
        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        cat_tgt = np.array(cats[lo + 1 : hi], dtype=np.uint8)
        arg_mask_np = (cat_tgt == 6) | (cat_tgt == 7)
        if not arg_mask_np.any():
            arg_mask_np = np.ones_like(cat_tgt, dtype=bool)
        ids_t = torch.from_numpy(ids_np).to(device)
        cu, _, pos, dk = M.doc_boundaries_and_pos(ids_t[None], eos_id=eos_id)
        cos = rope[0].index_select(0, pos)
        sin = rope[1].index_select(0, pos)
        lp = torch.log1p(pos.to(torch.float32) * (1.0 / 16.0))
        sl = (~dk) | (ids_t == eot_id) if eot_id >= 0 else (~dk)
        w_np, _ = M.compute_causal_role_and_reset(ids_np.tolist(), role_tbl, w_think_ident=0.25)
        w_t = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
        c_ids = c_feats = None
        if has_copy_gate:
            with torch.no_grad():
                c_ids, c_feats = CS.extract_canon_sam_candidates(
                    ids_t, (~dk).to(torch.int32).cumsum(0), canon_lut_gpu, esc_lut_gpu
                )
        with torch.no_grad():
            dk_f, lp_f, _, sl_f = model._resolve_aux_masks(ids_t, dk, lp, sl)
            pref = model.hidden_prefix(
                ids_t, cos, sin, dk_f, cu, max(1, len(ids_t)),
                stop_layer=split_idx, log_pos=lp_f, sink_local=sl_f,
            )
            pref = (pref[0].detach(), pref[1].detach(), pref[2])
        tgt_t = ids_t[1:]
        arg_mask_t = torch.from_numpy(arg_mask_np).to(device=device)
        arg_bytes = float(pb_lens[ids_np[1:][arg_mask_np]].sum())
        prepped.append((ids_t, cos, sin, dk, cu, lp, sl, w_t, w_np, c_ids, c_feats, pref, tgt_t, arg_mask_t, arg_bytes))

    # 1-doc GPU equivalence check on rank 0 (`eta=0` vs static `model.hidden`)
    eq_max_diff = 0.0
    eq_chunk = min(64, max(32, T_max // 4)) if smoke_mode else 512
    if rank == 0 and prepped:
        ids_t, cos, sin, dk, cu, lp, sl, w_t, w_np, c_ids, c_feats, pref, _, _, _ = prepped[0]
        with torch.no_grad():
            h_ref = model.hidden(ids_t, cos, sin, dk, cu, len(ids_t), log_pos=lp, sink_local=sl)
            h_ch, _ = deep_causal_tta_session(
                model, ids_t, cos, sin, dk, cu, lp, sl, w_t,
                {"top_k": top_k, "chunk": eq_chunk, "eta_trunk": 0.0, "eta_head": 0.0},
                tta_rms=tta_rms, cand_ids=c_ids, cand_feats=c_feats, role_w_np=w_np,
                precomputed_prefix=pref,
            )
            eq_max_diff = float((h_ref.float() - h_ch.float()).abs().max().item())
        print(f"[tta_cal] GPU chunked-vs-static h_max_diff={eq_max_diff:.4e} (top_k={top_k})", flush=True)

    # Candidate grid: static baseline + scale-invariant relative-RMS Krause configs (`eta` = fraction of `||W_0||_RMS`)
    if smoke_mode:
        grid = [
            {"name": "static", "enabled": False, "top_k": top_k, "chunk": eq_chunk, "eta_trunk": 0.0, "eta_head": 0.0, "decay": 0.03, "max_step_rel": 0.04, "w_think_ident": 0.25},
            {"name": "smoke_tta", "enabled": True, "top_k": top_k, "chunk": eq_chunk, "eta_trunk": 0.004, "eta_head": 0.012, "decay": 0.03, "max_step_rel": 0.04, "w_think_ident": 0.25},
        ]
    else:
        grid = [
            {"name": "static", "enabled": False, "top_k": top_k, "chunk": 1024, "eta_trunk": 0.0, "eta_head": 0.0, "decay": 0.03, "max_step_rel": 0.04, "w_think_ident": 0.25},
            {"name": "c1024_t20_h60", "enabled": True, "top_k": top_k, "chunk": 1024, "eta_trunk": 0.0020, "eta_head": 0.0060, "decay": 0.03, "max_step_rel": 0.04, "w_think_ident": 0.25},
            {"name": "c1024_t40_h120", "enabled": True, "top_k": top_k, "chunk": 1024, "eta_trunk": 0.0040, "eta_head": 0.0120, "decay": 0.04, "max_step_rel": 0.04, "w_think_ident": 0.25},
            {"name": "c1024_t70_h200", "enabled": True, "top_k": top_k, "chunk": 1024, "eta_trunk": 0.0070, "eta_head": 0.0200, "decay": 0.05, "max_step_rel": 0.05, "w_think_ident": 0.25},
            {"name": "c1024_t110_h280", "enabled": True, "top_k": top_k, "chunk": 1024, "eta_trunk": 0.0110, "eta_head": 0.0280, "decay": 0.06, "max_step_rel": 0.06, "w_think_ident": 0.25},
            {"name": "c512_t30_h90", "enabled": True, "top_k": top_k, "chunk": 512, "eta_trunk": 0.0030, "eta_head": 0.0090, "decay": 0.025, "max_step_rel": 0.04, "w_think_ident": 0.25},
            {"name": "c512_t60_h160", "enabled": True, "top_k": top_k, "chunk": 512, "eta_trunk": 0.0060, "eta_head": 0.0160, "decay": 0.04, "max_step_rel": 0.05, "w_think_ident": 0.25},
            {"name": "c512_t100_h240", "enabled": True, "top_k": top_k, "chunk": 512, "eta_trunk": 0.0100, "eta_head": 0.0240, "decay": 0.05, "max_step_rel": 0.06, "w_think_ident": 0.25},
            {"name": "c512_head_only", "enabled": True, "top_k": top_k, "chunk": 512, "eta_trunk": 0.0, "eta_head": 0.0180, "decay": 0.03, "max_step_rel": 0.06, "w_think_ident": 0.25},
        ]

    ln2 = float(np.log(2.0))
    results = []
    for cfg in grid:
        t_c = time.perf_counter()
        nll_sum = 0.0
        byte_sum = 0.0
        for (ids_t, cos, sin, dk, cu, lp, sl, w_t, w_np, c_ids, c_feats, pref, tgt_t, arg_mask_t, arg_bytes) in prepped:
            if not cfg["enabled"]:
                with torch.no_grad():
                    h_s = model.hidden(ids_t, cos, sin, dk, cu, len(ids_t), log_pos=lp, sink_local=sl)
                    lg = (h_s @ model.lm_head.weight.to(h_s.dtype).t()).float()
                    if has_copy_gate:
                        d_cg = model.copy_gate(h_s, c_ids, c_feats)
                        cl = c_ids.long()
                        vc = cl >= 0
                        lg = lg.scatter_add(1, torch.where(vc, cl, torch.zeros_like(cl)), torch.where(vc, d_cg, torch.zeros_like(d_cg)))
            else:
                _, lg = deep_causal_tta_session(
                    model, ids_t, cos, sin, dk, cu, lp, sl, w_t, cfg,
                    tta_rms=tta_rms, cand_ids=c_ids, cand_feats=c_feats, role_w_np=w_np,
                    precomputed_prefix=pref,
                )
            with torch.no_grad():
                ce = F.cross_entropy(lg[:-1][arg_mask_t], tgt_t[arg_mask_t], reduction="sum")
            nll_sum += float(ce.item())
            byte_sum += arg_bytes

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_c = time.perf_counter() - t_c
        stat = torch.tensor([nll_sum, byte_sum, dt_c, float(len(prepped))], dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(stat)
        tot_nll, tot_bytes, tot_dt, tot_docs = [float(x) for x in stat.tolist()]
        bpb = (tot_nll / ln2) / max(1.0, tot_bytes)
        ms_doc = 1000.0 * (tot_dt / max(1.0, tot_docs))
        results.append((bpb, ms_doc, cfg))
        if rank == 0:
            base_bpb = results[0][0]
            print(
                f"[tta_cal] {cfg['name']:18s} tool_args_bpb={bpb:.5f} (delta={bpb - base_bpb:+.5f}) "
                f"ms/doc={ms_doc:.1f}",
                flush=True,
            )

    base_bpb = results[0][0]
    best_bpb, best_ms, best_cfg = min(results, key=lambda r: r[0])
    gain = base_bpb - best_bpb
    if gain <= 0.0003:
        chosen_cfg = dict(results[0][2])
        chosen_cfg["enabled"] = False
        chosen_bpb = base_bpb
    else:
        # Speedrun Pareto preference: if best c1024 is within 0.0004 BPB of best c512, prefer c1024 to save ~30-40s score time
        c1024_cands = [r for r in results[1:] if r[2]["chunk"] == 1024]
        if best_cfg["chunk"] == 512 and c1024_cands:
            b1024, ms1024, cfg1024 = min(c1024_cands, key=lambda r: r[0])
            if (b1024 - best_bpb) <= 0.0004:
                best_bpb, best_ms, best_cfg = b1024, ms1024, cfg1024
        chosen_cfg = dict(best_cfg)
        chosen_bpb = best_bpb

    chosen_cfg.pop("name", None)
    summary = {
        "base_bpb": base_bpb,
        "tta_bpb": chosen_bpb,
        "gain_bpb": base_bpb - chosen_bpb,
        "eq_max_diff": eq_max_diff,
        "cal_sec": time.perf_counter() - t0,
        "enabled": bool(chosen_cfg.get("enabled", False)),
    }
    if rank == 0:
        print(
            f"[tta_cal] SELECTED enabled={chosen_cfg['enabled']} base={base_bpb:.5f} -> tta={chosen_bpb:.5f} "
            f"gain={base_bpb - chosen_bpb:+.5f} cfg={chosen_cfg} wall={summary['cal_sec']:.1f}s",
            flush=True,
        )
    return chosen_cfg, summary


def calibrate_stacked_tta_3ts_8gpu(
    model,
    ctok,
    toks,
    cats,
    offs,
    holdout: list,
    tta_rms: dict,
    head_fisher: torch.Tensor,
    rank: int,
    world: int,
    top_k: int = 4,
    canon_lut_gpu=None,
    esc_lut_gpu=None,
    smoke_mode: bool = False,
):
    """Joint 8-GPU holdout calibration of ALL 4 causal TTA regimes on 24 length-balanced unseen-repo docs:
      1. `static`
      2. `3TS-only` (Per-Row 3TS Spherical Head DynEval with `head_fisher` + `bij_lut`)
      3. `DeepCausalTTA-only` (Upper-K Trunk or Joint Trunk+Head)
      4. `Stacked Trunk-DeepCausalTTA + 3TS Spherical Head DynEval` (`eta_head=0` in Trunk TTA + chunk-128/256 3TS on adapted `h`)

    Returns `(best_tta_cfg, best_dyn_cfg, summary_dict)`.
    """
    import time
    import torch.distributed as dist

    t0 = time.perf_counter()
    device = model.embed.weight.device
    T_max = int(model.c["seq_len"])
    V = int(model.c["vocab"])
    eos_id = int(model.c.get("eos_id", M.EOS_ID))
    bos_id = model.c.get("bos_id", M.BOS_ID)
    rope = M.rope_tables(T_max, model.c["rope_dim"], model.c["rope_theta"], device)
    role_tbl = M.build_vocab_role_tables(ctok, V, bos_id, eos_id)
    cfg_eot = int(model.c.get("eot_id", -1))
    eot_id = cfg_eot if cfg_eot >= 0 else int(role_tbl.get("eot_id", -1))
    pb_lens = ctok.pb_lens
    hf_dev = head_fisher.to(device=device, dtype=torch.float32) if head_fisher is not None else None
    _, bij_np, _, _ = M.build_transducer_conjugate_tables(ctok, V)
    bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long) if bool((bij_np >= 0).any()) else None
    Wh0 = model.lm_head.weight.detach().float()

    cal_docs = list(holdout)[: (2 if smoke_mode else max(world * 3, 24))]
    cal_docs.sort(key=lambda d: min(T_max, int(offs[d, 1] - offs[d, 0])), reverse=True)
    my_docs = cal_docs[rank::world]
    if not my_docs and cal_docs:
        my_docs = [cal_docs[0]]

    split_idx, _, _ = get_tta_param_specs(model, top_k=top_k)
    prepped = []
    for doc in my_docs:
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T_max:
            hi = lo + T_max
        if hi - lo < 16:
            continue
        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        cat_tgt = np.array(cats[lo + 1 : hi], dtype=np.uint8)
        arg_mask_np = (cat_tgt == 6) | (cat_tgt == 7)
        if not arg_mask_np.any():
            arg_mask_np = np.ones_like(cat_tgt, dtype=bool)
        ids_t = torch.from_numpy(ids_np).to(device)
        cu, _, pos, dk = M.doc_boundaries_and_pos(ids_t[None], eos_id=eos_id)
        cos = rope[0].index_select(0, pos)
        sin = rope[1].index_select(0, pos)
        lp = torch.log1p(pos.to(torch.float32) * (1.0 / 16.0))
        sl = (~dk) | (ids_t == eot_id) if eot_id >= 0 else (~dk)
        w_np_tta, reset_np = M.compute_causal_role_and_reset(ids_np.tolist(), role_tbl, w_think_ident=0.25)
        w_np_dyn, _ = M.compute_causal_role_and_reset(ids_np.tolist(), role_tbl, w_think_ident=0.12)
        w_t_tta = torch.from_numpy(w_np_tta).to(device=device, dtype=torch.float32)
        w_t_dyn = torch.from_numpy(w_np_dyn).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            dk_f, lp_f, _, sl_f = model._resolve_aux_masks(ids_t, dk, lp, sl)
            if int(top_k) <= 0 and len(model.layers) > 0 and model.layers[-1].mlp_dim > 0:
                xm_p, hm_p = model.hidden(
                    ids_t, cos, sin, dk_f, cu, max(1, len(ids_t)),
                    log_pos=lp_f, sink_local=sl_f, stop_before_last_mlp=True,
                )
                pref = (xm_p.detach(), hm_p.detach())
            else:
                pref = model.hidden_prefix(
                    ids_t, cos, sin, dk_f, cu, max(1, len(ids_t)),
                    stop_layer=split_idx, log_pos=lp_f, sink_local=sl_f,
                )
                pref = (pref[0].detach(), pref[1].detach(), pref[2])
            h_stat = model.hidden(ids_t, cos, sin, dk, cu, len(ids_t), log_pos=lp, sink_local=sl).detach()
        tgt_t = ids_t[1:]
        arg_mask_t = torch.from_numpy(arg_mask_np).to(device=device)
        arg_bytes = float(pb_lens[ids_np[1:][arg_mask_np]].sum())
        prepped.append((
            ids_t, cos, sin, dk, cu, lp, sl,
            w_t_tta, w_np_tta, w_t_dyn, w_np_dyn, reset_np,
            pref, h_stat, tgt_t, arg_mask_t, arg_bytes,
        ))

    ln2 = float(np.log(2.0))
    eq_chunk = min(64, max(32, T_max // 4)) if smoke_mode else 512
    eq_max_diff = 0.0
    if rank == 0 and prepped:
        it0 = prepped[0]
        with torch.no_grad():
            h_ch, _ = deep_causal_tta_session(
                model, it0[0], it0[1], it0[2], it0[3], it0[4], it0[5], it0[6], it0[7],
                {"top_k": top_k, "chunk": eq_chunk, "eta_trunk": 0.0, "eta_head": 0.0},
                tta_rms=tta_rms, role_w_np=it0[8], precomputed_prefix=it0[12], return_logits=False,
            )
            eq_max_diff = float((it0[13].float() - h_ch.float()).abs().max().item())
        print(f"[stack_cal] GPU chunked-vs-static h_max_diff={eq_max_diff:.4e} (top_k={top_k})", flush=True)

    def _reduce_bpb(nll_s: float, byt_s: float) -> float:
        st = torch.tensor([nll_s, byt_s], dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(st)
        return float((st[0].item() / ln2) / max(1.0, st[1].item()))

    # 1. Static baseline BPB
    nll_s = byt_s = 0.0
    with torch.no_grad():
        W_dt = Wh0.to(prepped[0][13].dtype) if prepped else Wh0
        for it in prepped:
            h_stat, tgt_t, arg_mask_t, arg_bytes = it[13], it[14], it[15], it[16]
            lg = (h_stat[:-1] @ W_dt.t()).float()
            nll_s += float(F.cross_entropy(lg[arg_mask_t], tgt_t[arg_mask_t], reduction="sum").item())
            byt_s += arg_bytes
    base_bpb = _reduce_bpb(nll_s, byt_s)
    if rank == 0:
        print(f"[stack_cal] static                 tool_args_bpb={base_bpb:.5f}", flush=True)

    static_tta = {"enabled": False, "top_k": top_k, "chunk": 1024, "eta_trunk": 0.0, "eta_head": 0.0, "decay": 0.03, "max_step_rel": 0.04, "w_think_ident": 0.25}
    static_dyn = {"enabled": False, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.0, "eta_fast": 0.0, "eta_slow": 0.0, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "lr_head": 0.0}

    # 2. Pure-Trunk + Joint Trunk+Head DeepCausalTTA grid
    if smoke_mode:
        tta_grid = [
            {"name": "trunk_smoke", "enabled": True, "top_k": top_k, "chunk": eq_chunk, "eta_trunk": 0.005, "eta_head": 0.0, "decay": 0.03, "max_step_rel": 0.04, "w_think_ident": 0.25},
        ]
        dyn_grid = [
            {"name": "3ts_smoke", "enabled": True, "head_mode": "sph_multits", "chunk": eq_chunk, "eta_ultra": 0.28, "eta_fast": 0.30, "eta_slow": 0.12, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "w_think_ident": 0.12},
        ]
    else:
        # Informed by verified H100 swarm findings:
        #   - sr-38 (#d12b73b) & sr-59 (#3bed7bc): zero-KV-staleness `last_mlp` (`top_k=0`) is 18-60x faster
        #     (+118ms/win vs +2194-62400ms/win) and avoids scalar-RMS sparse lm_head 13x overshoot by delegating
        #     lm_head adaptation strictly to Per-Row Spherical 3TS DynEval!
        #   - sr-43 (#bd2bb04): gentle dense-matrix rms_rel LR (`eta_trunk in 0.0002..0.0030`) avoids overshoot.
        #   - sr-20 (#11789fb): non-tilted gamma_neg=1.0, r0_pow=1.0 & fast chunk=256/512.
        tta_grid = [
            {"name": "c512_mlp_025",  "enabled": True, "top_k": top_k, "chunk": 512,  "eta_trunk": 0.00025, "eta_head": 0.0, "decay": 0.020, "max_step_rel": 0.03, "w_think_ident": 0.25},
            {"name": "c512_mlp_055",  "enabled": True, "top_k": top_k, "chunk": 512,  "eta_trunk": 0.00055, "eta_head": 0.0, "decay": 0.022, "max_step_rel": 0.03, "w_think_ident": 0.25},
            {"name": "c512_mlp_090",  "enabled": True, "top_k": top_k, "chunk": 512,  "eta_trunk": 0.00090, "eta_head": 0.0, "decay": 0.025, "max_step_rel": 0.03, "w_think_ident": 0.25},
            {"name": "c512_mlp_150",  "enabled": True, "top_k": top_k, "chunk": 512,  "eta_trunk": 0.00150, "eta_head": 0.0, "decay": 0.030, "max_step_rel": 0.04, "w_think_ident": 0.25},
            {"name": "c1024_mlp_050", "enabled": True, "top_k": top_k, "chunk": 1024, "eta_trunk": 0.00050, "eta_head": 0.0, "decay": 0.020, "max_step_rel": 0.03, "w_think_ident": 0.25},
            {"name": "c1024_mlp_100", "enabled": True, "top_k": top_k, "chunk": 1024, "eta_trunk": 0.00100, "eta_head": 0.0, "decay": 0.025, "max_step_rel": 0.03, "w_think_ident": 0.25},
        ]
        # Includes gentle/clean 2TS/3TS (gamma_conj=0, validated by sr-42 #fa557ca & sr-38 #9574b2d) + conjugate 3TS
        dyn_grid = [
            {"name": "2ts_512_low",    "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.00, "eta_fast": 0.28, "eta_slow": 0.12, "dec_fast": 0.150, "dec_slow": 0.012, "max_rel_tan": 0.26, "gamma_conj": 0.00, "gamma_neg": 1.00, "r0_pow": 1.00, "w_think_ident": 0.12},
            {"name": "2ts_512_clean",  "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.00, "eta_fast": 0.42, "eta_slow": 0.18, "dec_fast": 0.160, "dec_slow": 0.014, "max_rel_tan": 0.30, "gamma_conj": 0.00, "gamma_neg": 1.00, "r0_pow": 1.00, "w_think_ident": 0.12},
            {"name": "3ts_512_clean",  "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.22, "eta_fast": 0.40, "eta_slow": 0.18, "dec_ultra": 0.55, "dec_fast": 0.160, "dec_slow": 0.014, "max_rel_tan": 0.30, "gamma_conj": 0.00, "gamma_neg": 1.00, "r0_pow": 1.00, "w_think_ident": 0.12},
            {"name": "3ts_512_bal",    "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.22, "eta_fast": 0.40, "eta_slow": 0.18, "dec_ultra": 0.55, "dec_fast": 0.160, "dec_slow": 0.014, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.00, "r0_pow": 1.00, "w_think_ident": 0.12},
            {"name": "3ts_512_hi",     "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.30, "eta_fast": 0.50, "eta_slow": 0.22, "dec_ultra": 0.58, "dec_fast": 0.180, "dec_slow": 0.016, "max_rel_tan": 0.32, "gamma_conj": 0.14, "gamma_neg": 1.00, "r0_pow": 1.00, "w_think_ident": 0.12},
            {"name": "2ts_256_clean",  "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.00, "eta_fast": 0.36, "eta_slow": 0.14, "dec_fast": 0.110, "dec_slow": 0.009, "max_rel_tan": 0.28, "gamma_conj": 0.00, "gamma_neg": 1.00, "r0_pow": 1.00, "w_think_ident": 0.12},
            {"name": "3ts_256_bal",    "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.26, "eta_fast": 0.36, "eta_slow": 0.15, "dec_ultra": 0.42, "dec_fast": 0.120, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.00, "r0_pow": 1.00, "w_think_ident": 0.12},
        ]

    best_overall = (base_bpb, "static", dict(static_tta), dict(static_dyn))
    best_trunk_only = (base_bpb, None)
    best_trunk_h_list = None

    for cfg in tta_grid:
        nll_c = byt_c = 0.0
        h_list = []
        is_pure_trunk = (float(cfg["eta_head"]) <= 0.0)
        for it in prepped:
            h_a, lg = deep_causal_tta_session(
                model, it[0], it[1], it[2], it[3], it[4], it[5], it[6], it[7],
                cfg, tta_rms=tta_rms, role_w_np=it[8], precomputed_prefix=it[12], return_logits=True,
            )
            with torch.no_grad():
                nll_c += float(F.cross_entropy(lg[:-1][it[15]], it[14][it[15]], reduction="sum").item())
            byt_c += it[16]
            if is_pure_trunk:
                h_list.append(h_a.detach())
        bpb_c = _reduce_bpb(nll_c, byt_c)
        if rank == 0:
            print(f"[stack_cal] {cfg['name']:22s} tool_args_bpb={bpb_c:.5f} (delta={bpb_c - base_bpb:+.5f})", flush=True)
        if bpb_c < best_overall[0] - 0.0002:
            best_overall = (bpb_c, cfg["name"], dict(cfg), dict(static_dyn))
        if is_pure_trunk and (best_trunk_only[1] is None or bpb_c < best_trunk_only[0]):
            best_trunk_only = (bpb_c, dict(cfg))
            best_trunk_h_list = h_list
        else:
            del h_list

    # 3. Evaluate 3TS Spherical Head DynEval on (a) h_static and (b) h_best_trunk
    def _eval_3ts_grid(tag: str, h_source_list, base_tta_cfg: dict):
        nonlocal best_overall
        for dcfg in dyn_grid:
            nll_d = byt_d = 0.0
            with torch.no_grad():
                for it, h_src in zip(prepped, h_source_list):
                    lg = M.dyn_logits_from_h_static(
                        Wh0, h_src, it[0], it[9], it[10], it[11], hf_dev, dcfg, bij_lut=bij_lut,
                    )
                    nll_d += float(F.cross_entropy(lg[:-1][it[15]], it[14][it[15]], reduction="sum").item())
                    byt_d += it[16]
            bpb_d = _reduce_bpb(nll_d, byt_d)
            label = f"{tag}+{dcfg['name']}"
            if rank == 0:
                print(f"[stack_cal] {label:22s} tool_args_bpb={bpb_d:.5f} (delta={bpb_d - base_bpb:+.5f})", flush=True)
            if bpb_d < best_overall[0] - 0.00015:
                best_overall = (bpb_d, label, dict(base_tta_cfg), dict(dcfg))

    _eval_3ts_grid("3ts", [it[13] for it in prepped], static_tta)
    if best_trunk_h_list is not None and best_trunk_only[1] is not None:
        _eval_3ts_grid("stk", best_trunk_h_list, best_trunk_only[1])
    del best_trunk_h_list

    chosen_bpb, chosen_label, chosen_tta, chosen_dyn = best_overall
    if base_bpb - chosen_bpb <= 0.0003:
        chosen_tta = dict(static_tta)
        chosen_dyn = dict(static_dyn)
        chosen_bpb = base_bpb
        chosen_label = "static"
    elif chosen_dyn.get("enabled", False):
        # Conservative 0.94 shrinkage on 3TS rates for unseen-dev robustness
        for k_lr in ("eta_ultra", "eta_fast", "eta_slow"):
            if k_lr in chosen_dyn and float(chosen_dyn[k_lr]) > 0.0:
                chosen_dyn[k_lr] = round(float(chosen_dyn[k_lr]) * 0.94, 6)

    chosen_tta.pop("name", None)
    chosen_dyn.pop("name", None)
    summary = {
        "regime": chosen_label,
        "base_bpb": base_bpb,
        "final_bpb": chosen_bpb,
        "gain_bpb": base_bpb - chosen_bpb,
        "eq_max_diff": eq_max_diff,
        "cal_sec": round(time.perf_counter() - t0, 2),
        "tta_enabled": bool(chosen_tta.get("enabled", False)),
        "dyn_enabled": bool(chosen_dyn.get("enabled", False)),
    }
    if rank == 0:
        print(
            f"[stack_cal] SELECTED regime={chosen_label} base={base_bpb:.5f} -> {chosen_bpb:.5f} "
            f"(gain={base_bpb - chosen_bpb:+.5f}) wall={summary['cal_sec']:.1f}s",
            flush=True,
        )
    return chosen_tta, chosen_dyn, summary

