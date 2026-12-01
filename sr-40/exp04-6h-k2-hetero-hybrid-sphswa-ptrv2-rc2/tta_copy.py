"""Deep Stale-KV Causal Trunk TTA (DeepCausalTTA) + Vectorized Multi-View Canonical Suffix-Match PAQ Copy Mixer.

Strictly causal (<= 1e-5 under arbitrary future perturbations including <eos> boundaries),
100% stateless across calls (exact FP32 parameter restoration in `finally`), and 100%
derived at runtime from `--data/train` only (zero dev access, zero split-fitted constants).
"""
import math
import re
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_FA_CHUNK_CACHE = {}


def _get_fa_chunk_caps(H: int, KV: int, hd: int, device: torch.device):
    """Probes FA3 / FA2 `flash_attn_func` once per GPU shape and self-tests bottom-right causal alignment."""
    if device.type != "cuda":
        return None, False, False
    key = (int(device.index or 0), H, KV, hd)
    if key in _FA_CHUNK_CACHE:
        return _FA_CHUNK_CACHE[key]

    fa_fns = []
    # Prefer FA3 (Hopper native) if available, then FA2
    try:
        import model as _M
        fa3_mod, _, _ = _M.get_fa3_caps(H, KV, hd)
        if fa3_mod is not None and hasattr(fa3_mod, "flash_attn_func"):
            fa_fns.append(fa3_mod.flash_attn_func)
    except Exception:
        pass
    try:
        from flash_attn import flash_attn_func as _fa2_func
        fa_fns.append(_fa2_func)
    except Exception:
        pass

    for fn in fa_fns:
        glob_ok = False
        win_ok = False
        try:
            with torch.no_grad():
                Lq, Lk = 32, 96
                q = torch.randn(1, Lq, H, hd, device=device, dtype=torch.bfloat16)
                k = torch.randn(1, Lk, KV, hd, device=device, dtype=torch.bfloat16)
                v = torch.randn(1, Lk, KV, hd, device=device, dtype=torch.bfloat16)
                # Reference bottom-right causal SDPA
                qi = q.transpose(1, 2).float()
                ki = k.transpose(1, 2).float()
                vi = v.transpose(1, 2).float()
                q_pos = torch.arange(Lk - Lq, Lk, device=device)[:, None]
                k_pos = torch.arange(Lk, device=device)[None, :]
                m_glob = k_pos <= q_pos
                ref_g = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=m_glob, enable_gqa=(H != KV)).transpose(1, 2)
                out_g = fn(q, k, v, causal=True)
                if isinstance(out_g, tuple):
                    out_g = out_g[0]
                if float((out_g.float() - ref_g).abs().max().item()) < 2.5e-2:
                    # Also verify backward works cleanly!
                    with torch.enable_grad():
                        qt = q.detach().requires_grad_(True)
                        kt = k.detach().requires_grad_(True)
                        vt = v.detach().requires_grad_(True)
                        og = fn(qt, kt, vt, causal=True)
                        og = og[0] if isinstance(og, tuple) else og
                        torch.autograd.grad(og.sum(), (qt, kt, vt))
                    glob_ok = True

                # Reference bottom-right windowed causal SDPA (W = 40)
                W = 40
                m_win = (k_pos <= q_pos) & ((q_pos - k_pos) <= W)
                ref_w = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=m_win, enable_gqa=(H != KV)).transpose(1, 2)
                try:
                    out_w = fn(q, k, v, causal=True, window_size=(W, 0))
                    if isinstance(out_w, tuple):
                        out_w = out_w[0]
                    if float((out_w.float() - ref_w).abs().max().item()) < 2.5e-2:
                        with torch.enable_grad():
                            qt = q.detach().requires_grad_(True)
                            kt = k.detach().requires_grad_(True)
                            vt = v.detach().requires_grad_(True)
                            ow = fn(qt, kt, vt, causal=True, window_size=(W, 0))
                            ow = ow[0] if isinstance(ow, tuple) else ow
                            torch.autograd.grad(ow.sum(), (qt, kt, vt))
                        win_ok = True
                except Exception:
                    win_ok = False
            if glob_ok:
                _FA_CHUNK_CACHE[key] = (fn, glob_ok, win_ok)
                return _FA_CHUNK_CACHE[key]
        except Exception:
            continue

    _FA_CHUNK_CACHE[key] = (None, False, False)
    return _FA_CHUNK_CACHE[key]


# ==============================================================================
# Part 1: Deep Stale-KV Causal Trunk TTA (DeepCausalTTA)
# ==============================================================================
def _parallel_complex_affine_scan(ar: torch.Tensor, ai: torch.Tensor, xr: torch.Tensor, xi: torch.Tensor):
    """Exact O(log N) Hillis-Steele complex affine scan along dim=0. Auto-differentiable."""
    N = xr.shape[0]
    if N <= 1:
        return xr, xi
    ar_c, ai_c, sr, si = ar, ai, xr, xi
    step = 1
    while step < N:
        ar_p, ai_p = ar_c[:-step], ai_c[:-step]
        sr_p, si_p = sr[:-step], si[:-step]
        ar_n, ai_n = ar_c[step:], ai_c[step:]
        sr_n, si_n = sr[step:], si[step:]

        new_ar = ar_n * ar_p - ai_n * ai_p
        new_ai = ar_n * ai_p + ai_n * ar_p
        new_sr = ar_n * sr_p - ai_n * si_p + sr_n
        new_si = ar_n * si_p + ai_n * sr_p + si_n

        ar_c = torch.cat([ar_c[:step], new_ar], dim=0)
        ai_c = torch.cat([ai_c[:step], new_ai], dim=0)
        sr = torch.cat([sr[:step], new_sr], dim=0)
        si = torch.cat([si[:step], new_si], dim=0)
        step <<= 1
    return sr, si


def _apply_holo_chunked(
    qf: torch.Tensor,
    kf: torch.Tensor,
    ve_f: torch.Tensor,
    dk_flat: torch.Tensor,
    log_pos: torch.Tensor,
    ss_gain: torch.Tensor,
    holo_logit: torch.Tensor,
    holo_scale_q: torch.Tensor,
    holo_scale_k: torch.Tensor,
    atom_q: torch.Tensor,
    atom_k: torch.Tensor,
    state=None,
):
    N, H, _ = qf.shape
    if N == 0:
        return qf, kf, state
    q_sz = H // 4
    dk = dk_flat.reshape(N).bool()
    has_ss = (ss_gain is not None) and (log_pos is not None)
    lp = log_pos.reshape(N).float() if has_ss else None

    aq0 = atom_q[:q_sz].float().view(1, q_sz, 1)
    ak0 = atom_k[:q_sz].float().view(1, q_sz, 1)
    q0_hi = qf[:, :q_sz, 32:] + aq0 * ve_f[:, :q_sz, 32:]
    if has_ss:
        ss0 = 1.0 + lp.view(N, 1, 1) * ss_gain[:q_sz].float().view(1, q_sz, 1)
        q0_hi = q0_hi * ss0
    k0_hi = kf[:, :q_sz, 32:] + ak0 * ve_f[:, :q_sz, 32:]

    H_holo = H - q_sz
    th = (2.0 * torch.arange(16, dtype=torch.float32, device=qf.device) + 1.0) * (math.pi / 32.0)
    cr, ci = torch.cos(th).view(1, 1, 16), torch.sin(th).view(1, 1, 16)
    g = (0.90 * torch.sigmoid(holo_logit[q_sz:].float())).view(1, H_holo, 1)
    ar_base = g * cr
    ai_base = g * ci

    aq_h = atom_q[q_sz:].float().view(1, H_holo, 1)
    ak_h = atom_k[q_sz:].float().view(1, H_holo, 1)
    xq = qf[:, q_sz:, 32:] + aq_h * ve_f[:, q_sz:, 32:]
    xk = kf[:, q_sz:, 32:] + ak_h * ve_f[:, q_sz:, 32:]

    xqr, xqi = xq[:, :, :16], xq[:, :, 16:]
    xkr, xki = xk[:, :, :16], xk[:, :, 16:]

    dk_scan = dk.clone()
    dk0 = bool(state is not None) if isinstance(dk_flat, torch.Tensor) else False
    # Callers guarantee chunk never crosses `<eos>`, so `dk[0]` is False iff `state is None` (doc start).
    if state is not None and not dk_scan.is_cuda:
        dk0 = bool(dk[0].item())
    dk_scan[0] = False

    if state is not None and dk0:
        p_sqr, p_sqi, p_skr, p_ski, p_yk_last = state
        ar0 = ar_base[0]
        ai0 = ai_base[0]
        c_qr = ar0 * p_sqr - ai0 * p_sqi
        c_qi = ai0 * p_sqr + ar0 * p_sqi
        c_kr = ar0 * p_skr - ai0 * p_ski
        c_ki = ai0 * p_skr + ar0 * p_ski
        if N == 1:
            xqr = xqr + c_qr.unsqueeze(0)
            xqi = xqi + c_qi.unsqueeze(0)
            xkr = xkr + c_kr.unsqueeze(0)
            xki = xki + c_ki.unsqueeze(0)
        else:
            xqr = torch.cat([xqr[:1] + c_qr.unsqueeze(0), xqr[1:]], dim=0)
            xqi = torch.cat([xqi[:1] + c_qi.unsqueeze(0), xqi[1:]], dim=0)
            xkr = torch.cat([xkr[:1] + c_kr.unsqueeze(0), xkr[1:]], dim=0)
            xki = torch.cat([xki[:1] + c_ki.unsqueeze(0), xki[1:]], dim=0)
    else:
        p_yk_last = None

    mask_a = dk_scan.view(N, 1, 1)
    ar_seq = torch.where(mask_a, ar_base.expand(N, H_holo, 16), torch.zeros_like(xqr))
    ai_seq = torch.where(mask_a, ai_base.expand(N, H_holo, 16), torch.zeros_like(xqr))

    ar_both = torch.cat([ar_seq, ar_seq], dim=1)
    ai_both = torch.cat([ai_seq, ai_seq], dim=1)
    xr_both = torch.cat([xqr, xkr], dim=1)
    xi_both = torch.cat([xqi, xki], dim=1)
    sr_both, si_both = _parallel_complex_affine_scan(ar_both, ai_both, xr_both, xi_both)
    sqr, skr = sr_both[:, :H_holo, :], sr_both[:, H_holo:, :]
    sqi, ski = si_both[:, :H_holo, :], si_both[:, H_holo:, :]

    rsq = torch.rsqrt(((sqr * sqr).sum(dim=-1, keepdim=True) + (sqi * sqi).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
    rsk = torch.rsqrt(((skr * skr).sum(dim=-1, keepdim=True) + (ski * ski).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
    yq = torch.cat([sqr * rsq, sqi * rsq], dim=-1)
    yk = torch.cat([skr * rsk, ski * rsk], dim=-1)

    sq_sc = holo_scale_q[q_sz:].float().view(1, H_holo, 1)
    sk_sc = holo_scale_k[q_sz:].float().view(1, H_holo, 1)
    q_hi_out = yq * sq_sc
    if has_ss:
        ss_h = 1.0 + lp.view(N, 1, 1) * ss_gain[q_sz:].float().view(1, H_holo, 1)
        q_hi_out = q_hi_out * ss_h

    if p_yk_last is not None and dk0:
        yk0 = p_yk_last.unsqueeze(0)
        v1 = dk.clone()
    else:
        yk0 = torch.zeros_like(yk[:1])
        v1 = dk.clone()
        v1[0] = False
    yk_prev = torch.cat([yk0, yk[:-1]], dim=0)
    k_hi_out = torch.where(v1.view(N, 1, 1), yk_prev * sk_sc, torch.zeros_like(yk))

    q_out = torch.cat([
        torch.cat([qf[:, :q_sz, :32], q0_hi], dim=-1),
        torch.cat([qf[:, q_sz:, :32], q_hi_out], dim=-1),
    ], dim=1)
    k_out = torch.cat([
        torch.cat([kf[:, :q_sz, :32], k0_hi], dim=-1),
        torch.cat([kf[:, q_sz:, :32], k_hi_out], dim=-1),
    ], dim=1)

    new_state = (
        sqr[-1].detach(),
        sqi[-1].detach(),
        skr[-1].detach(),
        ski[-1].detach(),
        yk[-1].detach(),
    )
    return q_out, k_out, new_state


def _gau_pre_chunked(blk, x, x0, skip, cos, sin, doc_keep, log_pos, sink_mask, state=None):
    import model as _M
    N = x.shape[0]
    dt = x.dtype
    H, KV, hd, r_dim, veg_dim, eps = blk.H, blk.KV, blk.hd, blk.r_dim, blk.veg_dim, blk.eps

    x_in = x * blk.resid_scale.to(dt) + x0 * blk.x0_scale.to(dt)
    if skip is not None:
        x_in = x_in + skip * blk.skip_scale.to(dt)
    h = F.rms_norm(x_in.float(), (x_in.shape[-1],), weight=blk.input_layernorm, eps=eps).to(dt)

    u = F.silu(F.linear(h, blk.w_u.weight.to(dt)))
    v_raw = F.linear(h, blk.w_v.weight.to(dt))
    q_raw = F.linear(h, blk.w_q.weight.to(dt))
    k_raw = F.linear(h, blk.w_k.weight.to(dt))
    ve = F.linear(x0, blk.w_ve.weight.to(dt))

    sig = torch.sigmoid(F.linear(h[:, :veg_dim].float(), blk.ve_gate.view(KV, veg_dim)))
    g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
    if blk.use_lexmix_v:
        g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
        v = (g_vr * v_raw.view(N, KV, hd) + g_ve * ve.view(N, KV, hd)).contiguous()
    else:
        v = (v_raw.view(N, KV, hd) + g_ve * ve.view(N, KV, hd)).contiguous()

    qf = F.rms_norm(q_raw.view(N, H, hd).float(), (hd,), eps=eps) * blk.q_norm.view(1, H, hd)
    kf = F.rms_norm(k_raw.view(N, KV, hd).float(), (hd,), eps=eps) * blk.k_norm.view(1, KV, hd)

    has_holo = bool(blk.use_holo and (blk.holo_logit is not None) and r_dim == 32 and H == KV and H >= 4)
    if blk.ss_gain is not None and log_pos is not None:
        ss_scale = 1.0 + log_pos.view(N, 1, 1) * blk.ss_gain.view(1, H, 1).float()
        if has_holo:
            qf = torch.cat([qf[:, :, :32] * ss_scale, qf[:, :, 32:]], dim=-1)
        else:
            qf = qf * ss_scale
    qf = _M.apply_partial_rope_f32(qf, cos, sin, r_dim)
    kf = _M.apply_partial_rope_f32(kf, cos, sin, r_dim)

    has_rec = (blk.rec_lin is not None) and (blk.rec_log is not None) and (log_pos is not None) and (r_dim == 32) and (N > 0)
    if has_rec:
        lp_1d = log_pos.reshape(N).float()
        t_lin = (torch.exp(lp_1d) - 1.0) * (16.0 / 65536.0)
        t_log = lp_1d * (1.0 / 8.31801025)
        qf = qf.clone()
        kf = kf.clone()
        qf[:, :, 15] = 8.0 * blk.rec_lin.float().view(1, H)
        qf[:, :, 31] = 8.0 * blk.rec_log.float().view(1, H)
        kf[:, :, 15] = t_lin.view(N, 1)
        kf[:, :, 31] = t_log.view(N, 1)

    new_state = None
    if has_holo:
        qf, kf, new_state = _apply_holo_chunked(
            qf, kf, ve.view(N, KV, hd).float(), doc_keep.reshape(-1),
            log_pos, blk.ss_gain, blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k,
            blk.atom_q, blk.atom_k, state=state,
        )
    elif blk.do_shift and r_dim < hd and N > 0:
        k_hi = kf[:, :, r_dim:]
        if state is not None:
            k0_prev = state.unsqueeze(0)
        else:
            k0_prev = torch.zeros_like(k_hi[:1])
        k_prev = torch.cat([k0_prev, k_hi[:-1]], dim=0)
        k_sh = torch.where(doc_keep.view(N, 1, 1), k_prev, torch.zeros_like(k_hi))
        kf = torch.cat([kf[:, :, :r_dim], k_sh], dim=-1)
        new_state = k_hi[-1].detach()

    q_out = qf.to(dt).contiguous()
    if blk.k_sink is not None and sink_mask is not None and N > 0:
        sm = sink_mask.view(N, 1, 1)
        ks_f = blk.k_sink.view(1, KV, hd).float().expand(N, KV, hd)
        if has_rec:
            ks_f = ks_f.clone()
            ks_f[:, :, 15] = kf[:, :, 15]
            ks_f[:, :, 31] = kf[:, :, 31]
        kf = torch.where(sm, ks_f, kf)
    k_out = kf.to(dt).contiguous()
    return u, v, q_out, k_out, new_state


def _gau_post_chunked(blk, x, u, av, v):
    N = x.shape[0]
    dt = x.dtype
    H, KV, G_q, g_u, hd, eps = blk.H, blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps
    v_exp = v.repeat_interleave(G_q, dim=1) if G_q > 1 else v
    if blk.use_ctw and blk.w_ctw0 is not None:
        u4 = u.view(N, H, g_u, hd)
        u_sem = u4[:, :, 0, :]
        u_iso = u4[:, :, 1, :]
        beta = blk.diag_beta.view(1, H, g_u, 1).to(dt)
        z0 = u_sem * (av + beta[:, :, 0, :] * v_exp)
        z1 = u_iso * (av + beta[:, :, 1, :] * v_exp)
        av_f = av.float()
        v_f = v_exp.float()
        dot = (av_f * v_f).sum(dim=-1)
        n_av = (av_f * av_f).sum(dim=-1).clamp(min=1e-6)
        n_v = (v_f * v_f).sum(dim=-1).clamp(min=1e-6)
        cos_av = dot * torch.rsqrt(n_av * n_v)
        h_ctw = F.silu(F.linear(cos_av, blk.w_ctw0.view(H, H).float(), blk.b_ctw0.float()))
        g_iso = torch.sigmoid(F.linear(h_ctw, blk.w_ctw1.view(H, H).float(), blk.b_ctw1.float()))
        s_iso = (blk.s_iso.float().view(1, H) * g_iso).to(dt).unsqueeze(-1)
        z1 = z1 * (1.0 + s_iso)
        z = torch.stack([z0, z1], dim=2).reshape(N, blk.EU)
    else:
        u4 = u.view(N, H, g_u, hd)
        beta = blk.diag_beta.view(1, H, g_u, 1).to(dt)
        z = (u4 * (av.unsqueeze(2) + beta * v_exp.unsqueeze(2))).reshape(N, blk.EU)
    o = F.linear(z, blk.w_o.weight.to(dt))
    x_mid = x + F.rms_norm(o.float(), (o.shape[-1],), weight=blk.post_gau_layernorm, eps=eps).to(dt)
    if blk.mlp_dim > 0:
        h_mlp = F.rms_norm(x_mid.float(), (x_mid.shape[-1],), weight=blk.mlp_layernorm, eps=eps).to(dt)
        g = F.linear(h_mlp, blk.w_gate.weight.to(dt))
        up = F.linear(h_mlp, blk.w_up.weight.to(dt))
        act = (F.silu(g.float()) * up.float()).to(dt)
        o_mlp = F.linear(act, blk.w_down.weight.to(dt))
        return x_mid + F.rms_norm(o_mlp.float(), (o_mlp.shape[-1],), weight=blk.post_mlp_layernorm, eps=eps).to(dt)
    return x_mid


def _chunked_attn(q, k_all, v_all, window: int):
    """Bottom-right causal + sliding-window attention for a single-document chunk `[K, H, hd]` vs `[total_k, KV, hd]`."""
    K, H, hd = q.shape
    total_k, KV, _ = k_all.shape
    # Slice local window so even SDPA or FA never reads keys outside `[total_k - K - window, total_k)`
    if window >= 0 and total_k > K + window:
        start_k = total_k - K - window
        k_use = k_all[start_k:]
        v_use = v_all[start_k:]
    else:
        k_use = k_all
        v_use = v_all
    Lk = k_use.shape[0]

    if q.is_cuda:
        fa_fn, glob_ok, win_ok = _get_fa_chunk_caps(H, KV, hd, q.device)
        if fa_fn is not None:
            if (window < 0 or window >= Lk) and glob_ok:
                out = fa_fn(q.unsqueeze(0), k_use.unsqueeze(0), v_use.unsqueeze(0), causal=True)
                out = out[0] if isinstance(out, tuple) else out
                return out.squeeze(0)
            if window >= 0 and win_ok:
                out = fa_fn(q.unsqueeze(0), k_use.unsqueeze(0), v_use.unsqueeze(0), causal=True, window_size=(window, 0))
                out = out[0] if isinstance(out, tuple) else out
                return out.squeeze(0)

    # Exact reference SDPA fallback (fp32 on CPU, bf16 on CUDA)
    qi = q.transpose(0, 1).unsqueeze(0)
    ki = k_use.transpose(0, 1).unsqueeze(0)
    vi = v_use.transpose(0, 1).unsqueeze(0)
    if not q.is_cuda:
        qi, ki, vi = qi.float(), ki.float(), vi.float()
    q_pos = torch.arange(Lk - K, Lk, device=q.device)[:, None]
    k_pos = torch.arange(Lk, device=q.device)[None, :]
    if window < 0 or window >= Lk:
        mask = k_pos <= q_pos
    else:
        mask = (k_pos <= q_pos) & ((q_pos - k_pos) <= window)
    out = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=mask, enable_gqa=(H != KV))
    return out.squeeze(0).transpose(0, 1).to(q.dtype)


def get_tta_adapt_params(model, split_l: int, adapt_head: bool = True):
    """Returns ordered list of `(name, param, is_head)` for upper trunk layers `split_l..L-1` + `lm_head`."""
    out = []
    L = len(model.layers)
    s_l = max(0, min(L, int(split_l)))
    for li in range(s_l, L):
        blk = model.layers[li]
        for attr in ("w_u", "w_v", "w_q", "w_k", "w_o", "w_gate", "w_up", "w_down"):
            mod = getattr(blk, attr, None)
            if mod is not None and hasattr(mod, "weight"):
                out.append((f"layers.{li}.{attr}.weight", mod.weight, False))
    if adapt_head:
        out.append(("lm_head.weight", model.lm_head.weight, True))
    return out


def _build_doc_safe_chunks(T: int, chunk_size: int, doc_keep_np: np.ndarray):
    """Splits `[0, T)` into `(a, b, is_doc_start)` chunks such that NO chunk ever crosses an `<eos>` doc boundary.

    100% strictly causal: chunk split at position `t` occurs iff `not doc_keep_np[t]` (depends ONLY on `ids[t-1] == eos`).
    """
    chunks = []
    a = 0
    while a < T:
        is_start = (a == 0) or (not bool(doc_keep_np[a]))
        lim = min(T, a + chunk_size)
        # Scan inside `(a, lim)` for first `not doc_keep_np[t]`
        b = lim
        if lim > a + 1:
            breaks = np.flatnonzero(~doc_keep_np[a + 1:lim])
            if breaks.size > 0:
                b = a + 1 + int(breaks[0])
        chunks.append((a, b, is_start))
        a = b
    return chunks


@torch.no_grad()
def _run_lower_trunk_once(model, ids_1d, cos, sin, doc_keep, cu, mx, log_pos, sink_local, split_l: int):
    """Runs embedding + layers `0..split_l-1` once in `no_grad()`, returning `(x_split, x0, u_skips)`."""
    import model as _M
    D = model.c["hidden"]
    L = len(model.layers)
    half = L // 2
    dt = torch.bfloat16 if ids_1d.is_cuda else torch.float32

    raw = model.embed(ids_1d)
    x0 = F.rms_norm(raw.float(), (D,), weight=model.emb_norm, eps=model.c["eps"]).to(dt)
    x = raw.to(dt)
    u_skips = [None] * half
    s_l = max(0, min(L, int(split_l)))

    for li in range(s_l):
        blk = model.layers[li]
        skip = u_skips[L - 1 - li] if blk.use_skip else None
        x = blk(x, x0, skip, cos, sin, doc_keep, log_pos, sink_local, cu, mx)
        if li < half:
            u_skips[li] = x
    return x, x0, u_skips


def deep_causal_tta_logits(
    model,
    ids_1d: torch.Tensor,
    eos_id: int,
    eot_id: int,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    w_np: np.ndarray,
    tta_cfg: dict,
    tta_fisher: dict = None,
    head_fisher: torch.Tensor = None,
    return_hidden: bool = False,
    prefix_cache: dict = None,
):
    """Strictly causal, stateless Deep Stale-KV Causal Trunk + Head TTA for a single 1D window `ids_1d` (`[T]`)."""
    import model as _M
    T = int(ids_1d.shape[0])
    V = int(model.lm_head.weight.shape[0])
    D = int(model.c["hidden"])
    L = len(model.layers)
    half = L // 2
    dev = ids_1d.device
    dt = torch.bfloat16 if dev.type == "cuda" else torch.float32

    split_l = max(0, min(L, int(tta_cfg.get("split_l", 8))))
    chunk_size = max(64, int(tta_cfg.get("chunk", 1024)))
    lr_trunk = float(tta_cfg.get("lr_trunk", 0.0))
    lr_head = float(tta_cfg.get("lr_head", 0.0))
    decay_trunk = float(tta_cfg.get("decay_trunk", 0.02))
    decay_head = float(tta_cfg.get("decay_head", 0.03))
    beta2 = float(tta_cfg.get("beta2", 0.90))
    eps_rms = float(tta_cfg.get("eps", 1e-6))
    fisher_scale = float(tta_cfg.get("fisher_scale", 1.0))
    grad_clip = float(tta_cfg.get("grad_clip", 1.0))
    max_delta_rel = float(tta_cfg.get("max_delta_rel", 0.25))

    ids_2d = ids_1d.unsqueeze(0)
    cu, mx, pos_ids, doc_keep = _M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
    cos = rope_cos.index_select(0, pos_ids)
    sin = rope_sin.index_select(0, pos_ids)
    log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
    sink_local = (~doc_keep) | (ids_1d == eot_id) if eot_id >= 0 else (~doc_keep)

    # Fast static path if disabled or window <= chunk_size
    if (not bool(tta_cfg.get("enabled", False))) or (lr_trunk <= 0.0 and lr_head <= 0.0) or T <= 2:
        with torch.no_grad():
            if prefix_cache is not None and ("full_h" in prefix_cache):
                h = prefix_cache["full_h"]
            else:
                h = model.hidden(ids_1d, cos, sin, doc_keep, cu, mx, log_pos=log_pos, sink_local=sink_local)
                if prefix_cache is not None:
                    prefix_cache["full_h"] = h.detach()
            W = model.lm_head.weight.to(h.dtype)
            out = torch.empty((T, V), dtype=torch.float32, device=dev)
            for i in range(0, T, 4096):
                out[i:i + 4096] = (h[i:i + 4096] @ W.t()).float()
            if return_hidden:
                return out, doc_keep, pos_ids, h.detach()
            return out, doc_keep, pos_ids

    # Head-only fast path (`lr_trunk == 0.0` -> run full trunk once in no_grad!)
    if lr_trunk <= 0.0:
        split_l = L

    # 1. Run frozen lower layers `0..split_l-1` once in `no_grad()` (reusing per-window cache when calibrating)
    if prefix_cache is not None and split_l in prefix_cache:
        x_split, x0_all, u_skips_base = prefix_cache[split_l]
    else:
        x_split, x0_all, u_skips_base = _run_lower_trunk_once(
            model, ids_1d, cos, sin, doc_keep, cu, mx, log_pos, sink_local, split_l
        )
        if prefix_cache is not None:
            prefix_cache[split_l] = (x_split, x0_all, u_skips_base)

    # 2. Collect adapted FP32 params, backup `p0`, initialize per-row empirical Fisher prior `v0`
    adapt_list = get_tta_adapt_params(model, split_l, adapt_head=(lr_head > 0.0))
    names = [x[0] for x in adapt_list]
    params = [x[1] for x in adapt_list]
    is_head_flags = [x[2] for x in adapt_list]

    # Save exact original weights and `requires_grad` flags
    orig_req = [(p, p.requires_grad) for p in model.parameters()]
    p0_list = [p.detach().clone() for p in params]
    p0_row_norms = [torch.linalg.vector_norm(p0.float(), dim=-1, keepdim=True).clamp(min=1e-6) for p0 in p0_list]

    # Per-row prior variance `v0` (`[out_dim, 1]` fp32)
    v0_list = []
    for name, p0, is_h in zip(names, p0_list, is_head_flags):
        v0 = None
        if tta_fisher is not None and name in tta_fisher:
            v0 = tta_fisher[name].to(device=dev, dtype=torch.float32).view(p0.shape[0], 1)
        elif is_h and head_fisher is not None:
            # Convert inverse-RMS prior `phi_prior` back to relative variance scale if `tta_fisher` absent
            v0 = (1.0 / head_fisher.to(device=dev, dtype=torch.float32).clamp(min=1e-3).square()).view(p0.shape[0], 1) * 1e-6
        if v0 is None:
            v0 = torch.full((p0.shape[0], 1), eps_rms, dtype=torch.float32, device=dev)
        else:
            v0 = v0.clamp(min=1e-12) * max(0.0, fisher_scale)
        v0_list.append(v0)

    v_ema = [torch.zeros((p0.shape[0], 1), dtype=torch.float32, device=dev) for p0 in p0_list]
    w_tgt_t = torch.from_numpy(w_np).to(device=dev, dtype=torch.float32)
    doc_keep_np = doc_keep.detach().cpu().numpy()
    chunks = _build_doc_safe_chunks(T, chunk_size, doc_keep_np)
    chunk_w_sums = [
        float(w_np[a + 1:b + 1].sum()) if b < T else 0.0
        for (a, b, _) in chunks
    ]

    out_logits = torch.empty((T, V), dtype=torch.float32, device=dev)
    out_h = torch.empty((T, D), dtype=dt, device=dev) if return_hidden else None
    n_upper = L - split_l
    k_caches = [None] * n_upper
    v_caches = [None] * n_upper
    holo_states = [None] * n_upper
    # If `split_l < half`, we also need mutable skips for layers `split_l .. half-1`
    u_skips_cur = list(u_skips_base)

    try:
        for p in model.parameters():
            p.requires_grad_(False)
        for p in params:
            p.requires_grad_(True)

        step_in_doc = 0
        for (a, b, is_doc_start), w_sum in zip(chunks, chunk_w_sums):
            if is_doc_start:
                # Reset KV caches, Holo carry states, and TTA weights at every new document!
                k_caches = [None] * n_upper
                v_caches = [None] * n_upper
                holo_states = [None] * n_upper
                if step_in_doc > 0:
                    with torch.no_grad():
                        for p, p0, ve in zip(params, p0_list, v_ema):
                            p.copy_(p0)
                            ve.zero_()
                step_in_doc = 0

            # Skip backward if `b >= T` (last chunk has no future chunks!) or `w_sum == 0` (e.g. system prompt!)
            need_upd = (b < T) and (w_sum > 1e-4)
            wc = w_tgt_t[a + 1:b + 1] if need_upd else None

            # Forward chunk `[a:b]` through upper layers `split_l..L-1` + `norm` + `lm_head`
            with torch.set_grad_enabled(need_upd):
                xc = x_split[a:b]
                x0c = x0_all[a:b]
                cosc = cos[a:b]
                sinc = sin[a:b]
                dkc = doc_keep[a:b]
                lpc = log_pos[a:b]
                slc = sink_local[a:b]

                for ui in range(n_upper):
                    li = split_l + ui
                    blk = model.layers[li]
                    skip_c = u_skips_cur[L - 1 - li][a:b] if (blk.use_skip and u_skips_cur[L - 1 - li] is not None) else None
                    u_c, v_c, q_c, k_c, new_st = _gau_pre_chunked(
                        blk, xc, x0c, skip_c, cosc, sinc, dkc, lpc, slc, state=holo_states[ui]
                    )
                    holo_states[ui] = new_st

                    if k_caches[ui] is None:
                        k_all = k_c
                        v_all = v_c
                    else:
                        k_all = torch.cat([k_caches[ui], k_c], dim=0)
                        v_all = torch.cat([v_caches[ui], v_c], dim=0)

                    av_c = _chunked_attn(q_c, k_all, v_all, blk.window)
                    xc = _gau_post_chunked(blk, xc, u_c, av_c, v_c)

                    # Store detached KV cache (clipped to `window` on local layers to save VRAM/bandwidth!)
                    k_det = k_all.detach()
                    v_det = v_all.detach()
                    if blk.window >= 0 and k_det.shape[0] > blk.window:
                        k_det = k_det[-blk.window:]
                        v_det = v_det[-blk.window:]
                    k_caches[ui] = k_det
                    v_caches[ui] = v_det

                    if li < half:
                        # Only happens if split_l < half; write detached chunk into skip buffer
                        if u_skips_cur[li] is None:
                            u_skips_cur[li] = torch.empty((T, D), dtype=dt, device=dev)
                        u_skips_cur[li][a:b] = xc.detach()

                h_c = F.rms_norm(xc.float(), (D,), weight=model.norm, eps=model.c["eps"]).to(dt)
                if out_h is not None:
                    out_h[a:b] = h_c.detach()
                logits_c = F.linear(h_c, model.lm_head.weight.to(dt)).float()
                out_logits[a:b] = logits_c.detach()

                if need_upd:
                    tgt_c = ids_1d[a + 1:b + 1]
                    nll_c = F.cross_entropy(logits_c, tgt_c, reduction="none")
                    # Normalize by chunk length `(b - a)` (NOT `w_sum`), so sparse-weight chunks naturally take smaller steps!
                    loss_c = (nll_c * wc).sum() / float(max(1, b - a))
                    grads = torch.autograd.grad(loss_c, params, allow_unused=True)

                    with torch.no_grad():
                        # Sync-free global gradient norm clip
                        gn_parts = [g.float().square().sum() for g in grads if g is not None]
                        if gn_parts and grad_clip > 0.0:
                            g_norm = torch.sqrt(torch.stack(gn_parts).sum()).clamp(min=1e-8)
                            clip_sc = torch.clamp(grad_clip / g_norm, max=1.0)
                        else:
                            clip_sc = None
                        eff_gate = min(1.0, w_sum / float(max(1, b - a)))

                        for p, p0, r0_n, v0, ve, g, is_h in zip(
                            params, p0_list, p0_row_norms, v0_list, v_ema, grads, is_head_flags
                        ):
                            lr_p = lr_head if is_h else lr_trunk
                            dec_p = decay_head if is_h else decay_trunk
                            if lr_p <= 0.0:
                                continue
                            if g is not None:
                                gf = g.float() * clip_sc if clip_sc is not None else g.float()
                                g2_row = gf.square().mean(dim=-1, keepdim=True)
                                ve.mul_(beta2).add_(g2_row, alpha=(1.0 - beta2))
                                denom = torch.sqrt(v0 + ve + eps_rms)
                                p.data.addcdiv_(gf, denom, value=-lr_p)
                            if dec_p > 0.0:
                                p.data.add_(p0 - p.data, alpha=dec_p * eff_gate)
                            # Sync-free trust-region row norm clamp around `p0`
                            if max_delta_rel > 0.0:
                                delta = p.data - p0
                                d_n = torch.linalg.vector_norm(delta.float(), dim=-1, keepdim=True)
                                scale = torch.clamp((max_delta_rel * r0_n) / d_n.clamp(min=1e-12), max=1.0)
                                p.data.copy_(p0 + delta * scale)
                    step_in_doc += 1
    finally:
        with torch.no_grad():
            for p, p0 in zip(params, p0_list):
                p.copy_(p0)
            for p, req in orig_req:
                p.requires_grad_(req)
        model.mark_weights_dirty()

    if return_hidden:
        return out_logits, doc_keep, pos_ids, out_h
    return out_logits, doc_keep, pos_ids


# ==============================================================================
# Part 2: Vectorized Multi-View Canonical Suffix-Match + PAQ Context Mixer
# ==============================================================================
_RE_GUTTER_INDENT = re.compile(rb"^[\r\n]+ *\d{1,6}\t([\t ]*)$")


def build_copy_canon_tables(tok, vocab_size: int):
    r"""Builds strictly tokenizer-derived `(canon_id[V], raw_to_json[V])` tables.

    - Gutter tokens `^[\r\n]+ *\d{1,6}\t([\t ]*)$` map to canonical `b"\n" + indent` (preserving exact indentation!)
      or `b"\n"` if the indented newline is not a single token.
    - JSON-escaped tokens (`\\n`, `\\t`, `\\r`, `\\"`, `\\\\`, including `\\n    `) map to their unescaped raw token ID,
      and record the inverse `raw_to_json[raw_id] = json_id`.
    """
    pb = getattr(tok, "pb", None)
    if pb is not None and len(pb) >= vocab_size:
        tok_bytes = [pb[i] for i in range(vocab_size)]
    else:
        tok_bytes = [
            tok.decode([i], skip_special_tokens=False).encode("utf-8", errors="ignore")
            for i in range(vocab_size)
        ]

    specials = set()
    if hasattr(tok, "special_tokens") and isinstance(tok.special_tokens, dict):
        specials = set(int(v) for v in tok.special_tokens.values())

    b2id = {}
    for tid, b in enumerate(tok_bytes):
        if b and tid not in specials and b not in b2id:
            b2id[b] = tid

    nl_id = b2id.get(b"\n", -1)
    canon_id = np.arange(vocab_size, dtype=np.int64)
    raw_to_json = np.full(vocab_size, -1, dtype=np.int64)

    n_gutter = 0
    n_json = 0
    for tid, b in enumerate(tok_bytes):
        if not b or tid in specials:
            continue
        mg = _RE_GUTTER_INDENT.match(b)
        if mg is not None:
            target_b = b"\n" + mg.group(1)
            if target_b in b2id:
                canon_id[tid] = b2id[target_b]
                n_gutter += 1
            elif nl_id >= 0:
                canon_id[tid] = nl_id
                n_gutter += 1
            continue
        if b"\\" in b:
            unesc = (
                b.replace(b"\\n", b"\n")
                 .replace(b"\\t", b"\t")
                 .replace(b"\\r", b"\r")
                 .replace(b'\\"', b'"')
                 .replace(b"\\\\", b"\\")
            )
            if unesc != b and unesc in b2id:
                rid = b2id[unesc]
                canon_id[tid] = rid
                if raw_to_json[rid] < 0:
                    raw_to_json[rid] = tid
                n_json += 1

    return canon_id, raw_to_json, {"n_gutter": n_gutter, "n_json": n_json}


@torch.no_grad()
def vectorized_causal_suffix_match_top2(
    seq: torch.Tensor,
    pred_seq: torch.Tensor,
    doc_id: torch.Tensor,
    pos_ids: torch.Tensor,
    orders=(1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32),
):
    """Exact O(T log T) GPU-vectorized strictly causal multi-order suffix matcher returning top-2 matches & PPM* determinism.

    Returns `(p1, l1, d1, agree1, p2, l2, d2)`:
      - `p1[t]`: most recent longest-order match prediction `pred_seq[j1 + 1]` (-1 if none)
      - `l1[t]`: match order `m` of `p1` (0 if none)
      - `d1[t]`: distance `t - j1` (0 if none)
      - `agree1[t]`: 1.0 if 2nd-most-recent match `j2` at the same order also exists AND `pred_seq[j2 + 1] == p1[t]`
      - `p2[t]`: runner-up candidate (2nd-most-recent match `j2` at same order when `pred_seq[j2 + 1] != p1[t]`,
                 else previous best distinct candidate from shorter order)
      - `l2[t]`, `d2[t]`: order and distance of `p2[t]`
    100% strictly causal (`0.00e+00`) and strictly isolated per document via `doc_id` + `pos_ids >= m - 1`!
    """
    T = int(seq.shape[0])
    dev = seq.device
    p1 = torch.full((T,), -1, dtype=torch.long, device=dev)
    l1 = torch.zeros((T,), dtype=torch.int32, device=dev)
    d1 = torch.zeros((T,), dtype=torch.int32, device=dev)
    agree1 = torch.zeros((T,), dtype=torch.float32, device=dev)

    p2 = torch.full((T,), -1, dtype=torch.long, device=dev)
    l2 = torch.zeros((T,), dtype=torch.int32, device=dev)
    d2 = torch.zeros((T,), dtype=torch.int32, device=dev)

    if T <= 2:
        return p1, l1, d1, agree1, p2, l2, d2

    # SplitMix64 mixing on token IDs (signed int64 wraps mod 2^64 identically on CPU & CUDA)
    C1 = -7046029254386353131   # 0x9E3779B97F4A7C15 as signed int64
    B1 = -4658895280553007687   # 0xBF58476D1CE4E5B9 as signed int64
    D_MIX = 5871781006564002453  # 0x517CC1B727220A95 as signed int64

    s64 = (seq.to(torch.int64) + 1) * C1
    s64 = s64 ^ (s64 >> 30)
    doc_salt = doc_id.to(torch.int64) * D_MIX
    pos64 = pos_ids.to(torch.int64)

    h = torch.zeros(T, dtype=torch.int64, device=dev)
    cur_m = 0
    for target_m in sorted(orders):
        while cur_m < target_m:
            h_prev = torch.cat([torch.zeros(1, dtype=torch.int64, device=dev), h[:-1]], dim=0)
            h = h_prev * B1 + s64
            cur_m += 1
        # Mix document ID so hashes NEVER collide across `<eos>` boundaries!
        h_doc = h ^ doc_salt
        order = torch.argsort(h_doc, stable=True)
        h_s = h_doc[order]
        pos_s = pos64[order]

        valid_m = pos_s >= (target_m - 1)
        same1 = torch.zeros(T, dtype=torch.bool, device=dev)
        same1[1:] = (h_s[1:] == h_s[:-1]) & valid_m[1:] & valid_m[:-1]

        idx_same1 = torch.nonzero(same1, as_tuple=False).squeeze(-1)
        if idx_same1.numel() == 0:
            continue

        cur_p = order[idx_same1]
        prv_p = order[idx_same1 - 1]
        # Exact verification at start, middle, and end of m-gram + same doc_id
        ok = (
            (doc_id[cur_p] == doc_id[prv_p])
            & (seq[cur_p] == seq[prv_p])
            & (seq[cur_p - (target_m - 1)] == seq[prv_p - (target_m - 1)])
        )
        if target_m >= 4:
            ok = ok & (seq[cur_p - (target_m // 2)] == seq[prv_p - (target_m // 2)])
        idx_ok = idx_same1[ok]
        if idx_ok.numel() == 0:
            continue

        cur_p = order[idx_ok]
        prv_p = order[idx_ok - 1]
        cand1 = pred_seq[prv_p + 1]

        # Preserve old `p1` as `p2` whenever new `cand1` differs from old `p1`
        old_p1 = p1[cur_p]
        old_l1 = l1[cur_p]
        old_d1 = d1[cur_p]
        diff_old = (old_p1 >= 0) & (old_p1 != cand1)
        if bool(diff_old.any().item()):
            cp_d = cur_p[diff_old]
            p2[cp_d] = old_p1[diff_old]
            l2[cp_d] = old_l1[diff_old]
            d2[cp_d] = old_d1[diff_old]

        p1[cur_p] = cand1
        l1[cur_p] = target_m
        d1[cur_p] = (cur_p - prv_p).to(torch.int32)
        agree1[cur_p] = 0.0

        # Check 2nd-most-recent match `k - 2` at the SAME order `target_m`!
        has_k2 = idx_ok >= 2
        if bool(has_k2.any().item()):
            idx2 = idx_ok[has_k2]
            c2_p = order[idx2]
            p2_p = order[idx2 - 2]
            ok2 = (
                (h_s[idx2] == h_s[idx2 - 2])
                & (pos64[p2_p] >= (target_m - 1))
                & (doc_id[c2_p] == doc_id[p2_p])
                & (seq[c2_p] == seq[p2_p])
                & (seq[c2_p - (target_m - 1)] == seq[p2_p - (target_m - 1)])
            )
            if bool(ok2.any().item()):
                c2_p = c2_p[ok2]
                p2_p = p2_p[ok2]
                cand2 = pred_seq[p2_p + 1]
                eq_c1 = cand2 == p1[c2_p]
                if bool(eq_c1.any().item()):
                    agree1[c2_p[eq_c1]] = 1.0
                neq_c1 = ~eq_c1
                if bool(neq_c1.any().item()):
                    c2_neq = c2_p[neq_c1]
                    p2[c2_neq] = cand2[neq_c1]
                    l2[c2_neq] = target_m
                    d2[c2_neq] = (c2_neq - p2_p[neq_c1]).to(torch.int32)

    return p1, l1, d1, agree1, p2, l2, d2


@torch.no_grad()
def extract_multiview_candidates(
    ids_1d: torch.Tensor,
    doc_keep: torch.Tensor,
    pos_ids: torch.Tensor,
    canon_lut: torch.Tensor,
    r2j_lut: torch.Tensor,
):
    """Computes 5 candidate copy slots per position `t` across View 1 (raw) and View 2 (canonical gutter+JSON).

    Returns:
      cands: `[T, 5]` long (`-1` if invalid)
      lens:  `[T, 5]` int32
      dists: `[T, 5]` int32
      agrees:`[T, 5]` float32
      view_agree: `[T, 5]` float32 (1.0 if both View 1 and View 2 predicted the exact same token ID)
    """
    doc_id = (~doc_keep).to(torch.int64).cumsum(dim=0)
    # View 1: Raw exact token IDs
    v1_p1, v1_l1, v1_d1, v1_ag1, v1_p2, v1_l2, v1_d2 = vectorized_causal_suffix_match_top2(
        ids_1d, ids_1d, doc_id, pos_ids
    )
    # View 2: Canonicalized (gutter+indent collapsed & JSON-unescaped) token IDs
    c_ids = canon_lut.index_select(0, ids_1d)
    v2_p1, v2_l1, v2_d1, v2_ag1, v2_p2, v2_l2, v2_d2 = vectorized_causal_suffix_match_top2(
        c_ids, c_ids, doc_id, pos_ids
    )

    # Transduce View 2 predictions to JSON-escaped whenever `raw_to_json` exists
    v2_p1_safe = v2_p1.clamp(min=0)
    v2_p1_j_map = r2j_lut.index_select(0, v2_p1_safe)
    v2_p1_json = torch.where((v2_p1 >= 0) & (v2_p1_j_map >= 0), v2_p1_j_map, v2_p1)
    # Raw View 2 candidate is only kept as a distinct slot when it differs from `v2_p1_json`
    v2_p1_raw_distinct = torch.where((v2_p1 >= 0) & (v2_p1 != v2_p1_json), v2_p1, torch.full_like(v2_p1, -1))

    v2_p2_safe = v2_p2.clamp(min=0)
    v2_p2_j_map = r2j_lut.index_select(0, v2_p2_safe)
    v2_p2_json = torch.where((v2_p2 >= 0) & (v2_p2_j_map >= 0), v2_p2_j_map, v2_p2)
    v2_p2_json = torch.where(
        (v2_p2_json >= 0) & (v2_p2_json != v2_p1_json) & (v2_p2_json != v2_p1),
        v2_p2_json,
        torch.full_like(v2_p2_json, -1),
    )

    # Deduplicate View 1 slot 1 against slot 0
    v1_p2_clean = torch.where((v1_p2 >= 0) & (v1_p2 != v1_p1), v1_p2, torch.full_like(v1_p2, -1))

    cands = torch.stack([v1_p1, v1_p2_clean, v2_p1_json, v2_p1_raw_distinct, v2_p2_json], dim=-1)
    lens = torch.stack([v1_l1, v1_l2, v2_l1, v2_l1, v2_l2], dim=-1)
    dists = torch.stack([v1_d1, v1_d2, v2_d1, v2_d1, v2_d2], dim=-1)
    zeros = torch.zeros_like(v1_ag1)
    agrees = torch.stack([v1_ag1, zeros, v2_ag1, v2_ag1, zeros], dim=-1)

    # Cross-view agreement indicator: does View 1 agree with View 2?
    v1_has = (v1_p1 >= 0)
    v2_has = (v2_p1_json >= 0)
    cross_12 = v1_has & v2_has & ((v1_p1 == v2_p1_json) | (v1_p1 == v2_p1))
    cross_f = cross_12.float()
    view_agree = torch.stack([cross_f, zeros, cross_f, cross_f, zeros], dim=-1)
    return cands, lens, dists, agrees, view_agree


class PAQCopyMixer(nn.Module):
    """Tiny 5-slot Pointer-Sentinel PAQ Context Mixer (`~1,100` params).

    Computes `[w_nn, w_0..w_4] = softmax([0, s_0..s_4])` conditioned on match length,
    recency, PPM* determinism, cross-view agreement, neural log-prob `log P_nn(cand)`,
    and neural entropy `H_nn`, plus a calibrated temperature `exp(log_temp)` on `P_nn`.
    """
    N_SLOTS = 5
    N_FEAT = 10

    def __init__(self, hidden: int = 16):
        super().__init__()
        self.hidden = int(hidden)
        # Per-slot MLP weights `[S, H, F]` and `[S, H]` -> batched einsum across all 5 slots!
        self.w1 = nn.Parameter(torch.randn(self.N_SLOTS, hidden, self.N_FEAT) * 0.08)
        self.b1 = nn.Parameter(torch.zeros(self.N_SLOTS, hidden))
        self.w2 = nn.Parameter(torch.zeros(self.N_SLOTS, hidden))
        self.b2 = nn.Parameter(torch.full((self.N_SLOTS,), -3.0))  # Start conservative (near-neural)
        self.log_temp = nn.Parameter(torch.zeros(()))

    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temp.clamp(-0.35, 0.35))

    def slot_weights(self, feats: torch.Tensor, valid_mask: torch.Tensor):
        """feats: `[N, 5, 10]`, valid_mask: `[N, 5]` bool -> returns `(w_nn [N], w_slots [N, 5])`."""
        h = F.silu(torch.einsum("nsf,shf->nsh", feats, self.w1) + self.b1.unsqueeze(0))
        scores = torch.einsum("nsh,sh->ns", h, self.w2) + self.b2.unsqueeze(0)
        scores = scores.clamp(-12.0, 12.0)
        scores = torch.where(valid_mask, scores, torch.full_like(scores, -1e4))
        zeros = torch.zeros((feats.shape[0], 1), dtype=scores.dtype, device=scores.device)
        all_s = torch.cat([zeros, scores], dim=-1)  # `[N, 6]`
        w_all = F.softmax(all_s, dim=-1)
        return w_all[:, 0], w_all[:, 1:]


def build_paq_features(
    lens: torch.Tensor,
    dists: torch.Tensor,
    agrees: torch.Tensor,
    view_agree: torch.Tensor,
    logp_cand: torch.Tensor,
    entropy_nn: torch.Tensor,
    is_top1_nn: torch.Tensor,
) -> torch.Tensor:
    """Builds `[N, 5, 10]` scale-invariant, data-agnostic PAQ context-mixing features."""
    lf = lens.float()
    df = dists.float()
    f0 = torch.ones_like(lf)
    f1 = torch.log1p(lf)
    f2 = 1.0 / (1.0 + torch.log1p(df))
    f3 = (lens == 1).float()
    f4 = (lens >= 4).float()
    f5 = (lens >= 12).float()
    f6 = agrees.float()
    f7 = logp_cand.clamp(-12.0, 0.0) * 0.25
    f8 = entropy_nn.unsqueeze(-1).expand_as(lf).clamp(0.0, 10.0) * 0.25
    f9 = 0.5 * view_agree.float() + 0.5 * is_top1_nn.float()
    return torch.stack([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9], dim=-1)


@torch.no_grad()
def apply_copy_mixer_inplace(
    logits_tv: torch.Tensor,
    ids_1d: torch.Tensor,
    doc_keep: torch.Tensor,
    pos_ids: torch.Tensor,
    canon_lut: torch.Tensor,
    r2j_lut: torch.Tensor,
    mixer: PAQCopyMixer,
    chunk_v: int = 4096,
):
    """Applies `PAQCopyMixer` in-place onto `logits_tv` (`[T, V]` fp32) in 4K chunks with ZERO extra `[T, V]` memory!"""
    T, V = logits_tv.shape
    cands, lens, dists, agrees, view_agree = extract_multiview_candidates(
        ids_1d, doc_keep, pos_ids, canon_lut, r2j_lut
    )
    inv_temp = float((1.0 / mixer.temperature()).item())

    for a in range(0, T, chunk_v):
        b = min(T, a + chunk_v)
        m = b - a
        lg = logits_tv[a:b]
        if abs(inv_temp - 1.0) > 1e-6:
            lg.mul_(inv_temp)
        log_p = F.log_softmax(lg, dim=-1)
        # Entropy `H_nn = -sum p log p` & top-1 argmax
        p_nn = torch.exp(log_p)
        ent = -(p_nn * log_p).sum(dim=-1)
        top1 = log_p.argmax(dim=-1)

        c_c = cands[a:b]
        valid = (c_c >= 0) & (lens[a:b] >= 1)
        c_safe = c_c.clamp(min=0)
        logp_c = log_p.gather(1, c_safe)
        is_top1 = (c_c == top1.unsqueeze(-1)) & valid

        feats = build_paq_features(
            lens[a:b], dists[a:b], agrees[a:b], view_agree[a:b], logp_c, ent, is_top1
        )
        w_nn, w_slots = mixer.slot_weights(feats, valid)
        w_slots = torch.where(valid, w_slots, torch.zeros_like(w_slots))

        # Base log-probs for all V tokens: `log(w_nn * P_nn(v)) = log(w_nn) + log_p(v)`
        log_wnn = torch.log(w_nn.clamp(min=1e-12))
        log_p.add_(log_wnn.unsqueeze(-1))

        # Exact probability-space update on the <= 5 candidate columns (handles duplicate candidate IDs across slots!)
        # Compute `P_base = w_nn * P_nn(cand_k)` and accumulate `sum_{j: cand_j == cand_k} w_j`
        p_base = torch.exp(log_p.gather(1, c_safe))
        # Pairwise equality `[m, 5, 5]` to sum weights of identical candidate IDs across slots!
        eq_mat = (c_c.unsqueeze(2) == c_c.unsqueeze(1)) & valid.unsqueeze(2) & valid.unsqueeze(1)
        w_sum_same = (eq_mat.float() * w_slots.unsqueeze(1)).sum(dim=-1)  # `[m, 5]`
        new_logp_c = torch.log((p_base + w_sum_same).clamp(min=1e-12))

        # Scatter back ONLY valid slots (duplicate valid slots hold the exact same `new_logp_c`!)
        for s_i in range(PAQCopyMixer.N_SLOTS):
            vs = valid[:, s_i]
            if bool(vs.any().item()):
                rows = torch.nonzero(vs, as_tuple=False).squeeze(-1)
                cols = c_safe[rows, s_i]
                log_p[rows, cols] = new_logp_c[rows, s_i]

        logits_tv[a:b].copy_(log_p)
    return logits_tv


# ==============================================================================
# Part 3: Training-End Per-Row Empirical Fisher & 2-Fold CV PAQ Mixer Fitting
# ==============================================================================
def estimate_tta_row_fisher(model, batch_list: list, rope_cos, rope_sin, eot_id: int, split_l: int, device: torch.device, use_ddp: bool = False):
    """Computes per-row empirical Fisher `E[g^2]` (`[out_dim, 1]` fp32) for upper layers `split_l..L-1` + `lm_head`
    on a few training batches (takes ~0.5s on 8xH100).
    """
    import torch.distributed as dist
    adapt_list = get_tta_adapt_params(model, split_l, adapt_head=True)
    names = [x[0] for x in adapt_list]
    params = [x[1] for x in adapt_list]
    orig_req = [(p, p.requires_grad) for p in model.parameters()]

    acc = [torch.zeros((p.shape[0], 1), dtype=torch.float32, device=device) for p in params]
    n_b = 0
    was_train = model.training
    model.eval()
    try:
        for p in model.parameters():
            p.requires_grad_(False)
        for p in params:
            p.requires_grad_(True)
        for batch_tuple in batch_list:
            ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = batch_tuple
            # Evaluate on a single 4096-token slice per rank to be super fast & low memory!
            n_sl = min(int(ids.shape[0]), 4096)
            ids_s = ids[:n_sl]
            tgt_s = tgt[:n_sl]
            val_s = valid[:n_sl]
            if not bool(val_s.any().item()):
                continue
            pos_s = pos_ids[:n_sl]
            dk_s = doc_keep[:n_sl]
            # Build clean single-slice cu_seqlens respecting doc_keep
            starts = torch.nonzero(~dk_s, as_tuple=False).squeeze(-1)
            if starts.numel() == 0 or int(starts[0].item()) != 0:
                starts = torch.cat([torch.zeros(1, dtype=torch.long, device=device), starts])
            cu_s = torch.cat([starts, torch.tensor([n_sl], dtype=torch.long, device=device)]).to(torch.int32)
            mx_s = int((cu_s[1:] - cu_s[:-1]).max().item())
            cos_s = rope_cos.index_select(0, pos_s)
            sin_s = rope_sin.index_select(0, pos_s)
            lp_s = torch.log1p(pos_s.to(torch.float32) * (1.0 / 16.0))
            sl_s = (~dk_s) | (ids_s == eot_id) if eot_id >= 0 else (~dk_s)

            with torch.enable_grad():
                x_sp, x0_s, u_sk = _run_lower_trunk_once(model, ids_s, cos_s, sin_s, dk_s, cu_s, mx_s, lp_s, sl_s, split_l)
                L = len(model.layers)
                half = L // 2
                xc = x_sp
                for li in range(split_l, L):
                    blk = model.layers[li]
                    skip = u_sk[L - 1 - li] if (blk.use_skip and u_sk[L - 1 - li] is not None) else None
                    xc = blk(xc, x0_s, skip, cos_s, sin_s, dk_s, lp_s, sl_s, cu_s, mx_s)
                    if li < half:
                        u_sk[li] = xc
                D = model.c["hidden"]
                dt = torch.bfloat16 if device.type == "cuda" else torch.float32
                h_s = F.rms_norm(xc.float(), (D,), weight=model.norm, eps=model.c["eps"]).to(dt)
                logits_s = F.linear(h_s, model.lm_head.weight.to(dt)).float()
                vf = val_s.float()
                loss = (F.cross_entropy(logits_s, tgt_s, reduction="none") * vf).sum() / vf.sum().clamp(min=1.0)
                grads = torch.autograd.grad(loss, params, allow_unused=True)
            with torch.no_grad():
                for a_t, g in zip(acc, grads):
                    if g is not None:
                        a_t.add_(g.float().square().mean(dim=-1, keepdim=True))
            n_b += 1
    finally:
        for p, req in orig_req:
            p.requires_grad_(req)
        if was_train:
            model.train()

    if n_b > 0:
        for a_t in acc:
            a_t.div_(float(n_b))
    if use_ddp and dist.is_initialized():
        for a_t in acc:
            dist.all_reduce(a_t, op=dist.ReduceOp.AVG)
    return {name: a_t.detach().clone() for name, a_t in zip(names, acc)}


def fit_paq_copy_mixer_cv(
    samples: dict,
    doc_bytes_map: dict,
    device: torch.device,
    steps: int = 240,
    lr: float = 0.03,
    weight_decay: float = 1e-2,
):
    """Fits `PAQCopyMixer` with 2-fold document-level cross-validation strictly on `/data/train` holdout `tool_args` tokens.

    `samples` holds concatenated tensors over all holdout `tool_args` token predictions:
      `doc_idx [N]`, `tgt [N]`, `cands [N, 5]`, `lens [N, 5]`, `dists [N, 5]`,
      `agrees [N, 5]`, `view_agree [N, 5]`, `logits_tgt [N]`, `logits_cand [N, 5]`,
      `lse [N]`, `ent [N]`, `is_top1 [N, 5]` (where `log_p_nn(v) = logits(v) - lse` at T=1;
      for exact temperature calibration we keep `T=1` or fit a light temperature on `log_p_nn`!).
    Wait: since we have exact `logp_tgt = logits_tgt - lse` and `logp_cand = logits_cand - lse`,
    keeping `log_temp = 0` during CV fitting lets us evaluate exact NLL in `< 0.2 seconds` without needing full `[N, V]` logits!
    Returns `(enabled, state_dict, diag_info)`.
    """
    t0 = time.perf_counter()
    N = int(samples["tgt"].shape[0])
    total_bytes = float(sum(doc_bytes_map.values()))
    if N < 64 or total_bytes <= 0.0:
        return False, None, {"status": "too_few_tokens", "N": N}

    ln2 = math.log(2.0)
    doc_idx = samples["doc_idx"].to(device)
    tgt = samples["tgt"].to(device)
    cands = samples["cands"].to(device)
    lens = samples["lens"].to(device)
    dists = samples["dists"].to(device)
    agrees = samples["agrees"].to(device)
    view_agree = samples["view_agree"].to(device)
    logp_tgt = samples["logp_tgt"].to(device)
    logp_cand = samples["logp_cand"].to(device)
    ent = samples["ent"].to(device)
    is_top1 = samples["is_top1"].to(device)

    valid = (cands >= 0) & (lens >= 1)
    hit_mat = valid & (cands == tgt.unsqueeze(-1))  # `[N, 5]`
    p_nn_tgt = torch.exp(logp_tgt).clamp(min=1e-12)
    feats = build_paq_features(lens, dists, agrees, view_agree, logp_cand, ent, is_top1)

    base_bits = float((-logp_tgt / ln2).double().sum().item())
    base_bpb = base_bits / total_bytes

    def _fit_subset(train_mask: torch.Tensor):
        torch.manual_seed(4040)
        m = PAQCopyMixer(hidden=16).to(device)
        m.log_temp.requires_grad_(False)  # Exact `T=1` so `logp_tgt` is exact without `[N, V]` recompute
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
        f_tr = feats[train_mask]
        v_tr = valid[train_mask]
        p_tr = p_nn_tgt[train_mask]
        h_tr = hit_mat[train_mask].float()
        if f_tr.shape[0] == 0:
            return m
        for st in range(steps):
            opt.zero_grad(set_to_none=True)
            w_nn, w_sl = m.slot_weights(f_tr, v_tr)
            w_sl = torch.where(v_tr, w_sl, torch.zeros_like(w_sl))
            p_mix = w_nn * p_tr + (w_sl * h_tr).sum(dim=-1)
            loss = -torch.log(p_mix.clamp(min=1e-12)).mean()
            loss.backward()
            opt.step()
        return m

    @torch.no_grad()
    def _eval_bits(m: PAQCopyMixer, eval_mask: torch.Tensor) -> float:
        if not bool(eval_mask.any().item()):
            return 0.0
        w_nn, w_sl = m.slot_weights(feats[eval_mask], valid[eval_mask])
        w_sl = torch.where(valid[eval_mask], w_sl, torch.zeros_like(w_sl))
        p_mix = w_nn * p_nn_tgt[eval_mask] + (w_sl * hit_mat[eval_mask].float()).sum(dim=-1)
        return float((-torch.log(p_mix.clamp(min=1e-12)) / ln2).double().sum().item())

    unique_docs = sorted(doc_bytes_map.keys())
    if len(unique_docs) >= 2:
        fold0_set = set(unique_docs[0::2])
        is_f0 = torch.tensor([int(d) in fold0_set for d in doc_idx.cpu().tolist()], dtype=torch.bool, device=device)
        m_f0 = _fit_subset(~is_f0)
        m_f1 = _fit_subset(is_f0)
        oof_bits = _eval_bits(m_f0, is_f0) + _eval_bits(m_f1, ~is_f0)
        oof_bpb = oof_bits / total_bytes
    else:
        m_all = _fit_subset(torch.ones(N, dtype=torch.bool, device=device))
        oof_bits = _eval_bits(m_all, torch.ones(N, dtype=torch.bool, device=device))
        oof_bpb = oof_bits / total_bytes

    oof_gain = base_bpb - oof_bpb
    if oof_gain >= 0.0005:
        m_final = _fit_subset(torch.ones(N, dtype=torch.bool, device=device))
        sd = {k: v.detach().cpu() for k, v in m_final.state_dict().items()}
        info = {
            "status": "enabled",
            "N_args_toks": N,
            "n_docs": len(unique_docs),
            "base_bpb": round(base_bpb, 6),
            "oof_cv_bpb": round(oof_bpb, 6),
            "oof_gain_bpb": round(oof_gain, 6),
            "fit_s": round(time.perf_counter() - t0, 2),
        }
        return True, sd, info
    else:
        info = {
            "status": "rejected_low_cv_gain",
            "N_args_toks": N,
            "n_docs": len(unique_docs),
            "base_bpb": round(base_bpb, 6),
            "oof_cv_bpb": round(oof_bpb, 6),
            "oof_gain_bpb": round(oof_gain, 6),
            "fit_s": round(time.perf_counter() - t0, 2),
        }
        return False, None, info
