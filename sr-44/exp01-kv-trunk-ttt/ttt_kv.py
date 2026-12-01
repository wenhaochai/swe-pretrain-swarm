"""Exact KV-Cached Chunked Forward+Backward and Causal Full-Trunk Dynamic Evaluation (Krause-RMSProp TTT) for MHGAU.

Properties:
  1. Strictly causal: chunk [a, b) computes logits[a:b] using weights theta_c adapted ONLY from tokens <= a,
     then updates theta_c -> theta_{c+1} using targets ids[a+1:b+1] (max index b), which only affects logits[b:].
     Guaranteed causal_check max_diff == 0.0.
  2. Stateless between M.logits() calls: operates on local FP32 clones of adapted parameters; never mutates
     the saved model weights in-place.
  3. Exact equivalence: when eta_trunk == 0 and eta_head == 0, chunked KV-cached forward matches full-sequence
     MHGAU.hidden() to float/bf16 numerical precision across all windowed/global layers and Holo-PPM* states.
  4. Scale-invariant Krause-RMSProp + Spring Decay: preconditions every 2D parameter gradient by its converged
     per-row training gradient RMS and scales by parameter RMS so eta_rel is a dimensionless relative step size.
"""
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _apply_holo_chunk_scan(
    qf: torch.Tensor,
    kf: torch.Tensor,
    ve_f: torch.Tensor,
    dk_c: torch.Tensor,
    lp_c: Optional[torch.Tensor],
    ss_gain: Optional[torch.Tensor],
    holo_logit: torch.Tensor,
    holo_scale_q: torch.Tensor,
    holo_scale_k: torch.Tensor,
    atom_q: torch.Tensor,
    atom_k: torch.Tensor,
    prev_state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
):
    """Exact differentiable O(log C) Hillis-Steele parallel prefix scan for Spectral Negacyclic Holo-PPM*
    + AtomBridge + 1-hop KeyShift across a contiguous chunk of length L_c.

    Returns (qf_out, kf_out, next_state) where next_state = (sq_last, sk_last, yk_last) all detached.
    """
    N, H, _ = qf.shape
    if N == 0:
        return qf, kf, prev_state
    q_sz = H // 4
    dk = dk_c.reshape(N).bool()
    has_ss = (ss_gain is not None) and (lp_c is not None)
    lp = lp_c.reshape(N).float() if has_ss else None

    # Quarter 0: unshifted semantic + AtomBridge
    aq0 = atom_q[:q_sz].float().view(1, q_sz, 1)
    ak0 = atom_k[:q_sz].float().view(1, q_sz, 1)
    q0_hi = qf[:, :q_sz, 32:] + aq0 * ve_f[:, :q_sz, 32:]
    if has_ss:
        ss0 = 1.0 + lp.view(N, 1, 1) * ss_gain[:q_sz].float().view(1, q_sz, 1)
        q0_hi = q0_hi * ss0
    k0_hi = kf[:, :q_sz, 32:] + ak0 * ve_f[:, :q_sz, 32:]
    q_q0 = torch.cat([qf[:, :q_sz, :32], q0_hi], dim=-1)
    k_q0 = torch.cat([kf[:, :q_sz, :32], k0_hi], dim=-1)

    # Quarters 1..3: Multi-scale Spectral Negacyclic Holo-PPM* + AtomBridge + RMSNorm
    H_holo = H - q_sz
    th = (2.0 * torch.arange(16, dtype=torch.float32, device=qf.device) + 1.0) * (math.pi / 32.0)
    cr, ci = torch.cos(th).view(1, 16), torch.sin(th).view(1, 16)
    g = (0.90 * torch.sigmoid(holo_logit[q_sz:].float())).view(H_holo, 1)
    ar, ai = g * cr, g * ci  # [H_holo, 16]

    aq_h = atom_q[q_sz:].float().view(1, H_holo, 1)
    ak_h = atom_k[q_sz:].float().view(1, H_holo, 1)
    xq = qf[:, q_sz:, 32:] + aq_h * ve_f[:, q_sz:, 32:]
    xk = kf[:, q_sz:, 32:] + ak_h * ve_f[:, q_sz:, 32:]

    zq = torch.complex(xq[:, :, :16], xq[:, :, 16:])  # [N, H_holo, 16] complex64
    zk = torch.complex(xk[:, :, :16], xk[:, :, 16:])
    a_base = torch.complex(ar, ai)  # [H_holo, 16]

    if prev_state is not None:
        prev_sq, prev_sk, prev_yk_last = prev_state
        dk0 = dk[:1].to(torch.float32).view(1, 1, 1)
        zq0 = zq[:1] + (a_base * prev_sq).unsqueeze(0) * dk0
        zk0 = zk[:1] + (a_base * prev_sk).unsqueeze(0) * dk0
        if N > 1:
            zq = torch.cat([zq0, zq[1:]], dim=0)
            zk = torch.cat([zk0, zk[1:]], dim=0)
        else:
            zq, zk = zq0, zk0
    else:
        prev_yk_last = None

    # Associative Hillis-Steele parallel prefix scan: s[t] = x[t] + a_t * s[t-1]
    if N > 1:
        mask_t = dk.clone()
        mask_t[0] = False
        a_cur = a_base.unsqueeze(0) * mask_t.to(torch.float32).view(N, 1, 1)
        sq, sk = zq, zk
        step = 1
        while step < N:
            sq = torch.cat([sq[:step], sq[step:] + a_cur[step:] * sq[:-step]], dim=0)
            sk = torch.cat([sk[:step], sk[step:] + a_cur[step:] * sk[:-step]], dim=0)
            a_cur = torch.cat([a_cur[:step], a_cur[step:] * a_cur[:-step]], dim=0)
            step <<= 1
    else:
        sq, sk = zq, zk

    rsq = torch.rsqrt(
        (sq.real.square() + sq.imag.square()).sum(dim=-1, keepdim=True) * (1.0 / 32.0) + 1e-4
    )
    rsk = torch.rsqrt(
        (sk.real.square() + sk.imag.square()).sum(dim=-1, keepdim=True) * (1.0 / 32.0) + 1e-4
    )
    yq = torch.cat([sq.real * rsq, sq.imag * rsq], dim=-1)  # [N, H_holo, 32]
    yk = torch.cat([sk.real * rsk, sk.imag * rsk], dim=-1)

    sq_sc = holo_scale_q[q_sz:].float().view(1, H_holo, 1)
    sk_sc = holo_scale_k[q_sz:].float().view(1, H_holo, 1)
    q_hi_out = yq * sq_sc
    if has_ss:
        ss_h = 1.0 + lp.view(N, 1, 1) * ss_gain[q_sz:].float().view(1, H_holo, 1)
        q_hi_out = q_hi_out * ss_h

    # 1-hop KeyShift on K
    yk_0 = prev_yk_last.unsqueeze(0) if prev_yk_last is not None else torch.zeros_like(yk[:1])
    if N > 1:
        yk_prev = torch.cat([yk_0, yk[:-1]], dim=0)
    else:
        yk_prev = yk_0
    k_hi_out = torch.where(dk.view(N, 1, 1), yk_prev * sk_sc, torch.zeros_like(yk))

    q_rest = torch.cat([qf[:, q_sz:, :32], q_hi_out], dim=-1)
    k_rest = torch.cat([kf[:, q_sz:, :32], k_hi_out], dim=-1)
    next_state = (sq[-1].detach(), sk[-1].detach(), yk[-1].detach())
    return torch.cat([q_q0, q_rest], dim=1), torch.cat([k_q0, k_rest], dim=1), next_state


def _sdpa_rect_causal(q, k, v, window: int):
    """Exact bottom-right causal attention via PyTorch SDPA (CPU / fallback)."""
    Sq, Sk = q.shape[0], k.shape[0]
    off = Sk - Sq
    qi = q.transpose(0, 1).unsqueeze(0).float()
    ki = k.transpose(0, 1).unsqueeze(0).float()
    vi = v.transpose(0, 1).unsqueeze(0).float()
    iq = torch.arange(Sq, device=q.device)[:, None] + off
    ik = torch.arange(Sk, device=q.device)[None, :]
    mask = ik <= iq
    if window > 0:
        mask = mask & ((iq - ik) <= window)
    yi = F.scaled_dot_product_attention(
        qi, ki, vi, attn_mask=mask, enable_gqa=(q.shape[1] != k.shape[1])
    )
    return yi.squeeze(0).transpose(0, 1).to(q.dtype)


def _rect_varlen_attn(q, k, v, window: int, get_fa3_caps_fn):
    """Single-segment rectangular bottom-right causal attention: q [Sq, H, hd], k/v [Sk, KV, hd], Sk >= Sq."""
    Sq, Sk = q.shape[0], k.shape[0]
    if q.is_cuda:
        fa3, glob_ok, win_ok = get_fa3_caps_fn(q.shape[1], k.shape[1], q.shape[2])
        if fa3 is not None and ((window < 0 and glob_ok) or (window > 0 and win_ok)):
            cu_q = torch.tensor([0, Sq], dtype=torch.int32, device=q.device)
            cu_k = torch.tensor([0, Sk], dtype=torch.int32, device=q.device)
            if window < 0:
                o = fa3.flash_attn_varlen_func(
                    q, k, v, cu_q, cu_k, Sq, Sk, causal=True
                )
            else:
                o = fa3.flash_attn_varlen_func(
                    q, k, v, cu_q, cu_k, Sq, Sk, causal=True, window_size=(window, 0)
                )
            return (o[0] if isinstance(o, tuple) else o).contiguous()
    return _sdpa_rect_causal(q, k, v, window)


def _gau_kv_chunk_attn(
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    s: int,
    seg_start: int,
    dk_c_np: np.ndarray,
    window: int,
    get_fa3_caps_fn,
):
    """Exact chunked causal attention with detached prefix KV cache, handling mid-chunk EOS resets."""
    L_c = q_c.shape[0]
    resets = np.flatnonzero(~dk_c_np)
    # Fast path: no mid-chunk resets (all tokens in chunk belong to same document)
    if len(resets) == 0 or (len(resets) == 1 and int(resets[0]) == 0):
        seg_s = s if (len(resets) == 1 and int(resets[0]) == 0) else seg_start
        k_lo = seg_s if window < 0 else max(seg_s, s - window)
        if k_lo < s:
            K_cat = torch.cat([k_cache[k_lo:s], k_c], dim=0).contiguous()
            V_cat = torch.cat([v_cache[k_lo:s], v_c], dim=0).contiguous()
        else:
            K_cat, V_cat = k_c.contiguous(), v_c.contiguous()
        return _rect_varlen_attn(q_c.contiguous(), K_cat, V_cat, window, get_fa3_caps_fn)

    # General path: one or more document resets inside [s, s + L_c)
    bounds = list(map(int, resets))
    if bounds[0] != 0:
        bounds = [0] + bounds
    bounds.append(L_c)
    outs = []
    for idx_b in range(len(bounds) - 1):
        a0, b0 = bounds[idx_b], bounds[idx_b + 1]
        if b0 <= a0:
            continue
        qi = q_c[a0:b0].contiguous()
        ki = k_c[a0:b0].contiguous()
        vi = v_c[a0:b0].contiguous()
        if a0 == 0 and bool(dk_c_np[0]):
            k_lo = seg_start if window < 0 else max(seg_start, s - window)
            if k_lo < s:
                ki = torch.cat([k_cache[k_lo:s], ki], dim=0).contiguous()
                vi = torch.cat([v_cache[k_lo:s], vi], dim=0).contiguous()
        outs.append(_rect_varlen_attn(qi, ki, vi, window, get_fa3_caps_fn))
    return torch.cat(outs, dim=0)


def _gau_pre_chunk(
    x, x0, skip, r_scale, x0_scale, skip_scale, ln,
    wu, wv, wq, wk, wve, veg, qn, kn,
    ss_gain, rec_lin, rec_log, holo_logit, holo_scale_q, holo_scale_k, atom_q, atom_k, k_sink,
    cos, sin, dk_c, lp_c, sink_mask,
    H: int, KV: int, hd: int, r_dim: int, veg_dim: int,
    do_shift: bool, use_holo: bool, use_lexmix_v: bool, eps: float,
    prev_holo_state, prev_k_hi_last,
    apply_partial_rope_fn,
):
    N = x.shape[0]
    dt = x.dtype
    x_in = x * r_scale.to(dt) + x0 * x0_scale.to(dt)
    if skip is not None:
        x_in = x_in + skip * skip_scale.to(dt)
    h = F.rms_norm(x_in.float(), (x_in.shape[-1],), weight=ln, eps=eps).to(dt)

    u = F.silu(F.linear(h, wu.to(dt)))
    v_raw = F.linear(h, wv.to(dt))
    q_raw = F.linear(h, wq.to(dt))
    k_raw = F.linear(h, wk.to(dt))
    ve = F.linear(x0, wve.to(dt))

    sig = torch.sigmoid(F.linear(h[:, :veg_dim].float(), veg.view(KV, veg_dim)))
    g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
    if use_lexmix_v:
        g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
        v = (g_vr * v_raw.view(N, KV, hd) + g_ve * ve.view(N, KV, hd)).contiguous()
    else:
        v = (v_raw.view(N, KV, hd) + g_ve * ve.view(N, KV, hd)).contiguous()

    qf = F.rms_norm(q_raw.view(N, H, hd).float(), (hd,), eps=eps) * qn.view(1, H, hd)
    kf = F.rms_norm(k_raw.view(N, KV, hd).float(), (hd,), eps=eps) * kn.view(1, KV, hd)

    has_holo = bool(use_holo and (holo_logit is not None) and r_dim == 32 and H == KV and H >= 4)
    if ss_gain is not None and lp_c is not None:
        ss_scale = 1.0 + lp_c.view(N, 1, 1) * ss_gain.view(1, H, 1).float()
        if has_holo:
            qf = torch.cat([qf[:, :, :32] * ss_scale, qf[:, :, 32:]], dim=-1)
        else:
            qf = qf * ss_scale
    qf = apply_partial_rope_fn(qf, cos, sin, r_dim)
    kf = apply_partial_rope_fn(kf, cos, sin, r_dim)

    has_rec = (rec_lin is not None) and (rec_log is not None) and (lp_c is not None) and (r_dim == 32) and (N > 0)
    if has_rec:
        lp_1d = lp_c.reshape(N).float()
        t_lin = (torch.exp(lp_1d) - 1.0) * (16.0 / 65536.0)
        t_log = lp_1d * (1.0 / 8.31801025)
        qf = qf.clone()
        kf = kf.clone()
        qf[:, :, 15] = 8.0 * rec_lin.float().view(1, H)
        qf[:, :, 31] = 8.0 * rec_log.float().view(1, H)
        kf[:, :, 15] = t_lin.view(N, 1)
        kf[:, :, 31] = t_log.view(N, 1)

    next_holo_state = prev_holo_state
    next_k_hi_last = prev_k_hi_last
    if has_holo:
        qf, kf, next_holo_state = _apply_holo_chunk_scan(
            qf, kf, ve.view(N, KV, hd).float(), dk_c,
            lp_c, ss_gain, holo_logit, holo_scale_q, holo_scale_k, atom_q, atom_k,
            prev_holo_state,
        )
    elif do_shift and r_dim < hd and N > 0:
        k_hi = kf[:, :, r_dim:]
        next_k_hi_last = k_hi[-1].detach()
        k0 = prev_k_hi_last.unsqueeze(0) if prev_k_hi_last is not None else torch.zeros_like(k_hi[:1])
        k_prev = torch.cat([k0, k_hi[:-1]], dim=0) if N > 1 else k0
        k_sh = torch.where(dk_c.view(N, 1, 1), k_prev, torch.zeros_like(k_hi))
        kf = torch.cat([kf[:, :, :r_dim], k_sh], dim=-1)

    q_out = qf.to(dt).contiguous()
    if k_sink is not None and sink_mask is not None and N > 0:
        sm = sink_mask.view(N, 1, 1)
        ks_f = k_sink.view(1, KV, hd).float().expand(N, KV, hd)
        if has_rec:
            ks_f = ks_f.clone()
            ks_f[:, :, 15] = ks_f[:, :, 15] + t_lin.view(N, 1)
            ks_f[:, :, 31] = ks_f[:, :, 31] + t_log.view(N, 1)
        k_out = torch.where(sm, ks_f.to(dt), kf.to(dt)).contiguous()
        v = torch.where(sm, torch.zeros_like(v), v).contiguous()
    else:
        k_out = kf.to(dt).contiguous()
    return u, v, q_out, k_out, next_holo_state, next_k_hi_last


def forward_chunk_kv(
    model,
    ids_c: torch.Tensor,
    cos_c: torch.Tensor,
    sin_c: torch.Tensor,
    dk_c: torch.Tensor,
    dk_c_np: np.ndarray,
    lp_c: torch.Tensor,
    sg_c: torch.Tensor,
    sl_c: torch.Tensor,
    k_caches: List[torch.Tensor],
    v_caches: List[torch.Tensor],
    holo_states: List,
    k_hi_states: List,
    s: int,
    seg_start: int,
    param_override: Optional[Dict[str, torch.Tensor]],
    gau_post_fn,
    apply_partial_rope_fn,
    get_fa3_caps_fn,
    grad_start_layer: int = 0,
):
    """Run one contiguous chunk [s, s + L_c) through all layers of MHGAU using KV cache & Holo-PPM* state.
    Updates k_caches, v_caches, holo_states, k_hi_states in place (detached).
    Layers < grad_start_layer execute under no_grad() to save activation memory & backward FLOPs.
    """
    L_c = ids_c.shape[0]
    e = s + L_c
    dt = torch.bfloat16 if ids_c.is_cuda else torch.float32
    ov = param_override if param_override is not None else {}
    L = len(model.layers)
    n_enc = L // 2
    need_emb_grad = torch.is_grad_enabled() and ("embed.weight" in ov)

    with torch.set_grad_enabled(need_emb_grad):
        w_emb = ov.get("embed.weight", model.embed.weight)
        raw = F.embedding(ids_c, w_emb.to(dt))
        x0 = F.rms_norm(raw.float(), (raw.shape[-1],), weight=model.emb_norm, eps=model.c["eps"]).to(dt)

    skips = []
    x = raw
    outer_grad = torch.is_grad_enabled()
    for i, blk in enumerate(model.layers):
        sk = skips.pop() if (blk.use_skip and skips) else None
        sk_mask = sg_c if blk.window < 0 else sl_c
        pfx = f"layers.{i}."
        layer_grad = outer_grad and (i >= grad_start_layer or need_emb_grad)
        with torch.set_grad_enabled(layer_grad):
            wu = ov.get(pfx + "w_u.weight", blk.w_u.weight)
            wv = ov.get(pfx + "w_v.weight", blk.w_v.weight)
            wq = ov.get(pfx + "w_q.weight", blk.w_q.weight)
            wk = ov.get(pfx + "w_k.weight", blk.w_k.weight)
            wve = ov.get(pfx + "w_ve.weight", blk.w_ve.weight)
            wo = ov.get(pfx + "w_o.weight", blk.w_o.weight)

            u, v, q, k, holo_states[i], k_hi_states[i] = _gau_pre_chunk(
                x, x0, sk,
                blk.resid_scale, blk.x0_scale, blk.skip_scale, blk.input_layernorm,
                wu, wv, wq, wk, wve,
                blk.ve_gate, blk.q_norm, blk.k_norm,
                blk.ss_gain, blk.rec_lin, blk.rec_log,
                blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink,
                cos_c, sin_c, dk_c, lp_c, sk_mask,
                blk.H, blk.KV, blk.hd, blk.r_dim, blk.veg_dim,
                blk.do_shift, blk.use_holo, blk.use_lexmix_v, blk.eps,
                holo_states[i], k_hi_states[i],
                apply_partial_rope_fn,
            )
            av = _gau_kv_chunk_attn(
                q, k, v, k_caches[i], v_caches[i],
                s, seg_start, dk_c_np, blk.window, get_fa3_caps_fn,
            )
            k_caches[i][s:e].copy_(k.detach())
            v_caches[i][s:e].copy_(v.detach())

            x = gau_post_fn(
                x, u, av, v, blk.diag_beta, wo,
                blk.post_gau_layernorm, blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps,
                blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
            )
        if i < n_enc:
            skips.append(x)

    final_grad = outer_grad and (grad_start_layer < L or need_emb_grad)
    with torch.set_grad_enabled(final_grad):
        return F.rms_norm(x.float(), (x.shape[-1],), weight=model.norm, eps=model.c["eps"]).to(dt)


def compute_ttt_causal_weights(
    ids_list,
    role_tbl: dict,
    w_tc: float = 1.50,
    w_think_id: float = 0.60,
    w_think_ot: float = 0.30,
    w_tool_id: float = 0.65,
    w_tool_ot: float = 0.35,
    w_user_id: float = 0.75,
    w_user_ot: float = 0.35,
    w_asst_id: float = 0.65,
    w_asst_ot: float = 0.30,
):
    """Strictly causal per-token weights & EOS reset mask for Full-Trunk TTT.
    Weight w[i] depends ONLY on ids_list[:i+1]. Uses `role_tbl` from `build_vocab_role_tables`.
    """
    n = len(ids_list)
    w = np.zeros(n, dtype=np.float32)
    reset_on_tgt = np.zeros(n, dtype=np.bool_)
    if n <= 1:
        return w, reset_on_tgt

    pb = role_tbl["pb"]
    is_ident = role_tbl["is_ident"]
    has_lt_gt = role_tbl["has_lt_gt"]
    eh_id = role_tbl["eh_id"]
    eot_id = role_tbl["eot_id"]
    bos_id = role_tbl["bos_id"]
    eos_id = role_tbl["eos_id"]
    V = len(pb)

    role = 0  # 0=unknown, 1=assistant, 2=user, 3=system, 4=tool
    sub = 0   # 0=normal, 1=think, 2=tool_call, 3=tool_response
    in_hdr = False
    tag_win = 0
    tail = b""
    prev_id = int(ids_list[0])
    if prev_id == eos_id or prev_id == bos_id:
        reset_on_tgt[0] = True
    elif 0 <= prev_id < V and has_lt_gt[prev_id]:
        b0 = pb[prev_id]
        tag_win = 10
        tail = b0[-64:]
        if tail.endswith(b"<|start_header_id|>"):
            in_hdr = True

    for i in range(1, n):
        tid = int(ids_list[i])
        if tid < 0 or tid >= V or tid == eos_id or tid == bos_id:
            if tid == eos_id or tid == bos_id:
                reset_on_tgt[i] = True
                role = 0
                sub = 0
                in_hdr = False
                tag_win = 0
                tail = b""
            prev_id = tid
            continue

        is_ctrl = False
        if has_lt_gt[tid] or in_hdr:
            tag_win = 10 if has_lt_gt[tid] else max(tag_win, 4)
        if tag_win > 0:
            b_tok = pb[tid]
            if b_tok:
                tail = (tail + b_tok)[-64:]
            tag_win -= 1
            if tid == eot_id:
                role = 0
                sub = 0
                in_hdr = False
                is_ctrl = True
            elif tid == eh_id:
                in_hdr = False
                is_ctrl = True
                if tail.endswith(b"<|start_header_id|>assistant<|end_header_id|>") or tail.endswith(b"assistant<|end_header_id|>"):
                    role, sub = 1, 0
                elif tail.endswith(b"<|start_header_id|>user<|end_header_id|>") or tail.endswith(b"user<|end_header_id|>"):
                    role, sub = 2, 0
                elif tail.endswith(b"<|start_header_id|>system<|end_header_id|>") or tail.endswith(b"system<|end_header_id|>"):
                    role, sub = 3, 0
                else:
                    role, sub = 4, 0
            elif tail.endswith(b"<|start_header_id|>"):
                in_hdr = True
                sub = 0
                is_ctrl = True
            elif not in_hdr:
                chk_len = len(b_tok) + 16
                recent = tail[-chk_len:]
                if b"<|im_start|>system" in recent:
                    role, sub = 3, 0
                elif b"<|im_start|>assistant" in recent:
                    role, sub = 1, 0
                elif b"<|im_start|>user" in recent:
                    role, sub = 2, 0
                elif b"<|im_start|>tool" in recent:
                    role, sub = 4, 0
                elif b"<think>" in recent:
                    sub = 1
                elif sub == 1 and b"</think>" in recent:
                    sub = 0
                    is_ctrl = True
                elif b"<tool_call>" in recent:
                    sub = 2
                elif sub == 2 and b"</tool_call>" in recent:
                    sub = 0
                    is_ctrl = True
                elif b"<tool_response>" in recent:
                    sub = 3
                elif sub == 3 and b"</tool_response>" in recent:
                    sub = 0
                    is_ctrl = True

        if prev_id == eos_id or in_hdr or is_ctrl:
            w[i] = 0.0
            prev_id = tid
            continue

        ident = bool(is_ident[tid])
        if sub == 2:
            w[i] = w_tc
        elif sub == 1:
            w[i] = w_think_id if ident else w_think_ot
        elif sub == 3 or role == 4:
            w[i] = w_tool_id if ident else w_tool_ot
        elif role == 3:
            w[i] = 0.0
        elif role == 1:
            w[i] = w_asst_id if ident else w_asst_ot
        elif role == 2:
            w[i] = w_user_id if ident else w_user_ot
        else:
            w[i] = w_asst_id if ident else w_asst_ot
        prev_id = tid
    return w, reset_on_tgt


def select_ttt_param_names(model, start_layer: int = 0, adapt_trunk: bool = True, adapt_head: bool = True, adapt_embed: bool = False):
    """Return ordered list of (name, group) for parameters adapted during Full-Trunk TTT."""
    names = []
    if adapt_embed:
        names.append(("embed.weight", "embed"))
    if adapt_trunk:
        L = len(model.layers)
        sl = max(0, min(L, int(start_layer)))
        for i in range(sl, L):
            pfx = f"layers.{i}."
            for sub in ("w_u.weight", "w_v.weight", "w_q.weight", "w_k.weight", "w_o.weight", "w_ve.weight"):
                names.append((pfx + sub, "trunk"))
    if adapt_head:
        names.append(("lm_head.weight", "head"))
    return names


def full_trunk_ttt_logits(
    model,
    ids_1d: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    doc_keep: torch.Tensor,
    log_pos: torch.Tensor,
    sink_global: torch.Tensor,
    sink_local: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    ttt_grms: Optional[Dict[str, torch.Tensor]],
    ttt_cfg: dict,
    gau_post_fn,
    apply_partial_rope_fn,
    get_fa3_caps_fn,
) -> torch.Tensor:
    """Strictly causal KV-cached chunked Full-Trunk Dynamic Evaluation (Krause-RMSProp + Spring Decay).
    Always stateless: uses local FP32 clones of adapted weights, leaving `model` completely untouched.
    """
    T = int(ids_1d.shape[0])
    V = int(model.lm_head.weight.shape[0])
    dev = ids_1d.device
    dt = torch.bfloat16 if ids_1d.is_cuda else torch.float32
    chunk = max(16, int(ttt_cfg.get("chunk", 512)))
    eta_trunk = float(ttt_cfg.get("eta_trunk", 0.0))
    eta_head = float(ttt_cfg.get("eta_head", 0.0))
    eta_embed = float(ttt_cfg.get("eta_embed", 0.0))
    decay = float(ttt_cfg.get("decay", 0.015))
    start_layer = int(ttt_cfg.get("start_layer", 0))
    adapt_embed = bool(ttt_cfg.get("adapt_embed", False)) and (eta_embed > 0.0)
    clip_rms = float(ttt_cfg.get("clip_rms", 3.0))

    adapt_trunk = eta_trunk > 0.0
    adapt_head = eta_head > 0.0
    do_any_adapt = (adapt_trunk or adapt_head or adapt_embed) and (T > chunk)

    # Precompute chunk schedule purely on CPU (strictly causal: chunk [a,b) inspects only indices <= b)
    dk_np = doc_keep.detach().cpu().numpy().astype(np.bool_)
    w_tgt_t = torch.from_numpy(w_np).to(device=dev, dtype=torch.float32)

    # Setup stateless working parameter clones (FP32) + scale-invariant preconditioners
    named_map = dict(model.named_parameters())
    spec = select_ttt_param_names(
        model, start_layer=start_layer,
        adapt_trunk=adapt_trunk, adapt_head=adapt_head, adapt_embed=adapt_embed,
    ) if do_any_adapt else []

    p_names: List[str] = []
    p_cur: List[torch.Tensor] = []
    p_0: List[torch.Tensor] = []
    p_inv_rms: List[torch.Tensor] = []
    p_scale_lr: List[float] = []
    param_override: Dict[str, torch.Tensor] = {}

    for name, grp in spec:
        p0 = named_map[name].detach().float()
        pc = p0.clone().requires_grad_(True)
        p_rms = float(p0.square().mean().sqrt().clamp(min=1e-4).item())
        if ttt_grms is not None and name in ttt_grms:
            grms = ttt_grms[name].to(device=dev, dtype=torch.float32)
            # Smooth floor at 0.25 * median so rare rows never explode
            med = float(grms.median().clamp(min=1e-8).item())
            inv_r = 1.0 / (grms + 0.25 * med)
            # Reshape to broadcast over parameter
            while inv_r.ndim < p0.ndim:
                inv_r = inv_r.unsqueeze(-1)
        else:
            inv_r = torch.ones((p0.shape[0],) + (1,) * (p0.ndim - 1), dtype=torch.float32, device=dev)
        eta_g = eta_trunk if grp == "trunk" else (eta_head if grp == "head" else eta_embed)
        p_names.append(name)
        p_cur.append(pc)
        p_0.append(p0)
        p_inv_rms.append(inv_r)
        p_scale_lr.append(eta_g * p_rms)
        param_override[name] = pc

    w_head_static = model.lm_head.weight.detach().to(dt)

    # Preallocate KV caches and Holo-PPM* states
    L = len(model.layers)
    k_caches = [
        torch.empty((T, blk.KV, blk.hd), dtype=dt, device=dev) for blk in model.layers
    ]
    v_caches = [
        torch.empty((T, blk.KV, blk.hd), dtype=dt, device=dev) for blk in model.layers
    ]
    holo_states = [None] * L
    k_hi_states = [None] * L

    out = torch.empty((T, V), dtype=torch.float32, device=dev)
    seg_start = 0

    grad_start_layer = 0 if adapt_embed else (start_layer if adapt_trunk else L)

    for a in range(0, T, chunk):
        b = min(a + chunk, T)
        L_c = b - a
        dk_c_np = dk_np[a:b]

        if do_any_adapt and b < T:
            # Always run forward under identical grad-enabled kernel path before inspecting ids[b],
            # guaranteeing bit-exact prefix invariance even under bf16 kernel dispatch.
            with torch.enable_grad():
                h_c = forward_chunk_kv(
                    model, ids_1d[a:b], cos[a:b], sin[a:b],
                    doc_keep[a:b], dk_c_np, log_pos[a:b], sink_global[a:b], sink_local[a:b],
                    k_caches, v_caches, holo_states, k_hi_states,
                    a, seg_start, param_override,
                    gau_post_fn, apply_partial_rope_fn, get_fa3_caps_fn,
                    grad_start_layer=grad_start_layer,
                )
                w_head_cur = param_override.get("lm_head.weight", w_head_static)
                logits_c = F.linear(h_c, w_head_cur.to(h_c.dtype)).float()
                out[a:b].copy_(logits_c.detach())

                # Strictly causal post-emit check on targets ids[a+1 : b+1] (only affects logits[b:])
                r_sl = reset_np[a + 1 : b + 1]
                has_rst = bool(r_sl.any())
                rst_pos = (int(np.flatnonzero(r_sl)[-1]) + 1) if has_rst else 0
                w_sl_np = w_np[a + 1 + rst_pos : b + 1]
                w_sum = float(w_sl_np.sum()) if len(w_sl_np) > 0 else 0.0
                do_upd = w_sum > 1e-6

                if do_upd:
                    lg_loss = logits_c[rst_pos:]
                    tgt_loss = ids_1d[a + 1 + rst_pos : b + 1]
                    w_loss = w_tgt_t[a + 1 + rst_pos : b + 1]
                    ce = F.cross_entropy(lg_loss, tgt_loss, reduction="none")
                    loss = (ce * w_loss).sum() / float(L_c)
                    grads = torch.autograd.grad(loss, p_cur, allow_unused=True)
                else:
                    grads = None

            # Apply fused Krause-RMSProp + Spring Decay update (stateless, FP32, single scalar sync)
            with torch.no_grad():
                if do_upd:
                    if has_rst:
                        torch._foreach_copy_(p_cur, p_0)
                    else:
                        dec_eff = decay * min(1.0, w_sum / max(1.0, 0.25 * float(L_c)))
                        if dec_eff > 0.0:
                            torch._foreach_lerp_(p_cur, p_0, dec_eff)

                    act_p = []
                    act_u = []
                    act_lr = []
                    n_el = 0
                    for idx_p, g in enumerate(grads):
                        if g is None:
                            continue
                        act_p.append(p_cur[idx_p])
                        act_u.append(g.float() * p_inv_rms[idx_p])
                        act_lr.append(p_scale_lr[idx_p])
                        n_el += int(g.numel())

                    if act_u and n_el > 0:
                        norms = torch._foreach_norm(act_u)
                        g_rms_cur = float(torch.sqrt(torch.stack(norms).square().sum() / float(n_el) + 1e-12).item())
                        clip_scale = min(1.0, clip_rms / max(g_rms_cur, 1e-8))
                        neg_steps = [-lr_i * clip_scale for lr_i in act_lr]
                        torch._foreach_mul_(act_u, neg_steps)
                        torch._foreach_add_(act_p, act_u)
                elif has_rst:
                    torch._foreach_copy_(p_cur, p_0)
        else:
            with torch.no_grad():
                h_c = forward_chunk_kv(
                    model, ids_1d[a:b], cos[a:b], sin[a:b],
                    doc_keep[a:b], dk_c_np, log_pos[a:b], sink_global[a:b], sink_local[a:b],
                    k_caches, v_caches, holo_states, k_hi_states,
                    a, seg_start, param_override if do_any_adapt else None,
                    gau_post_fn, apply_partial_rope_fn, get_fa3_caps_fn,
                    grad_start_layer=L,
                )
                w_head_cur = param_override.get("lm_head.weight", w_head_static) if do_any_adapt else w_head_static
                logits_c = F.linear(h_c, w_head_cur.to(h_c.dtype)).float()
                out[a:b].copy_(logits_c)

        # Advance seg_start for next chunk
        resets_c = np.flatnonzero(~dk_c_np)
        if len(resets_c) > 0:
            seg_start = a + int(resets_c[-1])

    return out
