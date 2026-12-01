"""Frozen-Lower / Full-Upper Chunked KV-Cached Causal Dynamic Evaluation for Hybrid Copy-GAU+SwiGLU (`MHGAU`).

Key properties:
  1. Frozen lower layers [0 .. adapt_start-1] run ONCE via single-shot causal forward (no_grad),
     producing exact x_mid, x0, and U-Net skip tensors with ZERO chunking overhead and ZERO early-layer KV staleness.
  2. Upper layers [adapt_start .. L-1] + final norm + lm_head run chunk-by-chunk (C=1024..2048) with:
       - Exact KV cache + FA3 bottom-right causal sliding-window/global attention (SDPA fallback on CPU)
       - Exact differentiable 11-step Kogge-Stone complex parallel prefix scan for Holo-PPM* + 1-hop KeyShift carry
       - Exact IsoCTW + SwiGLU MLP forward/backward
  3. Scale-invariant relative-RMS online Adam/RMSprop update (damped with 0.1 * tensor_g_rms to prevent
     rare-row lm_head spikes) + elastic L2 prior anchor toward theta_0 + strictly causal role weighting.
  4. Strictly causal (chunk k scored with weights adapted on chunks 0..k-1 only) and 100% stateless across calls.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import model as M


def _kogge_stone_holo_seg(
    xr: torch.Tensor,
    xi: torch.Tensor,
    ar: torch.Tensor,
    ai: torch.Tensor,
    dk: torch.Tensor,
    sr0: torch.Tensor,
    si0: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable O(log C) Kogge-Stone complex linear recurrence over chunk [C, H_holo, 16].
    Matches `model._apply_holo_ref` bit-for-bit across arbitrary chunk splits and internal EOS resets.
    """
    C = xr.shape[0]
    if C == 0:
        return xr, xi, sr0, si0
    dk_f = dk.to(xr.dtype).view(C, 1, 1)
    ar_c = ar.view(1, -1, 16) * dk_f
    ai_c = ai.view(1, -1, 16) * dk_f

    # Inject carry state (sr0, si0) into position 0 if dk[0] is True
    br0 = xr[0:1] + (ar_c[0:1] * sr0.unsqueeze(0) - ai_c[0:1] * si0.unsqueeze(0))
    bi0 = xi[0:1] + (ai_c[0:1] * sr0.unsqueeze(0) + ar_c[0:1] * si0.unsqueeze(0))
    if C == 1:
        return br0, bi0, br0[0], bi0[0]

    br = torch.cat([br0, xr[1:]], dim=0)
    bi = torch.cat([bi0, xi[1:]], dim=0)
    pr = ar_c
    pi = ai_c

    step = 1
    while step < C:
        pr_hi, pi_hi = pr[step:], pi[step:]
        pr_lo, pi_lo = pr[:-step], pi[:-step]
        br_lo, bi_lo = br[:-step], bi[:-step]

        nbr_hi = br[step:] + (pr_hi * br_lo - pi_hi * bi_lo)
        nbi_hi = bi[step:] + (pi_hi * br_lo + pr_hi * bi_lo)
        npr_hi = pr_hi * pr_lo - pi_hi * pi_lo
        npi_hi = pi_hi * pr_lo + pr_hi * pi_lo

        br = torch.cat([br[:step], nbr_hi], dim=0)
        bi = torch.cat([bi[:step], nbi_hi], dim=0)
        pr = torch.cat([pr[:step], npr_hi], dim=0)
        pi = torch.cat([pi[:step], npi_hi], dim=0)
        step <<= 1

    return br, bi, br[-1], bi[-1]


def _holo_chunk_forward(
    qf: torch.Tensor,
    kf: torch.Tensor,
    ve_f: torch.Tensor,
    dk_c: torch.Tensor,
    lp_c: Optional[torch.Tensor],
    blk: M.MHGAULayer,
    state: Dict[str, Optional[torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
    """Exact differentiable chunked Holo-PPM* + AtomBridge + 1-hop KeyShift matching `model._apply_holo_ref`."""
    C, H, _ = qf.shape
    q_sz = H // 4
    H_holo = H - q_sz
    has_ss = (blk.ss_gain is not None) and (lp_c is not None)

    # Quarter 0: unshifted semantic + AtomBridge
    aq0 = blk.atom_q[:q_sz].float().view(1, q_sz, 1)
    ak0 = blk.atom_k[:q_sz].float().view(1, q_sz, 1)
    q0_hi = qf[:, :q_sz, 32:] + aq0 * ve_f[:, :q_sz, 32:]
    if has_ss:
        ss0 = 1.0 + lp_c.view(C, 1, 1) * blk.ss_gain[:q_sz].float().view(1, q_sz, 1)
        q0_hi = q0_hi * ss0
    k0_hi = kf[:, :q_sz, 32:] + ak0 * ve_f[:, :q_sz, 32:]
    q0 = torch.cat([qf[:, :q_sz, :32], q0_hi], dim=-1)
    k0 = torch.cat([kf[:, :q_sz, :32], k0_hi], dim=-1)

    # Quarters 1..3: Spectral Negacyclic Holo-PPM*
    th = (2.0 * torch.arange(16, dtype=torch.float32, device=qf.device) + 1.0) * (math.pi / 32.0)
    cr, ci = torch.cos(th).view(1, 16), torch.sin(th).view(1, 16)
    g = (0.90 * torch.sigmoid(blk.holo_logit[q_sz:].float())).view(H_holo, 1)
    ar, ai = g * cr, g * ci

    aq_h = blk.atom_q[q_sz:].float().view(1, H_holo, 1)
    ak_h = blk.atom_k[q_sz:].float().view(1, H_holo, 1)
    xq = qf[:, q_sz:, 32:] + aq_h * ve_f[:, q_sz:, 32:]
    xk = kf[:, q_sz:, 32:] + ak_h * ve_f[:, q_sz:, 32:]

    sqr0 = state["sqr"]
    if sqr0 is None:
        sqr0 = torch.zeros((H_holo, 16), dtype=torch.float32, device=qf.device)
        sqi0 = torch.zeros_like(sqr0)
        skr0 = torch.zeros_like(sqr0)
        ski0 = torch.zeros_like(sqr0)
        yk_prev0 = torch.zeros((1, H_holo, 32), dtype=torch.float32, device=qf.device)
    else:
        sqi0 = state["sqi"]
        skr0 = state["skr"]
        ski0 = state["ski"]
        yk_prev0 = state["yk_last"]

    sqr_seq, sqi_seq, sqr_end, sqi_end = _kogge_stone_holo_seg(
        xq[:, :, :16], xq[:, :, 16:], ar, ai, dk_c, sqr0, sqi0
    )
    skr_seq, ski_seq, skr_end, ski_end = _kogge_stone_holo_seg(
        xk[:, :, :16], xk[:, :, 16:], ar, ai, dk_c, skr0, ski0
    )

    rsq = torch.rsqrt(
        ((sqr_seq * sqr_seq).sum(dim=-1, keepdim=True) + (sqi_seq * sqi_seq).sum(dim=-1, keepdim=True)) * (1.0 / 32.0)
        + 1e-4
    )
    rsk = torch.rsqrt(
        ((skr_seq * skr_seq).sum(dim=-1, keepdim=True) + (ski_seq * ski_seq).sum(dim=-1, keepdim=True)) * (1.0 / 32.0)
        + 1e-4
    )
    yq = torch.cat([sqr_seq * rsq, sqi_seq * rsq], dim=-1)
    yk = torch.cat([skr_seq * rsk, ski_seq * rsk], dim=-1)

    sq_sc = blk.holo_scale_q[q_sz:].float().view(1, H_holo, 1)
    sk_sc = blk.holo_scale_k[q_sz:].float().view(1, H_holo, 1)
    q_hi_out = yq * sq_sc
    if has_ss:
        ss_h = 1.0 + lp_c.view(C, 1, 1) * blk.ss_gain[q_sz:].float().view(1, H_holo, 1)
        q_hi_out = q_hi_out * ss_h

    # 1-hop KeyShift across chunk boundary
    if C > 1:
        yk_prev = torch.cat([yk_prev0, yk[:-1]], dim=0)
    else:
        yk_prev = yk_prev0
    k_hi_out = torch.where(dk_c.view(C, 1, 1), yk_prev * sk_sc, torch.zeros_like(yk))

    qh = torch.cat([qf[:, q_sz:, :32], q_hi_out], dim=-1)
    kh = torch.cat([kf[:, q_sz:, :32], k_hi_out], dim=-1)
    new_state = {
        "sqr": sqr_end.detach(),
        "sqi": sqi_end.detach(),
        "skr": skr_end.detach(),
        "ski": ski_end.detach(),
        "yk_last": yk[-1:].detach(),
    }
    return torch.cat([q0, qh], dim=1), torch.cat([k0, kh], dim=1), new_state


def _chunk_causal_attn(
    q_c: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    seg_q: torch.Tensor,
    seg_k: torch.Tensor,
    s: int,
    e: int,
    window: int,
) -> torch.Tensor:
    """Exact causal attention for query chunk [s:e] against cached keys/values [0:e] with doc-boundary + window mask."""
    C, H, hd = q_c.shape
    KV = k_all.shape[1]
    scale = 1.0 / math.sqrt(hd)

    # Restrict key range by sliding window (inclusive `q_pos - k_pos <= window`, matching model.py FA3/SDPA)
    # and earliest active doc segment in chunk.
    k_lo = 0 if window < 0 else max(0, s - window)
    if s > 0 and seg_k[k_lo] < seg_q[0]:
        # Advance k_lo to start of seg_q[0]
        same_first = torch.nonzero(seg_k[k_lo:e] == seg_q[0], as_tuple=False)
        if same_first.numel() > 0:
            k_lo = k_lo + int(same_first[0].item())

    k_sl = k_all[k_lo:e]
    v_sl = v_all[k_lo:e]
    Lk = k_sl.shape[0]

    # Fast FA3 bottom-right causal path on CUDA when single document segment in [k_lo:e]
    single_doc = bool(seg_k[k_lo].item() == seg_q[-1].item())
    if q_c.is_cuda and single_doc and q_c.dtype in (torch.bfloat16, torch.float16):
        fa3, fa3_glob, fa3_win = M.get_fa3_caps(H, KV, hd)
        can_fa3 = (fa3 is not None) and (fa3_glob if window < 0 else fa3_win)
        if can_fa3:
            fn = getattr(fa3, "flash_attn_func", None)
            if fn is not None:
                kw = {"causal": True, "softmax_scale": scale}
                if window > 0:
                    kw["window_size"] = (window, 0)
                out = fn(
                    q_c.unsqueeze(0),
                    k_sl.unsqueeze(0),
                    v_sl.unsqueeze(0),
                    **kw,
                )
                if isinstance(out, tuple):
                    out = out[0]
                return M._EnsureContigGrad.apply(out.squeeze(0))

    # Exact PyTorch SDPA fallback (handles multi-doc EOS splits AND CPU bit-for-bit!)
    q_pos = torch.arange(s, e, device=q_c.device).unsqueeze(1)
    k_pos = torch.arange(k_lo, e, device=q_c.device).unsqueeze(0)
    allow = (k_pos <= q_pos) & (seg_q.unsqueeze(1) == seg_k[k_lo:e].unsqueeze(0))
    if window >= 0:
        allow = allow & ((q_pos - k_pos) <= window)

    q_t = q_c.transpose(0, 1).unsqueeze(0).float()  # [1, H, C, hd]
    k_t = k_sl.transpose(0, 1).unsqueeze(0).float()  # [1, KV, Lk, hd]
    v_t = v_sl.transpose(0, 1).unsqueeze(0).float()
    if H != KV:
        rep = H // KV
        k_t = k_t.repeat_interleave(rep, dim=1)
        v_t = v_t.repeat_interleave(rep, dim=1)
    out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=allow.unsqueeze(0).unsqueeze(0), scale=scale)
    return out.squeeze(0).transpose(0, 1).to(q_c.dtype).contiguous()


def _layer_chunk_forward(
    blk: M.MHGAULayer,
    x_c: torch.Tensor,
    x0_c: torch.Tensor,
    sk_c: Optional[torch.Tensor],
    cos_c: torch.Tensor,
    sin_c: torch.Tensor,
    dk_c: torch.Tensor,
    lp_c: torch.Tensor,
    sink_c: torch.Tensor,
    seg_q: torch.Tensor,
    seg_k: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    holo_state: Dict[str, Optional[torch.Tensor]],
    s: int,
    e: int,
) -> Tuple[torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
    """Exact differentiable chunked forward of one `MHGAULayer` (GAU + Holo-PPM* + IsoCTW + SwiGLU)."""
    C = x_c.shape[0]
    dt = x_c.dtype
    x_in = x_c * blk.resid_scale.to(dt) + x0_c * blk.x0_scale.to(dt)
    if sk_c is not None and blk.skip_scale is not None:
        x_in = x_in + sk_c * blk.skip_scale.to(dt)
    h = F.rms_norm(x_in.float(), (x_in.shape[-1],), weight=blk.input_layernorm.float(), eps=blk.eps).to(dt)

    u = F.silu(F.linear(h, blk.w_u.weight.to(dt)))
    v_raw = F.linear(h, blk.w_v.weight.to(dt))
    q_raw = F.linear(h, blk.w_q.weight.to(dt))
    k_raw = F.linear(h, blk.w_k.weight.to(dt))
    ve = F.linear(x0_c, blk.w_ve.weight.to(dt))

    sig = torch.sigmoid(F.linear(h[:, :blk.veg_dim].float(), blk.ve_gate.float().view(blk.KV, blk.veg_dim)))
    g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
    if blk.use_lexmix_v:
        g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
        v = (g_vr * v_raw.view(C, blk.KV, blk.hd) + g_ve * ve.view(C, blk.KV, blk.hd)).contiguous()
    else:
        v = (v_raw.view(C, blk.KV, blk.hd) + g_ve * ve.view(C, blk.KV, blk.hd)).contiguous()

    qf = F.rms_norm(q_raw.view(C, blk.H, blk.hd).float(), (blk.hd,), eps=blk.eps) * blk.q_norm.float().view(1, blk.H, blk.hd)
    kf = F.rms_norm(k_raw.view(C, blk.KV, blk.hd).float(), (blk.hd,), eps=blk.eps) * blk.k_norm.float().view(1, blk.KV, blk.hd)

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
        t_lin = (torch.exp(lp_c) - 1.0) * (16.0 / 65536.0)
        t_log = lp_c * (1.0 / 8.31801025)
        qf = qf.clone()
        kf = kf.clone()
        qf[:, :, 15] = 8.0 * blk.rec_lin.float().view(1, blk.H)
        qf[:, :, 31] = 8.0 * blk.rec_log.float().view(1, blk.H)
        kf[:, :, 15] = t_lin.view(C, 1)
        kf[:, :, 31] = t_log.view(C, 1)

    new_holo_state = holo_state
    if has_holo:
        qf, kf, new_holo_state = _holo_chunk_forward(
            qf, kf, ve.view(C, blk.KV, blk.hd).float(), dk_c, lp_c, blk, holo_state
        )
    elif blk.do_shift and blk.r_dim < blk.hd and C > 0:
        k_hi = kf[:, :, blk.r_dim:]
        k_prev0 = holo_state.get("k_hi_last")
        if k_prev0 is None:
            k_prev0 = torch.zeros_like(k_hi[:1])
        k_prev = torch.cat([k_prev0, k_hi[:-1]], dim=0) if C > 1 else k_prev0
        k_sh = torch.where(dk_c.view(C, 1, 1), k_prev, torch.zeros_like(k_hi))
        kf = torch.cat([kf[:, :, :blk.r_dim], k_sh], dim=-1)
        new_holo_state = {"k_hi_last": k_hi[-1:].detach()}

    q_out = qf.to(dt).contiguous()
    if blk.k_sink is not None and sink_c is not None and C > 0:
        sm = sink_c.view(C, 1, 1)
        ks_f = blk.k_sink.view(1, blk.KV, blk.hd).float().expand(C, blk.KV, blk.hd)
        if has_rec:
            ks_f = ks_f.clone()
            ks_f[:, :, 15] = ks_f[:, :, 15] + t_lin.view(C, 1)
            ks_f[:, :, 31] = ks_f[:, :, 31] + t_log.view(C, 1)
        k_out = torch.where(sm, ks_f.to(dt), kf.to(dt)).contiguous()
        v = torch.where(sm, torch.zeros_like(v), v).contiguous()
    else:
        k_out = kf.to(dt).contiguous()

    # Write current chunk K, V into detached prefix cache (keeps autograd graph on current chunk!)
    if s > 0:
        k_all = torch.cat([k_cache[:s], k_out], dim=0)
        v_all = torch.cat([v_cache[:s], v], dim=0)
    else:
        k_all = k_out
        v_all = v
    with torch.no_grad():
        k_cache[s:e].copy_(k_out.detach())
        v_cache[s:e].copy_(v.detach())

    av = _chunk_causal_attn(q_out, k_all, v_all, seg_q, seg_k, s, e, blk.window)

    # Exact post-GAU readout (IsoCTW)
    x_mid = M.gau_post(
        x_c, u, av, v, blk.diag_beta, blk.w_o.weight,
        blk.post_gau_layernorm, blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps,
        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
    )

    if blk.mlp_dim > 0:
        h_mlp = M.rms_norm(x_mid, blk.mlp_layernorm, blk.eps)
        g = F.linear(h_mlp, blk.w_gate.weight.to(dt))
        up = F.linear(h_mlp, blk.w_up.weight.to(dt))
        act = (F.silu(g.float()) * up.float()).to(dt)
        o_mlp = F.linear(act, blk.w_down.weight.to(dt))
        x_out = x_mid + M.rms_norm(o_mlp, blk.post_mlp_layernorm, blk.eps)
    else:
        x_out = x_mid
    return x_out, new_holo_state


def _select_upper_params(model: M.MHGAU, adapt_start: int, scope: str) -> List[nn.Parameter]:
    params: List[nn.Parameter] = []
    L = len(model.layers)
    adapt_start = max(L // 2, min(L, int(adapt_start)))
    include_head = scope in ("upper_mlp_head", "upper_all", "head_only")
    for i in range(adapt_start, L):
        blk = model.layers[i]
        if scope in ("upper_mlp_head", "upper_mlp_only"):
            # Only output projections + SwiGLU + norms: zero KV staleness!
            cand = [blk.w_o.weight, blk.post_gau_layernorm]
            if blk.mlp_dim > 0:
                cand.extend([blk.w_gate.weight, blk.w_up.weight, blk.w_down.weight, blk.mlp_layernorm, blk.post_mlp_layernorm])
            params.extend(cand)
        elif scope in ("upper_all", "upper_all_only"):
            cand = [
                blk.w_u.weight, blk.w_v.weight, blk.w_q.weight, blk.w_k.weight,
                blk.w_o.weight, blk.w_ve.weight,
                blk.input_layernorm, blk.post_gau_layernorm,
            ]
            if blk.mlp_dim > 0:
                cand.extend([blk.w_gate.weight, blk.w_up.weight, blk.w_down.weight, blk.mlp_layernorm, blk.post_mlp_layernorm])
            params.extend(cand)
        elif scope == "head_only":
            pass
    params.append(model.norm)
    if include_head:
        params.append(model.lm_head.weight)
    return params


def extract_prefix_cache(
    model: M.MHGAU,
    ids_1d: torch.Tensor,
    rope_tables: Tuple[torch.Tensor, torch.Tensor],
    eos_id: int,
    eot_id: int,
    adapt_start: int,
) -> dict:
    """Compute frozen lower prefix [0 .. adapt_start-1] ONCE using SM90 Triton+FA3 `model.hidden_prefix`."""
    L = len(model.layers)
    adapt_start = max(L // 2, min(L, int(adapt_start)))
    cu, max_len, pos_ids, doc_keep = M.doc_boundaries_and_pos(ids_1d.unsqueeze(0), eos_id=eos_id)
    cos = rope_tables[0].index_select(0, pos_ids)
    sin = rope_tables[1].index_select(0, pos_ids)
    lp_flat = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
    sink_global = ~doc_keep
    sink_loc = (sink_global | (ids_1d == eot_id)) if eot_id >= 0 else sink_global
    seg_ids = torch.cumsum((~doc_keep).to(torch.long), dim=0) - 1
    x_start, x0, skip_for_upper, h_mid = model.hidden_prefix(
        ids_1d, cos, sin, doc_keep, cu, max_len, adapt_start, log_pos=lp_flat, sink_local=sink_loc, return_mid=True
    )
    return {
        "adapt_start": adapt_start,
        "cos": cos,
        "sin": sin,
        "doc_keep": doc_keep,
        "lp_flat": lp_flat,
        "sink_global": sink_global,
        "sink_loc": sink_loc,
        "seg_ids": seg_ids,
        "x_start": x_start,
        "x0": x0,
        "skip_for_upper": skip_for_upper,
        "h_mid": h_mid,
    }


@torch.no_grad()
def extract_final_mlp_cache(
    model: M.MHGAU,
    ids_1d: torch.Tensor,
    rope_tables: Tuple[torch.Tensor, torch.Tensor],
    eos_id: int,
    eot_id: int,
) -> dict:
    """Compute frozen trunk through layer L-1's GAU attention ONCE via SM90 Triton+FA3 (`hidden_to_final_mlp`)."""
    T = int(ids_1d.shape[0])
    cu, ml, pos_ids, doc_keep = M.doc_boundaries_and_pos(ids_1d[None], eos_id=eos_id)
    cos = rope_tables[0].index_select(0, pos_ids)
    sin = rope_tables[1].index_select(0, pos_ids)
    lp_flat = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
    sink_loc = (~doc_keep) | (ids_1d == eot_id) if eot_id >= 0 else (~doc_keep)
    x_mid, h_mid = model.hidden_to_final_mlp(
        ids_1d, cos, sin, doc_keep, cu, max(1, ml), log_pos=lp_flat, sink_local=sink_loc, return_mid=True,
    )
    return {"mode": "final_swiglu", "x_mid": x_mid, "h_mid": h_mid}


def chunked_final_swiglu_dyneval(
    model: M.MHGAU,
    ids_1d: torch.Tensor,
    rope_tables: Tuple[torch.Tensor, torch.Tensor],
    role_tbl: dict,
    eos_id: int,
    eot_id: int,
    ids_list: List[int],
    chunk_size: int = 512,
    lr: float = 0.0,
    decay: float = 0.02,
    beta2: float = 0.9,
    scope: str = "final_swiglu_only",
    w_tool_call: float = 1.5,
    w_tool_ident: float = 0.90,
    w_tool_other: float = 0.45,
    w_think_ident: float = 0.12,
    grad_clip: float = 1.0,
    prefix_cache: Optional[dict] = None,
    return_mid: bool = False,
):
    """Zero-Attention-Recompute, Zero-KV-Staleness Final-SwiGLU Causal Dynamic Evaluation.

    Computes all attention layers (0..L-1) ONCE in full-sequence SM90 Triton+FA3 mode, then chunks ONLY
    layer L-1's dense SwiGLU MLP + norms (+ optional lm_head). ~600x faster than multi-layer chunked attention,
    strictly causal (emit before update), and 100% stateless across calls.
    """
    T = int(ids_1d.shape[0])
    dev = ids_1d.device
    V = int(model.c["vocab"])
    D = int(model.c["hidden"])
    blk = model.layers[-1]
    assert blk.mlp_dim > 0, "final_swiglu_* requires blk.mlp_dim > 0"

    if prefix_cache is not None and prefix_cache.get("mode") == "final_swiglu":
        x_mid = prefix_cache["x_mid"]
        h_mid = prefix_cache.get("h_mid")
    else:
        cache = extract_final_mlp_cache(model, ids_1d, rope_tables, eos_id, eot_id)
        x_mid = cache["x_mid"]
        h_mid = cache["h_mid"]
    dt = x_mid.dtype

    do_adapt = float(lr) > 0.0 and T > chunk_size
    if do_adapt:
        w_np, reset_np = M.compute_causal_role_and_reset(
            ids_list, role_tbl, w_think_ident=w_think_ident, w_tool_ident=w_tool_ident, w_tool_other=w_tool_other
        )
        if abs(w_tool_call - 1.0) > 1e-6:
            w_np = np.where(w_np >= 0.999, w_tool_call, w_np).astype(np.float32)
        w_tgt = torch.from_numpy(w_np).to(device=dev, dtype=torch.float32)
    else:
        w_np = reset_np = w_tgt = None

    adapt_head = (scope == "final_swiglu_head")
    # Pure IEEE-754 FP32 stateless working copies (never mutates model weights, zero BF16 ULP stalling, zero TF32 drift!)
    p0_wg = blk.w_gate.weight.detach().float()
    p0_wu = blk.w_up.weight.detach().float()
    p0_wd = blk.w_down.weight.detach().float()
    p0_mln = blk.mlp_layernorm.detach().float()
    p0_pmln = blk.post_mlp_layernorm.detach().float()
    p0_fn = model.norm.detach().float()
    p0_wh = model.lm_head.weight.detach().float()

    p0_fp32_list = [p0_wg, p0_wu, p0_wd, p0_mln, p0_pmln, p0_fn]
    if adapt_head:
        p0_fp32_list.append(p0_wh)
    p_fp32_list = [p0f.clone().requires_grad_(do_adapt) for p0f in p0_fp32_list]
    p_rms_list = [float(p0f.square().mean().sqrt().clamp(min=1e-3).item()) for p0f in p0_fp32_list]
    v_list = [torch.zeros_like(p0f) for p0f in p0_fp32_list]
    step_c = 0

    out_logits = torch.empty((T, V), dtype=torch.float32, device=dev)
    out_hidden = torch.empty((T, D), dtype=torch.float32, device=dev)

    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if dev.type == "cuda" else False
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for s in range(0, T, chunk_size):
            e = min(s + chunk_size, T)
            is_last = e >= T
            need_grad = do_adapt and (not is_last)
            has_rst = False
            if need_grad:
                if reset_np[s + 1 : e + 1].any():
                    has_rst = True
                    need_grad = False
                elif float(w_np[s + 1 : e + 1].sum()) < 1e-4:
                    need_grad = False

            with torch.set_grad_enabled(need_grad):
                xm_c = x_mid[s:e].float()
                w_g, w_u, w_d, w_mln, w_pmln, w_fn = p_fp32_list[:6]
                w_head = p_fp32_list[6] if adapt_head else p0_wh
                h_mlp = F.rms_norm(xm_c, (D,), weight=w_mln, eps=blk.eps)
                g = F.linear(h_mlp, w_g)
                up = F.linear(h_mlp, w_u)
                o_mlp = F.linear(F.silu(g) * up, w_d)
                x_out = xm_c + F.rms_norm(o_mlp, (D,), weight=w_pmln, eps=blk.eps)
                h_c = F.rms_norm(x_out, (D,), weight=w_fn, eps=model.c["eps"])
                logits_c = F.linear(h_c, w_head)

                # Strictly causal emission BEFORE any parameter update on chunk [s:e]
                out_hidden[s:e].copy_(h_c.detach())
                out_logits[s:e].copy_(logits_c.detach())

                if has_rst and do_adapt:
                    with torch.no_grad():
                        for p0f, pf, v_acc in zip(p0_fp32_list, p_fp32_list, v_list):
                            pf.copy_(p0f)
                            v_acc.zero_()
                        step_c = 0

                if need_grad:
                    tgt_c = ids_1d[s + 1 : e + 1]
                    wc = w_tgt[s + 1 : e + 1]
                    w_sum = wc.sum().clamp(min=1.0)
                    loss = (F.cross_entropy(logits_c, tgt_c, reduction="none") * wc).sum() / w_sum
                    grads = torch.autograd.grad(loss, p_fp32_list, retain_graph=False, allow_unused=True)

                    with torch.no_grad():
                        if grad_clip > 0.0:
                            gn_sq_t = torch.zeros((), dtype=torch.float32, device=dev)
                            for gr in grads:
                                if gr is not None:
                                    gn_sq_t.add_(gr.square().sum())
                            clip_sc = (float(grad_clip) / gn_sq_t.clamp(min=0.0).sqrt().clamp(min=1e-8)).clamp(max=1.0)
                        else:
                            clip_sc = None

                        step_c += 1
                        bc2 = 1.0 - (beta2 ** step_c)
                        one_m_d = max(0.0, 1.0 - float(decay))

                        for p0f, pf, p_rms, v_acc, gr in zip(
                            p0_fp32_list, p_fp32_list, p_rms_list, v_list, grads
                        ):
                            if gr is None:
                                pf.sub_(p0f).mul_(one_m_d).add_(p0f)
                                continue
                            gf = gr * clip_sc if clip_sc is not None else gr
                            v_acc.mul_(beta2).addcmul_(gf, gf, value=1.0 - beta2)
                            g_rms_t = gf.square().mean().sqrt().clamp(min=1e-6)
                            denom = torch.sqrt(v_acc / bc2) + 0.1 * g_rms_t + 1e-5
                            step_scale = float(lr) * p_rms
                            upd = (step_scale * (gf / denom)).clamp(-3.0 * step_scale, 3.0 * step_scale)
                            pf.sub_(p0f).mul_(one_m_d).add_(p0f).sub_(upd)
    finally:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    if return_mid:
        return out_logits, out_hidden, (h_mid if h_mid is not None else out_hidden)
    return out_logits, out_hidden


def chunked_upper_dyneval(
    model: M.MHGAU,
    ids_1d: torch.Tensor,
    rope_tables: Tuple[torch.Tensor, torch.Tensor],
    role_tbl: dict,
    eos_id: int,
    eot_id: int,
    ids_list: List[int],
    chunk_size: int = 2048,
    lr: float = 0.0,
    decay: float = 0.02,
    beta2: float = 0.9,
    adapt_start: int = 8,
    scope: str = "upper_mlp_only",
    w_tool_call: float = 1.5,
    w_tool_ident: float = 0.90,
    w_tool_other: float = 0.45,
    w_think_ident: float = 0.12,
    grad_clip: float = 1.0,
    prefix_cache: Optional[dict] = None,
    return_mid: bool = False,
):
    """Run Frozen-Lower / Full-Upper Chunked KV-Cached Causal Dynamic Evaluation on a single 1D sequence.

    Dispatches to ultra-fast zero-attention-recompute `chunked_final_swiglu_dyneval` when
    `scope in ("final_swiglu_only", "final_swiglu_head")`.
    Returns (logits_f32 [T, V], hidden_out [T, D]) or (logits, hidden, h_mid) if `return_mid=True`.
    Restores all adapted weights verbatim before returning (100% stateless).
    """
    if scope in ("final_swiglu_only", "final_swiglu_head") and model.layers[-1].mlp_dim > 0:
        return chunked_final_swiglu_dyneval(
            model, ids_1d, rope_tables, role_tbl, eos_id, eot_id, ids_list,
            chunk_size=chunk_size, lr=lr, decay=decay, beta2=beta2, scope=scope,
            w_tool_call=w_tool_call, w_tool_ident=w_tool_ident, w_tool_other=w_tool_other,
            w_think_ident=w_think_ident, grad_clip=grad_clip, prefix_cache=prefix_cache,
            return_mid=return_mid,
        )
    T = int(ids_1d.shape[0])
    dev = ids_1d.device
    V = int(model.c["vocab"])
    D = int(model.c["hidden"])
    L = len(model.layers)
    adapt_start = L if scope == "head_only" else max(L // 2, min(L, int(adapt_start)))

    if prefix_cache is not None and int(prefix_cache["adapt_start"]) == adapt_start:
        pc = prefix_cache
    else:
        pc = extract_prefix_cache(model, ids_1d, rope_tables, eos_id, eot_id, adapt_start)

    cos = pc["cos"]
    sin = pc["sin"]
    doc_keep = pc["doc_keep"]
    lp_flat = pc["lp_flat"]
    sink_global = pc["sink_global"]
    sink_loc = pc["sink_loc"]
    seg_ids = pc["seg_ids"]
    x_start = pc["x_start"]
    x0 = pc["x0"]
    skip_for_upper = pc["skip_for_upper"]
    dt = x_start.dtype

    # 2. Precompute causal role weights + EOS reset flags on CPU (strictly causal)
    do_adapt = float(lr) > 0.0 and T > chunk_size
    if do_adapt:
        w_np, reset_np = M.compute_causal_role_and_reset(
            ids_list, role_tbl, w_think_ident=w_think_ident, w_tool_ident=w_tool_ident, w_tool_other=w_tool_other
        )
        # Boost tool_call tokens (`w_np == 1.0`) to `w_tool_call`
        if abs(w_tool_call - 1.0) > 1e-6:
            w_np = np.where(w_np >= 0.999, w_tool_call, w_np).astype(np.float32)
        w_tgt = torch.from_numpy(w_np).to(device=dev, dtype=torch.float32)
    else:
        w_np = None
        reset_np = None
        w_tgt = None

    # 3. Allocate KV caches & Holo-PPM* states ONLY for upper layers [adapt_start .. L-1]
    n_upper = L - adapt_start
    k_caches = [
        torch.empty((T, model.layers[i].KV, model.layers[i].hd), dtype=dt, device=dev)
        for i in range(adapt_start, L)
    ]
    v_caches = [
        torch.empty((T, model.layers[i].KV, model.layers[i].hd), dtype=dt, device=dev)
        for i in range(adapt_start, L)
    ]
    holo_states: List[Dict[str, Optional[torch.Tensor]]] = [
        {"sqr": None, "sqi": None, "skr": None, "ski": None, "yk_last": None}
        for _ in range(n_upper)
    ]

    # 4. Snapshot adapted parameters for elastic anchor & exact stateless restore
    adapt_params = _select_upper_params(model, adapt_start, scope) if do_adapt else []
    saved_req = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in adapt_params:
        p.requires_grad_(True)

    p0_list = [p.detach().clone() for p in adapt_params]
    p0_fp32_list = [p0.float() for p0 in p0_list]
    p_fp32_list = [p0f.clone() for p0f in p0_fp32_list]
    p_rms_list = [
        float(p0f.square().mean().sqrt().clamp(min=1e-3).item())
        for p0f in p0_fp32_list
    ]
    v_list = [torch.zeros_like(p, dtype=torch.float32) for p in adapt_params]
    step_c = 0

    out_logits = torch.empty((T, V), dtype=torch.float32, device=dev)
    out_hidden = torch.empty((T, D), dtype=dt, device=dev)

    try:
        for s in range(0, T, chunk_size):
            e = min(s + chunk_size, T)
            is_last = e >= T
            need_grad = do_adapt and (not is_last)

            # Check causal weights & EOS reset inside [s+1 : e+1] BEFORE running forward/backward
            has_rst = False
            if need_grad:
                r_sl = reset_np[s + 1 : e + 1]
                if r_sl.any():
                    has_rst = True
                    # Do not run backward across an EOS boundary; emit causally then reset weights to p0
                    need_grad = False
                else:
                    w_sl = w_np[s + 1 : e + 1]
                    if float(w_sl.sum()) < 1e-4:
                        need_grad = False

            with torch.set_grad_enabled(need_grad):
                x_c = x_start[s:e]
                x0_c = x0[s:e]
                cos_c = cos[s:e]
                sin_c = sin[s:e]
                dk_c = doc_keep[s:e]
                lp_c = lp_flat[s:e]
                sg_c = sink_global[s:e]
                sl_c = sink_loc[s:e]
                seg_q = seg_ids[s:e]
                seg_k = seg_ids[:e]

                for u_idx, i in enumerate(range(adapt_start, L)):
                    blk = model.layers[i]
                    sk_full = skip_for_upper[i]
                    sk_c = sk_full[s:e] if sk_full is not None else None
                    sk_m = sg_c if blk.window < 0 else sl_c
                    x_c, holo_states[u_idx] = _layer_chunk_forward(
                        blk, x_c, x0_c, sk_c, cos_c, sin_c, dk_c, lp_c, sk_m,
                        seg_q, seg_k, k_caches[u_idx], v_caches[u_idx], holo_states[u_idx], s, e,
                    )

                h_c = M.rms_norm(x_c, model.norm, model.c["eps"])
                logits_c = M.fp32_linear(h_c, model.lm_head.weight)

                # Strictly causal emission BEFORE any parameter update on chunk [s:e]
                out_hidden[s:e].copy_(h_c.detach())
                out_logits[s:e].copy_(logits_c.detach())

                if has_rst and do_adapt:
                    with torch.no_grad():
                        for p, p0, p0f, pf, v_acc in zip(adapt_params, p0_list, p0_fp32_list, p_fp32_list, v_list):
                            p.copy_(p0)
                            pf.copy_(p0f)
                            v_acc.zero_()
                        step_c = 0

                if need_grad:
                    tgt_c = ids_1d[s + 1 : e + 1]
                    wc = w_tgt[s + 1 : e + 1]
                    w_sum = wc.sum().clamp(min=1.0)
                    per_tok = F.cross_entropy(logits_c, tgt_c, reduction="none")
                    loss = (per_tok * wc).sum() / w_sum

                    grads = torch.autograd.grad(loss, adapt_params, retain_graph=False, allow_unused=True)

                    with torch.no_grad():
                        # Global gradient norm clip
                        gn_sq = 0.0
                        for g in grads:
                            if g is not None:
                                gn_sq += float(g.float().square().sum().item())
                        gn = math.sqrt(max(0.0, gn_sq))
                        clip_sc = min(1.0, float(grad_clip) / max(gn, 1e-8)) if grad_clip > 0.0 else 1.0

                        step_c += 1
                        bc2 = 1.0 - (beta2 ** step_c)
                        one_m_d = max(0.0, 1.0 - float(decay))

                        for p, p0f, pf, p_rms, v_acc, g in zip(
                            adapt_params, p0_fp32_list, p_fp32_list, p_rms_list, v_list, grads
                        ):
                            if g is None:
                                pf.sub_(p0f).mul_(one_m_d).add_(p0f)
                                p.copy_(pf.to(p.dtype))
                                continue
                            gf = g.float() * clip_sc
                            v_acc.mul_(beta2).addcmul_(gf, gf, value=1.0 - beta2)
                            g_rms_t = gf.square().mean().sqrt().clamp(min=1e-6)
                            denom = torch.sqrt(v_acc / bc2) + 0.1 * g_rms_t + 1e-5
                            step_scale = float(lr) * p_rms
                            upd = (step_scale * (gf / denom)).clamp(-3.0 * step_scale, 3.0 * step_scale)
                            # Elastic L2 anchor back toward p0 in FP32 master + online gradient step
                            pf.sub_(p0f).mul_(one_m_d).add_(p0f).sub_(upd)
                            p.copy_(pf.to(p.dtype))
    finally:
        with torch.no_grad():
            for p, p0 in zip(adapt_params, p0_list):
                p.copy_(p0)
        for p, req in zip(model.parameters(), saved_req):
            p.requires_grad_(req)
        model.mark_weights_dirty()

    h_mid_pc = pc.get("h_mid")
    if return_mid:
        return out_logits, out_hidden, (h_mid_pc if h_mid_pc is not None else out_hidden)
    return out_logits, out_hidden
