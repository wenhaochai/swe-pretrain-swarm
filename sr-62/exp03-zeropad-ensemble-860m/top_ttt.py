"""Top-K Multi-Layer Turn-Aligned Krause-Empirical-Bayes Causal Dynamic Evaluation (TTT) + Stacked SessionPointer.

Key properties:
  1. Strictly causal (`causal_check` max_diff == 0.0):
     - Bottom `L - top_k` layers run once statically (`model.hidden_prefix`).
     - Top `top_k` layers (Copy-GAU + SwiGLU) + `lm_head` run chunk-by-chunk `[a, b)` with exact KV + Holo-PPM*
       prefix state caching.
     - Chunk boundaries `[a, b)` depend ONLY on prefix `ids[0 : b]` (either fixed `max_chunk`, or turn-aligned
       ending right after `<tool_call>` once `b - a >= min_chunk`).
     - Chunk `[a, b)` records `h_out[a:b]` and `logits_out[a:b]` BEFORE taking the causal gradient step on
       targets `ids[a+1 : b+1]` (max index `b`), which ONLY affects chunks starting at `>= b`.
  2. Strictly stateless between `M.logits()` calls: operates ONLY on local FP32 clones of adapted weights;
     never mutates saved model weights in-place.
  3. Scale-invariant, explosion-proof Krause-Empirical-Bayes update:
     - `lm_head`: Empirical-Bayes bounded per-row preconditioning (`clamp(sqrt(f_mean / (f_r + 0.5*f_mean)), 0.25, 1.5)`
       — zero rare-row 50x explosion!) + chunk-length-invariant scaling `(w_denom / 256.0)` + per-row norm cap
       + token-invariant L2 spring decay toward `W_0`.
     - Trunk 2D matrices (`w_u, w_o, w_gate, w_up, w_down`, optionally `w_q, w_k, w_v`): running Krause-RMS
       normalization (`sqrt(ema_g2)`) scaled by `p_rms` so `eta_trunk` is a true dimensionless relative step size,
       plus Frobenius step clamp (`<= 2.5 * eta_trunk * ||p0||_F`) and token-invariant L2 spring decay toward `p0`.
  4. Seamless stacking with `SessionPointer`: returns BOTH `(h_adapted, logits_adapted)` so `SessionPointer`
     operates directly on the TTT-adapted hidden states and log-probabilities.
"""
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M


def build_causal_chunks(
    ids_np: np.ndarray,
    max_chunk: int = 512,
    min_chunk: int = 48,
    split_ids: Optional[Sequence[int]] = None,
    turn_align: bool = True,
) -> List[Tuple[int, int]]:
    """Strictly left-to-right causal chunk partition of `[0, T)`.

    Every boundary `b` depends ONLY on `ids_np[0 : b]`:
      - Ends a chunk at `b` if `b - a >= max_chunk` OR
        (`turn_align` and `b - a >= min_chunk` and `ids_np[b - 1]` is in `split_ids`).
    """
    T = int(len(ids_np))
    if T == 0:
        return []
    mc = max(16, int(max_chunk))
    mn = max(8, min(mc, int(min_chunk)))
    s_set = set(int(x) for x in (split_ids or ()) if x is not None and int(x) >= 0)
    if (not turn_align) or (not s_set):
        return [(a, min(a + mc, T)) for a in range(0, T, mc)]

    chunks: List[Tuple[int, int]] = []
    a = 0
    while a < T:
        lim = min(a + mc, T)
        b = lim
        if a + mn < lim:
            seg = ids_np[a + mn - 1 : lim - 1]
            # Find earliest position `j` in [a + mn - 1, lim - 1) where ids_np[j] in s_set -> b = j + 1
            hit = None
            for sid in s_set:
                pos = np.flatnonzero(seg == sid)
                if len(pos) > 0:
                    cand = a + mn + int(pos[0])
                    if hit is None or cand < hit:
                        hit = cand
            if hit is not None:
                b = hit
        chunks.append((a, b))
        a = b
    return chunks


def compute_ttt_role_weights(
    ids_list,
    role_tbl: dict,
    w_think_ident: float = 0.20,
    w_think_other: float = 0.05,
    w_tool_ident: float = 0.90,
    w_tool_other: float = 0.50,
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-lookahead causal role weight & `<eos>` reset scanner (extension of `model.compute_causal_role_and_reset`)."""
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

    role = 0
    sub = 0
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
            tail = (tail + b_tok)[-64:]
            tag_win -= 1
            if tail.endswith(b"<|start_header_id|>"):
                in_hdr = True
                is_ctrl = True
            elif tid == eot_id or tail.endswith(b"<|im_end|>"):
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
            elif not in_hdr:
                recent = tail[-(len(b_tok) + 16):]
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
            w[i] = 1.0
        elif sub == 1:
            w[i] = w_think_ident if ident else w_think_other
        elif sub == 3 or role == 4:
            w[i] = w_tool_ident if ident else w_tool_other
        elif role == 3:
            w[i] = 0.0
        elif role == 1:
            w[i] = 0.65 if ident else 0.25
        elif role == 2:
            w[i] = 0.75 if ident else 0.30
        else:
            w[i] = 0.65 if ident else 0.25
        prev_id = tid
    return w, reset_on_tgt


# ------------------------------------------------------------ exact chunked Copy-GAU + SwiGLU primitives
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
    """Differentiable O(log C) Hillis-Steele parallel prefix scan for Holo-PPM* + AtomBridge + 1-hop KeyShift."""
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
        q0_hi = q0_hi * (1.0 + lp.view(N, 1, 1) * ss_gain[:q_sz].float().view(1, q_sz, 1))
    k0_hi = kf[:, :q_sz, 32:] + ak0 * ve_f[:, :q_sz, 32:]
    q_q0 = torch.cat([qf[:, :q_sz, :32], q0_hi], dim=-1)
    k_q0 = torch.cat([kf[:, :q_sz, :32], k0_hi], dim=-1)

    # Quarters 1..3: Multi-scale Spectral Negacyclic Holo-PPM* + AtomBridge + RMSNorm
    H_holo = H - q_sz
    th = (2.0 * torch.arange(16, dtype=torch.float32, device=qf.device) + 1.0) * (math.pi / 32.0)
    cr, ci = torch.cos(th).view(1, 16), torch.sin(th).view(1, 16)
    g = (0.90 * torch.sigmoid(holo_logit[q_sz:].float())).view(H_holo, 1)
    ar, ai = g * cr, g * ci

    aq_h = atom_q[q_sz:].float().view(1, H_holo, 1)
    ak_h = atom_k[q_sz:].float().view(1, H_holo, 1)
    xq = qf[:, q_sz:, 32:] + aq_h * ve_f[:, q_sz:, 32:]
    xk = kf[:, q_sz:, 32:] + ak_h * ve_f[:, q_sz:, 32:]

    zq = torch.complex(xq[:, :, :16], xq[:, :, 16:])
    zk = torch.complex(xk[:, :, :16], xk[:, :, 16:])
    a_base = torch.complex(ar, ai)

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

    rsq = torch.rsqrt((sq.real.square() + sq.imag.square()).sum(dim=-1, keepdim=True) * (1.0 / 32.0) + 1e-4)
    rsk = torch.rsqrt((sk.real.square() + sk.imag.square()).sum(dim=-1, keepdim=True) * (1.0 / 32.0) + 1e-4)
    yq = torch.cat([sq.real * rsq, sq.imag * rsq], dim=-1)
    yk = torch.cat([sk.real * rsk, sk.imag * rsk], dim=-1)

    sq_sc = holo_scale_q[q_sz:].float().view(1, H_holo, 1)
    sk_sc = holo_scale_k[q_sz:].float().view(1, H_holo, 1)
    q_hi_out = yq * sq_sc
    if has_ss:
        q_hi_out = q_hi_out * (1.0 + lp.view(N, 1, 1) * ss_gain[q_sz:].float().view(1, H_holo, 1))

    yk_0 = prev_yk_last.unsqueeze(0) if prev_yk_last is not None else torch.zeros_like(yk[:1])
    yk_prev = torch.cat([yk_0, yk[:-1]], dim=0) if N > 1 else yk_0
    k_hi_out = torch.where(dk.view(N, 1, 1), yk_prev * sk_sc, torch.zeros_like(yk))

    q_rest = torch.cat([qf[:, q_sz:, :32], q_hi_out], dim=-1)
    k_rest = torch.cat([kf[:, q_sz:, :32], k_hi_out], dim=-1)
    next_state = (sq[-1].detach(), sk[-1].detach(), yk[-1].detach())
    return torch.cat([q_q0, q_rest], dim=1), torch.cat([k_q0, k_rest], dim=1), next_state


def _sdpa_rect_causal(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int) -> torch.Tensor:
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
    yi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=mask, enable_gqa=(q.shape[1] != k.shape[1]))
    return yi.squeeze(0).transpose(0, 1).to(q.dtype)


def _rect_varlen_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int) -> torch.Tensor:
    Sq, Sk = q.shape[0], k.shape[0]
    if q.is_cuda:
        fa3, glob_ok, win_ok = M.get_fa3_caps(q.shape[1], k.shape[1], q.shape[2])
        if fa3 is not None and ((window < 0 and glob_ok) or (window > 0 and win_ok)):
            cu_q = torch.tensor([0, Sq], dtype=torch.int32, device=q.device)
            cu_k = torch.tensor([0, Sk], dtype=torch.int32, device=q.device)
            if window < 0:
                o = fa3.flash_attn_varlen_func(q, k, v, cu_q, cu_k, Sq, Sk, causal=True)
            else:
                o = fa3.flash_attn_varlen_func(q, k, v, cu_q, cu_k, Sq, Sk, causal=True, window_size=(window, 0))
            o = (o[0] if isinstance(o, tuple) else o).contiguous()
            return M._EnsureContigGrad.apply(o)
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
) -> torch.Tensor:
    L_c = q_c.shape[0]
    resets = np.flatnonzero(~dk_c_np)
    if len(resets) == 0 or (len(resets) == 1 and int(resets[0]) == 0):
        seg_s = s if (len(resets) == 1 and int(resets[0]) == 0) else seg_start
        k_lo = seg_s if window < 0 else max(seg_s, s - window)
        if k_lo < s:
            K_cat = torch.cat([k_cache[k_lo:s], k_c], dim=0).contiguous()
            V_cat = torch.cat([v_cache[k_lo:s], v_c], dim=0).contiguous()
        else:
            K_cat, V_cat = k_c.contiguous(), v_c.contiguous()
        return _rect_varlen_attn(q_c.contiguous(), K_cat, V_cat, window)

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
        outs.append(_rect_varlen_attn(qi, ki, vi, window))
    return torch.cat(outs, dim=0)


def _layer_chunk_forward(
    blk,
    x_c: torch.Tensor,
    x0_c: torch.Tensor,
    skip_c: Optional[torch.Tensor],
    cos_c: torch.Tensor,
    sin_c: torch.Tensor,
    dk_c: torch.Tensor,
    dk_c_np: np.ndarray,
    lp_c: torch.Tensor,
    sk_mask_c: torch.Tensor,
    w_dict: Dict[str, torch.Tensor],
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    s: int,
    seg_start: int,
    prev_holo_state,
    prev_k_hi_last,
):
    N = x_c.shape[0]
    dt = x_c.dtype
    eps = blk.eps
    H, KV, hd, r_dim, veg_dim = blk.H, blk.KV, blk.hd, blk.r_dim, blk.veg_dim

    x_in = x_c * blk.resid_scale.to(dt) + x0_c * blk.x0_scale.to(dt)
    if skip_c is not None and blk.skip_scale is not None:
        x_in = x_in + skip_c * blk.skip_scale.to(dt)
    h = F.rms_norm(x_in.float(), (x_in.shape[-1],), weight=blk.input_layernorm, eps=eps).to(dt)

    wu = w_dict["w_u"]
    wv = w_dict["w_v"]
    wq = w_dict["w_q"]
    wk = w_dict["w_k"]
    wo = w_dict["w_o"]
    wve = blk.w_ve.weight

    u = F.silu(F.linear(h, wu.to(dt)))
    v_raw = F.linear(h, wv.to(dt))
    q_raw = F.linear(h, wq.to(dt))
    k_raw = F.linear(h, wk.to(dt))
    ve = F.linear(x0_c, wve.to(dt))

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
    if blk.ss_gain is not None and lp_c is not None:
        ss_scale = 1.0 + lp_c.view(N, 1, 1) * blk.ss_gain.view(1, H, 1).float()
        qf = torch.cat([qf[:, :, :32] * ss_scale, qf[:, :, 32:]], dim=-1) if has_holo else (qf * ss_scale)
    qf = M.apply_partial_rope_f32(qf, cos_c, sin_c, r_dim)
    kf = M.apply_partial_rope_f32(kf, cos_c, sin_c, r_dim)

    has_rec = (blk.rec_lin is not None) and (blk.rec_log is not None) and (lp_c is not None) and (r_dim == 32) and (N > 0)
    if has_rec:
        lp_1d = lp_c.reshape(N).float()
        t_lin = (torch.exp(lp_1d) - 1.0) * (16.0 / 65536.0)
        t_log = lp_1d * (1.0 / 8.31801025)
        qf = qf.clone()
        kf = kf.clone()
        qf[:, :, 15] = 8.0 * blk.rec_lin.float().view(1, H)
        qf[:, :, 31] = 8.0 * blk.rec_log.float().view(1, H)
        kf[:, :, 15] = t_lin.view(N, 1)
        kf[:, :, 31] = t_log.view(N, 1)

    next_holo_state = prev_holo_state
    next_k_hi_last = prev_k_hi_last
    if has_holo:
        qf, kf, next_holo_state = _apply_holo_chunk_scan(
            qf, kf, ve.view(N, KV, hd).float(), dk_c, lp_c, blk.ss_gain,
            blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k,
            prev_holo_state,
        )
    elif blk.do_shift and r_dim < hd and N > 0:
        k_hi = kf[:, :, r_dim:]
        k0 = prev_k_hi_last.unsqueeze(0) if prev_k_hi_last is not None else torch.zeros_like(k_hi[:1])
        k_prev = torch.cat([k0, k_hi[:-1]], dim=0) if N > 1 else k0
        k_sh = torch.where(dk_c.view(N, 1, 1), k_prev, torch.zeros_like(k_hi))
        kf = torch.cat([kf[:, :, :r_dim], k_sh], dim=-1)
        next_k_hi_last = k_hi[-1].detach()

    q_out = qf.to(dt).contiguous()
    if blk.k_sink is not None and sk_mask_c is not None and N > 0:
        sm = sk_mask_c.view(N, 1, 1)
        ks_f = blk.k_sink.view(1, KV, hd).float().expand(N, KV, hd)
        if has_rec:
            ks_f = ks_f.clone()
            ks_f[:, :, 15] = ks_f[:, :, 15] + t_lin.view(N, 1)
            ks_f[:, :, 31] = ks_f[:, :, 31] + t_log.view(N, 1)
        k_out = torch.where(sm, ks_f.to(dt), kf.to(dt)).contiguous()
        v = torch.where(sm, torch.zeros_like(v), v).contiguous()
    else:
        k_out = kf.to(dt).contiguous()

    av = _gau_kv_chunk_attn(q_out, k_out, v, k_cache, v_cache, s, seg_start, dk_c_np, blk.window)
    k_cache[s : s + N].copy_(k_out.detach())
    v_cache[s : s + N].copy_(v.detach())

    x_mid = M.gau_post(
        x_c, u, av, v, blk.diag_beta, wo, blk.post_gau_layernorm,
        blk.KV, blk.G_q, blk.g_u, blk.hd, eps,
        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
    )
    if blk.mlp_dim > 0:
        h_mlp = M.rms_norm(x_mid, blk.mlp_layernorm, eps)
        g = F.linear(h_mlp, w_dict["w_gate"].to(dt))
        up = F.linear(h_mlp, w_dict["w_up"].to(dt))
        act = (F.silu(g.float()) * up.float()).to(dt)
        o_mlp = F.linear(act, w_dict["w_down"].to(dt))
        x_out = x_mid + M.rms_norm(o_mlp, blk.post_mlp_layernorm, eps)
    else:
        x_out = x_mid
    return x_out, next_holo_state, next_k_hi_last


# ------------------------------------------------------------ Main Top-K Causal TTT Engine
def _build_head_inv_scale(head_fisher: Optional[torch.Tensor], V: int, device: torch.device) -> torch.Tensor:
    """Empirical-Bayes bounded per-row preconditioning with range [0.35, 1.45] (immune to rare-row explosion)."""
    if head_fisher is None:
        return torch.ones(V, dtype=torch.float32, device=device)
    hf = head_fisher.to(device=device, dtype=torch.float32).clamp(min=0.0)
    f_mean = hf.mean().clamp(min=1e-12)
    return torch.sqrt(f_mean / (hf + 0.5 * f_mean)).clamp(0.35, 1.45)


def run_last_swiglu_sph_ttt(
    model,
    ids_1d: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    dk: torch.Tensor,
    lp: torch.Tensor,
    sink_loc: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    head_fisher: Optional[torch.Tensor],
    cfg: dict,
    bij_lut: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-KV-staleness, zero-autograd, zero-GPU-sync analytical Last-Layer SwiGLU (`W_down`) + Multi-Timescale
    Spherical-Tangent `lm_head` + Escape-Conjugate Coupling causal TTT (`causal_max_diff == 0.0`).

    Runs all `L` attention layers + layer `L-1`'s `w_gate`/`w_up` ONCE statically at full SM90 Triton+FA3 speed,
    then analytically adapts `blk_last.w_down` (`[D, mlp_dim]`) and `lm_head` (`[V, D]`) in chunks `[a, b)`,
    returning TTT-adapted `(h_out, logits_out)` for downstream `SessionPointer-V2` + `RenderCopy-V2`.
    """
    dev = ids_1d.device
    T = int(ids_1d.shape[0])
    D = int(model.c["hidden"])
    V = int(model.lm_head.weight.shape[0])
    L = len(model.layers)

    with torch.no_grad():
        cu, max_len, _, _ = M.doc_boundaries_and_pos(ids_1d[None], eos_id=int(model.c.get("eos_id", M.EOS_ID)))
        if L == 0 or model.layers[-1].mlp_dim <= 0:
            h_static = model.hidden(ids_1d, cos, sin, dk, cu, max(1, max_len), log_pos=lp, sink_local=sink_loc).detach()
            Wh0 = model.lm_head.weight.detach().float()
            logits_out = M.dyn_logits_from_h_static(
                Wh0, h_static, ids_1d, w_tgt, w_np, reset_np, head_fisher, cfg, bij_lut=bij_lut
            )
            return h_static, logits_out

        x_mid, z_ffn = model.hidden(
            ids_1d, cos, sin, dk, cu, max(1, max_len), log_pos=lp, sink_local=sink_loc, return_last_swiglu=True
        )
        if z_ffn is None:
            Wh0 = model.lm_head.weight.detach().float()
            logits_out = M.dyn_logits_from_h_static(
                Wh0, x_mid, ids_1d, w_tgt, w_np, reset_np, head_fisher, cfg, bij_lut=bij_lut
            )
            return x_mid, logits_out

        blk = model.layers[-1]
        dt = x_mid.dtype
        eps_mlp = float(blk.eps)
        eps_fin = float(model.c["eps"])
        g_post_mlp = blk.post_mlp_layernorm.detach().float().view(1, D)
        g_norm = model.norm.detach().float().view(1, D)

        W_down_0 = blk.w_down.weight.detach().float()
        W_down = W_down_0.clone()
        wd_frob = torch.linalg.matrix_norm(W_down_0).clamp(min=1e-6)
        wd_rms = wd_frob / math.sqrt(float(W_down_0.numel()))

        Wh0 = model.lm_head.weight.detach().float()
        W_cur = Wh0.clone()

        chunk = max(64, int(cfg.get("chunk", 256)))
        eta_down = float(cfg.get("eta_down", 0.0010))
        lam_down = float(cfg.get("lam_down", 0.04))
        eta_u = float(cfg.get("eta_ultra", 0.0))
        eta_f = float(cfg.get("eta_fast", 0.0))
        eta_s = float(cfg.get("eta_slow", 0.0))
        dec_u = float(cfg.get("dec_ultra", 0.28))
        dec_f = float(cfg.get("dec_fast", 0.065))
        dec_s = float(cfg.get("dec_slow", 0.005))
        gamma_conj = float(cfg.get("gamma_conj", 0.15))
        gamma_neg = float(cfg.get("gamma_neg", 1.0))
        max_rel_tan = float(cfg.get("max_rel_tan", 0.28))
        step_clip_rel = float(cfg.get("step_clip_rel", 0.35))

        use_conj = (gamma_conj > 0.0) and (bij_lut is not None)
        use_head = (eta_u + eta_f + eta_s) > 0.0
        use_down = eta_down > 0.0

        r0_head = torch.linalg.vector_norm(Wh0, dim=-1, keepdim=True).clamp(min=1e-10)
        w0_unit = Wh0 / r0_head
        delta_u = torch.zeros_like(Wh0) if eta_u > 0.0 else None
        delta_f = torch.zeros_like(Wh0) if eta_f > 0.0 else None
        delta_s = torch.zeros_like(Wh0) if eta_s > 0.0 else None
        acc_g2 = torch.zeros(V, dtype=torch.float32, device=dev)
        phi_prior = (
            head_fisher.to(device=dev, dtype=torch.float32)
            if head_fisher is not None
            else torch.ones(V, dtype=torch.float32, device=dev)
        )
        sat_scale = 0.5 * float(D)
        inv_D = 1.0 / float(D)

        has_ema_d = False
        ema_g2_d = None

        sched = M._precompute_chunk_sched(w_np, reset_np, T, chunk)
        neg_ones = torch.full((chunk, 1), -1.0, dtype=torch.float32, device=dev)

        keep_static_h = bool(cfg.get("keep_static_h", True))
        if keep_static_h:
            # Compute unperturbed h_static once so SessionPointer-V2 stays 100% in-distribution with its Wolpert fit
            h_out = torch.empty((T, D), dtype=dt, device=dev)
            W_down_0_dt = W_down_0.to(dt)
            for i0 in range(0, T, 4096):
                j0 = min(T, i0 + 4096)
                o0 = torch.mm(z_ffn[i0:j0], W_down_0_dt.t()).float()
                u0 = o0 * torch.rsqrt(o0.square().mean(dim=-1, keepdim=True) + eps_mlp)
                x0_f = x_mid[i0:j0].float() + u0 * g_post_mlp
                u_f0 = x0_f * torch.rsqrt(x0_f.square().mean(dim=-1, keepdim=True) + eps_fin)
                h_out[i0:j0] = (u_f0 * g_norm).to(dt)
        else:
            h_out = torch.empty((T, D), dtype=dt, device=dev)
        logits_out = torch.empty((T, V), dtype=torch.float32, device=dev)

        for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
            m = b - a
            z_c = z_ffn[a:b]
            xm_c = x_mid[a:b]

            o_mlp = torch.mm(z_c.float(), W_down.t())
            r_mlp = torch.rsqrt(o_mlp.square().mean(dim=-1, keepdim=True) + eps_mlp)
            u_mlp = o_mlp * r_mlp
            x_out = xm_c.float() + u_mlp * g_post_mlp

            r_fin = torch.rsqrt(x_out.square().mean(dim=-1, keepdim=True) + eps_fin)
            u_fin = x_out * r_fin
            h_c_fp32 = u_fin * g_norm
            h_c = h_c_fp32.to(dt)

            # Pure-FP32 lm_head matmul eliminates the BF16 0.25 ULP cliff on Hopper (sr-34 #5b6ef1a)
            logits_c = torch.mm(h_c_fp32, W_cur.t())

            if not keep_static_h:
                h_out[a:b] = h_c
            logits_out[a:b] = logits_c
            if b >= T:
                break

            if has_rst:
                if delta_u is not None:
                    delta_u.zero_()
                if delta_f is not None:
                    delta_f.zero_()
                if delta_s is not None:
                    delta_s.zero_()
                acc_g2.zero_()
                W_down.copy_(W_down_0)
                has_ema_d = False
                if not do_upd:
                    W_cur.copy_(Wh0)
                    continue

            if not do_upd or (not use_head and not use_down):
                continue

            tgt_c = ids_1d[a + 1 : b + 1]
            wc = w_tgt[a + 1 : b + 1]
            if rst_pos > 0:
                wc = wc.clone()
                wc[:rst_pos] = 0.0

            inv_m = 1.0 / float(max(1, m))
            probs_c = torch.softmax(logits_c, dim=-1)
            if abs(gamma_neg - 1.0) > 1e-6:
                probs_c.mul_(gamma_neg)
            if use_conj:
                ct_c = bij_lut.index_select(0, tgt_c)
                has_c = ct_c >= 0
                tgt_sub = torch.where(has_c, -(1.0 - gamma_conj), -1.0).unsqueeze(1)
                conj_sub = torch.where(has_c, -gamma_conj, 0.0).unsqueeze(1)
                dl = probs_c
                dl.scatter_add_(1, tgt_c[:, None], tgt_sub)
                dl.scatter_add_(1, ct_c.clamp(min=0)[:, None], conj_sub)
            else:
                dl = probs_c
                dl.scatter_add_(1, tgt_c[:, None], neg_ones[:m])
            dl.mul_((wc * inv_m)[:, None])

            # Analytical chain rule to W_down BEFORE mutating W_cur
            if use_down:
                dh_c = torch.mm(dl, W_cur)
                gh_fin = dh_c * g_norm
                dx_out = r_fin * (gh_fin - u_fin * (gh_fin * u_fin).mean(dim=-1, keepdim=True))
                gh_mlp = dx_out * g_post_mlp
                do_mlp = r_mlp * (gh_mlp - u_mlp * (gh_mlp * u_mlp).mean(dim=-1, keepdim=True))
                g_down = torch.mm(do_mlp.t(), z_c.float())

                g2_cur = g_down.square().mean()
                if not has_ema_d:
                    ema_g2_d = g2_cur
                    has_ema_d = True
                else:
                    ema_g2_d = 0.80 * ema_g2_d + 0.20 * g2_cur
                step_d = g_down * (eta_down * wd_rms * torch.rsqrt(ema_g2_d.clamp(min=1e-14)))
                sn_d = torch.linalg.matrix_norm(step_d).clamp(min=1e-12)
                step_d.mul_(torch.clamp((2.5 * eta_down * wd_frob) / sn_d, max=1.0))
                lam_d_eff = 1.0 - (1.0 - lam_down) ** (float(m) / 512.0)
                W_down.sub_(W_down_0).mul_(1.0 - lam_d_eff).add_(W_down_0).sub_(step_d)

            # Multi-timescale Spherical-Tangent lm_head update (pure FP32 gradient)
            if use_head:
                g_raw = torch.mm(dl.t(), h_c_fp32)
                h_rms = h_c_fp32.square().mean().sqrt().clamp(min=1e-6)
                g_h = g_raw / h_rms

                acc_g2.add_(g_h.square().sum(dim=-1), alpha=inv_D)
                row_pre = phi_prior * torch.rsqrt(1.0 + sat_scale * acc_g2)
                u_h = (g_h * row_pre[:, None]) * r0_head

                u_perp = u_h - (u_h * w0_unit).sum(dim=-1, keepdim=True) * w0_unit
                u_norm = torch.linalg.vector_norm(u_perp, dim=-1, keepdim=True)
                u_perp.mul_(torch.clamp((step_clip_rel * r0_head) / u_norm.clamp(min=1e-12), max=1.0))

                eff_len = eff_gate * (float(m) / 128.0)
                delta_tot = None
                if delta_u is not None:
                    delta_u.mul_(max(0.0, 1.0 - min(0.95, dec_u * eff_len))).add_(u_perp, alpha=-eta_u)
                    delta_tot = delta_u.clone()
                if delta_f is not None:
                    delta_f.mul_(max(0.0, 1.0 - min(0.95, dec_f * eff_len))).add_(u_perp, alpha=-eta_f)
                    delta_tot = delta_f.clone() if delta_tot is None else delta_tot.add_(delta_f)
                if delta_s is not None:
                    delta_s.mul_(max(0.0, 1.0 - min(0.95, dec_s * eff_len))).add_(u_perp, alpha=-eta_s)
                    delta_tot = delta_s.clone() if delta_tot is None else delta_tot.add_(delta_s)

                delta_tot.sub_((delta_tot * w0_unit).sum(dim=-1, keepdim=True) * w0_unit)
                d_norm = torch.linalg.vector_norm(delta_tot, dim=-1, keepdim=True)
                delta_tot.mul_(torch.clamp((max_rel_tan * r0_head) / d_norm.clamp(min=1e-12), max=1.0))
                W_new = Wh0 + delta_tot
                W_cur.copy_(W_new * (r0_head / torch.linalg.vector_norm(W_new, dim=-1, keepdim=True).clamp(min=1e-10)))

        del x_mid, z_ffn
    return h_out, logits_out


def run_top_k_ttt(
    model,
    ids_1d: torch.Tensor,
    ids_cpu_list: List[int],
    cos: torch.Tensor,
    sin: torch.Tensor,
    dk: torch.Tensor,
    lp: torch.Tensor,
    sink_global: torch.Tensor,
    sink_loc: torch.Tensor,
    role_tbl: dict,
    head_fisher: Optional[torch.Tensor],
    cfg: dict,
    split_ids: Optional[Sequence[int]] = None,
    bij_lut: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Runs strictly causal, stateless Dual-Rate Spherical-Head / Top-K Multi-Layer TTT on a single window `[T]`.

    Supported `cfg["mode"]`:
      - `"sph_multits"`: zero-autograd, zero-stale-KV 2TS/3TS Spherical-Tangent `lm_head` + Escape-Conjugate Coupling
      - `"top_k_sph"`: Top-K Upper-Trunk Krause-RMS + 2TS Spherical-Tangent `lm_head` + Escape-Conjugate Coupling
      - `"top_k_rms"`: Top-K Upper-Trunk + Empirical-Bayes `lm_head` Krause-RMS (default for legacy configs)

    Returns `(h_out [T, D] act_dtype, logits_out [T, V] float32)`.
    """
    dev = ids_1d.device
    T = int(ids_1d.shape[0])
    L = len(model.layers)
    D = int(model.c["hidden"])
    V = int(model.lm_head.weight.shape[0])

    mode = str(cfg.get("mode", "top_k_rms"))
    top_k = max(0, min(L, int(cfg.get("top_k", 4))))
    adapt_mode = str(cfg.get("adapt_mode", "mlp_gau"))  # "mlp_gau" | "full"
    max_chunk = int(cfg.get("max_chunk", 512))
    min_chunk = int(cfg.get("min_chunk", 48))
    turn_align = bool(cfg.get("turn_align", True))
    eta_trunk = float(cfg.get("eta_trunk", 0.0))
    eta_head = float(cfg.get("eta_head", 0.0))
    lam_trunk = float(cfg.get("lam_trunk", 0.04))
    lam_head = float(cfg.get("lam_head", 0.04))
    max_row_step = float(cfg.get("max_row_step", 0.08))
    w_think_ident = float(cfg.get("w_think_ident", 0.20))
    w_think_other = float(cfg.get("w_think_other", 0.05))
    w_tool_ident = float(cfg.get("w_tool_ident", 0.90))
    w_tool_other = float(cfg.get("w_tool_other", 0.50))

    ids_np = np.asarray(ids_cpu_list, dtype=np.int64)
    w_np, reset_np = compute_ttt_role_weights(
        ids_cpu_list, role_tbl,
        w_think_ident=w_think_ident,
        w_think_other=w_think_other,
        w_tool_ident=w_tool_ident,
        w_tool_other=w_tool_other,
    )
    w_tgt = torch.from_numpy(w_np).to(device=dev, dtype=torch.float32)

    # Fast Path A0: Zero-autograd, zero-KV-staleness Analytical Last-Layer SwiGLU (W_down) + Multi-TS Spherical Head
    if mode == "last_swiglu_sph":
        return run_last_swiglu_sph_ttt(
            model, ids_1d, cos, sin, dk, lp, sink_loc, w_tgt, w_np, reset_np, head_fisher, cfg, bij_lut=bij_lut
        )

    # Fast Path A: Zero-autograd, zero-stale-KV Multi-Timescale Spherical Head DynEval (`causal_max_diff == 0.0`)
    if mode == "sph_multits":
        with torch.no_grad():
            cu, max_len, _, _ = M.doc_boundaries_and_pos(ids_1d[None], eos_id=int(model.c.get("eos_id", M.EOS_ID)))
            h_static = model.hidden(ids_1d, cos, sin, dk, cu, max(1, max_len), log_pos=lp, sink_local=sink_loc).detach()
            Wh0 = model.lm_head.weight.detach().float()
            logits_out = M.dyn_logits_from_h_static(
                Wh0, h_static, ids_1d, w_tgt, w_np, reset_np, head_fisher, cfg, bij_lut=bij_lut
            )
        return h_static, logits_out

    # Apply causal 2D Layout-RoPE once here for legacy chunked top-K layers (model.hidden applies it internally)
    cos, sin = model.apply_layout_rope(ids_1d, dk, cos, sin)

    chunks = build_causal_chunks(ids_np, max_chunk=max_chunk, min_chunk=min_chunk, split_ids=split_ids, turn_align=turn_align)

    inv_scale_r = _build_head_inv_scale(head_fisher, V, dev)
    w_head_0 = model.lm_head.weight.detach().float()
    row_rms_0 = w_head_0.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    # Fast Path B: head-only RMS TTT (`top_k == 0`)
    if top_k == 0 or eta_trunk <= 0.0:
        with torch.no_grad():
            cu, max_len, _, _ = M.doc_boundaries_and_pos(ids_1d[None], eos_id=int(model.c.get("eos_id", M.EOS_ID)))
            h_static = model.hidden(ids_1d, cos, sin, dk, cu, max(1, max_len), log_pos=lp, sink_local=sink_loc).detach()
        dt_h = h_static.dtype
        logits_out = torch.empty((T, V), dtype=torch.float32, device=dev)
        if eta_head <= 0.0:
            W_bf = model.lm_head.weight.to(dt_h)
            with torch.no_grad():
                for i in range(0, T, 4096):
                    logits_out[i : i + 4096] = (h_static[i : i + 4096] @ W_bf.t()).float()
            return h_static, logits_out

        w_head = w_head_0.clone()
        with torch.no_grad():
            for a, b in chunks:
                C = b - a
                hc = h_static[a:b].float()
                lc = hc @ w_head.t()
                logits_out[a:b] = lc
                if b >= T:
                    continue
                if bool(reset_np[a + 1 : b + 1].any()):
                    w_head.copy_(w_head_0)
                    continue
                wc = w_tgt[a + 1 : b + 1]
                w_sum = float(wc.sum().item())
                if w_sum <= 0.5:
                    continue
                w_denom = max(w_sum, 64.0)
                tgts = ids_1d[a + 1 : b + 1]
                probs = F.softmax(lc, dim=-1)
                probs.scatter_add_(1, tgts[:, None], torch.full((C, 1), -1.0, device=dev, dtype=torch.float32))
                probs.mul_((wc / w_denom)[:, None])
                g_head = probs.t() @ hc
                g_head.mul_(inv_scale_r[:, None] * (w_denom / 256.0))
                step_h = g_head * eta_head
                sn = step_h.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                step_h.mul_(torch.clamp((max_row_step * row_rms_0) / sn, max=1.0))
                lam_eff = 1.0 - (1.0 - lam_head) ** (C / 512.0)
                w_head.sub_(w_head_0).mul_(1.0 - lam_eff).add_(w_head_0).sub_(step_h)
        return h_static, logits_out

    # Full Top-K Multi-Layer KV-Cached Causal TTT (`top_k >= 1`), with optional 2TS Spherical Head (`mode == "top_k_sph"`)
    use_sph_head = (mode == "top_k_sph")
    stop_layer = L - top_k
    with torch.no_grad():
        cu, max_len, _, _ = M.doc_boundaries_and_pos(ids_1d[None], eos_id=int(model.c.get("eos_id", M.EOS_ID)))
        x_pref, x0_all, skips_pref, dk_f, lp_f, sg_f, sl_f = model.hidden_prefix(
            ids_1d, cos, sin, dk, cu, max(1, max_len), stop_layer=stop_layer, log_pos=lp, sink_local=sink_loc
        )
    dt = x_pref.dtype
    dk_np = dk_f.detach().cpu().numpy().astype(np.bool_)

    use_unet = bool(model.c.get("unet_skips", True))
    unet_half = L // 2

    trunk_adapt_names = ("w_u", "w_o", "w_gate", "w_up", "w_down") if adapt_mode == "mlp_gau" else (
        "w_u", "w_v", "w_q", "w_k", "w_o", "w_gate", "w_up", "w_down"
    )
    all_layer_w: List[Dict[str, torch.Tensor]] = []
    adapt_entries = []

    for i in range(stop_layer, L):
        blk = model.layers[i]
        wd = {}
        for nm in ("w_u", "w_v", "w_q", "w_k", "w_o", "w_gate", "w_up", "w_down"):
            mod = getattr(blk, nm, None)
            if mod is None:
                continue
            w0 = mod.weight.detach().float()
            if nm in trunk_adapt_names and eta_trunk > 0.0:
                p = w0.clone().requires_grad_(True)
                wd[nm] = p
                p_frob = float(w0.norm().item())
                p_rms = p_frob / math.sqrt(float(w0.numel()))
                adapt_entries.append({
                    "p": p,
                    "p0": w0,
                    "p_rms": max(p_rms, 1e-6),
                    "p_frob": max(p_frob, 1e-6),
                    "ema_g2": None,
                })
            else:
                wd[nm] = w0
        all_layer_w.append(wd)

    w_head = w_head_0.clone().requires_grad_((not use_sph_head) and (eta_head > 0.0))

    # Optional 2TS Spherical Head state when mode == "top_k_sph"
    if use_sph_head:
        sph_eta_f = float(cfg.get("eta_fast", 0.30))
        sph_eta_s = float(cfg.get("eta_slow", 0.10))
        sph_dec_f = float(cfg.get("dec_fast", 0.085))
        sph_dec_s = float(cfg.get("dec_slow", 0.006))
        sph_gamma_conj = float(cfg.get("gamma_conj", 0.15))
        sph_max_rel = float(cfg.get("max_rel_tan", 0.28))
        sph_clip_rel = float(cfg.get("step_clip_rel", 0.35))
        r0_head = torch.linalg.vector_norm(w_head_0, dim=-1, keepdim=True).clamp(min=1e-10)
        w0_unit = w_head_0 / r0_head
        delta_f = torch.zeros_like(w_head_0)
        delta_s = torch.zeros_like(w_head_0)
        acc_g2 = torch.zeros(V, dtype=torch.float32, device=dev)
        phi_prior = head_fisher.to(device=dev, dtype=torch.float32) if head_fisher is not None else torch.ones(V, dtype=torch.float32, device=dev)
        sat_scale = 0.5 * float(D)
        inv_D = 1.0 / float(D)
        use_conj = (sph_gamma_conj > 0.0) and (bij_lut is not None)

    k_caches = [
        torch.empty((T, model.layers[i].KV, model.layers[i].hd), dtype=dt, device=dev)
        for i in range(stop_layer, L)
    ]
    v_caches = [
        torch.empty((T, model.layers[i].KV, model.layers[i].hd), dtype=dt, device=dev)
        for i in range(stop_layer, L)
    ]
    holo_states = [None for _ in range(top_k)]
    k_hi_lasts = [None for _ in range(top_k)]

    h_out = torch.empty((T, D), dtype=dt, device=dev)
    logits_out = torch.empty((T, V), dtype=torch.float32, device=dev)
    seg_start = 0

    for a, b in chunks:
        C = b - a
        dk_c_np = dk_np[a:b]
        resets_c = np.flatnonzero(~dk_c_np)

        do_update = (b < T) and (eta_trunk > 0.0 or eta_head > 0.0 or use_sph_head)
        has_eos_reset = bool(reset_np[a + 1 : b + 1].any()) if b < T else False
        wc = w_tgt[a + 1 : b + 1] if do_update else None
        w_sum = float(wc.sum().item()) if do_update else 0.0
        need_grad = do_update and (not has_eos_reset) and (w_sum > 0.5)

        with torch.set_grad_enabled(need_grad):
            x_c = x_pref[a:b]
            x0_c = x0_all[a:b]
            cos_c = cos[a:b]
            sin_c = sin[a:b]
            dk_c = dk_f[a:b]
            lp_c = lp_f[a:b]
            chunk_skips = [t[a:b] for t in skips_pref]
            for j in range(top_k):
                li = stop_layer + j
                blk = model.layers[li]
                sk_c = chunk_skips.pop() if (blk.use_skip and chunk_skips) else None
                sk_mask_c = sg_f[a:b] if blk.window < 0 else sl_f[a:b]
                x_c, holo_states[j], k_hi_lasts[j] = _layer_chunk_forward(
                    blk, x_c, x0_c, sk_c, cos_c, sin_c, dk_c, dk_c_np, lp_c, sk_mask_c,
                    all_layer_w[j], k_caches[j], v_caches[j], a, seg_start,
                    holo_states[j], k_hi_lasts[j],
                )
                if use_unet and li < unet_half:
                    chunk_skips.append(x_c)
            h_c = M.rms_norm(x_c, model.norm, model.c["eps"])
            logits_c = F.linear(h_c.float(), w_head)

            h_out[a:b] = h_c.detach()
            logits_out[a:b] = logits_c.detach()

            if need_grad and (eta_trunk > 0.0 or (not use_sph_head and eta_head > 0.0)):
                w_denom = max(w_sum, 64.0)
                tgts = ids_1d[a + 1 : b + 1]
                ce = F.cross_entropy(logits_c, tgts, reduction="none")
                loss = (ce * wc).sum() / w_denom
                loss.backward()

        if len(resets_c) > 0:
            seg_start = a + int(resets_c[-1])

        if do_update:
            with torch.no_grad():
                if has_eos_reset:
                    for e in adapt_entries:
                        e["p"].copy_(e["p0"])
                        e["p"].grad = None
                        e["ema_g2"] = None
                    w_head.copy_(w_head_0)
                    w_head.grad = None
                    if use_sph_head:
                        delta_f.zero_()
                        delta_s.zero_()
                        acc_g2.zero_()
                elif need_grad:
                    if use_sph_head:
                        tgts_c = ids_1d[a + 1 : b + 1]
                        probs_c = F.softmax(logits_c.detach(), dim=-1)
                        if use_conj:
                            ct_c = bij_lut.index_select(0, tgts_c)
                            has_c = ct_c >= 0
                            tgt_sub = torch.where(has_c, -(1.0 - sph_gamma_conj), -1.0).unsqueeze(1)
                            conj_sub = torch.where(has_c, -sph_gamma_conj, 0.0).unsqueeze(1)
                            probs_c.scatter_add_(1, tgts_c[:, None], tgt_sub)
                            probs_c.scatter_add_(1, ct_c.clamp(min=0)[:, None], conj_sub)
                        else:
                            probs_c.scatter_add_(1, tgts_c[:, None], torch.full((C, 1), -1.0, device=dev, dtype=torch.float32))
                        probs_c.mul_((wc * (1.0 / float(max(1, C))))[:, None])
                        h_det = h_c.detach()
                        g_raw = torch.mm(probs_c.to(dt).t(), h_det).float()
                        h_rms = h_det.float().square().mean().sqrt().clamp(min=1e-6)
                        g_h = g_raw / h_rms
                        acc_g2.add_(g_h.square().sum(dim=-1), alpha=inv_D)
                        row_pre = phi_prior * torch.rsqrt(1.0 + sat_scale * acc_g2)
                        u_h = (g_h * row_pre[:, None]) * r0_head
                        u_perp = u_h - (u_h * w0_unit).sum(dim=-1, keepdim=True) * w0_unit
                        u_norm = torch.linalg.vector_norm(u_perp, dim=-1, keepdim=True)
                        u_perp.mul_(torch.clamp((sph_clip_rel * r0_head) / u_norm.clamp(min=1e-12), max=1.0))
                        eff_g = float(C) / 128.0
                        delta_f.mul_(max(0.0, 1.0 - sph_dec_f * eff_g)).add_(u_perp, alpha=-sph_eta_f)
                        delta_s.mul_(max(0.0, 1.0 - sph_dec_s * eff_g)).add_(u_perp, alpha=-sph_eta_s)
                        delta_tot = delta_f + delta_s
                        delta_tot.sub_((delta_tot * w0_unit).sum(dim=-1, keepdim=True) * w0_unit)
                        d_norm = torch.linalg.vector_norm(delta_tot, dim=-1, keepdim=True)
                        delta_tot.mul_(torch.clamp((sph_max_rel * r0_head) / d_norm.clamp(min=1e-12), max=1.0))
                        w_new = w_head_0 + delta_tot
                        w_head.copy_(w_new * (r0_head / torch.linalg.vector_norm(w_new, dim=-1, keepdim=True).clamp(min=1e-10)))
                    elif eta_head > 0.0 and w_head.grad is not None:
                        w_denom = max(w_sum, 64.0)
                        g_h = w_head.grad.float() * inv_scale_r[:, None] * (w_denom / 256.0)
                        step_h = g_h * eta_head
                        sn = step_h.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                        step_h.mul_(torch.clamp((max_row_step * row_rms_0) / sn, max=1.0))
                        lam_h_eff = 1.0 - (1.0 - lam_head) ** (C / 512.0)
                        w_head.sub_(w_head_0).mul_(1.0 - lam_h_eff).add_(w_head_0).sub_(step_h)
                        w_head.grad = None

                    lam_t_eff = 1.0 - (1.0 - lam_trunk) ** (C / 512.0)
                    for e in adapt_entries:
                        p = e["p"]
                        if p.grad is None:
                            continue
                        g = p.grad.float()
                        g2_cur = float(g.square().mean().item())
                        if e["ema_g2"] is None:
                            e["ema_g2"] = g2_cur
                        else:
                            e["ema_g2"] = 0.80 * e["ema_g2"] + 0.20 * g2_cur
                        denom = math.sqrt(max(e["ema_g2"], 1e-14))
                        step = g * (eta_trunk * e["p_rms"] / denom)
                        s_norm = float(step.norm().item())
                        max_s = 2.5 * eta_trunk * e["p_frob"]
                        if s_norm > max_s and s_norm > 1e-12:
                            step.mul_(max_s / s_norm)
                        p.sub_(e["p0"]).mul_(1.0 - lam_t_eff).add_(e["p0"]).sub_(step)
                        p.grad = None

    return h_out, logits_out


# ------------------------------------------------------------ Pointer + RenderCopy helpers & Holdout Calibration
def apply_pointer_to_logits(
    pointer,
    ids_1d: torch.Tensor,
    h: torch.Tensor,
    logits: torch.Tensor,
    en_id: int,
    ex_id: int,
    et_id: int,
    ids_cpu_list: Optional[List[int]] = None,
    tok=None,
    eos_id: int = -1,
) -> torch.Tensor:
    """Applies `SessionPointer-V2` strictly on `<tool_call>` positions using `(h, logits, field_ids)`."""
    if pointer is None or en_id < 0:
        return logits
    from pointer import call_positions, extract_field_ids
    pos = call_positions(ids_1d, en_id, ex_id, et_id)
    if len(pos) == 0:
        return logits
    field_ids = None
    if tok is not None:
        id_list = ids_cpu_list if ids_cpu_list is not None else ids_1d.detach().cpu().tolist()
        field_ids = extract_field_ids(id_list, tok.pb, en_id, ex_id, et_id).to(ids_1d.device)
        if eos_id < 0:
            eos_id = int(getattr(tok, "eos_id", -1))
    with torch.no_grad():
        state = pointer.prepare(ids_1d, h, eos_id=eos_id)
        out = logits.clone()
        for j in range(0, len(pos), 256):
            sl = pos[j : j + 256]
            out[sl] = pointer(ids_1d, h, sl, logits[sl], state, field_ids=field_ids)
    return out


def _eval_holdout_cfg(
    model,
    ctok,
    head_fisher,
    pointer,
    rendercopy_net,
    holdout_texts: List[str],
    cfg: dict,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
) -> Tuple[float, float, float]:
    """Evaluates a single TTT config on `holdout_texts` in parallel across DDP ranks.

    Returns `(raw_bpb, full_stack_bpb_after_ptr_and_render, wall_s)`.
    """
    from nanotb.score import assistant_spans, span_bytes, tool_args_spans, tool_call_spans
    import rendercopy as RC

    t0 = time.perf_counter()
    V = int(model.c["vocab"])
    eos_id = int(model.c.get("eos_id", M.EOS_ID))
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    role_tbl = M.build_vocab_role_tables(ctok, V, model.c.get("bos_id", M.BOS_ID), eos_id)
    eot_id = int(model.c.get("eot_id", -1))
    if eot_id < 0:
        eot_id = int(role_tbl.get("eot_id", -1))
    en_id = ctok.token_to_id("<tool_call>")
    ex_id = ctok.token_to_id("</tool_call>")
    en_id = -1 if en_id is None else int(en_id)
    ex_id = -1 if ex_id is None else int(ex_id)
    split_ids = [en_id] if en_id >= 0 else []
    _, bij_np, _, _ = M.build_transducer_conjugate_tables(ctok, V)
    bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long) if bool((bij_np >= 0).any()) else None

    S = max(1, seq_len // 2)
    stats = torch.zeros(3, dtype=torch.float64, device=device)

    # Length-balanced snake-sharding across ranks to avoid straggler GPU stalls
    ordered_texts = sorted(holdout_texts, key=len, reverse=True)
    my_texts = []
    for idx_t, t in enumerate(ordered_texts):
        blk_i = idx_t // max(1, world)
        slot = (idx_t % world) if (blk_i % 2 == 0) else (world - 1 - (idx_t % world))
        if slot == rank:
            my_texts.append(t)
    for txt in my_texts:
        ids_full = ctok.encode(txt)
        offs = ctok.token_offsets(txt)
        n = len(ids_full)
        if n < 2:
            continue
        asst_spans = assistant_spans(txt)
        tc_spans = tool_call_spans(txt, asst_spans)
        arg_spans = tool_args_spans(txt, tc_spans)
        arg_bytes = span_bytes(txt, arg_spans)
        if arg_bytes <= 0:
            continue

        arg_mask = np.zeros(n, dtype=np.bool_)
        si = 0
        for ti, (a_ch, b_ch) in enumerate(offs):
            while si < len(arg_spans) and arg_spans[si][1] <= a_ch:
                si += 1
            if si < len(arg_spans) and b_ch > arg_spans[si][0] and a_ch < arg_spans[si][1]:
                arg_mask[ti] = True

        raw_nll_sum = 0.0
        ptr_nll_sum = 0.0
        start = 0
        while start < n:
            end = min(start + seq_len, n)
            win_ids_list = ids_full[start:end]
            ids_t = torch.tensor(win_ids_list, dtype=torch.long, device=device)
            cu, _, pos_ids, dk = M.doc_boundaries_and_pos(ids_t[None], eos_id=eos_id)
            cos = rope[0].index_select(0, pos_ids)
            sin = rope[1].index_select(0, pos_ids)
            lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sl = (~dk) | (ids_t == eot_id) if eot_id >= 0 else (~dk)

            h_w, logits_w = run_top_k_ttt(
                model, ids_t, win_ids_list, cos, sin, dk, lp, (~dk), sl,
                role_tbl, head_fisher, cfg, split_ids=split_ids, bij_lut=bij_lut,
            )
            logits_stack = apply_pointer_to_logits(
                pointer, ids_t, h_w, logits_w, en_id, ex_id, eot_id,
                ids_cpu_list=win_ids_list, tok=ctok,
            )
            if rendercopy_net is not None:
                logits_stack = RC.apply_bonus(win_ids_list, ctok, logits_stack, rendercopy_net)

            score_lo = 1 if start == 0 else (seq_len - S)
            L_w = end - start
            if score_lo < L_w:
                tgt_pos = np.arange(score_lo, L_w, dtype=np.int64)
                keep = arg_mask[start + tgt_pos]
                if bool(keep.any()):
                    sel_tgt = tgt_pos[keep]
                    sel_src = torch.from_numpy(sel_tgt - 1).to(device=device, dtype=torch.long)
                    y = ids_t[torch.from_numpy(sel_tgt).to(device=device, dtype=torch.long)]
                    raw_nll_sum += float(F.cross_entropy(logits_w.index_select(0, sel_src), y, reduction="sum").item())
                    ptr_nll_sum += float(F.cross_entropy(logits_stack.index_select(0, sel_src), y, reduction="sum").item())
            if end >= n:
                break
            start += S

        stats[0] += raw_nll_sum / math.log(2.0)
        stats[1] += ptr_nll_sum / math.log(2.0)
        stats[2] += float(arg_bytes)

    if use_ddp and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt_s = time.perf_counter() - t0
    b_tot = max(float(stats[2].item()), 1.0)
    return float(stats[0].item()) / b_tot, float(stats[1].item()) / b_tot, dt_s


def calibrate_top_ttt(
    model,
    ctok,
    head_fisher,
    pointer,
    holdout_texts: List[str],
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
    max_proj_score_s: float = 200.0,
    rendercopy_net=None,
) -> Tuple[dict, dict]:
    """Paired unseen-repo holdout calibration over Dual-Rate Spherical-Head + Top-K Causal TTT AFTER PointerV2+RenderCopyV2."""
    if not holdout_texts:
        return {"enabled": False}, {"reason": "no_holdout"}

    if smoke_mode:
        grid = [
            {"name": "static", "enabled": False, "mode": "top_k_rms", "top_k": 0, "eta_trunk": 0.0, "eta_head": 0.0},
            {"name": "sph_2ts_smoke", "enabled": True, "mode": "sph_multits", "head_mode": "sph_multits",
             "chunk": 64, "eta_fast": 0.34, "eta_slow": 0.11, "dec_fast": 0.085, "dec_slow": 0.006, "gamma_conj": 0.15},
            {"name": "swiglu_2ts_smoke", "enabled": True, "mode": "last_swiglu_sph",
             "chunk": 64, "eta_down": 0.0012, "lam_down": 0.04,
             "eta_fast": 0.34, "eta_slow": 0.11, "dec_fast": 0.085, "dec_slow": 0.006, "gamma_conj": 0.15},
        ]
    else:
        grid = [
            {"name": "static", "enabled": False, "mode": "top_k_rms", "top_k": 0, "eta_trunk": 0.0, "eta_head": 0.0},
            # Fast zero-autograd Multi-Timescale Spherical Head + Escape-Conjugate Coupling (non-tilted gamma_neg=1.0)
            {"name": "sph_2ts_512_mid", "enabled": True, "mode": "sph_multits", "head_mode": "sph_multits",
             "chunk": 512, "eta_fast": 0.42, "eta_slow": 0.14, "dec_fast": 0.085, "dec_slow": 0.006, "gamma_conj": 0.15},
            {"name": "sph_3ts_512_conj", "enabled": True, "mode": "sph_multits", "head_mode": "sph_multits",
             "chunk": 512, "eta_ultra": 0.28, "eta_fast": 0.34, "eta_slow": 0.12,
             "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "gamma_conj": 0.15},
            {"name": "sph_2ts_256_mid", "enabled": True, "mode": "sph_multits", "head_mode": "sph_multits",
             "chunk": 256, "eta_fast": 0.38, "eta_slow": 0.13, "dec_fast": 0.085, "dec_slow": 0.006, "gamma_conj": 0.15},
            {"name": "sph_3ts_256_conj", "enabled": True, "mode": "sph_multits", "head_mode": "sph_multits",
             "chunk": 256, "eta_ultra": 0.24, "eta_fast": 0.30, "eta_slow": 0.11,
             "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "gamma_conj": 0.15},
            {"name": "sph_2ts_128_mid", "enabled": True, "mode": "sph_multits", "head_mode": "sph_multits",
             "chunk": 128, "eta_fast": 0.34, "eta_slow": 0.11, "dec_fast": 0.085, "dec_slow": 0.006, "gamma_conj": 0.15},
            # Zero-KV-Staleness Analytical Last-Layer SwiGLU (W_down) + Multi-TS Spherical Head (36.4M params, zero autograd)
            {"name": "swiglu_2ts_512_lo", "enabled": True, "mode": "last_swiglu_sph",
             "chunk": 512, "eta_down": 0.0008, "lam_down": 0.04,
             "eta_fast": 0.42, "eta_slow": 0.14, "dec_fast": 0.085, "dec_slow": 0.006, "gamma_conj": 0.15},
            {"name": "swiglu_3ts_512_mid", "enabled": True, "mode": "last_swiglu_sph",
             "chunk": 512, "eta_down": 0.0014, "lam_down": 0.04,
             "eta_ultra": 0.28, "eta_fast": 0.34, "eta_slow": 0.12,
             "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "gamma_conj": 0.15},
            {"name": "swiglu_2ts_256_lo", "enabled": True, "mode": "last_swiglu_sph",
             "chunk": 256, "eta_down": 0.0008, "lam_down": 0.04,
             "eta_fast": 0.38, "eta_slow": 0.13, "dec_fast": 0.085, "dec_slow": 0.006, "gamma_conj": 0.15},
            {"name": "swiglu_3ts_256_mid", "enabled": True, "mode": "last_swiglu_sph",
             "chunk": 256, "eta_down": 0.0014, "lam_down": 0.04,
             "eta_ultra": 0.24, "eta_fast": 0.30, "eta_slow": 0.11,
             "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "gamma_conj": 0.15},
        ]

    n_docs = len(holdout_texts)
    table = []
    static_raw = None
    static_ptr = None
    best_cfg = {"name": "static", "enabled": False, "mode": "top_k_rms", "top_k": 0, "eta_trunk": 0.0, "eta_head": 0.0}
    best_ptr = 1e9

    for cfg in grid:
        raw_bpb, ptr_bpb, wall_s = _eval_holdout_cfg(
            model, ctok, head_fisher, pointer, rendercopy_net, holdout_texts, cfg, seq_len, device, rank, world, use_ddp
        )
        if static_raw is None:
            static_raw, static_ptr = raw_bpb, ptr_bpb
            best_ptr = ptr_bpb
        proj_dev_s = wall_s * (495.0 / max(1, n_docs)) + 22.0
        row = {
            "name": cfg["name"],
            "raw_bpb": round(raw_bpb, 6),
            "ptr_bpb": round(ptr_bpb, 6),
            "d_raw": round(raw_bpb - static_raw, 6),
            "d_ptr": round(ptr_bpb - static_ptr, 6),
            "wall_s": round(wall_s, 2),
            "proj_dev_s": round(proj_dev_s, 1),
        }
        table.append(row)
        if rank == 0:
            print(
                f"[ttt_cal] {cfg['name']:15s} raw={raw_bpb:.5f} ({raw_bpb-static_raw:+.5f}) "
                f"ptr={ptr_bpb:.5f} ({ptr_bpb-static_ptr:+.5f}) wall={wall_s:.2f}s proj_dev={proj_dev_s:.1f}s",
                flush=True,
            )
        if cfg["enabled"] and ptr_bpb < best_ptr - 0.0003 and (smoke_mode or proj_dev_s <= max_proj_score_s):
            best_ptr = ptr_bpb
            best_cfg = dict(cfg)

    info = {
        "n_holdout": n_docs,
        "static_raw_bpb": round(static_raw, 6),
        "static_ptr_bpb": round(static_ptr, 6),
        "selected": best_cfg["name"],
        "selected_ptr_bpb": round(best_ptr, 6),
        "gain_vs_static_ptr": round(best_ptr - static_ptr, 6),
        "table": table,
    }
    return best_cfg, info
