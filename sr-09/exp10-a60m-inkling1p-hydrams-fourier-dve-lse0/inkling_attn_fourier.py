"""Inkling attention with exact near-band (`0 <= lag < NEAR`) Triton + DCT-II mid-band (`NEAR <= lag < 1024`) & far-field FA3.

Builds on `sr-72/d-inkling-fourier@f8a32998` with:
  1. Per-step cached trigonometric Q/K carrier tables `(cq, sq, k_e)` in `_BOUNDS_CACHE` (1x/step vs 18x/step)
  2. Dedicated `no_grad` inference fast path + optional pre-projected `(P_near_f, C_scaled)` for scoring
  3. Vectorized CPU fallback applying exact `projected_rel_proj(P)` when `not q.is_cuda` and `TRITON_INTERPRET != "1"`
"""
from __future__ import annotations

import math
import os
import numpy as np
import torch

import inkling_attn_fused as _F


class FourierCfg:
    NEAR = 64
    NFREQ = 32


_BASIS: dict = {}


def _dct_basis(L: int, F: int, device: torch.device):
    key = (int(L), int(F), str(device))
    cached = _BASIS.get(key)
    if cached is not None:
        return cached
    w = np.pi * np.arange(F, dtype=np.float64) / float(L)
    B = np.cos(np.outer(np.arange(L, dtype=np.float64) + 0.5, w))
    Bp = np.linalg.pinv(B)
    res = (
        torch.tensor(B, dtype=torch.float32, device=device),
        torch.tensor(Bp, dtype=torch.float32, device=device),
        torch.tensor(w, dtype=torch.float64, device=device),
    )
    _BASIS[key] = res
    return res


def projected_rel_proj(P: torch.Tensor, rel_ext: int, window: int, is_sliding: bool, near=None, nfreq=None) -> torch.Tensor:
    near = FourierCfg.NEAR if near is None else int(near)
    nfreq = FourierCfg.NFREQ if nfreq is None else int(nfreq)
    span = min(window, rel_ext) if is_sliding else rel_ext
    near = min(near, span)
    L = span - near
    if L <= 0:
        return P
    B, Bp, _ = _dct_basis(L, min(nfreq, L), P.device)
    Pm = B @ (Bp @ P[near:near + L].float())
    return torch.cat([P[:near].float(), Pm, P[near + L:].float()], dim=0).to(P.dtype)


def precompute_fourier_proj(P: torch.Tensor, rel_ext: int, window: int, is_sliding: bool, hd: int, near=None, nfreq=None):
    """Precompute `(P_near_f, C_scaled)` at `model.load()` time for zero-overhead inference."""
    near = FourierCfg.NEAR if near is None else int(near)
    nfreq = FourierCfg.NFREQ if nfreq is None else int(nfreq)
    span = min(window, rel_ext) if is_sliding else rel_ext
    near_c = min(near, span)
    L = span - near_c
    P_near_f = P[:near_c].float().contiguous()
    if L <= 0:
        return near_c, L, P_near_f, None
    F_ = min(nfreq, L)
    _, Bp, _ = _dct_basis(L, F_, P.device)
    C_scaled = ((Bp @ P[near_c:near_c + L].float()) * (hd ** 0.5)).contiguous()
    return near_c, L, P_near_f, C_scaled


def _angles(pos: torch.Tensor, w: torch.Tensor, offset: float):
    th = torch.remainder((pos.double() + offset)[:, None] * w.to(pos.device)[None, :], 2.0 * math.pi)
    return torch.cos(th).float(), torch.sin(th).float()


def _cached_mid_trig(doc_start: torch.Tensor, doc_end: torch.Tensor, near: int, L: int, F_: int, kv_heads: int, dtype: torch.dtype):
    _F._ensure_bounds_owner(doc_start, doc_end)
    key = ("fourier_mid", int(near), int(L), int(F_), int(kv_heads), dtype)
    if key in _F._BOUNDS_CACHE:
        return _F._BOUNDS_CACHE[key]
    res = _F._far_index(doc_start, doc_end, near)
    if res is None:
        _F._BOUNDS_CACHE[key] = None
        return None
    idx_q, idx_k, cu_f, mx = res
    _, _, w = _dct_basis(L, F_, doc_start.device)
    cq, sq = _angles(idx_q - near, w, 0.5)
    ck, sk = _angles(idx_k, w, 0.0)
    k_base = torch.cat([ck, sk], dim=-1)
    if dtype != torch.float32:
        k_base = k_base.to(dtype)
    k_e = k_base[:, None, :].expand(-1, kv_heads, -1)
    out = ((idx_q, idx_k, cu_f, mx, L - 1), cq, sq, k_e)
    _F._BOUNDS_CACHE[key] = out
    return out


class _NearMidFar(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, q_e, k_e, r, P_near, sinks, doc_start, doc_end, is_sliding, window, rel_ext, near,
                mid, far):
        A = _F.InklingAttnFused
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        N, H, HD = q.shape
        scale = HD ** -0.5
        r = r.to(q.dtype).contiguous()
        Pn = P_near.float().contiguous()
        sinks_f = sinks.float().contiguous()
        nb_win = min(window, near) if is_sliding else near
        out, lse = _F._band_fwd(q, k, v, r, Pn, sinks_f, doc_start, doc_end, True, nb_win, near, A.FWD_TILE,
                                A.BIAS_MODE == "mat")
        o32, saved = out.float(), []
        for part, aug in ((mid, True), (far, False)):
            if part is None:
                continue
            idx_q, idx_k, cu, mx, win = part
            qa, ka, va = q[idx_q], k[idx_k], v[idx_k]
            if aug:
                E = q_e.shape[-1]
                qa = torch.cat([qa, q_e.to(q.dtype)], -1)
                ka = torch.cat([ka, k_e.to(k.dtype)], -1)
                va = torch.nn.functional.pad(va, (0, E))
            o_p, lse_p = _F._far_fwd(qa, ka, va, cu, mx, win, scale)
            lse_b = lse[idx_q]
            lse_t = torch.logaddexp(lse_b, lse_p.t())
            o32[idx_q] = o32[idx_q] * torch.exp(lse_b - lse_t)[..., None] + \
                o_p[..., :HD].float() * torch.exp(lse_p.t() - lse_t)[..., None]
            lse[idx_q] = lse_t
            saved.append((qa, ka, va, cu, mx, win, idx_q, idx_k))
        out = o32.to(q.dtype)
        ctx.parts = [(s[3], s[4], s[5]) for s in saved]
        flat = [t for s in saved for t in (s[0], s[1], s[2], s[6], s[7])]
        ctx.save_for_backward(q, k, v, r, Pn, sinks_f, out, lse, doc_start, doc_end, *flat)
        ctx.cfg = (nb_win, near, scale, q_e.dtype if q_e is not None else None, r.dtype, P_near.dtype, sinks.dtype)
        ctx.tile, ctx.mat = A.BWD_TILE, A.BIAS_MODE == "mat"
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, r, Pn, sinks_f, out, lse, doc_start, doc_end, *flat = ctx.saved_tensors
        nb_win, near, scale, qe_dtype, r_dtype, p_dtype, s_dtype = ctx.cfg
        HD = q.shape[-1]
        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = -torch.exp(sinks_f - lse) * delta
        dq, dk, dv, dr, dPn = _F._band_bwd(do, q, k, v, r, Pn, lse, delta, doc_start, doc_end, True, nb_win, near,
                                           ctx.tile, ctx.mat)
        dq, dk, dv = dq.float(), dk.float(), dv.float()
        dq_e = dk_e = None
        for i, (cu, mx, win) in enumerate(ctx.parts):
            qa, ka, va, idx_q, idx_k = flat[5 * i:5 * i + 5]
            E = qa.shape[-1] - HD
            do_p, o_p = do[idx_q], out[idx_q]
            if E:
                do_p, o_p = torch.nn.functional.pad(do_p, (0, E)), torch.nn.functional.pad(o_p, (0, E))
            dqa, dka, dva = _F._far_bwd(do_p, qa, ka, va, o_p, lse[idx_q].t().contiguous(), cu, mx, win, scale)
            dq.index_add_(0, idx_q, dqa[..., :HD].float())
            dk.index_add_(0, idx_k, dka[..., :HD].float())
            dv.index_add_(0, idx_k, dva[..., :HD].float())
            if E:
                dq_e, dk_e = dqa[..., HD:].to(qe_dtype), dka[..., HD:].to(qe_dtype)
        return (dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), dq_e, dk_e, dr.to(r_dtype), dPn.to(p_dtype),
                dsinks.to(s_dtype), None, None, None, None, None, None, None, None)


def _fourier_fwd_nograd(q, k, v, q_e, k_e, r, P_near_f, sinks, doc_start, doc_end, is_sliding, window, near, mid, far):
    A = _F.InklingAttnFused
    q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
    HD = q_c.shape[-1]
    scale = HD ** -0.5
    r_c = r.to(q_c.dtype).contiguous()
    Pn = P_near_f if (P_near_f.dtype == torch.float32 and P_near_f.is_contiguous()) else P_near_f.float().contiguous()
    sinks_f = sinks.float().contiguous()
    nb_win = min(window, near) if is_sliding else near
    out, lse = _F._band_fwd(q_c, k_c, v_c, r_c, Pn, sinks_f, doc_start, doc_end, True, nb_win, near, A.FWD_TILE,
                            A.BIAS_MODE == "mat")
    if mid is None and far is None:
        return out
    o32 = out.float()
    for part, aug in ((mid, True), (far, False)):
        if part is None:
            continue
        idx_q, idx_k, cu, mx, win = part
        qa, ka, va = q_c[idx_q], k_c[idx_k], v_c[idx_k]
        if aug:
            E = q_e.shape[-1]
            qa = torch.cat([qa, q_e.to(q_c.dtype)], -1)
            ka = torch.cat([ka, k_e.to(k_c.dtype)], -1)
            va = torch.nn.functional.pad(va, (0, E))
        o_p, lse_p = _F._far_fwd(qa, ka, va, cu, mx, win, scale)
        lse_b = lse[idx_q]
        lse_t = torch.logaddexp(lse_b, lse_p.t())
        o32[idx_q] = o32[idx_q] * torch.exp(lse_b - lse_t)[..., None] + \
            o_p[..., :HD].float() * torch.exp(lse_p.t() - lse_t)[..., None]
        lse[idx_q] = lse_t
    return o32.to(q_c.dtype)


def inkling_attn_fourier(
    q,
    k,
    v,
    rel_states,
    rel_proj_w,
    sinks,
    doc_start,
    doc_end,
    is_sliding: bool,
    window: int,
    rel_ext: int,
    precomputed=None,
):
    if not _F.HAS_TRITON or (not q.is_cuda and os.environ.get("TRITON_INTERPRET") != "1"):
        Pp = projected_rel_proj(rel_proj_w, rel_ext, window, is_sliding)
        return _F.inkling_attn_cpu_ref(
            q, k, v, rel_states, Pp, sinks, doc_start, doc_end, is_sliding, window, rel_ext
        )

    near, nfreq = FourierCfg.NEAR, FourierCfg.NFREQ
    span = min(window, rel_ext) if is_sliding else rel_ext
    near = min(near, span)
    N, H, HD = q.shape
    L = span - near
    mid = far = q_e = k_e = None

    if precomputed is not None and not torch.is_grad_enabled():
        near, L, P_near_w, C_scaled = precomputed
    else:
        P_near_w = rel_proj_w[:near]
        C_scaled = None

    if L > 0:
        F_ = min(nfreq, L)
        trig_pack = _cached_mid_trig(doc_start, doc_end, near, L, F_, k.shape[1], q.dtype)
        if trig_pack is not None:
            mid, cq, sq, k_e = trig_pack
            idx_q = mid[0]
            if C_scaled is None:
                _, Bp, _ = _dct_basis(L, F_, q.device)
                C = Bp @ rel_proj_w[near:near + L].float()
                a = torch.nn.functional.linear(rel_states[idx_q].float(), C) * (HD ** 0.5)
            else:
                a = torch.nn.functional.linear(rel_states[idx_q].float(), C_scaled)
            q_e = torch.cat([a * cq[:, None, :], a * sq[:, None, :]], dim=-1)
            if q.dtype != torch.float32:
                q_e = q_e.to(q.dtype)

    if not is_sliding or window > rel_ext:
        far_res = _F._far_index(doc_start, doc_end, rel_ext)
        if far_res is not None:
            far = (*far_res, -1 if not is_sliding else window - rel_ext - 1)

    if not torch.is_grad_enabled():
        return _fourier_fwd_nograd(
            q, k, v, q_e, k_e, rel_states, P_near_w, sinks, doc_start, doc_end, is_sliding, window, near, mid, far
        )

    return _NearMidFar.apply(
        q, k, v, q_e, k_e, rel_states, P_near_w, sinks, doc_start, doc_end,
        is_sliding, window, rel_ext, near, mid, far,
    )
