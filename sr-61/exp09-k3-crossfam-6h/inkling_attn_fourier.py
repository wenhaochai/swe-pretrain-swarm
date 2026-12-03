"""sr-72 group D: Inkling attention with the relative-lag bias split by lag, so most of it runs on FA3.

Same call as `inkling_attn_fused` (drop-in for `_InklingTritonAttn.apply`), but a different (opt-in) model: the
bias profile P[lag] (rel_proj.weight, [rel_ext, d_rel]) is used exactly for lags < NEAR and projected onto the first
NFREQ DCT-II functions of the lag for NEAR <= lag < rel_ext. The parameter, its init and its optimizer are unchanged;
only the forward sees the projection (and the gradient is projected back). NEAR = rel_ext is the stock model.

- near (lag < NEAR): the sr-72 Triton band kernel with P[:NEAR], sinks included (about 2 tiles per q block).
- mid (NEAR <= lag < min(window, rel_ext)): for c(l) = sum_j a_j cos(w_j (l + 1/2)) with l = m - n - NEAR,
  cos(tq - tk) = cos tq cos tk + sin tq sin tk, so the bias is an inner product of 2*NFREQ extra q/k dims:
  q_e = [a cos tq, a sin tq] / scale, k_e = [cos tk, sin tk], tq = w (m - NEAR + 1/2), tk = w n. It runs as one FA3
  varlen call on the queries shifted by NEAR (head dim 64 + 2*NFREQ, v zero-padded).
- far (lag >= rel_ext, full layers): no bias, plain FA3 (as SPLIT_FAR in inkling_attn_fused).
The three parts are merged by log-sum-exp; every backward takes the merged out/lse, so each returns its exact share.
"""
import math

import numpy as np
import torch

import inkling_attn_fused as _F


class FourierCfg:
    NEAR = 64      # lags below this use P exactly (the Triton band kernel); NEAR >= rel_ext is the stock model
    NFREQ = 32     # DCT functions for the mid band; extra q/k dims = 2 * NFREQ (64 + 64 = 128 for hd 64)


_BASIS = {}


def _dct_basis(L, F, device):
    """B [L, F] = cos(pi j (l + 1/2) / L) and its pseudo-inverse [F, L] (fp32). Columns are orthogonal."""
    key = (L, F, str(device))
    if key not in _BASIS:
        w = np.pi * np.arange(F) / L
        B = np.cos(np.outer(np.arange(L) + 0.5, w))
        Bp = np.linalg.pinv(B)
        with torch.inference_mode(False):
            _BASIS[key] = (
                torch.tensor(B, dtype=torch.float32, device=device),
                torch.tensor(Bp, dtype=torch.float32, device=device),
                torch.tensor(w, dtype=torch.float64, device=device),
            )
    return _BASIS[key]


def projected_rel_proj(P, rel_ext, window, is_sliding, near=None, nfreq=None):
    """The effective [rel_ext, d_rel] profile this module applies (for tests and for the reference path)."""
    near = FourierCfg.NEAR if near is None else near
    nfreq = FourierCfg.NFREQ if nfreq is None else nfreq
    L = (min(window, rel_ext) if is_sliding else rel_ext) - near
    if L <= 0:
        return P
    B, Bp, _ = _dct_basis(L, min(nfreq, L), P.device)
    Pm = B @ (Bp @ P[near:near + L].float())
    return torch.cat([P[:near].float(), Pm, P[near + L:].float()]).to(P.dtype)


def _angles(pos, w, offset):
    """cos/sin of w * (pos + offset), computed in fp64 and reduced mod 2 pi: [T, F] fp32 each."""
    th = torch.remainder((pos.double() + offset)[:, None] * w[None, :], 2 * math.pi)
    return torch.cos(th).float(), torch.sin(th).float()


def _cached_mid_trig(idx_q, idx_k, near: int, L: int, F_: int, w, kv_heads: int, dtype: torch.dtype):
    """Cache (cq, sq, k_e) inside _F._BOUNDS_CACHE (auto-invalidated per microstep on doc_bounds change)."""
    cache = _F._BOUNDS_CACHE
    tkey = ("fourier_trig", int(near), int(L), int(F_), int(kv_heads), dtype)
    cached = cache.get(tkey)
    if cached is not None:
        return cached
    cq, sq = _angles(idx_q - near, w, 0.5)
    ck, sk = _angles(idx_k, w, 0.0)
    k_e = torch.cat([ck, sk], -1)
    if dtype != torch.float32:
        k_e = k_e.to(dtype)
    k_e = k_e[:, None].expand(-1, kv_heads, -1)
    out = (cq, sq, k_e)
    cache[tkey] = out
    return out


class _NearMidFar(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, q_e, k_e, r, P_near, sinks, doc_start, doc_end, is_sliding, window, rel_ext, near,
                mid, far):
        """q_e/k_e: [T_mid, H, E] / [T_mid, KV, E] extra dims for the mid rows (mid = (idx_q, idx_k, cu, mx, win))."""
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
        ctx.has = (mid is not None, far is not None)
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


def _shifted_index(doc_start, doc_end, shift, win):
    """(idx_q, idx_k, cu, mx, win) for queries attending keys at lag >= shift (cached per step); None if empty."""
    res = _F._far_index(doc_start, doc_end, shift)
    return None if res is None else (*res, win)


def inkling_attn_fourier(
    q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext,
    near=None, nfreq=None,
):
    near = FourierCfg.NEAR if near is None else int(near)
    nfreq = FourierCfg.NFREQ if nfreq is None else int(nfreq)
    span = min(window, rel_ext) if is_sliding else rel_ext        # lags that carry the bias
    near = min(near, span)
    N, H, HD = q.shape
    mid = far = q_e = k_e = None
    L = span - near
    if L > 0:
        mid = _shifted_index(doc_start, doc_end, near, L - 1)
    if mid is not None:
        idx_q, idx_k = mid[0], mid[1]
        F_ = min(nfreq, L)
        B, Bp, w = _dct_basis(L, F_, q.device)
        C = Bp @ rel_proj_w[near:near + L].float()                    # [F, d_rel]
        a = torch.nn.functional.linear(rel_states[idx_q].float(), C) * HD ** 0.5   # [T, H, F], / scale
        cq, sq, k_e = _cached_mid_trig(idx_q, idx_k, near, L, F_, w, k.shape[1], q.dtype)
        q_e = torch.cat([a * cq[:, None], a * sq[:, None]], -1)
        if q.dtype != torch.float32:
            q_e = q_e.to(q.dtype)
    if not is_sliding or window > rel_ext:
        far = _F._far_index(doc_start, doc_end, rel_ext)
        if far is not None:
            far = (*far, -1 if not is_sliding else window - rel_ext - 1)
    return _NearMidFar.apply(q, k, v, q_e, k_e, rel_states, rel_proj_w[:near], sinks, doc_start, doc_end,
                             is_sliding, window, rel_ext, near, mid, far)


def self_check(device, N=8192, H=16, KV=4, HD=64, rel_ext=1024, sliding_window=1024, tol=0.08, dtype=torch.bfloat16):
    """Runtime guard (sr-72): near+DCT vs exact Triton kernel on projected profile, output + all 6 grads."""
    g = torch.Generator().manual_seed(1234)
    cu = torch.tensor([0, N * 3 // 16, N * 9 // 16, N], dtype=torch.int32, device=device)
    idx = torch.arange(N, dtype=torch.int32, device=device)
    seg = torch.searchsorted(cu[1:], idx, right=True)
    ds, de = cu[seg].contiguous(), cu[seg + 1].contiguous()
    mk = lambda *s, sc=1.0: (torch.randn(*s, generator=g) * sc).to(device)
    q, k, v = mk(N, H, HD, sc=0.7), mk(N, KV, HD, sc=0.7), mk(N, KV, HD)
    rs, rp, sk, do = mk(N, H, 16, sc=0.5), mk(rel_ext, 16, sc=0.5), mk(N, H), mk(N, H, HD)
    worst = 0.0
    try:
        for sliding, window in ((True, min(sliding_window, N)), (False, N)):
            outs = []
            for name in ("exact", "fourier"):
                ins = [t.clone().to(dtype).requires_grad_() for t in (q, k, v, rs)]
                ins += [rp.clone().requires_grad_(), sk.clone().requires_grad_()]
                if name == "exact":
                    Pp = projected_rel_proj(ins[4], rel_ext, window, sliding)
                    o = _F.inkling_attn_fused(*ins[:4], Pp, ins[5], ds, de, sliding, window, rel_ext)
                else:
                    o = inkling_attn_fourier(*ins, ds, de, sliding, window, rel_ext)
                o.float().backward(do)
                outs.append([o.detach().float()] + [t.grad.float() for t in ins])
            for a, b in zip(*outs):
                err = ((a - b).abs().max() / (a.abs().max() + 1e-12)).item()
                worst = max(worst, err if math.isfinite(err) else float("inf"))
    finally:
        _F._BOUNDS_CACHE.clear()
        _F._BOUNDS_OWNER = (None, None, -1, -1)
    return worst <= tol, worst
