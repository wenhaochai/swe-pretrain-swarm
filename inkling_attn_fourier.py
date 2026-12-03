"""sr-72 Group D DCT-II Split-Band FA3 Inkling Attention (`refs/heads/sr-72/d-inkling-fourier`).

Splits Inkling relative-lag bias by lag so ~94% of every 1024-lag window runs on SM90 FA3 (`hd=128`):
  - near (`lag < near`, default 64): exact `P[:near]` via `inkling_attn_fused._band_fwd/_band_bwd` + sinks.
  - mid (`near <= lag < min(window, rel_ext)`): `P[near:near+L]` projected onto `nfreq=32` DCT-II cosines,
    rewritten via `cos(tq - tk) = cos(tq)cos(tk) + sin(tq)sin(tk)` into `2*nfreq=64` extra Q/K dims (`hd=128`)
    on SM90 FA3 with `scale = HD**-0.5`.
  - far (`lag >= rel_ext` on full layers): plain SM90 FA3 varlen causal.
All three parts merge via exact `logaddexp` in forward and exact `index_add_` in backward.
"""
import math
import os
import sys
import weakref

import numpy as np
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR and _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import inkling_attn_fused as _F


class FourierCfg:
    NEAR = 64
    NFREQ = 32


_BASIS: dict = {}
_ANG_DS_REF = None
_ANG_DE_REF = None
_ANG_CACHE: dict = {}


def _dct_basis(L: int, F_: int, device):
    """B [L, F_] = cos(pi j (l + 0.5) / L) and its pseudo-inverse Bp [F_, L] (fp32)."""
    key = (int(L), int(F_), str(device))
    if key not in _BASIS:
        w = np.pi * np.arange(F_, dtype=np.float64) / float(L)
        B = np.cos(np.outer(np.arange(L, dtype=np.float64) + 0.5, w))
        Bp = np.linalg.pinv(B)
        _BASIS[key] = (
            torch.tensor(B, dtype=torch.float32, device=device),
            torch.tensor(Bp, dtype=torch.float32, device=device),
            torch.tensor(w, dtype=torch.float64, device=device),
        )
    return _BASIS[key]


def projected_rel_proj(P, rel_ext: int, window: int, is_sliding: bool, near=None, nfreq=None):
    """Effective `[rel_ext, d_rel]` profile applied by DCT-II split-band (for CPU ref & exactness tests)."""
    near = FourierCfg.NEAR if near is None else int(near)
    nfreq = FourierCfg.NFREQ if nfreq is None else int(nfreq)
    span = min(int(window), int(rel_ext)) if is_sliding else int(rel_ext)
    near = min(near, span)
    L = span - near
    if L <= 0:
        return P
    B, Bp, _ = _dct_basis(L, min(nfreq, L), P.device)
    Pm = B @ (Bp @ P[near : near + L].float())
    return torch.cat([P[:near].float(), Pm, P[near + L :].float()], dim=0).to(P.dtype)


def _angles(pos, w, offset: float):
    th = torch.remainder((pos.double() + offset)[:, None] * w[None, :], 2.0 * math.pi)
    return torch.cos(th).float(), torch.sin(th).float()


def _angles_cached(doc_start, doc_end, idx_q, idx_k, near: int, L: int, F_: int, w):
    global _ANG_DS_REF, _ANG_DE_REF
    ds_live = _ANG_DS_REF() if _ANG_DS_REF is not None else None
    de_live = _ANG_DE_REF() if _ANG_DE_REF is not None else None
    if ds_live is not doc_start or de_live is not doc_end:
        _ANG_CACHE.clear()
        try:
            _ANG_DS_REF = weakref.ref(doc_start)
            _ANG_DE_REF = weakref.ref(doc_end)
        except TypeError:
            _ANG_DS_REF = None
            _ANG_DE_REF = None
    key = (int(near), int(L), int(F_), str(idx_q.device))
    if key in _ANG_CACHE:
        return _ANG_CACHE[key]
    cq, sq = _angles(idx_q - near, w, 0.5)
    ck, sk = _angles(idx_k, w, 0.0)
    k_base = torch.cat([ck, sk], dim=-1)
    res = (cq, sq, k_base)
    if _ANG_DS_REF is not None and _ANG_DE_REF is not None:
        _ANG_CACHE[key] = res
    return res


class _NearMidFar(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, q, k, v, q_e, k_e, r, P_near, sinks, doc_start, doc_end,
        is_sliding, window, rel_ext, near, mid, far,
    ):
        A = _F.InklingAttnFused
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        N, H, HD = q.shape
        scale = HD ** -0.5
        r = r.to(q.dtype).contiguous()
        Pn = P_near.float().contiguous()
        sinks_f = sinks.float().contiguous()
        nb_win = min(window, near) if is_sliding else near
        out, lse = _F._band_fwd(
            q, k, v, r, Pn, sinks_f, doc_start, doc_end, True, nb_win, near, A.FWD_TILE, A.BIAS_MODE == "mat"
        )
        o32, saved = out.float(), []
        for part, aug in ((mid, True), (far, False)):
            if part is None:
                continue
            idx_q, idx_k, cu, mx, win = part
            qa, ka, va = q[idx_q], k[idx_k], v[idx_k]
            if aug:
                E = q_e.shape[-1]
                qa = torch.cat([qa, q_e.to(q.dtype)], dim=-1)
                ka = torch.cat([ka, k_e.to(k.dtype)], dim=-1)
                va = torch.nn.functional.pad(va, (0, E))
            o_p, lse_p = _F._far_fwd(qa, ka, va, cu, mx, win, scale)
            lse_b = lse[idx_q]
            lse_t = torch.logaddexp(lse_b, lse_p.t())
            o32[idx_q] = (
                o32[idx_q] * torch.exp(lse_b - lse_t)[..., None]
                + o_p[..., :HD].float() * torch.exp(lse_p.t() - lse_t)[..., None]
            )
            lse[idx_q] = lse_t
            saved.append((qa, ka, va, cu, mx, win, idx_q, idx_k))
        out = o32.to(q.dtype)
        ctx.parts = [(s[3], s[4], s[5]) for s in saved]
        flat = [t for s in saved for t in (s[0], s[1], s[2], s[6], s[7])]
        ctx.save_for_backward(q, k, v, r, Pn, sinks_f, out, lse, doc_start, doc_end, *flat)
        ctx.cfg = (
            nb_win, near, scale,
            q_e.dtype if q_e is not None else None,
            r.dtype, P_near.dtype, sinks.dtype,
        )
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
        dq, dk, dv, dr, dPn = _F._band_bwd(
            do, q, k, v, r, Pn, lse, delta, doc_start, doc_end, True, nb_win, near, ctx.tile, ctx.mat
        )
        dq, dk, dv = dq.float(), dk.float(), dv.float()
        dq_e = dk_e = None
        for i, (cu, mx, win) in enumerate(ctx.parts):
            qa, ka, va, idx_q, idx_k = flat[5 * i : 5 * i + 5]
            E = qa.shape[-1] - HD
            do_p, o_p = do[idx_q], out[idx_q]
            if E:
                do_p = torch.nn.functional.pad(do_p, (0, E))
                o_p = torch.nn.functional.pad(o_p, (0, E))
            dqa, dka, dva = _F._far_bwd(
                do_p, qa, ka, va, o_p, lse[idx_q].t().contiguous(), cu, mx, win, scale
            )
            dq.index_add_(0, idx_q, dqa[..., :HD].float())
            dk.index_add_(0, idx_k, dka[..., :HD].float())
            dv.index_add_(0, idx_k, dva[..., :HD].float())
            if E:
                dq_e = dqa[..., HD:].to(qe_dtype)
                dk_e = dka[..., HD:].to(qe_dtype)
        return (
            dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype),
            dq_e, dk_e, dr.to(r_dtype), dPn.to(p_dtype), dsinks.to(s_dtype),
            None, None, None, None, None, None, None, None,
        )


def _shifted_index(doc_start, doc_end, shift: int, win: int):
    res = _F._far_index_cached(doc_start, doc_end, shift)
    return None if res is None else (*res, win)


def inkling_attn_fourier(
    q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end,
    is_sliding: bool, window: int, rel_ext: int, near=None, nfreq=None,
):
    near = FourierCfg.NEAR if near is None else int(near)
    nfreq = FourierCfg.NFREQ if nfreq is None else int(nfreq)
    span = min(int(window), int(rel_ext)) if is_sliding else int(rel_ext)
    near = min(near, span)
    HD = q.shape[-1]
    mid = far = q_e = k_e = None
    L = span - near
    if L > 0:
        mid = _shifted_index(doc_start, doc_end, near, L - 1)
    if mid is not None:
        idx_q, idx_k = mid[0], mid[1]
        F_ = min(nfreq, L)
        _, Bp, w = _dct_basis(L, F_, q.device)
        C = Bp @ rel_proj_w[near : near + L].float()
        a = torch.nn.functional.linear(rel_states[idx_q].float(), C) * (HD ** 0.5)
        cq, sq, k_base = _angles_cached(doc_start, doc_end, idx_q, idx_k, near, L, F_, w)
        q_e = torch.cat([a * cq[:, None], a * sq[:, None]], dim=-1)
        k_e = k_base[:, None].expand(-1, k.shape[1], -1)
        if q.dtype != torch.float32:
            q_e, k_e = q_e.to(q.dtype), k_e.to(q.dtype)
    if not is_sliding or window > rel_ext:
        far_res = _F._far_index_cached(doc_start, doc_end, rel_ext)
        if far_res is not None:
            far = (*far_res, -1 if not is_sliding else window - rel_ext - 1)
    return _NearMidFar.apply(
        q, k, v, q_e, k_e, rel_states, rel_proj_w[:near], sinks, doc_start, doc_end,
        is_sliding, window, rel_ext, near, mid, far,
    )
