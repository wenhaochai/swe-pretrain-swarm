"""Orthonormal DCT-II Split-Band FlashAttention-3 for Inkling 2 Mini (`sr-72@27c96634` + `sr-03@7a152b26` + `sr-13` trig cache).

Decomposes Inkling's `rel_extent = 1024` input-conditioned relative-lag bias + per-token attention sink into:
  1. Near band (`0 <= lag < NEAR`, `NEAR = 64`):
     Exact 2-tile SM90 Triton kernel (`_F._band_fwd` / `_F._band_bwd`, `BIAS_MODE = "hyb"` zero-atomic dense `drl[N, H, 64]`,
     `0 B` SM90 spills) on `P[:NEAR]` with per-token sinks.
  2. Mid band (`NEAR <= lag < min(window, rel_ext)`):
     Exact orthonormal DCT-II projection (`cond = 1.0`) of `P[NEAR:NEAR+L]` onto `NFREQ = 32` cosine modes:
       `cos(tq - tk) = cos(tq) cos(tk) + sin(tq) sin(tk)` -> `2 * NFREQ = 64` extra Q/K dims (`hd_aug = 64 + 64 = 128`),
       dispatched as a single shifted varlen SM90 FlashAttention-3 WGMMA call (`window_size_left = L - 1`).
  3. Far band (`lag >= rel_ext` on Full-32K visits):
     Standard shifted varlen SM90 FlashAttention-3 WGMMA call (`hd = 64`, `window_size_left = -1`).

All three bands are merged in FP32 via exact `logaddexp`; backward passes merged `(out, lse)` into each band so every
band produces its exact gradient share. `(mid, far, cq, sq, k_e)` depend only on `(doc_start, doc_end)` and are cached
inside `_F._BOUNDS_CACHE` (computed once per microstep across all 18 layers).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

import inkling_attn_fused as _F


class FourierCfg:
    NEAR = 64
    NFREQ = 32


_BASIS = {}


def _dct_basis(L: int, F_modes: int, device: torch.device):
    """Orthogonal DCT-II basis `B [L, F]` and exact pseudoinverse `Bp [F, L]` (`Bp @ B = I_F`)."""
    key = (int(L), int(F_modes), str(device))
    cached = _BASIS.get(key)
    if cached is None:
        w = np.pi * np.arange(F_modes, dtype=np.float64) / float(L)
        B = np.cos(np.outer(np.arange(L, dtype=np.float64) + 0.5, w))
        Bp = np.linalg.pinv(B)
        cached = (
            torch.tensor(B, dtype=torch.float32, device=device).contiguous(),
            torch.tensor(Bp, dtype=torch.float32, device=device).contiguous(),
            torch.tensor(w, dtype=torch.float64, device=device).contiguous(),
        )
        _BASIS[key] = cached
    return cached


def projected_rel_proj(
    P: torch.Tensor,
    rel_ext: int,
    window: int,
    is_sliding: bool,
    near: int | None = None,
    nfreq: int | None = None,
) -> torch.Tensor:
    """Differentiable rank-`nfreq` DCT-II projected `[rel_ext, d_rel]` profile (exact on `[:near]`)."""
    near_i = int(FourierCfg.NEAR if near is None else near)
    nfreq_i = int(FourierCfg.NFREQ if nfreq is None else nfreq)
    span = min(int(window), int(rel_ext)) if is_sliding else int(rel_ext)
    near_i = min(max(0, near_i), span)
    L = span - near_i
    if L <= 0 or nfreq_i <= 0 or nfreq_i >= L:
        return P
    B, Bp, _ = _dct_basis(L, min(nfreq_i, L), P.device)
    Pm = B @ (Bp @ P[near_i : near_i + L].float())
    return torch.cat([P[:near_i].float(), Pm, P[near_i + L :].float()], dim=0).to(P.dtype)


def _angles(pos: torch.Tensor, w: torch.Tensor, offset: float):
    th = torch.remainder((pos.double() + float(offset))[:, None] * w[None, :], 2.0 * math.pi)
    return torch.cos(th).float(), torch.sin(th).float()


def _cached_mid_trig(
    idx_q: torch.Tensor,
    idx_k: torch.Tensor,
    near: int,
    L: int,
    F_modes: int,
    w: torch.Tensor,
    kv_heads: int,
    dtype: torch.dtype,
):
    """Caches `(cq, sq, k_e)` inside `_F._BOUNDS_CACHE` (auto-invalidated whenever `(doc_start, doc_end)` changes)."""
    cache = _F._BOUNDS_CACHE
    tkey = ("fourier_trig", int(near), int(L), int(F_modes), int(kv_heads), dtype)
    cached = cache.get(tkey)
    if cached is not None:
        return cached
    cq, sq = _angles(idx_q - int(near), w, 0.5)
    ck, sk = _angles(idx_k, w, 0.0)
    k_e = torch.cat([ck, sk], dim=-1)
    if dtype != torch.float32:
        k_e = k_e.to(dtype)
    k_e = k_e[:, None, :].expand(-1, int(kv_heads), -1)
    out = (cq, sq, k_e)
    cache[tkey] = out
    return out


def _shifted_index(doc_start: torch.Tensor, doc_end: torch.Tensor, shift: int, win: int):
    res = _F._far_index(doc_start, doc_end, int(shift))
    return None if res is None else (*res, int(win))


def _fourier_backend(q: torch.Tensor, hd_aug: int):
    """Returns `(ok, fa_iface)`. On CUDA with `FAR_BACKEND != 'torch'`, requires verified FA3 (`0` dense O(N^2) risk)."""
    mode = _F.InklingAttnFused.FAR_BACKEND
    if mode == "torch":
        return True, None
    if not (q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and q.shape[-1] == 64):
        return False, None
    fa = _F._fa3_fourier_iface(hd_aug)
    if fa is not None:
        return True, fa
    if mode == "fa3":
        raise RuntimeError(f"FAR_BACKEND='fa3' but FA3 unavailable for hd_aug={hd_aug}")
    return False, None


class _NearMidFar(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        q_e,
        k_e,
        r,
        P_near,
        sinks,
        doc_start,
        doc_end,
        is_sliding: bool,
        window: int,
        rel_ext: int,
        near: int,
        mid,
        far,
        fa_iface,
    ):
        A = _F.InklingAttnFused
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        _, _, HD = q.shape
        scale = float(HD ** -0.5)
        r_c = r.to(q.dtype).contiguous()
        Pn = P_near.float().contiguous()
        sinks_f = sinks.float().contiguous()
        nb_win = min(int(window), int(near)) if is_sliding else int(near)
        out, lse = _F._band_fwd(
            q, k, v, r_c, Pn, sinks_f, doc_start, doc_end, True, nb_win, int(near), A.FWD_TILE, A.BIAS_MODE == "mat"
        )
        o32, saved = out.float(), []
        for part, aug in ((mid, True), (far, False)):
            if part is None:
                continue
            idx_q, idx_k, cu, mx, win = part
            qa, ka, va = q[idx_q], k[idx_k], v[idx_k]
            if aug:
                E = q_e.shape[-1]
                qa = torch.cat([qa, q_e.to(q.dtype)], dim=-1).contiguous()
                ka = torch.cat([ka, k_e.to(k.dtype)], dim=-1).contiguous()
                va = F.pad(va, (0, E)).contiguous()
            else:
                qa, ka, va = qa.contiguous(), ka.contiguous(), va.contiguous()
            o_p, lse_p = _F._far_fwd(qa, ka, va, cu, mx, win, fa_iface, scale=scale)
            lse_b = lse[idx_q]
            lse_p_t = lse_p.t()
            lse_t = torch.logaddexp(lse_b, lse_p_t)
            o32[idx_q] = (
                o32[idx_q] * torch.exp(lse_b - lse_t)[..., None]
                + o_p[..., :HD].float() * torch.exp(lse_p_t - lse_t)[..., None]
            )
            lse[idx_q] = lse_t
            saved.append((qa, ka, va, cu, mx, win, idx_q, idx_k))
        out = o32.to(q.dtype)
        ctx.parts = [(s[3], s[4], s[5]) for s in saved]
        ctx.fa_iface = fa_iface
        flat = [t for s in saved for t in (s[0], s[1], s[2], s[6], s[7])]
        ctx.save_for_backward(q, k, v, r_c, Pn, sinks_f, out, lse, doc_start, doc_end, *flat)
        ctx.cfg = (
            nb_win, int(near), scale, q_e.dtype if q_e is not None else None,
            r.dtype, P_near.dtype, sinks.dtype, A.BWD_TILE, A.BIAS_MODE,
        )
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, r_c, Pn, sinks_f, out, lse, doc_start, doc_end, *flat = ctx.saved_tensors
        nb_win, near, scale, qe_dtype, r_dtype, p_dtype, s_dtype, bwd_tile, bias_mode = ctx.cfg
        HD = q.shape[-1]
        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = -torch.exp(sinks_f - lse) * delta
        dq, dk, dv, dr, dPn = _F._band_bwd(
            do, q, k, v, r_c, Pn, lse, delta, doc_start, doc_end, True, nb_win, near, bwd_tile, bias_mode
        )
        dq, dk, dv = dq.float(), dk.float(), dv.float()
        dq_e = None
        fa_iface = ctx.fa_iface
        for i, (cu, mx, win) in enumerate(ctx.parts):
            qa, ka, va, idx_q, idx_k = flat[5 * i : 5 * i + 5]
            E = qa.shape[-1] - HD
            do_p, o_p = do[idx_q], out[idx_q]
            if E:
                do_p = F.pad(do_p, (0, E)).contiguous()
                o_p = F.pad(o_p, (0, E)).contiguous()
            else:
                do_p, o_p = do_p.contiguous(), o_p.contiguous()
            dqa, dka, dva = _F._far_bwd(
                do_p, qa, ka, va, o_p, lse[idx_q].t().contiguous(), cu, mx, win, fa_iface, scale=scale
            )
            dq.index_add_(0, idx_q, dqa[..., :HD].float())
            dk.index_add_(0, idx_k, dka[..., :HD].float())
            dv.index_add_(0, idx_k, dva[..., :HD].float())
            if E:
                dq_e = dqa[..., HD:].to(qe_dtype)
        return (
            dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), dq_e, None,
            dr.to(r_dtype), dPn.to(p_dtype), dsinks.to(s_dtype),
            None, None, None, None, None, None, None, None, None,
        )


def inkling_attn_fourier(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_w: torch.Tensor,
    sinks: torch.Tensor,
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
    is_sliding: bool,
    window: int,
    rel_ext: int,
    near: int | None = None,
    nfreq: int | None = None,
) -> torch.Tensor:
    near_i = int(FourierCfg.NEAR if near is None else near)
    nfreq_i = int(FourierCfg.NFREQ if nfreq is None else nfreq)
    span = min(int(window), int(rel_ext)) if is_sliding else int(rel_ext)
    near_i = min(max(0, near_i), span)
    L = span - near_i
    F_modes = min(max(0, nfreq_i), max(0, L))
    HD = q.shape[-1]
    hd_aug = HD + 2 * F_modes

    ok_fa, fa_iface = _fourier_backend(q, hd_aug if F_modes > 0 else HD)
    if not ok_fa:
        P_proj = projected_rel_proj(rel_proj_w, rel_ext, window, is_sliding, near=near_i, nfreq=nfreq_i)
        return _F.inkling_attn_fused(
            q, k, v, rel_states, P_proj, sinks, doc_start, doc_end, is_sliding, window, rel_ext
        )

    mid = far = q_e = k_e = None
    if L > 0 and F_modes > 0:
        mid = _shifted_index(doc_start, doc_end, near_i, L - 1)
    if mid is not None:
        idx_q, idx_k = mid[0], mid[1]
        _, Bp, w = _dct_basis(L, F_modes, q.device)
        C = Bp @ rel_proj_w[near_i : near_i + L].float()  # [F, d_rel]
        a = F.linear(rel_states[idx_q].float(), C) * (HD ** 0.5)  # [T_mid, H, F]
        cq, sq, k_e = _cached_mid_trig(idx_q, idx_k, near_i, L, F_modes, w, k.shape[1], q.dtype)
        q_e = torch.cat([a * cq[:, None, :], a * sq[:, None, :]], dim=-1)
        if q.dtype != torch.float32:
            q_e = q_e.to(q.dtype)

    if (not is_sliding) or (int(window) > int(rel_ext)):
        far_res = _F._far_index(doc_start, doc_end, int(rel_ext))
        if far_res is not None:
            far = (*far_res, -1 if not is_sliding else int(window) - int(rel_ext) - 1)

    if not torch.is_grad_enabled():
        A = _F.InklingAttnFused
        q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
        scale = float(HD ** -0.5)
        r_c = rel_states.to(q_c.dtype).contiguous()
        Pn = rel_proj_w[:near_i].float().contiguous()
        sinks_f = sinks.float().contiguous()
        nb_win = min(int(window), near_i) if is_sliding else near_i
        out, lse = _F._band_fwd(
            q_c, k_c, v_c, r_c, Pn, sinks_f, doc_start, doc_end, True, nb_win, near_i, A.FWD_TILE, A.BIAS_MODE == "mat"
        )
        o32 = out.float()
        for part, aug in ((mid, True), (far, False)):
            if part is None:
                continue
            idx_q, idx_k, cu, mx, win = part
            qa, ka, va = q_c[idx_q], k_c[idx_k], v_c[idx_k]
            if aug:
                E = q_e.shape[-1]
                qa = torch.cat([qa, q_e.to(q_c.dtype)], dim=-1).contiguous()
                ka = torch.cat([ka, k_e.to(k_c.dtype)], dim=-1).contiguous()
                va = F.pad(va, (0, E)).contiguous()
            else:
                qa, ka, va = qa.contiguous(), ka.contiguous(), va.contiguous()
            o_p, lse_p = _F._far_fwd(qa, ka, va, cu, mx, win, fa_iface, scale=scale)
            lse_b = lse[idx_q]
            lse_p_t = lse_p.t()
            lse_t = torch.logaddexp(lse_b, lse_p_t)
            o32[idx_q] = (
                o32[idx_q] * torch.exp(lse_b - lse_t)[..., None]
                + o_p[..., :HD].float() * torch.exp(lse_p_t - lse_t)[..., None]
            )
            lse[idx_q] = lse_t
        return o32.to(q_c.dtype)

    return _NearMidFar.apply(
        q, k, v, q_e, k_e, rel_states, rel_proj_w[:near_i], sinks,
        doc_start, doc_end, bool(is_sliding), int(window), int(rel_ext), near_i, mid, far, fa_iface,
    )


def self_check(
    device: torch.device,
    N: int = 4096,
    H: int = 16,
    KV: int = 4,
    HD: int = 64,
    rel_ext: int = 1024,
    near: int = 64,
    nfreq: int = 32,
    tol: float = 0.08,
    dtype: torch.dtype = torch.bfloat16,
):
    """Startup runtime guard (`sr-72@27c96634`): verifies `inkling_attn_fourier` (`FA3` mid+far + `near` Triton)
    against exact `inkling_attn_fused` on `projected_rel_proj(P)` across output + all 6 gradients on a 3-doc window
    for both sliding-1024 and full layers. Returns `(ok, worst_rel_err)`."""
    hd_aug = int(HD) + 2 * int(nfreq)
    if device.type == "cuda" and _F._fa3_fourier_iface(hd_aug) is None:
        return False, float("inf")
    g = torch.Generator().manual_seed(1234)
    cu = torch.tensor([0, N * 3 // 16, N * 9 // 16, N], dtype=torch.int32, device=device)
    idx = torch.arange(N, dtype=torch.int32, device=device)
    seg = torch.searchsorted(cu[1:], idx, right=True)
    ds, de = cu[seg].contiguous(), cu[seg + 1].contiguous()
    mk = lambda *s, sc=1.0: (torch.randn(*s, generator=g) * sc).to(device)
    q, k, v = mk(N, H, HD, sc=0.7), mk(N, KV, HD, sc=0.7), mk(N, KV, HD)
    rs, rp, sk, do = mk(N, H, 16, sc=0.5), mk(rel_ext, 16, sc=0.5), mk(N, H), mk(N, H, HD)
    worst = 0.0
    with torch.enable_grad():
        for sliding, window in ((True, int(rel_ext)), (False, int(N))):
            outs = []
            for mode_name in ("exact", "fourier"):
                ins = [t.clone().to(dtype).requires_grad_(True) for t in (q, k, v, rs)]
                ins += [rp.clone().requires_grad_(True), sk.clone().requires_grad_(True)]
                if mode_name == "exact":
                    Pp = projected_rel_proj(ins[4], rel_ext, window, sliding, near=near, nfreq=nfreq)
                    o = _F.inkling_attn_fused(*ins[:4], Pp, ins[5], ds, de, sliding, window, rel_ext)
                else:
                    o = inkling_attn_fourier(
                        *ins, ds, de, sliding, window, rel_ext, near=near, nfreq=nfreq
                    )
                o.float().backward(do.float())
                outs.append([o.detach().float()] + [t.grad.float() for t in ins])
            for a, b in zip(*outs):
                err = ((a - b).abs().max() / (a.abs().max() + 1e-12)).item()
                worst = max(worst, err if math.isfinite(err) else float("inf"))
    return (worst <= tol), worst
