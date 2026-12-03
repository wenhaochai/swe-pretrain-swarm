"""Orthonormal DCT-II Three-Band Inkling Attention (`NEAR=64` exact Triton + `NFREQ=32` DCT-II mid FA3 + far FA3).

Ports `sr-72` (`3f82fc0`) + `sr-13` microstep trig cache (`_cached_mid_trig` in `_F._BOUNDS_CACHE`) + closed-form
fp64 DCT-II orthogonal pseudo-inverse + pure-forward `@torch.inference_mode()` / `no_grad` fast path + `@torch.inference_mode(False)`
multi-rank startup verification oracle (`configure_verified_fourier_attn`).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

try:
    import inkling_attn_fused as _F
except Exception:
    _F = None


class FourierCfg:
    NEAR = 64      # exact relative-lag taps handled by the Triton near-band kernel (`0 <= lag < NEAR`)
    NFREQ = 32     # orthonormal DCT-II basis functions on `[NEAR, span)` (`HD_aug = 64 + 2*32 = 128` for FA3)


_BASIS = {}


def _dct_basis(L: int, F_: int, device):
    """DCT-II basis `B [L, F_]` (`cos(pi * j * (l + 0.5) / L)`) and exact orthogonal pseudo-inverse `Bp [F_, L]`."""
    key = (int(L), int(F_), str(device))
    cached = _BASIS.get(key)
    if cached is not None:
        return cached
    w_np = np.pi * np.arange(F_, dtype=np.float64) / float(L)
    B_np = np.cos(np.outer(np.arange(L, dtype=np.float64) + 0.5, w_np))
    inv_norm = np.full(F_, 2.0 / float(L), dtype=np.float64)
    if F_ > 0:
        inv_norm[0] = 1.0 / float(L)
    Bp_np = inv_norm[:, None] * B_np.T
    out = (
        torch.tensor(B_np, dtype=torch.float32, device=device),
        torch.tensor(Bp_np, dtype=torch.float32, device=device),
        torch.tensor(w_np, dtype=torch.float64, device=device),
    )
    _BASIS[key] = out
    return out


def projected_rel_proj(P: torch.Tensor, rel_ext: int, window: int, is_sliding: bool, near: int = None, nfreq: int = None) -> torch.Tensor:
    """Effective `[rel_ext, d_rel]` relative-lag profile realized by `inkling_attn_fourier` (used on CPU & tests)."""
    near = FourierCfg.NEAR if near is None else int(near)
    nfreq = FourierCfg.NFREQ if nfreq is None else int(nfreq)
    span = min(int(window), int(rel_ext)) if is_sliding else int(rel_ext)
    near = min(near, span)
    L = span - near
    if L <= 0:
        return P
    B, Bp, _ = _dct_basis(L, min(nfreq, L), P.device)
    Pm = B @ (Bp @ P[near:near + L].float())
    return torch.cat([P[:near].float(), Pm, P[near + L:].float()], dim=0).to(P.dtype)


def _angles(pos: torch.Tensor, w: torch.Tensor, offset: float):
    """Exact fp64 range-reduced `cos`/`sin` (`[T, F_]` fp32)."""
    th = torch.remainder((pos.double() + float(offset))[:, None] * w[None, :], 2.0 * math.pi)
    return torch.cos(th).float(), torch.sin(th).float()


def _cached_mid_trig(idx_q: torch.Tensor, idx_k: torch.Tensor, near: int, L: int, F_: int, w: torch.Tensor, kv_heads: int, dtype: torch.dtype):
    """Microstep cache inside `_F._BOUNDS_CACHE` (invalidated automatically whenever `doc_start`/`doc_end` change)."""
    cache = _F._BOUNDS_CACHE
    tkey = ("fourier_trig", int(near), int(L), int(F_), int(kv_heads), dtype)
    cached = cache.get(tkey)
    if cached is not None:
        return cached
    cq, sq = _angles(idx_q - near, w, 0.5)
    ck, sk = _angles(idx_k, w, 0.0)
    k_e = torch.cat([ck, sk], dim=-1)
    if dtype != torch.float32:
        k_e = k_e.to(dtype)
    k_e = k_e[:, None].expand(-1, kv_heads, -1)
    out = (cq, sq, k_e)
    cache[tkey] = out
    return out


def _near_mid_far_eval_fwd(q, k, v, q_e, k_e, r, P_near, sinks, doc_start, doc_end, is_sliding, window, near, mid, far):
    """Pure-forward path for `@torch.no_grad()` and `@torch.inference_mode()` (`0` saved backward activations)."""
    A = _F.InklingAttnFused
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    HD = q.shape[-1]
    scale = HD ** -0.5
    r_c = r.to(q.dtype).contiguous()
    Pn = P_near.float().contiguous()
    sinks_f = sinks.float().contiguous()
    nb_win = min(window, near) if is_sliding else near
    out, lse = _F._band_fwd(
        q, k, v, r_c, Pn, sinks_f, doc_start, doc_end, True, nb_win, near, A.FWD_TILE, A.BIAS_MODE == "mat"
    )
    o32 = out.float()
    for part, aug in ((mid, True), (far, False)):
        if part is None:
            continue
        idx_q, idx_k, cu, mx, win = part
        qa, ka, va = q[idx_q], k[idx_k], v[idx_k]
        if aug:
            E = q_e.shape[-1]
            qa = torch.cat([qa, q_e.to(q.dtype)], dim=-1)
            ka = torch.cat([ka, k_e.to(k.dtype)], dim=-1)
            va = F.pad(va, (0, E))
        o_p, lse_p = _F._far_fwd(qa, ka, va, cu, mx, win, scale)
        lse_b = lse[idx_q]
        lse_t = torch.logaddexp(lse_b, lse_p.t())
        o32[idx_q] = (
            o32[idx_q] * torch.exp(lse_b - lse_t)[..., None]
            + o_p[..., :HD].float() * torch.exp(lse_p.t() - lse_t)[..., None]
        )
        lse[idx_q] = lse_t
    return o32.to(q.dtype)


class _NearMidFar(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, q_e, k_e, r, P_near, sinks, doc_start, doc_end, is_sliding, window, rel_ext, near, mid, far):
        A = _F.InklingAttnFused
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        N, H, HD = q.shape
        scale = HD ** -0.5
        r_c = r.to(q.dtype).contiguous()
        Pn = P_near.float().contiguous()
        sinks_f = sinks.float().contiguous()
        nb_win = min(window, near) if is_sliding else near
        out, lse = _F._band_fwd(
            q, k, v, r_c, Pn, sinks_f, doc_start, doc_end, True, nb_win, near, A.FWD_TILE, A.BIAS_MODE == "mat"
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
                va = F.pad(va, (0, E))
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
        ctx.save_for_backward(q, k, v, r_c, Pn, sinks_f, out, lse, doc_start, doc_end, *flat)
        ctx.cfg = (nb_win, near, scale, q_e.dtype if q_e is not None else None, r.dtype, P_near.dtype, sinks.dtype)
        ctx.tile, ctx.mat, ctx.bias_mode = A.BWD_TILE, A.BIAS_MODE == "mat", A.BIAS_MODE
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, r_c, Pn, sinks_f, out, lse, doc_start, doc_end, *flat = ctx.saved_tensors
        nb_win, near, scale, qe_dtype, r_dtype, p_dtype, s_dtype = ctx.cfg
        HD = q.shape[-1]
        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = -torch.exp(sinks_f - lse) * delta
        dq, dk, dv, dr, dPn = _F._band_bwd(
            do, q, k, v, r_c, Pn, lse, delta, doc_start, doc_end, True, nb_win, near, ctx.tile, ctx.mat, ctx.bias_mode
        )
        dq, dk, dv = dq.float(), dk.float(), dv.float()
        dq_e = dk_e = None
        for i, (cu, mx, win) in enumerate(ctx.parts):
            qa, ka, va, idx_q, idx_k = flat[5 * i:5 * i + 5]
            E = qa.shape[-1] - HD
            do_p, o_p = do[idx_q], out[idx_q]
            if E:
                do_p = F.pad(do_p, (0, E))
                o_p = F.pad(o_p, (0, E))
            dqa, dka, dva = _F._far_bwd(do_p, qa, ka, va, o_p, lse[idx_q].t().contiguous(), cu, mx, win, scale)
            dq.index_add_(0, idx_q, dqa[..., :HD].float())
            dk.index_add_(0, idx_k, dka[..., :HD].float())
            dv.index_add_(0, idx_k, dva[..., :HD].float())
            if E:
                dq_e = dqa[..., HD:].to(qe_dtype)
                dk_e = dka[..., HD:].to(qe_dtype)
        return (
            dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), dq_e, dk_e,
            dr.to(r_dtype), dPn.to(p_dtype), dsinks.to(s_dtype),
            None, None, None, None, None, None, None, None,
        )


def _shifted_index(doc_start: torch.Tensor, doc_end: torch.Tensor, shift: int, win: int):
    res = _F._far_index(doc_start, doc_end, shift)
    return None if res is None else (*res, int(win))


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
    near: int = None,
    nfreq: int = None,
) -> torch.Tensor:
    near = FourierCfg.NEAR if near is None else int(near)
    nfreq = FourierCfg.NFREQ if nfreq is None else int(nfreq)
    span = min(int(window), int(rel_ext)) if is_sliding else int(rel_ext)
    near = min(max(1, near), span)
    HD = q.shape[-1]
    mid = far = q_e = k_e = None
    L = span - near
    if L > 0:
        mid = _shifted_index(doc_start, doc_end, near, L - 1)
    if mid is not None:
        idx_q, idx_k = mid[0], mid[1]
        F_ = min(nfreq, L)
        _, Bp, w = _dct_basis(L, F_, q.device)
        C = Bp @ rel_proj_w[near:near + L].float()
        a = F.linear(rel_states[idx_q].float(), C) * (HD ** 0.5)
        cq, sq, k_e = _cached_mid_trig(idx_q, idx_k, near, L, F_, w, k.shape[1], q.dtype)
        q_e = torch.cat([a * cq[:, None], a * sq[:, None]], dim=-1)
        if q.dtype != torch.float32:
            q_e = q_e.to(q.dtype)
    if (not is_sliding) or int(window) > int(rel_ext):
        far = _F._far_index(doc_start, doc_end, int(rel_ext))
        if far is not None:
            far = (*far, -1 if not is_sliding else (int(window) - int(rel_ext) - 1))
    if not torch.is_grad_enabled():
        return _near_mid_far_eval_fwd(
            q, k, v, q_e, k_e, rel_states, rel_proj_w[:near], sinks, doc_start, doc_end, is_sliding, int(window), near, mid, far
        )
    return _NearMidFar.apply(
        q, k, v, q_e, k_e, rel_states, rel_proj_w[:near], sinks, doc_start, doc_end,
        is_sliding, int(window), int(rel_ext), near, mid, far,
    )


@torch.inference_mode(False)
def configure_verified_fourier_attn(
    device,
    H: int = 16,
    KV: int = 4,
    HD: int = 64,
    DR: int = 16,
    near: int = 64,
    nfreq: int = 32,
    rel_ext: int = 1024,
    window: int = 1024,
    tol_bf16: float = 2.5e-2,
):
    """Startup CUDA fwd+bwd verification across near (`<64`), mid (`[64, 1024)`), and far (`>=1024`) bands.
    Requires live FA3 when `device.type == 'cuda'` (returns `(False, info)` for safe exact-kernel fallback otherwise).
    """
    from inkling_trunk import build_doc_meta, inkling_attn_ref

    dev = torch.device(device)
    if dev.type == "cuda" and _F._fa3_iface() is None:
        return False, {"ok": False, "reason": "fa3_unavailable"}

    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    tol = tol_bf16 if dtype == torch.bfloat16 else 2.5e-4
    N = 1792 if dev.type == "cuda" else 384
    cu = (
        torch.tensor([0, 96, 1792], device=dev, dtype=torch.int32)
        if dev.type == "cuda"
        else torch.tensor([0, 48, 384], device=dev, dtype=torch.int32)
    )
    rel_t = rel_ext if dev.type == "cuda" else 192
    win_t = window if dev.type == "cuda" else 192
    near_t = min(near, rel_t // 2)

    try:
        with torch.enable_grad():
            g = torch.Generator(device=dev).manual_seed(20261203)
            q0 = torch.randn((N, H, HD), generator=g, device=dev, dtype=dtype)
            k0 = torch.randn((N, KV, HD), generator=g, device=dev, dtype=dtype)
            v0 = torch.randn((N, KV, HD), generator=g, device=dev, dtype=dtype)
            r0 = torch.randn((N, H, DR), generator=g, device=dev, dtype=torch.float32) * 0.25
            P0 = torch.randn((rel_t, DR), generator=g, device=dev, dtype=torch.float32) * 0.25
            s0 = torch.randn((N, H), generator=g, device=dev, dtype=torch.float32)
            do = torch.randn((N, H, HD), generator=g, device=dev, dtype=dtype)
            ds, de, *_ = build_doc_meta(cu, N, 8192, 0.1)

            max_rel = 0.0
            for is_sl in (True, False):
                qt = q0.detach().clone().requires_grad_(True)
                kt = k0.detach().clone().requires_grad_(True)
                vt = v0.detach().clone().requires_grad_(True)
                rt = r0.detach().clone().requires_grad_(True)
                Pt = P0.detach().clone().requires_grad_(True)
                st = s0.detach().clone().requires_grad_(True)
                out_f = inkling_attn_fourier(
                    qt, kt, vt, rt, Pt, st, ds, de, is_sl, win_t, rel_t, near=near_t, nfreq=nfreq
                )
                (out_f.float() * do.float()).sum().backward()

                qr = q0.detach().clone().requires_grad_(True)
                kr = k0.detach().clone().requires_grad_(True)
                vr = v0.detach().clone().requires_grad_(True)
                rr = r0.detach().clone().requires_grad_(True)
                Pr = P0.detach().clone().requires_grad_(True)
                sr = s0.detach().clone().requires_grad_(True)
                P_eff = projected_rel_proj(Pr, rel_t, win_t, is_sl, near=near_t, nfreq=nfreq)
                out_r = inkling_attn_ref(qr, kr, vr, rr, P_eff, sr, cu, is_sl, win_t, rel_t)
                (out_r.float() * do.float()).sum().backward()

                for a_t, b_t in (
                    (out_f, out_r),
                    (qt.grad, qr.grad),
                    (kt.grad, kr.grad),
                    (vt.grad, vr.grad),
                    (rt.grad, rr.grad),
                    (Pt.grad, Pr.grad),
                    (st.grad, sr.grad),
                ):
                    rel = float(
                        torch.linalg.vector_norm((a_t.detach().float() - b_t.detach().float()).reshape(-1))
                        / torch.linalg.vector_norm(b_t.detach().float().reshape(-1)).clamp(min=1e-8)
                    )
                    if not math.isfinite(rel) or rel > tol:
                        return False, {"ok": False, "is_sliding": is_sl, "rel_err": rel, "tol": tol}
                    if rel > max_rel:
                        max_rel = rel

        with torch.inference_mode():
            out_inf = inkling_attn_fourier(
                q0, k0, v0, r0, P0, s0, ds, de, False, win_t, rel_t, near=near_t, nfreq=nfreq
            )
            if not bool(torch.isfinite(out_inf).all().item()):
                return False, {"ok": False, "reason": "nonfinite_inference"}

        return True, {
            "ok": True,
            "near": int(near),
            "nfreq": int(nfreq),
            "fa3": bool(_F._fa3_iface() is not None),
            "max_rel_err": round(max_rel, 6),
        }
    except Exception as ex:
        return False, {"ok": False, "reason": repr(ex)}
