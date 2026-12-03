"""Group D (`sr-72`) Orthonormal DCT-II Split-Band FA3 Inkling Attention (`inkling_attn_fourier`).

Same call signature as `inkling_attn_fused`, decomposing relative-lag bias `P[lag]` (`rel_proj.weight`, `[rel_ext, d_rel]`):
  - `near` (`lag < NEAR`, default `64`): exact SM90 Triton band kernel with `P[:NEAR]` and per-token sink (`~2` tiles/q-block).
  - `mid` (`NEAR <= lag < min(window, rel_ext)`): projects `P[NEAR : NEAR + L]` onto the first `NFREQ` (`32`) DCT-II modes:
      `c(l) = sum_j a_j cos(w_j (l + 1/2))` with `l = m - n - NEAR`,
      `cos(tq - tk) = cos(tq) cos(tk) + sin(tq) sin(tk)`,
    giving an exact inner product of `2 * NFREQ = 64` extra Q/K dims (`hd_aug = 64 + 64 = 128`, `V` zero-padded) executed
    as a single Hopper FA3 varlen call on ` NEAR`-shifted queries (`causal=True, window_size_left = L - 1`).
  - `far` (`lag >= rel_ext` on Full-32K layers): standard FA3 varlen call at `hd = 64` (`SPLIT_FAR`).
All bands merge via online log-sum-exp; backward uses the merged `(out, lse)` so every band returns its exact gradient share.
"""
import math

import numpy as np
import torch

import inkling_attn_fused as _F


class FourierCfg:
    NEAR = 64      # lags below this use P[:NEAR] exactly in Triton; NEAR >= rel_ext recovers exact stock attention
    NFREQ = 32     # DCT-II modes for the mid band; extra Q/K dims = 2 * NFREQ (64 + 64 = 128 for hd=64)


_BASIS = {}
_TRIG_CACHE = {}


def _dct_basis(L: int, F_: int, device):
    """B [L, F_] = cos(pi j (l + 1/2) / L) and its pseudo-inverse [F_, L] (fp32). Columns are orthogonal."""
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


def projected_rel_proj(P: torch.Tensor, rel_ext: int, window: int, is_sliding: bool, near=None, nfreq=None) -> torch.Tensor:
    """Effective `[rel_ext, d_rel]` profile applied by `inkling_attn_fourier` (for CPU/eval reference & `self_check`)."""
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


def _angles(pos: torch.Tensor, w: torch.Tensor, offset: float):
    """`cos/sin` of `w * (pos + offset)`, computed in fp64 and reduced `mod 2*pi`: `[T, F_]` fp32 each."""
    th = torch.remainder((pos.double() + offset)[:, None] * w[None, :], 2.0 * math.pi)
    return torch.cos(th).float(), torch.sin(th).float()


def _cached_mid_trig(idx_q: torch.Tensor, idx_k: torch.Tensor, near: int, L: int, F_: int, kv_heads: int, k_dtype):
    """Caches step-invariant `(cq, sq, k_e)` across all layers sharing `_F._far_index`'s cached `(idx_q, idx_k)`."""
    key = (idx_q.data_ptr(), idx_k.data_ptr(), int(idx_q.numel()), int(near), int(L), int(F_), int(kv_heads), k_dtype, str(idx_q.device))
    hit = _TRIG_CACHE.get(key)
    if hit is not None:
        return hit
    _, _, w = _dct_basis(L, F_, idx_q.device)
    cq, sq = _angles(idx_q - near, w, 0.5)
    ck, sk = _angles(idx_k, w, 0.0)
    k_e = torch.cat([ck, sk], dim=-1)
    if k_dtype != torch.float32:
        k_e = k_e.to(k_dtype)
    k_e = k_e[:, None, :].expand(-1, kv_heads, -1)
    if len(_TRIG_CACHE) >= 4:
        _TRIG_CACHE.clear()
    _TRIG_CACHE[key] = (cq, sq, k_e)
    return cq, sq, k_e


class _NearMidFar(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, q_e, k_e, r, P_near, sinks, doc_start, doc_end, is_sliding, window, rel_ext, near, mid, far):
        A = _F.InklingAttnFused
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        _, _, HD = q.shape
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
        ctx.save_for_backward(q, k, v, r_c, Pn, sinks_f, out, lse, doc_start, doc_end, *flat)
        ctx.cfg = (nb_win, near, scale, q_e.dtype if q_e is not None else None, r.dtype, P_near.dtype, sinks.dtype)
        ctx.tile, ctx.mat = A.BWD_TILE, A.BIAS_MODE == "mat"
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
            do, q, k, v, r_c, Pn, lse, delta, doc_start, doc_end, True, nb_win, near, ctx.tile, ctx.mat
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
            dqa, dka, dva = _F._far_bwd(do_p, qa, ka, va, o_p, lse[idx_q].t().contiguous(), cu, mx, win, scale)
            dq.index_add_(0, idx_q, dqa[..., :HD].float())
            dk.index_add_(0, idx_k, dka[..., :HD].float())
            dv.index_add_(0, idx_k, dva[..., :HD].float())
            if E:
                dq_e, dk_e = dqa[..., HD:].to(qe_dtype), dka[..., HD:].to(qe_dtype)
        return (
            dq.to(q.dtype),
            dk.to(k.dtype),
            dv.to(v.dtype),
            dq_e,
            dk_e,
            dr.to(r_dtype),
            dPn.to(p_dtype),
            dsinks.to(s_dtype),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _shifted_index(doc_start, doc_end, shift: int, win: int):
    res = _F._far_index(doc_start, doc_end, shift)
    return None if res is None else (*res, win)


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
    near=None,
    nfreq=None,
):
    near = FourierCfg.NEAR if near is None else int(near)
    nfreq = FourierCfg.NFREQ if nfreq is None else int(nfreq)
    # Never let a missing FA3 backend on GPU trigger dense O(N^2) `_far_fwd_torch` (`64 GiB` OOM at 32K);
    # fall back directly to exact `O(1)`-workspace Triton `inkling_attn_fused`.
    if q.is_cuda and _F._far_backend(q) is None:
        Pp = projected_rel_proj(rel_proj_w, rel_ext, window, is_sliding, near=near, nfreq=nfreq)
        return _F.inkling_attn_fused(q, k, v, rel_states, Pp, sinks, doc_start, doc_end, is_sliding, window, rel_ext)

    span = min(int(window), int(rel_ext)) if is_sliding else int(rel_ext)
    near = min(near, span)
    _, _, HD = q.shape
    mid = far = q_e = k_e = None
    L = span - near
    if L > 0:
        mid = _shifted_index(doc_start, doc_end, near, L - 1)
    if mid is not None:
        idx_q, idx_k = mid[0], mid[1]
        F_ = min(nfreq, L)
        _, Bp, _ = _dct_basis(L, F_, q.device)
        C = Bp @ rel_proj_w[near : near + L].float()
        a = torch.nn.functional.linear(rel_states[idx_q].float(), C) * (HD ** 0.5)
        cq, sq, k_e = _cached_mid_trig(idx_q, idx_k, near, L, F_, k.shape[1], k.dtype)
        q_e = torch.cat([a * cq[:, None, :], a * sq[:, None, :]], dim=-1)
        if q.dtype != torch.float32:
            q_e = q_e.to(q.dtype)
    if not is_sliding or window > rel_ext:
        far = _F._far_index(doc_start, doc_end, int(rel_ext))
        if far is not None:
            far = (*far, -1 if not is_sliding else int(window) - int(rel_ext) - 1)
    return _NearMidFar.apply(
        q, k, v, q_e, k_e, rel_states, rel_proj_w[:near], sinks,
        doc_start, doc_end, is_sliding, int(window), int(rel_ext), near, mid, far,
    )


@torch.inference_mode(False)
def self_check(
    device,
    N: int = 8192,
    H: int = 16,
    KV: int = 4,
    HD: int = 64,
    d_rel: int = 16,
    rel_ext: int = 1024,
    near=None,
    nfreq=None,
    tol: float = 0.08,
    dtype=torch.bfloat16,
):
    """Runtime parity & FA3 backend guard (`sr-72`): compares `inkling_attn_fourier` vs exact `inkling_attn_fused`
    on `projected_rel_proj` across sliding-1024 and full layers (output + all 6 gradients). Returns `(ok, worst_rel_err)`.
    """
    near_i = FourierCfg.NEAR if near is None else int(near)
    nfreq_i = FourierCfg.NFREQ if nfreq is None else int(nfreq)
    dev = torch.device(device)
    if dev.type == "cuda":
        probe_hd = HD + 2 * nfreq_i
        probe = torch.empty((1, H, probe_hd), dtype=dtype, device=dev)
        if _F._far_backend(probe) is None:
            return False, float("inf")
    with torch.enable_grad():
        g = torch.Generator().manual_seed(1234)
        cu = torch.tensor([0, N * 3 // 16, N * 9 // 16, N], dtype=torch.int32, device=dev)
        idx = torch.arange(N, dtype=torch.int32, device=dev)
        seg = torch.searchsorted(cu[1:], idx, right=True)
        ds, de = cu[seg].contiguous(), cu[seg + 1].contiguous()
        mk = lambda *s, sc=1.0: (torch.randn(*s, generator=g) * sc).to(dev)
        q, k, v = mk(N, H, HD, sc=0.7), mk(N, KV, HD, sc=0.7), mk(N, KV, HD)
        rs, rp, sk, do = mk(N, H, d_rel, sc=0.5), mk(rel_ext, d_rel, sc=0.5), mk(N, H), mk(N, H, HD)
        worst = 0.0
        for sliding, window in ((True, 1024), (False, N)):
            outs = []
            for name in ("exact", "fourier"):
                ins = [t.clone().to(dtype).requires_grad_() for t in (q, k, v, rs)]
                ins += [rp.clone().requires_grad_(), sk.clone().requires_grad_()]
                if name == "exact":
                    Pp = projected_rel_proj(ins[4], rel_ext, window, sliding, near=near_i, nfreq=nfreq_i)
                    o = _F.inkling_attn_fused(*ins[:4], Pp, ins[5], ds, de, sliding, window, rel_ext)
                else:
                    o = inkling_attn_fourier(
                        *ins, ds, de, sliding, window, rel_ext, near=near_i, nfreq=nfreq_i
                    )
                o.float().backward(do)
                outs.append([o.detach().float()] + [t.grad.float() for t in ins])
            for a, b in zip(*outs):
                err = ((a - b).abs().max() / (a.abs().max() + 1e-12)).item()
                worst = max(worst, err if math.isfinite(err) else float("inf"))
        return worst <= tol, worst
