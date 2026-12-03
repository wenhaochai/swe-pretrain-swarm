"""Step-cached, zero-sync `Fourier-RelLag` FA3 attention for Unlooped Inkling 2 Mini.

Splits the 1,024-tap input-conditioned relative-lag bias (`rel_proj.weight`, `[rel_ext, d_rel]`) by lag so
nearly all KV work runs on Hopper WGMMA FlashAttention-3 (`FA3`):
  - `near` (`0 <= lag < NEAR = 64`): exact `P[:NEAR]` via the SM90 Triton band kernel (`2` KV tiles/block,
    `64 MiB` `drl` scratch vs `1.07 GiB` at `rel_ext=1024`, sinks included).
  - `mid` (`NEAR <= lag < min(window, rel_ext)`, `L = 960`): `P[NEAR:NEAR+L]` projected onto `NFREQ = 32`
    orthogonal DCT-II basis functions of lag (`cond = sqrt(2)`). Using within-document positions,
    `cos(w_j (l + 0.5)) = cos(tq_j) cos(tk_j) + sin(tq_j) sin(tk_j)`, reducing the mid-band bias to `2*NFREQ = 64`
    extra Q/K channels on one varlen FA3 call (`hd = 64 + 64 = 128`, `V` zero-padded, `scale = 64**-0.5`).
  - `far` (`lag >= rel_ext` on full-attention layers `L5, L11, L17`): zero bias, varlen FA3 (`hd = 64`).
All active bands are combined by exact log-sum-exp (`LSE`), and backward passes global `(out, lse)` into all three
bands for exact gradients (`<= 1.5e-6` vs `inkling_attn_ref(..., projected_rel_proj(P))` in FP32).

Key runtime optimizations over `sr-72/d-inkling-fourier@f8a32998`:
  1. Within-document translation-invariant trig tables (`cq_tab, sq_tab, ke_tab`) cached O(1) per `(L, F, device)`:
     zero `fp64` trig kernels per step and bounded `[0, max_doc_len)` phases regardless of packed `B * T`.
  2. `precompute_fourier_step_meta` builds `near` Triton bounds, `mid` shift + `cq/sq/ke`, and `far` shift ONCE per
     packed batch with a SINGLE combined `.tolist()` sync (0 syncs inside the 18-layer forward loop).
  3. Zero-save `_near_mid_far_infer` fast path under `torch.no_grad()` for `[swa_sel]` and 32K `nanotb.score`.
  4. Safe CUDA fallback to `inkling_attn_fused(..., projected_rel_proj(P))` if FA3 `hd=128` is unavailable (never
     dense O(N^2) FP32 on GPU).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
import triton

import inkling_attn_fused as _F


class FourierCfg:
    NEAR = 64       # exact Triton band lags [0, NEAR)
    NFREQ = 32      # DCT-II modes for [NEAR, min(window, rel_ext)); extra Q/K dims = 2 * NFREQ = 64 -> hd = 128


_BASIS_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_TRIG_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_FA3_HD128 = None


@torch.inference_mode(False)
def _dct_basis(L: int, nfreq: int, device: torch.device):
    """Orthogonal DCT-II basis `B [L, F]` and exact pseudoinverse `Bp [F, L]` in fp32, plus `w [F]` in fp64."""
    key = (int(L), int(nfreq), str(device))
    cached = _BASIS_CACHE.get(key)
    if cached is not None:
        return cached
    w_np = np.pi * np.arange(nfreq, dtype=np.float64) / float(L)
    B_np = np.cos(np.outer(np.arange(L, dtype=np.float64) + 0.5, w_np))
    Bp_np = np.linalg.pinv(B_np)
    res = (
        torch.tensor(B_np, dtype=torch.float32, device=device),
        torch.tensor(Bp_np, dtype=torch.float32, device=device),
        torch.tensor(w_np, dtype=torch.float64, device="cpu"),
    )
    _BASIS_CACHE[key] = res
    return res


@torch.inference_mode(False)
def _trig_tables(L: int, nfreq: int, max_len: int, hd: int, device: torch.device):
    """Cached within-document trig tables for `0 <= p < cap` (`cap >= max_len`):
    returns `(cq_f32 [cap, F], sq_f32 [cap, F], ke_f32 [cap, 2F], ke_bf16 [cap, 2F])` with balanced `hd**0.25` scale."""
    cap = max(32768, 1 << max(0, int(max_len) - 1).bit_length()) if max_len > 0 else 32768
    key = (int(L), int(nfreq), int(cap), int(hd), str(device))
    cached = _TRIG_CACHE.get(key)
    if cached is not None:
        return cached
    _, _, w_cpu = _dct_basis(L, nfreq, device)
    pos = torch.arange(cap, dtype=torch.float64, device="cpu")
    th_q = torch.remainder((pos + 0.5)[:, None] * w_cpu[None, :], 2.0 * math.pi)
    th_k = torch.remainder(pos[:, None] * w_cpu[None, :], 2.0 * math.pi)
    k_scale = float(hd) ** 0.25
    cq = torch.cos(th_q).to(dtype=torch.float32, device=device).contiguous()
    sq = torch.sin(th_q).to(dtype=torch.float32, device=device).contiguous()
    ke_f32 = (torch.cat([torch.cos(th_k), torch.sin(th_k)], dim=-1) * k_scale).to(
        dtype=torch.float32, device=device
    ).contiguous()
    ke_bf16 = ke_f32.to(dtype=torch.bfloat16).contiguous()
    res = (cq, sq, ke_f32, ke_bf16)
    _TRIG_CACHE[key] = res
    return res


@torch.inference_mode(False)
def _fa3_hd128_iface():
    """Verify and cache SM90 FA3 for `hd=128` varlen forward + backward with explicit `softmax_scale=64**-0.5`."""
    global _FA3_HD128
    if _FA3_HD128 is None:
        _FA3_HD128 = False
        fa = _F._fa3_iface()
        if fa is not None and torch.cuda.is_available():
            try:
                dev = torch.device("cuda", torch.cuda.current_device())
                tq = torch.zeros((16, 4, 128), dtype=torch.bfloat16, device=dev)
                tk = torch.zeros((16, 2, 128), dtype=torch.bfloat16, device=dev)
                tv = torch.zeros((16, 2, 128), dtype=torch.bfloat16, device=dev)
                tcu = torch.tensor([0, 16], dtype=torch.int32, device=dev)
                sc = 64 ** -0.5
                to, tlse = fa._flash_attn_forward(
                    tq, tk, tv, None, None, None, None, tcu, tcu, None, None, None, 16, 16,
                    None, None, None, None, None, None, None, None, None, sc,
                    causal=True, window_size_left=15, window_size_right=0, attention_chunk=0, softcap=0.0,
                    num_splits=1, pack_gqa=None, sm_margin=0,
                )[:2]
                tdq, tdk, tdv = torch.empty_like(tq), torch.empty_like(tk), torch.empty_like(tv)
                fa._flash_attn_backward(
                    torch.zeros_like(to), tq, tk, tv, to, tlse, tcu, tcu, None, None, 16, 16,
                    tdq, tdk, tdv, sc, True, 15, 0, 0.0, False, 0,
                )
                _FA3_HD128 = fa
            except Exception:  # noqa: BLE001
                _FA3_HD128 = False
    return _FA3_HD128 or None


def fourier_fa3_available() -> bool:
    return bool(torch.cuda.is_available() and (_fa3_hd128_iface() is not None))


def projected_rel_proj(
    P: torch.Tensor,
    rel_ext: int,
    window: int,
    is_sliding: bool,
    near: int | None = None,
    nfreq: int | None = None,
) -> torch.Tensor:
    """Effective `[rel_ext, d_rel]` relative-lag matrix induced by `(near, nfreq)` DCT-II projection.
    Idempotent (`projected_rel_proj(projected_rel_proj(P)) == projected_rel_proj(P)` to fp32 precision)."""
    near_v = int(FourierCfg.NEAR if near is None else near)
    nfreq_v = int(FourierCfg.NFREQ if nfreq is None else nfreq)
    span = min(int(window), int(rel_ext)) if is_sliding else int(rel_ext)
    near_v = min(near_v, span)
    L = span - near_v
    if L <= 0:
        return P
    B, Bp, _ = _dct_basis(L, min(nfreq_v, L), P.device)
    Pm = B @ (Bp @ P[near_v : near_v + L].float())
    return torch.cat([P[:near_v].float(), Pm, P[near_v + L :].float()], dim=0).to(P.dtype)


def _varlen_fwd_scaled(qf, kf, vf, cu_f, mx: int, win_left: int, scale: float, fa):
    if fa is None:
        T, H, HD = qf.shape
        rep = H // kf.shape[1]
        out = torch.zeros(T, H, HD, dtype=torch.float32, device=qf.device)
        lse = torch.full((H, T), float("-inf"), dtype=torch.float32, device=qf.device)
        for a, b in zip(cu_f[:-1].tolist(), cu_f[1:].tolist()):
            qs = qf[a:b].float()
            ks = kf[a:b].float().repeat_interleave(rep, 1)
            vs = vf[a:b].float().repeat_interleave(rep, 1)
            sc = torch.einsum("qhd,khd->hqk", qs, ks) * scale
            lag = torch.arange(b - a, device=qf.device)[:, None] - torch.arange(b - a, device=qf.device)[None, :]
            bad = (lag < 0) | ((lag > win_left) if win_left >= 0 else torch.zeros_like(lag, dtype=torch.bool))
            sc = sc.masked_fill(bad, float("-inf"))
            lse[:, a:b] = torch.logsumexp(sc, -1)
            out[a:b] = torch.einsum("hqk,khd->qhd", torch.softmax(sc, -1), vs)
        return out.to(qf.dtype), lse
    o, lse = fa._flash_attn_forward(
        qf, kf, vf, None, None, None, None, cu_f, cu_f, None, None, None, mx, mx,
        None, None, None, None, None, None, None, None, None, scale,
        causal=True, window_size_left=win_left, window_size_right=0, attention_chunk=0, softcap=0.0,
        num_splits=1, pack_gqa=None, sm_margin=0,
    )[:2]
    return o, lse


def _varlen_bwd_scaled(do_f, qf, kf, vf, out_f, lse_f, cu_f, mx: int, win_left: int, scale: float, fa):
    if fa is None:
        T, H, HD = qf.shape
        KV = kf.shape[1]
        rep = H // KV
        dq = torch.zeros(T, H, HD, dtype=torch.float32, device=qf.device)
        dk = torch.zeros(T, KV, HD, dtype=torch.float32, device=qf.device)
        dv = torch.zeros(T, KV, HD, dtype=torch.float32, device=qf.device)
        for a, b in zip(cu_f[:-1].tolist(), cu_f[1:].tolist()):
            qs, dos = qf[a:b].float(), do_f[a:b].float()
            ks = kf[a:b].float().repeat_interleave(rep, 1)
            vs = vf[a:b].float().repeat_interleave(rep, 1)
            sc = torch.einsum("qhd,khd->hqk", qs, ks) * scale
            lag = torch.arange(b - a, device=qf.device)[:, None] - torch.arange(b - a, device=qf.device)[None, :]
            bad = (lag < 0) | ((lag > win_left) if win_left >= 0 else torch.zeros_like(lag, dtype=torch.bool))
            p = torch.exp(sc.masked_fill(bad, float("-inf")) - lse_f[:, a:b, None])
            delta = (dos * out_f[a:b].float()).sum(-1).transpose(0, 1)
            dp = torch.einsum("qhd,khd->hqk", dos, vs)
            ds = p * (dp - delta[..., None]) * scale
            dq[a:b] = torch.einsum("hqk,khd->qhd", ds, ks)
            dk[a:b] = torch.einsum("hqk,qhd->khd", ds, qs).view(b - a, KV, rep, HD).sum(2)
            dv[a:b] = torch.einsum("hqk,qhd->khd", p, dos).view(b - a, KV, rep, HD).sum(2)
        return dq, dk, dv
    dq, dk, dv = torch.empty_like(qf), torch.empty_like(kf), torch.empty_like(vf)
    fa._flash_attn_backward(
        do_f, qf, kf, vf, out_f, lse_f, cu_f, cu_f, None, None, mx, mx,
        dq, dk, dv, scale, True, win_left, 0, 0.0, False, 0,
    )
    return dq, dk, dv


def _band_near_fwd(q, k, v, r, Pn, sinks_f, doc_start, kv_lo, nb_win: int, near: int):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW, NST = _F.InklingAttnFused.FWD_TILE
    mat = _F.InklingAttnFused.BIAS_MODE == "mat"
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
    rl = _F._rel_logits(r, Pn) if mat else r
    _F._fwd_kernel[(triton.cdiv(N, BM), H)](
        q, k, v, r, Pn, sinks_f, doc_start, kv_lo, out, lse, rl,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        rl.stride(0), rl.stride(1), N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=near, WINDOW=nb_win, IS_SLIDING=True, BM=BM, BN=BN,
        LAGW=triton.next_power_of_2(BM + BN), MAT=mat, num_warps=NW, num_stages=NST,
    )
    return out, lse


def _band_near_bwd(do, q, k, v, r, Pn, lse, delta, doc_start, doc_end, bwd_lo, bwd_hi, nb_win: int, near: int,
                   bias_mode: str, p_dtype: torch.dtype):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW, NST = _F.InklingAttnFused.BWD_TILE
    NS = _F.InklingAttnFused.N_SLOTS
    LAGW = triton.next_power_of_2(BM + BN)
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    dr = torch.empty_like(r)
    mat = bias_mode == "mat"
    dense = mat or (bias_mode == "hyb")
    if mat:
        rl = _F._rel_logits(r, Pn)
        drl = torch.zeros_like(rl)
        dps = dr
    elif dense:
        rl = drl = torch.zeros((N, H, near), dtype=r.dtype, device=q.device)
        dps = dr
    else:
        rl = drl = r
        dps = torch.zeros((NS, near, DR), dtype=torch.float32, device=q.device)
    common = dict(
        GQA=H // KV, HD=HD, DR=DR, REL=near, WINDOW=nb_win, IS_SLIDING=True,
        BM=BM, BN=BN, LAGW=LAGW, MAT=mat, num_warps=NW, num_stages=NST,
    )
    _F._bwd_dq_kernel[(triton.cdiv(N, BM), H)](
        q, k, v, r, Pn, do, lse, delta, doc_start, bwd_lo, dq, dr, dps, rl, drl,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        rl.stride(0), rl.stride(1), N, HD ** -0.5, NS, DENSE_DRL=(dense and not mat), **common,
    )
    rl_dkv = r if (dense and not mat) else rl
    _F._bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
        q, k, v, r, Pn, do, lse, delta, doc_end, bwd_hi, dk, dv, rl_dkv,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        rl_dkv.stride(0), rl_dkv.stride(1), N, HD ** -0.5, **common,
    )
    if dense:
        del rl
        dr = torch.matmul(drl, Pn.to(drl.dtype))
        dPn = torch.matmul(drl.reshape(-1, near).t(), r.reshape(-1, DR)).float().to(p_dtype)
    else:
        dPn = dps.sum(0).to(p_dtype)
    return dq, dk, dv, dr, dPn


def precompute_fourier_step_meta(
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
    cu_seqlens: torch.Tensor,
    N: int,
    window: int,
    rel_ext: int,
    kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    need_bwd: bool = True,
    near: int | None = None,
    nfreq: int | None = None,
):
    """Precompute step-shared Fourier-RelLag metadata across all 18 layers with a SINGLE host sync:
    returns dict with `near`, `nfreq`, `L`, `nb_f_lo`, `nb_b_lo`, `nb_b_hi`, `mid`, `far`, `fa`, `ready`."""
    mode = _F.InklingAttnFused.FAR_BACKEND
    if mode == "torch":
        fa = None
        ready = True
    else:
        ok = doc_start.is_cuda and dtype in (torch.bfloat16, torch.float16) and int(head_dim) == 64 and int(nfreq or FourierCfg.NFREQ) == 32
        fa = _fa3_hd128_iface() if ok else None
        if fa is None and mode == "fa3":
            raise RuntimeError("FAR_BACKEND='fa3' but FA3 hd=128 is unavailable")
        ready = fa is not None

    if not ready or N == 0:
        sl_b, fl_b = _F.precompute_step_bounds(
            doc_start, doc_end, N, window, need_bwd=need_bwd, rel_ext=rel_ext, cu_seqlens=cu_seqlens
        )
        return dict(ready=False, sl_bounds=sl_b, fl_bounds=fl_b)

    near_v = min(int(FourierCfg.NEAR if near is None else near), min(int(window), int(rel_ext)))
    nfreq_v = int(FourierCfg.NFREQ if nfreq is None else nfreq)
    L_sl = min(int(window), int(rel_ext)) - near_v
    F_ = min(nfreq_v, L_sl) if L_sl > 0 else 0

    f_bm, f_bn, _, _ = _F.InklingAttnFused.FWD_TILE
    b_bm, b_bn, _, _ = _F.InklingAttnFused.BWD_TILE
    nb_f_lo, _ = _F._block_bounds(doc_start, doc_end, N, True, near_v, f_bm, f_bn)
    if need_bwd:
        nb_b_lo, nb_b_hi = _F._block_bounds(doc_start, doc_end, N, True, near_v, b_bm, b_bn)
    else:
        nb_b_lo = nb_b_hi = None

    s = cu_seqlens[:-1].long()
    e = cu_seqlens[1:].long()
    doc_lens = e - s
    if doc_lens.numel() > 0:
        len_mid = (doc_lens - near_v).clamp(min=0) if L_sl > 0 else torch.zeros_like(doc_lens)
        len_far = (doc_lens - int(rel_ext)).clamp(min=0)
        stats = torch.stack([
            len_mid.sum(),
            len_mid.max(),
            len_far.sum(),
            len_far.max(),
        ]).tolist()
        tot_mid, mx_mid, tot_far, mx_far = int(stats[0]), int(stats[1]), int(stats[2]), int(stats[3])
    else:
        len_mid = len_far = s
        tot_mid = mx_mid = tot_far = mx_far = 0

    mid_info = None
    if L_sl > 0 and tot_mid > 0:
        keep_m = len_mid > 0
        s_m = s[keep_m]
        l_m = len_mid[keep_m]
        cu_m = F.pad(torch.cumsum(l_m, 0), (1, 0)).to(torch.int32).contiguous()
        pos_k = torch.arange(tot_mid, device=doc_start.device, dtype=torch.long) - torch.repeat_interleave(
            cu_m[:-1].long(), l_m, output_size=tot_mid
        )
        idx_k = pos_k + torch.repeat_interleave(s_m, l_m, output_size=tot_mid)
        idx_q = idx_k + near_v
        cq_tab, sq_tab, ke_f32, ke_bf16 = _trig_tables(L_sl, F_, mx_mid, int(head_dim), doc_start.device)
        cq_mid = cq_tab[pos_k].unsqueeze(1)   # [T_mid, 1, F] fp32
        sq_mid = sq_tab[pos_k].unsqueeze(1)   # [T_mid, 1, F] fp32
        ke_src = ke_bf16 if dtype == torch.bfloat16 else (ke_f32.to(dtype) if dtype != torch.float32 else ke_f32)
        ke_mid = ke_src[pos_k].unsqueeze(1).expand(-1, int(kv_heads), -1)  # [T_mid, KV, 2F]
        _, Bp, _ = _dct_basis(L_sl, F_, doc_start.device)
        mid_info = (idx_q, idx_k, cu_m, mx_mid, L_sl - 1, cq_mid, sq_mid, ke_mid, Bp)

    far_info = None
    if tot_far > 0:
        keep_f = len_far > 0
        s_f = s[keep_f]
        l_f = len_far[keep_f]
        cu_f = F.pad(torch.cumsum(l_f, 0), (1, 0)).to(torch.int32).contiguous()
        pos_fk = torch.arange(tot_far, device=doc_start.device, dtype=torch.long) - torch.repeat_interleave(
            cu_f[:-1].long(), l_f, output_size=tot_far
        )
        idx_fk = pos_fk + torch.repeat_interleave(s_f, l_f, output_size=tot_far)
        idx_fq = idx_fk + int(rel_ext)
        far_info = (idx_fq, idx_fk, cu_f, mx_far, -1)

    return dict(
        ready=True,
        near=near_v,
        nfreq=F_,
        L=L_sl,
        nb_f_lo=nb_f_lo,
        nb_b_lo=nb_b_lo,
        nb_b_hi=nb_b_hi,
        mid=mid_info,
        far=far_info,
        fa=fa,
    )


class _NearMidFarFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q, k, v, q_e, k_e, r, P_near, sinks,
        doc_start, doc_end,
        nb_win: int, near: int,
        nb_f_lo, nb_b_lo, nb_b_hi,
        mid_part, far_part, fa,
    ):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        N, H, HD = q.shape
        scale = HD ** -0.5
        r_c = r.to(q.dtype).contiguous()
        Pn = P_near.float().contiguous()
        sinks_f = sinks.float().contiguous()
        out, lse = _band_near_fwd(q, k, v, r_c, Pn, sinks_f, doc_start, nb_f_lo, nb_win, near)

        o32 = None
        saved_parts = []
        part_meta = []
        for part, is_mid in ((mid_part, True), (far_part, False)):
            if part is None:
                continue
            if o32 is None:
                o32 = out.float()
            idx_q, idx_k, cu_p, mx_p, win_p = part
            if is_mid:
                E = q_e.shape[-1]
                qa = torch.cat([q[idx_q], q_e.to(q.dtype)], dim=-1).contiguous()
                ka = torch.cat([k[idx_k], k_e.to(k.dtype)], dim=-1).contiguous()
                va = F.pad(v[idx_k], (0, E)).contiguous()
            else:
                qa = q[idx_q].contiguous()
                ka = k[idx_k].contiguous()
                va = v[idx_k].contiguous()
            o_p, lse_p = _varlen_fwd_scaled(qa, ka, va, cu_p, mx_p, win_p, scale, fa)
            lse_b = lse[idx_q]
            lse_p_t = lse_p.t()
            lse_t = torch.logaddexp(lse_b, lse_p_t)
            o32[idx_q] = (
                o32[idx_q] * torch.exp(lse_b - lse_t)[..., None]
                + o_p[..., :HD].float() * torch.exp(lse_p_t - lse_t)[..., None]
            )
            lse[idx_q] = lse_t
            saved_parts.extend((qa, ka, va, idx_q, idx_k, cu_p))
            part_meta.append((mx_p, win_p, is_mid))

        if o32 is not None:
            out = o32.to(q.dtype)

        ctx.save_for_backward(
            q, k, v, r_c, Pn, sinks_f, out, lse, doc_start, doc_end,
            nb_b_lo, nb_b_hi, *saved_parts,
        )
        ctx.part_meta = part_meta
        ctx.cfg = (
            nb_win, near, scale,
            q_e.dtype if q_e is not None else None,
            r.dtype, P_near.dtype, sinks.dtype,
            _F.InklingAttnFused.BIAS_MODE,
            fa,
        )
        return out

    @staticmethod
    def backward(ctx, dout):
        (
            q, k, v, r_c, Pn, sinks_f, out, lse, doc_start, doc_end,
            nb_b_lo, nb_b_hi, *saved_parts,
        ) = ctx.saved_tensors
        nb_win, near, scale, qe_dtype, r_dtype, p_dtype, s_dtype, bias_mode, fa = ctx.cfg
        N, H, HD = q.shape
        if nb_b_lo is None or nb_b_hi is None:
            BM, BN, _, _ = _F.InklingAttnFused.BWD_TILE
            nb_b_lo, nb_b_hi = _F._block_bounds(doc_start, doc_end, N, True, nb_win, BM, BN)

        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = -torch.exp(sinks_f - lse) * delta
        dq, dk, dv, dr, dPn = _band_near_bwd(
            do, q, k, v, r_c, Pn, lse, delta, doc_start, doc_end,
            nb_b_lo, nb_b_hi, nb_win, near, bias_mode, p_dtype,
        )

        dq_e = None
        if ctx.part_meta:
            dq_f32, dk_f32, dv_f32 = dq.float(), dk.float(), dv.float()
            for i, (mx_p, win_p, is_mid) in enumerate(ctx.part_meta):
                qa, ka, va, idx_q, idx_k, cu_p = saved_parts[6 * i : 6 * (i + 1)]
                E = qa.shape[-1] - HD
                if E > 0:
                    do_p = F.pad(do[idx_q], (0, E)).contiguous()
                    o_p = F.pad(out[idx_q], (0, E)).contiguous()
                else:
                    do_p = do[idx_q].contiguous()
                    o_p = out[idx_q].contiguous()
                dqa, dka, dva = _varlen_bwd_scaled(
                    do_p, qa, ka, va, o_p, lse[idx_q].t().contiguous(),
                    cu_p, mx_p, win_p, scale, fa,
                )
                dq_f32.index_add_(0, idx_q, dqa[..., :HD].float())
                dk_f32.index_add_(0, idx_k, dka[..., :HD].float())
                dv_f32.index_add_(0, idx_k, dva[..., :HD].float())
                if is_mid and E > 0:
                    dq_e = dqa[..., HD:].to(qe_dtype)
            dq, dk, dv = dq_f32.to(q.dtype), dk_f32.to(k.dtype), dv_f32.to(v.dtype)

        return (
            dq, dk, dv, dq_e, None, dr.to(r_dtype), dPn, dsinks.to(s_dtype),
            None, None, None, None, None, None, None, None, None, None,
        )


def _near_mid_far_infer(
    q, k, v, q_e, k_e, r, P_near, sinks,
    doc_start, nb_win: int, near: int, nb_f_lo,
    mid_part, far_part, fa,
):
    """Zero-autograd-save inference fast path for `[swa_sel]` and 32K `nanotb.score`."""
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    N, H, HD = q.shape
    scale = HD ** -0.5
    r_c = r.to(q.dtype).contiguous()
    Pn = P_near.float().contiguous()
    sinks_f = sinks.float().contiguous()
    out, lse = _band_near_fwd(q, k, v, r_c, Pn, sinks_f, doc_start, nb_f_lo, nb_win, near)
    o32 = None
    for part, is_mid in ((mid_part, True), (far_part, False)):
        if part is None:
            continue
        if o32 is None:
            o32 = out.float()
        idx_q, idx_k, cu_p, mx_p, win_p = part
        if is_mid:
            E = q_e.shape[-1]
            qa = torch.cat([q[idx_q], q_e.to(q.dtype)], dim=-1).contiguous()
            ka = torch.cat([k[idx_k], k_e.to(k.dtype)], dim=-1).contiguous()
            va = F.pad(v[idx_k], (0, E)).contiguous()
        else:
            qa = q[idx_q].contiguous()
            ka = k[idx_k].contiguous()
            va = v[idx_k].contiguous()
        o_p, lse_p = _varlen_fwd_scaled(qa, ka, va, cu_p, mx_p, win_p, scale, fa)
        lse_b = lse[idx_q]
        lse_p_t = lse_p.t()
        lse_t = torch.logaddexp(lse_b, lse_p_t)
        o32[idx_q] = (
            o32[idx_q] * torch.exp(lse_b - lse_t)[..., None]
            + o_p[..., :HD].float() * torch.exp(lse_p_t - lse_t)[..., None]
        )
        lse[idx_q] = lse_t
    return o32.to(q.dtype) if o32 is not None else out


def inkling_attn_fourier(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_w: torch.Tensor,
    sinks: torch.Tensor,
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
    cu_seqlens: torch.Tensor,
    is_sliding: bool,
    window: int,
    rel_ext: int,
    fmeta: dict | None = None,
) -> torch.Tensor:
    N, H, HD = q.shape
    if N == 0:
        return q.new_empty((0, H, HD))

    if fmeta is None:
        sl_win = min(int(window), int(rel_ext)) if is_sliding else int(rel_ext)
        fmeta = precompute_fourier_step_meta(
            doc_start, doc_end, cu_seqlens, N, sl_win, rel_ext,
            kv_heads=k.shape[1], head_dim=HD, dtype=q.dtype, need_bwd=torch.is_grad_enabled(),
        )

    if not fmeta.get("ready", False):
        P_eff = projected_rel_proj(rel_proj_w, rel_ext, window, is_sliding)
        bounds = fmeta["sl_bounds"] if is_sliding else fmeta["fl_bounds"]
        return _F.inkling_attn_fused(
            q, k, v, rel_states, P_eff, sinks, doc_start, doc_end, is_sliding, window, rel_ext, bounds=bounds
        )

    near = int(fmeta["near"])
    L = int(fmeta["L"])
    nb_win = min(int(window), near) if is_sliding else near
    mid_info = fmeta["mid"]
    q_e = k_e = mid_part = None
    if mid_info is not None:
        idx_q, idx_k, cu_m, mx_m, win_m, cq_mid, sq_mid, ke_mid, Bp = mid_info
        C = Bp @ rel_proj_w[near : near + L].float()                         # [F, d_rel]
        q_scale_e = float(HD) ** 0.25
        a = F.linear(rel_states[idx_q].float(), C) * q_scale_e               # [T_mid, H, F]
        q_e = torch.cat([a * cq_mid, a * sq_mid], dim=-1)
        if q.dtype != torch.float32:
            q_e = q_e.to(q.dtype)
        k_e = ke_mid
        mid_part = (idx_q, idx_k, cu_m, mx_m, win_m)

    far_part = fmeta["far"] if (not is_sliding) else None

    if not torch.is_grad_enabled():
        return _near_mid_far_infer(
            q, k, v, q_e, k_e, rel_states, rel_proj_w[:near], sinks,
            doc_start, nb_win, near, fmeta["nb_f_lo"], mid_part, far_part, fmeta["fa"],
        )

    return _NearMidFarFn.apply(
        q, k, v, q_e, k_e, rel_states, rel_proj_w[:near], sinks,
        doc_start, doc_end, nb_win, near,
        fmeta["nb_f_lo"], fmeta["nb_b_lo"], fmeta["nb_b_hi"],
        mid_part, far_part, fmeta["fa"],
    )
