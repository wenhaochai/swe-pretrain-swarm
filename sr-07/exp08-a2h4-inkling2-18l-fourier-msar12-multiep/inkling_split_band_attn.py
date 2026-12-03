"""Zero-Spill SM90 Split-Band RelLag-1024 (`BIAS_MODE='hyb'`) + 3-Tier Far-Band FA3/FA2 for Inkling 2 Mini.

Combines:
  1. Group-D (`sr-72@a3f0ccec`, `sr-38`) zero-spill SM90 Triton kernels (`FWD_TILE=(64,64,8,2)`,
     `BWD_TILE=(32,64,8,2)` with rolled GQA loop, `BIAS_MODE='hyb'` / `DENSE_DRL=True` + two cuBLAS GEMMs
     for `dr` & `dP`, eliminating inverse `tl.gather` and 64-slot FP32 `atomic_add`).
  2. Exact algebraic split-band far-field (`lags >= rel_ext = 1024`, zero bias, zero sink) with 3-tier dispatch:
     - Tier 1 (`fa3`): Hopper WGMMA `flash-attn3` (`kernels-community/flash-attn3` cached offline).
     - Tier 2 (`fa2`): PyTorch built-in `torch.ops.aten._flash_attention_forward` / `_flash_attention_backward`.
     - Tier 3 (`triton` / `torch` CPU unit test): Full Triton kernel (`b_sliding=False`).
  3. Strictly stateless (`nanotb.score --stateless` safe): zero module-level mutable bounds cache; per-step
     `(sl_bounds, fl_bounds)` attaches transiently to the local `doc_start` tensor created inside `build_doc_meta`.
"""
from __future__ import annotations

import os
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tile_bias(
    r, P_ptr, m0, n0,
    REL: tl.constexpr, DR: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
):
    base = m0 - n0 - (BN - 1)
    lag = base + tl.arange(0, LAGW)
    pm = (lag >= 0) & (lag < REL)
    offs_c = tl.arange(0, DR)
    pseg = tl.load(P_ptr + lag[None, :] * DR + offs_c[:, None], mask=pm[None, :], other=0.0)
    t = tl.dot(r, pseg.to(r.dtype))
    idx = tl.arange(0, BM)[:, None] - tl.arange(0, BN)[None, :] + (BN - 1)
    return tl.gather(t, idx, axis=1), pseg, pm


@triton.jit
def _fwd_kernel(
    Q, K, V, R, P, SINK, DS, KVLO, OUT, LSE, RL,
    sqn, sqh, skn, skh, srn, srh, ssn, sln, slh, N, sm_scale,
    GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
    IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr, MAT: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    kvh = pid_h // GQA
    m0 = pid_m * BM
    offs_m = m0 + tl.arange(0, BM)
    offs_d = tl.arange(0, HD)
    mask_m = offs_m < N
    ds_m = tl.load(DS + offs_m, mask=mask_m, other=N)
    q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + tl.arange(0, DR)[None, :], mask=mask_m[:, None], other=0.0)
    m_i = tl.load(SINK + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0).to(tl.float32)
    l_i = tl.full([BM], 1.0, dtype=tl.float32)
    acc = tl.zeros([BM, HD], dtype=tl.float32)
    lo = tl.load(KVLO + pid_m)
    hi = min(N, m0 + BM)
    for n0 in range(lo, hi, BN):
        offs_n = n0 + tl.arange(0, BN)
        mask_n = offs_n < hi
        k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k)) * sm_scale
        dist = offs_m[:, None] - offs_n[None, :]
        valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
        if IS_SLIDING:
            valid = valid & (dist < WINDOW)
        if n0 + BN > m0 - REL + 1:
            if MAT:
                bias = tl.load(
                    RL + offs_m[:, None].to(tl.int64) * sln + pid_h * slh + tl.minimum(tl.maximum(dist, 0), REL - 1),
                    mask=valid & (dist < REL), other=0.0,
                ).to(tl.float32)
            else:
                bias, _, _ = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
            qk = qk + tl.where(dist < REL, bias, 0.0)
        qk = tl.where(valid, qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp(m_i - m_ij)
        p = tl.exp(qk - m_ij[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_ij
    tl.store(
        OUT + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :],
        (acc / l_i[:, None]).to(q.dtype),
        mask=mask_m[:, None],
    )
    tl.store(LSE + offs_m.to(tl.int64) * ssn + pid_h, m_i + tl.log(l_i), mask=mask_m)


@triton.jit
def _bwd_dq_kernel(
    Q, K, V, R, P, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS, RL, DRL,
    sqn, sqh, skn, skh, srn, srh, ssn, sln, slh, N, sm_scale, n_slots,
    GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
    IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
    MAT: tl.constexpr, DENSE_DRL: tl.constexpr = False,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    kvh = pid_h // GQA
    m0 = pid_m * BM
    offs_m = m0 + tl.arange(0, BM)
    offs_d = tl.arange(0, HD)
    offs_c = tl.arange(0, DR)
    mask_m = offs_m < N
    ds_m = tl.load(DS + offs_m, mask=mask_m, other=N)
    q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    do = tl.load(DO + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + offs_c[None, :], mask=mask_m[:, None], other=0.0)
    lse = tl.load(LSE + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0)
    delta = tl.load(DELTA + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0)
    dq = tl.zeros([BM, HD], dtype=tl.float32)
    dr = tl.zeros([BM, DR], dtype=tl.float32)
    inv = tl.arange(0, BM)[:, None] + (BN - 1) - tl.arange(0, LAGW)[None, :]
    inv_ok = (inv >= 0) & (inv < BN)
    inv_c = tl.minimum(tl.maximum(inv, 0), BN - 1)
    slot = (pid_m * tl.num_programs(1) + pid_h) % n_slots
    lo = tl.load(KVLO + pid_m)
    hi = min(N, m0 + BM)
    for n0 in range(lo, hi, BN):
        offs_n = n0 + tl.arange(0, BN)
        mask_n = offs_n < hi
        k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k)) * sm_scale
        dist = offs_m[:, None] - offs_n[None, :]
        valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
        if IS_SLIDING:
            valid = valid & (dist < WINDOW)
        dp = tl.dot(do, tl.trans(v))
        if n0 + BN > m0 - REL + 1:
            if MAT:
                rl_off = offs_m[:, None].to(tl.int64) * sln + pid_h * slh + tl.minimum(tl.maximum(dist, 0), REL - 1)
                in_rel = valid & (dist < REL)
                qk = qk + tl.load(RL + rl_off, mask=in_rel, other=0.0).to(tl.float32)
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                ds = p * (dp - delta[:, None])
                dq += tl.dot(ds.to(k.dtype), k)
                tl.store(DRL + rl_off, ds.to(DRL.dtype.element_ty), mask=in_rel)
            else:
                bias, pseg, pm = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                qk = qk + tl.where(dist < REL, bias, 0.0)
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                ds = p * (dp - delta[:, None])
                dq += tl.dot(ds.to(k.dtype), k)
                if DENSE_DRL:
                    rl_off = offs_m[:, None].to(tl.int64) * sln + pid_h * slh + tl.minimum(tl.maximum(dist, 0), REL - 1)
                    tl.store(DRL + rl_off, ds.to(DRL.dtype.element_ty), mask=valid & (dist < REL))
                else:
                    dsb = tl.where(dist < REL, ds, 0.0)
                    dt = tl.where(inv_ok & pm[None, :], tl.gather(dsb, inv_c, axis=1), 0.0)
                    dtc = dt.to(r.dtype)
                    dr += tl.dot(dtc, tl.trans(pseg.to(r.dtype)))
                    dpseg = tl.dot(tl.trans(r), dtc)
                    lag = m0 - n0 - (BN - 1) + tl.arange(0, LAGW)
                    tl.atomic_add(DPS + slot * (REL * DR) + lag[None, :] * DR + offs_c[:, None], dpseg, mask=pm[None, :])
        else:
            p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
            ds = p * (dp - delta[:, None])
            dq += tl.dot(ds.to(k.dtype), k)
    tl.store(
        DQ + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :],
        (dq * sm_scale).to(q.dtype),
        mask=mask_m[:, None],
    )
    tl.store(
        DR_OUT + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + offs_c[None, :],
        dr.to(r.dtype),
        mask=mask_m[:, None],
    )


@triton.jit
def _bwd_dkv_kernel(
    Q, K, V, R, P, DO, LSE, DELTA, DE, QHI, DK, DV, RL,
    sqn, sqh, skn, skh, srn, srh, ssn, sln, slh, N, sm_scale,
    GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
    IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr, MAT: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_kv = tl.program_id(1)
    n0 = pid_n * BN
    offs_n = n0 + tl.arange(0, BN)
    offs_d = tl.arange(0, HD)
    offs_c = tl.arange(0, DR)
    mask_n = offs_n < N
    de_n = tl.load(DE + offs_n, mask=mask_n, other=0)
    k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
    v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
    dk = tl.zeros([BN, HD], dtype=tl.float32)
    dv = tl.zeros([BN, HD], dtype=tl.float32)
    lo = (n0 // BM) * BM
    hi = tl.load(QHI + pid_n)
    for m0 in range(lo, hi, BM):
        offs_m = m0 + tl.arange(0, BM)
        mask_m = offs_m < hi
        dist = offs_m[:, None] - offs_n[None, :]
        valid = mask_m[:, None] & mask_n[None, :] & (offs_m[:, None] < de_n[None, :]) & (dist >= 0)
        if IS_SLIDING:
            valid = valid & (dist < WINDOW)
        band = n0 + BN > m0 - REL + 1
        for g in range(0, GQA):
            h = pid_kv * GQA + g
            q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            do = tl.load(DO + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            lse = tl.load(LSE + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
            delta = tl.load(DELTA + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            if band:
                if MAT:
                    bias = tl.load(
                        RL + offs_m[:, None].to(tl.int64) * sln + h * slh + tl.minimum(tl.maximum(dist, 0), REL - 1),
                        mask=valid & (dist < REL), other=0.0,
                    ).to(tl.float32)
                else:
                    r = tl.load(
                        R + offs_m[:, None].to(tl.int64) * srn + h * srh + offs_c[None, :],
                        mask=mask_m[:, None], other=0.0,
                    )
                    bias, _, _ = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                qk = qk + tl.where(dist < REL, bias, 0.0)
            p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dv += tl.dot(tl.trans(p.to(do.dtype)), do)
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
    tl.store(
        DK + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :],
        (dk * sm_scale).to(k.dtype),
        mask=mask_n[:, None],
    )
    tl.store(
        DV + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :],
        dv.to(v.dtype),
        mask=mask_n[:, None],
    )


_FA3 = None


def _fa3_iface():
    """Load cached SM90 FlashAttention-3 interface offline, or return None cleanly."""
    global _FA3
    if _FA3 is None:
        _FA3 = False
        try:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
            from kernels import get_kernel
            try:
                mod = get_kernel("kernels-community/flash-attn3", version=1)
            except Exception:
                if "HF_HOME" in os.environ:
                    raise
                for cand in ("/root/.cache/huggingface", "/tmp/huggingface"):
                    if os.path.isdir(cand):
                        os.environ["HF_HOME"] = cand
                        break
                mod = get_kernel("kernels-community/flash-attn3", version=1)
            iface = mod.flash_attn_interface
            if torch.cuda.is_available():
                dev = torch.device("cuda", torch.cuda.current_device())
                tq = torch.zeros((16, 4, 64), dtype=torch.bfloat16, device=dev)
                tk = torch.zeros((16, 2, 64), dtype=torch.bfloat16, device=dev)
                tv = torch.zeros((16, 2, 64), dtype=torch.bfloat16, device=dev)
                tcu = torch.tensor([0, 16], dtype=torch.int32, device=dev)
                to, tlse = iface._flash_attn_forward(
                    tq, tk, tv, None, None, None, None, tcu, tcu, None, None, None, 16, 16,
                    None, None, None, None, None, None, None, None, None, 64 ** -0.5,
                    causal=True, window_size_left=-1, window_size_right=0, attention_chunk=0, softcap=0.0,
                    num_splits=1, pack_gqa=None, sm_margin=0,
                )[:2]
                tdq, tdk, tdv = torch.empty_like(tq), torch.empty_like(tk), torch.empty_like(tv)
                iface._flash_attn_backward(
                    torch.zeros_like(to), tq, tk, tv, to, tlse, tcu, tcu, None, None, 16, 16,
                    tdq, tdk, tdv, 64 ** -0.5, True, -1, 0, 0.0, False, 0,
                )
            _FA3 = iface
        except Exception:
            _FA3 = False
    return _FA3 or None


def _far_index_from_cu(cu_seqlens: torch.Tensor, rel_ext: int):
    """Shifted far-field token indices: `q[idx_k + rel_ext]` attends causally to `k/v[idx_k]` (`lags >= rel_ext`)."""
    s = cu_seqlens[:-1].long()
    e = cu_seqlens[1:].long()
    lens = (e - s - rel_ext).clamp(min=0)
    keep = lens > 0
    if not bool(keep.any().item()):
        return None
    s = s[keep]
    lens = lens[keep]
    cu_f = F.pad(torch.cumsum(lens, 0), (1, 0)).to(torch.int32).contiguous()
    tot = int(cu_f[-1].item())
    mx = int(lens.max().item())
    pos = torch.arange(tot, device=cu_seqlens.device) - torch.repeat_interleave(
        cu_f[:-1].long(), lens, output_size=tot
    )
    idx_k = pos + torch.repeat_interleave(s, lens, output_size=tot)
    return idx_k + rel_ext, idx_k, cu_f, mx


def _far_index(doc_start: torch.Tensor, doc_end: torch.Tensor, rel_ext: int):
    cu = torch.unique(torch.cat([doc_start, doc_end]))
    return _far_index_from_cu(cu, rel_ext)


def _far_fwd_torch(qf, kf, vf, cu_f, mx, win_left):
    """Exact FP32 dense reference for the far part (CPU / TRITON_INTERPRET unit tests only)."""
    T, H, HD = qf.shape
    rep = H // kf.shape[1]
    out = torch.zeros(T, H, HD, dtype=torch.float32, device=qf.device)
    lse = torch.full((H, T), float("-inf"), dtype=torch.float32, device=qf.device)
    for a, b in zip(cu_f[:-1].tolist(), cu_f[1:].tolist()):
        qs = qf[a:b].float()
        ks = kf[a:b].float().repeat_interleave(rep, 1)
        vs = vf[a:b].float().repeat_interleave(rep, 1)
        sc = torch.einsum("qhd,khd->hqk", qs, ks) * (HD ** -0.5)
        lag = torch.arange(b - a, device=qf.device)[:, None] - torch.arange(b - a, device=qf.device)[None, :]
        bad = (lag < 0) | ((lag > win_left) if win_left >= 0 else torch.zeros_like(lag, dtype=torch.bool))
        sc = sc.masked_fill(bad, float("-inf"))
        lse[:, a:b] = torch.logsumexp(sc, -1)
        out[a:b] = torch.einsum("hqk,khd->qhd", torch.softmax(sc, -1), vs)
    return out.to(qf.dtype), lse, None, None


def _far_bwd_torch(do_f, qf, kf, vf, out_f, lse_f, cu_f, mx, win_left):
    """Exact FP32 dense backward for the far part (CPU / TRITON_INTERPRET unit tests only)."""
    T, H, HD = qf.shape
    KV = kf.shape[1]
    rep = H // KV
    dq = torch.zeros(T, H, HD, dtype=torch.float32, device=qf.device)
    dk = torch.zeros(T, KV, HD, dtype=torch.float32, device=qf.device)
    dv = torch.zeros(T, KV, HD, dtype=torch.float32, device=qf.device)
    scale = HD ** -0.5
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


def _select_far_backend(q: torch.Tensor, is_sliding: bool, window: int, rel_ext: int):
    """3-tier far-band backend selection (`('fa3', iface)` -> `('fa2', None)` -> `(None, None)`)."""
    if not SplitBandInklingAttn.SPLIT_FAR or not (not is_sliding or window > rel_ext):
        return None, None
    mode = SplitBandInklingAttn.FAR_BACKEND
    if mode == "torch":
        return "torch", None
    if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
        if q.shape[-1] in (64, 96, 128, 192, 256):
            fa3 = _fa3_iface()
            if fa3 is not None:
                return "fa3", fa3
        if (not is_sliding) and hasattr(torch.ops.aten, "_flash_attention_forward"):
            return "fa2", None
    return None, None


def _far_fwd(qf, kf, vf, cu_f, mx: int, win_left: int, backend: str, fa_iface):
    sm_scale = qf.shape[-1] ** -0.5
    if backend == "fa3":
        o, lse = fa_iface._flash_attn_forward(
            qf, kf, vf, None, None, None, None, cu_f, cu_f, None, None, None, mx, mx,
            None, None, None, None, None, None, None, None, None, sm_scale,
            causal=True, window_size_left=win_left, window_size_right=0, attention_chunk=0, softcap=0.0,
            num_splits=1, pack_gqa=None, sm_margin=0,
        )[:2]
        return o, lse, None, None
    if backend == "fa2":
        o, lse, rng_state, unused, _ = torch.ops.aten._flash_attention_forward(
            qf, kf, vf, cu_f, cu_f, mx, mx, 0.0, True, False, scale=sm_scale
        )
        return o, lse, rng_state, unused
    return _far_fwd_torch(qf, kf, vf, cu_f, mx, win_left)


def _far_bwd(do_f, qf, kf, vf, out_f, lse_f, cu_f, mx: int, win_left: int, backend: str, fa_iface, rng_state, unused):
    sm_scale = qf.shape[-1] ** -0.5
    if backend == "fa3":
        dq, dk, dv = torch.empty_like(qf), torch.empty_like(kf), torch.empty_like(vf)
        fa_iface._flash_attn_backward(
            do_f, qf, kf, vf, out_f, lse_f, cu_f, cu_f, None, None, mx, mx,
            dq, dk, dv, sm_scale, True, win_left, 0, 0.0, False, 0,
        )
        return dq, dk, dv
    if backend == "fa2":
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            do_f, qf, kf, vf, out_f, lse_f,
            cu_f, cu_f, mx, mx, 0.0, True, rng_state, unused, scale=sm_scale,
        )
        return dq, dk, dv
    return _far_bwd_torch(do_f, qf, kf, vf, out_f, lse_f, cu_f, mx, win_left)


def _compute_bounds_raw(doc_start: torch.Tensor, doc_end: torch.Tensor, N: int, is_sliding: bool, window: int, BM: int, BN: int):
    nb_m, nb_n = triton.cdiv(N, BM), triton.cdiv(N, BN)
    idx = torch.arange(N, device=doc_start.device, dtype=torch.int64)
    lo_tok = doc_start.long()
    if is_sliding:
        lo_tok = torch.maximum(lo_tok, idx - (window - 1))
    lo_tok = F.pad(lo_tok, (0, nb_m * BM - N), value=N)
    kv_lo = (lo_tok.view(nb_m, BM).amin(1) // BN * BN).to(torch.int32).contiguous()
    hi_tok = doc_end.long()
    if is_sliding:
        hi_tok = torch.minimum(hi_tok, idx + window)
    hi_tok = F.pad(hi_tok, (0, nb_n * BN - N), value=0)
    q_hi = hi_tok.view(nb_n, BN).amax(1).clamp(max=N).to(torch.int32).contiguous()
    return kv_lo, q_hi


def _get_doc_pack(doc_start: torch.Tensor, doc_end: torch.Tensor, N: int, is_sliding: bool, window: int, rel_ext: int, use_split: bool):
    """Per-forward transient bounds cache attached strictly to local `doc_start` (`0` module-level state)."""
    pack = getattr(doc_start, "_sr48_pack", None)
    f_bm, f_bn, _, _ = SplitBandInklingAttn.FWD_TILE
    b_bm, b_bn, _, _ = SplitBandInklingAttn.BWD_TILE
    b_sliding = True if use_split else bool(is_sliding)
    b_win = int(rel_ext) if use_split else int(window)
    key = (int(N), b_sliding, b_win, bool(use_split), int(rel_ext))
    if isinstance(pack, dict) and key in pack:
        return pack[key]
    kv_lo_fwd, _ = _compute_bounds_raw(doc_start, doc_end, N, b_sliding, b_win, f_bm, f_bn)
    kv_lo_bwd, q_hi_bwd = _compute_bounds_raw(doc_start, doc_end, N, b_sliding, b_win, b_bm, b_bn)
    far = _far_index(doc_start, doc_end, rel_ext) if use_split else None
    val = (kv_lo_fwd, kv_lo_bwd, q_hi_bwd, far)
    if isinstance(pack, dict):
        pack[key] = val
    return val


def _rel_logits(r: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    return F.linear(r, P.to(r.dtype)).contiguous()


class SplitBandInklingAttn(torch.autograd.Function):
    FWD_TILE = (64, 64, 8, 2)
    BWD_TILE = (32, 64, 8, 2)
    N_SLOTS = 64
    SPLIT_FAR = True
    FAR_BACKEND = "auto"
    BIAS_MODE = "hyb"

    @staticmethod
    def forward(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int, rel_ext: int):
        N, H, HD = q.shape
        if N == 0:
            ctx.empty = (rel_states.shape, rel_states.dtype, rel_proj_w.shape, rel_proj_w.dtype, sinks.shape, sinks.dtype)
            return q.new_empty((0, H, HD))
        ctx.empty = None

        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P = rel_proj_w.float().contiguous()
        sinks_f = sinks.float().contiguous()
        KV, DR = k.shape[1], r.shape[-1]
        A = SplitBandInklingAttn
        BM, BN, NW, NST = A.FWD_TILE
        mat = A.BIAS_MODE == "mat"

        backend, fa_iface = _select_far_backend(q, is_sliding, window, rel_ext)
        use_split = backend is not None
        b_sliding = True if use_split else bool(is_sliding)
        b_window = int(rel_ext) if use_split else int(window)
        kv_lo_fwd, kv_lo_bwd, q_hi_bwd, far = _get_doc_pack(
            doc_start, doc_end, N, is_sliding, window, rel_ext, use_split
        )

        out = torch.empty_like(q)
        lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
        rl = _rel_logits(r, P) if mat else r
        _fwd_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, sinks_f, doc_start, kv_lo_fwd, out, lse, rl,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
            rl.stride(0), rl.stride(1), N, HD ** -0.5,
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=b_window, IS_SLIDING=b_sliding,
            BM=BM, BN=BN, LAGW=triton.next_power_of_2(BM + BN), MAT=mat, num_warps=NW, num_stages=NST,
        )

        saved_far = ()
        if far is not None:
            idx_q, idx_k, cu_f, mx = far
            win_left = -1 if not is_sliding else window - rel_ext - 1
            o_f, lse_f, rng_state, unused = _far_fwd(
                q.index_select(0, idx_q).contiguous(),
                k.index_select(0, idx_k).contiguous(),
                v.index_select(0, idx_k).contiguous(),
                cu_f, mx, win_left, backend, fa_iface,
            )
            lse_b = lse.index_select(0, idx_q)
            lse_f_t = lse_f.t()
            lse_t = torch.logaddexp(lse_b, lse_f_t)
            o_m = (
                out.index_select(0, idx_q).float() * torch.exp(lse_b - lse_t)[..., None]
                + o_f.float() * torch.exp(lse_f_t - lse_t)[..., None]
            )
            out.index_copy_(0, idx_q, o_m.to(q.dtype))
            lse.index_copy_(0, idx_q, lse_t)
            if rng_state is None:
                rng_state = torch.empty((0,), dtype=torch.uint8, device=q.device)
                unused = torch.empty((0,), dtype=torch.uint8, device=q.device)
            saved_far = (idx_q, idx_k, cu_f, rng_state, unused)
            ctx.far = (mx, win_left, backend, fa_iface)
        else:
            ctx.far = None

        ctx.save_for_backward(q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd, *saved_far)
        ctx.cfg = (b_sliding, b_window, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype)
        ctx.tile = A.BWD_TILE
        ctx.bias_mode = A.BIAS_MODE
        return out

    @staticmethod
    def backward(ctx, dout):
        if ctx.empty is not None:
            r_sh, r_dt, p_sh, p_dt, s_sh, s_dt = ctx.empty
            dev = dout.device
            return (
                dout.new_empty(dout.shape),
                dout.new_empty((0, dout.shape[1], dout.shape[2])),
                dout.new_empty((0, dout.shape[1], dout.shape[2])),
                torch.empty(r_sh, dtype=r_dt, device=dev),
                torch.empty(p_sh, dtype=p_dt, device=dev),
                torch.empty(s_sh, dtype=s_dt, device=dev),
                None, None, None, None, None,
            )

        q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo, q_hi, *saved_far = ctx.saved_tensors
        is_sliding, window, rel_ext, r_dtype, p_dtype, s_dtype = ctx.cfg
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        BM, BN, NW, NST = ctx.tile
        NS = SplitBandInklingAttn.N_SLOTS
        LAGW = triton.next_power_of_2(BM + BN)

        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = -torch.exp(sinks_f - lse) * delta
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        dr = torch.empty_like(r)
        mat = ctx.bias_mode == "mat"
        dense = mat or (ctx.bias_mode == "hyb")
        if mat:
            rl = _rel_logits(r, P)
            drl = torch.zeros_like(rl)
            dps = dr
        elif dense:
            rl = drl = torch.zeros((N, H, rel_ext), dtype=r.dtype, device=q.device)
            dps = dr
        else:
            rl = drl = r
            dps = torch.zeros((NS, rel_ext, DR), dtype=torch.float32, device=q.device)

        common = dict(
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
            BM=BM, BN=BN, LAGW=LAGW, MAT=mat, num_warps=NW, num_stages=NST,
        )
        _bwd_dq_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, do, lse, delta, doc_start, kv_lo, dq, dr, dps, rl, drl,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            rl.stride(0), rl.stride(1), N, HD ** -0.5, NS, DENSE_DRL=(dense and not mat), **common,
        )
        rl_dkv = r if (dense and not mat) else rl
        _bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
            q, k, v, r, P, do, lse, delta, doc_end, q_hi, dk, dv, rl_dkv,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            rl_dkv.stride(0), rl_dkv.stride(1), N, HD ** -0.5, **common,
        )
        if dense:
            del rl
            dr = torch.matmul(drl, P.to(drl.dtype))
            dP = torch.matmul(drl.reshape(-1, rel_ext).t(), r.reshape(-1, DR)).float().to(p_dtype)
        else:
            dP = dps.sum(0).to(p_dtype)

        if ctx.far is not None:
            idx_q, idx_k, cu_f, rng_state, unused = saved_far
            mx, win_left, backend, fa_iface = ctx.far
            dq_f, dk_f, dv_f = _far_bwd(
                do.index_select(0, idx_q).contiguous(),
                q.index_select(0, idx_q).contiguous(),
                k.index_select(0, idx_k).contiguous(),
                v.index_select(0, idx_k).contiguous(),
                out.index_select(0, idx_q).contiguous(),
                lse.index_select(0, idx_q).t().contiguous(),
                cu_f, mx, win_left, backend, fa_iface, rng_state, unused,
            )
            dq = dq.float().index_add_(0, idx_q, dq_f.float()).to(q.dtype)
            dk = dk.float().index_add_(0, idx_k, dk_f.float()).to(k.dtype)
            dv = dv.float().index_add_(0, idx_k, dv_f.float()).to(v.dtype)

        return dq, dk, dv, dr.to(r_dtype), dP, dsinks.to(s_dtype), None, None, None, None, None


def inkling_split_band_attn(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext):
    if not torch.is_grad_enabled():
        N, H, HD = q.shape
        if N == 0:
            return q.new_empty((0, H, HD))
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P = rel_proj_w.float().contiguous()
        sinks_f = sinks.float().contiguous()
        KV, DR = k.shape[1], r.shape[-1]
        A = SplitBandInklingAttn
        BM, BN, NW, NST = A.FWD_TILE
        mat = A.BIAS_MODE == "mat"
        backend, fa_iface = _select_far_backend(q, is_sliding, window, rel_ext)
        use_split = backend is not None
        b_sliding = True if use_split else bool(is_sliding)
        b_window = int(rel_ext) if use_split else int(window)
        pack = getattr(doc_start, "_sr48_pack", None)
        key = ("eval", int(N), b_sliding, b_window, bool(use_split), int(rel_ext))
        if isinstance(pack, dict) and key in pack:
            kv_lo_fwd, far = pack[key]
        else:
            kv_lo_fwd, _ = _compute_bounds_raw(doc_start, doc_end, N, b_sliding, b_win := b_window, BM, BN)
            far = _far_index(doc_start, doc_end, rel_ext) if use_split else None
            if isinstance(pack, dict):
                pack[key] = (kv_lo_fwd, far)
        out = torch.empty_like(q)
        lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
        rl = _rel_logits(r, P) if mat else r
        _fwd_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, sinks_f, doc_start, kv_lo_fwd, out, lse, rl,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
            rl.stride(0), rl.stride(1), N, HD ** -0.5,
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=b_window, IS_SLIDING=b_sliding,
            BM=BM, BN=BN, LAGW=triton.next_power_of_2(BM + BN), MAT=mat, num_warps=NW, num_stages=NST,
        )
        if far is not None:
            idx_q, idx_k, cu_f, mx = far
            win_left = -1 if not is_sliding else window - rel_ext - 1
            o_f, lse_f, _, _ = _far_fwd(
                q.index_select(0, idx_q).contiguous(),
                k.index_select(0, idx_k).contiguous(),
                v.index_select(0, idx_k).contiguous(),
                cu_f, mx, win_left, backend, fa_iface,
            )
            lse_b = lse.index_select(0, idx_q)
            lse_f_t = lse_f.t()
            lse_t = torch.logaddexp(lse_b, lse_f_t)
            o_m = (
                out.index_select(0, idx_q).float() * torch.exp(lse_b - lse_t)[..., None]
                + o_f.float() * torch.exp(lse_f_t - lse_t)[..., None]
            )
            out.index_copy_(0, idx_q, o_m.to(q.dtype))
        return out
    return SplitBandInklingAttn.apply(
        q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext
    )
