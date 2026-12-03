"""sr-72 group D: Inkling attention with the relative lag bias computed inside the kernel.

Drop-in for inkling_2_mini/model.py `_InklingTritonAttn.apply(q, k, v, rel_states, rel_proj_w, sinks, doc_start,
doc_end, is_sliding, window, rel_ext)`. The reference kernel materializes `rel_logits = rel_states @ rel_proj_w.T` as a
dense [N, H, rel_ext] tensor (bf16 forward, recomputed in backward, plus an fp32 [N, H, rel_ext] gradient). Here each
tile computes its bias from the [BM, d_rel] rel states and the [d_rel, BM+BN] slice of rel_proj covering the tile's
lags (one small tl.dot), then picks bias[m, n] = T[m, (m - m0) - (n - n0) + BN - 1] with tl.gather. Backward
recovers dT from ds with the inverse gather, accumulates d_rel_states in registers and d_rel_proj through a
slot-striped fp32 buffer (atomic adds into `n_slots` copies, summed at the end).

Loop bounds per block are precomputed on the host (also lets the kernels run under TRITON_INTERPRET=1).
"""
import os
import torch
import triton
import triton.language as tl


@triton.jit
def _tile_bias(r, P_ptr, m0, n0, REL: tl.constexpr, DR: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
               LAGW: tl.constexpr):
    # lag of (row mi, col ni) = m0 - n0 + mi - ni = base + (mi - ni + BN - 1)
    base = m0 - n0 - (BN - 1)
    lag = base + tl.arange(0, LAGW)
    pm = (lag >= 0) & (lag < REL)
    offs_c = tl.arange(0, DR)
    pseg = tl.load(P_ptr + lag[None, :] * DR + offs_c[:, None], mask=pm[None, :], other=0.0)   # [DR, LAGW]
    t = tl.dot(r, pseg.to(r.dtype))                                                            # [BM, LAGW] fp32
    idx = tl.arange(0, BM)[:, None] - tl.arange(0, BN)[None, :] + (BN - 1)                    # [BM, BN]
    return tl.gather(t, idx, axis=1), pseg, pm


@triton.jit
def _fwd_kernel(Q, K, V, R, P, SINK, DS, KVLO, OUT, LSE, RL,
                sqn, sqh, skn, skh, srn, srh, ssn, sln, slh, N, sm_scale,
                GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
                MAT: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    kvh = pid_h // GQA
    m0 = pid_m * BM
    offs_m = m0 + tl.arange(0, BM)
    offs_d = tl.arange(0, HD)
    mask_m = offs_m < N
    ds_m = tl.load(DS + offs_m, mask=mask_m, other=N)
    q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + tl.arange(0, DR)[None, :],
                mask=mask_m[:, None], other=0.0)
    m_i = tl.load(SINK + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0).to(tl.float32)
    l_i = tl.full([BM], 1.0, dtype=tl.float32)
    acc = tl.zeros([BM, HD], dtype=tl.float32)
    lo = tl.load(KVLO + pid_m)
    hi = tl.minimum(N, m0 + BM)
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
                bias = tl.load(RL + offs_m[:, None].to(tl.int64) * sln + pid_h * slh + tl.minimum(tl.maximum(dist, 0), REL - 1),
                               mask=valid & (dist < REL), other=0.0).to(tl.float32)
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
    tl.store(OUT + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], (acc / l_i[:, None]).to(q.dtype),
             mask=mask_m[:, None])
    tl.store(LSE + offs_m.to(tl.int64) * ssn + pid_h, m_i + tl.log(l_i), mask=mask_m)


@triton.jit
def _bwd_dq_kernel(Q, K, V, R, P, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS, RL, DRL,
                   sqn, sqh, skn, skh, srn, srh, ssn, sln, slh, N, sm_scale, n_slots,
                   GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                   IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
                   MAT: tl.constexpr, DENSE_DRL: tl.constexpr = False):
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
    # inverse gather: dT[mi, j] = ds[mi, mi + BN - 1 - j] when that column exists
    inv = tl.arange(0, BM)[:, None] + (BN - 1) - tl.arange(0, LAGW)[None, :]                 # [BM, LAGW]
    inv_ok = (inv >= 0) & (inv < BN)
    inv_c = tl.minimum(tl.maximum(inv, 0), BN - 1)
    slot = (pid_m * tl.num_programs(1) + pid_h) % n_slots
    lo = tl.load(KVLO + pid_m)
    hi = tl.minimum(N, m0 + BM)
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
        # one branch only: values bound in an `if` cannot be used in a later `if` (SSA dominance on real CUDA)
        if n0 + BN > m0 - REL + 1:
            if MAT:   # bias read from / its gradient written to dense [N, H, REL] tensors (each (row, lag) once)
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
                if DENSE_DRL:   # "hyb": in-tile bias, but d_rel_logits stored densely (no gather back, no atomics)
                    rl_off = offs_m[:, None].to(tl.int64) * sln + pid_h * slh + tl.minimum(tl.maximum(dist, 0), REL - 1)
                    tl.store(DRL + rl_off, ds.to(DRL.dtype.element_ty), mask=valid & (dist < REL))
                else:
                    dsb = tl.where(dist < REL, ds, 0.0)
                    dt = tl.where(inv_ok & pm[None, :], tl.gather(dsb, inv_c, axis=1), 0.0)            # [BM, LAGW]
                    dtc = dt.to(r.dtype)                                                             # bf16 like ds -> dq
                    dr += tl.dot(dtc, tl.trans(pseg.to(r.dtype)))                                    # [BM, DR]
                    dpseg = tl.dot(tl.trans(r), dtc)                                                 # [DR, LAGW] fp32
                    lag = m0 - n0 - (BN - 1) + tl.arange(0, LAGW)
                    tl.atomic_add(DPS + slot * (REL * DR) + lag[None, :] * DR + offs_c[:, None], dpseg, mask=pm[None, :])
        else:
            p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
            ds = p * (dp - delta[:, None])
            dq += tl.dot(ds.to(k.dtype), k)
    tl.store(DQ + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], (dq * sm_scale).to(q.dtype),
             mask=mask_m[:, None])
    if not DENSE_DRL:
        tl.store(DR_OUT + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + offs_c[None, :], dr.to(r.dtype),
                 mask=mask_m[:, None])


@triton.jit
def _bwd_dkv_kernel(Q, K, V, R, P, DO, LSE, DELTA, DE, QHI, DK, DV, RL,
                    sqn, sqh, skn, skh, srn, srh, ssn, sln, slh, N, sm_scale,
                    GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                    IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
                    MAT: tl.constexpr):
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
        for g in range(0, GQA):   # rolled: static unrolling spills on sm_90 (sr-59)
            h = pid_kv * GQA + g
            q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            do = tl.load(DO + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            lse = tl.load(LSE + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
            delta = tl.load(DELTA + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            if band:
                if MAT:
                    bias = tl.load(RL + offs_m[:, None].to(tl.int64) * sln + h * slh + tl.minimum(tl.maximum(dist, 0), REL - 1),
                                   mask=valid & (dist < REL), other=0.0).to(tl.float32)
                else:
                    r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + h * srh + offs_c[None, :], mask=mask_m[:, None],
                                other=0.0)
                    bias, _, _ = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                qk = qk + tl.where(dist < REL, bias, 0.0)
            p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dv += tl.dot(tl.trans(p.to(do.dtype)), do)
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
    tl.store(DK + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], (dk * sm_scale).to(k.dtype),
             mask=mask_n[:, None])
    tl.store(DV + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], dv.to(v.dtype), mask=mask_n[:, None])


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
            except Exception:  # noqa: BLE001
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
        except Exception:  # noqa: BLE001
            _FA3 = False
    return _FA3 or None


_FA3_FOURIER = {}


def _fa3_fourier_iface(hd_aug: int = 128):
    """Verify FA3 forward+backward at both `hd=64` (far) and `hd=hd_aug` with sliding window (mid)."""
    key = int(hd_aug)
    if key not in _FA3_FOURIER:
        iface = _fa3_iface()
        if iface is None or key not in (64, 96, 128, 192, 256):
            _FA3_FOURIER[key] = False
        else:
            try:
                dev = torch.device("cuda", torch.cuda.current_device())
                tq = torch.zeros((16, 4, key), dtype=torch.bfloat16, device=dev)
                tk = torch.zeros((16, 2, key), dtype=torch.bfloat16, device=dev)
                tv = torch.zeros((16, 2, key), dtype=torch.bfloat16, device=dev)
                tcu = torch.tensor([0, 16], dtype=torch.int32, device=dev)
                to, tlse = iface._flash_attn_forward(
                    tq, tk, tv, None, None, None, None, tcu, tcu, None, None, None, 16, 16,
                    None, None, None, None, None, None, None, None, None, 64 ** -0.5,
                    causal=True, window_size_left=7, window_size_right=0, attention_chunk=0, softcap=0.0,
                    num_splits=1, pack_gqa=None, sm_margin=0,
                )[:2]
                tdq, tdk, tdv = torch.empty_like(tq), torch.empty_like(tk), torch.empty_like(tv)
                iface._flash_attn_backward(
                    torch.zeros_like(to), tq, tk, tv, to, tlse, tcu, tcu, None, None, 16, 16,
                    tdq, tdk, tdv, 64 ** -0.5, True, 7, 0, 0.0, False, 0,
                )
                _FA3_FOURIER[key] = iface
            except Exception:  # noqa: BLE001
                _FA3_FOURIER[key] = False
    return _FA3_FOURIER[key] or None


def split_far_available() -> bool:
    return bool(InklingAttnFused.SPLIT_FAR and torch.cuda.is_available() and (_fa3_iface() is not None))


def _far_index_from_cu(cu_seqlens, rel_ext: int):
    """Shifted far-field token indices: q[idx_k + rel_ext] attends causally to k/v[idx_k] (lags >= rel_ext)."""
    s = cu_seqlens[:-1].long()
    e = cu_seqlens[1:].long()
    lens = (e - s - rel_ext).clamp(min=0)
    keep = lens > 0
    if not bool(keep.any().item()):
        return None
    s = s[keep]
    lens = lens[keep]
    cu_f = torch.nn.functional.pad(torch.cumsum(lens, 0), (1, 0)).to(torch.int32).contiguous()
    tot = int(cu_f[-1].item())
    mx = int(lens.max().item())
    pos = torch.arange(tot, device=cu_seqlens.device) - torch.repeat_interleave(
        cu_f[:-1].long(), lens, output_size=tot
    )
    idx_k = pos + torch.repeat_interleave(s, lens, output_size=tot)
    return idx_k + rel_ext, idx_k, cu_f, mx


def _far_index(doc_start, doc_end, rel_ext: int):
    _ensure_bounds_owner(doc_start, doc_end)
    key = ("far_idx", int(rel_ext))
    if key not in _BOUNDS_CACHE:
        cu = _BOUNDS_CACHE.get("cu")
        if cu is None:
            cu = torch.unique(torch.cat([doc_start, doc_end]))
            _BOUNDS_CACHE["cu"] = cu
        _BOUNDS_CACHE[key] = _far_index_from_cu(cu, int(rel_ext))
    return _BOUNDS_CACHE[key]


def _far_fwd_torch(qf, kf, vf, cu_f, mx, win_left, scale: float | None = None):
    """Exact fp32 dense reference for the far/mid part (used ONLY when FAR_BACKEND=='torch' in CPU unit tests)."""
    T, H, HD = qf.shape
    sc_val = float(HD ** -0.5) if scale is None else float(scale)
    rep = H // kf.shape[1]
    out = torch.zeros(T, H, HD, dtype=torch.float32, device=qf.device)
    lse = torch.full((H, T), float("-inf"), dtype=torch.float32, device=qf.device)
    for a, b in zip(cu_f[:-1].tolist(), cu_f[1:].tolist()):
        qs = qf[a:b].float()
        ks, vs = kf[a:b].float().repeat_interleave(rep, 1), vf[a:b].float().repeat_interleave(rep, 1)
        sc = torch.einsum("qhd,khd->hqk", qs, ks) * sc_val
        lag = torch.arange(b - a, device=qf.device)[:, None] - torch.arange(b - a, device=qf.device)[None, :]
        bad = (lag < 0) | ((lag > win_left) if win_left >= 0 else torch.zeros_like(lag, dtype=torch.bool))
        sc = sc.masked_fill(bad, float("-inf"))
        lse[:, a:b] = torch.logsumexp(sc, -1)
        out[a:b] = torch.einsum("hqk,khd->qhd", torch.softmax(sc, -1), vs)
    return out.to(qf.dtype), lse


def _far_bwd_torch(do_f, qf, kf, vf, out_f, lse_f, cu_f, mx, win_left, scale: float | None = None):
    """Exact fp32 dense backward for the far/mid part (used ONLY when FAR_BACKEND=='torch' in CPU unit tests)."""
    T, H, HD = qf.shape
    KV = kf.shape[1]
    rep = H // KV
    dq = torch.zeros(T, H, HD, dtype=torch.float32, device=qf.device)
    dk = torch.zeros(T, KV, HD, dtype=torch.float32, device=qf.device)
    dv = torch.zeros(T, KV, HD, dtype=torch.float32, device=qf.device)
    sc_val = float(HD ** -0.5) if scale is None else float(scale)
    for a, b in zip(cu_f[:-1].tolist(), cu_f[1:].tolist()):
        qs, dos = qf[a:b].float(), do_f[a:b].float()
        ks, vs = kf[a:b].float().repeat_interleave(rep, 1), vf[a:b].float().repeat_interleave(rep, 1)
        sc = torch.einsum("qhd,khd->hqk", qs, ks) * sc_val
        lag = torch.arange(b - a, device=qf.device)[:, None] - torch.arange(b - a, device=qf.device)[None, :]
        bad = (lag < 0) | ((lag > win_left) if win_left >= 0 else torch.zeros_like(lag, dtype=torch.bool))
        p = torch.exp(sc.masked_fill(bad, float("-inf")) - lse_f[:, a:b, None])
        delta = (dos * out_f[a:b].float()).sum(-1).transpose(0, 1)
        dp = torch.einsum("qhd,khd->hqk", dos, vs)
        ds = p * (dp - delta[..., None]) * sc_val
        dq[a:b] = torch.einsum("hqk,khd->qhd", ds, ks)
        dk[a:b] = torch.einsum("hqk,qhd->khd", ds, qs).view(b - a, KV, rep, HD).sum(2)
        dv[a:b] = torch.einsum("hqk,qhd->khd", p, dos).view(b - a, KV, rep, HD).sum(2)
    return dq, dk, dv


def _should_split_far(q, is_sliding: bool, window: int, rel_ext: int):
    """Return (use_split, fa_iface). On CUDA with FAR_BACKEND='auto', NEVER falls back to dense O(N^2) torch."""
    if not InklingAttnFused.SPLIT_FAR or not (not is_sliding or window > rel_ext):
        return False, None
    mode = InklingAttnFused.FAR_BACKEND
    if mode == "torch":
        return True, None
    ok = q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and q.shape[-1] in (64, 96, 128, 192, 256)
    fa = _fa3_iface() if ok else None
    if fa is not None:
        return True, fa
    if mode == "fa3":
        raise RuntimeError("FAR_BACKEND='fa3' but FA3 is unavailable for these inputs")
    return False, None


def _far_fwd(qf, kf, vf, cu_f, mx: int, win_left: int, fa, scale: float | None = None):
    sc_val = float(qf.shape[-1] ** -0.5) if scale is None else float(scale)
    if fa is None:
        return _far_fwd_torch(qf, kf, vf, cu_f, mx, win_left, scale=sc_val)
    o, lse = fa._flash_attn_forward(
        qf, kf, vf, None, None, None, None, cu_f, cu_f, None, None, None, mx, mx,
        None, None, None, None, None, None, None, None, None, sc_val,
        causal=True, window_size_left=win_left, window_size_right=0, attention_chunk=0, softcap=0.0,
        num_splits=1, pack_gqa=None, sm_margin=0,
    )[:2]
    return o, lse


def _far_bwd(do_f, qf, kf, vf, out_f, lse_f, cu_f, mx: int, win_left: int, fa, scale: float | None = None):
    sc_val = float(qf.shape[-1] ** -0.5) if scale is None else float(scale)
    if fa is None:
        return _far_bwd_torch(do_f, qf, kf, vf, out_f, lse_f, cu_f, mx, win_left, scale=sc_val)
    dq, dk, dv = torch.empty_like(qf), torch.empty_like(kf), torch.empty_like(vf)
    fa._flash_attn_backward(
        do_f, qf, kf, vf, out_f, lse_f, cu_f, cu_f, None, None, mx, mx,
        dq, dk, dv, sc_val, True, win_left, 0, 0.0, False, 0,
    )
    return dq, dk, dv


# Bounds cache (from sr-58 d5f9820d & sr-72 a3f0ccec): keyed by tensor identity and _version
_BOUNDS_CACHE = {}
_BOUNDS_OWNER = (None, None, -1, -1)


def _ensure_bounds_owner(doc_start, doc_end):
    global _BOUNDS_OWNER
    ver_s, ver_e = doc_start._version, doc_end._version
    if not (_BOUNDS_OWNER[0] is doc_start and _BOUNDS_OWNER[1] is doc_end
            and _BOUNDS_OWNER[2] == ver_s and _BOUNDS_OWNER[3] == ver_e):
        _BOUNDS_CACHE.clear()
        _BOUNDS_OWNER = (doc_start, doc_end, ver_s, ver_e)


def prime_step_cu(doc_start, doc_end, cu_seqlens):
    """Registers `cu_seqlens` in `_BOUNDS_CACHE` for the current `(doc_start, doc_end)` step (`O(1)`)."""
    _ensure_bounds_owner(doc_start, doc_end)
    if cu_seqlens is not None:
        _BOUNDS_CACHE["cu"] = cu_seqlens


def _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN):
    """kv_lo[q block] (first kv token, floored to BN) and q_hi[kv block] (one past the last query token)."""
    _ensure_bounds_owner(doc_start, doc_end)
    key = (int(N), bool(is_sliding), int(window), int(BM), int(BN))
    cached = _BOUNDS_CACHE.get(key)
    if cached is not None:
        return cached
    nb_m, nb_n = triton.cdiv(N, BM), triton.cdiv(N, BN)
    idx = torch.arange(N, device=doc_start.device, dtype=torch.int64)
    lo_tok = doc_start.long()
    if is_sliding:
        lo_tok = torch.maximum(lo_tok, idx - (window - 1))
    lo_tok = torch.nn.functional.pad(lo_tok, (0, nb_m * BM - N), value=N)
    kv_lo = (lo_tok.view(nb_m, BM).amin(1) // BN * BN).to(torch.int32).contiguous()
    hi_tok = doc_end.long()
    if is_sliding:
        hi_tok = torch.minimum(hi_tok, idx + window)
    hi_tok = torch.nn.functional.pad(hi_tok, (0, nb_n * BN - N), value=0)
    q_hi = hi_tok.view(nb_n, BN).amax(1).clamp(max=N).to(torch.int32).contiguous()
    _BOUNDS_CACHE[key] = (kv_lo, q_hi)
    return kv_lo, q_hi


def _rel_logits(r, P):
    """BIAS_MODE 'mat': dense [N, H, REL] bias in the input dtype."""
    return torch.nn.functional.linear(r, P.to(r.dtype)).contiguous()


def precompute_step_bounds(
    doc_start, doc_end, N: int, window: int, need_bwd: bool = True,
    rel_ext: int | None = None, cu_seqlens=None,
):
    """Precompute sliding & full bounds (plus shifted FA3 far_index when SPLIT_FAR is active) once per step."""
    f_bm, f_bn, _, _ = InklingAttnFused.FWD_TILE
    b_bm, b_bn, _, _ = InklingAttnFused.BWD_TILE
    rel_ext = int(window if rel_ext is None else rel_ext)
    sl_f_lo, _ = _block_bounds(doc_start, doc_end, N, True, window, f_bm, f_bn)
    if need_bwd:
        sl_b_lo, sl_b_hi = _block_bounds(doc_start, doc_end, N, True, window, b_bm, b_bn)
    else:
        sl_b_lo = sl_b_hi = None

    split_ready = InklingAttnFused.SPLIT_FAR and (
        InklingAttnFused.FAR_BACKEND == "torch" or (doc_start.is_cuda and _fa3_iface() is not None)
    )
    if split_ready:
        far_idx = (
            _far_index_from_cu(cu_seqlens, rel_ext)
            if cu_seqlens is not None
            else _far_index(doc_start, doc_end, rel_ext)
        )
        if rel_ext == window:
            fl_bounds = (sl_f_lo, sl_b_lo, sl_b_hi, far_idx, True)
        else:
            b_f_lo, _ = _block_bounds(doc_start, doc_end, N, True, rel_ext, f_bm, f_bn)
            if need_bwd:
                b_b_lo, b_b_hi = _block_bounds(doc_start, doc_end, N, True, rel_ext, b_bm, b_bn)
            else:
                b_b_lo = b_b_hi = None
            fl_bounds = (b_f_lo, b_b_lo, b_b_hi, far_idx, True)
    else:
        fl_f_lo, _ = _block_bounds(doc_start, doc_end, N, False, window, f_bm, f_bn)
        if need_bwd:
            fl_b_lo, fl_b_hi = _block_bounds(doc_start, doc_end, N, False, window, b_bm, b_bn)
        else:
            fl_b_lo = fl_b_hi = None
        fl_bounds = (fl_f_lo, fl_b_lo, fl_b_hi, None, False)
    return (sl_f_lo, sl_b_lo, sl_b_hi), fl_bounds


def _band_fwd(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding: bool, window: int, rel_ext: int, tile, mat: bool):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW, NST = tile
    kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
    rl = _rel_logits(r, P) if mat else r
    _fwd_kernel[(triton.cdiv(N, BM), H)](
        q, k, v, r, P, sinks_f, doc_start, kv_lo, out, lse, rl,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        rl.stride(0), rl.stride(1), N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
        LAGW=triton.next_power_of_2(BM + BN), MAT=mat, num_warps=NW, num_stages=NST,
    )
    return out, lse


def _band_bwd(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding: bool, window: int, rel_ext: int, tile,
              bias_mode: str):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW, NST = tile
    kv_lo, q_hi = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    NS = InklingAttnFused.N_SLOTS
    LAGW = triton.next_power_of_2(BM + BN)
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    dr = torch.empty_like(r)
    mat = bias_mode == "mat"
    dense = mat or (bias_mode == "hyb")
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
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
        LAGW=LAGW, MAT=mat, num_warps=NW, num_stages=NST,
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
        dP = torch.matmul(drl.reshape(-1, rel_ext).t(), r.reshape(-1, DR)).float()
    else:
        dP = dps.sum(0)
    return dq, dk, dv, dr, dP


class InklingAttnFused(torch.autograd.Function):
    # (BM, BN, num_warps, num_stages). sm_90 spills: fwd 64x64 w8 none (sr-68); bwd 32x64 w8 <= 24 B with the
    # rolled GQA loop vs 616-728 B at 64x64 w8 (sr-59). sm90_compile.py prints these.
    FWD_TILE = (64, 64, 8, 2)
    BWD_TILE = (32, 64, 8, 2)
    N_SLOTS = 64
    # Exact far-field split for lags >= rel_ext (zero bias, no sink) via FA3 WGMMA (sr-72@a97ef453).
    # In FAR_BACKEND="auto", activates ONLY when FA3 is available on CUDA bf16/fp16; otherwise runs the
    # full Triton kernel cleanly (never falls back to dense O(N^2) torch on CUDA).
    SPLIT_FAR = True
    FAR_BACKEND = "auto"
    # Band bias mode (sr-72@a3f0ccec): "hyb" computes bias in-tile during fwd/dkv and writes d_rel_logits densely
    # during dq (eliminating inverse tl.gather and 64-slot FP32 atomics), then uses two cuBLAS GEMMs for dr & dP.
    BIAS_MODE = "hyb"

    @staticmethod
    def forward(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int,
                rel_ext: int, bounds=None):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P = rel_proj_w.float().contiguous()                     # [REL, DR]
        sinks_f = sinks.float().contiguous()
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        A = InklingAttnFused
        BM, BN, NW, NST = A.FWD_TILE
        mat = A.BIAS_MODE == "mat"

        use_split, fa = _should_split_far(q, is_sliding, window, rel_ext)
        if use_split:
            b_sliding, b_window = True, rel_ext
            if bounds is not None and len(bounds) >= 5 and bounds[4] is True and bounds[0] is not None:
                kv_lo = bounds[0]
                bwd_bounds = (bounds[1], bounds[2])
                far = bounds[3]
            else:
                kv_lo, _ = _block_bounds(doc_start, doc_end, N, True, rel_ext, BM, BN)
                bwd_bounds = None
                far = _far_index(doc_start, doc_end, rel_ext)
        else:
            b_sliding, b_window = is_sliding, window
            if bounds is not None and bounds[0] is not None and (len(bounds) < 5 or bounds[4] is False):
                kv_lo = bounds[0]
                bwd_bounds = (bounds[1], bounds[2])
            else:
                kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
                bwd_bounds = None
            far = None

        out = torch.empty_like(q)
        lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
        rl = _rel_logits(r, P) if mat else r
        _fwd_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, sinks_f, doc_start, kv_lo, out, lse, rl,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
            rl.stride(0), rl.stride(1), N, HD ** -0.5,
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=b_window, IS_SLIDING=b_sliding, BM=BM, BN=BN,
            LAGW=triton.next_power_of_2(BM + BN), MAT=mat, num_warps=NW, num_stages=NST)

        saved_far = ()
        if far is not None:
            idx_q, idx_k, cu_f, mx = far
            win_left = -1 if not is_sliding else window - rel_ext - 1
            o_f, lse_f = _far_fwd(
                q[idx_q].contiguous(), k[idx_k].contiguous(), v[idx_k].contiguous(),
                cu_f, mx, win_left, fa,
            )
            lse_b = lse[idx_q]
            lse_f_t = lse_f.t()
            lse_t = torch.logaddexp(lse_b, lse_f_t)
            o_m = (
                out[idx_q].float() * torch.exp(lse_b - lse_t)[..., None]
                + o_f.float() * torch.exp(lse_f_t - lse_t)[..., None]
            )
            out[idx_q] = o_m.to(q.dtype)
            lse[idx_q] = lse_t
            saved_far = (idx_q, idx_k, cu_f)
            ctx.far = (mx, win_left, fa)
        else:
            ctx.far = None

        ctx.save_for_backward(q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, *saved_far)
        ctx.cfg = (b_sliding, b_window, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype, bwd_bounds)
        ctx.tile = A.BWD_TILE
        ctx.bias_mode = A.BIAS_MODE
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, *saved_far = ctx.saved_tensors
        is_sliding, window, rel_ext, r_dtype, p_dtype, s_dtype, bwd_bounds = ctx.cfg
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        BM, BN, NW, NST = ctx.tile
        if bwd_bounds is not None and bwd_bounds[0] is not None and bwd_bounds[1] is not None:
            kv_lo, q_hi = bwd_bounds
        else:
            kv_lo, q_hi = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
        NS = InklingAttnFused.N_SLOTS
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
        common = dict(GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
                      LAGW=LAGW, MAT=mat, num_warps=NW, num_stages=NST)
        _bwd_dq_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, do, lse, delta, doc_start, kv_lo, dq, dr, dps, rl, drl,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            rl.stride(0), rl.stride(1), N, HD ** -0.5, NS, DENSE_DRL=(dense and not mat), **common)
        rl_dkv = r if (dense and not mat) else rl
        _bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
            q, k, v, r, P, do, lse, delta, doc_end, q_hi, dk, dv, rl_dkv,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            rl_dkv.stride(0), rl_dkv.stride(1), N, HD ** -0.5, **common)
        if dense:
            del rl
            dr = torch.matmul(drl, P.to(drl.dtype))
            dP = torch.matmul(drl.reshape(-1, rel_ext).t(), r.reshape(-1, DR)).float().to(p_dtype)
        else:
            dP = dps.sum(0).to(p_dtype)
        if ctx.far is not None:
            idx_q, idx_k, cu_f = saved_far
            mx, win_left, fa = ctx.far
            dq_f, dk_f, dv_f = _far_bwd(
                do[idx_q].contiguous(), q[idx_q].contiguous(), k[idx_k].contiguous(), v[idx_k].contiguous(),
                out[idx_q].contiguous(), lse[idx_q].t().contiguous(), cu_f, mx, win_left, fa,
            )
            dq = dq.float().index_add_(0, idx_q, dq_f.float()).to(q.dtype)
            dk = dk.float().index_add_(0, idx_k, dk_f.float()).to(k.dtype)
            dv = dv.float().index_add_(0, idx_k, dv_f.float()).to(v.dtype)
        return dq, dk, dv, dr.to(r_dtype), dP, dsinks.to(s_dtype), None, None, None, None, None, None


def inkling_attn_fused(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext,
                       bounds=None):
    if not torch.is_grad_enabled():
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P = rel_proj_w.float().contiguous()
        sinks_f = sinks.float().contiguous()
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        BM, BN, NW, NST = InklingAttnFused.FWD_TILE
        mat = InklingAttnFused.BIAS_MODE == "mat"
        use_split, fa = _should_split_far(q, is_sliding, window, rel_ext)
        if use_split:
            b_sliding, b_window = True, rel_ext
            if bounds is not None and len(bounds) >= 5 and bounds[4] is True and bounds[0] is not None:
                kv_lo = bounds[0]
                far = bounds[3]
            else:
                kv_lo, _ = _block_bounds(doc_start, doc_end, N, True, rel_ext, BM, BN)
                far = _far_index(doc_start, doc_end, rel_ext)
        else:
            b_sliding, b_window = is_sliding, window
            if bounds is not None and bounds[0] is not None and (len(bounds) < 5 or bounds[4] is False):
                kv_lo = bounds[0]
            else:
                kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
            far = None
        out = torch.empty_like(q)
        lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
        rl = _rel_logits(r, P) if mat else r
        _fwd_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, sinks_f, doc_start, kv_lo, out, lse, rl,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
            rl.stride(0), rl.stride(1), N, HD ** -0.5,
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=b_window, IS_SLIDING=b_sliding, BM=BM, BN=BN,
            LAGW=triton.next_power_of_2(BM + BN), MAT=mat, num_warps=NW, num_stages=NST)
        if far is not None:
            idx_q, idx_k, cu_f, mx = far
            win_left = -1 if not is_sliding else window - rel_ext - 1
            o_f, lse_f = _far_fwd(
                q[idx_q].contiguous(), k[idx_k].contiguous(), v[idx_k].contiguous(),
                cu_f, mx, win_left, fa,
            )
            lse_b = lse[idx_q]
            lse_f_t = lse_f.t()
            lse_t = torch.logaddexp(lse_b, lse_f_t)
            o_m = (
                out[idx_q].float() * torch.exp(lse_b - lse_t)[..., None]
                + o_f.float() * torch.exp(lse_f_t - lse_t)[..., None]
            )
            out[idx_q] = o_m.to(q.dtype)
        return out
    return InklingAttnFused.apply(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window,
                                  rel_ext, bounds)
