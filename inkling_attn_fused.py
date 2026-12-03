"""Fused Inkling 2 Mini Triton attention with tile-computed relative-lag bias + FA3 split far-field (sr-72@a97ef453).

Drop-in for `Inkling2Mini` `_InklingTritonAttn.apply(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end,
is_sliding, window, rel_ext)`.
  1. Computes relative-lag bias inside each Triton tile (`BIAS_MODE="tile"`), eliminating dense `[N, H, REL]` materialization.
  2. `SPLIT_FAR=True` (default when Hopper FA3 is available): splits full-32K attention (`not is_sliding` or `window > rel_ext`)
     into near band (`lags < rel_ext`, Triton `rel_bias` + sinks) + far field (`lags >= rel_ext`, SM90 FA3 varlen causal),
     merged via exact `logaddexp` in forward and `index_add_` in backward.
  3. Weakref-keyed per-step `_block_bounds_cached` and `_far_index_cached` hoist host index computation to 1x/step.
  4. Keeps `FWD_TILE = (64, 64, 8, 2)` and `BWD_TILE = (32, 64, 8, 2)` (`BM=64` bwd fails H100 `TritonGPUPipeline`).
  5. Guarded `patch(M)` wrapper falls back to `M._OrigInklingTritonAttn` on any unexpected runtime error.
"""
import os
import weakref
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


_BOUNDS_DS_REF = None
_BOUNDS_DE_REF = None
_BOUNDS_CACHE: dict = {}

_FAR_DS_REF = None
_FAR_DE_REF = None
_FAR_CACHE: dict = {}


def _block_bounds_cached(doc_start, doc_end, N: int, is_sliding: bool, window: int, BM: int, BN: int):
    """Computes `(kv_lo, q_hi)` once per `(doc_start, doc_end, is_sliding, window, BM, BN)` within a step."""
    global _BOUNDS_DS_REF, _BOUNDS_DE_REF
    ds_live = _BOUNDS_DS_REF() if _BOUNDS_DS_REF is not None else None
    de_live = _BOUNDS_DE_REF() if _BOUNDS_DE_REF is not None else None
    if ds_live is not doc_start or de_live is not doc_end:
        _BOUNDS_CACHE.clear()
        try:
            _BOUNDS_DS_REF = weakref.ref(doc_start)
            _BOUNDS_DE_REF = weakref.ref(doc_end)
        except TypeError:
            _BOUNDS_DS_REF = None
            _BOUNDS_DE_REF = None
    key = (int(N), bool(is_sliding), int(window), int(BM), int(BN))
    hit = _BOUNDS_CACHE.get(key)
    if hit is not None:
        return hit
    nb_m = (N + BM - 1) // BM
    nb_n = (N + BN - 1) // BN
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
    res = (kv_lo, q_hi)
    if _BOUNDS_DS_REF is not None and _BOUNDS_DE_REF is not None:
        _BOUNDS_CACHE[key] = res
    return res


def _far_index(doc_start, doc_end, rel_ext: int):
    """Token indices of the shifted far-field problem: q rows `idx_k + rel_ext` attend causally to k rows `idx_k`."""
    cu = torch.unique(torch.cat([doc_start, doc_end]))
    s, e = cu[:-1].long(), cu[1:].long()
    lens = (e - s - rel_ext).clamp(min=0)
    keep = lens > 0
    if not bool(keep.any()):
        return None
    s, lens = s[keep], lens[keep]
    cu_f = torch.nn.functional.pad(torch.cumsum(lens, 0), (1, 0)).to(torch.int32)
    tot = int(cu_f[-1].item())
    mx = int(lens.max().item())
    pos = torch.arange(tot, device=doc_start.device) - torch.repeat_interleave(cu_f[:-1].long(), lens, output_size=tot)
    idx_k = pos + torch.repeat_interleave(s, lens, output_size=tot)
    return idx_k + rel_ext, idx_k, cu_f, mx


def _far_index_cached(doc_start, doc_end, rel_ext: int):
    """Computes `_far_index` once per `(doc_start, doc_end, rel_ext)` within a step."""
    global _FAR_DS_REF, _FAR_DE_REF
    ds_live = _FAR_DS_REF() if _FAR_DS_REF is not None else None
    de_live = _FAR_DE_REF() if _FAR_DE_REF is not None else None
    if ds_live is not doc_start or de_live is not doc_end:
        _FAR_CACHE.clear()
        try:
            _FAR_DS_REF = weakref.ref(doc_start)
            _FAR_DE_REF = weakref.ref(doc_end)
        except TypeError:
            _FAR_DS_REF = None
            _FAR_DE_REF = None
    key = int(rel_ext)
    if key in _FAR_CACHE:
        return _FAR_CACHE[key]
    res = _far_index(doc_start, doc_end, rel_ext)
    if _FAR_DS_REF is not None and _FAR_DE_REF is not None:
        _FAR_CACHE[key] = res
    return res


_FA3 = None


def _fa3_iface():
    global _FA3
    if _FA3 is None:
        _FA3 = False
        try:
            if not torch.cuda.is_available():
                return None
            major, _ = torch.cuda.get_device_capability()
            if major != 9:
                return None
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
            _FA3 = mod.flash_attn_interface
        except Exception:
            _FA3 = False
    return _FA3 or None


def _far_fwd_torch(qf, kf, vf, cu_f, mx, win_left, scale=None):
    """Exact reference of the far part (fp32, dense per doc): out [T, H, HD], lse [H, T]."""
    T, H, HD = qf.shape
    scale = (HD ** -0.5) if scale is None else float(scale)
    rep = H // kf.shape[1]
    out = torch.zeros(T, H, HD, dtype=torch.float32, device=qf.device)
    lse = torch.full((H, T), float("-inf"), dtype=torch.float32, device=qf.device)
    for a, b in zip(cu_f[:-1].tolist(), cu_f[1:].tolist()):
        qs = qf[a:b].float()
        ks, vs = kf[a:b].float().repeat_interleave(rep, 1), vf[a:b].float().repeat_interleave(rep, 1)
        sc = torch.einsum("qhd,khd->hqk", qs, ks) * scale
        lag = torch.arange(b - a, device=qf.device)[:, None] - torch.arange(b - a, device=qf.device)[None, :]
        bad = (lag < 0) | ((lag > win_left) if win_left >= 0 else torch.zeros_like(lag, dtype=torch.bool))
        sc = sc.masked_fill(bad, float("-inf"))
        lse[:, a:b] = torch.logsumexp(sc, -1)
        out[a:b] = torch.einsum("hqk,khd->qhd", torch.softmax(sc, -1), vs)
    return out.to(qf.dtype), lse


def _far_bwd_torch(do_f, qf, kf, vf, out_f, lse_f, cu_f, mx, win_left, scale=None):
    T, H, HD = qf.shape
    KV = kf.shape[1]
    rep = H // KV
    dq = torch.zeros(T, H, HD, dtype=torch.float32, device=qf.device)
    dk = torch.zeros(T, KV, HD, dtype=torch.float32, device=qf.device)
    dv = torch.zeros(T, KV, HD, dtype=torch.float32, device=qf.device)
    scale = (HD ** -0.5) if scale is None else float(scale)
    for a, b in zip(cu_f[:-1].tolist(), cu_f[1:].tolist()):
        qs, dos = qf[a:b].float(), do_f[a:b].float()
        ks, vs = kf[a:b].float().repeat_interleave(rep, 1), vf[a:b].float().repeat_interleave(rep, 1)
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


def _far_backend(qf):
    if InklingAttnFused.FAR_BACKEND == "torch":
        return None
    ok = qf.is_cuda and qf.dtype in (torch.bfloat16, torch.float16) and qf.shape[-1] in (64, 96, 128, 192, 256)
    fa = _fa3_iface() if ok else None
    if fa is None and InklingAttnFused.FAR_BACKEND == "fa3":
        raise RuntimeError("FAR_BACKEND='fa3' but FA3 is unavailable for these inputs")
    return fa


def _far_fwd(qf, kf, vf, cu_f, mx, win_left, scale=None):
    scale = (qf.shape[-1] ** -0.5) if scale is None else float(scale)
    fa = _far_backend(qf)
    if fa is None:
        return _far_fwd_torch(qf, kf, vf, cu_f, mx, win_left, scale)
    o, lse = fa._flash_attn_forward(
        qf, kf, vf, None, None, None, None, cu_f, cu_f, None, None, None, mx, mx,
        None, None, None, None, None, None, None, None, None, scale,
        causal=True, window_size_left=win_left, window_size_right=0, attention_chunk=0, softcap=0.0,
        num_splits=1, pack_gqa=None, sm_margin=0)[:2]
    return o, lse


def _far_bwd(do_f, qf, kf, vf, out_f, lse_f, cu_f, mx, win_left, scale=None):
    scale = (qf.shape[-1] ** -0.5) if scale is None else float(scale)
    fa = _far_backend(qf)
    if fa is None:
        return _far_bwd_torch(do_f, qf, kf, vf, out_f, lse_f, cu_f, mx, win_left, scale)
    dq, dk, dv = torch.empty_like(qf), torch.empty_like(kf), torch.empty_like(vf)
    fa._flash_attn_backward(
        do_f, qf, kf, vf, out_f, lse_f, cu_f, cu_f, None, None, mx, mx,
        dq, dk, dv, scale, True, win_left, 0, 0.0, False, 0,
    )
    return dq, dk, dv


if _HAS_TRITON:
    @triton.jit
    def _tile_bias(r, P_ptr, m0, n0, REL: tl.constexpr, DR: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                   LAGW: tl.constexpr):
        base = m0 - n0 - (BN - 1)
        lag = base + tl.arange(0, LAGW)
        pm = (lag >= 0) & (lag < REL)
        offs_c = tl.arange(0, DR)
        pseg = tl.load(P_ptr + lag[None, :] * DR + offs_c[:, None], mask=pm[None, :], other=0.0)
        t = tl.dot(r, pseg.to(r.dtype))
        idx = tl.arange(0, BM)[:, None] - tl.arange(0, BN)[None, :] + (BN - 1)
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
        tl.store(OUT + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], (acc / l_i[:, None]).to(q.dtype),
                 mask=mask_m[:, None])
        tl.store(LSE + offs_m.to(tl.int64) * ssn + pid_h, m_i + tl.log(l_i), mask=mask_m)

    @triton.jit
    def _bwd_dq_kernel(Q, K, V, R, P, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS, RL, DRL,
                       sqn, sqh, skn, skh, srn, srh, ssn, sln, slh, N, sm_scale, n_slots,
                       GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                       IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
                       MAT: tl.constexpr):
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
        tl.store(DQ + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], (dq * sm_scale).to(q.dtype),
                 mask=mask_m[:, None])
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
                        r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + h * srh + offs_c[None, :],
                                    mask=mask_m[:, None], other=0.0)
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


def _rel_logits(r, P):
    return torch.nn.functional.linear(r, P.to(r.dtype)).contiguous()


def _band_fwd(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, tile, mat):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW, NST = tile
    kv_lo, _ = _block_bounds_cached(doc_start, doc_end, N, is_sliding, window, BM, BN)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
    rl = _rel_logits(r, P) if mat else r
    _fwd_kernel[(triton.cdiv(N, BM), H)](
        q, k, v, r, P, sinks_f, doc_start, kv_lo, out, lse, rl,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        rl.stride(0), rl.stride(1), N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
        LAGW=triton.next_power_of_2(BM + BN), MAT=mat, num_warps=NW, num_stages=NST)
    return out, lse


def _band_bwd(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, tile, mat):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW, NST = tile
    kv_lo, q_hi = _block_bounds_cached(doc_start, doc_end, N, is_sliding, window, BM, BN)
    NS = InklingAttnFused.N_SLOTS
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    dr = torch.empty_like(r)
    if mat:
        rl = _rel_logits(r, P)
        drl = torch.zeros_like(rl)
        dps = dr
    else:
        rl = drl = r
        dps = torch.zeros((NS, rel_ext, DR), dtype=torch.float32, device=q.device)
    common = dict(GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
                  LAGW=triton.next_power_of_2(BM + BN), MAT=mat, num_warps=NW, num_stages=NST)
    _bwd_dq_kernel[(triton.cdiv(N, BM), H)](
        q, k, v, r, P, do, lse, delta, doc_start, kv_lo, dq, dr, dps, rl, drl,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        rl.stride(0), rl.stride(1), N, HD ** -0.5, NS, **common)
    _bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
        q, k, v, r, P, do, lse, delta, doc_end, q_hi, dk, dv, rl,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        rl.stride(0), rl.stride(1), N, HD ** -0.5, **common)
    if mat:
        del rl
        dr = torch.matmul(drl, P.to(drl.dtype))
        dP = torch.matmul(drl.reshape(-1, rel_ext).t(), r.reshape(-1, DR)).float()
        return dq, dk, dv, dr, dP
    return dq, dk, dv, dr, dps.sum(0)


class InklingAttnFused(torch.autograd.Function):
    FWD_TILE = (64, 64, 8, 2)
    BWD_TILE = (32, 64, 8, 2)
    N_SLOTS = 64
    SPLIT_FAR = True
    FAR_BACKEND = "auto"
    BIAS_MODE = "tile"

    @staticmethod
    def forward(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int,
                rel_ext: int):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P = rel_proj_w.float().contiguous()
        sinks_f = sinks.float().contiguous()
        A = InklingAttnFused
        far = None
        b_sliding, b_window = is_sliding, window
        want_split = A.SPLIT_FAR and (not is_sliding or window > rel_ext)
        if want_split:
            can_split = (A.FAR_BACKEND == "torch") or (_far_backend(q) is not None)
            if can_split:
                far = _far_index_cached(doc_start, doc_end, rel_ext)
                b_sliding, b_window = True, rel_ext
        mat = A.BIAS_MODE == "mat"
        out, lse = _band_fwd(q, k, v, r, P, sinks_f, doc_start, doc_end, b_sliding, b_window, rel_ext, A.FWD_TILE, mat)
        saved_far = ()
        if far is not None:
            idx_q, idx_k, cu_f, mx = far
            win_left = -1 if not is_sliding else window - rel_ext - 1
            o_f, lse_f = _far_fwd(q[idx_q], k[idx_k], v[idx_k], cu_f, mx, win_left)
            lse_b = lse[idx_q]
            lse_t = torch.logaddexp(lse_b, lse_f.t())
            o_m = (
                out[idx_q].float() * torch.exp(lse_b - lse_t)[..., None]
                + o_f.float() * torch.exp(lse_f.t() - lse_t)[..., None]
            )
            out[idx_q] = o_m.to(q.dtype)
            lse[idx_q] = lse_t
            saved_far = (idx_q, idx_k, cu_f)
            ctx.far = (mx, win_left)
        else:
            ctx.far = None
        ctx.save_for_backward(q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, *saved_far)
        ctx.cfg = (b_sliding, b_window, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype)
        ctx.tile = A.BWD_TILE
        ctx.mat = mat
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, *saved_far = ctx.saved_tensors
        is_sliding, window, rel_ext, r_dtype, p_dtype, s_dtype = ctx.cfg
        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = -torch.exp(sinks_f - lse) * delta
        dq, dk, dv, dr, dP = _band_bwd(
            do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, ctx.tile, ctx.mat
        )
        if ctx.far is not None:
            idx_q, idx_k, cu_f = saved_far
            mx, win_left = ctx.far
            dq_f, dk_f, dv_f = _far_bwd(
                do[idx_q], q[idx_q], k[idx_k], v[idx_k], out[idx_q],
                lse[idx_q].t().contiguous(), cu_f, mx, win_left,
            )
            dq = dq.float().index_add_(0, idx_q, dq_f.float()).to(q.dtype)
            dk = dk.float().index_add_(0, idx_k, dk_f.float()).to(k.dtype)
            dv = dv.float().index_add_(0, idx_k, dv_f.float()).to(v.dtype)
        return dq, dk, dv, dr.to(r_dtype), dP.to(p_dtype), dsinks.to(s_dtype), None, None, None, None, None


def inkling_attn_fused(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext):
    return InklingAttnFused.apply(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window,
                                  rel_ext)


def patch(M, split_far: bool = True):
    """Replaces `M._InklingTritonAttn` with guarded `InklingAttnFused` (auto-falls back if Triton raises)."""
    if not _HAS_TRITON or not hasattr(M, "_InklingTritonAttn"):
        return M
    InklingAttnFused.SPLIT_FAR = bool(split_far)
    if not hasattr(M, "_OrigInklingTritonAttn"):
        M._OrigInklingTritonAttn = M._InklingTritonAttn
    orig_cls = M._OrigInklingTritonAttn

    class _GuardedFusedAttn:
        _disabled = False

        @staticmethod
        def apply(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext):
            if _GuardedFusedAttn._disabled:
                return orig_cls.apply(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end,
                                      is_sliding, window, rel_ext)
            try:
                return InklingAttnFused.apply(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end,
                                              is_sliding, window, rel_ext)
            except Exception as exc:
                _GuardedFusedAttn._disabled = True
                print(f"[InklingAttnFused] runtime fallback to _OrigInklingTritonAttn: {exc}", flush=True)
                return orig_cls.apply(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end,
                                      is_sliding, window, rel_ext)

    M._InklingTritonAttn = _GuardedFusedAttn
    return M
