"""Exact Algebraic Split-Band RelLag-1024 + Far-Band FlashAttention for Inkling 2 Mini.

Adapted from `sr-48/inkling2-block-full32k@9ea95a71` / `sr-01/exp08-fast-inkling2-60m@b4eeb138`
building on `sr-72/d-inkling-attn@e5a7bec9` and `/opt/start/arch/inkling_2_mini/model.py`.

Algebraic identity for `is_sliding == False` (`Full-32K` global visits):
  In `Inkling 2 Mini`, `pos_bias` is identically zero for all lags `dist = m - n >= rel_ext` (`W = 1024`).
  For every document `[s, e)` in a packed sequence of length `N`, the causal support `[s, m]` partitions disjointly:
    1. Near band (`max(s, m - W + 1) <= n <= m` plus per-token attention sink):
       Computed by `_fwd_kernel(..., IS_SLIDING=True, WINDOW=W, REL=W)`, yielding `(out_near, lse_near)`.
    2. Far band (`s <= n <= m - W` on documents with `L = e - s > W`):
       Exact bijection to a square `is_causal=True` varlen FlashAttention call between
       `Q[s + W : e]` and `K[s : e - W], V[s : e - W]` (`seqlen_q = seqlen_k = L - W`), yielding `(out_far, lse_far)`
       via `torch.ops.aten._flash_attention_forward` (CUDA bf16/fp16) or exact CPU/FP32 FlashAttention.
    3. Exact associative log-sum-exp merge on `far_q_idx`:
       `lse = logaddexp(lse_near, lse_far)`
       `out = exp(lse_near - lse) * out_near + exp(lse_far - lse) * out_far`.

Zero cross-call state (`nanotb.score --stateless` safe): per-step bounds cache attaches transiently to `doc_start`.
"""
import os
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


def _use_triton_near(x: torch.Tensor) -> bool:
    return x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"


_FA3_MOD_CACHE: dict = {}
_FAR_BACKEND_CACHE: dict = {}


def _load_fa3_iface(dev_idx: int):
    if dev_idx in _FA3_MOD_CACHE:
        return _FA3_MOD_CACHE[dev_idx]
    try:
        major, _ = torch.cuda.get_device_capability(dev_idx)
        if major != 9:
            _FA3_MOD_CACHE[dev_idx] = None
            return None
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        from kernels import get_kernel
        try:
            mod = get_kernel("kernels-community/flash-attn3", version=1)
        except Exception:
            if "HF_HOME" not in os.environ:
                for cand in (
                    "<root>/cache/huggingface",
                    "/root/.cache/huggingface",
                    "/tmp/huggingface",
                ):
                    if os.path.isdir(cand):
                        os.environ["HF_HOME"] = cand
                        break
            mod = get_kernel("kernels-community/flash-attn3", version=1)
        iface = getattr(mod, "flash_attn_interface", None)
        _FA3_MOD_CACHE[dev_idx] = iface
        return iface
    except Exception:
        _FA3_MOD_CACHE[dev_idx] = None
        return None


def _run_far_flash_fwd(kind: str, iface, q_far, k_far, v_far, cu_far, max_far: int, sm_scale: float):
    if kind == "fa3":
        out_f, lse_f, _, _ = iface._flash_attn_forward(
            q_far, k_far, v_far, None, None, None, None, cu_far, cu_far, None, None, None, max_far, max_far,
            None, None, None, None, None, None, None, None, None, float(sm_scale),
            causal=True, window_size_left=-1, window_size_right=0, attention_chunk=0, softcap=0.0,
            num_splits=1, pack_gqa=None, sm_margin=0,
        )
        return out_f, lse_f, torch.empty((0,), dtype=torch.uint8, device=q_far.device), torch.empty((0,), dtype=torch.uint8, device=q_far.device)
    out_f, lse_f, rng_f, unused_f, _ = torch.ops.aten._flash_attention_forward(
        q_far, k_far, v_far, cu_far, cu_far, max_far, max_far, 0.0, True, False, scale=float(sm_scale),
    )
    return out_f, lse_f, rng_f, unused_f


def _run_far_flash_bwd(
    kind: str, iface, do_far, q_far, k_far, v_far, out_tot_far, lse_tot_nh, lse_head_major: bool,
    cu_far, max_far: int, sm_scale: float, rng_state, unused,
):
    lse_arg = lse_tot_nh.transpose(0, 1).contiguous() if lse_head_major else lse_tot_nh.contiguous()
    if kind == "fa3":
        dq_far = torch.empty_like(q_far)
        dk_far = torch.empty_like(k_far)
        dv_far = torch.empty_like(v_far)
        iface._flash_attn_backward(
            do_far, q_far, k_far, v_far, out_tot_far, lse_arg,
            cu_far, cu_far, None, None, max_far, max_far,
            dq_far, dk_far, dv_far, float(sm_scale), True, -1, 0, 0.0, False, 0,
        )
        return dq_far, dk_far, dv_far
    return torch.ops.aten._flash_attention_backward(
        do_far, q_far, k_far, v_far, out_tot_far, lse_arg,
        cu_far, cu_far, max_far, max_far, 0.0, True, rng_state, unused, scale=float(sm_scale),
    )


def _select_far_backend(device: torch.device, dtype: torch.dtype, H: int, KV: int, HD: int):
    """Select and numerically verify (`fwd` + merged-`LSE` `bwd`) Hopper SM90 FA3 vs ATen FlashAttention once."""
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16) or os.environ.get("TRITON_INTERPRET") == "1":
        return ("ref", None, False)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (int(dev_idx), dtype, int(H), int(KV), int(HD))
    cached = _FAR_BACKEND_CACHE.get(key)
    if cached is not None:
        return cached

    sm_scale = float(HD) ** -0.5
    total_q = 64  # deliberately != H so head-major [H, N] vs token-major [N, H] LSE layout is unambiguous
    g = torch.Generator(device=device).manual_seed(20261202)
    q_t = torch.randn((total_q, H, HD), device=device, dtype=dtype, generator=g)
    k_t = torch.randn((total_q, KV, HD), device=device, dtype=dtype, generator=g)
    v_t = torch.randn((total_q, KV, HD), device=device, dtype=dtype, generator=g)
    out_near = torch.randn((total_q, H, HD), device=device, dtype=dtype, generator=g)
    lse_near = torch.randn((total_q, H), device=device, dtype=torch.float32, generator=g) * 1.5 + 2.0
    do_t = torch.randn((total_q, H, HD), device=device, dtype=dtype, generator=g)
    cu_t = torch.tensor([0, 29, total_q], device=device, dtype=torch.int32)
    max_t = 35

    with torch.no_grad():
        out_f_ref, lse_f_ref = _far_band_ref_fwd(q_t, k_t, v_t, cu_t, sm_scale)
        lse_tot_ref = torch.logaddexp(lse_near, lse_f_ref)
        out_tot_ref = (
            torch.exp(lse_near - lse_tot_ref).unsqueeze(-1) * out_near.float()
            + torch.exp(lse_f_ref - lse_tot_ref).unsqueeze(-1) * out_f_ref.float()
        ).to(dtype)
        delta_ref = (do_t.float() * out_tot_ref.float()).sum(-1)
        dq_ref, dk_ref, dv_ref = _far_band_ref_bwd(
            do_t, q_t, k_t, v_t, out_tot_ref, lse_tot_ref, delta_ref, cu_t, sm_scale
        )

    iface = _load_fa3_iface(dev_idx)
    cands = ([("fa3", iface)] if iface is not None else []) + [("aten", None)]
    for kind, mod_iface in cands:
        try:
            with torch.no_grad():
                out_f, lse_f, rng_f, unused_f = _run_far_flash_fwd(kind, mod_iface, q_t, k_t, v_t, cu_t, max_t, sm_scale)
                if lse_f.shape == (H, total_q):
                    lse_hm = True
                    lse_f_nh = lse_f.transpose(0, 1).float()
                elif lse_f.shape == (total_q, H):
                    lse_hm = False
                    lse_f_nh = lse_f.float()
                else:
                    continue
                lse_tot = torch.logaddexp(lse_near, lse_f_nh)
                out_tot = (
                    torch.exp(lse_near - lse_tot).unsqueeze(-1) * out_near.float()
                    + torch.exp(lse_f_nh - lse_tot).unsqueeze(-1) * out_f.float()
                ).to(dtype)
                dq_c, dk_c, dv_c = _run_far_flash_bwd(
                    kind, mod_iface, do_t, q_t, k_t, v_t, out_tot, lse_tot, lse_hm,
                    cu_t, max_t, sm_scale, rng_f, unused_f,
                )
                ok = (
                    torch.isfinite(out_tot).all().item()
                    and torch.isfinite(dq_c).all().item()
                    and torch.isfinite(dk_c).all().item()
                    and torch.isfinite(dv_c).all().item()
                    and float((out_tot.float() - out_tot_ref.float()).abs().max().item()) < 5e-2
                    and float((lse_tot - lse_tot_ref).abs().max().item()) < 5e-2
                    and float((dq_c.float() - dq_ref.float()).abs().max().item()) < 1e-1
                    and float((dk_c.float() - dk_ref.float()).abs().max().item()) < 1e-1
                    and float((dv_c.float() - dv_ref.float()).abs().max().item()) < 1e-1
                )
                if ok:
                    res = (kind, mod_iface, lse_hm)
                    _FAR_BACKEND_CACHE[key] = res
                    return res
        except Exception:
            continue

    res = ("ref", None, False)
    _FAR_BACKEND_CACHE[key] = res
    return res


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
def _fwd_kernel(Q, K, V, R, P, SINK, DS, KVLO, OUT, LSE,
                sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
                GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr):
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
def _bwd_dq_kernel(Q, K, V, R, P, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
                   sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale, n_slots,
                   GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                   IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr):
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
def _bwd_dkv_kernel(Q, K, V, R, P, DO, LSE, DELTA, DE, QHI, DK, DV,
                    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
                    GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                    IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr):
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
                r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + h * srh + offs_c[None, :], mask=mask_m[:, None], other=0.0)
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


def _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN):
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


def _build_far_pack(doc_start, doc_end, N: int, rel_ext: int):
    idx = torch.arange(N, device=doc_start.device, dtype=torch.int64)
    ds64 = doc_start.long()
    de64 = doc_end.long()
    starts = torch.nonzero((idx - ds64) == rel_ext, as_tuple=False).squeeze(-1)
    if starts.numel() == 0:
        return None
    far_q_idx = torch.nonzero((idx - ds64) >= rel_ext, as_tuple=False).squeeze(-1)
    far_kv_idx = torch.nonzero((de64 - idx) > rel_ext, as_tuple=False).squeeze(-1)
    far_lens = (de64.index_select(0, starts) - starts).to(torch.int32)
    cu_far = F.pad(far_lens.cumsum(0, dtype=torch.int32), (1, 0), value=0).contiguous()
    max_far = int(far_lens.amax().item())
    return far_q_idx, far_kv_idx, cu_far, max_far


def _near_band_py_fwd(q, k, v, r, P, sinks_f, doc_start, near_win: int, rel_ext: int, sm_scale: float):
    N, H, HD = q.shape
    KV = k.shape[1]
    gqa = H // KV
    ke = k.repeat_interleave(gqa, dim=1) if gqa > 1 else k
    ve = v.repeat_interleave(gqa, dim=1) if gqa > 1 else v
    qf, kf, vf = q.float(), ke.float(), ve.float()
    pos_bias = F.linear(r.float(), P.float())  # [N, H, REL]
    idx = torch.arange(N, device=q.device)
    dist = idx[:, None] - idx[None, :]
    valid = (idx[None, :] >= doc_start.long()[:, None]) & (dist >= 0) & (dist < near_win)
    sc = torch.einsum("mhd,nhd->hmn", qf, kf) * sm_scale
    rel_idx = dist.clamp(0, rel_ext - 1)
    b_gather = pos_bias.permute(1, 0, 2).gather(2, rel_idx.unsqueeze(0).expand(H, -1, -1))
    sc = sc + torch.where((dist >= 0) & (dist < rel_ext), b_gather, torch.zeros_like(b_gather))
    sc = sc.masked_fill(~valid.unsqueeze(0), float("-inf"))
    s_col = sinks_f.transpose(0, 1).unsqueeze(-1)
    sc_cat = torch.cat([sc, s_col], dim=-1)
    lse_h = torch.logsumexp(sc_cat, dim=-1)  # [H, N]
    p = torch.exp(sc - lse_h.unsqueeze(-1)).to(q.dtype).float()
    out = torch.einsum("hmn,nhd->mhd", p, vf).to(q.dtype)
    return out, lse_h.transpose(0, 1).contiguous()


def _near_band_py_bwd(do, q, k, v, r, P, lse, delta, doc_start, near_win: int, rel_ext: int, sm_scale: float):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    gqa = H // KV
    ke = k.repeat_interleave(gqa, dim=1) if gqa > 1 else k
    ve = v.repeat_interleave(gqa, dim=1) if gqa > 1 else v
    qf, kf, vf, dof = q.float(), ke.float(), ve.float(), do.float()
    pos_bias = F.linear(r.float(), P.float())
    idx = torch.arange(N, device=q.device)
    dist = idx[:, None] - idx[None, :]
    valid = (idx[None, :] >= doc_start.long()[:, None]) & (dist >= 0) & (dist < near_win)
    sc = torch.einsum("mhd,nhd->hmn", qf, kf) * sm_scale
    rel_idx = dist.clamp(0, rel_ext - 1)
    b_gather = pos_bias.permute(1, 0, 2).gather(2, rel_idx.unsqueeze(0).expand(H, -1, -1))
    sc = sc + torch.where((dist >= 0) & (dist < rel_ext), b_gather, torch.zeros_like(b_gather))
    lse_h = lse.transpose(0, 1).unsqueeze(-1)
    del_h = delta.transpose(0, 1).unsqueeze(-1)
    p = torch.where(valid.unsqueeze(0), torch.exp(sc - lse_h), 0.0)
    dp = torch.einsum("mhd,nhd->hmn", dof, vf)
    ds = p * (dp - del_h)
    dq = (torch.einsum("hmn,nhd->mhd", ds.to(q.dtype).float(), kf) * sm_scale).to(q.dtype)
    dke = torch.einsum("hmn,mhd->nhd", ds.to(q.dtype).float(), qf) * sm_scale
    dve = torch.einsum("hmn,mhd->nhd", p.to(q.dtype).float(), dof)
    if gqa > 1:
        dk = dke.view(N, KV, gqa, HD).sum(2).to(k.dtype)
        dv = dve.view(N, KV, gqa, HD).sum(2).to(v.dtype)
    else:
        dk = dke.to(k.dtype)
        dv = dve.to(v.dtype)
    ds_rel = torch.where(((dist >= 0) & (dist < rel_ext)).unsqueeze(0), ds, 0.0)
    dpos = torch.zeros((H, N, rel_ext), dtype=torch.float32, device=q.device)
    dpos.scatter_add_(2, rel_idx.unsqueeze(0).expand(H, -1, -1), ds_rel)
    dpos_nhr = dpos.permute(1, 0, 2).contiguous()  # [N, H, REL]
    dr = torch.matmul(dpos_nhr.to(r.dtype).float(), P.float()).to(r.dtype)
    dP = torch.matmul(dpos_nhr.reshape(-1, rel_ext).t(), r.float().reshape(-1, DR))
    return dq, dk, dv, dr, dP


def _far_band_ref_fwd(q_far, k_far, v_far, cu_far, sm_scale: float):
    N_far, H, HD = q_far.shape
    KV = k_far.shape[1]
    gqa = H // KV
    out_far = torch.empty_like(q_far)
    lse_far = torch.empty((N_far, H), dtype=torch.float32, device=q_far.device)
    use_cpu_aten = (not q_far.is_cuda) and (q_far.dtype == torch.float32)
    cu_cpu = cu_far.tolist()
    for d in range(len(cu_cpu) - 1):
        a, b = cu_cpu[d], cu_cpu[d + 1]
        M = b - a
        if M <= 0:
            continue
        ke = k_far[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else k_far[a:b]
        ve = v_far[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else v_far[a:b]
        if use_cpu_aten:
            q4 = q_far[a:b].permute(1, 0, 2).unsqueeze(0).contiguous()
            k4 = ke.permute(1, 0, 2).unsqueeze(0).contiguous()
            v4 = ve.permute(1, 0, 2).unsqueeze(0).contiguous()
            o4, l3 = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(
                q4, k4, v4, 0.0, True, scale=sm_scale
            )
            out_far[a:b] = o4.squeeze(0).permute(1, 0, 2)
            lse_far[a:b] = l3.squeeze(0).transpose(0, 1)
        else:
            qf = q_far[a:b].float()
            kf = ke.float()
            vf = ve.float()
            sc = torch.einsum("mhd,nhd->hmn", qf, kf) * sm_scale
            idx_m = torch.arange(M, device=q_far.device)
            sc = sc.masked_fill(idx_m[:, None] < idx_m[None, :], float("-inf"))
            lse_d = torch.logsumexp(sc, dim=-1)
            p_d = torch.exp(sc - lse_d.unsqueeze(-1)).to(q_far.dtype).float()
            out_d = torch.einsum("hmn,nhd->mhd", p_d, vf)
            out_far[a:b] = out_d.to(q_far.dtype)
            lse_far[a:b] = lse_d.transpose(0, 1)
    return out_far, lse_far


def _far_band_ref_bwd(do_far, q_far, k_far, v_far, out_tot_far, lse_tot_far, delta_tot_far, cu_far, sm_scale: float):
    N_far, H, HD = q_far.shape
    KV = k_far.shape[1]
    gqa = H // KV
    dq_far = torch.empty_like(q_far)
    dk_far = torch.empty_like(k_far)
    dv_far = torch.empty_like(v_far)
    use_cpu_aten = (not q_far.is_cuda) and (q_far.dtype == torch.float32)
    cu_cpu = cu_far.tolist()
    for d in range(len(cu_cpu) - 1):
        a, b = cu_cpu[d], cu_cpu[d + 1]
        M = b - a
        if M <= 0:
            continue
        ke = k_far[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else k_far[a:b]
        ve = v_far[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else v_far[a:b]
        if use_cpu_aten:
            do4 = do_far[a:b].permute(1, 0, 2).unsqueeze(0).contiguous()
            q4 = q_far[a:b].permute(1, 0, 2).unsqueeze(0).contiguous()
            k4 = ke.permute(1, 0, 2).unsqueeze(0).contiguous()
            v4 = ve.permute(1, 0, 2).unsqueeze(0).contiguous()
            o4 = out_tot_far[a:b].permute(1, 0, 2).unsqueeze(0).contiguous()
            l3 = lse_tot_far[a:b].unsqueeze(0).transpose(1, 2)
            dq4, dk4, dv4 = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward(
                do4, q4, k4, v4, o4, l3, 0.0, True, scale=sm_scale
            )
            dq_far[a:b] = dq4.squeeze(0).permute(1, 0, 2)
            dke = dk4.squeeze(0).permute(1, 0, 2)
            dve = dv4.squeeze(0).permute(1, 0, 2)
        else:
            qf = q_far[a:b].float()
            kf = ke.float()
            vf = ve.float()
            dof = do_far[a:b].float()
            lse_d = lse_tot_far[a:b].transpose(0, 1).unsqueeze(-1)
            del_d = delta_tot_far[a:b].transpose(0, 1).unsqueeze(-1)
            sc = torch.einsum("mhd,nhd->hmn", qf, kf) * sm_scale
            idx_m = torch.arange(M, device=q_far.device)
            valid = idx_m[:, None] >= idx_m[None, :]
            p = torch.where(valid.unsqueeze(0), torch.exp(sc - lse_d), 0.0)
            dp = torch.einsum("mhd,nhd->hmn", dof, vf)
            ds = p * (dp - del_d)
            dq_far[a:b] = (torch.einsum("hmn,nhd->mhd", ds.to(q_far.dtype).float(), kf) * sm_scale).to(q_far.dtype)
            dke = (torch.einsum("hmn,mhd->nhd", ds.to(q_far.dtype).float(), qf) * sm_scale)
            dve = torch.einsum("hmn,mhd->nhd", p.to(q_far.dtype).float(), dof)
        if gqa > 1:
            dk_far[a:b] = dke.view(M, KV, gqa, HD).sum(2).to(k_far.dtype)
            dv_far[a:b] = dve.view(M, KV, gqa, HD).sum(2).to(v_far.dtype)
        else:
            dk_far[a:b] = dke.to(k_far.dtype)
            dv_far[a:b] = dve.to(v_far.dtype)
    return dq_far, dk_far, dv_far


class SplitBandInklingAttn(torch.autograd.Function):
    FWD_TILE = (64, 64, 8, 2)
    BWD_TILE = (32, 64, 8, 2)
    N_SLOTS = 64

    @staticmethod
    def _get_step_meta(doc_start, doc_end, N: int, is_sliding: bool, window: int, rel_ext: int, need_bwd: bool):
        near_win = window if is_sliding else rel_ext
        pack = getattr(doc_start, "_sr48_pack", None)
        near_key = ("near", near_win, need_bwd, SplitBandInklingAttn.FWD_TILE[:2], SplitBandInklingAttn.BWD_TILE[:2])
        if isinstance(pack, dict) and near_key in pack:
            kv_lo_fwd, kv_lo_bwd, q_hi_bwd = pack[near_key]
        else:
            BM_f, BN_f = SplitBandInklingAttn.FWD_TILE[:2]
            kv_lo_fwd, _ = _block_bounds(doc_start, doc_end, N, True, near_win, BM_f, BN_f)
            if need_bwd:
                BM_b, BN_b = SplitBandInklingAttn.BWD_TILE[:2]
                kv_lo_bwd, q_hi_bwd = _block_bounds(doc_start, doc_end, N, True, near_win, BM_b, BN_b)
            else:
                kv_lo_bwd, q_hi_bwd = None, None
            if isinstance(pack, dict):
                pack[near_key] = (kv_lo_fwd, kv_lo_bwd, q_hi_bwd)
        if is_sliding:
            return kv_lo_fwd, kv_lo_bwd, q_hi_bwd, None
        far_key = ("far", rel_ext)
        if isinstance(pack, dict) and far_key in pack:
            (far_pack,) = pack[far_key]
        else:
            far_pack = _build_far_pack(doc_start, doc_end, N, rel_ext)
            if isinstance(pack, dict):
                pack[far_key] = (far_pack,)
        return kv_lo_fwd, kv_lo_bwd, q_hi_bwd, far_pack

    @staticmethod
    def forward(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int,
                rel_ext: int):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P = rel_proj_w.float().contiguous()
        sinks_f = sinks.float().contiguous()
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        sm_scale = HD ** -0.5
        near_win = window if is_sliding else rel_ext
        need_bwd = any(ctx.needs_input_grad[:6])
        use_triton = _use_triton_near(q)

        kv_lo_fwd, kv_lo_bwd, q_hi_bwd, far_pack = SplitBandInklingAttn._get_step_meta(
            doc_start, doc_end, N, is_sliding, window, rel_ext, need_bwd
        )

        if use_triton:
            BM, BN, NW, NST = SplitBandInklingAttn.FWD_TILE
            out_near = torch.empty_like(q)
            lse_near = torch.empty((N, H), dtype=torch.float32, device=q.device)
            _fwd_kernel[(triton.cdiv(N, BM), H)](
                q, k, v, r, P, sinks_f, doc_start, kv_lo_fwd, out_near, lse_near,
                q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
                N, sm_scale,
                GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=near_win, IS_SLIDING=True, BM=BM, BN=BN,
                LAGW=triton.next_power_of_2(BM + BN), num_warps=NW, num_stages=NST,
            )
        else:
            out_near, lse_near = _near_band_py_fwd(q, k, v, r, P, sinks_f, doc_start, near_win, rel_ext, sm_scale)

        if is_sliding or far_pack is None:
            if need_bwd:
                ctx.has_far = False
                ctx.save_for_backward(
                    q, k, v, r, P, sinks_f, out_near, lse_near, doc_start, doc_end,
                    kv_lo_bwd if kv_lo_bwd is not None else doc_start[:0],
                    q_hi_bwd if q_hi_bwd is not None else doc_start[:0],
                )
                ctx.cfg = (near_win, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype, 0, False, use_triton)
                ctx.tile = SplitBandInklingAttn.BWD_TILE
            return out_near

        far_q_idx, far_kv_idx, cu_far, max_far = far_pack
        q_far = q.index_select(0, far_q_idx)
        k_far = k.index_select(0, far_kv_idx)
        v_far = v.index_select(0, far_kv_idx)
        far_kind, far_iface, far_lse_hm = _select_far_backend(q.device, q.dtype, H, KV, HD)
        if far_kind in ("fa3", "aten"):
            out_far, lse_fa, rng_state, unused = _run_far_flash_fwd(
                far_kind, far_iface, q_far, k_far, v_far, cu_far, max_far, sm_scale
            )
            lse_far = lse_fa.transpose(0, 1).float() if far_lse_hm else lse_fa.float()
        else:
            out_far, lse_far = _far_band_ref_fwd(q_far, k_far, v_far, cu_far, sm_scale)
            rng_state = torch.empty((0,), dtype=torch.uint8, device=q.device)
            unused = torch.empty((0,), dtype=torch.uint8, device=q.device)

        lse_near_sub = lse_near.index_select(0, far_q_idx)
        out_near_sub = out_near.index_select(0, far_q_idx).float()
        lse_sub = torch.logaddexp(lse_near_sub, lse_far)
        w_near = torch.exp(lse_near_sub - lse_sub).unsqueeze(-1)
        w_far = torch.exp(lse_far - lse_sub).unsqueeze(-1)
        out_sub = (w_near * out_near_sub + w_far * out_far.float()).to(q.dtype)

        out = out_near.clone()
        out.index_copy_(0, far_q_idx, out_sub)

        if need_bwd:
            lse = lse_near.clone()
            lse.index_copy_(0, far_q_idx, lse_sub)
            ctx.has_far = True
            ctx.save_for_backward(
                q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end,
                kv_lo_bwd if kv_lo_bwd is not None else doc_start[:0],
                q_hi_bwd if q_hi_bwd is not None else doc_start[:0],
                far_q_idx, far_kv_idx, cu_far, rng_state, unused,
            )
            ctx.cfg = (near_win, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype, max_far, (far_kind, far_iface, far_lse_hm), use_triton)
            ctx.tile = SplitBandInklingAttn.BWD_TILE
        return out

    @staticmethod
    def backward(ctx, dout):
        saved = ctx.saved_tensors
        near_win, rel_ext, r_dtype, p_dtype, s_dtype, max_far, far_spec, use_triton = ctx.cfg
        if ctx.has_far:
            (q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd,
             far_q_idx, far_kv_idx, cu_far, rng_state, unused) = saved
        else:
            q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd = saved

        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        sm_scale = HD ** -0.5
        BM, BN, NW, NST = ctx.tile
        NS = SplitBandInklingAttn.N_SLOTS
        LAGW = triton.next_power_of_2(BM + BN)

        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = -torch.exp(sinks_f - lse) * delta
        if use_triton:
            dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
            dr = torch.empty_like(r)
            dps = torch.zeros((NS, rel_ext, DR), dtype=torch.float32, device=q.device)
            common = dict(
                GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=near_win, IS_SLIDING=True,
                BM=BM, BN=BN, LAGW=LAGW, num_warps=NW, num_stages=NST,
            )
            _bwd_dq_kernel[(triton.cdiv(N, BM), H)](
                q, k, v, r, P, do, lse, delta, doc_start, kv_lo_bwd, dq, dr, dps,
                q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
                N, sm_scale, NS, **common,
            )
            _bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
                q, k, v, r, P, do, lse, delta, doc_end, q_hi_bwd, dk, dv,
                q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
                N, sm_scale, **common,
            )
            dP = dps.sum(0).to(p_dtype)
        else:
            dq, dk, dv, dr, dP_f = _near_band_py_bwd(
                do, q, k, v, r, P, lse, delta, doc_start, near_win, rel_ext, sm_scale
            )
            dP = dP_f.to(p_dtype)

        if ctx.has_far:
            q_far = q.index_select(0, far_q_idx)
            k_far = k.index_select(0, far_kv_idx)
            v_far = v.index_select(0, far_kv_idx)
            do_far = do.index_select(0, far_q_idx)
            out_tot_far = out.index_select(0, far_q_idx)
            far_kind, far_iface, far_lse_hm = far_spec
            if far_kind in ("fa3", "aten"):
                lse_tot_nh = lse.index_select(0, far_q_idx)
                dq_far, dk_far, dv_far = _run_far_flash_bwd(
                    far_kind, far_iface, do_far, q_far, k_far, v_far, out_tot_far, lse_tot_nh, far_lse_hm,
                    cu_far, max_far, sm_scale, rng_state, unused,
                )
            else:
                lse_tot_far = lse.index_select(0, far_q_idx)
                delta_tot_far = delta.index_select(0, far_q_idx)
                dq_far, dk_far, dv_far = _far_band_ref_bwd(
                    do_far, q_far, k_far, v_far, out_tot_far, lse_tot_far, delta_tot_far, cu_far, sm_scale
                )
            dq.index_copy_(0, far_q_idx, (dq.index_select(0, far_q_idx).float() + dq_far.float()).to(q.dtype))
            dk.index_copy_(0, far_kv_idx, (dk.index_select(0, far_kv_idx).float() + dk_far.float()).to(k.dtype))
            dv.index_copy_(0, far_kv_idx, (dv.index_select(0, far_kv_idx).float() + dv_far.float()).to(v.dtype))

        return dq, dk, dv, dr.to(r_dtype), dP, dsinks.to(s_dtype), None, None, None, None, None


def inkling_split_band_attn(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext):
    return SplitBandInklingAttn.apply(
        q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext
    )
