"""Exact Algebraic Split-Band RelLag-1024 + Far-Band FlashAttention for Inkling 2 Mini.

Adapted from `sr-48/inkling2-block-full32k@9fa2cb79` building on `sr-72/d-inkling-attn@e5a7bec9`
and `/opt/start/arch/inkling_2_mini/model.py`.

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


_FA3_IFACE = None


def _get_fa3_iface():
    """Load cached SM90 Hopper WGMMA FlashAttention-3 (`kernels-community/flash-attn3` v1) with 1ms CUDA fwd+bwd probe."""
    global _FA3_IFACE
    if _FA3_IFACE is not None:
        return _FA3_IFACE or None
    _FA3_IFACE = False
    if not torch.cuda.is_available():
        return None
    try:
        major, _ = torch.cuda.get_device_capability()
        if major != 9:
            return None
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        from kernels import get_kernel
        try:
            mod = get_kernel("kernels-community/flash-attn3", version=1)
        except Exception:
            if "HF_HOME" not in os.environ:
                for cand in ("/root/.cache/huggingface", "/tmp/huggingface"):
                    if os.path.isdir(cand):
                        os.environ["HF_HOME"] = cand
                        break
                mod = get_kernel("kernels-community/flash-attn3", version=1)
            else:
                raise
        iface = mod.flash_attn_interface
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
        _FA3_IFACE = iface
    except Exception:
        _FA3_IFACE = False
    return _FA3_IFACE or None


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
def _bwd_dq_kernel(Q, K, V, R, P, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS, DRL,
                   sqn, sqh, skn, skh, srn, srh, ssn, sdn, sdh, N, sm_scale, n_slots,
                   GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                   IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
                   DENSE_DRL: tl.constexpr = False):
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
    if not DENSE_DRL:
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
            if DENSE_DRL:
                rl_off = offs_m[:, None].to(tl.int64) * sdn + pid_h * sdh + tl.minimum(tl.maximum(dist, 0), REL - 1)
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
    tl.store(DQ + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], (dq * sm_scale).to(q.dtype),
             mask=mask_m[:, None])
    if not DENSE_DRL:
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


def _far_band_ref_fwd(q_far, k_far, v_far, cu_far, sm_scale: float):
    N_far, H, HD = q_far.shape
    KV = k_far.shape[1]
    gqa = H // KV
    out_far = torch.empty_like(q_far)
    lse_far = torch.empty((N_far, H), dtype=torch.float32, device=q_far.device)
    use_cpu_aten = (not q_far.is_cuda) and (q_far.dtype in (torch.float32, torch.bfloat16, torch.float16))
    cu_cpu = cu_far.tolist()
    for d in range(len(cu_cpu) - 1):
        a, b = cu_cpu[d], cu_cpu[d + 1]
        M = b - a
        if M <= 0:
            continue
        ke = k_far[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else k_far[a:b]
        ve = v_far[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else v_far[a:b]
        if use_cpu_aten and q_far.dtype == torch.float32:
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
    BIAS_MODE = "hyb"  # "hyb" (zero-atomic dense d_rel_logits + 2 cuBLAS matmuls) or "tile" (64-slot atomic_add)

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
    def _run_fwd(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int,
                 rel_ext: int):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P = rel_proj_w.float().contiguous()
        sinks_f = sinks.float().contiguous()
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        sm_scale = HD ** -0.5
        near_win = window if is_sliding else rel_ext
        need_bwd = (ctx is not None) and any(ctx.needs_input_grad[:6])

        kv_lo_fwd, kv_lo_bwd, q_hi_bwd, far_pack = SplitBandInklingAttn._get_step_meta(
            doc_start, doc_end, N, is_sliding, window, rel_ext, need_bwd
        )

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

        if is_sliding or far_pack is None:
            if need_bwd:
                ctx.has_far = False
                ctx.save_for_backward(
                    q, k, v, r, P, sinks_f, out_near, lse_near, doc_start, doc_end, kv_lo_bwd, q_hi_bwd
                )
                ctx.cfg = (near_win, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype, 0, False)
                ctx.tile = SplitBandInklingAttn.BWD_TILE
            return out_near

        far_q_idx, far_kv_idx, cu_far, max_far = far_pack
        q_far = q.index_select(0, far_q_idx).contiguous()
        k_far = k.index_select(0, far_kv_idx).contiguous()
        v_far = v.index_select(0, far_kv_idx).contiguous()
        use_cuda_fa = q.is_cuda and (q.dtype in (torch.bfloat16, torch.float16)) and (HD in (64, 96, 128, 192, 256))
        fa3_iface = _get_fa3_iface() if use_cuda_fa else None
        if fa3_iface is not None:
            far_mode = 2
            out_far, lse_fa = fa3_iface._flash_attn_forward(
                q_far, k_far, v_far, None, None, None, None, cu_far, cu_far, None, None, None, max_far, max_far,
                None, None, None, None, None, None, None, None, None, sm_scale,
                causal=True, window_size_left=-1, window_size_right=0, attention_chunk=0, softcap=0.0,
                num_splits=1, pack_gqa=None, sm_margin=0,
            )[:2]
            lse_far = lse_fa.transpose(0, 1)
            rng_state = torch.empty((0,), dtype=torch.uint8, device=q.device)
            unused = torch.empty((0,), dtype=torch.uint8, device=q.device)
        elif use_cuda_fa:
            far_mode = 1
            out_far, lse_fa, rng_state, unused, _ = torch.ops.aten._flash_attention_forward(
                q_far, k_far, v_far, cu_far, cu_far, max_far, max_far, 0.0, True, False, scale=sm_scale
            )
            lse_far = lse_fa.transpose(0, 1)
        else:
            far_mode = 0
            out_far, lse_far = _far_band_ref_fwd(q_far, k_far, v_far, cu_far, sm_scale)
            rng_state = torch.empty((0,), dtype=torch.uint8, device=q.device)
            unused = torch.empty((0,), dtype=torch.uint8, device=q.device)

        lse_near_sub = lse_near.index_select(0, far_q_idx)
        out_near_sub = out_near.index_select(0, far_q_idx).float()
        lse_sub = torch.logaddexp(lse_near_sub, lse_far)
        w_near = torch.exp(lse_near_sub - lse_sub).unsqueeze(-1)
        w_far = torch.exp(lse_far - lse_sub).unsqueeze(-1)
        out_sub = (w_near * out_near_sub + w_far * out_far.float()).to(q.dtype)

        out = out_near.clone() if need_bwd else out_near
        out.index_copy_(0, far_q_idx, out_sub)

        if need_bwd:
            lse = lse_near.clone()
            lse.index_copy_(0, far_q_idx, lse_sub)
            ctx.has_far = True
            ctx.save_for_backward(
                q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd,
                far_q_idx, far_kv_idx, cu_far, rng_state, unused,
            )
            ctx.cfg = (near_win, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype, max_far, far_mode)
            ctx.tile = SplitBandInklingAttn.BWD_TILE
        return out

    @staticmethod
    def forward(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int,
                rel_ext: int):
        return SplitBandInklingAttn._run_fwd(
            ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext
        )

    @staticmethod
    def backward(ctx, dout):
        saved = ctx.saved_tensors
        near_win, rel_ext, r_dtype, p_dtype, s_dtype, max_far, far_mode = ctx.cfg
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
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        dense_drl = SplitBandInklingAttn.BIAS_MODE == "hyb"
        if dense_drl:
            dr = q  # unused ptr placeholder
            dps = P  # unused ptr placeholder
            drl = torch.zeros((N, H, rel_ext), dtype=r.dtype, device=q.device)
        else:
            dr = torch.empty_like(r)
            dps = torch.zeros((NS, rel_ext, DR), dtype=torch.float32, device=q.device)
            drl = r  # unused ptr placeholder
        common = dict(
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=near_win, IS_SLIDING=True,
            BM=BM, BN=BN, LAGW=LAGW, num_warps=NW, num_stages=NST,
        )
        _bwd_dq_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, do, lse, delta, doc_start, kv_lo_bwd, dq, dr, dps, drl,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            drl.stride(0), drl.stride(1), N, sm_scale, NS, DENSE_DRL=dense_drl, **common,
        )
        _bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
            q, k, v, r, P, do, lse, delta, doc_end, q_hi_bwd, dk, dv,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            N, sm_scale, **common,
        )
        if dense_drl:
            dr = torch.matmul(drl, P.to(drl.dtype))
            dP = torch.matmul(drl.reshape(-1, rel_ext).t(), r.reshape(-1, DR)).float().to(p_dtype)
            del drl
        else:
            dP = dps.sum(0).to(p_dtype)

        if ctx.has_far:
            q_far = q.index_select(0, far_q_idx).contiguous()
            k_far = k.index_select(0, far_kv_idx).contiguous()
            v_far = v.index_select(0, far_kv_idx).contiguous()
            do_far = do.index_select(0, far_q_idx).contiguous()
            out_tot_far = out.index_select(0, far_q_idx).contiguous()
            if far_mode == 2:
                fa3_iface = _get_fa3_iface()
                lse_tot_fa = lse.index_select(0, far_q_idx).transpose(0, 1).contiguous()
                dq_far = torch.empty_like(q_far)
                dk_far = torch.empty_like(k_far)
                dv_far = torch.empty_like(v_far)
                fa3_iface._flash_attn_backward(
                    do_far, q_far, k_far, v_far, out_tot_far, lse_tot_fa,
                    cu_far, cu_far, None, None, max_far, max_far,
                    dq_far, dk_far, dv_far, sm_scale, True, -1, 0, 0.0, False, 0,
                )
            elif far_mode == 1:
                lse_tot_fa = lse.index_select(0, far_q_idx).transpose(0, 1).contiguous()
                dq_far, dk_far, dv_far = torch.ops.aten._flash_attention_backward(
                    do_far, q_far, k_far, v_far, out_tot_far, lse_tot_fa,
                    cu_far, cu_far, max_far, max_far, 0.0, True, rng_state, unused, scale=sm_scale,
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
    if not torch.is_grad_enabled():
        return SplitBandInklingAttn._run_fwd(
            None, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext
        )
    return SplitBandInklingAttn.apply(
        q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext
    )


_fa3_iface = _get_fa3_iface


def _near_band_cpu_fwd(q, k, v, r, P, sinks_f, doc_start, near_win: int, rel_ext: int, sm_scale: float):
    """Exact CPU near-band (`dist < near_win` + sink) forward for CPU smoke & `nanotb.score --gpus 0`."""
    N, H, HD = q.shape
    KV = k.shape[1]
    gqa = H // KV
    ke = k.repeat_interleave(gqa, dim=1) if gqa > 1 else k
    ve = v.repeat_interleave(gqa, dim=1) if gqa > 1 else v
    qf, kf, vf = q.float(), ke.float(), ve.float()
    rf, Pf = r.float(), P.float()
    idx = torch.arange(N, device=q.device, dtype=torch.int64)
    dist = idx[:, None] - idx[None, :]
    valid = (idx[None, :] >= doc_start.long()[:, None]) & (dist >= 0) & (dist < near_win)
    sc = torch.einsum("mhd,nhd->hmn", qf, kf) * sm_scale
    lag_clamped = dist.clamp(0, max(0, rel_ext - 1))
    bias_all = torch.matmul(rf, Pf.t())
    bias = bias_all.permute(1, 0, 2).gather(2, lag_clamped.unsqueeze(0).expand(H, -1, -1))
    sc = sc + torch.where((dist >= 0) & (dist < rel_ext), bias, torch.zeros_like(bias))
    sc = sc.masked_fill(~valid.unsqueeze(0), float("-inf"))
    sink_col = sinks_f.transpose(0, 1).unsqueeze(-1)
    lse_h = torch.logsumexp(torch.cat([sc, sink_col], dim=-1), dim=-1)
    p = torch.where(valid.unsqueeze(0), torch.exp(sc - lse_h.unsqueeze(-1)), 0.0)
    out = torch.einsum("hmn,nhd->mhd", p.to(v.dtype).float(), vf).to(q.dtype)
    return out, lse_h.transpose(0, 1).contiguous()


def _near_band_cpu_bwd(q, k, v, r, P, do, lse, delta, doc_start, near_win: int, rel_ext: int, sm_scale: float):
    """Exact CPU near-band backward given merged total `lse [N, H]` and `delta [N, H]`."""
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    gqa = H // KV
    ke = k.repeat_interleave(gqa, dim=1) if gqa > 1 else k
    ve = v.repeat_interleave(gqa, dim=1) if gqa > 1 else v
    qf, kf, vf, dof = q.float(), ke.float(), ve.float(), do.float()
    rf, Pf = r.float(), P.float()
    idx = torch.arange(N, device=q.device, dtype=torch.int64)
    dist = idx[:, None] - idx[None, :]
    valid = (idx[None, :] >= doc_start.long()[:, None]) & (dist >= 0) & (dist < near_win)
    sc = torch.einsum("mhd,nhd->hmn", qf, kf) * sm_scale
    lag_clamped = dist.clamp(0, max(0, rel_ext - 1))
    bias_all = torch.matmul(rf, Pf.t())
    bias = bias_all.permute(1, 0, 2).gather(2, lag_clamped.unsqueeze(0).expand(H, -1, -1))
    sc = sc + torch.where((dist >= 0) & (dist < rel_ext), bias, torch.zeros_like(bias))
    lse_h = lse.transpose(0, 1).unsqueeze(-1)
    del_h = delta.transpose(0, 1).unsqueeze(-1)
    p = torch.where(valid.unsqueeze(0), torch.exp(sc - lse_h), 0.0)
    dp = torch.einsum("mhd,nhd->hmn", dof, vf)
    ds = p * (dp - del_h)
    dq = (torch.einsum("hmn,nhd->mhd", ds.to(k.dtype).float(), kf) * sm_scale).to(q.dtype)
    dke = torch.einsum("hmn,mhd->nhd", ds.to(q.dtype).float(), qf) * sm_scale
    dve = torch.einsum("hmn,mhd->nhd", p.to(do.dtype).float(), dof)
    if gqa > 1:
        dk = dke.view(N, KV, gqa, HD).sum(2).to(k.dtype)
        dv = dve.view(N, KV, gqa, HD).sum(2).to(v.dtype)
    else:
        dk = dke.to(k.dtype)
        dv = dve.to(v.dtype)
    in_rel = valid & (dist < rel_ext)
    ds_rel = torch.where(in_rel.unsqueeze(0), ds, 0.0)
    dt = torch.zeros((H, N, rel_ext), dtype=torch.float32, device=q.device)
    dt.scatter_add_(2, lag_clamped.unsqueeze(0).expand(H, -1, -1), ds_rel)
    dr = torch.matmul(dt.permute(1, 0, 2).to(r.dtype).float(), Pf).to(r.dtype)
    dP = torch.einsum("mhc,hmr->rc", rf, dt.to(r.dtype).float())
    return dq, dk, dv, dr, dP
