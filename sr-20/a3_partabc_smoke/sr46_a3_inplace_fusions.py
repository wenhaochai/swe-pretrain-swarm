"""A3 Part B (`sr-46`) + Part C (`sr-20`) zero-spill SM90a Triton fusions on `sr-69` `FAR_INPLACE`.

Exact-math, zero-spill SM90a Triton kernels eliminating eager ATen overhead and HBM traffic around
both multi-doc unpacked `seqused` (`Part A + Part B`) and single-doc `single_slice` (`Part C`) far-field
attention as well as backward prep across all sliding + full layers:
  1. `far_desc_cu`: 1-CTA fused `(cu_q, cu_k, used)` computation from `cu_seqlens` (no `far_rows` tensor).
  2. `far_merge_inplace`: single-pass in-place `(out, lse)` Kahan `logaddexp` merge with `doc_start` masking,
     CTA early-exit on prefix/short-doc tiles (`n_far == 0`, never reading uninitialized/NaN `o_f`/`lse_f`
     rows left by FA3 `seqused`), zero temporary `[N, H, HD]` allocations, and simultaneous `[H, N]`
     `lse_hn` output so backward never launches `lse.t().contiguous()`.
  3. `far_merge_slice_inplace`: single-doc (`cu_k.numel() == 2`) single-pass in-place merge over `T_far = N - rel_ext`
     rows (`out[rel_ext:]`, `lse[rel_ext:]`) with simultaneous `[H, T_far]` `lse_f_hn` output (`0` prefix CTAs,
     `0` `doc_start` loads, `0` backward transpose).
  4. `bwd_prep_do_delta_dsinks`: single-pass backward prep across ALL sliding + full layers (`do` cast/copy
     only when needed, FP32 register `delta = sum(do * out)`, and direct `s_dtype` `dsinks` output).
  5. `far_inplace_grad_add_3`: single-launch 3-tensor `(dq, dk, dv)` in-place far-gradient accumulation
     with per-CTA `far_q` / `far_kv` early-exit, allowing `_far_bwd_inplace` + `Part C` static scratch slab
     to skip all `zero_()` / `zeros_like` HBM fills (`0.0 ULP` bit-exact vs `add_`).
  6. `far_slice_grad_add_3`: single-doc (`cu_k.numel() == 2`) single-launch 3-tensor accumulation into
     `(dq[rel_ext:], dk[:-rel_ext], dv[:-rel_ext])` (`0` `doc_start`/`doc_end` loads, `0.0 ULP` bit-exact vs `add_`).
"""
from __future__ import annotations

import os
import torch
import triton
import triton.language as tl


def _can_triton(x: torch.Tensor) -> bool:
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    return x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"


def _can_triton_i32(x: torch.Tensor) -> bool:
    return x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"


@triton.jit
def _far_desc_cu_kernel(
    CU, CU_Q, CU_K, USED,
    scu, M, N, REL: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m0 = offs < M
    c0 = tl.load(CU + offs * scu, mask=m0, other=N).to(tl.int32)
    ck0 = tl.minimum(c0, N)
    cq0 = tl.minimum(ck0 + REL, N)
    tl.store(CU_K + offs, ck0, mask=m0)
    tl.store(CU_Q + offs, cq0, mask=m0)
    m1 = offs < (M - 1)
    c1 = tl.load(CU + (offs + 1) * scu, mask=m1, other=N).to(tl.int32)
    ck1 = tl.minimum(c1, N)
    u = tl.maximum(ck1 - ck0 - REL, 0)
    tl.store(USED + offs, u, mask=m1)


def far_desc_cu(cu_seqlens: torch.Tensor, device: torch.device, N: int, rel_ext: int):
    """Compute `(cu_q, cu_k, used)` (`int32`, contiguous) for FA3 varlen `seqused` far field."""
    with torch.inference_mode(False), torch.no_grad():
        src = cu_seqlens.clone() if cu_seqlens.is_inference() else cu_seqlens
        cu = src if (src.device == device and src.dtype == torch.int32) else (
            src.to(device=device, dtype=torch.int32)
        )
        M = int(cu.numel())
        if M <= 1 or not _can_triton_i32(cu):
            cu_k = cu.clamp(max=N).contiguous()
            cu_q = (cu_k + rel_ext).clamp(max=N).contiguous()
            used = (cu_k[1:] - cu_k[:-1] - rel_ext).clamp(min=0).contiguous()
            return cu_q, cu_k, used
        cu_q = torch.empty((M,), dtype=torch.int32, device=device)
        cu_k = torch.empty((M,), dtype=torch.int32, device=device)
        used = torch.empty((M - 1,), dtype=torch.int32, device=device)
        BLOCK = 256
        _far_desc_cu_kernel[(triton.cdiv(M, BLOCK),)](
            cu, cu_q, cu_k, used,
            cu.stride(0), M, int(N), REL=int(rel_ext), BLOCK=BLOCK, num_warps=4,
        )
        return cu_q, cu_k, used


@triton.jit
def _far_merge_inplace_kernel(
    OUT, LSE, O_F, LSE_F, DOC_START, LSE_HN,
    son, soh, sln, slh, sofn, sofh, slfh, slfn, sds,
    N, REL: tl.constexpr, BM: tl.constexpr, HD: tl.constexpr, SAVE_LSE_T: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    m0 = pid_m * BM
    loc_m = tl.arange(0, BM)
    offs_m = m0 + loc_m
    mask_m = offs_m < N
    ds_base = DOC_START + m0.to(tl.int64) * sds
    ds = tl.load(ds_base + loc_m * sds, mask=mask_m, other=N).to(tl.int32)
    far_m = mask_m & ((offs_m - ds) >= REL)
    lse_base = LSE + m0.to(tl.int64) * sln + pid_h.to(tl.int64) * slh
    lse_hn_base = LSE_HN + pid_h.to(tl.int64) * N + m0
    if tl.sum(far_m.to(tl.int32), axis=0) == 0:
        if SAVE_LSE_T:
            l_b = tl.load(lse_base + loc_m * sln, mask=mask_m, other=0.0).to(tl.float32)
            tl.store(lse_hn_base + loc_m, l_b, mask=mask_m)
        return

    l_mask = mask_m if SAVE_LSE_T else far_m
    l_b = tl.load(lse_base + loc_m * sln, mask=l_mask, other=0.0).to(tl.float32)
    lsef_base = LSE_F + pid_h.to(tl.int64) * slfh + m0.to(tl.int64) * slfn
    l_f = tl.load(lsef_base + loc_m * slfn, mask=far_m, other=-float("inf")).to(tl.float32)

    hi = tl.maximum(l_b, l_f)
    lo = tl.minimum(l_b, l_f)
    diff = tl.where(hi == lo, 0.0, lo - hi)
    u = tl.exp(diff)
    s = 1.0 + u
    l_m = hi + (tl.log(s) + tl.where(s == 1.0, u, (u - (s - 1.0)) / s))

    wb = tl.where(l_m == -float("inf"), 0.0, tl.exp(l_b - l_m))
    wf = tl.where(l_m == -float("inf"), 0.0, tl.exp(l_f - l_m))

    offs_d = tl.arange(0, HD)
    mask_fd = far_m[:, None]
    out_base = OUT + m0.to(tl.int64) * son + pid_h.to(tl.int64) * soh
    of_base = O_F + m0.to(tl.int64) * sofn + pid_h.to(tl.int64) * sofh
    out_off = loc_m[:, None] * son + offs_d[None, :]
    of_off = loc_m[:, None] * sofn + offs_d[None, :]
    o_b = tl.load(out_base + out_off, mask=mask_fd, other=0.0).to(tl.float32)
    o_far = tl.load(of_base + of_off, mask=mask_fd, other=0.0).to(tl.float32)
    o_new = o_b * wb[:, None] + o_far * wf[:, None]

    tl.store(out_base + out_off, o_new.to(OUT.dtype.element_ty), mask=mask_fd)
    tl.store(lse_base + loc_m * sln, l_m, mask=far_m)
    if SAVE_LSE_T:
        l_hn = tl.where(far_m, l_m, l_b)
        tl.store(lse_hn_base + loc_m, l_hn, mask=mask_m)


def far_merge_inplace(
    out: torch.Tensor,
    lse: torch.Tensor,
    o_f: torch.Tensor,
    lse_f: torch.Tensor,
    doc_start: torch.Tensor,
    rel_ext: int,
    save_lse_t: bool = True,
):
    """In-place merge `(out, lse)` with `(o_f, lse_f)` on `(idx - doc_start) >= rel_ext`.

    Returns `(out, lse, lse_hn)` where `lse_hn` is `[H, N]` contiguous `fp32` if `save_lse_t` else `None`.
    """
    N, H, HD = out.shape
    if N == 0:
        lse_hn = lse.t().contiguous() if save_lse_t else None
        return out, lse, lse_hn
    if not (_can_triton(out) and HD in (32, 64, 128, 256) and out.stride(2) == 1 and o_f.stride(2) == 1):
        idx = torch.arange(N, device=doc_start.device, dtype=torch.int32)
        far_rows = (idx - doc_start.to(torch.int32)) >= int(rel_ext)
        if bool(far_rows.any()):
            lse_ft = torch.where(far_rows[:, None], lse_f.t(), torch.full_like(lse, float("-inf")))
            o_f_safe = torch.where(far_rows[:, None, None], o_f, torch.zeros_like(out))
            lse_m = torch.logaddexp(lse, lse_ft)
            wb = torch.where(lse_m == float("-inf"), 0.0, torch.exp(lse - lse_m))
            wf = torch.where(lse_m == float("-inf"), 0.0, torch.exp(lse_ft - lse_m))
            o_m = out.float() * wb[..., None] + o_f_safe.float() * wf[..., None]
            out = torch.where(far_rows[:, None, None], o_m.to(out.dtype), out)
            lse = torch.where(far_rows[:, None], lse_m, lse)
        lse_hn = lse.t().contiguous() if save_lse_t else None
        return out, lse, lse_hn

    BM = 16 if HD >= 128 else 32
    lse_hn = torch.empty((H, N), dtype=torch.float32, device=out.device) if save_lse_t else lse
    _far_merge_inplace_kernel[(triton.cdiv(N, BM), H)](
        out, lse, o_f, lse_f, doc_start, lse_hn,
        out.stride(0), out.stride(1), lse.stride(0), lse.stride(1),
        o_f.stride(0), o_f.stride(1), lse_f.stride(0), lse_f.stride(1), doc_start.stride(0),
        N, REL=int(rel_ext), BM=BM, HD=HD, SAVE_LSE_T=bool(save_lse_t),
        num_warps=4,
    )
    return out, lse, (lse_hn if save_lse_t else None)


@triton.jit
def _far_merge_slice_kernel(
    OUT, LSE, O_F, LSE_F, LSE_FHN,
    son, soh, sln, slh, sofn, sofh, slfh, slfn,
    T_FAR, REL: tl.constexpr, BM: tl.constexpr, HD: tl.constexpr, SAVE_LSE_T: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    t0 = pid_m * BM
    loc_t = tl.arange(0, BM)
    offs_t = t0 + loc_t
    mask_t = offs_t < T_FAR
    m0 = t0 + REL

    lse_base = LSE + m0.to(tl.int64) * sln + pid_h.to(tl.int64) * slh
    l_b = tl.load(lse_base + loc_t * sln, mask=mask_t, other=0.0).to(tl.float32)
    lsef_base = LSE_F + pid_h.to(tl.int64) * slfh + t0.to(tl.int64) * slfn
    l_f = tl.load(lsef_base + loc_t * slfn, mask=mask_t, other=-float("inf")).to(tl.float32)

    hi = tl.maximum(l_b, l_f)
    lo = tl.minimum(l_b, l_f)
    diff = tl.where(hi == lo, 0.0, lo - hi)
    u = tl.exp(diff)
    s = 1.0 + u
    l_m = hi + (tl.log(s) + tl.where(s == 1.0, u, (u - (s - 1.0)) / s))

    wb = tl.where(l_m == -float("inf"), 0.0, tl.exp(l_b - l_m))
    wf = tl.where(l_m == -float("inf"), 0.0, tl.exp(l_f - l_m))

    offs_d = tl.arange(0, HD)
    mask_td = mask_t[:, None]
    out_base = OUT + m0.to(tl.int64) * son + pid_h.to(tl.int64) * soh
    of_base = O_F + t0.to(tl.int64) * sofn + pid_h.to(tl.int64) * sofh
    out_off = loc_t[:, None] * son + offs_d[None, :]
    of_off = loc_t[:, None] * sofn + offs_d[None, :]
    o_b = tl.load(out_base + out_off, mask=mask_td, other=0.0).to(tl.float32)
    o_far = tl.load(of_base + of_off, mask=mask_td, other=0.0).to(tl.float32)
    o_new = o_b * wb[:, None] + o_far * wf[:, None]

    tl.store(out_base + out_off, o_new.to(OUT.dtype.element_ty), mask=mask_td)
    tl.store(lse_base + loc_t * sln, l_m, mask=mask_t)
    if SAVE_LSE_T:
        lse_fhn_base = LSE_FHN + pid_h.to(tl.int64) * T_FAR + t0
        tl.store(lse_fhn_base + loc_t, l_m, mask=mask_t)


def far_merge_slice_inplace(
    out: torch.Tensor,
    lse: torch.Tensor,
    o_f: torch.Tensor,
    lse_f: torch.Tensor,
    rel_ext: int,
    save_lse_t: bool = True,
):
    """Single-doc (`[0, N]`) in-place merge of `(o_f, lse_f)` (`T_far = N - rel_ext`) into `(out[rel_ext:], lse[rel_ext:])`.

    Returns `(out, lse, lse_f_hn)` where `lse_f_hn` is `[H, T_far]` contiguous `fp32` if `save_lse_t` else `None`.
    """
    N, H, HD = out.shape
    t_far = N - int(rel_ext)
    if t_far <= 0:
        lse_f_hn = lse[rel_ext:].t().contiguous() if save_lse_t else None
        return out, lse, lse_f_hn
    if not (_can_triton(out) and HD in (32, 64, 128, 256) and out.stride(2) == 1 and o_f.stride(2) == 1):
        lse_b = lse[rel_ext:]
        lse_ft = lse_f[:, :t_far].t()
        lse_t = torch.logaddexp(lse_b, lse_ft)
        wb = torch.where(lse_t == float("-inf"), 0.0, torch.exp(lse_b - lse_t))
        wf = torch.where(lse_t == float("-inf"), 0.0, torch.exp(lse_ft - lse_t))
        o_m = out[rel_ext:].float() * wb[..., None] + o_f.float() * wf[..., None]
        out[rel_ext:] = o_m.to(out.dtype)
        lse[rel_ext:] = lse_t
        lse_f_hn = lse_t.t().contiguous() if save_lse_t else None
        return out, lse, lse_f_hn

    BM = 16 if HD >= 128 else 32
    lse_f_hn = torch.empty((H, t_far), dtype=torch.float32, device=out.device) if save_lse_t else lse
    _far_merge_slice_kernel[(triton.cdiv(t_far, BM), H)](
        out, lse, o_f, lse_f, lse_f_hn,
        out.stride(0), out.stride(1), lse.stride(0), lse.stride(1),
        o_f.stride(0), o_f.stride(1), lse_f.stride(0), lse_f.stride(1),
        t_far, REL=int(rel_ext), BM=BM, HD=HD, SAVE_LSE_T=bool(save_lse_t),
        num_warps=4,
    )
    return out, lse, (lse_f_hn if save_lse_t else None)


@triton.jit
def _bwd_prep_kernel(
    DOUT, OUT, SINKS_F, LSE, DO_OUT, DELTA, DSINKS,
    sdon, sdoh, sdod, son, soh, ssn, ssh, sln, slh, N, H,
    BM: tl.constexpr, HD: tl.constexpr, WRITE_DO: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    m0 = pid_m * BM
    loc_m = tl.arange(0, BM)
    offs_m = m0 + loc_m
    offs_d = tl.arange(0, HD)
    mask_m = offs_m < N
    mask_md = mask_m[:, None]

    dout_base = DOUT + m0.to(tl.int64) * sdon + pid_h.to(tl.int64) * sdoh
    dout_v = tl.load(
        dout_base + loc_m[:, None] * sdon + offs_d[None, :] * sdod,
        mask=mask_md, other=0.0,
    )
    if WRITE_DO:
        do_q = dout_v.to(DO_OUT.dtype.element_ty)
        do_base = DO_OUT + (m0.to(tl.int64) * H + pid_h) * HD
        tl.store(
            do_base + loc_m[:, None] * (H * HD) + offs_d[None, :],
            do_q, mask=mask_md,
        )
        do_f = do_q.to(tl.float32)
    else:
        do_f = dout_v.to(tl.float32)

    out_base = OUT + m0.to(tl.int64) * son + pid_h.to(tl.int64) * soh
    out_f = tl.load(
        out_base + loc_m[:, None] * son + offs_d[None, :],
        mask=mask_md, other=0.0,
    ).to(tl.float32)
    delta = tl.sum(do_f * out_f, axis=1)
    nh_base = m0.to(tl.int64) * H + pid_h
    nh_loc = loc_m * H
    tl.store(DELTA + nh_base + nh_loc, delta, mask=mask_m)

    sf_base = SINKS_F + m0.to(tl.int64) * ssn + pid_h.to(tl.int64) * ssh
    lv_base = LSE + m0.to(tl.int64) * sln + pid_h.to(tl.int64) * slh
    sf = tl.load(sf_base + loc_m * ssn, mask=mask_m, other=0.0).to(tl.float32)
    lv = tl.load(lv_base + loc_m * sln, mask=mask_m, other=0.0).to(tl.float32)
    ds = -tl.exp(sf - lv) * delta
    tl.store(DSINKS + nh_base + nh_loc, ds.to(DSINKS.dtype.element_ty), mask=mask_m)


def bwd_prep_do_delta_dsinks(
    dout: torch.Tensor,
    out: torch.Tensor,
    sinks_f: torch.Tensor,
    lse: torch.Tensor,
    q_dtype: torch.dtype,
    s_dtype: torch.dtype,
):
    """Fused backward prep `(dout, out, sinks_f, lse) -> (do, delta, dsinks)` for all attention layers."""
    N, H, HD = out.shape
    if N == 0 or not (
        _can_triton(out)
        and dout.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and s_dtype in (torch.bfloat16, torch.float16, torch.float32)
        and HD in (32, 64, 128, 256)
        and out.stride(2) == 1
    ):
        do = dout if (dout.dtype == q_dtype and dout.is_contiguous()) else dout.to(q_dtype).contiguous()
        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = (-torch.exp(sinks_f - lse) * delta).to(s_dtype)
        return do, delta, dsinks

    need_copy = (dout.dtype != q_dtype) or (not dout.is_contiguous())
    do = torch.empty((N, H, HD), dtype=q_dtype, device=out.device) if need_copy else dout
    delta = torch.empty((N, H), dtype=torch.float32, device=out.device)
    dsinks = torch.empty((N, H), dtype=s_dtype, device=out.device)
    BM = 16 if HD >= 128 else 32
    _bwd_prep_kernel[(triton.cdiv(N, BM), H)](
        dout, out, sinks_f, lse, do, delta, dsinks,
        dout.stride(0), dout.stride(1), dout.stride(2),
        out.stride(0), out.stride(1),
        sinks_f.stride(0), sinks_f.stride(1),
        lse.stride(0), lse.stride(1),
        N, H, BM=BM, HD=HD, WRITE_DO=need_copy,
        num_warps=4,
    )
    return do, delta, dsinks


@triton.jit
def _far_grad_add3_kernel(
    DQ, DK, DV, DQ_F, DK_F, DV_F, DOC_START, DOC_END,
    sqn, sqh, skn, skh, sqfn, sqfh, skfn, skfh, sds, sde,
    N, H: tl.constexpr, KV: tl.constexpr, REL: tl.constexpr, BM: tl.constexpr, HD: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    m0 = pid_m * BM
    loc_m = tl.arange(0, BM)
    offs_m = m0 + loc_m
    mask_m = offs_m < N
    offs_d = tl.arange(0, HD)

    if pid_c < H:
        ds = tl.load(DOC_START + m0.to(tl.int64) * sds + loc_m * sds, mask=mask_m, other=N).to(tl.int32)
        q_m = mask_m & ((offs_m - ds) >= REL)
        if tl.sum(q_m.to(tl.int32), axis=0) == 0:
            return
        mask_qd = q_m[:, None]
        dq_base = DQ + m0.to(tl.int64) * sqn + pid_c * sqh
        dqf_base = DQ_F + m0.to(tl.int64) * sqfn + pid_c * sqfh
        a = tl.load(dq_base + loc_m[:, None] * sqn + offs_d[None, :], mask=mask_qd, other=0.0).to(tl.float32)
        b = tl.load(dqf_base + loc_m[:, None] * sqfn + offs_d[None, :], mask=mask_qd, other=0.0).to(tl.float32)
        tl.store(dq_base + loc_m[:, None] * sqn + offs_d[None, :], (a + b).to(DQ.dtype.element_ty), mask=mask_qd)
    else:
        de = tl.load(DOC_END + m0.to(tl.int64) * sde + loc_m * sde, mask=mask_m, other=0).to(tl.int32)
        kv_m = mask_m & ((tl.minimum(de, N) - offs_m) > REL)
        if tl.sum(kv_m.to(tl.int32), axis=0) == 0:
            return
        mask_kd = kv_m[:, None]
        kv_idx = pid_c - H
        if kv_idx < KV:
            dk_base = DK + m0.to(tl.int64) * skn + kv_idx * skh
            dkf_base = DK_F + m0.to(tl.int64) * skfn + kv_idx * skfh
            a = tl.load(dk_base + loc_m[:, None] * skn + offs_d[None, :], mask=mask_kd, other=0.0).to(tl.float32)
            b = tl.load(dkf_base + loc_m[:, None] * skfn + offs_d[None, :], mask=mask_kd, other=0.0).to(tl.float32)
            tl.store(dk_base + loc_m[:, None] * skn + offs_d[None, :], (a + b).to(DK.dtype.element_ty), mask=mask_kd)
        else:
            v_idx = kv_idx - KV
            dv_base = DV + m0.to(tl.int64) * skn + v_idx * skh
            dvf_base = DV_F + m0.to(tl.int64) * skfn + v_idx * skfh
            a = tl.load(dv_base + loc_m[:, None] * skn + offs_d[None, :], mask=mask_kd, other=0.0).to(tl.float32)
            b = tl.load(dvf_base + loc_m[:, None] * skfn + offs_d[None, :], mask=mask_kd, other=0.0).to(tl.float32)
            tl.store(dv_base + loc_m[:, None] * skn + offs_d[None, :], (a + b).to(DV.dtype.element_ty), mask=mask_kd)


def far_inplace_grad_add_3(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    dq_f: torch.Tensor,
    dk_f: torch.Tensor,
    dv_f: torch.Tensor,
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
    rel_ext: int,
):
    """Single-launch masked in-place `(dq += dq_f, dk += dk_f, dv += dv_f)` (`0.0 ULP` vs `add_`)."""
    N, H, HD = dq.shape
    KV = dk.shape[1]
    if N == 0:
        return dq, dk, dv
    if not (
        _can_triton(dq)
        and dq.dtype == dk.dtype == dv.dtype == dq_f.dtype == dk_f.dtype == dv_f.dtype
        and HD in (32, 64, 128, 256)
        and dq.stride(2) == 1 and dk.stride(2) == 1 and dv.stride(2) == 1
        and dq_f.stride(2) == 1 and dk_f.stride(2) == 1 and dv_f.stride(2) == 1
        and dk.stride(0) == dv.stride(0) and dk.stride(1) == dv.stride(1)
        and dk_f.stride(0) == dv_f.stride(0) and dk_f.stride(1) == dv_f.stride(1)
    ):
        idx = torch.arange(N, device=doc_start.device, dtype=torch.int32)
        q_m = (idx - doc_start.to(torch.int32)) >= int(rel_ext)
        kv_m = (doc_end.to(torch.int32).clamp(max=N) - idx) > int(rel_ext)
        if bool(q_m.any()):
            dq[q_m] = dq[q_m] + dq_f[q_m].to(dq.dtype)
        if bool(kv_m.any()):
            dk[kv_m] = dk[kv_m] + dk_f[kv_m].to(dk.dtype)
            dv[kv_m] = dv[kv_m] + dv_f[kv_m].to(dv.dtype)
        return dq, dk, dv

    BM = 16 if HD >= 128 else 32
    _far_grad_add3_kernel[(triton.cdiv(N, BM), H + 2 * KV)](
        dq, dk, dv, dq_f, dk_f, dv_f, doc_start, doc_end,
        dq.stride(0), dq.stride(1), dk.stride(0), dk.stride(1),
        dq_f.stride(0), dq_f.stride(1), dk_f.stride(0), dk_f.stride(1),
        doc_start.stride(0), doc_end.stride(0),
        N, H=H, KV=KV, REL=int(rel_ext), BM=BM, HD=HD,
        num_warps=4,
    )
    return dq, dk, dv


@triton.jit
def _far_slice_grad_add3_kernel(
    DQ, DK, DV, DQ_F, DK_F, DV_F,
    sqn, sqh, skn, skh, sqfn, sqfh, skfn, skfh,
    T_FAR, H: tl.constexpr, KV: tl.constexpr, REL: tl.constexpr, BM: tl.constexpr, HD: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    t0 = pid_m * BM
    loc_t = tl.arange(0, BM)
    offs_t = t0 + loc_t
    mask_td = (offs_t < T_FAR)[:, None]
    offs_d = tl.arange(0, HD)

    if pid_c < H:
        dq_base = DQ + (t0 + REL).to(tl.int64) * sqn + pid_c * sqh
        dqf_base = DQ_F + t0.to(tl.int64) * sqfn + pid_c * sqfh
        a = tl.load(dq_base + loc_t[:, None] * sqn + offs_d[None, :], mask=mask_td, other=0.0).to(tl.float32)
        b = tl.load(dqf_base + loc_t[:, None] * sqfn + offs_d[None, :], mask=mask_td, other=0.0).to(tl.float32)
        tl.store(dq_base + loc_t[:, None] * sqn + offs_d[None, :], (a + b).to(DQ.dtype.element_ty), mask=mask_td)
    else:
        kv_idx = pid_c - H
        if kv_idx < KV:
            dk_base = DK + t0.to(tl.int64) * skn + kv_idx * skh
            dkf_base = DK_F + t0.to(tl.int64) * skfn + kv_idx * skfh
            a = tl.load(dk_base + loc_t[:, None] * skn + offs_d[None, :], mask=mask_td, other=0.0).to(tl.float32)
            b = tl.load(dkf_base + loc_t[:, None] * skfn + offs_d[None, :], mask=mask_td, other=0.0).to(tl.float32)
            tl.store(dk_base + loc_t[:, None] * skn + offs_d[None, :], (a + b).to(DK.dtype.element_ty), mask=mask_td)
        else:
            v_idx = kv_idx - KV
            dv_base = DV + t0.to(tl.int64) * skn + v_idx * skh
            dvf_base = DV_F + t0.to(tl.int64) * skfn + v_idx * skfh
            a = tl.load(dv_base + loc_t[:, None] * skn + offs_d[None, :], mask=mask_td, other=0.0).to(tl.float32)
            b = tl.load(dvf_base + loc_t[:, None] * skfn + offs_d[None, :], mask=mask_td, other=0.0).to(tl.float32)
            tl.store(dv_base + loc_t[:, None] * skn + offs_d[None, :], (a + b).to(DV.dtype.element_ty), mask=mask_td)


def far_slice_grad_add_3(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    dq_f: torch.Tensor,
    dk_f: torch.Tensor,
    dv_f: torch.Tensor,
    rel_ext: int,
):
    """Single-doc (`[0, N]`) single-launch `(dq[rel_ext:] += dq_f, dk[:-rel_ext] += dk_f, dv[:-rel_ext] += dv_f)`."""
    N, H, HD = dq.shape
    KV = dk.shape[1]
    t_far = N - int(rel_ext)
    if t_far <= 0:
        return dq, dk, dv
    if not (
        _can_triton(dq)
        and dq.dtype == dk.dtype == dv.dtype == dq_f.dtype == dk_f.dtype == dv_f.dtype
        and HD in (32, 64, 128, 256)
        and dq.stride(2) == 1 and dk.stride(2) == 1 and dv.stride(2) == 1
        and dq_f.stride(2) == 1 and dk_f.stride(2) == 1 and dv_f.stride(2) == 1
        and dk.stride(0) == dv.stride(0) and dk.stride(1) == dv.stride(1)
        and dk_f.stride(0) == dv_f.stride(0) and dk_f.stride(1) == dv_f.stride(1)
    ):
        dq[rel_ext:].add_(dq_f.to(dq.dtype))
        dk[:-rel_ext].add_(dk_f.to(dk.dtype))
        dv[:-rel_ext].add_(dv_f.to(dv.dtype))
        return dq, dk, dv

    BM = 16 if HD >= 128 else 32
    _far_slice_grad_add3_kernel[(triton.cdiv(t_far, BM), H + 2 * KV)](
        dq, dk, dv, dq_f, dk_f, dv_f,
        dq.stride(0), dq.stride(1), dk.stride(0), dk.stride(1),
        dq_f.stride(0), dq_f.stride(1), dk_f.stride(0), dk_f.stride(1),
        t_far, H=H, KV=KV, REL=int(rel_ext), BM=BM, HD=HD,
        num_warps=4,
    )
    return dq, dk, dv
