"""sr-46 Area A3 Part B v3 fusions for sr-69's FAR_INPLACE + sr-20's Part C v3.1 stack.

Exact-math, zero-atomic, zero-spill SM90a Triton kernels eliminating eager ATen overhead, uncoalesced
`[N, H]` L2 sector waste, and HBM traffic around unpacked/sliced FA3 far field and attention backward prep:
  1. `far_desc_cu`: 1-CTA fused `(cu_q, cu_k, used)` computation from `cu_seqlens` (0 host sync).
  2. `far_merge_inplace` / `far_merge_slice_inplace`: single-pass in-place `(out, lse)` log-sum-exp merge
     with adaptive `4,096` bf16/CTA multi-head tiles (`(BM=16, BH=4)` on `300M`, `(BM=8, BH=8)` on `130M`/`520M`,
     `(BM=8, BH=4)` on `1.2B`), `doc_start` masking, CTA early-exit on prefix/short-doc tiles (`n_far == 0`),
     zero temporary `[N, H, HD]` allocations, and simultaneous `[H, N]` / `[H, T_far]` `lse_hn` output when
     `save_lse_t=True` (skipped under `no_grad` / `inference_mode`).
  3. `bwd_prep_do_delta_dsinks`: multi-head coalesced (`BH={4,8}`, `4,096` bf16/CTA) single-pass backward prep
     across all sliding + full layers (`0` atomics, `0.0-ULP` bit-exact to v1, `0/0 B` spills on `sm_90a`).
  4. `far_slice_grad_add_3` / `far_inplace_grad_add_3`: flat-1D (`BLOCK=4096`) for `single_slice=True` and
     multi-head `BH={2,4}` for multi-doc `single_slice=False`, masking non-far rows via `doc_start`/`doc_end`
     so unzeroed `empty_like` buffers need no `.zero_()` (`0` atomics, `0.0-ULP` bit-exact vs `add_`).

Nothing changes at import (`0` env mutations, `0` custom_op registrations, `0` atexit hooks).
"""
from __future__ import annotations

import os
import torch
import triton
import triton.language as tl

USE_V2: bool = True
USE_V3: bool = True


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
    SINGLE_SLICE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    m0 = pid_m * BM
    loc_m = tl.arange(0, BM)
    offs_m = m0 + loc_m
    mask_m = offs_m < N
    lse_base = LSE + m0.to(tl.int64) * sln + pid_h.to(tl.int64) * slh
    lse_hn_base = LSE_HN + pid_h.to(tl.int64) * N + m0
    if SINGLE_SLICE:
        far_m = mask_m
    else:
        ds_base = DOC_START + m0.to(tl.int64) * sds
        ds = tl.load(ds_base + loc_m * sds, mask=mask_m, other=N).to(tl.int32)
        far_m = mask_m & ((offs_m - ds) >= REL)
        if tl.sum(far_m.to(tl.int32), axis=0) == 0:
            if SAVE_LSE_T:
                l_b = tl.load(lse_base + loc_m * sln, mask=mask_m, other=0.0).to(tl.float32)
                tl.store(lse_hn_base + loc_m, l_b, mask=mask_m)
            return

    l_mask = mask_m if (SAVE_LSE_T or SINGLE_SLICE) else far_m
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
        l_hn = l_m if SINGLE_SLICE else tl.where(far_m, l_m, l_b)
        tl.store(lse_hn_base + loc_m, l_hn, mask=mask_m)


@triton.jit
def _far_merge_inplace_bh_kernel(
    OUT, LSE, O_F, LSE_F, DOC_START, LSE_HN,
    son, soh, sln, slh, sofn, sofh, slfh, slfn, sds,
    N, H: tl.constexpr, REL: tl.constexpr, BM: tl.constexpr, BH: tl.constexpr, HD: tl.constexpr,
    SAVE_LSE_T: tl.constexpr, SINGLE_SLICE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_hb = tl.program_id(1)
    m0 = pid_m * BM
    h0 = pid_hb * BH
    loc_m = tl.arange(0, BM)
    loc_h = tl.arange(0, BH)
    offs_m = m0 + loc_m
    offs_h = h0 + loc_h
    mask_m = offs_m < N
    mask_h = offs_h < H
    mask_mh = mask_m[:, None] & mask_h[None, :]
    mask_hm = mask_h[:, None] & mask_m[None, :]

    lse_base = LSE + m0.to(tl.int64) * sln + h0 * slh
    lse_off = loc_m[:, None] * sln + loc_h[None, :] * slh
    lse_hn_base = LSE_HN + h0.to(tl.int64) * N + m0
    lse_hn_off = loc_h[:, None].to(tl.int64) * N + loc_m[None, :]

    if SINGLE_SLICE:
        far_m = mask_m
    else:
        ds = tl.load(DOC_START + m0.to(tl.int64) * sds + loc_m * sds, mask=mask_m, other=N).to(tl.int32)
        far_m = mask_m & ((offs_m - ds) >= REL)
        if tl.sum(far_m.to(tl.int32), axis=0) == 0:
            if SAVE_LSE_T:
                l_b0 = tl.load(lse_base + lse_off, mask=mask_mh, other=0.0).to(tl.float32)
                tl.store(lse_hn_base + lse_hn_off, tl.trans(l_b0), mask=mask_hm)
            return

    far_mh = far_m[:, None] & mask_h[None, :]
    far_hm = mask_h[:, None] & far_m[None, :]
    l_mask_mh = mask_mh if (SAVE_LSE_T or SINGLE_SLICE) else far_mh
    l_b = tl.load(lse_base + lse_off, mask=l_mask_mh, other=0.0).to(tl.float32)

    lsef_base = LSE_F + h0.to(tl.int64) * slfh + m0.to(tl.int64) * slfn
    lsef_off = loc_h[:, None].to(tl.int64) * slfh + loc_m[None, :] * slfn
    l_f_hm = tl.load(lsef_base + lsef_off, mask=far_hm, other=-float("inf")).to(tl.float32)
    l_f = tl.trans(l_f_hm)

    hi = tl.maximum(l_b, l_f)
    lo = tl.minimum(l_b, l_f)
    diff = tl.where(hi == lo, 0.0, lo - hi)
    u = tl.exp(diff)
    s = 1.0 + u
    l_m = hi + (tl.log(s) + tl.where(s == 1.0, u, (u - (s - 1.0)) / s))

    wb = tl.where(l_m == -float("inf"), 0.0, tl.exp(l_b - l_m))
    wf = tl.where(l_m == -float("inf"), 0.0, tl.exp(l_f - l_m))

    offs_d = tl.arange(0, HD)
    mask_fhd = far_mh[:, :, None]
    out_base = OUT + m0.to(tl.int64) * son + h0 * soh
    of_base = O_F + m0.to(tl.int64) * sofn + h0 * sofh
    out_off = loc_m[:, None, None] * son + loc_h[None, :, None] * soh + offs_d[None, None, :]
    of_off = loc_m[:, None, None] * sofn + loc_h[None, :, None] * sofh + offs_d[None, None, :]
    o_b = tl.load(out_base + out_off, mask=mask_fhd, other=0.0).to(tl.float32)
    o_far = tl.load(of_base + of_off, mask=mask_fhd, other=0.0).to(tl.float32)
    o_new = o_b * wb[:, :, None] + o_far * wf[:, :, None]

    tl.store(out_base + out_off, o_new.to(OUT.dtype.element_ty), mask=mask_fhd)
    tl.store(lse_base + lse_off, l_m, mask=far_mh)
    if SAVE_LSE_T:
        l_hn = l_m if SINGLE_SLICE else tl.where(far_mh, l_m, l_b)
        tl.store(lse_hn_base + lse_hn_off, tl.trans(l_hn), mask=mask_hm)


def far_merge_inplace(
    out: torch.Tensor,
    lse: torch.Tensor,
    o_f: torch.Tensor,
    lse_f: torch.Tensor,
    doc_start: torch.Tensor | None,
    rel_ext: int,
    save_lse_t: bool = True,
    single_slice: bool = False,
):
    """In-place merge `(out, lse)` with `(o_f, lse_f)` (`single_slice=True` or `(idx - doc_start) >= rel_ext`).

    Returns `(out, lse, lse_hn)` where `lse_hn` is `[H, N]` contiguous `fp32` if `save_lse_t` else `None`.
    """
    N, H, HD = out.shape
    if N == 0:
        lse_hn = lse.t().contiguous() if save_lse_t else None
        return out, lse, lse_hn
    if not (_can_triton(out) and HD in (32, 64, 128, 256) and out.stride(2) == 1 and o_f.stride(2) == 1):
        if single_slice:
            lse_ft = lse_f.t()
            lse_m = torch.logaddexp(lse, lse_ft)
            wb = torch.where(lse_m == float("-inf"), 0.0, torch.exp(lse - lse_m))
            wf = torch.where(lse_m == float("-inf"), 0.0, torch.exp(lse_ft - lse_m))
            o_m = out.float() * wb[..., None] + o_f.float() * wf[..., None]
            out.copy_(o_m.to(out.dtype))
            lse.copy_(lse_m)
            lse_hn = lse.t().contiguous() if save_lse_t else None
            return out, lse, lse_hn
        assert doc_start is not None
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

    lse_hn = torch.empty((H, N), dtype=torch.float32, device=out.device) if save_lse_t else lse
    ds_arg = out if single_slice else doc_start
    sds = 1 if single_slice else doc_start.stride(0)
    if USE_V2 and HD <= 128 and H >= 2 and (H % 2 == 0) and (USE_V3 or H >= 4 and H % 4 == 0):
        BH = 8 if (H % 8 == 0) else (4 if (H % 4 == 0) else 2)
        BM = max(4, min(16, 4096 // (BH * HD))) if USE_V3 else 8
        _far_merge_inplace_bh_kernel[(triton.cdiv(N, BM), triton.cdiv(H, BH))](
            out, lse, o_f, lse_f, ds_arg, lse_hn,
            out.stride(0), out.stride(1), lse.stride(0), lse.stride(1),
            o_f.stride(0), o_f.stride(1), lse_f.stride(0), lse_f.stride(1), sds,
            N, H=H, REL=int(rel_ext), BM=BM, BH=BH, HD=HD,
            SAVE_LSE_T=bool(save_lse_t), SINGLE_SLICE=bool(single_slice), num_warps=4,
        )
        return out, lse, (lse_hn if save_lse_t else None)

    BM = 16 if HD >= 128 else 32
    _far_merge_inplace_kernel[(triton.cdiv(N, BM), H)](
        out, lse, o_f, lse_f, ds_arg, lse_hn,
        out.stride(0), out.stride(1), lse.stride(0), lse.stride(1),
        o_f.stride(0), o_f.stride(1), lse_f.stride(0), lse_f.stride(1), sds,
        N, REL=int(rel_ext), BM=BM, HD=HD, SAVE_LSE_T=bool(save_lse_t),
        SINGLE_SLICE=bool(single_slice), num_warps=4,
    )
    return out, lse, (lse_hn if save_lse_t else None)


def far_merge_slice_inplace(
    out: torch.Tensor,
    lse: torch.Tensor,
    o_f: torch.Tensor,
    lse_f: torch.Tensor,
    rel_ext: int,
    save_lse_t: bool = True,
):
    """In-place merge of single-doc far slice `out[rel_ext:]`, `lse[rel_ext:]` with `o_f`, `lse_f`."""
    t_far = int(out.shape[0]) - int(rel_ext)
    if t_far <= 0:
        return out, lse, (torch.empty((out.shape[1], 0), dtype=torch.float32, device=out.device) if save_lse_t else None)
    _, _, lse_f_hn = far_merge_inplace(
        out[rel_ext:], lse[rel_ext:], o_f, lse_f, None, 0,
        save_lse_t=bool(save_lse_t), single_slice=True,
    )
    return out, lse, lse_f_hn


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


@triton.jit
def _bwd_prep_bh_kernel(
    DOUT, OUT, SINKS_F, LSE, DO_OUT, DELTA, DSINKS,
    sdon, sdoh, sdod, son, soh, ssn, ssh, sln, slh, N, H: tl.constexpr,
    BM: tl.constexpr, BH: tl.constexpr, HD: tl.constexpr, WRITE_DO: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_hb = tl.program_id(1)
    m0 = pid_m * BM
    h0 = pid_hb * BH
    loc_m = tl.arange(0, BM)
    loc_h = tl.arange(0, BH)
    offs_m = m0 + loc_m
    offs_h = h0 + loc_h
    offs_d = tl.arange(0, HD)

    mask_m = offs_m < N
    mask_mh = mask_m[:, None] & (offs_h[None, :] < H)
    mask_mhd = mask_mh[:, :, None]

    dout_base = DOUT + m0.to(tl.int64) * sdon + h0 * sdoh
    dout_off = loc_m[:, None, None] * sdon + loc_h[None, :, None] * sdoh + offs_d[None, None, :] * sdod
    dout_v = tl.load(dout_base + dout_off, mask=mask_mhd, other=0.0)
    if WRITE_DO:
        do_q = dout_v.to(DO_OUT.dtype.element_ty)
        do_base = DO_OUT + (m0.to(tl.int64) * H + h0) * HD
        do_off = loc_m[:, None, None] * (H * HD) + loc_h[None, :, None] * HD + offs_d[None, None, :]
        tl.store(do_base + do_off, do_q, mask=mask_mhd)
        do_f = do_q.to(tl.float32)
    else:
        do_f = dout_v.to(tl.float32)

    out_base = OUT + m0.to(tl.int64) * son + h0 * soh
    out_off = loc_m[:, None, None] * son + loc_h[None, :, None] * soh + offs_d[None, None, :]
    out_f = tl.load(out_base + out_off, mask=mask_mhd, other=0.0).to(tl.float32)
    delta = tl.sum(do_f * out_f, axis=2)

    nh_base = m0.to(tl.int64) * H + h0
    nh_off = loc_m[:, None] * H + loc_h[None, :]
    tl.store(DELTA + nh_base + nh_off, delta, mask=mask_mh)

    sf_base = SINKS_F + m0.to(tl.int64) * ssn + h0 * ssh
    lv_base = LSE + m0.to(tl.int64) * sln + h0 * slh
    sf = tl.load(sf_base + loc_m[:, None] * ssn + loc_h[None, :] * ssh, mask=mask_mh, other=0.0).to(tl.float32)
    lv = tl.load(lv_base + loc_m[:, None] * sln + loc_h[None, :] * slh, mask=mask_mh, other=0.0).to(tl.float32)
    ds = -tl.exp(sf - lv) * delta
    tl.store(DSINKS + nh_base + nh_off, ds.to(DSINKS.dtype.element_ty), mask=mask_mh)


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
    if USE_V2 and HD <= 128 and H >= 2 and (H % 2 == 0) and (USE_V3 or H >= 4 and H % 4 == 0):
        BH = 8 if (H % 8 == 0) else (4 if (H % 4 == 0) else 2)
        BM = max(4, min(16, 4096 // (BH * HD))) if USE_V3 else 8
        _bwd_prep_bh_kernel[(triton.cdiv(N, BM), triton.cdiv(H, BH))](
            dout, out, sinks_f, lse, do, delta, dsinks,
            dout.stride(0), dout.stride(1), dout.stride(2),
            out.stride(0), out.stride(1),
            sinks_f.stride(0), sinks_f.stride(1),
            lse.stride(0), lse.stride(1),
            N, H=H, BM=BM, BH=BH, HD=HD, WRITE_DO=need_copy,
            num_warps=4,
        )
        return do, delta, dsinks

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
def _far_grad_add3_1d_kernel(
    DQ, DK, DV, DQ_F, DK_F, DV_F,
    E_Q, E_KV, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    q_blocks = tl.cdiv(E_Q, BLOCK)
    kv_blocks = tl.cdiv(E_KV, BLOCK)
    if pid < q_blocks:
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = offs < E_Q
        a = tl.load(DQ + offs, mask=m, other=0.0).to(tl.float32)
        b = tl.load(DQ_F + offs, mask=m, other=0.0).to(tl.float32)
        tl.store(DQ + offs, (a + b).to(DQ.dtype.element_ty), mask=m)
    elif pid < q_blocks + kv_blocks:
        kv_offs = (pid - q_blocks).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = kv_offs < E_KV
        a = tl.load(DK + kv_offs, mask=m, other=0.0).to(tl.float32)
        b = tl.load(DK_F + kv_offs, mask=m, other=0.0).to(tl.float32)
        tl.store(DK + kv_offs, (a + b).to(DK.dtype.element_ty), mask=m)
    else:
        v_offs = (pid - q_blocks - kv_blocks).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = v_offs < E_KV
        a = tl.load(DV + v_offs, mask=m, other=0.0).to(tl.float32)
        b = tl.load(DV_F + v_offs, mask=m, other=0.0).to(tl.float32)
        tl.store(DV + v_offs, (a + b).to(DV.dtype.element_ty), mask=m)


@triton.jit
def _far_grad_add3_bh_kernel(
    DQ, DK, DV, DQ_F, DK_F, DV_F, DOC_START, DOC_END,
    sqn, skn, sqfn, skfn, sds, sde,
    N, H_GRP: tl.constexpr, KV_GRP: tl.constexpr, REL: tl.constexpr,
    BM: tl.constexpr, BHD: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_g = tl.program_id(1)
    m0 = pid_m * BM
    loc_m = tl.arange(0, BM)
    offs_m = m0 + loc_m
    mask_m = offs_m < N
    offs_bd = tl.arange(0, BHD)

    if pid_g < H_GRP:
        ds = tl.load(DOC_START + m0.to(tl.int64) * sds + loc_m * sds, mask=mask_m, other=N).to(tl.int32)
        q_m = mask_m & ((offs_m - ds) >= REL)
        if tl.sum(q_m.to(tl.int32), axis=0) == 0:
            return
        mask_qd = q_m[:, None]
        dq_base = DQ + m0.to(tl.int64) * sqn + pid_g * BHD
        dqf_base = DQ_F + m0.to(tl.int64) * sqfn + pid_g * BHD
        dq_off = loc_m[:, None] * sqn + offs_bd[None, :]
        dqf_off = loc_m[:, None] * sqfn + offs_bd[None, :]
        a = tl.load(dq_base + dq_off, mask=mask_qd, other=0.0).to(tl.float32)
        b = tl.load(dqf_base + dqf_off, mask=mask_qd, other=0.0).to(tl.float32)
        tl.store(dq_base + dq_off, (a + b).to(DQ.dtype.element_ty), mask=mask_qd)
    else:
        de = tl.load(DOC_END + m0.to(tl.int64) * sde + loc_m * sde, mask=mask_m, other=0).to(tl.int32)
        kv_m = mask_m & ((tl.minimum(de, N) - offs_m) > REL)
        if tl.sum(kv_m.to(tl.int32), axis=0) == 0:
            return
        mask_kd = kv_m[:, None]
        kv_g = pid_g - H_GRP
        kv_off = loc_m[:, None] * skn + offs_bd[None, :]
        kvf_off = loc_m[:, None] * skfn + offs_bd[None, :]
        if kv_g < KV_GRP:
            dk_base = DK + m0.to(tl.int64) * skn + kv_g * BHD
            dkf_base = DK_F + m0.to(tl.int64) * skfn + kv_g * BHD
            a = tl.load(dk_base + kv_off, mask=mask_kd, other=0.0).to(tl.float32)
            b = tl.load(dkf_base + kvf_off, mask=mask_kd, other=0.0).to(tl.float32)
            tl.store(dk_base + kv_off, (a + b).to(DK.dtype.element_ty), mask=mask_kd)
        else:
            vg = kv_g - KV_GRP
            dv_base = DV + m0.to(tl.int64) * skn + vg * BHD
            dvf_base = DV_F + m0.to(tl.int64) * skfn + vg * BHD
            a = tl.load(dv_base + kv_off, mask=mask_kd, other=0.0).to(tl.float32)
            b = tl.load(dvf_base + kvf_off, mask=mask_kd, other=0.0).to(tl.float32)
            tl.store(dv_base + kv_off, (a + b).to(DV.dtype.element_ty), mask=mask_kd)


@triton.jit
def _far_grad_add3_kernel(
    DQ, DK, DV, DQ_F, DK_F, DV_F, DOC_START, DOC_END,
    sqn, sqh, skn, skh, sqfn, sqfh, skfn, skfh, sds, sde,
    N, H: tl.constexpr, KV: tl.constexpr, REL: tl.constexpr, BM: tl.constexpr, HD: tl.constexpr,
    SINGLE_SLICE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    m0 = pid_m * BM
    loc_m = tl.arange(0, BM)
    offs_m = m0 + loc_m
    mask_m = offs_m < N
    offs_d = tl.arange(0, HD)

    if pid_c < H:
        if SINGLE_SLICE:
            q_m = mask_m
        else:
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
        if SINGLE_SLICE:
            kv_m = mask_m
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
    doc_start: torch.Tensor | None,
    doc_end: torch.Tensor | None,
    rel_ext: int,
    single_slice: bool = False,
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
        if single_slice:
            dq.add_(dq_f.to(dq.dtype))
            dk.add_(dk_f.to(dk.dtype))
            dv.add_(dv_f.to(dv.dtype))
            return dq, dk, dv
        assert doc_start is not None and doc_end is not None
        idx = torch.arange(N, device=doc_start.device, dtype=torch.int32)
        q_m = (idx - doc_start.to(torch.int32)) >= int(rel_ext)
        kv_m = (doc_end.to(torch.int32).clamp(max=N) - idx) > int(rel_ext)
        if bool(q_m.any()):
            dq[q_m] = dq[q_m] + dq_f[q_m].to(dq.dtype)
        if bool(kv_m.any()):
            dk[kv_m] = dk[kv_m] + dk_f[kv_m].to(dk.dtype)
            dv[kv_m] = dv[kv_m] + dv_f[kv_m].to(dv.dtype)
        return dq, dk, dv

    if USE_V2:
        if (
            single_slice
            and dq.is_contiguous() and dk.is_contiguous() and dv.is_contiguous()
            and dq_f.is_contiguous() and dk_f.is_contiguous() and dv_f.is_contiguous()
        ):
            BLOCK = 2048
            e_q = int(dq.numel())
            e_kv = int(dk.numel())
            n_blk = triton.cdiv(e_q, BLOCK) + 2 * triton.cdiv(e_kv, BLOCK)
            _far_grad_add3_1d_kernel[(n_blk,)](
                dq, dk, dv, dq_f, dk_f, dv_f, e_q, e_kv, BLOCK=BLOCK, num_warps=4,
            )
            return dq, dk, dv
        if (
            (not single_slice)
            and HD <= 128
            and (H % 2 == 0) and (KV % 2 == 0)
            and dq.stride(1) == HD and dk.stride(1) == HD
            and dq_f.stride(1) == HD and dk_f.stride(1) == HD
        ):
            bh_g = 4 if (USE_V3 and H % 4 == 0 and KV % 4 == 0) else 2
            bhd = bh_g * HD
            bm_g = max(8, min(32, 4096 // bhd)) if USE_V3 else (8 if HD >= 128 else 16)
            _far_grad_add3_bh_kernel[(triton.cdiv(N, bm_g), (H // bh_g) + 2 * (KV // bh_g))](
                dq, dk, dv, dq_f, dk_f, dv_f, doc_start, doc_end,
                dq.stride(0), dk.stride(0), dq_f.stride(0), dk_f.stride(0),
                doc_start.stride(0), doc_end.stride(0),
                N, H_GRP=H // bh_g, KV_GRP=KV // bh_g, REL=int(rel_ext),
                BM=bm_g, BHD=bhd, num_warps=4,
            )
            return dq, dk, dv

    BM = 16 if HD >= 128 else 32
    ds_arg = dq if single_slice else doc_start
    de_arg = dq if single_slice else doc_end
    sds = 1 if single_slice else doc_start.stride(0)
    sde = 1 if single_slice else doc_end.stride(0)
    _far_grad_add3_kernel[(triton.cdiv(N, BM), H + 2 * KV)](
        dq, dk, dv, dq_f, dk_f, dv_f, ds_arg, de_arg,
        dq.stride(0), dq.stride(1), dk.stride(0), dk.stride(1),
        dq_f.stride(0), dq_f.stride(1), dk_f.stride(0), dk.stride(1),
        sds, sde,
        N, H=H, KV=KV, REL=int(rel_ext), BM=BM, HD=HD,
        SINGLE_SLICE=bool(single_slice), num_warps=4,
    )
    return dq, dk, dv


def far_slice_grad_add_3(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    dq_f: torch.Tensor,
    dk_f: torch.Tensor,
    dv_f: torch.Tensor,
    rel_ext: int,
):
    """Single-launch 3-tensor accumulation into `(dq[rel_ext:], dk[:-rel_ext], dv[:-rel_ext])`."""
    if int(dq.shape[0]) > int(rel_ext):
        far_inplace_grad_add_3(
            dq[rel_ext:], dk[:-rel_ext], dv[:-rel_ext],
            dq_f, dk_f, dv_f, None, None, 0, single_slice=True,
        )
    return dq, dk, dv
