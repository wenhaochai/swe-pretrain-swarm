"""A8 Part C (`sr-26`): Exact-Math SM90 Triton Optimizer Elementwise Kernels (`sr26_optim_elem.py`).

Eliminates the 456..609 per-step tiny elementwise/pack/unpack/norm/AdamH/clip launches in
`ShardedInklingMuonH.step()` (`optim_zero1.py`) and `mtp_opt` (`train.py`) across all 4 ladder shapes
(`130M`, `300M`, `520M`, `1.2B`) at exact IEEE-754 FP32 / FP64 precision:

  1. `MuonPackUnpackPlan`:
     - Single-launch SM90 `64x64` tile-transposing multi-matrix gradient pack (`BF16`/`FP32`,
       strided/transposed/None + padded tail zeroing -> canonical `[d_out, d_in]` FP32 `g_tot_buf`)
       using an L1-resident `[N_slots + 1]` cumulative tile-offset binary search (`< 1.5 KiB`,
       zero `7 MB` `TILE_MAP` HBM read) and a cached `(data_ptr, stride)` fast-path (`0` H2D copies
       in steady state).
     - Single-launch SM90 `64x64` multi-matrix parameter unpack (`w_act_tot` -> mixed `FP32`/`BF16`
       contiguous or `.t()` parameter tensors).
     - Supports both full-optimizer execution and per-bucket (`bucket_id`) execution for Part A
       (`a8_bwd_overlap.py` reverse-layer backward streaming).

  2. `MultiShardSqSumPlan` & `fused_valid_sq_sum` / `gnorm_and_clip_from_sq`:
     - Single-pass IEEE-FP32 reduction across valid prefixes of post-`ReduceScatter(AVG)` Muon
       shards (`0` temporary `.square()` or `valid_mask` HBM allocations; deterministic 2-stage sum),
       plus 1-CTA scalar `(gnorm, clip_coef)` computation replacing ATen clamp/div chains.

  3. `AdamHShardedWorkspace` (`part1`, `part2`):
     - 1-row-per-CTA SM90 `RowEq-AdamH` Part 1 (`D <= 2048` held in registers; loop fallback for
       `D > 2048`) fusing `g * clip`, in-place `mu`/`nu` lerp, bias-corrected `u`, register-only
       `r_row = ||W[:, :s_eq]||_2` `RowEq` update, and exact IEEE-754 `tl.float64` `(u_sq, wu_dot, w_sq)`
       reduction in 1 HBM pass.
     - Exact `tl.float64` global Frobenius sphere (`head_wd == 0`) / FBall (`head_wd > 0`) retraction
       + 1-pass `head_sh` (`FP32`) and `head_out_sh` (`BF16`/`FP32`) write.

  4. `fold_surface_rows_inplace_(weight, rows)`:
     - Exploits DualSurface projection idempotence `rows[rows[i, j], j] == rows[i, j]` (`P^2 = P`)
       to fold `[D//2 : D]` non-owner slices in-place in 1 Triton launch (`0` touches to `[0 : D//2]`
       or pure-owner rows, `0` temporary allocations, `0.0 ULP` bit-exact, `inference_mode` safe).

  5. `FusedFlatAdamEngine`:
     - Fused deterministic 1- or 2-slice L2 grad-norm + clip-coef kernel (`0` `adam_flat_buf` /
       `mtp_flat_buf` mutation writes) + single-launch flat-slab IEEE-FP32 Adam/AdamW kernel across
       contiguous `embed.weight` (`wd = emb_wd`) and 152..300 `non_2d` tensors (`wd = 0.0`).
     - Self-healing view binding into `torch.optim.Adam`/`AdamW.state`: preserves `rank_state_dict()`,
       `load_rank_state_dict()`, `reset_from_model()`, and `export_folded_eval_state_dict()` 100%
       schema- and tensor-identically.
"""
from __future__ import annotations

import array
import os
from typing import Sequence

import torch
import torch.distributed as dist

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


def _use_triton_for_device(dev: torch.device) -> bool:
    if not _HAS_TRITON:
        return False
    if dev.type == "cuda":
        return True
    return dev.type == "cpu" and os.environ.get("TRITON_INTERPRET") == "1"


# ==============================================================================
# 1. SM90 Multi-Matrix Pack & Unpack Kernels (`64x64` Transpose + L1 Prefix Search)
# ==============================================================================

if _HAS_TRITON:

    @triton.jit
    def _sr26_pack_grads_kernel(
        GRAD_META_ptr,   # *int64 [n_slots, 4]: (grad_ptr:16, row_s:8, 1, flags: bit0=is_bf16, bit1=need_trans)
        SLOT_META_ptr,   # *int64 [n_slots, 4]: (dst_ptr:16, d_out, d_in:8, n_n)
        TILE_OFFS_ptr,   # *int32 [n_slots + 1]: cumulative tile offsets
        slot_base,       # int32: starting slot index (0 for full, bucket_lo for Part A bucket)
        n_slots,         # int32: number of slots in this launch (<= 1024)
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        base_tile = tl.load(TILE_OFFS_ptr + slot_base)
        abs_tile = base_tile + pid

        lo = slot_base
        hi = slot_base + n_slots
        for _ in tl.static_range(10):
            mid = (lo + hi) >> 1
            v = tl.load(TILE_OFFS_ptr + mid)
            cond = v <= abs_tile
            lo = tl.where(cond, mid, lo)
            hi = tl.where(cond, hi, mid)

        slot = lo
        tile_id = abs_tile - tl.load(TILE_OFFS_ptr + slot)

        sm_base = SLOT_META_ptr + slot * 4
        dst_ptr_i64 = tl.multiple_of(tl.load(sm_base + 0), 16)
        d_out = tl.multiple_of(tl.load(sm_base + 1).to(tl.int32), 8)
        d_in = tl.multiple_of(tl.load(sm_base + 2).to(tl.int32), 8)
        n_n = tl.load(sm_base + 3).to(tl.int32)

        pid_m = tile_id // n_n
        pid_n = tile_id - pid_m * n_n

        rm = pid_m * BLOCK_M + tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M)
        rn = pid_n * BLOCK_N + tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_N), BLOCK_N), BLOCK_N)
        dst_mask = (rm[:, None] < d_out) & (rn[None, :] < d_in)
        dst_offs = rm[:, None].to(tl.int64) * d_in.to(tl.int64) + rn[None, :].to(tl.int64)
        dst_ptr = tl.multiple_of(dst_ptr_i64.to(tl.pointer_type(tl.float32)), 16)

        gm_base = GRAD_META_ptr + slot * 4
        g_ptr_raw = tl.load(gm_base + 0)
        if g_ptr_raw == 0:
            tl.store(dst_ptr + dst_offs, tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32), mask=dst_mask)
            return
        g_ptr_i64 = tl.multiple_of(g_ptr_raw, 16)

        row_s = tl.multiple_of(tl.load(gm_base + 1), 8)
        flags = tl.load(gm_base + 3).to(tl.int32)
        is_bf16 = (flags & 1) != 0
        need_trans = (flags & 2) != 0

        if need_trans:
            tr_r = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            tr_c = pid_m * BLOCK_M + tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M)
            src_mask = (tr_r[:, None] < d_in) & (tr_c[None, :] < d_out)
            src_offs = tr_r[:, None].to(tl.int64) * row_s + tr_c[None, :].to(tl.int64)
            if is_bf16:
                p_bf = tl.multiple_of(g_ptr_i64.to(tl.pointer_type(tl.bfloat16)), 16)
                raw = tl.load(p_bf + src_offs, mask=src_mask, other=0.0).to(tl.float32)
            else:
                p_fp = tl.multiple_of(g_ptr_i64.to(tl.pointer_type(tl.float32)), 16)
                raw = tl.load(p_fp + src_offs, mask=src_mask, other=0.0)
            tl.store(dst_ptr + dst_offs, tl.trans(raw), mask=dst_mask)
        else:
            src_offs = rm[:, None].to(tl.int64) * row_s + rn[None, :].to(tl.int64)
            if is_bf16:
                p_bf = tl.multiple_of(g_ptr_i64.to(tl.pointer_type(tl.bfloat16)), 16)
                tile = tl.load(p_bf + src_offs, mask=dst_mask, other=0.0).to(tl.float32)
            else:
                p_fp = tl.multiple_of(g_ptr_i64.to(tl.pointer_type(tl.float32)), 16)
                tile = tl.load(p_fp + src_offs, mask=dst_mask, other=0.0)
            tl.store(dst_ptr + dst_offs, tile, mask=dst_mask)

    @triton.jit
    def _sr26_pack_grads_generic_kernel(
        GRAD_META_ptr,
        SLOT_META_ptr,
        TILE_OFFS_ptr,
        slot_base,
        n_slots,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        base_tile = tl.load(TILE_OFFS_ptr + slot_base)
        abs_tile = base_tile + pid

        lo = slot_base
        hi = slot_base + n_slots
        for _ in tl.static_range(10):
            mid = (lo + hi) >> 1
            v = tl.load(TILE_OFFS_ptr + mid)
            cond = v <= abs_tile
            lo = tl.where(cond, mid, lo)
            hi = tl.where(cond, hi, mid)

        slot = lo
        tile_id = abs_tile - tl.load(TILE_OFFS_ptr + slot)

        sm_base = SLOT_META_ptr + slot * 4
        dst_ptr_i64 = tl.load(sm_base + 0)
        d_out = tl.load(sm_base + 1).to(tl.int32)
        d_in = tl.load(sm_base + 2).to(tl.int32)
        n_n = tl.load(sm_base + 3).to(tl.int32)

        pid_m = tile_id // n_n
        pid_n = tile_id - pid_m * n_n

        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        dst_mask = (rm[:, None] < d_out) & (rn[None, :] < d_in)
        dst_offs = rm[:, None].to(tl.int64) * d_in.to(tl.int64) + rn[None, :].to(tl.int64)
        dst_ptr = dst_ptr_i64.to(tl.pointer_type(tl.float32))

        gm_base = GRAD_META_ptr + slot * 4
        g_ptr_i64 = tl.load(gm_base + 0)
        if g_ptr_i64 == 0:
            tl.store(dst_ptr + dst_offs, tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32), mask=dst_mask)
            return

        s0 = tl.load(gm_base + 1)
        s1 = tl.load(gm_base + 2)
        flags = tl.load(gm_base + 3).to(tl.int32)
        is_bf16 = (flags & 1) != 0
        is_trans = (flags & 2) != 0

        if is_trans:
            src_mask = (rn[:, None] < d_in) & (rm[None, :] < d_out)
            src_offs = rn[:, None].to(tl.int64) * s0 + rm[None, :].to(tl.int64) * s1
            if is_bf16:
                p_bf = g_ptr_i64.to(tl.pointer_type(tl.bfloat16))
                raw = tl.load(p_bf + src_offs, mask=src_mask, other=0.0).to(tl.float32)
            else:
                p_fp = g_ptr_i64.to(tl.pointer_type(tl.float32))
                raw = tl.load(p_fp + src_offs, mask=src_mask, other=0.0)
            tile = tl.trans(raw)
        else:
            src_offs = rm[:, None].to(tl.int64) * s0 + rn[None, :].to(tl.int64) * s1
            if is_bf16:
                p_bf = g_ptr_i64.to(tl.pointer_type(tl.bfloat16))
                tile = tl.load(p_bf + src_offs, mask=dst_mask, other=0.0).to(tl.float32)
            else:
                p_fp = g_ptr_i64.to(tl.pointer_type(tl.float32))
                tile = tl.load(p_fp + src_offs, mask=dst_mask, other=0.0)

        tl.store(dst_ptr + dst_offs, tile, mask=dst_mask)

    @triton.jit
    def _sr26_unpack_params_kernel(
        UNPACK_META_ptr,  # *int64 [n_params, 8]: (dst_ptr:16, row_s:8, 1, src_ptr:16, d_out, d_in:8, n_n, flags)
        TILE_OFFS_ptr,    # *int32 [n_params + 1]
        param_base,       # int32
        n_params,         # int32 (<= 1024)
        SRC_IS_BF16: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        base_tile = tl.load(TILE_OFFS_ptr + param_base)
        abs_tile = base_tile + pid

        lo = param_base
        hi = param_base + n_params
        for _ in tl.static_range(10):
            mid = (lo + hi) >> 1
            v = tl.load(TILE_OFFS_ptr + mid)
            cond = v <= abs_tile
            lo = tl.where(cond, mid, lo)
            hi = tl.where(cond, hi, mid)

        pi = lo
        tile_id = abs_tile - tl.load(TILE_OFFS_ptr + pi)

        um_base = UNPACK_META_ptr + pi * 8
        dst_ptr_i64 = tl.multiple_of(tl.load(um_base + 0), 16)
        row_s = tl.multiple_of(tl.load(um_base + 1), 8)
        src_ptr_i64 = tl.multiple_of(tl.load(um_base + 3), 16)
        d_out = tl.multiple_of(tl.load(um_base + 4).to(tl.int32), 8)
        d_in = tl.multiple_of(tl.load(um_base + 5).to(tl.int32), 8)
        n_n = tl.load(um_base + 6).to(tl.int32)
        flags = tl.load(um_base + 7).to(tl.int32)

        pid_m = tile_id // n_n
        pid_n = tile_id - pid_m * n_n

        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_N), BLOCK_N), BLOCK_N)
        src_mask = (rm[:, None] < d_out) & (rn[None, :] < d_in)
        src_offs = rm[:, None].to(tl.int64) * d_in.to(tl.int64) + rn[None, :].to(tl.int64)

        if SRC_IS_BF16:
            p_src = tl.multiple_of(src_ptr_i64.to(tl.pointer_type(tl.bfloat16)), 16)
            tile = tl.load(p_src + src_offs, mask=src_mask, other=0.0).to(tl.float32)
        else:
            p_src = tl.multiple_of(src_ptr_i64.to(tl.pointer_type(tl.float32)), 16)
            tile = tl.load(p_src + src_offs, mask=src_mask, other=0.0)

        dst_is_bf16 = (flags & 1) != 0
        need_trans = (flags & 2) != 0

        if need_trans:
            tile_t = tl.trans(tile)
            tr_r = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            tr_c = pid_m * BLOCK_M + tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M)
            dst_mask = (tr_r[:, None] < d_in) & (tr_c[None, :] < d_out)
            dst_offs = tr_r[:, None].to(tl.int64) * row_s + tr_c[None, :].to(tl.int64)
            if dst_is_bf16:
                p_dst_bf = tl.multiple_of(dst_ptr_i64.to(tl.pointer_type(tl.bfloat16)), 16)
                tl.store(p_dst_bf + dst_offs, tile_t.to(tl.bfloat16), mask=dst_mask)
            else:
                p_dst_fp = tl.multiple_of(dst_ptr_i64.to(tl.pointer_type(tl.float32)), 16)
                tl.store(p_dst_fp + dst_offs, tile_t, mask=dst_mask)
        else:
            dst_offs = rm[:, None].to(tl.int64) * row_s + rn[None, :].to(tl.int64)
            if dst_is_bf16:
                p_dst_bf2 = tl.multiple_of(dst_ptr_i64.to(tl.pointer_type(tl.bfloat16)), 16)
                tl.store(p_dst_bf2 + dst_offs, tile.to(tl.bfloat16), mask=src_mask)
            else:
                p_dst_fp2 = tl.multiple_of(dst_ptr_i64.to(tl.pointer_type(tl.float32)), 16)
                tl.store(p_dst_fp2 + dst_offs, tile, mask=src_mask)

    @triton.jit
    def _sr26_unpack_params_generic_kernel(
        UNPACK_META_ptr,
        TILE_OFFS_ptr,
        param_base,
        n_params,
        SRC_IS_BF16: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        base_tile = tl.load(TILE_OFFS_ptr + param_base)
        abs_tile = base_tile + pid

        lo = param_base
        hi = param_base + n_params
        for _ in tl.static_range(10):
            mid = (lo + hi) >> 1
            v = tl.load(TILE_OFFS_ptr + mid)
            cond = v <= abs_tile
            lo = tl.where(cond, mid, lo)
            hi = tl.where(cond, hi, mid)

        pi = lo
        tile_id = abs_tile - tl.load(TILE_OFFS_ptr + pi)

        um_base = UNPACK_META_ptr + pi * 8
        dst_ptr_i64 = tl.load(um_base + 0)
        ds0 = tl.load(um_base + 1)
        ds1 = tl.load(um_base + 2)
        src_ptr_i64 = tl.load(um_base + 3)
        d_out = tl.load(um_base + 4).to(tl.int32)
        d_in = tl.load(um_base + 5).to(tl.int32)
        n_n = tl.load(um_base + 6).to(tl.int32)
        flags = tl.load(um_base + 7).to(tl.int32)

        pid_m = tile_id // n_n
        pid_n = tile_id - pid_m * n_n

        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        src_mask = (rm[:, None] < d_out) & (rn[None, :] < d_in)
        src_offs = rm[:, None].to(tl.int64) * d_in.to(tl.int64) + rn[None, :].to(tl.int64)

        if SRC_IS_BF16:
            p_src = src_ptr_i64.to(tl.pointer_type(tl.bfloat16))
            tile = tl.load(p_src + src_offs, mask=src_mask, other=0.0).to(tl.float32)
        else:
            p_src = src_ptr_i64.to(tl.pointer_type(tl.float32))
            tile = tl.load(p_src + src_offs, mask=src_mask, other=0.0)

        dst_is_bf16 = (flags & 1) != 0
        is_trans = (flags & 2) != 0

        if is_trans:
            tile_t = tl.trans(tile)
            dst_mask = (rn[:, None] < d_in) & (rm[None, :] < d_out)
            dst_offs = rn[:, None].to(tl.int64) * ds0 + rm[None, :].to(tl.int64) * ds1
            if dst_is_bf16:
                p_dst_bf = dst_ptr_i64.to(tl.pointer_type(tl.bfloat16))
                tl.store(p_dst_bf + dst_offs, tile_t.to(tl.bfloat16), mask=dst_mask)
            else:
                p_dst_fp = dst_ptr_i64.to(tl.pointer_type(tl.float32))
                tl.store(p_dst_fp + dst_offs, tile_t, mask=dst_mask)
        else:
            dst_offs = rm[:, None].to(tl.int64) * ds0 + rn[None, :].to(tl.int64) * ds1
            if dst_is_bf16:
                p_dst_bf2 = dst_ptr_i64.to(tl.pointer_type(tl.bfloat16))
                tl.store(p_dst_bf2 + dst_offs, tile.to(tl.bfloat16), mask=src_mask)
            else:
                p_dst_fp2 = dst_ptr_i64.to(tl.pointer_type(tl.float32))
                tl.store(p_dst_fp2 + dst_offs, tile, mask=src_mask)


# ==============================================================================
# 2. Single-Pass Multi-Shard Deterministic FP32 `sq_sum` + Scalar `gnorm/clip`
# ==============================================================================

if _HAS_TRITON:

    @triton.jit
    def _sr26_multi_sq_sum_stage1_kernel(
        SHARD_META_ptr,  # *int64 [n_shards, 2]: (ptr_i64, valid_len)
        BLK_OFFS_ptr,    # *int32 [n_shards + 1]
        PARTIALS_ptr,    # *fp32 [total_blocks]
        shard_base,      # int32
        n_shards,        # int32 (<= 32)
        IS_BF16: tl.constexpr,
        PTR_ALIGN16: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        base_blk = tl.load(BLK_OFFS_ptr + shard_base)
        abs_blk = base_blk + pid

        lo = shard_base
        hi = shard_base + n_shards
        for _ in tl.static_range(6):
            mid = (lo + hi) >> 1
            v = tl.load(BLK_OFFS_ptr + mid)
            cond = v <= abs_blk
            lo = tl.where(cond, mid, lo)
            hi = tl.where(cond, hi, mid)

        sh = lo
        local_blk = abs_blk - tl.load(BLK_OFFS_ptr + sh)
        ptr_i64 = tl.load(SHARD_META_ptr + sh * 2 + 0)
        valid_len = tl.load(SHARD_META_ptr + sh * 2 + 1)

        if PTR_ALIGN16:
            r = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK), BLOCK), BLOCK)
            offs = local_blk.to(tl.int64) * BLOCK + r.to(tl.int64)
            p_al = tl.multiple_of(ptr_i64, 16)
            if (local_blk.to(tl.int64) + 1) * BLOCK <= valid_len:
                if IS_BF16:
                    p = tl.multiple_of(p_al.to(tl.pointer_type(tl.bfloat16)), 16)
                    x = tl.load(p + offs).to(tl.float32)
                else:
                    p = tl.multiple_of(p_al.to(tl.pointer_type(tl.float32)), 16)
                    x = tl.load(p + offs)
            else:
                mask = offs < valid_len
                if IS_BF16:
                    p = tl.multiple_of(p_al.to(tl.pointer_type(tl.bfloat16)), 16)
                    x = tl.load(p + offs, mask=mask, other=0.0).to(tl.float32)
                else:
                    p = tl.multiple_of(p_al.to(tl.pointer_type(tl.float32)), 16)
                    x = tl.load(p + offs, mask=mask, other=0.0)
        else:
            offs = local_blk.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
            mask = offs < valid_len
            if IS_BF16:
                p = ptr_i64.to(tl.pointer_type(tl.bfloat16))
                x = tl.load(p + offs, mask=mask, other=0.0).to(tl.float32)
            else:
                p = ptr_i64.to(tl.pointer_type(tl.float32))
                x = tl.load(p + offs, mask=mask, other=0.0)
        sq = tl.sum(x * x, axis=0)
        tl.store(PARTIALS_ptr + pid, sq)

    @triton.jit
    def _sr26_sq_sum_stage2_kernel(
        PARTIALS_ptr,    # *fp32 [n_blocks]
        n_blocks,        # int32
        SQ_OUT_ptr,      # *fp32 [1]
        GNORM_OUT_ptr,   # *fp32 [1] (used if WRITE_CLIP)
        CLIP_OUT_ptr,    # *fp32 [1] (used if WRITE_CLIP)
        mgn,             # fp32
        ACCUMULATE: tl.constexpr,
        WRITE_CLIP: tl.constexpr,
        N_ITERS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for it in range(N_ITERS):
            idx = it * BLOCK + tl.arange(0, BLOCK)
            v = tl.load(PARTIALS_ptr + idx, mask=idx < n_blocks, other=0.0)
            acc += v
        tot = tl.sum(acc, axis=0)
        if ACCUMULATE:
            tot = tot + tl.load(SQ_OUT_ptr)
        tl.store(SQ_OUT_ptr, tot)
        if WRITE_CLIP:
            zero_f = tl.full([], 0.0, dtype=tl.float32)
            gn = tl.sqrt_rn(tot)
            cl = tl.minimum(tl.div_rn(zero_f + mgn, tl.maximum(gn, 1e-12)), 1.0)
            tl.store(GNORM_OUT_ptr, gn)
            tl.store(CLIP_OUT_ptr, cl)

    @triton.jit
    def _sr26_gnorm_clip_kernel(
        SQ_IN_ptr,       # *fp32 [1]
        GNORM_OUT_ptr,   # *fp32 [1]
        CLIP_OUT_ptr,    # *fp32 [1]
        mgn,             # fp32
    ):
        zero_f = tl.full([], 0.0, dtype=tl.float32)
        sq = tl.load(SQ_IN_ptr)
        gn = tl.sqrt_rn(sq)
        cl = tl.minimum(tl.div_rn(zero_f + mgn, tl.maximum(gn, 1e-12)), 1.0)
        tl.store(GNORM_OUT_ptr, gn)
        tl.store(CLIP_OUT_ptr, cl)


# ==============================================================================
# 3. Fused `lm_head` `RowEq-AdamH` Part 1 & Part 2 Kernels (Exact IEEE FP32 + FP64)
# ==============================================================================

if _HAS_TRITON:

    @triton.jit
    def _sr26_adamh_part1_row_kernel(
        W_ptr,            # *fp32 [n_rows, D]
        G_ptr,            # *fp32 or *bf16 [n_rows, D]
        MU_ptr,           # *fp32 [n_rows, D]
        NU_ptr,           # *fp32 [n_rows, D]
        U_ptr,            # *fp32 [n_rows, D]
        ROW_SCALARS_ptr,  # *fp64 [n_rows, 3]: (u_sq, wu_dot, w_sq)
        CLIP_ptr,         # *fp32 [1]
        D,                # int32
        valid_rows,       # int32
        one_m_b1,         # fp32
        one_m_b2,         # fp32
        bc1,              # fp32
        bc2,              # fp32
        eps,              # fp32
        row_eq_scale,     # fp32
        r0_priv,          # fp32
        s_eq,             # int32
        DO_ROW_EQ: tl.constexpr,
        HAS_PAD: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        N_EQ_ITERS: tl.constexpr,
        N_D_ITERS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        row_base = row.to(tl.int64) * D.to(tl.int64)
        clip = tl.load(CLIP_ptr)
        row_valid = (row < valid_rows) if HAS_PAD else True

        zero_f = tl.full([], 0.0, dtype=tl.float32)
        one_f = tl.full([], 1.0, dtype=tl.float32)
        bc1_f = zero_f + bc1
        bc2_f = zero_f + bc2
        r0_f = zero_f + r0_priv

        if SINGLE_PASS:
            cols = tl.arange(0, BLOCK_D)
            mask = cols < D
            offs = row_base + cols.to(tl.int64)

            g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32) * clip
            mu = tl.load(MU_ptr + offs, mask=mask, other=0.0)
            nu = tl.load(NU_ptr + offs, mask=mask, other=0.0)
            w = tl.load(W_ptr + offs, mask=mask, other=0.0)

            mu_new = mu + one_m_b1 * (g - mu)
            nu_new = nu + one_m_b2 * (g * g - nu)
            tl.store(MU_ptr + offs, mu_new, mask=mask)
            tl.store(NU_ptr + offs, nu_new, mask=mask)

            u = tl.div_rn(tl.div_rn(mu_new, bc1_f), tl.sqrt_rn(tl.div_rn(nu_new, bc2_f)) + eps)

            if DO_ROW_EQ:
                eq_mask = cols < s_eq
                w_priv = tl.where(eq_mask, w, 0.0)
                r_row = tl.maximum(tl.sqrt_rn(tl.sum(w_priv * w_priv, axis=0)), 1e-12)
                coef = row_eq_scale * (one_f - tl.div_rn(r0_f, r_row))
                if HAS_PAD:
                    coef = tl.where(row_valid, coef, 0.0)
                u = tl.where(eq_mask, u + w * coef, u)

            u_clean = tl.where(mask, u, 0.0)
            w_clean = tl.where(mask, w, 0.0)
            tl.store(U_ptr + offs, u_clean, mask=mask)

            u64 = u_clean.to(tl.float64)
            w64 = w_clean.to(tl.float64)
            u_sq = tl.sum(u64 * u64, axis=0)
            wu_dot = tl.sum(w64 * u64, axis=0)
            w_sq = tl.sum(w64 * w64, axis=0)
        else:
            r_sq_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
            if DO_ROW_EQ:
                for it in range(N_EQ_ITERS):
                    cols = it * BLOCK_D + tl.arange(0, BLOCK_D)
                    m_eq = cols < s_eq
                    w_chunk = tl.load(W_ptr + row_base + cols.to(tl.int64), mask=m_eq, other=0.0)
                    r_sq_acc += w_chunk * w_chunk
                r_row = tl.maximum(tl.sqrt_rn(tl.sum(r_sq_acc, axis=0)), 1e-12)
                coef = row_eq_scale * (one_f - tl.div_rn(r0_f, r_row))
                if HAS_PAD:
                    coef = tl.where(row_valid, coef, 0.0)
            else:
                coef = 0.0

            u_sq_v = tl.zeros([BLOCK_D], dtype=tl.float64)
            wu_v = tl.zeros([BLOCK_D], dtype=tl.float64)
            w_sq_v = tl.zeros([BLOCK_D], dtype=tl.float64)

            for it in range(N_D_ITERS):
                cols = it * BLOCK_D + tl.arange(0, BLOCK_D)
                mask = cols < D
                offs = row_base + cols.to(tl.int64)
                g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32) * clip
                mu = tl.load(MU_ptr + offs, mask=mask, other=0.0)
                nu = tl.load(NU_ptr + offs, mask=mask, other=0.0)
                w = tl.load(W_ptr + offs, mask=mask, other=0.0)

                mu_new = mu + one_m_b1 * (g - mu)
                nu_new = nu + one_m_b2 * (g * g - nu)
                tl.store(MU_ptr + offs, mu_new, mask=mask)
                tl.store(NU_ptr + offs, nu_new, mask=mask)

                u = tl.div_rn(tl.div_rn(mu_new, bc1_f), tl.sqrt_rn(tl.div_rn(nu_new, bc2_f)) + eps)
                if DO_ROW_EQ:
                    u = tl.where(cols < s_eq, u + w * coef, u)

                u_clean = tl.where(mask, u, 0.0)
                w_clean = tl.where(mask, w, 0.0)
                tl.store(U_ptr + offs, u_clean, mask=mask)

                u64 = u_clean.to(tl.float64)
                w64 = w_clean.to(tl.float64)
                u_sq_v += u64 * u64
                wu_v += w64 * u64
                w_sq_v += w64 * w64

            u_sq = tl.sum(u_sq_v, axis=0)
            wu_dot = tl.sum(wu_v, axis=0)
            w_sq = tl.sum(w_sq_v, axis=0)

        sc_base = ROW_SCALARS_ptr + row * 3
        tl.store(sc_base + 0, u_sq)
        tl.store(sc_base + 1, wu_dot)
        tl.store(sc_base + 2, w_sq)

    @triton.jit
    def _sr26_adamh_part1_reduce_kernel(
        ROW_SCALARS_ptr,  # *fp64 [n_rows, 3]
        OUT_SCALARS_ptr,  # *fp64 [3]
        n_rows,           # int32
        N_ITERS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        k = tl.program_id(0)
        acc = tl.zeros([BLOCK], dtype=tl.float64)
        for it in range(N_ITERS):
            r = it * BLOCK + tl.arange(0, BLOCK)
            v = tl.load(ROW_SCALARS_ptr + r * 3 + k, mask=r < n_rows, other=0.0)
            acc += v
        tl.store(OUT_SCALARS_ptr + k, tl.sum(acc, axis=0))

    @triton.jit
    def _sr26_adamh_part2_kernel(
        W_ptr,            # *fp32 [n_elem]
        U_ptr,            # *fp32 [n_elem]
        OUT_ptr,          # *bf16 or *fp32 [n_elem]
        SCALARS_ptr,      # *fp64 [3]: (u_sq, wu_dot, w_sq)
        LR_ptr,           # *fp32 [1]
        n_elem,           # int64
        head_pn_init,     # fp64
        head_wd,          # fp64
        HAS_WD: tl.constexpr,
        OUT_BF16: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # Exact `optim_zero1._adamh_sharded_part2` / `_adamh_sharded_part2_wd` FP64 retraction
        u_sq = tl.load(SCALARS_ptr + 0)
        wu_dot = tl.load(SCALARS_ptr + 1)
        w_sq = tl.load(SCALARS_ptr + 2)
        lr64 = tl.load(LR_ptr).to(tl.float64)

        min_w = tl.full([], 1e-24, dtype=tl.float64)
        min_u = tl.full([], 1e-20, dtype=tl.float64)
        one64 = tl.full([], 1.0, dtype=tl.float64)
        un = tl.sqrt(tl.maximum(u_sq, min_u))

        if HAS_WD:
            decay = one64 - lr64 * head_wd
            alpha = lr64 * head_pn_init / un
            new_sq = tl.maximum(
                decay * decay * w_sq - 2.0 * decay * alpha * wu_dot + alpha * alpha * u_sq,
                min_w,
            )
            new_n = tl.sqrt(new_sq)
            cap_sc = tl.minimum(head_pn_init / new_n, one64)
            flr_sc = tl.maximum((0.25 * head_pn_init) / new_n, one64)
            scale_f = (cap_sc * flr_sc).to(tl.float32)
            decay_f = decay.to(tl.float32)
            alpha_f = alpha.to(tl.float32)
        else:
            pn = tl.sqrt(tl.maximum(w_sq, min_w))
            alpha = lr64 * pn / un
            new_sq = tl.maximum(w_sq - 2.0 * alpha * wu_dot + alpha * alpha * u_sq, min_w)
            scale_f = (pn / tl.sqrt(new_sq)).to(tl.float32)
            decay_f = 1.0
            alpha_f = alpha.to(tl.float32)

        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_elem
        w = tl.load(W_ptr + offs, mask=mask, other=0.0)
        u = tl.load(U_ptr + offs, mask=mask, other=0.0)
        w_new = (w * decay_f - alpha_f * u) * scale_f
        tl.store(W_ptr + offs, w_new, mask=mask)
        if OUT_BF16:
            tl.store(OUT_ptr + offs, w_new.to(tl.bfloat16), mask=mask)
        else:
            tl.store(OUT_ptr + offs, w_new, mask=mask)


# ==============================================================================
# 4. In-Place `fold_surface_rows_` Kernel (`P^2 = P` Idempotent Non-Owner Tail Copy)
# ==============================================================================

if _HAS_TRITON:

    @triton.jit
    def _sr26_fold_surface_inplace_kernel(
        W_ptr,            # *bf16 or *fp32 [V, D]
        ROWS_ptr,         # *int64 [V, 3]
        D,                # int32
        s1,               # int32 (D // 2)
        s2,               # int32 (3 * D // 4)
        s3,               # int32 (7 * D // 8)
        SINGLE_PASS: tl.constexpr,
        N_ITERS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        v = tl.program_id(0).to(tl.int64)
        rb = ROWS_ptr + v * 3
        r0 = tl.load(rb + 0)
        r1 = tl.load(rb + 1)
        r2 = tl.load(rb + 2)

        # Pure-owner / special tokens need zero HBM reads or writes
        if (r0 == v) and (r1 == v) and (r2 == v):
            return

        D64 = D.to(tl.int64)
        if SINGLE_PASS:
            c = s1 + tl.arange(0, BLOCK_C)
            c_valid = c < D
            src_r = tl.where(c < s2, r0, tl.where(c < s3, r1, r2))
            need = c_valid & (src_r != v)
            c64 = c.to(tl.int64)
            val = tl.load(W_ptr + src_r * D64 + c64, mask=need)
            tl.store(W_ptr + v * D64 + c64, val, mask=need)
        else:
            for it in range(N_ITERS):
                c = s1 + it * BLOCK_C + tl.arange(0, BLOCK_C)
                c_valid = c < D
                src_r = tl.where(c < s2, r0, tl.where(c < s3, r1, r2))
                need = c_valid & (src_r != v)
                c64 = c.to(tl.int64)
                val = tl.load(W_ptr + src_r * D64 + c64, mask=need)
                tl.store(W_ptr + v * D64 + c64, val, mask=need)


# ==============================================================================
# 5. Fused Flat-Grad Norm/Clip + Multi-Tensor FP32 Adam/AdamW Kernel
# ==============================================================================

if _HAS_TRITON:

    @triton.jit
    def _sr26_flat_adamw_kernel(
        GRAD_SLAB_ptr,    # *fp32 [total_n]
        EXP_AVG_ptr,      # *fp32 [total_n]
        EXP_AVG_SQ_ptr,   # *fp32 [total_n]
        PARAM_META_ptr,   # *int64 [n_params, 4]: (param_ptr_i64, flat_off, numel, flags: bit0=is_bf16, bit1=grp1)
        TILE_OFFS_ptr,    # *int32 [n_params + 1]
        CLIPS_ptr,        # *fp32 [2]: (clip_0, clip_1)
        n_params,         # int32 (<= 1024)
        lr_0,             # fp32
        wd_0,             # fp32
        lr_1,             # fp32
        wd_1,             # fp32
        b1,               # fp32
        b2,               # fp32
        bc1,              # fp32
        bc2,              # fp32
        eps,              # fp32
        BLOCK: tl.constexpr,
        IS_VEC: tl.constexpr,
    ):
        pid = tl.program_id(0)

        # Fast path: param 0 (`embed.weight`) accounts for 96%..99.7% of all blocks!
        p0_end_tile = tl.load(TILE_OFFS_ptr + 1)
        if pid < p0_end_tile:
            pi = 0
            local_blk = pid
        else:
            lo = 1
            hi = n_params
            for _ in tl.static_range(10):
                mid = (lo + hi) >> 1
                v = tl.load(TILE_OFFS_ptr + mid)
                cond = v <= pid
                lo = tl.where(cond, mid, lo)
                hi = tl.where(cond, hi, mid)
            pi = lo
            local_blk = pid - tl.load(TILE_OFFS_ptr + pi)

        pm_base = PARAM_META_ptr + pi * 4
        p_ptr_i64 = tl.load(pm_base + 0)
        flat_off = tl.load(pm_base + 1)
        numel = tl.load(pm_base + 2)
        flags = tl.load(pm_base + 3).to(tl.int32)

        is_grp1 = (flags & 2) != 0
        clip = tl.load(CLIPS_ptr + (1 if is_grp1 else 0))

        zero_f = tl.full([], 0.0, dtype=tl.float32)
        one_f = tl.full([], 1.0, dtype=tl.float32)
        lr_f = zero_f + (lr_1 if is_grp1 else lr_0)
        wd_f = zero_f + (wd_1 if is_grp1 else wd_0)
        bc1_f = zero_f + bc1
        bc2_f = zero_f + bc2
        step_size = tl.div_rn(lr_f, bc1_f)
        inv_bc2_sqrt = tl.div_rn(one_f, tl.sqrt_rn(bc2_f))
        decay_factor = one_f - lr_f * wd_f
        is_bf16 = (flags & 1) != 0

        if IS_VEC:
            r = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK), BLOCK), BLOCK)
            local_offs = local_blk.to(tl.int64) * BLOCK + r.to(tl.int64)
            numel_al = tl.multiple_of(numel, 8)
            mask = local_offs < numel_al
            flat_al = tl.multiple_of(flat_off, 4)
            slab_offs = flat_al + local_offs

            g = tl.load(tl.multiple_of(GRAD_SLAB_ptr, 16) + slab_offs, mask=mask, other=0.0) * clip
            m = tl.load(tl.multiple_of(EXP_AVG_ptr, 16) + slab_offs, mask=mask, other=0.0)
            v = tl.load(tl.multiple_of(EXP_AVG_SQ_ptr, 16) + slab_offs, mask=mask, other=0.0)
            m_new = b1 * m + (1.0 - b1) * g
            v_new = b2 * v + (1.0 - b2) * (g * g)
            tl.store(tl.multiple_of(EXP_AVG_ptr, 16) + slab_offs, m_new, mask=mask)
            tl.store(tl.multiple_of(EXP_AVG_SQ_ptr, 16) + slab_offs, v_new, mask=mask)

            denom = tl.sqrt_rn(v_new) * inv_bc2_sqrt + eps
            p_al = tl.multiple_of(p_ptr_i64, 16)
            if is_bf16:
                p_bf = tl.multiple_of(p_al.to(tl.pointer_type(tl.bfloat16)), 16)
                p_val = tl.load(p_bf + local_offs, mask=mask, other=0.0).to(tl.float32)
                p_new = p_val * decay_factor - step_size * tl.div_rn(m_new, denom)
                tl.store(p_bf + local_offs, p_new.to(tl.bfloat16), mask=mask)
            else:
                p_fp = tl.multiple_of(p_al.to(tl.pointer_type(tl.float32)), 16)
                p_val = tl.load(p_fp + local_offs, mask=mask, other=0.0)
                p_new = p_val * decay_factor - step_size * tl.div_rn(m_new, denom)
                tl.store(p_fp + local_offs, p_new, mask=mask)
        else:
            local_offs = local_blk.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
            mask = local_offs < numel
            slab_offs = flat_off + local_offs

            g = tl.load(GRAD_SLAB_ptr + slab_offs, mask=mask, other=0.0) * clip
            m = tl.load(EXP_AVG_ptr + slab_offs, mask=mask, other=0.0)
            v = tl.load(EXP_AVG_SQ_ptr + slab_offs, mask=mask, other=0.0)
            m_new = b1 * m + (1.0 - b1) * g
            v_new = b2 * v + (1.0 - b2) * (g * g)
            tl.store(EXP_AVG_ptr + slab_offs, m_new, mask=mask)
            tl.store(EXP_AVG_SQ_ptr + slab_offs, v_new, mask=mask)

            denom = tl.sqrt_rn(v_new) * inv_bc2_sqrt + eps
            if is_bf16:
                p_bf = p_ptr_i64.to(tl.pointer_type(tl.bfloat16))
                p_val = tl.load(p_bf + local_offs, mask=mask, other=0.0).to(tl.float32)
                p_new = p_val * decay_factor - step_size * tl.div_rn(m_new, denom)
                tl.store(p_bf + local_offs, p_new.to(tl.bfloat16), mask=mask)
            else:
                p_fp = p_ptr_i64.to(tl.pointer_type(tl.float32))
                p_val = tl.load(p_fp + local_offs, mask=mask, other=0.0)
                p_new = p_val * decay_factor - step_size * tl.div_rn(m_new, denom)
                tl.store(p_fp + local_offs, p_new, mask=mask)


# ==============================================================================
# Python Plans / Engines / Drop-in Helpers
# ==============================================================================


def _bump_param_versions(params: Sequence[torch.Tensor]) -> None:
    """Increment `TensorImpl::version_counter_` in one C++ call (`0` GPU kernels, pointer-invariant)
    after raw-pointer Triton stores so version-keyed caches (`Area A6/A7/A12`) never read stale weights.
    """
    if params and not params[0].is_inference():
        torch._C._increment_version(params)


def _mark_opt_model_dirty(opt) -> None:
    mdl = getattr(opt, "model", None)
    if mdl is not None:
        mdl._ws_dirty = True


def _build_fast_runs(
    fast_flags: Sequence[bool],
    tile_offs: Sequence[int],
    lo: int,
    hi: int,
) -> tuple[tuple[int, int, int, bool], ...]:
    """Splits `[lo, hi)` into maximal `(sub_lo, sub_hi, n_tiles, is_fast)` runs."""
    if lo >= hi:
        return ()
    runs: list[tuple[int, int, int, bool]] = []
    cur_lo = lo
    cur_fast = bool(fast_flags[lo])
    for idx in range(lo + 1, hi):
        f = bool(fast_flags[idx])
        if f != cur_fast:
            nt = int(tile_offs[idx] - tile_offs[cur_lo])
            if nt > 0:
                runs.append((cur_lo, idx, nt, cur_fast))
            cur_lo = idx
            cur_fast = f
    nt_last = int(tile_offs[hi] - tile_offs[cur_lo])
    if nt_last > 0:
        runs.append((cur_lo, hi, nt_last, cur_fast))
    return tuple(runs)


def _canon_2d_meta(
    ptr: int, s0: int, s1: int, is_bf16: bool, is_tr: bool, d_out: int, d_in: int
) -> tuple[int, int, int, int, bool]:
    """Canonicalizes 2D row-major (`s1==1`) or col-major (`s0==1`) metadata for SM90 `v4` pack/unpack."""
    if ptr == 0:
        return 0, 0, 0, 0, (d_out % 8 == 0) and (d_in % 8 == 0)
    bf_bit = 1 if is_bf16 else 0
    if s1 == 1:
        need_tr = bool(is_tr)
        row_s = int(s0)
        ok = (ptr % 16 == 0) and (d_out % 8 == 0) and (d_in % 8 == 0) and (row_s % 8 == 0)
        return ptr, row_s, 1, bf_bit | (2 if need_tr else 0), ok
    if s0 == 1:
        need_tr = not bool(is_tr)
        row_s = int(s1)
        ok = (ptr % 16 == 0) and (d_out % 8 == 0) and (d_in % 8 == 0) and (row_s % 8 == 0)
        return ptr, row_s, 1, bf_bit | (2 if need_tr else 0), ok
    return ptr, int(s0), int(s1), bf_bit | (2 if is_tr else 0), False


class MuonPackUnpackPlan:
    """Single-launch multi-matrix grad pack & param unpack plan (full + per-bucket)."""

    BLOCK_M = 64
    BLOCK_N = 64

    def __init__(
        self,
        muon_params: list[torch.nn.Parameter],
        is_transposed: list[bool],
        groups: dict[tuple[int, int], list[int]],
        padded_idx: dict[tuple[int, int], list[int]],
        g_tot_buf: dict[tuple[int, int], torch.Tensor],
        w_act_tot: dict[tuple[int, int], torch.Tensor],
        act_dtype: torch.dtype,
        device: torch.device,
        bucket_ranges: list[tuple[int, int]] | None = None,
    ):
        self.muon_params = muon_params
        self.is_transposed = is_transposed
        self.groups = groups
        self.padded_idx = padded_idx
        self.g_tot_buf = g_tot_buf
        self.w_act_tot = w_act_tot
        self.act_dtype = act_dtype
        self.device = device
        self.use_triton = _use_triton_for_device(device)

        bm, bn = self.BLOCK_M, self.BLOCK_N
        slot_params: list[torch.nn.Parameter | None] = []
        slot_trans: list[bool] = []
        slot_shapes: list[tuple[int, int]] = []
        slot_dst_fast: list[bool] = []
        slot_meta_rows: list[list[int]] = []
        pack_tile_offs: list[int] = [0]
        param_loc: list[tuple[tuple[int, int], int] | None] = [None] * len(muon_params)

        for key, valid_idx_list in groups.items():
            d_out, d_in = key
            n_m = (d_out + bm - 1) // bm
            n_n = (d_in + bn - 1) // bn
            n_tiles = n_m * n_n
            cnt = len(valid_idx_list)
            p_idxs = padded_idx[key]
            buf_k = g_tot_buf[key]
            for pos, idx in enumerate(p_idxs):
                dst_ptr = int(buf_k[pos].data_ptr())
                slot_meta_rows.append([dst_ptr, d_out, d_in, n_n])
                slot_shapes.append((d_out, d_in))
                slot_dst_fast.append((dst_ptr % 16 == 0) and (d_out % 8 == 0) and (d_in % 8 == 0))
                pack_tile_offs.append(pack_tile_offs[-1] + n_tiles)
                # Positions `pos >= cnt` are ZeRO-1 tail padding (`g_tot_buf[key][cnt:].zero_()`)
                if pos >= cnt or idx < 0:
                    slot_params.append(None)
                    slot_trans.append(False)
                else:
                    slot_params.append(muon_params[idx])
                    slot_trans.append(bool(is_transposed[idx]))
                    param_loc[idx] = (key, pos)

        self.n_slots = len(slot_params)
        self.total_pack_tiles = pack_tile_offs[-1]
        assert self.n_slots <= 1024, f"n_slots={self.n_slots} exceeds 1024 binary-search bound"

        self._slot_params = slot_params
        self._slot_trans = slot_trans
        self._slot_shapes = slot_shapes
        self._slot_dst_fast = slot_dst_fast
        self._slot_fast_ok = list(slot_dst_fast)
        self._all_pack_fast = all(slot_dst_fast)
        self._param_loc = param_loc
        self._bucket_ranges = bucket_ranges or [(0, self.n_slots)]

        if self.use_triton and self.n_slots > 0:
            self._slot_meta_gpu = torch.tensor(slot_meta_rows, dtype=torch.int64, device=device)
            self._pack_tile_offs_cpu = pack_tile_offs
            self._pack_tile_offs_gpu = torch.tensor(pack_tile_offs, dtype=torch.int32, device=device)
            self._grad_meta_cpu = torch.zeros(
                (self.n_slots, 4), dtype=torch.int64, pin_memory=(device.type == "cuda")
            )
            self._grad_meta_gpu = torch.zeros((self.n_slots, 4), dtype=torch.int64, device=device)
            self._last_grad_sig: tuple | None = None

            self._unpack_tile_offs_cpu: list[int] = [0]
            for pi in range(len(muon_params)):
                loc = param_loc[pi]
                assert loc is not None
                d_out, d_in = loc[0]
                n_tiles = ((d_out + bm - 1) // bm) * ((d_in + bn - 1) // bn)
                self._unpack_tile_offs_cpu.append(self._unpack_tile_offs_cpu[-1] + n_tiles)
            self.total_unpack_tiles = self._unpack_tile_offs_cpu[-1]
            assert len(muon_params) <= 1024
            self._unpack_tile_offs_gpu = torch.tensor(self._unpack_tile_offs_cpu, dtype=torch.int32, device=device)
            self._unpack_meta_gpu: torch.Tensor | None = None
            self._last_unpack_sig: tuple | None = None
            self._unpack_fast_ok: list[bool] = [True] * len(muon_params)
            self._all_unpack_fast: bool = True
            self._refresh_unpack_meta()

    def _refresh_unpack_meta(self) -> None:
        sig = (
            tuple((int(p.data_ptr()), int(p.stride(0)), int(p.stride(1))) for p in self.muon_params),
            tuple(int(self.w_act_tot[k].data_ptr()) for k in self.groups),
        )
        if sig == self._last_unpack_sig and self._unpack_meta_gpu is not None:
            return
        bn = self.BLOCK_N
        rows: list[list[int]] = []
        fast_flags: list[bool] = []
        for pi, p in enumerate(self.muon_params):
            loc = self._param_loc[pi]
            assert loc is not None
            key, pos = loc
            d_out, d_in = key
            n_n = (d_in + bn - 1) // bn
            src_t = self.w_act_tot[key][pos]
            src_ptr = int(src_t.data_ptr())
            c_ptr, ms0, ms1, flags, ok = _canon_2d_meta(
                int(p.data_ptr()),
                int(p.stride(0)),
                int(p.stride(1)),
                p.dtype == torch.bfloat16,
                bool(self.is_transposed[pi]),
                d_out,
                d_in,
            )
            fast_flags.append(ok and (src_ptr % 16 == 0))
            rows.append([c_ptr, ms0, ms1, src_ptr, d_out, d_in, n_n, flags])
        self._unpack_fast_ok = fast_flags
        self._all_unpack_fast = all(fast_flags)
        t_cpu = torch.tensor(rows, dtype=torch.int64)
        if self._unpack_meta_gpu is None:
            self._unpack_meta_gpu = t_cpu.to(device=self.device)
        else:
            self._unpack_meta_gpu.copy_(t_cpu, non_blocking=(self.device.type == "cuda"))
        self._last_unpack_sig = sig

    def _update_grad_meta(self) -> None:
        sig = tuple(
            (0, 0, 0, 0)
            if p.grad is None
            else (int(p.grad.data_ptr()), int(p.grad.stride(0)), int(p.grad.stride(1)), 1 if p.grad.dtype == torch.bfloat16 else 0)
            for p in self.muon_params
        )
        if sig == self._last_grad_sig:
            return
        flat = array.array("q", [0]) * (self.n_slots * 4)
        bf16_dt = torch.bfloat16
        slot_params = self._slot_params
        slot_trans = self._slot_trans
        slot_shapes = self._slot_shapes
        slot_dst_fast = self._slot_dst_fast
        slot_fast_ok = list(slot_dst_fast)
        for s in range(self.n_slots):
            p = slot_params[s]
            if p is None:
                continue
            pg = p.grad
            if pg is None:
                continue
            d_out, d_in = slot_shapes[s]
            c_ptr, ms0, ms1, flags, ok = _canon_2d_meta(
                int(pg.data_ptr()),
                int(pg.stride(0)),
                int(pg.stride(1)),
                pg.dtype == bf16_dt,
                slot_trans[s],
                d_out,
                d_in,
            )
            slot_fast_ok[s] = slot_dst_fast[s] and ok
            b = s * 4
            flat[b] = c_ptr
            flat[b + 1] = ms0
            flat[b + 2] = ms1
            flat[b + 3] = flags
        self._slot_fast_ok = slot_fast_ok
        self._all_pack_fast = all(slot_fast_ok)
        mv = memoryview(self._grad_meta_cpu.numpy()).cast("b")
        mv[:] = memoryview(flat).cast("b")
        self._grad_meta_gpu.copy_(self._grad_meta_cpu, non_blocking=(self.device.type == "cuda"))
        self._last_grad_sig = sig

    def pack_grads(self, bucket_id: int | None = None) -> None:
        if self.n_slots == 0:
            return
        if not self.use_triton:
            raise RuntimeError("MuonPackUnpackPlan.pack_grads called without Triton")
        self._update_grad_meta()
        if bucket_id is None:
            s_lo, s_hi = 0, self.n_slots
        else:
            s_lo, s_hi = self._bucket_ranges[bucket_id]
        n_sl = s_hi - s_lo
        n_tiles = self._pack_tile_offs_cpu[s_hi] - self._pack_tile_offs_cpu[s_lo]
        if n_sl <= 0 or n_tiles <= 0:
            return
        if self._all_pack_fast:
            _sr26_pack_grads_kernel[(n_tiles,)](
                self._grad_meta_gpu,
                self._slot_meta_gpu,
                self._pack_tile_offs_gpu,
                s_lo,
                n_sl,
                BLOCK_M=self.BLOCK_M,
                BLOCK_N=self.BLOCK_N,
                num_warps=8,
            )
            return
        for r_lo, r_hi, r_tiles, r_fast in _build_fast_runs(self._slot_fast_ok, self._pack_tile_offs_cpu, s_lo, s_hi):
            kern = _sr26_pack_grads_kernel if r_fast else _sr26_pack_grads_generic_kernel
            kern[(r_tiles,)](
                self._grad_meta_gpu,
                self._slot_meta_gpu,
                self._pack_tile_offs_gpu,
                r_lo,
                r_hi - r_lo,
                BLOCK_M=self.BLOCK_M,
                BLOCK_N=self.BLOCK_N,
                num_warps=8,
            )

    def unpack_params(self, param_range: tuple[int, int] | None = None, *, _bump_version: bool = True) -> None:
        n_all = len(self.muon_params)
        if n_all == 0:
            return
        if not self.use_triton:
            raise RuntimeError("MuonPackUnpackPlan.unpack_params called without Triton")
        self._refresh_unpack_meta()
        p_lo, p_hi = (0, n_all) if param_range is None else param_range
        n_p = p_hi - p_lo
        n_tiles = self._unpack_tile_offs_cpu[p_hi] - self._unpack_tile_offs_cpu[p_lo]
        if n_p <= 0 or n_tiles <= 0:
            return
        src_is_bf16 = (next(iter(self.w_act_tot.values())).dtype == torch.bfloat16) if self.w_act_tot else (self.act_dtype == torch.bfloat16)
        if self._all_unpack_fast:
            _sr26_unpack_params_kernel[(n_tiles,)](
                self._unpack_meta_gpu,
                self._unpack_tile_offs_gpu,
                p_lo,
                n_p,
                SRC_IS_BF16=src_is_bf16,
                BLOCK_M=self.BLOCK_M,
                BLOCK_N=self.BLOCK_N,
                num_warps=8,
            )
            if _bump_version:
                _bump_param_versions(self.muon_params if param_range is None else self.muon_params[p_lo:p_hi])
            return
        for r_lo, r_hi, r_tiles, r_fast in _build_fast_runs(self._unpack_fast_ok, self._unpack_tile_offs_cpu, p_lo, p_hi):
            kern = _sr26_unpack_params_kernel if r_fast else _sr26_unpack_params_generic_kernel
            kern[(r_tiles,)](
                self._unpack_meta_gpu,
                self._unpack_tile_offs_gpu,
                r_lo,
                r_hi - r_lo,
                SRC_IS_BF16=src_is_bf16,
                BLOCK_M=self.BLOCK_M,
                BLOCK_N=self.BLOCK_N,
                num_warps=8,
            )
        if _bump_version:
            _bump_param_versions(self.muon_params if param_range is None else self.muon_params[p_lo:p_hi])

    def warmup(self) -> None:
        if not self.use_triton or self.n_slots == 0:
            return
        saved = [p.detach().clone() for p in self.muon_params]
        self.pack_grads()
        self.unpack_params(_bump_version=False)
        for p, s in zip(self.muon_params, saved):
            p.data.copy_(s)
        for g_buf in self.g_tot_buf.values():
            g_buf.zero_()


class MultiShardSqSumPlan:
    """Deterministic single-pass IEEE-FP32 sum-of-squares across valid prefixes of 1..N tensors."""

    BLOCK = 4096

    def __init__(
        self,
        shards: Sequence[torch.Tensor],
        valid_lens: Sequence[int] | None = None,
    ):
        assert len(shards) > 0
        self.shards = list(shards)
        self.device = shards[0].device
        self.is_bf16 = (shards[0].dtype == torch.bfloat16)
        self.use_triton = _use_triton_for_device(self.device)
        self.valid_lens = [
            int(s.numel() if valid_lens is None else valid_lens[i]) for i, s in enumerate(self.shards)
        ]

        blk = self.BLOCK
        blk_offs = [0]
        meta_rows = []
        for s, vlen in zip(self.shards, self.valid_lens):
            assert s.is_contiguous()
            n_b = (max(0, vlen) + blk - 1) // blk
            blk_offs.append(blk_offs[-1] + n_b)
            meta_rows.append([int(s.data_ptr()), max(0, vlen)])

        self.n_shards = len(self.shards)
        self.total_blocks = blk_offs[-1]
        assert self.n_shards <= 64
        self._blk_offs_cpu = blk_offs

        if self.use_triton:
            self._meta_gpu = torch.tensor(meta_rows, dtype=torch.int64, device=self.device)
            self._blk_offs_gpu = torch.tensor(blk_offs, dtype=torch.int32, device=self.device)
            self._partials = torch.empty(max(1, self.total_blocks), dtype=torch.float32, device=self.device)
            self._sq_buf = torch.zeros((), dtype=torch.float32, device=self.device)
            self._gnorm_buf = torch.zeros((), dtype=torch.float32, device=self.device)
            self._clip_buf = torch.ones((), dtype=torch.float32, device=self.device)
            self._last_ptrs = tuple(int(s.data_ptr()) for s in self.shards)
            self._ptr_align16 = all(p % 16 == 0 for p in self._last_ptrs)

    def _refresh_ptrs_if_needed(self) -> None:
        cur = tuple(int(s.data_ptr()) for s in self.shards)
        if cur != self._last_ptrs:
            rows = [[p, v] for p, v in zip(cur, self.valid_lens)]
            self._meta_gpu.copy_(torch.tensor(rows, dtype=torch.int64, device=self.device))
            self._last_ptrs = cur
            self._ptr_align16 = all(p % 16 == 0 for p in cur)

    def compute_sq(
        self,
        shard_range: tuple[int, int] | None = None,
        out_sq: torch.Tensor | None = None,
        accumulate: bool = False,
        write_clip_mgn: float | None = None,
        gnorm_out: torch.Tensor | None = None,
        clip_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        sq_out = self._sq_buf if out_sq is None else out_sq
        if not self.use_triton:
            s_lo, s_hi = (0, self.n_shards) if shard_range is None else shard_range
            tot = sq_out if accumulate else torch.zeros((), dtype=torch.float32, device=self.device)
            for i in range(s_lo, s_hi):
                vlen = self.valid_lens[i]
                if vlen > 0:
                    sl = self.shards[i].reshape(-1)[:vlen].float()
                    tot = tot + sl.square().sum()
            sq_out.copy_(tot)
            if write_clip_mgn is not None:
                gn = sq_out.sqrt()
                cl = torch.clamp(float(write_clip_mgn) / gn.clamp(min=1e-12), max=1.0)
                if gnorm_out is not None:
                    gnorm_out.copy_(gn)
                    gn = gnorm_out
                if clip_out is not None:
                    clip_out.copy_(cl)
                    cl = clip_out
                return sq_out, gn, cl
            return sq_out, None, None

        self._refresh_ptrs_if_needed()
        s_lo, s_hi = (0, self.n_shards) if shard_range is None else shard_range
        n_sh = s_hi - s_lo
        n_blks = self._blk_offs_cpu[s_hi] - self._blk_offs_cpu[s_lo]
        do_clip = write_clip_mgn is not None
        mgn_val = float(write_clip_mgn) if do_clip else 1.0
        gn_dst = self._gnorm_buf if gnorm_out is None else gnorm_out
        cl_dst = self._clip_buf if clip_out is None else clip_out

        if n_blks <= 0:
            if not accumulate:
                sq_out.zero_()
            if do_clip:
                _sr26_gnorm_clip_kernel[(1,)](sq_out, gn_dst, cl_dst, mgn_val, num_warps=1)
                return sq_out, gn_dst, cl_dst
            return sq_out, None, None

        _sr26_multi_sq_sum_stage1_kernel[(n_blks,)](
            self._meta_gpu,
            self._blk_offs_gpu,
            self._partials,
            s_lo,
            n_sh,
            IS_BF16=self.is_bf16,
            PTR_ALIGN16=self._ptr_align16,
            BLOCK=self.BLOCK,
            num_warps=8,
        )
        _sr26_sq_sum_stage2_kernel[(1,)](
            self._partials,
            n_blks,
            sq_out,
            gn_dst,
            cl_dst,
            mgn_val,
            ACCUMULATE=accumulate,
            WRITE_CLIP=do_clip,
            N_ITERS=max(1, (int(n_blks) + 1023) // 1024),
            BLOCK=1024,
            num_warps=4,
        )
        if do_clip:
            return sq_out, gn_dst, cl_dst
        return sq_out, None, None


def gnorm_and_clip_from_sq(
    sq_t: torch.Tensor,
    max_grad_norm: float,
    gnorm_out: torch.Tensor | None = None,
    clip_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-CTA fused `gnorm = sqrt(sq)` and `clip = clamp(mgn / clamp(gnorm, min=1e-12), max=1.0)`."""
    if not _use_triton_for_device(sq_t.device):
        gn = sq_t.sqrt()
        cl = torch.clamp(float(max_grad_norm) / gn.clamp(min=1e-12), max=1.0)
        if gnorm_out is not None:
            gnorm_out.copy_(gn)
            gn = gnorm_out
        if clip_out is not None:
            clip_out.copy_(cl)
            cl = clip_out
        return gn, cl
    gn = torch.empty((), dtype=torch.float32, device=sq_t.device) if gnorm_out is None else gnorm_out
    cl = torch.empty((), dtype=torch.float32, device=sq_t.device) if clip_out is None else clip_out
    _sr26_gnorm_clip_kernel[(1,)](sq_t, gn, cl, float(max_grad_norm), num_warps=1)
    return gn, cl


def fused_valid_sq_sum(
    shards: torch.Tensor | Sequence[torch.Tensor],
    valid_lens: Sequence[int] | None = None,
    acc_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Standalone entry point for Part A bucket-by-bucket post-RS `sq_muon` accumulation."""
    sh_list = [shards] if isinstance(shards, torch.Tensor) else list(shards)
    plan = MultiShardSqSumPlan(sh_list, valid_lens=valid_lens)
    sq, _, _ = plan.compute_sq(out_sq=acc_out, accumulate=(acc_out is not None))
    return sq


class AdamHShardedWorkspace:
    """Persistent workspace & launcher for fused SM90 `RowEq-AdamH` Part 1 & Part 2."""

    def __init__(self, n_rows: int, D: int, valid_rows: int, has_pad: bool, act_dtype: torch.dtype, device: torch.device):
        self.n_rows = int(n_rows)
        self.D = int(D)
        self.valid_rows = int(valid_rows)
        self.has_pad = bool(has_pad)
        self.act_dtype = act_dtype
        self.device = device
        self.use_triton = _use_triton_for_device(device)

        if self.use_triton and self.n_rows > 0 and self.D > 0:
            self.u_sh_buf = torch.empty((self.n_rows, self.D), dtype=torch.float32, device=device)
            self.row_scalars = torch.empty((self.n_rows, 3), dtype=torch.float64, device=device)
            self.scalars_out = torch.empty((3,), dtype=torch.float64, device=device)
            self.head_out_sh = torch.empty((self.n_rows, self.D), dtype=act_dtype, device=device)

    def part1(
        self,
        W_sh: torch.Tensor,
        g_raw_sh: torch.Tensor,
        h_mu_sh: torch.Tensor,
        h_nu_sh: torch.Tensor,
        clip_coef: torch.Tensor,
        b1: float,
        one_m_b2: float,
        bc1: float,
        bc2: float,
        eps: float,
        row_eq_scale: float,
        r0_priv: float,
        s_eq: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_rows, D = int(W_sh.shape[0]), int(W_sh.shape[1])
        single_pass = D <= 2048
        block_d = max(256, triton.next_power_of_2(D)) if single_pass else 1024
        do_row_eq = (float(row_eq_scale) > 0.0) and (int(s_eq) > 0)
        n_eq_iters = 1 if single_pass else max(1, (int(s_eq) + block_d - 1) // block_d)
        n_d_iters = 1 if single_pass else max(1, (D + block_d - 1) // block_d)

        _sr26_adamh_part1_row_kernel[(n_rows,)](
            W_sh,
            g_raw_sh,
            h_mu_sh,
            h_nu_sh,
            self.u_sh_buf,
            self.row_scalars,
            clip_coef,
            D,
            self.valid_rows,
            1.0 - float(b1),
            float(one_m_b2),
            float(bc1),
            float(bc2),
            float(eps),
            float(row_eq_scale),
            float(r0_priv),
            int(s_eq),
            DO_ROW_EQ=do_row_eq,
            HAS_PAD=self.has_pad,
            SINGLE_PASS=single_pass,
            N_EQ_ITERS=n_eq_iters,
            N_D_ITERS=n_d_iters,
            BLOCK_D=block_d,
            num_warps=8,
        )
        _sr26_adamh_part1_reduce_kernel[(3,)](
            self.row_scalars,
            self.scalars_out,
            n_rows,
            N_ITERS=max(1, (n_rows + 1023) // 1024),
            BLOCK=1024,
            num_warps=4,
        )
        return self.u_sh_buf, self.scalars_out

    def part2(
        self,
        W_sh: torch.Tensor,
        u_sh: torch.Tensor,
        scalars_tot: torch.Tensor,
        lr_t: torch.Tensor,
        head_pn_init: float = 0.0,
        head_wd: float = 0.0,
        out_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out_t = self.head_out_sh if out_buf is None else out_buf
        n_elem = W_sh.numel()
        block = 1024
        grid = ((n_elem + block - 1) // block,)
        has_wd = (float(head_wd) > 0.0) and (float(head_pn_init) > 0.0)
        _sr26_adamh_part2_kernel[grid](
            W_sh,
            u_sh,
            out_t,
            scalars_tot,
            lr_t,
            n_elem,
            float(head_pn_init),
            float(head_wd),
            HAS_WD=has_wd,
            OUT_BF16=(out_t.dtype == torch.bfloat16),
            BLOCK=block,
            num_warps=4,
        )
        return out_t


_IDEMPOTENT_ROWS_CACHE: dict[tuple[int, int, int], bool] = {}


def _is_idempotent_surface_rows(rows: torch.Tensor) -> bool:
    key = (int(rows.data_ptr()), int(rows.shape[0]), int(rows._version))
    cached = _IDEMPOTENT_ROWS_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_IDEMPOTENT_ROWS_CACHE) > 32:
        _IDEMPOTENT_ROWS_CACHE.clear()
    with torch.no_grad():
        ok = bool((rows.gather(0, rows) == rows).all().item())
    _IDEMPOTENT_ROWS_CACHE[key] = ok
    return ok


def fold_surface_rows_inplace_(weight: torch.Tensor, rows: torch.Tensor | None, fallback_fn=None) -> torch.Tensor:
    """In-place 1-launch DualSurface fold (`0.0 ULP` bit-exact, `torch.inference_mode()` safe)."""
    if rows is None or rows.numel() == 0:
        return weight
    V, D = weight.shape
    if (
        D < 8
        or not weight.is_contiguous()
        or not rows.is_contiguous()
        or rows.dtype != torch.int64
        or rows.shape != (V, 3)
        or not _use_triton_for_device(weight.device)
        or not _is_idempotent_surface_rows(rows)
    ):
        if fallback_fn is not None:
            return fallback_fn(weight, rows)
        raise RuntimeError("fold_surface_rows_inplace_ preconditions not met and no fallback_fn provided")

    s1 = D // 2
    s2 = (3 * D) // 4
    s3 = (7 * D) // 8
    tail_d = D - s1
    single_pass = tail_d <= 1024
    block_c = max(32, triton.next_power_of_2(tail_d)) if single_pass else 1024
    n_warps = 4 if block_c <= 512 else 8

    _sr26_fold_surface_inplace_kernel[(V,)](
        weight,
        rows,
        D,
        s1,
        s2,
        s3,
        SINGLE_PASS=single_pass,
        N_ITERS=1 if single_pass else max(1, (int(tail_d) + block_c - 1) // block_c),
        BLOCK_C=block_c,
        num_warps=n_warps,
    )
    return weight


class FusedFlatAdamEngine:
    """Fused flat-slab grad norm/clip + single-launch IEEE-FP32 Adam/AdamW engine with exact `state_dict` parity."""

    BLOCK = 1024

    def __init__(
        self,
        adam_opt: torch.optim.Optimizer,
        params: list[torch.nn.Parameter],
        flat_grad_buf: torch.Tensor,
        clip_slice_lens: list[int],
        param_group_ids: list[int],
        max_grad_norm: float,
    ):
        self.adam_opt = adam_opt
        self.params = list(params)
        self.flat_grad_buf = flat_grad_buf
        self.clip_slice_lens = [int(x) for x in clip_slice_lens]
        self.param_group_ids = [int(x) for x in param_group_ids]
        self.max_grad_norm = float(max_grad_norm)
        self.device = flat_grad_buf.device
        self.total_n = int(flat_grad_buf.numel())
        self.n_params = len(self.params)
        self.use_triton = _use_triton_for_device(self.device) and (0 < self.n_params <= 1024)

        if self.use_triton:
            self._exp_avg_slab = torch.zeros(self.total_n, dtype=torch.float32, device=self.device)
            self._exp_avg_sq_slab = torch.zeros(self.total_n, dtype=torch.float32, device=self.device)
            self._step_vec = torch.zeros(self.n_params, dtype=torch.float32, device=self.device)
            self._step_count = 0
            self._ext_step_dirty = False

            slices = []
            off = 0
            for slen in self.clip_slice_lens:
                if slen > 0:
                    slices.append(self.flat_grad_buf[off : off + slen])
                off += slen
            self._norm_plans = [MultiShardSqSumPlan([sl]) for sl in slices]
            self._clips_gpu = torch.ones(2, dtype=torch.float32, device=self.device)
            self._zero_scalar = torch.zeros((), dtype=torch.float32, device=self.device)

            p_offs = []
            off = 0
            for p in self.params:
                n = p.numel()
                p_offs.append(off)
                off += n
            assert off == self.total_n
            self._param_offs = p_offs
            # Preallocated fixed-capacity tables (zero runtime allocations; CUDA-Graph safe)
            self._vec_meta_gpu = torch.zeros((self.n_params, 4), dtype=torch.int64, device=self.device)
            self._vec_tile_offs_gpu = torch.zeros(self.n_params + 1, dtype=torch.int32, device=self.device)
            self._sca_meta_gpu = torch.zeros((self.n_params, 4), dtype=torch.int64, device=self.device)
            self._sca_tile_offs_gpu = torch.zeros(self.n_params + 1, dtype=torch.int32, device=self.device)
            self.n_vec_params = 0
            self.total_vec_tiles = 0
            self.n_sca_params = 0
            self.total_sca_tiles = 0
            self.total_tiles = 0
            self._last_param_ptrs: tuple[int, ...] | None = None
            self._refresh_param_meta()

    def rebind_optimizer(self, adam_opt: torch.optim.Optimizer) -> None:
        self.adam_opt = adam_opt
        self._ext_step_dirty = False

    def mark_external_step(self, n_steps: int = 1) -> None:
        if not self.use_triton or not self.params:
            return
        p0 = self.params[0]
        first_st = self.adam_opt.state.get(p0)
        if (
            first_st is not None
            and not getattr(self, "_ext_step_dirty", False)
            and int(first_st["exp_avg"].data_ptr()) == int(self._exp_avg_slab.data_ptr())
        ):
            self._step_count += int(n_steps)
        else:
            self._ext_step_dirty = True

    def _refresh_param_meta(self) -> None:
        ptrs = (
            tuple(int(p.data_ptr()) for p in self.params)
            + (
                int(self.flat_grad_buf.data_ptr()),
                int(self._exp_avg_slab.data_ptr()),
                int(self._exp_avg_sq_slab.data_ptr()),
            )
        )
        if ptrs == self._last_param_ptrs:
            return
        slab_al16 = (
            (int(self.flat_grad_buf.data_ptr()) % 16 == 0)
            and (int(self._exp_avg_slab.data_ptr()) % 16 == 0)
            and (int(self._exp_avg_sq_slab.data_ptr()) % 16 == 0)
        )
        blk = self.BLOCK
        vec_rows: list[list[int]] = []
        vec_offs: list[int] = [0]
        sca_rows: list[list[int]] = []
        sca_offs: list[int] = [0]
        for i, p in enumerate(self.params):
            n_el = p.numel()
            if n_el <= 0:
                continue
            p_ptr = ptrs[i]
            p_off = self._param_offs[i]
            is_vec = slab_al16 and (p_ptr % 16 == 0) and (p_off % 4 == 0) and (n_el % 8 == 0)
            flags = (1 if p.dtype == torch.bfloat16 else 0) | (2 if self.param_group_ids[i] > 0 else 0)
            n_t = (n_el + blk - 1) // blk
            if is_vec:
                vec_rows.append([p_ptr, p_off, n_el, flags])
                vec_offs.append(vec_offs[-1] + n_t)
            else:
                sca_rows.append([p_ptr, p_off, n_el, flags])
                sca_offs.append(sca_offs[-1] + n_t)
        nb = self.device.type == "cuda"
        self.n_vec_params = len(vec_rows)
        self.total_vec_tiles = vec_offs[-1]
        if self.n_vec_params > 0:
            self._vec_meta_gpu[: self.n_vec_params].copy_(
                torch.tensor(vec_rows, dtype=torch.int64), non_blocking=nb
            )
            self._vec_tile_offs_gpu[: self.n_vec_params + 1].copy_(
                torch.tensor(vec_offs, dtype=torch.int32), non_blocking=nb
            )
        self.n_sca_params = len(sca_rows)
        self.total_sca_tiles = sca_offs[-1]
        if self.n_sca_params > 0:
            self._sca_meta_gpu[: self.n_sca_params].copy_(
                torch.tensor(sca_rows, dtype=torch.int64), non_blocking=nb
            )
            self._sca_tile_offs_gpu[: self.n_sca_params + 1].copy_(
                torch.tensor(sca_offs, dtype=torch.int32), non_blocking=nb
            )
        self.total_tiles = self.total_vec_tiles + self.total_sca_tiles
        self._last_param_ptrs = ptrs

    def _ensure_state_bound(self) -> None:
        st_dict = self.adam_opt.state
        p0 = self.params[0]
        if len(st_dict) == 0:
            self._exp_avg_slab.zero_()
            self._exp_avg_sq_slab.zero_()
            self._step_vec.zero_()
            self._step_count = 0
            self._ext_step_dirty = False
            for i, p in enumerate(self.params):
                off = self._param_offs[i]
                n = p.numel()
                st_dict[p] = {
                    "step": self._step_vec[i],
                    "exp_avg": self._exp_avg_slab[off : off + n].view_as(p),
                    "exp_avg_sq": self._exp_avg_sq_slab[off : off + n].view_as(p),
                }
            return

        first_st = st_dict.get(p0)
        if first_st is None or int(first_st["exp_avg"].data_ptr()) != int(self._exp_avg_slab.data_ptr()):
            loaded_step = 0
            for i, p in enumerate(self.params):
                off = self._param_offs[i]
                n = p.numel()
                ps = st_dict.get(p)
                v_m = self._exp_avg_slab[off : off + n].view_as(p)
                v_v = self._exp_avg_sq_slab[off : off + n].view_as(p)
                if ps is not None:
                    v_m.copy_(ps["exp_avg"])
                    v_v.copy_(ps["exp_avg_sq"])
                    s_raw = ps["step"]
                    s_val = int(round(float(s_raw.item() if torch.is_tensor(s_raw) else s_raw)))
                    if i == 0:
                        loaded_step = s_val
                    self._step_vec[i].fill_(float(s_val))
                else:
                    v_m.zero_()
                    v_v.zero_()
                    self._step_vec[i].zero_()
                st_dict[p] = {
                    "step": self._step_vec[i],
                    "exp_avg": v_m,
                    "exp_avg_sq": v_v,
                }
            self._step_count = loaded_step
            self._ext_step_dirty = False
        elif getattr(self, "_ext_step_dirty", False):
            s_raw = first_st["step"]
            self._step_count = int(round(float(s_raw.item() if torch.is_tensor(s_raw) else s_raw)))
            self._ext_step_dirty = False

    def step_and_clip(
        self,
        lr_0: float,
        wd_0: float,
        lr_1: float,
        wd_1: float,
        b1: float,
        b2: float,
        eps: float = 1e-8,
        adam_opt: torch.optim.Optimizer | None = None,
    ) -> list[torch.Tensor]:
        """Computes slice grad norms + clips (without mutating `flat_grad_buf`) and runs 1-launch FP32 AdamW."""
        if not self.use_triton:
            raise RuntimeError("FusedFlatAdamEngine called without Triton")
        if adam_opt is not None and adam_opt is not self.adam_opt:
            self.adam_opt = adam_opt

        self._refresh_param_meta()
        self._ensure_state_bound()

        gnorms: list[torch.Tensor] = []
        plan_idx = 0
        for grp_i, slen in enumerate(self.clip_slice_lens):
            if slen <= 0:
                gnorms.append(self._zero_scalar)
                if grp_i < 2:
                    self._clips_gpu[grp_i].fill_(1.0)
            else:
                cl_slot = self._clips_gpu[grp_i : grp_i + 1] if grp_i < 2 else None
                _, gn, _ = self._norm_plans[plan_idx].compute_sq(
                    write_clip_mgn=self.max_grad_norm, clip_out=cl_slot
                )
                assert gn is not None
                gnorms.append(gn)
                plan_idx += 1

        pgs = self.adam_opt.param_groups
        if len(pgs) >= 1:
            pgs[0]["lr"] = float(lr_0)
            pgs[0]["betas"] = (float(b1), float(b2))
        if len(pgs) >= 2:
            pgs[1]["lr"] = float(lr_1)
            pgs[1]["betas"] = (float(b1), float(b2))

        self._step_count += 1
        self._step_vec.add_(1.0)
        t = self._step_count
        bc1 = 1.0 - (float(b1) ** t)
        bc2 = 1.0 - (float(b2) ** t)

        if self.total_vec_tiles > 0:
            _sr26_flat_adamw_kernel[(self.total_vec_tiles,)](
                self.flat_grad_buf,
                self._exp_avg_slab,
                self._exp_avg_sq_slab,
                self._vec_meta_gpu,
                self._vec_tile_offs_gpu,
                self._clips_gpu,
                self.n_vec_params,
                float(lr_0),
                float(wd_0),
                float(lr_1),
                float(wd_1),
                float(b1),
                float(b2),
                float(bc1),
                float(bc2),
                float(eps),
                BLOCK=self.BLOCK,
                IS_VEC=True,
                num_warps=8,
            )
        if self.total_sca_tiles > 0:
            _sr26_flat_adamw_kernel[(self.total_sca_tiles,)](
                self.flat_grad_buf,
                self._exp_avg_slab,
                self._exp_avg_sq_slab,
                self._sca_meta_gpu,
                self._sca_tile_offs_gpu,
                self._clips_gpu,
                self.n_sca_params,
                float(lr_0),
                float(wd_0),
                float(lr_1),
                float(wd_1),
                float(b1),
                float(b2),
                float(bc1),
                float(bc2),
                float(eps),
                BLOCK=self.BLOCK,
                IS_VEC=False,
                num_warps=4,
            )
        _bump_param_versions(self.params)
        return gnorms

    def warmup(self) -> None:
        if not self.use_triton or self.device.type != "cuda":
            return
        for np_plan in self._norm_plans:
            np_plan.compute_sq(write_clip_mgn=self.max_grad_norm)
        p_tmp = torch.zeros(self.BLOCK, dtype=torch.bfloat16, device=self.device)
        g_tmp = torch.zeros(self.BLOCK, dtype=torch.float32, device=self.device)
        m_tmp = torch.zeros(self.BLOCK, dtype=torch.float32, device=self.device)
        v_tmp = torch.zeros(self.BLOCK, dtype=torch.float32, device=self.device)
        meta_tmp = torch.tensor([[int(p_tmp.data_ptr()), 0, self.BLOCK, 1]], dtype=torch.int64, device=self.device)
        offs_tmp = torch.tensor([0, 1], dtype=torch.int32, device=self.device)
        clips_tmp = torch.ones(2, dtype=torch.float32, device=self.device)
        _sr26_flat_adamw_kernel[(1,)](
            g_tmp, m_tmp, v_tmp, meta_tmp, offs_tmp, clips_tmp,
            1, 0.0, 0.0, 0.0, 0.0, 0.9, 0.98, 0.1, 0.02, 1e-8,
            BLOCK=self.BLOCK, IS_VEC=True, num_warps=8,
        )
        _sr26_flat_adamw_kernel[(1,)](
            g_tmp, m_tmp, v_tmp, meta_tmp, offs_tmp, clips_tmp,
            1, 0.0, 0.0, 0.0, 0.0, 0.9, 0.98, 0.1, 0.02, 1e-8,
            BLOCK=self.BLOCK, IS_VEC=False, num_warps=4,
        )


def make_mtp_adam_engine(
    mtp_opt: torch.optim.Optimizer,
    mtp_params: list[torch.nn.Parameter],
    mtp_flat_buf: torch.Tensor,
    max_grad_norm: float = 1.0,
) -> FusedFlatAdamEngine | None:
    """Creates a `FusedFlatAdamEngine` for `mtp_opt` (`train.py`) when running on CUDA/Triton."""
    if len(mtp_params) == 0 or not _use_triton_for_device(mtp_flat_buf.device):
        return None
    return FusedFlatAdamEngine(
        adam_opt=mtp_opt,
        params=mtp_params,
        flat_grad_buf=mtp_flat_buf,
        clip_slice_lens=[int(mtp_flat_buf.numel())],
        param_group_ids=[0] * len(mtp_params),
        max_grad_norm=max_grad_norm,
    )


# ==============================================================================
# 6. Drop-in Installation into `optim_zero1` (`ShardedInklingMuonH`)
# ==============================================================================


def _fn_accepts_out_bf16(fn) -> bool:
    return (
        getattr(fn, "__module__", "") == "sr52_muon_ns"
        and getattr(fn, "__name__", "").startswith("muon_shard_step_")
    )


def install_into_optim_zero1(oz_module) -> None:
    """Wires `sr26_optim_elem` kernels into `oz_module.ShardedInklingMuonH` without schema changes."""
    cls = oz_module.ShardedInklingMuonH
    if getattr(cls, "_SR26_ELEM_INSTALLED", False):
        return

    orig_init = cls.__init__
    orig_warmup = cls.warmup_compiled_helpers
    orig_reset = cls.reset_from_model
    orig_step = cls.step
    orig_load_rank_sd = getattr(cls, "load_rank_state_dict", None)

    orig_set_a9_mode = getattr(cls, "set_a9_mode", None)
    orig_close = getattr(cls, "close", None)

    def _rebuild_sr26_adam_engine(self) -> None:
        if (
            getattr(self, "_sr26_active", False)
            and getattr(self, "adam_flat_buf", None) is not None
            and not getattr(self, "use_zero1_adam", False)
        ):
            emb_n = self.emb.numel()
            non2d_n = int(self.adam_flat_buf.numel()) - emb_n
            grp_ids = [0] + ([1] * len(self.non_2d))
            self._sr26_adam_engine = FusedFlatAdamEngine(
                adam_opt=self.adam,
                params=self.adam_params,
                flat_grad_buf=self.adam_flat_buf,
                clip_slice_lens=[emb_n, non2d_n],
                param_group_ids=grp_ids,
                max_grad_norm=self.mgn,
            )
        else:
            self._sr26_adam_engine = None

    def _wrap_a9_ag_engine(self) -> None:
        ag_eng = getattr(self, "_ag_engine", None)
        if ag_eng is None or getattr(ag_eng, "_sr26_wrapped", False):
            return
        orig_rprp = ag_eng.run_post_rs_phase

        def _sr26_run_post_rs_phase(*r_args, **r_kwargs):
            opt_ref = ag_eng.opt
            z1_stepped = bool(r_kwargs.get("zero1_adam_stepped", False))
            adam_eng = getattr(opt_ref, "_sr26_adam_engine", None)
            if not z1_stepped and adam_eng is not None:
                if getattr(opt_ref, "_sr26_active", False) and adam_eng.use_triton:
                    adam_wk = r_kwargs.get("adam_work", None)
                    a_lr = float(r_kwargs["adam_lr"])
                    b2_eff = float(r_kwargs["b2_head_eff"])
                    st_dict = r_kwargs["stats"]

                    class _A9FlatAdamShim:
                        @staticmethod
                        def wait_all_gather():
                            if adam_wk is not None:
                                adam_wk.wait()
                            lr_0 = a_lr * float(opt_ref.adam.param_groups[0].get("lr_scale", 1.0))
                            lr_1 = (
                                a_lr * float(opt_ref.adam.param_groups[1].get("lr_scale", 1.0))
                                if len(opt_ref.adam.param_groups) >= 2
                                else lr_0
                            )
                            gns = adam_eng.step_and_clip(
                                lr_0=lr_0,
                                wd_0=opt_ref.emb_wd,
                                lr_1=lr_1,
                                wd_1=0.0,
                                b1=opt_ref.b1,
                                b2=b2_eff,
                                eps=1e-8,
                                adam_opt=opt_ref.adam,
                            )
                            st_dict["gnorm_emb"] = gns[0]
                            st_dict["gnorm_adam"] = gns[1]

                    prev_z1 = opt_ref.zero1_adam
                    opt_ref.zero1_adam = _A9FlatAdamShim()
                    r_kwargs = dict(r_kwargs)
                    r_kwargs["zero1_adam_stepped"] = True
                    try:
                        return orig_rprp(*r_args, **r_kwargs)
                    finally:
                        opt_ref.zero1_adam = prev_z1
                else:
                    adam_eng.mark_external_step()
            return orig_rprp(*r_args, **r_kwargs)

        ag_eng.run_post_rs_phase = _sr26_run_post_rs_phase
        ag_eng._sr26_wrapped = True

    def _init_sr26_state(self) -> None:
        dev = self.dev
        if os.environ.get("NANOTB_DISABLE_SR26", "0") == "1" or not _use_triton_for_device(dev):
            self._sr26_active = False
            self._sr26_adam_engine = None
            return

        self._sr26_active = True
        self._sr26_pack_plan = (
            MuonPackUnpackPlan(
                muon_params=self.muon_params,
                is_transposed=self.is_transposed,
                groups=self.groups,
                padded_idx=self.padded_idx,
                g_tot_buf=self.g_tot_buf,
                w_act_tot=self.w_act_tot,
                act_dtype=self.act_dtype,
                device=dev,
            )
            if len(self.muon_params) > 0 and len(self.g_tot_buf) > 0
            else None
        )
        self._sr26_newP_bf16_sh_bufs = {
            key: torch.empty_like(self.P_sh[key], dtype=self.act_dtype)
            for key in self.groups
        }

        if len(self.groups) > 0:
            muon_shards = []
            muon_valid_lens = []
            for key, idx in self.groups.items():
                d_out, d_in = key
                per = self.g_sh_buf[key].shape[0]
                cnt = len(idx)
                s0 = self.rank * per if self.world > 1 else 0
                valid_per = max(0, min(per, cnt - s0))
                muon_shards.append(self.g_sh_buf[key])
                muon_valid_lens.append(valid_per * d_out * d_in)
            self._sr26_muon_sq_plan = MultiShardSqSumPlan(muon_shards, valid_lens=muon_valid_lens)
            self._sr26_gnorm_muon = torch.zeros((), dtype=torch.float32, device=dev)
            self._sr26_clip_muon = torch.ones((), dtype=torch.float32, device=dev)
        else:
            self._sr26_muon_sq_plan = None

        V, D = self.head.shape
        self._sr26_head_sq_plan = MultiShardSqSumPlan(
            [self.g_head_sh],
            valid_lens=[self.g_head_sh.numel()],
        )
        self._sr26_gnorm_head = torch.zeros((), dtype=torch.float32, device=dev)
        self._sr26_clip_head = torch.ones((), dtype=torch.float32, device=dev)
        self._sr26_adamh_ws = AdamHShardedWorkspace(
            n_rows=self.head_per_rank,
            D=D,
            valid_rows=self.head_valid_rows,
            has_pad=self.head_has_pad,
            act_dtype=self.act_dtype,
            device=dev,
        )
        _rebuild_sr26_adam_engine(self)
        _wrap_a9_ag_engine(self)

    def patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        _init_sr26_state(self)
        a8_eng = getattr(self, "_a8_overlap", None)
        if a8_eng is not None and getattr(a8_eng, "_can_enable", a8_eng.enabled) and hasattr(a8_eng, "_init_sr26_overlap"):
            a8_eng._init_sr26_overlap()

    @torch.no_grad()
    def patched_reset(self):
        orig_reset(self)
        if getattr(self, "_sr26_adam_engine", None) is not None:
            self._sr26_adam_engine.rebind_optimizer(self.adam)
        _mark_opt_model_dirty(self)

    @torch.no_grad()
    def patched_warmup(self):
        if not getattr(self, "_sr26_active", False) or self.dev.type != "cuda":
            orig_warmup(self)
            return

        # Warm up Muon shard helpers (`_muon_shard_c_*`) while skipping unused Inductor compiles of `_adamh_sh*`
        one = torch.ones((), dtype=torch.float32, device=self.dev)
        zero = torch.zeros((), dtype=torch.float32, device=self.dev)
        mom = torch.tensor(0.90, dtype=torch.float32, device=self.dev)
        va = torch.tensor(0.05, dtype=torch.float32, device=self.dev)
        for key in self.groups:
            d_out, d_in = key
            p_tmp = self.P_sh[key].clone()
            g_tmp = torch.zeros_like(self.g_sh_buf[key])
            b_tmp = torch.zeros_like(self.buf_sh[key])
            v_tmp = torch.zeros_like(self.v_bufs[key])
            out_tmp_bf16 = torch.empty_like(self.P_sh[key], dtype=self.act_dtype)
            if self.muon_wd > 0.0:
                fn = oz_module._muon_shard_c_col_wd if d_out < d_in else oz_module._muon_shard_c_row_wd
                if _fn_accepts_out_bf16(fn):
                    _ = fn(
                        p_tmp, self.pn_init[key], g_tmp, b_tmp, v_tmp,
                        one, mom, zero, self.muon_wd, va, one, one, self.act_dtype,
                        out_bf16=out_tmp_bf16,
                    )
                else:
                    _ = fn(
                        p_tmp, self.pn_init[key], g_tmp, b_tmp, v_tmp,
                        one, mom, zero, self.muon_wd, va, one, one, self.act_dtype,
                    )
            else:
                fn = oz_module._muon_shard_c_col if d_out < d_in else oz_module._muon_shard_c_row
                if _fn_accepts_out_bf16(fn):
                    _ = fn(
                        p_tmp, self.pn_init[key], g_tmp, b_tmp, v_tmp,
                        one, mom, zero, va, one, one, self.act_dtype,
                        out_bf16=out_tmp_bf16,
                    )
                else:
                    _ = fn(
                        p_tmp, self.pn_init[key], g_tmp, b_tmp, v_tmp,
                        one, mom, zero, va, one, one, self.act_dtype,
                    )

        if self._sr26_pack_plan is not None:
            self._sr26_pack_plan.warmup()
        a8_eng = getattr(self, "_a8_overlap", None)
        if a8_eng is not None and getattr(a8_eng, "_sr26_muon_plan", None) is not None:
            a8_eng._sr26_muon_plan.warmup()

        if self._sr26_head_sq_plan is not None and self._sr26_adamh_ws is not None:
            self._sr26_head_sq_plan.compute_sq(write_clip_mgn=self.mgn)
            h_tmp = self.head_sh.clone()
            gh_tmp = torch.zeros_like(self.g_head_sh)
            hm_tmp = torch.zeros_like(self.h_mu_sh)
            hn_tmp = torch.zeros_like(self.h_nu_sh)
            u_tmp, sc_tmp = self._sr26_adamh_ws.part1(
                h_tmp, gh_tmp, hm_tmp, hn_tmp, one,
                self.b1, 1.0 - self.b2, 1.0, 1.0, self.eps,
                self.head_row_eq_scale, self.head_r0_priv, self.head_priv_dim,
            )
            out_tmp = torch.empty_like(self._sr26_adamh_ws.head_out_sh)
            self._sr26_adamh_ws.part2(
                h_tmp, u_tmp, sc_tmp, zero, self.head_pn_init, self.head_wd, out_buf=out_tmp
            )
            if self.head_surface_rows is not None:
                fold_surface_rows_inplace_(
                    self.head_act, self.head_surface_rows, fallback_fn=oz_module.LEX.fold_surface_rows_
                )

        if getattr(self, "_sr26_adam_engine", None) is not None:
            self._sr26_adam_engine.warmup()

        rs_mgr = getattr(self, "_rs_mgr", None)
        if rs_mgr is not None and hasattr(rs_mgr, "warmup_kernels"):
            rs_mgr.warmup_kernels()
        z1_adam = getattr(self, "zero1_adam", None)
        if z1_adam is not None and hasattr(z1_adam, "warmup_kernels"):
            z1_adam.warmup_kernels()
        ag_eng = getattr(self, "_ag_engine", None)
        if ag_eng is not None and hasattr(ag_eng, "warmup"):
            ag_eng.warmup()

    _a9_ctx: list = [None]
    _a9_orig_fns: dict[str, object] = {
        "sh1": getattr(oz_module, "_adamh_sh1_c", None),
        "sh2": getattr(oz_module, "_adamh_sh2_c", None),
        "sh2_wd": getattr(oz_module, "_adamh_sh2_wd_c", None),
    }

    if _a9_orig_fns["sh1"] is not None:
        def _sr26_adamh_sh1_bridge(
            W_sh, g_raw_sh, h_mu_sh, h_nu_sh, clip_coef, b1, one_m_b2, bc1, bc2, eps,
            row_eq_scale, r0_priv, s_eq, valid_mask,
        ):
            ctx = _a9_ctx[0]
            if ctx is not None:
                opt_self, omb2_f, bc1_f, bc2_f = ctx
                ws = getattr(opt_self, "_sr26_adamh_ws", None)
                if ws is not None and ws.use_triton:
                    return ws.part1(
                        W_sh, g_raw_sh, h_mu_sh, h_nu_sh, clip_coef,
                        b1, omb2_f, bc1_f, bc2_f, eps, row_eq_scale, r0_priv, s_eq,
                    )
            return _a9_orig_fns["sh1"](
                W_sh, g_raw_sh, h_mu_sh, h_nu_sh, clip_coef, b1, one_m_b2, bc1, bc2, eps,
                row_eq_scale, r0_priv, s_eq, valid_mask,
            )

        def _sr26_adamh_sh2_bridge(W_sh, u_sh, scalars_tot, lr_t, act_dtype):
            ctx = _a9_ctx[0]
            if ctx is not None:
                ws = getattr(ctx[0], "_sr26_adamh_ws", None)
                if ws is not None and ws.use_triton:
                    return ws.part2(W_sh, u_sh, scalars_tot, lr_t, 0.0, 0.0)
            return _a9_orig_fns["sh2"](W_sh, u_sh, scalars_tot, lr_t, act_dtype)

        def _sr26_adamh_sh2_wd_bridge(W_sh, u_sh, scalars_tot, lr_t, head_pn_init, head_wd, act_dtype):
            ctx = _a9_ctx[0]
            if ctx is not None:
                ws = getattr(ctx[0], "_sr26_adamh_ws", None)
                if ws is not None and ws.use_triton:
                    return ws.part2(W_sh, u_sh, scalars_tot, lr_t, head_pn_init, head_wd)
            return _a9_orig_fns["sh2_wd"](W_sh, u_sh, scalars_tot, lr_t, head_pn_init, head_wd, act_dtype)

        _sr26_adamh_sh1_bridge._sr26_triton = True
        _sr26_adamh_sh2_bridge._sr26_triton = True
        _sr26_adamh_sh2_wd_bridge._sr26_triton = True
        oz_module._adamh_sharded_part1 = _sr26_adamh_sh1_bridge
        oz_module._adamh_sharded_part2 = _sr26_adamh_sh2_bridge
        oz_module._adamh_sharded_part2_wd = _sr26_adamh_sh2_wd_bridge
        oz_module._adamh_sh1_c = _sr26_adamh_sh1_bridge
        oz_module._adamh_sh2_c = _sr26_adamh_sh2_bridge
        oz_module._adamh_sh2_wd_c = _sr26_adamh_sh2_wd_bridge

        orig_compile_helpers = getattr(oz_module, "compile_optim_helpers", None)
        if orig_compile_helpers is not None and not getattr(orig_compile_helpers, "_sr26_wrapped", False):
            def _patched_compile_helpers(**kw):
                res = orig_compile_helpers(**kw)
                oz_module._adamh_sh1_c = _sr26_adamh_sh1_bridge
                oz_module._adamh_sh2_c = _sr26_adamh_sh2_bridge
                oz_module._adamh_sh2_wd_c = _sr26_adamh_sh2_wd_bridge
                return res

            _patched_compile_helpers._sr26_wrapped = True
            oz_module.compile_optim_helpers = _patched_compile_helpers
            if hasattr(oz_module, "enable_compiled_helpers"):
                oz_module.enable_compiled_helpers = _patched_compile_helpers

    @torch.no_grad()
    def patched_step(
        self,
        lr: float,
        adam_lr: float,
        gW_full_or_pad=None,
        head_works_list=None,
        mom_cd_frac: float = 0.0,
        batch_mult: float = 1.0,
        fball_radius_scale: float = 1.0,
        *extra_args,
        **extra_kwargs,
    ):
        if getattr(self, "_a8_overlap", None) is not None and self._a8_overlap.enabled:
            return orig_step(
                self,
                lr,
                adam_lr,
                gW_full_or_pad,
                head_works_list,
                mom_cd_frac=mom_cd_frac,
                batch_mult=batch_mult,
                fball_radius_scale=fball_radius_scale,
                *extra_args,
                **extra_kwargs,
            )

        if (
            getattr(self, "_ag_engine", None) is not None
            or getattr(self, "use_zero1_adam", False)
            or getattr(self, "use_rs_overlap", False)
        ):
            if getattr(self, "_sr26_active", False):
                eff_pow = max(0.25, float(batch_mult)) if self.horizon_b2 else 1.0
                b2_h = self.b2 ** eff_pow
                cb1_next = self.cum_b1 * self.b1
                cb2_next = self.cum_b2_head * b2_h
                _a9_ctx[0] = (
                    self,
                    float(1.0 - b2_h),
                    float(max(1e-8, 1.0 - cb1_next)),
                    float(max(1e-8, 1.0 - cb2_next)),
                )
            try:
                res = orig_step(
                    self,
                    lr,
                    adam_lr,
                    gW_full_or_pad,
                    head_works_list,
                    mom_cd_frac=mom_cd_frac,
                    batch_mult=batch_mult,
                    fball_radius_scale=fball_radius_scale,
                    *extra_args,
                    **extra_kwargs,
                )
                _bump_param_versions(self.adam_params)
                _mark_opt_model_dirty(self)
                return res
            finally:
                _a9_ctx[0] = None

        if not getattr(self, "_sr26_active", False):
            eng = getattr(self, "_sr26_adam_engine", None)
            if eng is not None:
                eng.mark_external_step()
            res = orig_step(
                self,
                lr,
                adam_lr,
                gW_full_or_pad,
                head_works_list,
                mom_cd_frac=mom_cd_frac,
                batch_mult=batch_mult,
                fball_radius_scale=fball_radius_scale,
                *extra_args,
                **extra_kwargs,
            )
            _mark_opt_model_dirty(self)
            return res

        self.t += 1
        self._final_adam_backup = None
        stats: dict[str, torch.Tensor] = {}
        dev = self.dev
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"

        eff_pow = max(0.25, float(batch_mult)) if self.horizon_b2 else 1.0
        b2_head_eff = self.b2 ** eff_pow
        b2_muon_eff = self.muon_b2 ** eff_pow
        self.cum_b1 *= self.b1
        self.cum_b2_head *= b2_head_eff
        self.cum_b2_muon *= b2_muon_eff

        cool_m = self.m_target - (self.m_target - 0.85) * max(0.0, min(1.0, float(mom_cd_frac)))
        w_t = min(1.0, float(self.t) / max(1.0, float(self.mom_warm_steps)))
        mom_val = (1.0 - w_t) * 0.85 + w_t * cool_m

        one_m_b2_h_f = float(1.0 - b2_head_eff)
        bc1_h_f = float(max(1e-8, 1.0 - self.cum_b1))
        bc2_h_f = float(max(1e-8, 1.0 - self.cum_b2_head))

        self._sched_cpu[0] = float(lr)
        self._sched_cpu[1] = float(mom_val)
        self._sched_cpu[2] = float(1.0 - b2_muon_eff)
        self._sched_cpu[3] = float(max(1e-8, 1.0 - self.cum_b2_muon))
        self._sched_cpu[7] = float(max(0.25, min(1.0, float(fball_radius_scale))))
        self._sched_gpu.copy_(self._sched_cpu, non_blocking=(dev.type == "cuda"))
        lr_t = self._sched_gpu[0]
        mom_t = self._sched_gpu[1]
        v_alpha_muon = self._sched_gpu[2]
        bc2_muon = self._sched_gpu[3]
        fball_scale_t = self._sched_gpu[7]

        # 1. Zero-copy flat Adam async AllReduce
        adam_work = None
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                if p.grad is not None:
                    fv.copy_(p.grad)
                p.grad = fv
        if use_dist:
            adam_work = dist.all_reduce(self.adam_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        # 2. Single-launch SM90 Muon grad pack (`BF16`/`FP32`, `.t()`, `None`, + padded tail zeroing)
        if self._sr26_pack_plan is not None:
            self._sr26_pack_plan.pack_grads()

        # 3. Launch exact FP32 Muon `reduce_scatter_tensor` calls asynchronously
        rs_works = []
        for key in self.groups:
            if use_dist and not is_gloo:
                rs_works.append(
                    dist.reduce_scatter_tensor(
                        self.g_sh_buf[key], self.g_tot_buf[key], op=dist.ReduceOp.AVG, async_op=True
                    )
                )
            elif is_gloo:
                dist.all_reduce(self.g_tot_buf[key], op=dist.ReduceOp.AVG)
                per = self.g_sh_buf[key].shape[0]
                s0 = self.rank * per
                self.g_sh_buf[key].copy_(self.g_tot_buf[key][s0 : s0 + per])
            else:
                self.g_sh_buf[key].copy_(self.g_tot_buf[key])

        # 4. Overlap Window #1: 8x-sharded `lm_head` `sq_head` + `RowEq-AdamH` Part 1 while Muon RS + Adam AR fly
        if head_works_list:
            for wk in head_works_list:
                wk.wait()
            head_works_list.clear()
        if is_gloo and gW_full_or_pad is not None:
            self.g_head_sh.zero_()
            if self.head_valid_rows > 0:
                self.g_head_sh[: self.head_valid_rows].copy_(gW_full_or_pad[self.head_r0 : self.head_r1])
        elif not use_dist and gW_full_or_pad is not None and gW_full_or_pad.data_ptr() != self.g_head_sh.data_ptr():
            self.g_head_sh[: self.head_vocab].copy_(gW_full_or_pad[: self.head_vocab])

        if use_dist:
            sq_head, _, _ = self._sr26_head_sq_plan.compute_sq()
            dist.all_reduce(sq_head, op=dist.ReduceOp.SUM)
            gnorm_head, clip_head = gnorm_and_clip_from_sq(
                sq_head, self.mgn, gnorm_out=self._sr26_gnorm_head, clip_out=self._sr26_clip_head
            )
        else:
            _, gnorm_head, clip_head = self._sr26_head_sq_plan.compute_sq(write_clip_mgn=self.mgn)
            assert gnorm_head is not None and clip_head is not None
        stats["gnorm_head"] = gnorm_head

        u_head_sh, head_scalars = self._sr26_adamh_ws.part1(
            self.head_sh,
            self.g_head_sh,
            self.h_mu_sh,
            self.h_nu_sh,
            clip_head,
            self.b1,
            one_m_b2_h_f,
            bc1_h_f,
            bc2_h_f,
            self.eps,
            self.head_row_eq_scale,
            self.head_r0_priv,
            self.head_priv_dim,
        )
        head_sc_work = dist.all_reduce(head_scalars, op=dist.ReduceOp.SUM, async_op=True) if use_dist else None

        # 5. Wait for Muon `reduce_scatter` + single-pass valid-prefix `sq_muon`
        for wk in rs_works:
            wk.wait()
        if self._sr26_muon_sq_plan is not None:
            if use_dist:
                sq_muon, _, _ = self._sr26_muon_sq_plan.compute_sq()
                dist.all_reduce(sq_muon, op=dist.ReduceOp.SUM)
                gnorm_muon, clip_muon = gnorm_and_clip_from_sq(
                    sq_muon, self.mgn, gnorm_out=self._sr26_gnorm_muon, clip_out=self._sr26_clip_muon
                )
            else:
                _, gnorm_muon, clip_muon = self._sr26_muon_sq_plan.compute_sq(write_clip_mgn=self.mgn)
                assert gnorm_muon is not None and clip_muon is not None
        else:
            gnorm_muon = torch.zeros((), dtype=torch.float32, device=dev)
            clip_muon = torch.ones((), dtype=torch.float32, device=dev)
        stats["gnorm_muon"] = gnorm_muon

        # 6. Finish `lm_head` AdamH Part 2 + launch async BF16 `all_gather_into_tensor` into `head_act_pad`
        ag_works = []
        ag_srcs = []
        if head_sc_work is not None:
            head_sc_work.wait()
        head_bf16_sh = self._sr26_adamh_ws.part2(
            self.head_sh, u_head_sh, head_scalars, lr_t, self.head_pn_init, self.head_wd
        )
        if use_dist:
            if is_gloo:
                dist.all_gather(list(self.head_act_pad.chunk(self.world, dim=0)), head_bf16_sh)
            else:
                ag_srcs.append(head_bf16_sh)
                ag_works.append(dist.all_gather_into_tensor(self.head_act_pad, head_bf16_sh, async_op=True))
        else:
            self.head_act_pad[: self.head_vocab].copy_(head_bf16_sh[: self.head_vocab])

        # 7. PolarExpress True-Axis NorMuonH across canonical shape buckets + async BF16 `all_gather`
        # (Calls `oz_module._muon_shard_c_*` dynamically so Part B `sr52_muon_ns.py` hooks compose!)
        for key in self.groups:
            d_out, d_in = key
            out_sh_buf = self._sr26_newP_bf16_sh_bufs[key]
            if self.muon_wd > 0.0:
                fn = oz_module._muon_shard_c_col_wd if d_out < d_in else oz_module._muon_shard_c_row_wd
                if _fn_accepts_out_bf16(fn):
                    newP_bf16_sh = fn(
                        self.P_sh[key], self.pn_init[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key],
                        clip_muon, mom_t, lr_t, self.muon_wd, v_alpha_muon, bc2_muon, fball_scale_t, self.act_dtype,
                        out_bf16=out_sh_buf,
                    )
                else:
                    newP_bf16_sh = fn(
                        self.P_sh[key], self.pn_init[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key],
                        clip_muon, mom_t, lr_t, self.muon_wd, v_alpha_muon, bc2_muon, fball_scale_t, self.act_dtype,
                    ).contiguous()
            else:
                fn = oz_module._muon_shard_c_col if d_out < d_in else oz_module._muon_shard_c_row
                if _fn_accepts_out_bf16(fn):
                    newP_bf16_sh = fn(
                        self.P_sh[key], self.pn_init[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key],
                        clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_scale_t, self.act_dtype,
                        out_bf16=out_sh_buf,
                    )
                else:
                    newP_bf16_sh = fn(
                        self.P_sh[key], self.pn_init[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key],
                        clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_scale_t, self.act_dtype,
                    ).contiguous()
            if use_dist:
                if is_gloo:
                    dist.all_gather(list(self.w_act_tot[key].chunk(self.world, dim=0)), newP_bf16_sh)
                else:
                    ag_srcs.append(newP_bf16_sh)
                    ag_works.append(dist.all_gather_into_tensor(self.w_act_tot[key], newP_bf16_sh, async_op=True))
            else:
                self.w_act_tot[key].copy_(newP_bf16_sh)

        # 8. Overlap Window #2: Fused 2-slice `(emb, non_2d)` norm/clip (0 grad-slab writes) + 1-launch FP32 AdamW
        if adam_work is not None:
            adam_work.wait()
        lr_0 = adam_lr * float(self.adam.param_groups[0].get("lr_scale", 1.0))
        lr_1 = (
            adam_lr * float(self.adam.param_groups[1].get("lr_scale", 1.0))
            if len(self.adam.param_groups) >= 2
            else lr_0
        )
        gns = self._sr26_adam_engine.step_and_clip(
            lr_0=lr_0,
            wd_0=self.emb_wd,
            lr_1=lr_1,
            wd_1=0.0,
            b1=self.b1,
            b2=b2_head_eff,
            eps=1e-8,
            adam_opt=self.adam,
        )
        stats["gnorm_emb"] = gns[0]
        stats["gnorm_adam"] = gns[1]

        # 9. Finalize AllGathers + 1-launch in-place `fold_surface_rows_` + 1-launch SM90 Muon unpack
        for wk in ag_works:
            wk.wait()
        if self.head_surface_rows is not None:
            fold_surface_rows_inplace_(
                self.head_act, self.head_surface_rows, fallback_fn=oz_module.LEX.fold_surface_rows_
            )
        if self._sr26_pack_plan is not None:
            self._sr26_pack_plan.unpack_params()
        if self.head_surface_rows is None:
            self.head.copy_(self.head_act[: self.head_vocab])
        elif self.world == 1:
            self.head.copy_(self.head_sh[: self.head_vocab])
        _mark_opt_model_dirty(self)
        return stats

    if orig_load_rank_sd is not None:
        @torch.no_grad()
        def patched_load_rank_sd(self, *l_args, **l_kwargs):
            res = orig_load_rank_sd(self, *l_args, **l_kwargs)
            _bump_param_versions(self.muon_params)
            _bump_param_versions(self.adam_params)
            _mark_opt_model_dirty(self)
            return res

        cls.load_rank_state_dict = patched_load_rank_sd

    if orig_set_a9_mode is not None:
        @torch.no_grad()
        def patched_set_a9_mode(self, *s_args, **s_kwargs):
            self._sr26_adam_engine = None
            res = orig_set_a9_mode(self, *s_args, **s_kwargs)
            _rebuild_sr26_adam_engine(self)
            _wrap_a9_ag_engine(self)
            return res

        cls.set_a9_mode = patched_set_a9_mode

    if orig_close is not None:
        def patched_close(self):
            self._sr26_adam_engine = None
            self._sr26_adamh_ws = None
            self._sr26_pack_plan = None
            return orig_close(self)

        cls.close = patched_close

    cls._sr26_orig_step = orig_step
    cls.__init__ = patched_init
    cls.reset_from_model = patched_reset
    cls.warmup_compiled_helpers = patched_warmup
    cls.step = patched_step
    cls._SR26_ELEM_INSTALLED = True


# ==============================================================================
# 7. Unified Part A + Part B + Part C Overlap Integration (`a8_bwd_overlap`)
# ==============================================================================


class A8OverlapMuonPlan:
    """Layer-ordered SM90 Triton grad pack + bucket-ordered SM90 Triton param unpack for Part A (`a8_bwd_overlap`)."""

    BLOCK_M = 64
    BLOCK_N = 64

    def __init__(self, eng) -> None:
        self.eng = eng
        self.opt = eng.opt
        self.dev = eng.dev
        total_slots = sum(len(pl) for pl in eng.layer_params)
        assert total_slots == len(self.opt.muon_params), (
            f"Layer Muon param count {total_slots} != total muon_params {len(self.opt.muon_params)}"
        )
        self.total_slots = total_slots
        self.use_triton = _use_triton_for_device(self.dev) and (0 < total_slots <= 1024)
        if not self.use_triton:
            return

        # 1. Layer-ordered pack metadata pointing directly into `eng.layer_dsts[li]` (`flat_g_tot`)
        slot_rows: list[list[int]] = []
        pack_tile_offs: list[int] = [0]
        self.layer_bounds: list[tuple[int, int, int]] = []
        self._layer_shapes: list[list[tuple[int, int]]] = []
        self._layer_dst_fast: list[bool] = []
        cur_slot = 0
        for li in range(eng.num_layers):
            lo = cur_slot
            sh_l: list[tuple[int, int]] = []
            dst_ok_l = True
            for dst_v in eng.layer_dsts[li]:
                assert dst_v.is_contiguous() and dst_v.dtype == torch.float32
                d_out, d_in = int(dst_v.shape[0]), int(dst_v.shape[1])
                dst_ptr = int(dst_v.data_ptr())
                n_m = (d_out + self.BLOCK_M - 1) // self.BLOCK_M
                n_n = (d_in + self.BLOCK_N - 1) // self.BLOCK_N
                slot_rows.append([dst_ptr, d_out, d_in, n_n])
                sh_l.append((d_out, d_in))
                if (dst_ptr % 16 != 0) or (d_out % 8 != 0) or (d_in % 8 != 0):
                    dst_ok_l = False
                pack_tile_offs.append(pack_tile_offs[-1] + n_m * n_n)
                cur_slot += 1
            hi = cur_slot
            self.layer_bounds.append((lo, hi, pack_tile_offs[hi] - pack_tile_offs[lo]))
            self._layer_shapes.append(sh_l)
            self._layer_dst_fast.append(dst_ok_l)

        self._pack_tile_offs_cpu = pack_tile_offs
        self._slot_dst_fast_flat: list[bool] = [
            (r[0] % 16 == 0) and (r[1] % 8 == 0) and (r[2] % 8 == 0) for r in slot_rows
        ]
        self._layer_runs: list[tuple[tuple[int, int, int, bool], ...]] = [
            _build_fast_runs(self._slot_dst_fast_flat, pack_tile_offs, lo, hi)
            for (lo, hi, _) in self.layer_bounds
        ]
        self._layer_fast_ok: list[bool] = list(self._layer_dst_fast)
        self.slot_meta_gpu = torch.tensor(slot_rows, dtype=torch.int64, device=self.dev)
        self.pack_tile_offs_gpu = torch.tensor(pack_tile_offs, dtype=torch.int32, device=self.dev)
        self.grad_meta_gpu = torch.zeros((total_slots, 4), dtype=torch.int64, device=self.dev)

        pin = self.dev.type == "cuda"
        self.grad_meta_cpu = [
            torch.zeros((total_slots, 4), dtype=torch.int64, pin_memory=pin) for _ in range(2)
        ]
        self._last_layer_sig: list[tuple | None] = [None] * eng.num_layers
        if self.dev.type == "cuda":
            self._ev_h2d_done = [torch.cuda.Event(), torch.cuda.Event()]
            self._ev_h2d_rec = [False, False]
        else:
            self._ev_h2d_done = []
            self._ev_h2d_rec = [False, False]

        # 2. Bucket-ordered unpack metadata pointing directly from `opt.w_act_tot[key]` to `p`
        self.bucket_bounds: dict[tuple[int, int], tuple[int, int, int]] = {}
        self._bucket_params: dict[tuple[int, int], list[torch.nn.Parameter]] = {}
        self._unpack_order: list[tuple[torch.nn.Parameter, torch.Tensor, int, int, int, bool]] = []
        unpack_tile_offs: list[int] = [0]
        cur_p = 0
        for key in eng.sorted_keys_desc:
            d_out, d_in = key
            n_m = (d_out + self.BLOCK_M - 1) // self.BLOCK_M
            n_n = (d_in + self.BLOCK_N - 1) // self.BLOCK_N
            w_tot = self.opt.w_act_tot[key]
            lo = cur_p
            b_params: list[torch.nn.Parameter] = []
            for pos, oi in enumerate(self.opt.groups[key]):
                p = self.opt.muon_params[oi]
                is_tr = bool(self.opt.is_transposed[oi])
                b_params.append(p)
                self._unpack_order.append((p, w_tot[pos], d_out, d_in, n_n, is_tr))
                unpack_tile_offs.append(unpack_tile_offs[-1] + n_m * n_n)
                cur_p += 1
            hi = cur_p
            self.bucket_bounds[key] = (lo, hi, unpack_tile_offs[hi] - unpack_tile_offs[lo])
            self._bucket_params[key] = b_params

        self._unpack_tile_offs_cpu = unpack_tile_offs
        self.unpack_tile_offs_gpu = torch.tensor(unpack_tile_offs, dtype=torch.int32, device=self.dev)
        self.unpack_meta_gpu: torch.Tensor | None = None
        self._last_unpack_ptrs: tuple | None = None
        self._bucket_fast_ok: dict[tuple[int, int], bool] = {k: True for k in eng.sorted_keys_desc}
        self._bucket_runs: dict[tuple[int, int], tuple[tuple[int, int, int, bool], ...]] = {}
        self._refresh_unpack_meta()

    def _refresh_unpack_meta(self) -> None:
        ptrs = tuple((int(item[0].data_ptr()), int(item[0].stride(0)), int(item[0].stride(1))) for item in self._unpack_order)
        if ptrs == self._last_unpack_ptrs and self.unpack_meta_gpu is not None:
            return
        rows: list[list[int]] = []
        fast_per_p: list[bool] = []
        bf16_dt = torch.bfloat16
        for (p, src_v, d_out, d_in, n_n, is_tr), (p_ptr, ps0, ps1) in zip(self._unpack_order, ptrs):
            src_ptr = int(src_v.data_ptr())
            c_ptr, ms0, ms1, flags, ok = _canon_2d_meta(
                p_ptr, ps0, ps1, p.dtype == bf16_dt, is_tr, d_out, d_in
            )
            fast_per_p.append(ok and (src_ptr % 16 == 0))
            rows.append([c_ptr, ms0, ms1, src_ptr, d_out, d_in, n_n, flags])
        for key, (lo, hi, _) in self.bucket_bounds.items():
            self._bucket_fast_ok[key] = all(fast_per_p[lo:hi])
            self._bucket_runs[key] = _build_fast_runs(fast_per_p, self._unpack_tile_offs_cpu, lo, hi)
        t_cpu = torch.tensor(rows, dtype=torch.int64)
        if self.unpack_meta_gpu is None:
            self.unpack_meta_gpu = t_cpu.to(device=self.dev)
        else:
            self.unpack_meta_gpu.copy_(t_cpu, non_blocking=(self.dev.type == "cuda"))
        self._last_unpack_ptrs = ptrs

    def prepare_step(self, parity: int) -> None:
        if not self.use_triton:
            return
        p = parity & 1
        if self.dev.type == "cuda" and self._ev_h2d_rec[p]:
            self._ev_h2d_done[p].synchronize()
            self._ev_h2d_rec[p] = False

    def reset_cache(self) -> None:
        if not self.use_triton:
            return
        self._last_layer_sig = [None] * self.eng.num_layers
        self._layer_fast_ok = list(self._layer_dst_fast)
        self._layer_runs = [
            _build_fast_runs(self._slot_dst_fast_flat, self._pack_tile_offs_cpu, lo, hi)
            for (lo, hi, _) in self.layer_bounds
        ]
        self.grad_meta_gpu.zero_()

    def pack_layer(
        self,
        li: int,
        params_l: Sequence[torch.nn.Parameter],
        tr_l: Sequence[bool],
        parity: int,
    ) -> list[tuple[torch.nn.Parameter, torch.Tensor]]:
        lo, hi, n_tiles_l = self.layer_bounds[li]
        n_sl = hi - lo
        if n_sl <= 0 or n_tiles_l <= 0:
            return []

        bf16_dt = torch.bfloat16
        grads_to_free: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
        raw_sig: list[tuple[int, int, int, int]] = []
        for p, is_tr in zip(params_l, tr_l):
            pg = p.grad
            if pg is None:
                raw_sig.append((0, 0, 0, 0))
            else:
                raw_sig.append((int(pg.data_ptr()), int(pg.stride(0)), int(pg.stride(1)), 1 if pg.dtype == bf16_dt else 0))
                grads_to_free.append((p, pg))

        sig_t = tuple(raw_sig)
        if sig_t != self._last_layer_sig[li]:
            p_idx = parity & 1
            cpu_slice = self.grad_meta_cpu[p_idx][lo:hi]
            flat = array.array("q")
            slot_flags_l: list[bool] = []
            for s_off, ((g_ptr, gs0, gs1, is_bf), is_tr, (d_out, d_in)) in enumerate(
                zip(raw_sig, tr_l, self._layer_shapes[li])
            ):
                c_ptr, ms0, ms1, flags, ok = _canon_2d_meta(
                    g_ptr, gs0, gs1, bool(is_bf), bool(is_tr), d_out, d_in
                )
                slot_flags_l.append(self._slot_dst_fast_flat[lo + s_off] and ok)
                flat.extend((c_ptr, ms0, ms1, flags))
            layer_ok = all(slot_flags_l)
            self._layer_fast_ok[li] = layer_ok
            if layer_ok:
                self._layer_runs[li] = ((lo, hi, n_tiles_l, True),)
            else:
                full_flags = list(self._slot_dst_fast_flat)
                full_flags[lo:hi] = slot_flags_l
                self._layer_runs[li] = _build_fast_runs(full_flags, self._pack_tile_offs_cpu, lo, hi)
            mv = memoryview(cpu_slice.numpy()).cast("b")
            mv[:] = memoryview(flat).cast("b")
            self.grad_meta_gpu[lo:hi].copy_(cpu_slice, non_blocking=(self.dev.type == "cuda"))
            self._last_layer_sig[li] = sig_t
            if self.dev.type == "cuda":
                self._ev_h2d_done[p_idx].record(self.eng.pack_stream)
                self._ev_h2d_rec[p_idx] = True

        if self._layer_fast_ok[li]:
            _sr26_pack_grads_kernel[(n_tiles_l,)](
                self.grad_meta_gpu,
                self.slot_meta_gpu,
                self.pack_tile_offs_gpu,
                lo,
                n_sl,
                BLOCK_M=self.BLOCK_M,
                BLOCK_N=self.BLOCK_N,
                num_warps=8,
            )
            return grads_to_free

        for r_lo, r_hi, r_tiles, r_fast in self._layer_runs[li]:
            kern = _sr26_pack_grads_kernel if r_fast else _sr26_pack_grads_generic_kernel
            kern[(r_tiles,)](
                self.grad_meta_gpu,
                self.slot_meta_gpu,
                self.pack_tile_offs_gpu,
                r_lo,
                r_hi - r_lo,
                BLOCK_M=self.BLOCK_M,
                BLOCK_N=self.BLOCK_N,
                num_warps=8,
            )
        return grads_to_free

    def unpack_bucket(self, key: tuple[int, int], *, _bump_version: bool = True) -> None:
        self._refresh_unpack_meta()
        lo, hi, n_tiles_k = self.bucket_bounds[key]
        n_p = hi - lo
        if n_p <= 0 or n_tiles_k <= 0:
            return
        src_bf16 = self.opt.w_act_tot[key].dtype == torch.bfloat16
        if self._bucket_fast_ok.get(key, False):
            _sr26_unpack_params_kernel[(n_tiles_k,)](
                self.unpack_meta_gpu,
                self.unpack_tile_offs_gpu,
                lo,
                n_p,
                SRC_IS_BF16=src_bf16,
                BLOCK_M=self.BLOCK_M,
                BLOCK_N=self.BLOCK_N,
                num_warps=8,
            )
            if _bump_version:
                _bump_param_versions(self._bucket_params[key])
            return
        for r_lo, r_hi, r_tiles, r_fast in self._bucket_runs.get(key, ((lo, hi, n_tiles_k, False),)):
            kern = _sr26_unpack_params_kernel if r_fast else _sr26_unpack_params_generic_kernel
            kern[(r_tiles,)](
                self.unpack_meta_gpu,
                self.unpack_tile_offs_gpu,
                r_lo,
                r_hi - r_lo,
                SRC_IS_BF16=src_bf16,
                BLOCK_M=self.BLOCK_M,
                BLOCK_N=self.BLOCK_N,
                num_warps=8,
            )
        if _bump_version:
            _bump_param_versions(self._bucket_params[key])

    def warmup(self) -> None:
        if not self.use_triton or self.total_slots == 0:
            return
        lo0, hi0, n_tiles0 = self.layer_bounds[0]
        if hi0 > lo0 and n_tiles0 > 0:
            kern = _sr26_pack_grads_kernel if self._layer_fast_ok[0] else _sr26_pack_grads_generic_kernel
            kern[(n_tiles0,)](
                self.grad_meta_gpu,
                self.slot_meta_gpu,
                self.pack_tile_offs_gpu,
                lo0,
                hi0 - lo0,
                BLOCK_M=self.BLOCK_M,
                BLOCK_N=self.BLOCK_N,
                num_warps=8,
            )
            self.eng.flat_g_tot.zero_()
        first_key = self.eng.sorted_keys_desc[0]
        saved = [p.detach().clone() for p in self.opt.muon_params]
        self.unpack_bucket(first_key, _bump_version=False)
        for p, s in zip(self.opt.muon_params, saved):
            p.data.copy_(s)


def install_into_a8_overlap(a8_module) -> None:
    """Upgrades `A8BackwardOverlapEngine` (`a8_bwd_overlap`) with Part C `sr26_optim_elem` kernels cleanly."""
    cls = a8_module.A8BackwardOverlapEngine
    if getattr(cls, "_SR26_A8_INSTALLED", False):
        return

    orig_init = cls.__init__
    orig_reset = cls.reset_state
    orig_begin = cls.begin_backward_overlap
    orig_launch_mtp = cls._launch_mtp_on_head_stream
    orig_on_muon = cls._on_muon_layer_param
    has_joined_adam = hasattr(cls, "_run_adam_step_on_adam_stream")
    orig_run_adam = getattr(cls, "_run_adam_step_on_adam_stream", None)
    orig_on_emb = getattr(cls, "_on_emb_param", None)
    orig_finish = cls.finish_step

    def _init_sr26_overlap(self) -> None:
        if not getattr(self, "_can_enable", self.enabled) or not _use_triton_for_device(self.dev):
            self._sr26_overlap_active = False
            self._sr26_muon_plan = None
            return
        self._sr26_muon_plan = A8OverlapMuonPlan(self)
        self._sr26_overlap_active = self._sr26_muon_plan.use_triton
        self._cur_adam_lr = 0.0
        self._cur_b2_head_eff = 0.95
        self._cur_parity = 0

    def patched_a8_init(self, opt, model):
        keep_g_tot = os.environ.get("NANOTB_KEEP_G_TOT_FOR_BENCH") == "1"
        saved_g_tot = dict(opt.g_tot_buf) if keep_g_tot else None
        orig_init(self, opt, model)
        self._can_enable = bool(self.enabled)
        self._sr26_overlap_active = False
        self._sr26_muon_plan = None
        if saved_g_tot is not None and len(opt.g_tot_buf) == 0:
            opt.g_tot_buf.update(saved_g_tot)
        if getattr(opt, "_sr26_active", False) and self._can_enable:
            _init_sr26_overlap(self)

    @torch.no_grad()
    def patched_a8_reset(self):
        orig_reset(self)
        if getattr(self, "_sr26_muon_plan", None) is not None:
            self._sr26_muon_plan.reset_cache()

    @torch.no_grad()
    def patched_a8_begin(
        self,
        *,
        lr: float,
        adam_lr: float,
        gW_full_or_pad: torch.Tensor | None,
        head_works_list: list,
        mom_cd_frac: float,
        batch_mult: float,
        fball_radius_scale: float = 1.0,
        mtp_active: bool = False,
        mtp_used_params: list[torch.nn.Parameter] | None = None,
        mtp_opt=None,
        mtp_lr: float = 0.0,
    ) -> bool:
        if not self.enabled:
            return False
        if not getattr(self, "_sr26_overlap_active", False) or not getattr(self.opt, "_sr26_active", False):
            return orig_begin(
                self,
                lr=lr,
                adam_lr=adam_lr,
                gW_full_or_pad=gW_full_or_pad,
                head_works_list=head_works_list,
                mom_cd_frac=mom_cd_frac,
                batch_mult=batch_mult,
                fball_radius_scale=fball_radius_scale,
                mtp_active=mtp_active,
                mtp_used_params=mtp_used_params,
                mtp_opt=mtp_opt,
                mtp_lr=mtp_lr,
            )

        import optim_zero1 as OZ

        opt = self.opt
        opt.t += 1
        opt._final_adam_backup = None
        self._step_stats = {}
        self._live_tensors.clear()

        eff_pow = max(0.25, float(batch_mult)) if opt.horizon_b2 else 1.0
        b2_head_eff = opt.b2 ** eff_pow
        b2_muon_eff = opt.muon_b2 ** eff_pow
        opt.cum_b1 *= opt.b1
        opt.cum_b2_head *= b2_head_eff
        opt.cum_b2_muon *= b2_muon_eff

        cool_m = opt.m_target - (opt.m_target - 0.85) * max(0.0, min(1.0, float(mom_cd_frac)))
        w_t = min(1.0, float(opt.t) / max(1.0, float(opt.mom_warm_steps)))
        mom_val = (1.0 - w_t) * 0.85 + w_t * cool_m

        one_m_b2_h_f = float(1.0 - b2_head_eff)
        bc1_h_f = float(max(1e-8, 1.0 - opt.cum_b1))
        bc2_h_f = float(max(1e-8, 1.0 - opt.cum_b2_head))

        opt._sched_cpu[0] = float(lr)
        opt._sched_cpu[1] = float(mom_val)
        opt._sched_cpu[2] = float(1.0 - b2_muon_eff)
        opt._sched_cpu[3] = float(max(1e-8, 1.0 - opt.cum_b2_muon))
        opt._sched_cpu[4] = one_m_b2_h_f
        opt._sched_cpu[5] = bc1_h_f
        opt._sched_cpu[6] = bc2_h_f
        opt._sched_cpu[7] = float(max(0.25, min(1.0, float(fball_radius_scale))))
        opt._sched_gpu.copy_(opt._sched_cpu, non_blocking=self.use_cuda)

        self._cur_adam_lr = float(adam_lr)
        self._cur_b2_head_eff = float(b2_head_eff)
        for grp in opt.adam.param_groups:
            grp["lr"] = adam_lr * float(grp.get("lr_scale", 1.0))
            grp["betas"] = (opt.b1, b2_head_eff)
        self._cur_parity = int(opt.t & 1)
        self._sr26_muon_plan.prepare_step(self._cur_parity)

        for li in range(self.num_layers):
            self._layer_rem[li] = len(self.layer_params[li])
        for b in range(len(self.band_needed)):
            self._band_rem[b] = self.band_needed[b]
        self._next_band = self.max_active_band
        self._my_band_work = None
        self._non2d_rem = len(opt.non_2d)
        if has_joined_adam:
            self._emb_done = (opt.emb is None or not opt.emb.requires_grad)
            self._adam_launched = False
        else:
            self._wk_non2d = None
        self._clip_muon_buf = None

        self._mtp_active = bool(mtp_active and self._mtp_params is not None)
        self._mtp_opt = mtp_opt
        self._mtp_lr = float(mtp_lr)
        self._mtp_fired_ids = set()
        if self._mtp_active:
            used = mtp_used_params if mtp_used_params is not None else []
            self._mtp_hook_ids = {id(p) for p in used}
            self._mtp_rem = len(self._mtp_hook_ids)
        else:
            self._mtp_hook_ids = set()
            self._mtp_rem = 0

        cur_stream = self._cur_stream()
        self._bwd_stream = cur_stream
        self._ev_bwd_start.record(cur_stream)
        if has_joined_adam:
            if self._non2d_rem == 0:
                self._ev_non2d.record(cur_stream)
            if self._emb_done:
                self._ev_emb.record(cur_stream)

        with self._stream_ctx(self.pack_stream):
            self.pack_stream.wait_event(self._ev_bwd_start)
            if (not OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO) and self.pad_tail_views:
                torch._foreach_zero_(self.pad_tail_views)

        lr_t = opt._sched_gpu[0]
        with self._stream_ctx(self.head_stream):
            self.head_stream.wait_event(self._ev_bwd_start)
            if head_works_list:
                for wk in head_works_list:
                    wk.wait()
                head_works_list.clear()
            if not self.is_nccl and gW_full_or_pad is not None:
                opt.g_head_sh.zero_()
                if opt.head_valid_rows > 0:
                    opt.g_head_sh[: opt.head_valid_rows].copy_(gW_full_or_pad[opt.head_r0 : opt.head_r1])

            sq_head, _, _ = opt._sr26_head_sq_plan.compute_sq()
            wk_sqh = dist.all_reduce(sq_head, op=dist.ReduceOp.SUM, group=self.head_pg, async_op=self.is_nccl)
            if wk_sqh is not None:
                wk_sqh.wait()
            gnorm_head, clip_head = gnorm_and_clip_from_sq(
                sq_head, opt.mgn, gnorm_out=opt._sr26_gnorm_head, clip_out=opt._sr26_clip_head
            )
            self._step_stats["gnorm_head"] = gnorm_head

            u_head_sh, head_scalars = opt._sr26_adamh_ws.part1(
                opt.head_sh,
                opt.g_head_sh,
                opt.h_mu_sh,
                opt.h_nu_sh,
                clip_head,
                opt.b1,
                one_m_b2_h_f,
                bc1_h_f,
                bc2_h_f,
                opt.eps,
                opt.head_row_eq_scale,
                opt.head_r0_priv,
                opt.head_priv_dim,
            )
            wk_hsc = dist.all_reduce(head_scalars, op=dist.ReduceOp.SUM, group=self.head_pg, async_op=self.is_nccl)
            if wk_hsc is not None:
                wk_hsc.wait()

            head_bf16_sh = opt._sr26_adamh_ws.part2(
                opt.head_sh, u_head_sh, head_scalars, lr_t, opt.head_pn_init, opt.head_wd
            )
            wk_hag = self._all_gather_async(opt.head_act_pad, head_bf16_sh, group=self.head_pg)
            if wk_hag is not None:
                wk_hag.wait()
            if opt.head_surface_rows is not None:
                fold_surface_rows_inplace_(
                    opt.head_act, opt.head_surface_rows, fallback_fn=OZ.LEX.fold_surface_rows_
                )

            if self._mtp_active and self._mtp_rem == 0:
                self._launch_mtp_on_head_stream()

        self._armed = True
        if has_joined_adam and self._emb_done and self._non2d_rem == 0:
            self._maybe_launch_adam()
        return True

    def patched_a8_launch_mtp(self):
        mtp_opt = self._mtp_opt
        mtp_eng = getattr(mtp_opt, "_sr26_mtp_engine", None) if mtp_opt is not None else None
        if (
            mtp_eng is None
            or not mtp_eng.use_triton
            or not getattr(self, "_sr26_overlap_active", False)
            or not getattr(self.opt, "_sr26_active", False)
        ):
            if mtp_eng is not None and self._mtp_lr > 0.0 and mtp_opt is not None:
                mtp_eng.mark_external_step()
            return orig_launch_mtp(self)

        buf = self._mtp_flat_buf
        wk_mtp = self._all_reduce_avg_async(buf, self.head_pg)
        if wk_mtp is not None:
            wk_mtp.wait()
        if self._mtp_lr > 0.0 and mtp_opt is not None:
            pg0 = mtp_opt.param_groups[0]
            b1_m, b2_m = pg0.get("betas", (0.9, 0.95))
            eps_m = float(pg0.get("eps", 1e-8))
            wd_m = float(pg0.get("weight_decay", 0.0))
            mtp_eng.step_and_clip(
                lr_0=self._mtp_lr,
                wd_0=wd_m,
                lr_1=self._mtp_lr,
                wd_1=wd_m,
                b1=float(b1_m),
                b2=float(b2_m),
                eps=eps_m,
                adam_opt=mtp_opt,
            )

    @torch.no_grad()
    def patched_a8_on_muon(self, li: int):
        if not self._armed:
            return
        if not getattr(self, "_sr26_overlap_active", False) or not getattr(self.opt, "_sr26_active", False):
            return orig_on_muon(self, li)

        rem = self._layer_rem[li] - 1
        self._layer_rem[li] = rem
        if rem != 0:
            return

        cur_stream = self._cur_stream()
        ev = self._layer_events[li]
        ev.record(cur_stream)

        params_l = self.layer_params[li]
        tr_l = self.layer_is_tr[li]

        with self._stream_ctx(self.pack_stream):
            self.pack_stream.wait_event(ev)
            grads_to_free = self._sr26_muon_plan.pack_layer(li, params_l, tr_l, self._cur_parity)
            for p, pg in grads_to_free:
                self._rec_stream(pg, self.pack_stream)
                p.grad = None

            for b, cnt in self.layer_band_counts[li]:
                self._band_rem[b] -= cnt

            while self._next_band >= 0:
                b = self._next_band
                if self.band_needed[b] == 0:
                    self._next_band -= 1
                    continue
                if self._band_rem[b] > 0:
                    break
                self._next_band -= 1
                wk_b = self._reduce_band_avg_async(b)
                if b == self.rank:
                    self._my_band_work = wk_b

            if self._next_band < 0 and self._clip_muon_buf is None:
                if self._my_band_work is not None:
                    self._my_band_work.wait()
                    self._my_band_work = None
                opt = self.opt
                if opt._sr26_muon_sq_plan is not None:
                    sq_muon, _, _ = opt._sr26_muon_sq_plan.compute_sq()
                    wk_sqm = dist.all_reduce(
                        sq_muon, op=dist.ReduceOp.SUM, group=self.muon_rs_pg, async_op=self.is_nccl
                    )
                    if wk_sqm is not None:
                        wk_sqm.wait()
                    gnorm_muon, clip_muon = gnorm_and_clip_from_sq(
                        sq_muon, opt.mgn, gnorm_out=opt._sr26_gnorm_muon, clip_out=opt._sr26_clip_muon
                    )
                else:
                    gnorm_muon = torch.zeros((), dtype=torch.float32, device=self.dev)
                    clip_muon = torch.ones((), dtype=torch.float32, device=self.dev)
                self._step_stats["gnorm_muon"] = gnorm_muon
                self._clip_muon_buf = clip_muon
                self._ev_muon_ready.record(self.pack_stream)

    @torch.no_grad()
    def patched_a8_run_adam(self):
        opt = self.opt
        adam_eng = getattr(opt, "_sr26_adam_engine", None)
        if (
            adam_eng is None
            or not adam_eng.use_triton
            or not getattr(self, "_sr26_overlap_active", False)
            or not getattr(opt, "_sr26_active", False)
        ):
            if adam_eng is not None:
                adam_eng.mark_external_step()
            return orig_run_adam(self)

        lr_0 = self._cur_adam_lr * float(opt.adam.param_groups[0].get("lr_scale", 1.0))
        lr_1 = (
            self._cur_adam_lr * float(opt.adam.param_groups[1].get("lr_scale", 1.0))
            if len(opt.adam.param_groups) >= 2
            else lr_0
        )
        gns = adam_eng.step_and_clip(
            lr_0=lr_0,
            wd_0=opt.emb_wd,
            lr_1=lr_1,
            wd_1=0.0,
            b1=opt.b1,
            b2=self._cur_b2_head_eff,
            eps=1e-8,
            adam_opt=opt.adam,
        )
        self._step_stats["gnorm_emb"] = gns[0]
        self._step_stats["gnorm_adam"] = gns[1]

    @torch.no_grad()
    def patched_a8_on_emb(self, param: torch.nn.Parameter, flat_v: torch.Tensor):
        if not self._armed:
            return
        if not getattr(self, "_sr26_overlap_active", False) or not getattr(self.opt, "_sr26_active", False):
            adam_eng = getattr(self.opt, "_sr26_adam_engine", None)
            if adam_eng is not None:
                adam_eng.mark_external_step()
            return orig_on_emb(self, param, flat_v)

        if param.grad is not flat_v:
            if param.grad is not None:
                flat_v.copy_(param.grad)
            param.grad = flat_v
        cur_stream = self._cur_stream()
        self._ev_emb.record(cur_stream)
        opt = self.opt
        with self._stream_ctx(self.adam_stream):
            self.adam_stream.wait_event(self._ev_emb)
            wk_emb = self._all_reduce_avg_async(opt._adam_clip_slices[0], self.adam_pg)
            if self._wk_non2d is not None:
                self._wk_non2d.wait()
                self._wk_non2d = None
            if wk_emb is not None:
                wk_emb.wait()
            lr_0 = self._cur_adam_lr * float(opt.adam.param_groups[0].get("lr_scale", 1.0))
            lr_1 = (
                self._cur_adam_lr * float(opt.adam.param_groups[1].get("lr_scale", 1.0))
                if len(opt.adam.param_groups) >= 2
                else lr_0
            )
            gns = opt._sr26_adam_engine.step_and_clip(
                lr_0=lr_0,
                wd_0=opt.emb_wd,
                lr_1=lr_1,
                wd_1=0.0,
                b1=opt.b1,
                b2=self._cur_b2_head_eff,
                eps=1e-8,
                adam_opt=opt.adam,
            )
            self._step_stats["gnorm_emb"] = gns[0]
            self._step_stats["gnorm_adam"] = gns[1]

    @torch.no_grad()
    def patched_a8_finish(self) -> dict[str, torch.Tensor]:
        if not getattr(self, "_sr26_overlap_active", False) or not getattr(self.opt, "_sr26_active", False):
            return orig_finish(self)

        assert self._armed, "finish_step() called without begin_backward_overlap()!"
        cur_stream = self._cur_stream()
        if hasattr(self, "_drain_unlaunched_hooks_before_finish"):
            self._drain_unlaunched_hooks_before_finish(cur_stream)
        self._armed = False

        import optim_zero1 as OZ

        opt = self.opt
        cur_stream.wait_event(self._ev_muon_ready)

        lr_t = opt._sched_gpu[0]
        mom_t = opt._sched_gpu[1]
        v_alpha_muon = opt._sched_gpu[2]
        bc2_muon = opt._sched_gpu[3]
        fball_scale_t = opt._sched_gpu[7]
        clip_muon = self._clip_muon_buf

        for key in self.sorted_keys_desc:
            d_out, d_in = key
            out_sh_buf = opt._sr26_newP_bf16_sh_bufs[key]
            if opt.muon_wd > 0.0:
                fn = OZ._muon_shard_c_col_wd if d_out < d_in else OZ._muon_shard_c_row_wd
                if _fn_accepts_out_bf16(fn):
                    newP_bf16_sh = fn(
                        opt.P_sh[key], opt.pn_init[key], opt.g_sh_buf[key], opt.buf_sh[key], opt.v_bufs[key],
                        clip_muon, mom_t, lr_t, opt.muon_wd, v_alpha_muon, bc2_muon, fball_scale_t, opt.act_dtype,
                        out_bf16=out_sh_buf,
                    )
                else:
                    newP_bf16_sh = fn(
                        opt.P_sh[key], opt.pn_init[key], opt.g_sh_buf[key], opt.buf_sh[key], opt.v_bufs[key],
                        clip_muon, mom_t, lr_t, opt.muon_wd, v_alpha_muon, bc2_muon, fball_scale_t, opt.act_dtype,
                    ).contiguous()
                    self._rec_stream(newP_bf16_sh, self.ag_stream)
                    self._live_tensors.append(newP_bf16_sh)
            else:
                fn = OZ._muon_shard_c_col if d_out < d_in else OZ._muon_shard_c_row
                if _fn_accepts_out_bf16(fn):
                    newP_bf16_sh = fn(
                        opt.P_sh[key], opt.pn_init[key], opt.g_sh_buf[key], opt.buf_sh[key], opt.v_bufs[key],
                        clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_scale_t, opt.act_dtype,
                        out_bf16=out_sh_buf,
                    )
                else:
                    newP_bf16_sh = fn(
                        opt.P_sh[key], opt.pn_init[key], opt.g_sh_buf[key], opt.buf_sh[key], opt.v_bufs[key],
                        clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_scale_t, opt.act_dtype,
                    ).contiguous()
                    self._rec_stream(newP_bf16_sh, self.ag_stream)
                    self._live_tensors.append(newP_bf16_sh)

            ev_ns = self._ns_events[key]
            ev_ns.record(cur_stream)

            with self._stream_ctx(self.ag_stream):
                self.ag_stream.wait_event(ev_ns)
                wk_ag = self._all_gather_async(opt.w_act_tot[key], newP_bf16_sh)
                if wk_ag is not None:
                    wk_ag.wait()
                self._sr26_muon_plan.unpack_bucket(key)

        cur_stream.wait_stream(self.ag_stream)
        cur_stream.wait_stream(self.adam_stream)
        cur_stream.wait_stream(self.head_stream)

        if opt.head_surface_rows is None:
            opt.head.copy_(opt.head_act[: opt.head_vocab])
        _mark_opt_model_dirty(opt)

        self._live_tensors.clear()
        return self._step_stats

    cls._init_sr26_overlap = _init_sr26_overlap
    cls.__init__ = patched_a8_init
    cls.reset_state = patched_a8_reset
    cls.begin_backward_overlap = patched_a8_begin
    cls._launch_mtp_on_head_stream = patched_a8_launch_mtp
    cls._on_muon_layer_param = patched_a8_on_muon
    if has_joined_adam:
        cls._run_adam_step_on_adam_stream = patched_a8_run_adam
    else:
        cls._on_emb_param = patched_a8_on_emb
    cls.finish_step = patched_a8_finish
    cls._SR26_A8_INSTALLED = True


def set_a8_abc_mode(
    opt,
    oz_module,
    sr52_module=None,
    mtp_opt=None,
    enabled: bool = True,
) -> None:
    """Toggles cleanly between unmodified stock (`enabled=False`) and unified A8 `Part A+B+C` (`enabled=True`)."""
    if sr52_module is not None and hasattr(sr52_module, "set_sr52_enabled"):
        sr52_module.set_sr52_enabled(oz_module, enabled)

    if not enabled:
        if getattr(opt, "_sr26_adam_engine", None) is not None:
            opt._sr26_adam_engine._ext_step_dirty = True
        if mtp_opt is not None and getattr(mtp_opt, "_sr26_mtp_engine", None) is not None:
            mtp_opt._sr26_mtp_engine._ext_step_dirty = True

    a8_eng = getattr(opt, "_a8_overlap", None)
    if enabled:
        opt._sr26_active = _use_triton_for_device(opt.dev)
        if a8_eng is not None and getattr(a8_eng, "_can_enable", False):
            a8_eng.enabled = True
            a8_eng._sr26_overlap_active = bool(
                opt._sr26_active and getattr(a8_eng, "_sr26_muon_plan", None) is not None
            )
    else:
        opt._sr26_active = False
        if a8_eng is not None:
            a8_eng._armed = False
            a8_eng.enabled = False
        if len(opt.groups) > 0 and len(opt.g_tot_buf) == 0:
            for key in opt.groups:
                d_out, d_in = key
                opt.g_tot_buf[key] = torch.zeros(
                    (len(opt.padded_idx[key]), d_out, d_in), dtype=torch.float32, device=opt.dev
                )

