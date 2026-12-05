"""Area A9 Part B v4 (`sr-27`): 3-Stage Completion-Ordered `AllGather` + Coalesced Direct-Slab Stage-2
SM90 `64x64` Multi-Tile Coarsened Parameter Unpack & Compact Active-Row `DualSurface` Head Fold.

Eliminates exposed `all_gather_into_tensor`, `LEX.fold_surface_rows_`, and the `136..362` serial
mixed-dtype/transposed `torch._foreach_copy_` launches in `ShardedInklingMuonH.step()` across both
unsharded Adam and `Part C` (`ZeRO-1 Adam`, where `Adam` runs before `PolarExpress`):
  - **Phase 0 (`lm_head`)**: `prelaunch_head_ag_and_fold` launches `head_act_pad` BF16 `AllGather`
    + 1-launch SM90 `_fold_head_active_quads_kernel` on `_unpack_stream` immediately as Muon RS frees
    `WORLD`, overlapping with `sq_muon` `all_reduce` on `pg_ctrl` and Stage-0 `(D, I)` `PolarExpress`.
  - **Stage 0 (`b0 = ag_group_order[:1]`, `(D, I)` MLP, `71-73%` of bytes)**: `PolarExpress` -> `AllGather`
    -> immediate 1-launch SM90 Triton `bucket0` unpack on `_unpack_stream` overlapped with Stage-1 `(D, D)` `PolarExpress`.
  - **Stage 1 (`b1 = ag_group_order[1:2]`, `(D, D)` Q/O, `18-22%` of bytes)**: `PolarExpress` -> `AllGather`
    -> immediate 1-launch SM90 Triton `bucket1` unpack on `_unpack_stream` overlapped with Stage-2 `PolarExpress`.
  - **Stage 2 (`b2 = ag_group_order[2:]`, `<=5` small groups coalesced into `b2_sh_slab -> w_act_b2_slab`, `6-9%` of bytes)**:
    1 single coalesced `all_gather_into_tensor` + direct-slab 1-launch SM90 Triton `bucket2` unpack into `p.data`
    (eliminating 4 small NCCL collectives and intermediate `w_act_tot` copies), overlapped with `non_2d` unpack /
    `opt.adam.step()` / `mtp_opt.step()` and guarded by `blk0` forward pre-hooks.

Preserves **0.0 ULP exact math**, **zero `torch.inference_mode()` overhead**, and **100% unchanged `P_sh`
ownership and `rank_state_dict()` / `load_rank_state_dict()` checkpoint cross-compatibility**.
"""
from __future__ import annotations

import os
import weakref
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

import lexical as LEX

BLOCK_UNPACK_M = 64
BLOCK_UNPACK_N = 64


def choose_tiles_per_cta(total_tiles: int) -> int:
    if total_tiles >= 4096:
        return 4
    if total_tiles >= 1024:
        return 2
    return 1


def build_active_surface_quads(
    surf_rows: torch.Tensor, V: int | None = None, device: torch.device | None = None
) -> torch.Tensor:
    """Builds compact `[N_active, 4]` `int32` `(row, r0, r1, r2)` table skipping all pure-owner rows."""
    n_rows = int(surf_rows.shape[0]) if V is None else int(V)
    r = surf_rows[:n_rows]
    idx = torch.arange(n_rows, device=r.device, dtype=r.dtype)
    active = (r[:, 0] != idx) | (r[:, 1] != idx) | (r[:, 2] != idx)
    quads = torch.cat((idx[active].unsqueeze(1), r[active]), dim=1)
    out_dev = r.device if device is None else device
    return quads.to(device=out_dev, dtype=torch.int32).contiguous()


if _HAS_TRITON:
    @triton.jit
    def _bucket_unpack_params_kernel(
        SRC_PTRS,
        DST_PTRS,
        CUM_TILES,
        MAT_META,
        N_MATS: tl.constexpr,
        LOG2_STEPS: tl.constexpr,
        SRC_BF16: tl.constexpr,
        ALL_DST_FP32: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """2D-tiled `(BLOCK_M, BLOCK_N)` multi-matrix unpack (`src_slab -> p.data`) with in-CTA `tl.trans`."""
        pid = tl.program_id(0)

        lo = 0
        for s in tl.static_range(LOG2_STEPS - 1, -1, -1):
            cand = lo + (1 << s)
            if cand < N_MATS:
                c_val = tl.load(CUM_TILES + cand)
                lo = tl.where(c_val <= pid, cand, lo)

        m = lo
        t_base = tl.load(CUM_TILES + m)
        t_loc = pid - t_base

        meta_off = m * 5
        d_out = tl.load(MAT_META + meta_off + 0)
        d_in = tl.load(MAT_META + meta_off + 1)
        n_tiles_c = tl.load(MAT_META + meta_off + 2)
        is_trans = tl.load(MAT_META + meta_off + 3)

        tr = t_loc // n_tiles_c
        tc = t_loc % n_tiles_c
        offs_r = tr * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_c = tc * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (offs_r[:, None] < d_out) & (offs_c[None, :] < d_in)

        src_u64 = tl.load(SRC_PTRS + m)
        dst_u64 = tl.load(DST_PTRS + m)
        src_ptr = src_u64.to(tl.pointer_type(tl.bfloat16 if SRC_BF16 else tl.float32))
        src_idx = offs_r[:, None].to(tl.int64) * d_in.to(tl.int64) + offs_c[None, :].to(tl.int64)
        tile = tl.load(src_ptr + src_idx, mask=mask, other=0.0)

        if ALL_DST_FP32:
            dst_ptr_f32 = dst_u64.to(tl.pointer_type(tl.float32))
            val_f32 = tile.to(tl.float32)
            if is_trans == 0:
                tl.store(dst_ptr_f32 + src_idx, val_f32, mask=mask)
            else:
                val_T = tl.trans(val_f32)
                mask_T = (offs_c[:, None] < d_in) & (offs_r[None, :] < d_out)
                dst_idx_T = offs_c[:, None].to(tl.int64) * d_out.to(tl.int64) + offs_r[None, :].to(tl.int64)
                tl.store(dst_ptr_f32 + dst_idx_T, val_T, mask=mask_T)
        else:
            dst_is_bf16 = tl.load(MAT_META + meta_off + 4)
            if dst_is_bf16 != 0:
                dst_ptr_bf16 = dst_u64.to(tl.pointer_type(tl.bfloat16))
                val_bf16 = tile.to(tl.bfloat16)
                if is_trans == 0:
                    tl.store(dst_ptr_bf16 + src_idx, val_bf16, mask=mask)
                else:
                    val_T = tl.trans(val_bf16)
                    mask_T = (offs_c[:, None] < d_in) & (offs_r[None, :] < d_out)
                    dst_idx_T = offs_c[:, None].to(tl.int64) * d_out.to(tl.int64) + offs_r[None, :].to(tl.int64)
                    tl.store(dst_ptr_bf16 + dst_idx_T, val_T, mask=mask_T)
            else:
                dst_ptr_f32 = dst_u64.to(tl.pointer_type(tl.float32))
                val_f32 = tile.to(tl.float32)
                if is_trans == 0:
                    tl.store(dst_ptr_f32 + src_idx, val_f32, mask=mask)
                else:
                    val_T = tl.trans(val_f32)
                    mask_T = (offs_c[:, None] < d_in) & (offs_r[None, :] < d_out)
                    dst_idx_T = offs_c[:, None].to(tl.int64) * d_out.to(tl.int64) + offs_r[None, :].to(tl.int64)
                    tl.store(dst_ptr_f32 + dst_idx_T, val_T, mask=mask_T)

    @triton.jit
    def _fold_head_surface_kernel(
        W_PTR,
        ROWS_PTR,
        D_STRIDE: tl.constexpr,
        S1: tl.constexpr,
        S2: tl.constexpr,
        S3: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-alloc disjoint-owner `DualSurface` right-half fold (`W[:, D//2:]`) in-place."""
        row = tl.program_id(0)
        row_64 = row.to(tl.int64)
        r_base = row_64 * 3
        r0 = tl.load(ROWS_PTR + r_base + 0)
        r1 = tl.load(ROWS_PTR + r_base + 1)
        r2 = tl.load(ROWS_PTR + r_base + 2)

        w0: tl.constexpr = S2 - S1
        w1: tl.constexpr = S3 - S2
        w2: tl.constexpr = D_STRIDE - S3

        if r0 != row:
            r0_64 = r0.to(tl.int64)
            for c0 in tl.static_range(0, w0, BLOCK_D):
                offs = c0 + tl.arange(0, BLOCK_D)
                m = offs < w0
                col_64 = (S1 + offs).to(tl.int64)
                val = tl.load(W_PTR + r0_64 * D_STRIDE + col_64, mask=m)
                tl.store(W_PTR + row_64 * D_STRIDE + col_64, val, mask=m)

        if r1 != row:
            r1_64 = r1.to(tl.int64)
            for c0 in tl.static_range(0, w1, BLOCK_D):
                offs = c0 + tl.arange(0, BLOCK_D)
                m = offs < w1
                col_64 = (S2 + offs).to(tl.int64)
                val = tl.load(W_PTR + r1_64 * D_STRIDE + col_64, mask=m)
                tl.store(W_PTR + row_64 * D_STRIDE + col_64, val, mask=m)

        if r2 != row:
            r2_64 = r2.to(tl.int64)
            for c0 in tl.static_range(0, w2, BLOCK_D):
                offs = c0 + tl.arange(0, BLOCK_D)
                m = offs < w2
                col_64 = (S3 + offs).to(tl.int64)
                val = tl.load(W_PTR + r2_64 * D_STRIDE + col_64, mask=m)
                tl.store(W_PTR + row_64 * D_STRIDE + col_64, val, mask=m)

    @triton.jit
    def _bucket_unpack_multitile_kernel(
        SRC_PTRS,
        DST_PTRS,
        CUM_TILES,
        MAT_META,
        TOTAL_TILES,
        N_MATS: tl.constexpr,
        LOG2_STEPS: tl.constexpr,
        SRC_BF16: tl.constexpr,
        ALL_DST_FP32: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        TILES_PER_CTA: tl.constexpr,
        ALL_ALIGNED_64: tl.constexpr = False,
        ANY_TRANS: tl.constexpr = True,
    ):
        """Coarsened `(BLOCK_M, BLOCK_N)` multi-tile unpack (`TILES_PER_CTA` tiles/CTA, 1 binary search/CTA)
        with 128-bit `v4.b32` SM90 vectorization, `L1::evict_first` streaming loads, and zero-smem 1D `ANY_TRANS=False` fast path.
        """
        pid = tl.program_id(0)
        t0 = pid * TILES_PER_CTA

        # Single L1 binary search over strictly increasing `CUM_TILES[0..N_MATS]` for `t0`.
        lo = 0
        for s in tl.static_range(LOG2_STEPS - 1, -1, -1):
            cand = lo + (1 << s)
            if cand < N_MATS:
                c_val = tl.load(CUM_TILES + cand)
                lo = tl.where(c_val <= t0, cand, lo)

        m = lo
        t_base = tl.load(CUM_TILES + m)
        t_next = tl.load(CUM_TILES + m + 1)

        for k in tl.static_range(0, TILES_PER_CTA):
            t = t0 + k
            if t < TOTAL_TILES:
                if k > 0:
                    if t >= t_next:
                        m = m + 1
                        t_base = t_next
                        t_next = tl.load(CUM_TILES + m + 1)

                t_loc = t - t_base
                meta_off = m * 5
                d_out = tl.load(MAT_META + meta_off + 0)
                d_in = tl.load(MAT_META + meta_off + 1)
                n_tiles_c = tl.load(MAT_META + meta_off + 2)
                is_trans = tl.load(MAT_META + meta_off + 3)

                src_u64 = tl.load(SRC_PTRS + m)
                dst_u64 = tl.load(DST_PTRS + m)

                if ALL_ALIGNED_64 and (not ANY_TRANS):
                    # Pure 1D 128-bit streaming unpack (0 shared memory, 0 bar.sync, sequential DRAM bursts!)
                    elem_base = t_loc.to(tl.int64) * (BLOCK_M * BLOCK_N)
                    src_base = tl.multiple_of(
                        src_u64.to(tl.pointer_type(tl.bfloat16 if SRC_BF16 else tl.float32)) + elem_base, 16
                    )
                    if ALL_DST_FP32:
                        dst_base = tl.multiple_of(dst_u64.to(tl.pointer_type(tl.float32)) + elem_base, 16)
                        for sub in tl.static_range(0, BLOCK_M * BLOCK_N, 512):
                            offs_1d = sub + tl.arange(0, 512)
                            vec = tl.load(src_base + offs_1d, eviction_policy="evict_first")
                            tl.store(dst_base + offs_1d, vec.to(tl.float32))
                    else:
                        dst_base = tl.multiple_of(dst_u64.to(tl.pointer_type(tl.bfloat16)) + elem_base, 16)
                        for sub in tl.static_range(0, BLOCK_M * BLOCK_N, 1024):
                            offs_1d = sub + tl.arange(0, 1024)
                            vec = tl.load(src_base + offs_1d, eviction_policy="evict_first")
                            tl.store(dst_base + offs_1d, vec.to(tl.bfloat16))
                elif ALL_ALIGNED_64:
                    # Unpredicated 128-bit `v4.b32` 2D unpack with SM90 `ldmatrix.trans` before BF16->FP32 widening
                    tr = t_loc // n_tiles_c
                    tc = t_loc % n_tiles_c
                    d_out_a = tl.multiple_of(d_out, BLOCK_M)
                    d_in_a = tl.multiple_of(d_in, BLOCK_N)
                    offs_r = tr * BLOCK_M + tl.arange(0, BLOCK_M)
                    offs_c = tc * BLOCK_N + tl.arange(0, BLOCK_N)
                    src_ptr = tl.multiple_of(
                        src_u64.to(tl.pointer_type(tl.bfloat16 if SRC_BF16 else tl.float32)), 16
                    )
                    src_ptrs_2d = (src_ptr + offs_r[:, None].to(tl.int64) * d_in_a.to(tl.int64)) + offs_c[None, :]
                    tile = tl.load(src_ptrs_2d, eviction_policy="evict_first")
                    if ALL_DST_FP32:
                        dst_ptr_f32 = tl.multiple_of(dst_u64.to(tl.pointer_type(tl.float32)), 16)
                        if is_trans == 0:
                            dst_ptrs_2d = (dst_ptr_f32 + offs_r[:, None].to(tl.int64) * d_in_a.to(tl.int64)) + offs_c[None, :]
                            tl.store(dst_ptrs_2d, tile.to(tl.float32))
                        else:
                            val_T = tl.trans(tile)
                            dst_ptrs_T = (dst_ptr_f32 + offs_c[:, None].to(tl.int64) * d_out_a.to(tl.int64)) + offs_r[None, :]
                            tl.store(dst_ptrs_T, val_T.to(tl.float32))
                    else:
                        dst_ptr_bf16 = tl.multiple_of(dst_u64.to(tl.pointer_type(tl.bfloat16)), 16)
                        if is_trans == 0:
                            dst_ptrs_2d = (dst_ptr_bf16 + offs_r[:, None].to(tl.int64) * d_in_a.to(tl.int64)) + offs_c[None, :]
                            tl.store(dst_ptrs_2d, tile.to(tl.bfloat16))
                        else:
                            val_T = tl.trans(tile)
                            dst_ptrs_T = (dst_ptr_bf16 + offs_c[:, None].to(tl.int64) * d_out_a.to(tl.int64)) + offs_r[None, :]
                            tl.store(dst_ptrs_T, val_T.to(tl.bfloat16))
                else:
                    # Masked general fallback keeping inner `offs_c` in `int32` for contiguous lane vectorization
                    tr = t_loc // n_tiles_c
                    tc = t_loc % n_tiles_c
                    offs_r = tr * BLOCK_M + tl.arange(0, BLOCK_M)
                    offs_c = tc * BLOCK_N + tl.arange(0, BLOCK_N)
                    mask = (offs_r[:, None] < d_out) & (offs_c[None, :] < d_in)

                    src_ptr = src_u64.to(tl.pointer_type(tl.bfloat16 if SRC_BF16 else tl.float32))
                    row_off = offs_r[:, None].to(tl.int64) * d_in.to(tl.int64)
                    tile = tl.load((src_ptr + row_off) + offs_c[None, :], mask=mask, other=0.0, eviction_policy="evict_first")

                    if ALL_DST_FP32:
                        dst_ptr_f32 = dst_u64.to(tl.pointer_type(tl.float32))
                        if is_trans == 0:
                            tl.store((dst_ptr_f32 + row_off) + offs_c[None, :], tile.to(tl.float32), mask=mask)
                        else:
                            val_T = tl.trans(tile).to(tl.float32)
                            mask_T = (offs_c[:, None] < d_in) & (offs_r[None, :] < d_out)
                            col_off_T = offs_c[:, None].to(tl.int64) * d_out.to(tl.int64)
                            tl.store((dst_ptr_f32 + col_off_T) + offs_r[None, :], val_T, mask=mask_T)
                    else:
                        dst_is_bf16 = tl.load(MAT_META + meta_off + 4)
                        if dst_is_bf16 != 0:
                            dst_ptr_bf16 = dst_u64.to(tl.pointer_type(tl.bfloat16))
                            if is_trans == 0:
                                tl.store((dst_ptr_bf16 + row_off) + offs_c[None, :], tile.to(tl.bfloat16), mask=mask)
                            else:
                                val_T = tl.trans(tile).to(tl.bfloat16)
                                mask_T = (offs_c[:, None] < d_in) & (offs_r[None, :] < d_out)
                                col_off_T = offs_c[:, None].to(tl.int64) * d_out.to(tl.int64)
                                tl.store((dst_ptr_bf16 + col_off_T) + offs_r[None, :], val_T, mask=mask_T)
                        else:
                            dst_ptr_f32 = dst_u64.to(tl.pointer_type(tl.float32))
                            if is_trans == 0:
                                tl.store((dst_ptr_f32 + row_off) + offs_c[None, :], tile.to(tl.float32), mask=mask)
                            else:
                                val_T = tl.trans(tile).to(tl.float32)
                                mask_T = (offs_c[:, None] < d_in) & (offs_r[None, :] < d_out)
                                col_off_T = offs_c[:, None].to(tl.int64) * d_out.to(tl.int64)
                                tl.store((dst_ptr_f32 + col_off_T) + offs_r[None, :], val_T, mask=mask_T)

    @triton.jit
    def _fold_head_active_quads_kernel(
        W_PTR,
        QUADS_PTR,
        D_STRIDE: tl.constexpr,
        S1: tl.constexpr,
        S2: tl.constexpr,
        S3: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Compact active-row-only `DualSurface` right-half fold (`W[:, D//2:]`) in-place (`0` owner-row CTAs)
        with `num_warps=1` 128-bit `v4.b32` / 64-bit `v2.b32` SM90 vectorization.
        """
        pid_64 = tl.program_id(0).to(tl.int64) * 4
        row = tl.load(QUADS_PTR + pid_64 + 0)
        r0 = tl.load(QUADS_PTR + pid_64 + 1)
        r1 = tl.load(QUADS_PTR + pid_64 + 2)
        r2 = tl.load(QUADS_PTR + pid_64 + 3)
        row_64 = row.to(tl.int64)

        w0: tl.constexpr = S2 - S1
        w1: tl.constexpr = S3 - S2
        w2: tl.constexpr = D_STRIDE - S3
        aligned16: tl.constexpr = (D_STRIDE % 8 == 0) and (S1 % 8 == 0) and (S2 % 8 == 0) and (S3 % 8 == 0)

        bd0: tl.constexpr = (
            256 if (w0 >= 256 and w0 % 256 == 0) else (
                128 if (w0 >= 128 and w0 % 128 == 0) else (
                    64 if (w0 >= 64 and w0 % 64 == 0) else (
                        32 if (w0 >= 32 and w0 % 32 == 0) else BLOCK_D
                    )
                )
            )
        )
        bd1: tl.constexpr = (
            256 if (w1 >= 256 and w1 % 256 == 0) else (
                128 if (w1 >= 128 and w1 % 128 == 0) else (
                    64 if (w1 >= 64 and w1 % 64 == 0) else (
                        32 if (w1 >= 32 and w1 % 32 == 0) else BLOCK_D
                    )
                )
            )
        )
        bd2: tl.constexpr = (
            256 if (w2 >= 256 and w2 % 256 == 0) else (
                128 if (w2 >= 128 and w2 % 128 == 0) else (
                    64 if (w2 >= 64 and w2 % 64 == 0) else (
                        32 if (w2 >= 32 and w2 % 32 == 0) else BLOCK_D
                    )
                )
            )
        )

        if r0 != row:
            r0_64 = r0.to(tl.int64)
            src0 = W_PTR + r0_64 * D_STRIDE + S1
            dst0 = W_PTR + row_64 * D_STRIDE + S1
            if aligned16:
                src0 = tl.multiple_of(src0, 16)
                dst0 = tl.multiple_of(dst0, 16)
            for c0 in tl.static_range(0, w0, bd0):
                offs = c0 + tl.arange(0, bd0)
                if w0 % bd0 == 0:
                    val = tl.load(src0 + offs, eviction_policy="evict_first")
                    tl.store(dst0 + offs, val)
                else:
                    m = offs < w0
                    val = tl.load(src0 + offs, mask=m, eviction_policy="evict_first")
                    tl.store(dst0 + offs, val, mask=m)

        if r1 != row:
            r1_64 = r1.to(tl.int64)
            src1 = W_PTR + r1_64 * D_STRIDE + S2
            dst1 = W_PTR + row_64 * D_STRIDE + S2
            if aligned16:
                src1 = tl.multiple_of(src1, 16)
                dst1 = tl.multiple_of(dst1, 16)
            for c0 in tl.static_range(0, w1, bd1):
                offs = c0 + tl.arange(0, bd1)
                if w1 % bd1 == 0:
                    val = tl.load(src1 + offs, eviction_policy="evict_first")
                    tl.store(dst1 + offs, val)
                else:
                    m = offs < w1
                    val = tl.load(src1 + offs, mask=m, eviction_policy="evict_first")
                    tl.store(dst1 + offs, val, mask=m)

        if r2 != row:
            r2_64 = r2.to(tl.int64)
            src2 = W_PTR + r2_64 * D_STRIDE + S3
            dst2 = W_PTR + row_64 * D_STRIDE + S3
            if aligned16:
                src2 = tl.multiple_of(src2, 16)
                dst2 = tl.multiple_of(dst2, 16)
            for c0 in tl.static_range(0, w2, bd2):
                offs = c0 + tl.arange(0, bd2)
                if w2 % bd2 == 0:
                    val = tl.load(src2 + offs, eviction_policy="evict_first")
                    tl.store(dst2 + offs, val)
                else:
                    m = offs < w2
                    val = tl.load(src2 + offs, mask=m, eviction_policy="evict_first")
                    tl.store(dst2 + offs, val, mask=m)


class _UnpackBucketPlan:
    """Precomputed GPU metadata for Triton unpacking of a matrix bucket (`w_act_tot` or direct coalesced slab).

    When a bucket mixes `64x64`-aligned matrices (e.g. `b2` K/V/`rel_linear` = `90–98%` of `b2` bytes) with tiny
    `<64`-row matrices (`rel_proj`/`sconv`/`sink`), automatically splits into a zero-smem/unpredicated `64x64`
    `v4.b32` fast sub-plan plus a compact `16x64` tail sub-plan so large K/V matrices never fall back to masked scalar loads.
    """

    def __init__(
        self,
        opt,
        oi_list: list[int],
        src_override: dict[int, torch.Tensor] | None = None,
        *,
        block_m: int = BLOCK_UNPACK_M,
        block_n: int = BLOCK_UNPACK_N,
        allow_split: bool = True,
    ):
        self.oi_list = list(oi_list)
        self.n_mats = len(self.oi_list)
        self.dev = opt.dev
        self.src_bf16 = (opt.act_dtype == torch.bfloat16)
        self._src_override = dict(src_override) if src_override is not None else None
        self.block_m = int(block_m)
        self.block_n = int(block_n)
        self._allow_split = bool(allow_split)
        self._subplans: tuple[_UnpackBucketPlan, _UnpackBucketPlan] | None = None
        self.total_tiles = 0
        self.tiles_per_cta = 1
        self.num_ctas = 0
        self.all_dst_fp32 = True
        self.all_aligned_64 = False
        self.any_trans = True
        self.log2_steps = max(1, (self.n_mats - 1).bit_length()) if self.n_mats > 0 else 1
        self.src_ptrs = None
        self.dst_ptrs = None
        self.cum_tiles = None
        self.mat_meta = None
        self._fallback_dsts = []
        self._fallback_srcs = []
        if self.n_mats > 0:
            self.refresh(opt)

    def _get_src_dst(self, opt, oi: int):
        key, pos = opt.param_to_slot[oi]
        if self._src_override is not None and oi in self._src_override:
            src_t = self._src_override[oi]
        else:
            src_t = opt.w_act_tot[key][pos]
        dst_t = opt.muon_params[oi].data
        return key, src_t, dst_t

    def refresh(self, opt):
        if self.n_mats == 0:
            self._subplans = None
            return

        if self._allow_split and self.block_m == 64 and self.block_n == 64:
            fast_ois = []
            tail_ois = []
            for oi in self.oi_list:
                (d_out, d_in), src_t, dst_t = self._get_src_dst(opt, oi)
                sp = int(src_t.data_ptr())
                dp = int(dst_t.data_ptr())
                if (
                    d_out > 0
                    and d_in > 0
                    and (d_out % 64 == 0)
                    and (d_in % 64 == 0)
                    and (sp % 16 == 0)
                    and (dp % 16 == 0)
                ):
                    fast_ois.append(oi)
                else:
                    tail_ois.append(oi)
            if fast_ois and tail_ois:
                tail_bm = 16 if self.block_n == 64 else self.block_m
                if (
                    self._subplans is not None
                    and self._subplans[0].oi_list == fast_ois
                    and self._subplans[1].oi_list == tail_ois
                ):
                    self._subplans[0]._src_override = self._src_override
                    self._subplans[1]._src_override = self._src_override
                    self._subplans[0].refresh(opt)
                    self._subplans[1].refresh(opt)
                else:
                    p_fast = _UnpackBucketPlan(
                        opt, fast_ois, self._src_override, block_m=64, block_n=64, allow_split=False
                    )
                    p_tail = _UnpackBucketPlan(
                        opt, tail_ois, self._src_override, block_m=tail_bm, block_n=64, allow_split=False
                    )
                    self._subplans = (p_fast, p_tail)
                self.total_tiles = self._subplans[0].total_tiles + self._subplans[1].total_tiles
                return
            self._subplans = None

        bm = self.block_m
        bn = self.block_n
        src_p = []
        dst_p = []
        cum = [0]
        meta = []
        fb_dsts = []
        fb_srcs = []
        all_fp32 = True
        all_bf16 = True
        any_tr = False
        aligned_bm_bn = (bm >= 16 and bn >= 16 and ((bm * bn) % 1024 == 0))

        for oi in self.oi_list:
            (d_out, d_in), src_t, dst_t = self._get_src_dst(opt, oi)
            assert src_t.is_contiguous() and dst_t.is_contiguous()
            is_tr = 1 if opt.is_transposed[oi] else 0
            if is_tr != 0:
                any_tr = True
            is_bf16 = 1 if (dst_t.dtype == torch.bfloat16) else 0
            if is_bf16 != 0:
                all_fp32 = False
            else:
                all_bf16 = False
                assert dst_t.dtype == torch.float32, f"Unsupported param dtype: {dst_t.dtype}"

            sp = int(src_t.data_ptr())
            dp = int(dst_t.data_ptr())
            if (d_out <= 0) or (d_in <= 0) or (d_out % bm != 0) or (d_in % bn != 0) or (sp % 16 != 0) or (dp % 16 != 0):
                aligned_bm_bn = False

            nt_r = (d_out + bm - 1) // bm
            nt_c = (d_in + bn - 1) // bn
            cum.append(cum[-1] + nt_r * nt_c)
            src_p.append(sp)
            dst_p.append(dp)
            meta.append((d_out, d_in, nt_c, is_tr, is_bf16))

            fb_dsts.append(dst_t)
            fb_srcs.append(src_t.t() if is_tr else src_t)

        self.total_tiles = cum[-1]
        self.tiles_per_cta = choose_tiles_per_cta(self.total_tiles)
        self.num_ctas = (self.total_tiles + self.tiles_per_cta - 1) // self.tiles_per_cta
        self.all_dst_fp32 = all_fp32
        self.all_aligned_64 = bool(aligned_bm_bn and (all_fp32 or all_bf16))
        self.any_trans = any_tr
        self._fallback_dsts = fb_dsts
        self._fallback_srcs = fb_srcs
        self.src_ptrs = torch.tensor(src_p, dtype=torch.int64, device=self.dev)
        self.dst_ptrs = torch.tensor(dst_p, dtype=torch.int64, device=self.dev)
        self.cum_tiles = torch.tensor(cum, dtype=torch.int32, device=self.dev)
        self.mat_meta = torch.tensor(meta, dtype=torch.int32, device=self.dev).contiguous()

    def launch(self, use_triton: bool):
        if self.n_mats == 0 or self.total_tiles == 0:
            return
        if self._subplans is not None:
            self._subplans[0].launch(use_triton)
            self._subplans[1].launch(use_triton)
            return
        if use_triton and _HAS_TRITON:
            _bucket_unpack_multitile_kernel[(self.num_ctas,)](
                self.src_ptrs,
                self.dst_ptrs,
                self.cum_tiles,
                self.mat_meta,
                self.total_tiles,
                N_MATS=self.n_mats,
                LOG2_STEPS=self.log2_steps,
                SRC_BF16=self.src_bf16,
                ALL_DST_FP32=self.all_dst_fp32,
                BLOCK_M=self.block_m,
                BLOCK_N=self.block_n,
                TILES_PER_CTA=self.tiles_per_cta,
                ALL_ALIGNED_64=self.all_aligned_64,
                ANY_TRANS=self.any_trans,
                num_warps=4 if (self.all_aligned_64 or self.block_m <= 16) else 8,
            )
        else:
            torch._foreach_copy_(self._fallback_dsts, self._fallback_srcs)


def _ensure_inkling_ckpt_hooked():
    """Idempotently hook `inkling_ckpt.split_block` (and `dispatch_block` when present, e.g. Area A10)
    so `1.2B` (`ckpt=split` / `sac_mm` / `sac_post` / `mlp_only`) fires block-entry callbacks.
    """
    try:
        import inkling_ckpt as _ickpt
    except Exception:
        return
    if getattr(_ickpt, "_sr27_split_hooked", False):
        return
    orig_split = _ickpt.split_block

    def _hooked_split_block(M, blk, hidden_states, normed_blocks, messages, meta):
        cb = getattr(blk, "_sr27_ag_cb", None)
        if cb is not None:
            cb()
        return orig_split(M, blk, hidden_states, normed_blocks, messages, meta)

    _ickpt.split_block = _hooked_split_block
    orig_dispatch = getattr(_ickpt, "dispatch_block", None)
    if callable(orig_dispatch):
        def _hooked_dispatch_block(M, blk, hidden_states, normed_blocks, messages, meta):
            cb = getattr(blk, "_sr27_ag_cb", None)
            if cb is not None:
                cb()
            return orig_dispatch(M, blk, hidden_states, normed_blocks, messages, meta)

        _ickpt.dispatch_block = _hooked_dispatch_block
    _ickpt._sr27_split_hooked = True


def _ensure_model_attn_hooked(blk0) -> bool:
    """Idempotently hook `_attn_call` via `blk0.forward.__globals__` (never `sys.modules`) so Layer-0
    post-attention MLP wait fires right after `band_attn` / `inkling_attn_fused` launches in both
    `Block.forward` (`130M`/`300M`/`520M`) and `inkling_ckpt.split_block` (`1.2B`).
    """
    fwd_fn = getattr(blk0, "forward", None)
    g = getattr(fwd_fn, "__globals__", None)
    if not isinstance(g, dict) or "_attn_call" not in g:
        return False
    if not g.get("_sr27_attn_call_hooked", False):
        orig_attn_call = g.get("_sr27_orig_attn_call", g["_attn_call"])
        g["_sr27_orig_attn_call"] = orig_attn_call

        def _hooked_attn_call(blk, *args, **kwargs):
            out = orig_attn_call(blk, *args, **kwargs)
            cb = getattr(blk, "_sr27_post_attn_cb", None)
            if cb is not None:
                cb()
            return out

        g["_attn_call"] = _hooked_attn_call
        g["_sr27_attn_call_hooked"] = True
    return True


class SR27AsyncAllGatherEngine:
    """Manages 3-stage completion-ordered `PolarExpress -> AllGather` overlap + direct-slab Stage-2 Triton unpack & head fold."""

    def __init__(self, opt, ag_pg=None, enable_async_overlap: bool | None = None):
        self._opt_ref = weakref.ref(opt)
        self.dev = opt.dev
        self.ag_pg = ag_pg
        self.use_cuda = (self.dev.type == "cuda")
        if enable_async_overlap is None:
            self.enable_async_overlap = (os.environ.get("SR27_DISABLE_AG_OVERLAP", "0") != "1")
        else:
            self.enable_async_overlap = bool(enable_async_overlap)
        self._cpu_triton_interpret = (os.environ.get("TRITON_INTERPRET", "0") == "1")

        # Largest-group-first execution order for Step 7: `(D, I)` (`71-73%`), `(D, D)` (`18-22%`), `rest` (`6-9%`)
        # while `self.groups`, `self.P_sh`, and `rank_state_dict()` stay 100% in canonical order!
        self.ag_group_order = sorted(
            opt.groups.keys(),
            key=lambda k: len(opt.padded_idx[k]) * k[0] * k[1],
            reverse=True,
        )
        self.b0_keys = self.ag_group_order[:1]
        self.b1_keys = self.ag_group_order[1:2]
        self.b2_keys = self.ag_group_order[2:]

        model = opt.model
        L = len(model.layers)
        self.num_layers = L
        self.b0_layers = L

        b0_ois = [oi for k in self.b0_keys for oi in opt.groups[k]]
        b1_ois = [oi for k in self.b1_keys for oi in opt.groups[k]]
        b2_ois = [oi for k in self.b2_keys for oi in opt.groups[k]]
        assert len(b0_ois) + len(b1_ois) + len(b2_ois) == len(opt.muon_params), (
            f"Group bucket coverage mismatch: {len(b0_ois)} + {len(b1_ois)} + {len(b2_ois)} != {len(opt.muon_params)}"
        )

        # Stage-2 coalesced `b2_sh_slab -> w_act_b2_slab` (`len(b2_keys) >= 2`) eliminates 4 small NCCL collectives
        # and unpacks directly from `w_act_b2_slab` into `p.data` in 1 SM90 Triton launch!
        # Only allocated when `enable_async_overlap=True` so `base` / `part_a` arms incur 0 extra HBM.
        self._use_b2_slab = bool(self.enable_async_overlap and len(self.b2_keys) >= 2)
        self._b2_slab_authoritative = False
        self._b2_key_slices: list[tuple[tuple[int, int], int, int]] = []
        self._b2_sh_dst_views: list[torch.Tensor] = []
        self._b2_sh_dst_3d_views: list[torch.Tensor] = []
        self._b2_tot_views: list[torch.Tensor] = []
        self._b2_slab_views: list[torch.Tensor] = []
        b2_src_override: dict[int, torch.Tensor] | None = None

        if self._use_b2_slab:
            world_eff = max(1, int(opt.world))
            off_sh = 0
            for key in self.b2_keys:
                d_out, d_in = key
                per_k = int(opt.P_sh[key].shape[0])
                n_sh = per_k * d_out * d_in
                self._b2_key_slices.append((key, off_sh, n_sh))
                off_sh += n_sh
            self.b2_sh_numel = off_sh
            self.b2_sh_slab = torch.zeros((max(1, self.b2_sh_numel),), dtype=opt.act_dtype, device=self.dev)
            self.w_act_b2_slab = torch.zeros((world_eff, max(1, self.b2_sh_numel)), dtype=opt.act_dtype, device=self.dev)
            b2_src_override = {}
            for key, o_k, n_sh in self._b2_key_slices:
                d_out, d_in = key
                per_k = int(opt.P_sh[key].shape[0])
                mat_n = d_out * d_in
                self._b2_sh_dst_views.append(self.b2_sh_slab[o_k : o_k + n_sh])
                self._b2_sh_dst_3d_views.append(self.b2_sh_slab[o_k : o_k + n_sh].view(per_k, d_out, d_in))
                self._b2_tot_views.append(opt.w_act_tot[key].view(world_eff, n_sh))
                self._b2_slab_views.append(self.w_act_b2_slab[:, o_k : o_k + n_sh])
                for oi in opt.groups[key]:
                    _, pos = opt.param_to_slot[oi]
                    owner_r = (pos // per_k) if opt.world > 1 else 0
                    local_k = (pos % per_k) if opt.world > 1 else pos
                    elem_off = o_k + local_k * mat_n
                    b2_src_override[oi] = self.w_act_b2_slab[owner_r, elem_off : elem_off + mat_n].view(d_out, d_in)
            self.sync_w_act_tot_to_b2_slab()
        else:
            self.b2_sh_numel = 0
            self.b2_sh_slab = None
            self.w_act_b2_slab = None

        self.bucket0 = _UnpackBucketPlan(opt, b0_ois)
        self.bucket1 = _UnpackBucketPlan(opt, b1_ois)
        self.bucket2 = _UnpackBucketPlan(opt, b2_ois, src_override=b2_src_override)

        # Zero-alloc `DualSurface` head fold metadata (compact active non-owner quads)
        self._head_rows_i32 = None
        self._head_active_quads_i32 = None
        self._head_rows_idempotent = False
        self._refresh_head_surface(opt)

        # Dedicated CUDA unpack stream + lightweight event barriers + NCCL source keepalive
        if self.use_cuda and self.enable_async_overlap:
            self._unpack_stream = torch.cuda.Stream(device=self.dev)
            self._ev_b0_ready = torch.cuda.Event(enable_timing=False)
            self._ev_b1_ready = torch.cuda.Event(enable_timing=False)
            self._ev_b2_ready = torch.cuda.Event(enable_timing=False)
            self._ev_head_ready = torch.cuda.Event(enable_timing=False)
        else:
            self._unpack_stream = None
            self._ev_b0_ready = None
            self._ev_b1_ready = None
            self._ev_b2_ready = None
            self._ev_head_ready = None

        self._pending_b0 = False
        self._pending_b1 = False
        self._pending_b2 = False
        self._pending_head = False
        self._ag_srcs_keepalive = []
        self._ag_works_keepalive = []
        self._prelaunched_srcs = []
        self._prelaunched_works = []

        mlp_param_ids = {
            id(p)
            for blk in model.layers
            for m_name in ("gate_proj", "up_proj", "down_proj")
            if hasattr(blk, m_name)
            for p in getattr(blk, m_name).parameters()
        }
        b0_pure_mlp = bool(
            len(self.b0_keys) == 1
            and len(opt.groups[self.b0_keys[0]]) > 0
            and all(id(opt.muon_params[oi]) in mlp_param_ids for oi in opt.groups[self.b0_keys[0]])
        )
        env_defer_mlp = os.environ.get("OTINK_A9_DEFER_MLP_AG", "1").strip().lower()
        defer_mlp_req = env_defer_mlp not in ("0", "false", "no", "off")
        has_attn_hook = bool(
            self.enable_async_overlap and self.num_layers > 0 and _ensure_model_attn_hooked(model.layers[0])
        )
        self._b0_is_pure_mlp = b0_pure_mlp
        self._defer_mlp_ag = bool(self.enable_async_overlap and defer_mlp_req and b0_pure_mlp and (has_attn_hook or not self.use_cuda))
        self.step_has_sync_barrier = False

        if self.use_cuda and self.enable_async_overlap:
            self._install_model_hooks(model)

    @property
    def opt(self):
        o = self._opt_ref()
        assert o is not None, "ShardedInklingMuonH was garbage-collected while SR27AsyncAllGatherEngine is active"
        return o

    def sync_w_act_tot_to_b2_slab(self):
        """Populate `w_act_b2_slab` from `opt.w_act_tot` (`__init__`, `reset_from_model`, `load_rank_state_dict`)."""
        if self._use_b2_slab and self._b2_tot_views:
            torch._foreach_copy_(self._b2_slab_views, self._b2_tot_views)
            self._b2_slab_authoritative = False

    def sync_b2_slab_to_w_act_tot(self):
        """Materialize `opt.w_act_tot` for Stage-2 keys when `rank_state_dict()` or sync mode reads `w_act_tot`."""
        if self._use_b2_slab and self._b2_slab_authoritative:
            self.finish_all()
            if self._b2_tot_views:
                torch._foreach_copy_(self._b2_tot_views, self._b2_slab_views)
            self._b2_slab_authoritative = False

    def _refresh_head_surface(self, opt):
        hsr = opt.head_surface_rows
        if hsr is not None and hsr.numel() > 0:
            V = opt.head_vocab
            D = opt.head.shape[1]
            r = hsr[:V]
            r_in_bounds = bool((r >= 0).all().item() and (r < V).all().item())
            if r_in_bounds and (D % 8 == 0) and D >= 8:
                idem = bool(
                    torch.equal(r[:, 0].index_select(0, r[:, 0]), r[:, 0])
                    and torch.equal(r[:, 1].index_select(0, r[:, 1]), r[:, 1])
                    and torch.equal(r[:, 2].index_select(0, r[:, 2]), r[:, 2])
                )
            else:
                idem = False
            self._head_rows_idempotent = idem
            self._head_rows_i32 = r.to(device=self.dev, dtype=torch.int32).contiguous() if idem else None
            self._head_active_quads_i32 = build_active_surface_quads(r, V=V, device=self.dev) if idem else None
        else:
            self._head_rows_idempotent = False
            self._head_rows_i32 = None
            self._head_active_quads_i32 = None

    def refresh_metadata(self):
        self.sync_w_act_tot_to_b2_slab()
        self.bucket0.refresh(self.opt)
        self.bucket1.refresh(self.opt)
        self.bucket2.refresh(self.opt)
        self._refresh_head_surface(self.opt)

    rebuild_head_fold = refresh_metadata

    def _use_triton_kernels(self) -> bool:
        return _HAS_TRITON and (self.use_cuda or self._cpu_triton_interpret)

    def fold_head_surface_inplace(self):
        opt = self.opt
        hsr = opt.head_surface_rows
        if hsr is None or hsr.numel() == 0:
            return
        if self._head_rows_idempotent and self._head_active_quads_i32 is not None and self._use_triton_kernels():
            n_active = int(self._head_active_quads_i32.shape[0])
            if n_active == 0:
                return
            _V, D = opt.head_act.shape
            s1, s2, s3 = D // 2, (3 * D) // 4, (7 * D) // 8
            block_d = min(128, max(16, triton.next_power_of_2(s2 - s1)))
            _fold_head_active_quads_kernel[(n_active,)](
                opt.head_act,
                self._head_active_quads_i32,
                D_STRIDE=D,
                S1=s1,
                S2=s2,
                S3=s3,
                BLOCK_D=block_d,
                num_warps=1,
            )
        else:
            LEX.fold_surface_rows_(opt.head_act, hsr)

    def unpack_all_sync(self):
        self.sync_w_act_tot_to_b2_slab()
        use_triton = self._use_triton_kernels()
        self.bucket0.launch(use_triton)
        self.bucket1.launch(use_triton)
        self.bucket2.launch(use_triton)

    def warmup(self):
        """Pre-compiles Triton unpack & `DualSurface` fold kernels during untimed setup."""
        if not (self.enable_async_overlap and self._use_triton_kernels()):
            return
        self.finish_all()
        self.sync_w_act_tot_to_b2_slab()
        self.bucket0.launch(True)
        self.bucket1.launch(True)
        self.bucket2.launch(True)
        self.fold_head_surface_inplace()

    def _maybe_release_keepalive(self):
        if not (self._pending_b0 or self._pending_b1 or self._pending_b2 or self._pending_head):
            self._ag_srcs_keepalive.clear()
            self._ag_works_keepalive.clear()
            self._prelaunched_srcs.clear()
            self._prelaunched_works.clear()

    def wait_b0(self):
        if self._pending_b0:
            if self.use_cuda and self._ev_b0_ready is not None:
                torch.cuda.current_stream(self.dev).wait_event(self._ev_b0_ready)
            self._pending_b0 = False
            self._maybe_release_keepalive()

    def wait_b1(self):
        if self._pending_b1:
            if self.use_cuda and self._ev_b1_ready is not None:
                torch.cuda.current_stream(self.dev).wait_event(self._ev_b1_ready)
            self._pending_b1 = False
            self._maybe_release_keepalive()

    def wait_b2(self):
        if self._pending_b2:
            if self.use_cuda and self._ev_b2_ready is not None:
                torch.cuda.current_stream(self.dev).wait_event(self._ev_b2_ready)
            self._pending_b2 = False
            self._maybe_release_keepalive()

    def wait_head(self):
        if self._pending_head:
            if self.use_cuda and self._ev_head_ready is not None:
                torch.cuda.current_stream(self.dev).wait_event(self._ev_head_ready)
            self._pending_head = False
            self._maybe_release_keepalive()

    def has_pending(self) -> bool:
        return self._pending_b0 or self._pending_b1 or self._pending_b2 or self._pending_head

    def finish_all(self):
        if self._pending_b0 or self._pending_b1 or self._pending_b2 or self._pending_head:
            self.wait_head()
            self.wait_b0()
            self.wait_b1()
            self.wait_b2()

    def close(self):
        self.finish_all()
        o = self._opt_ref()
        if o is not None:
            model = o.model
            if getattr(model, "_sr27_eng_ref", None) is not None and model._sr27_eng_ref() is self:
                model._sr27_eng_ref = None
            if self.num_layers > 0:
                blk0 = model.layers[0]
                if hasattr(blk0, "_sr27_ag_cb"):
                    blk0._sr27_ag_cb = None
                if hasattr(blk0, "_sr27_post_attn_cb"):
                    blk0._sr27_post_attn_cb = None
        self.b2_sh_slab = None
        self.w_act_b2_slab = None
        self._use_b2_slab = False
        self._b2_slab_authoritative = False
        self._b2_sh_dst_views.clear()
        self._b2_sh_dst_3d_views.clear()
        self._b2_tot_views.clear()
        self._b2_slab_views.clear()
        self._ag_srcs_keepalive.clear()
        self._ag_works_keepalive.clear()
        self._prelaunched_srcs.clear()
        self._prelaunched_works.clear()

    def _install_model_hooks(self, model):
        _ensure_inkling_ckpt_hooked()
        model._sr27_eng_ref = weakref.ref(self)

        def _get_eng():
            r = getattr(model, "_sr27_eng_ref", None)
            return None if r is None else r()

        def _cb_attn_muon(*_a):
            eng = _get_eng()
            if eng is None:
                return
            if eng._defer_mlp_ag and (not eng.step_has_sync_barrier):
                if eng._pending_b1 or eng._pending_b2:
                    eng.wait_b1()
                    eng.wait_b2()
            else:
                if eng._pending_b0 or eng._pending_b1 or eng._pending_b2:
                    eng.wait_b0()
                    eng.wait_b1()
                    eng.wait_b2()

        def _cb_mlp_muon(*_a):
            eng = _get_eng()
            if eng is not None and eng._pending_b0:
                eng.wait_b0()

        def _dispatch_pre_hook(mod, *_a):
            cb = getattr(mod, "_sr27_ag_cb", None)
            if cb is not None:
                cb()

        if self.num_layers > 0:
            blk0 = model.layers[0]
            blk0._sr27_ag_cb = _cb_attn_muon
            blk0._sr27_post_attn_cb = _cb_mlp_muon if self._defer_mlp_ag else None
            if not getattr(blk0, "_sr27_pre_hook_installed", False):
                blk0.register_forward_pre_hook(_dispatch_pre_hook)
                blk0._sr27_pre_hook_installed = True

        if getattr(model, "_sr27_hooks_installed", False):
            return

        orig_hidden = model.hidden

        def _wrapped_hidden(*args, **kwargs):
            out = orig_hidden(*args, **kwargs)
            eng = _get_eng()
            if eng is not None and eng.has_pending():
                eng.finish_all()
            return out

        orig_eval = model.eval

        def _wrapped_eval(*args, **kwargs):
            eng = _get_eng()
            if eng is not None and eng.has_pending():
                eng.finish_all()
            return orig_eval(*args, **kwargs)

        orig_state_dict = model.state_dict

        def _wrapped_state_dict(*args, **kwargs):
            eng = _get_eng()
            if eng is not None and eng.has_pending():
                eng.finish_all()
            return orig_state_dict(*args, **kwargs)

        model.hidden = _wrapped_hidden
        model.eval = _wrapped_eval
        model.state_dict = _wrapped_state_dict
        model._sr27_hooks_installed = True

    def _run_muon_group_step(
        self,
        opt,
        key,
        muon_fn_col,
        muon_fn_row,
        clip_muon: torch.Tensor,
        mom_t: torch.Tensor,
        lr_t: torch.Tensor,
        v_alpha_muon: torch.Tensor,
        bc2_muon: torch.Tensor,
        fball_scale_t: torch.Tensor,
        out_bf16: torch.Tensor | None = None,
    ) -> torch.Tensor:
        d_out, d_in = key
        fn = muon_fn_col if d_out < d_in else muon_fn_row
        fn_code = getattr(fn, "__code__", None)
        can_out = (
            out_bf16 is not None
            and out_bf16.dtype == torch.bfloat16
            and opt.act_dtype == torch.bfloat16
            and fn_code is not None
            and ("out_bf16" in fn_code.co_varnames)
        )
        if opt.muon_wd > 0.0:
            if can_out:
                return fn(
                    opt.P_sh[key], opt.pn_init[key], opt.g_sh_buf[key], opt.buf_sh[key], opt.v_bufs[key],
                    clip_muon, mom_t, lr_t, opt.muon_wd, v_alpha_muon, bc2_muon, fball_scale_t, opt.act_dtype,
                    out_bf16=out_bf16,
                )
            return fn(
                opt.P_sh[key], opt.pn_init[key], opt.g_sh_buf[key], opt.buf_sh[key], opt.v_bufs[key],
                clip_muon, mom_t, lr_t, opt.muon_wd, v_alpha_muon, bc2_muon, fball_scale_t, opt.act_dtype,
            ).contiguous()
        if can_out:
            return fn(
                opt.P_sh[key], opt.pn_init[key], opt.g_sh_buf[key], opt.buf_sh[key], opt.v_bufs[key],
                clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_scale_t, opt.act_dtype,
                out_bf16=out_bf16,
            )
        return fn(
            opt.P_sh[key], opt.pn_init[key], opt.g_sh_buf[key], opt.buf_sh[key], opt.v_bufs[key],
            clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_scale_t, opt.act_dtype,
        ).contiguous()

    @torch.no_grad()
    def prelaunch_head_ag_and_fold(
        self,
        prebuilt_head_bf16_sh: torch.Tensor,
        *,
        use_dist: bool,
        is_gloo: bool,
    ) -> bool:
        """Launches `head_act_pad` BF16 `AllGather` + `_unpack_stream` `DualSurface` fold as soon as
        Muon `ReduceScatter` frees `WORLD` (overlapping with `sq_muon` `all_reduce` on `pg_ctrl`).
        """
        async_ag = bool(self.use_cuda and self.enable_async_overlap and (self._unpack_stream is not None) and (not is_gloo))
        if not async_ag or prebuilt_head_bf16_sh is None:
            return False
        if self.has_pending():
            self.finish_all()
        opt = self.opt
        pg = self.ag_pg
        main_stream = torch.cuda.current_stream(self.dev)
        self._prelaunched_srcs = []
        self._prelaunched_works = []
        head_ag_work = None
        if use_dist:
            self._prelaunched_srcs.append(prebuilt_head_bf16_sh)
            head_ag_work = dist.all_gather_into_tensor(
                opt.head_act_pad, prebuilt_head_bf16_sh, group=pg, async_op=True
            )
            self._prelaunched_works.append(head_ag_work)
        else:
            opt.head_act_pad[:opt.head_vocab].copy_(prebuilt_head_bf16_sh[:opt.head_vocab])

        with torch.cuda.stream(self._unpack_stream):
            if head_ag_work is not None:
                head_ag_work.wait()
            else:
                self._unpack_stream.wait_stream(main_stream)
            self.fold_head_surface_inplace()
            if opt.head_surface_rows is None:
                opt.head.copy_(opt.head_act[:opt.head_vocab])
            elif opt.world == 1:
                opt.head.copy_(opt.head_sh[:opt.head_vocab])
            self._ev_head_ready.record(self._unpack_stream)
            self._pending_head = True
        return True

    @torch.no_grad()
    def run_post_rs_phase(
        self,
        *,
        use_dist: bool,
        is_gloo: bool,
        muon_fn_col,
        muon_fn_row,
        adamh_sh2_fn,
        adamh_sh2_wd_fn,
        u_head_sh: torch.Tensor | None,
        head_scalars: torch.Tensor | None,
        head_sc_work,
        adam_work,
        clip_muon: torch.Tensor,
        mom_t: torch.Tensor,
        lr_t: torch.Tensor,
        v_alpha_muon: torch.Tensor,
        bc2_muon: torch.Tensor,
        fball_scale_t: torch.Tensor,
        adam_lr: float,
        b2_head_eff: float,
        stats: dict,
        aux_ar_work=None,
        prebuilt_head_bf16_sh: torch.Tensor | None = None,
        zero1_adam_stepped: bool = False,
        head_prelaunched: bool = False,
    ):
        if (not head_prelaunched) and self.has_pending():
            self.finish_all()

        opt = self.opt
        pg = self.ag_pg
        async_ag = bool(self.use_cuda and self.enable_async_overlap and (self._unpack_stream is not None) and (not is_gloo))

        if async_ag:
            main_stream = torch.cuda.current_stream(self.dev)
            if head_prelaunched:
                ag_srcs = list(self._prelaunched_srcs)
                ag_works = list(self._prelaunched_works)
                self._prelaunched_srcs.clear()
                self._prelaunched_works.clear()
            else:
                ag_srcs = []
                ag_works = []

                if prebuilt_head_bf16_sh is not None:
                    head_bf16_sh = prebuilt_head_bf16_sh
                else:
                    if head_sc_work is not None:
                        head_sc_work.wait()
                    if opt.head_wd > 0.0:
                        head_bf16_sh = adamh_sh2_wd_fn(
                            opt.head_sh, u_head_sh, head_scalars, lr_t, opt.head_pn_init, opt.head_wd, opt.act_dtype
                        ).contiguous()
                    else:
                        head_bf16_sh = adamh_sh2_fn(opt.head_sh, u_head_sh, head_scalars, lr_t, opt.act_dtype).contiguous()

                head_ag_work = None
                if use_dist:
                    ag_srcs.append(head_bf16_sh)
                    head_ag_work = dist.all_gather_into_tensor(opt.head_act_pad, head_bf16_sh, group=pg, async_op=True)
                    ag_works.append(head_ag_work)
                else:
                    opt.head_act_pad[:opt.head_vocab].copy_(head_bf16_sh[:opt.head_vocab])

                with torch.cuda.stream(self._unpack_stream):
                    if head_ag_work is not None:
                        head_ag_work.wait()
                    else:
                        self._unpack_stream.wait_stream(main_stream)
                    self.fold_head_surface_inplace()
                    if opt.head_surface_rows is None:
                        opt.head.copy_(opt.head_act[:opt.head_vocab])
                    elif opt.world == 1:
                        opt.head.copy_(opt.head_sh[:opt.head_vocab])
                    self._ev_head_ready.record(self._unpack_stream)
                    self._pending_head = True

            def _exec_b0():
                if self.b0_keys and self.bucket0.n_mats > 0:
                    key0 = self.b0_keys[0]
                    newP0_sh = self._run_muon_group_step(
                        opt, key0, muon_fn_col, muon_fn_row,
                        clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_scale_t,
                    )
                    b0_ag_work = None
                    if use_dist:
                        ag_srcs.append(newP0_sh)
                        b0_ag_work = dist.all_gather_into_tensor(opt.w_act_tot[key0], newP0_sh, group=pg, async_op=True)
                        ag_works.append(b0_ag_work)
                    else:
                        opt.w_act_tot[key0].copy_(newP0_sh)

                    with torch.cuda.stream(self._unpack_stream):
                        if b0_ag_work is not None:
                            b0_ag_work.wait()
                        else:
                            self._unpack_stream.wait_stream(main_stream)
                        self.bucket0.launch(True)
                        self._ev_b0_ready.record(self._unpack_stream)
                        self._pending_b0 = True
                else:
                    self._pending_b0 = False

            def _exec_b1():
                if self.b1_keys and self.bucket1.n_mats > 0:
                    key1 = self.b1_keys[0]
                    newP1_sh = self._run_muon_group_step(
                        opt, key1, muon_fn_col, muon_fn_row,
                        clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_scale_t,
                    )
                    b1_ag_work = None
                    if use_dist:
                        ag_srcs.append(newP1_sh)
                        b1_ag_work = dist.all_gather_into_tensor(opt.w_act_tot[key1], newP1_sh, group=pg, async_op=True)
                        ag_works.append(b1_ag_work)
                    else:
                        opt.w_act_tot[key1].copy_(newP1_sh)

                    with torch.cuda.stream(self._unpack_stream):
                        if b1_ag_work is not None:
                            b1_ag_work.wait()
                        else:
                            self._unpack_stream.wait_stream(main_stream)
                        self.bucket1.launch(True)
                        self._ev_b1_ready.record(self._unpack_stream)
                        self._pending_b1 = True
                else:
                    self._pending_b1 = False

            def _exec_b2():
                if self.b2_keys and self.bucket2.n_mats > 0:
                    if self._use_b2_slab:
                        b2_copy_dsts = []
                        b2_copy_srcs = []
                        for (key, _o_k, _n_sh), dst_1d, dst_3d in zip(
                            self._b2_key_slices, self._b2_sh_dst_views, self._b2_sh_dst_3d_views
                        ):
                            newP_sh = self._run_muon_group_step(
                                opt, key, muon_fn_col, muon_fn_row,
                                clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_scale_t,
                                out_bf16=dst_3d,
                            )
                            if newP_sh.data_ptr() != dst_3d.data_ptr():
                                b2_copy_dsts.append(dst_1d)
                                b2_copy_srcs.append(newP_sh.reshape(-1))
                        if b2_copy_srcs:
                            torch._foreach_copy_(b2_copy_dsts, b2_copy_srcs)
                        b2_ag_work = None
                        if use_dist:
                            ag_srcs.append(self.b2_sh_slab)
                            b2_ag_work = dist.all_gather_into_tensor(
                                self.w_act_b2_slab, self.b2_sh_slab, group=pg, async_op=True
                            )
                            ag_works.append(b2_ag_work)
                        else:
                            self.w_act_b2_slab[0].copy_(self.b2_sh_slab)
                        self._b2_slab_authoritative = True

                        with torch.cuda.stream(self._unpack_stream):
                            if b2_ag_work is not None:
                                b2_ag_work.wait()
                            else:
                                self._unpack_stream.wait_stream(main_stream)
                            self.bucket2.launch(True)
                            self._ev_b2_ready.record(self._unpack_stream)
                            self._pending_b2 = True
                    else:
                        key2 = self.b2_keys[0]
                        newP2_sh = self._run_muon_group_step(
                            opt, key2, muon_fn_col, muon_fn_row,
                            clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_scale_t,
                        )
                        b2_ag_work = None
                        if use_dist:
                            ag_srcs.append(newP2_sh)
                            b2_ag_work = dist.all_gather_into_tensor(opt.w_act_tot[key2], newP2_sh, group=pg, async_op=True)
                            ag_works.append(b2_ag_work)
                        else:
                            opt.w_act_tot[key2].copy_(newP2_sh)

                        with torch.cuda.stream(self._unpack_stream):
                            if b2_ag_work is not None:
                                b2_ag_work.wait()
                            else:
                                self._unpack_stream.wait_stream(main_stream)
                            self.bucket2.launch(True)
                            self._ev_b2_ready.record(self._unpack_stream)
                            self._pending_b2 = True
                else:
                    self._pending_b2 = False

            if self._defer_mlp_ag and (not self.step_has_sync_barrier):
                # Back-to-back unsynchronized steps (`train_ot_ink.py` ladder / `a9_bench_parity.py` ladder):
                # Attention-First (`b2 small -> b1 (D, D) -> b0 (D, I) pure-MLP`) hides `b2` + `b1` under `b0` PE,
                # while `b0` MLP AllGather & `64x64` unpack hide under `Adam + embed + blk0._pre + blk0._attn_call`!
                _exec_b2()
                _exec_b1()
                _exec_b0()
            else:
                # Per-step synchronized regime (`nanotb.clock` `cudaDeviceSynchronize()` at `clock.stop()`):
                # Largest-First (`b0 (D, I) -> b1 (D, D) -> b2 small`) hides `73%` `b0` AG + unpack under `b1 + b2` PE,
                # leaving only `4%` (`b2`) before `clock.stop()`!
                _exec_b0()
                _exec_b1()
                _exec_b2()

            self._ag_srcs_keepalive = ag_srcs
            self._ag_works_keepalive = ag_works

            if aux_ar_work is not None:
                aux_ar_work.wait()
            if zero1_adam_stepped:
                opt.zero1_adam.wait_all_gather()
            elif opt.zero1_adam is not None:
                opt.zero1_adam.wait_all_gather()
            else:
                if adam_work is not None:
                    adam_work.wait()
                clip_norms = torch._foreach_norm(opt._adam_clip_slices)
                for sl, n in zip(opt._adam_clip_slices, clip_norms):
                    sl.mul_(torch.clamp(opt.mgn / n.clamp(min=1e-12), max=1.0))
                stats["gnorm_emb"] = clip_norms[0]
                stats["gnorm_adam"] = clip_norms[1]

                for grp in opt.adam.param_groups:
                    grp["lr"] = adam_lr * float(grp.get("lr_scale", 1.0))
                    grp["betas"] = (opt.b1, b2_head_eff)
                opt.adam.step()
            return

        # Synchronous / reference (`OFF`) / Gloo path
        self.sync_b2_slab_to_w_act_tot()
        if prebuilt_head_bf16_sh is not None:
            head_bf16_sh = prebuilt_head_bf16_sh
        else:
            if head_sc_work is not None:
                head_sc_work.wait()
            if opt.head_wd > 0.0:
                head_bf16_sh = adamh_sh2_wd_fn(
                    opt.head_sh, u_head_sh, head_scalars, lr_t, opt.head_pn_init, opt.head_wd, opt.act_dtype
                ).contiguous()
            else:
                head_bf16_sh = adamh_sh2_fn(opt.head_sh, u_head_sh, head_scalars, lr_t, opt.act_dtype).contiguous()

        muon_ag_works = []
        ag_srcs = []
        head_ag_work = None
        if use_dist:
            if is_gloo:
                dist.all_gather(list(opt.head_act_pad.chunk(opt.world, dim=0)), head_bf16_sh, group=pg)
            else:
                ag_srcs.append(head_bf16_sh)
                head_ag_work = dist.all_gather_into_tensor(opt.head_act_pad, head_bf16_sh, group=pg, async_op=True)
        else:
            opt.head_act_pad[:opt.head_vocab].copy_(head_bf16_sh[:opt.head_vocab])

        if self.enable_async_overlap:
            def _sync_exec_single_keys(keys):
                for key in keys:
                    newP_bf16_sh = self._run_muon_group_step(
                        opt, key, muon_fn_col, muon_fn_row,
                        clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_scale_t,
                    )
                    if use_dist:
                        if is_gloo:
                            dist.all_gather(list(opt.w_act_tot[key].chunk(opt.world, dim=0)), newP_bf16_sh, group=pg)
                        else:
                            ag_srcs.append(newP_bf16_sh)
                            muon_ag_works.append(
                                dist.all_gather_into_tensor(opt.w_act_tot[key], newP_bf16_sh, group=pg, async_op=True)
                            )
                    else:
                        opt.w_act_tot[key].copy_(newP_bf16_sh)

            def _sync_exec_b2():
                if not self.b2_keys:
                    return
                if self._use_b2_slab:
                    b2_copy_dsts = []
                    b2_copy_srcs = []
                    for (key, _o_k, _n_sh), dst_1d, dst_3d in zip(
                        self._b2_key_slices, self._b2_sh_dst_views, self._b2_sh_dst_3d_views
                    ):
                        newP_sh = self._run_muon_group_step(
                            opt, key, muon_fn_col, muon_fn_row,
                            clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_scale_t,
                            out_bf16=dst_3d,
                        )
                        if newP_sh.data_ptr() != dst_3d.data_ptr():
                            b2_copy_dsts.append(dst_1d)
                            b2_copy_srcs.append(newP_sh.reshape(-1))
                    if b2_copy_srcs:
                        torch._foreach_copy_(b2_copy_dsts, b2_copy_srcs)
                    if use_dist:
                        if is_gloo:
                            dist.all_gather(list(self.w_act_b2_slab.unbind(0)), self.b2_sh_slab, group=pg)
                        else:
                            ag_srcs.append(self.b2_sh_slab)
                            muon_ag_works.append(
                                dist.all_gather_into_tensor(self.w_act_b2_slab, self.b2_sh_slab, group=pg, async_op=True)
                            )
                    else:
                        self.w_act_b2_slab[0].copy_(self.b2_sh_slab)
                    self._b2_slab_authoritative = True
                else:
                    _sync_exec_single_keys(self.b2_keys)

            if self._defer_mlp_ag and (not self.step_has_sync_barrier):
                _sync_exec_b2()
                _sync_exec_single_keys(self.b1_keys)
                _sync_exec_single_keys(self.b0_keys)
            else:
                _sync_exec_single_keys(self.b0_keys + self.b1_keys)
                _sync_exec_b2()
        else:
            for key in opt.groups:
                newP_bf16_sh = self._run_muon_group_step(
                    opt, key, muon_fn_col, muon_fn_row,
                    clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_scale_t,
                )
                if use_dist:
                    if is_gloo:
                        dist.all_gather(list(opt.w_act_tot[key].chunk(opt.world, dim=0)), newP_bf16_sh, group=pg)
                    else:
                        ag_srcs.append(newP_bf16_sh)
                        muon_ag_works.append(
                            dist.all_gather_into_tensor(opt.w_act_tot[key], newP_bf16_sh, group=pg, async_op=True)
                        )
                else:
                    opt.w_act_tot[key].copy_(newP_bf16_sh)

        if aux_ar_work is not None:
            aux_ar_work.wait()
        if zero1_adam_stepped or (opt.zero1_adam is not None):
            opt.zero1_adam.wait_all_gather()
        else:
            if adam_work is not None:
                adam_work.wait()
            clip_norms = torch._foreach_norm(opt._adam_clip_slices)
            for sl, n in zip(opt._adam_clip_slices, clip_norms):
                sl.mul_(torch.clamp(opt.mgn / n.clamp(min=1e-12), max=1.0))
            stats["gnorm_emb"] = clip_norms[0]
            stats["gnorm_adam"] = clip_norms[1]

            for grp in opt.adam.param_groups:
                grp["lr"] = adam_lr * float(grp.get("lr_scale", 1.0))
                grp["betas"] = (opt.b1, b2_head_eff)
            opt.adam.step()

        if head_ag_work is not None:
            head_ag_work.wait()
        for wk in muon_ag_works:
            wk.wait()
        del ag_srcs

        if self.enable_async_overlap:
            if opt.head_surface_rows is not None:
                self.fold_head_surface_inplace()
            use_triton = self._use_triton_kernels()
            self.bucket0.launch(use_triton)
            self.bucket1.launch(use_triton)
            self.bucket2.launch(use_triton)
        else:
            if opt.head_surface_rows is not None:
                LEX.fold_surface_rows_(opt.head_act, opt.head_surface_rows)
            if opt._param_copy_dsts:
                torch._foreach_copy_(opt._param_copy_dsts, opt._param_copy_srcs)

        if opt.head_surface_rows is None:
            opt.head.copy_(opt.head_act[:opt.head_vocab])
        elif opt.world == 1:
            opt.head.copy_(opt.head_sh[:opt.head_vocab])


def verify_sr27_cuda(device: torch.device):
    """Exact bit-for-bit self-check of `_fold_head_surface_kernel`, `_fold_head_active_quads_kernel`,
    and `_bucket_unpack_multitile_kernel` (on CUDA or CPU under `TRITON_INTERPRET=1`).
    """
    is_cpu_interpret = (device.type == "cpu" and os.environ.get("TRITON_INTERPRET", "0") == "1")
    if (device.type != "cuda" and not is_cpu_interpret) or not _HAS_TRITON:
        return

    gen = torch.Generator(device=device).manual_seed(20261204)
    V = 32 if is_cpu_interpret else 128
    pieces = [b""] * 4 + [f" tok_{i % 17}_{i // 17}".encode("ascii") for i in range(V - 4)]
    surf_rows = LEX.surface_rows(pieces, canonical=None, specials=(0, 1, 2, 3)).to(device=device, dtype=torch.long)
    rows_i32 = surf_rows.to(device=device, dtype=torch.int32).contiguous()
    active_quads_i32 = build_active_surface_quads(surf_rows, V=V, device=device)
    n_active = int(active_quads_i32.shape[0])

    d_list = (64,) if is_cpu_interpret else (512, 768, 1024, 2048)
    for D in d_list:
        for dt in (torch.bfloat16, torch.float32):
            w_ref = torch.randn((V, D), generator=gen, device=device, dtype=dt)
            w_tri = w_ref.clone()
            w_quad = w_ref.clone()
            LEX.fold_surface_rows_(w_ref, surf_rows)
            s1, s2, s3 = D // 2, (3 * D) // 4, (7 * D) // 8
            block_d = min(128, max(16, triton.next_power_of_2(s2 - s1)))
            _fold_head_surface_kernel[(V,)](
                w_tri, rows_i32, D_STRIDE=D, S1=s1, S2=s2, S3=s3, BLOCK_D=block_d, num_warps=4
            )
            if n_active > 0:
                _fold_head_active_quads_kernel[(n_active,)](
                    w_quad, active_quads_i32, D_STRIDE=D, S1=s1, S2=s2, S3=s3, BLOCK_D=block_d, num_warps=1
                )
            assert torch.equal(w_ref, w_tri), f"_fold_head_surface_kernel mismatch at D={D}, dt={dt}"
            assert torch.equal(w_ref, w_quad), f"_fold_head_active_quads_kernel mismatch at D={D}, dt={dt}"

    unpack_cases = [
        # (shapes, all_dst_fp32, all_aligned_64, any_trans, bm)
        (
            [
                (7, 13, True, torch.bfloat16),
                (32, 64, False, torch.float32),
                (65, 67, True, torch.float32),
            ]
            if is_cpu_interpret
            else [
                (1, 1, False, torch.float32),
                (7, 13, True, torch.bfloat16),
                (8, 512, False, torch.float32),
                (16, 512, True, torch.float32),
                (512, 576, True, torch.float32),
                (512, 576, False, torch.float32),
                (127, 259, True, torch.bfloat16),
            ],
            False,
            False,
            True,
            BLOCK_UNPACK_M,
        ),
        (
            [(64, 64, False, torch.float32), (64, 128, False, torch.float32)],
            True,
            True,
            False,
            BLOCK_UNPACK_M,
        ),
        (
            [(64, 128, True, torch.float32), (64, 128, False, torch.float32)],
            True,
            True,
            True,
            BLOCK_UNPACK_M,
        ),
        (
            [(16, 128, True, torch.float32), (16, 192, False, torch.float32), (32, 128, True, torch.float32)],
            True,
            True,
            True,
            16,
        ),
        (
            [(12, 128, True, torch.float32), (8, 128, False, torch.float32), (16, 64, True, torch.float32)],
            True,
            False,
            True,
            16,
        ),
    ]
    tpc_list = (1, 2) if is_cpu_interpret else (1, 2, 4)
    for unpack_shapes, all_dst_fp32, req_a64, any_tr, bm_case in unpack_cases:
        for src_dt in (torch.bfloat16, torch.float32):
            total_elems = sum(r * c for (r, c, _, _) in unpack_shapes)
            slab = torch.randn((total_elems,), generator=gen, device=device, dtype=src_dt)
            if is_cpu_interpret and src_dt == torch.float32:
                # Triton's CPU NumPy interpreter truncates f32->bf16 (no hardware `cvt.rn.bf16.f32`);
                # use exact BF16-representable f32 values on CPU interpret while keeping full random f32 on CUDA.
                slab = slab.to(torch.bfloat16).float()
            srcs = []
            off = 0
            for r, c, _, _ in unpack_shapes:
                srcs.append(slab[off : off + r * c].view(r, c))
                off += r * c
            dsts_ref = [torch.empty((c, r) if tr else (r, c), device=device, dtype=ddt) for (r, c, tr, ddt) in unpack_shapes]
            torch._foreach_copy_(dsts_ref, [s.t() if tr else s for s, (_, _, tr, _) in zip(srcs, unpack_shapes)])

            cum = [0]
            src_p, meta = [], []
            for s, (r, c, tr, ddt) in zip(srcs, unpack_shapes):
                nt_r = (r + bm_case - 1) // bm_case
                nt_c = (c + BLOCK_UNPACK_N - 1) // BLOCK_UNPACK_N
                cum.append(cum[-1] + nt_r * nt_c)
                src_p.append(int(s.data_ptr()))
                meta.append((r, c, nt_c, 1 if tr else 0, 1 if ddt == torch.bfloat16 else 0))

            total_tiles = cum[-1]
            for tpc in tpc_list:
                dsts_tri = [torch.full_like(t, -777.0) for t in dsts_ref]
                dst_p = [int(d.data_ptr()) for d in dsts_tri]
                eff_a64 = bool(
                    req_a64
                    and all((r % bm_case == 0) and (c % BLOCK_UNPACK_N == 0) for (r, c, _, _) in unpack_shapes)
                    and all((sp % 16 == 0) and (dp % 16 == 0) for sp, dp in zip(src_p, dst_p))
                )
                num_ctas = (total_tiles + tpc - 1) // tpc
                _bucket_unpack_multitile_kernel[(num_ctas,)](
                    torch.tensor(src_p, device=device, dtype=torch.int64),
                    torch.tensor(dst_p, device=device, dtype=torch.int64),
                    torch.tensor(cum, device=device, dtype=torch.int32),
                    torch.tensor(meta, device=device, dtype=torch.int32).contiguous(),
                    total_tiles,
                    N_MATS=len(unpack_shapes),
                    LOG2_STEPS=max(1, (len(unpack_shapes) - 1).bit_length()),
                    SRC_BF16=(src_dt == torch.bfloat16),
                    ALL_DST_FP32=all_dst_fp32,
                    BLOCK_M=bm_case,
                    BLOCK_N=BLOCK_UNPACK_N,
                    TILES_PER_CTA=tpc,
                    ALL_ALIGNED_64=eff_a64,
                    ANY_TRANS=any_tr,
                    num_warps=4 if (eff_a64 or bm_case <= 16) else 8,
                )
                for idx_m, (dr, dt_out) in enumerate(zip(dsts_ref, dsts_tri)):
                    assert torch.equal(dr, dt_out), (
                        f"_bucket_unpack_multitile_kernel mismatch at mat {idx_m}, bm={bm_case}, tpc={tpc}, a64={eff_a64}, tr={any_tr}"
                    )
