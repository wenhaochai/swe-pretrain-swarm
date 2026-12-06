"""Area A9 Part B v8.1 (`sr-27`): Earliest-Deadline-First `lm_head` Overlap + Shape-Adaptive
`Largest-First` / `Attention-First` Muon `AllGather` + Split `b0_L0`/`b0_rest` `AllGather` & Unpack +
Pre-`_MLP_POST` Wait & SM90 `v4.b32` Multi-Tile Coarsened Unpack (`+0.00 GiB` HBM, `0.0 ULP` Exact Math,
`TensorImpl::_version`-Safe, Stripped-`sac_full` & `A10 Wave-5 sac_v2_host` Live Ladder Ready).

Eliminates exposed `all_gather_into_tensor`, `LEX.fold_surface_rows_`, and the `136..362` serial
mixed-dtype/transposed `torch._foreach_copy_` launches in `ShardedInklingMuonH.step()` across both
unsharded Adam and `Part C` (`ZeRO-1 Adam`):
  - **Earliest-Deadline-First `lm_head` Placement (`Head-Last` when unsynchronized, `Head-First` when `clock.stop()` syncs)**:
    1. Back-to-back unsynchronized steps (`not step_has_sync_barrier`): `opt.head_act` (`33.6..134.2 MB` BF16) is
       never read until after all `12..24` forward layers of `model.hidden()` finish, so `head_act_pad` `AllGather`
       + 1-warp `v4.b32` `_fold_head_active_quads_kernel` launch **LAST** (`Head-Last`), keeping 100% of `lm_head`
       traffic off Layer-0's critical path across all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`).
    2. Per-step `clock.stop()` barrier (`step_has_sync_barrier=True` or `OTINK_A9_HEAD_FIRST=1`): `prelaunch_head_ag_and_fold`
       launches `head_act_pad` `AllGather` + fold **FIRST** (`Head-First`) to overlap with `sq_muon` `all_reduce` + `b0` PE.
  - **Shape-Adaptive Muon Schedule (`DEFAULT_ATTN_FIRST_MIN_MB = 384.0`) + Split `b0_L0`/`b0_rest` `AllGather` (`v8.0`)**:
    1. `< 384 MiB` (`130M = 49.8 MiB`, `300M = 223.3 MiB`) or `step_has_sync_barrier=True`: **`Largest-First`
       (`b0 -> b1 -> b2`)** hides `b0` (`73%`) and `b1` (`20%`) inside `opt.step()` under `b1 + b2` `PolarExpress`
       + `AdamW` + `mtp_opt` + `topk` (`1` coalesced `b2` `AllGather` + `64x64`/`16x64` unpack, zero MLP/blk1 hooks).
    2. `>= 384 MiB` (`520M = 676.5 MiB`, `1.2B = 1,640.1 MiB`, overrideable via `OTINK_A9_ATTN_FIRST_MIN_MB`):
       **`Attention-First` (`b2 -> b1 -> b0_L0_ag/unpack -> b0_rest_ag/unpack -> head`)** hides `b2 + b1` under `b0`
       `PolarExpress`, splits `b0` `AllGather` in-place inside `opt.w_act_tot[key0]` (`+0.00 B` extra memory, `7x` smaller
       `178.0 MiB` vs `1,246.0 MiB` `b0_L0` `AllGather` at `1.2B` under `Part A v4` bucket-balanced `k_split = 1`),
       defers Layer-0 `b0_L0` (`3` matrices) wait right to `_MLP_POST_NORMED` / `_MLP_POST` / stripped `sac_full`, and
       hides both `b0_rest` `AllGather` (`1,068 MiB`) and `51`-matrix unpack behind Layer-0 Attention + MLP (`waited at blk1`)!

Preserves **0.0 ULP exact math**, **`+0.00 GiB` HBM**, **zero `torch.inference_mode()` overhead**, and **100% unchanged
`P_sh` ownership and `rank_state_dict()` / `load_rank_state_dict()` checkpoint cross-compatibility**.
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
DEFAULT_ATTN_FIRST_MIN_MB = 384.0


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

        # Unrolled binary search over `CUM_TILES[0..N_MATS-1]` in L1 cache (`<= 8` steps).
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
        self._param_list = [opt.muon_params[oi] for oi in self.oi_list]
        self._fallback_dsts = fb_dsts
        self._fallback_srcs = fb_srcs
        self.src_ptrs = torch.tensor(src_p, dtype=torch.int64, device=self.dev)
        self.dst_ptrs = torch.tensor(dst_p, dtype=torch.int64, device=self.dev)
        self.cum_tiles = torch.tensor(cum, dtype=torch.int32, device=self.dev)
        self.mat_meta = torch.tensor(meta, dtype=torch.int32, device=self.dev).contiguous()

    def launch(self, use_triton: bool, *, _bump_version: bool = True):
        if self.n_mats == 0 or self.total_tiles == 0:
            return
        if self._subplans is not None:
            self._subplans[0].launch(use_triton, _bump_version=_bump_version)
            self._subplans[1].launch(use_triton, _bump_version=_bump_version)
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
        if _bump_version:
            _bump_param_versions(self._param_list)


def _bump_param_versions(params) -> None:
    """Increment `TensorImpl::version_counter_` in one C++ call (`0` GPU kernels, `data_ptr()`-invariant)
    after raw-pointer Triton / `.data` writes so version-keyed caches (`Area A6/A7/A12`) never read stale weights.
    """
    if params and not params[0].is_inference():
        torch._C._increment_version(params)


def _try_hook_sr63_cuda_graphs() -> bool:
    """Idempotently hook `sr63_cuda_graphs.GraphedTrunkEngine` (`capture`, `run_hidden`, `run_eager_segments`)
    when imported via `sys.modules` so direct `run_eager_segments` / `capture` calls drain `Part B` + `Part C`
    while keeping `Head-Last` overlapped across `run_hidden` (complementing `_wrapped_hidden` & `_Zero1GradBufProxy`).
    """
    try:
        import sr63_cuda_graphs as _sr63
    except Exception:
        return False
    eng_cls = getattr(_sr63, "GraphedTrunkEngine", None)
    if eng_cls is None:
        return False
    if getattr(eng_cls, "_sr27_a9_cg_hooked", False):
        return True

    orig_patch_zg = getattr(eng_cls, "_patch_optimizer_zero_grads", None)
    if callable(orig_patch_zg):
        def _a9_patch_optimizer_zero_grads(self_cg, opt):
            if getattr(opt, "adam_flat_buf", None) is not None:
                return orig_patch_zg(self_cg, opt)
            if getattr(opt, "_sr63_patched_zero_grads", False):
                return
            muon_buf = self_cg.muon_grad_flat_buf
            muon_views = self_cg.muon_grad_views
            muon_params = self_cg.muon_params

            @torch.no_grad()
            def _zero_grads_graphed_z1():
                muon_buf.zero_()
                for gv, p in zip(muon_views, muon_params):
                    if p.grad is not gv:
                        p.grad = gv
                z1 = getattr(opt, "zero1_adam", None)
                if getattr(opt, "use_zero1_adam", True) and z1 is not None:
                    z1.zero_grads()
                elif getattr(opt, "adam_flat_buf", None) is not None:
                    opt.adam_flat_buf.zero_()
                    for fv, p in zip(opt._adam_flat_views, opt.adam_params):
                        if p.grad is not fv:
                            p.grad = fv

            opt._orig_zero_grads = opt.zero_grads
            opt.zero_grads = _zero_grads_graphed_z1
            opt._sr63_patched_zero_grads = True
            opt.zero_grads()

        eng_cls._patch_optimizer_zero_grads = _a9_patch_optimizer_zero_grads

    orig_capture = getattr(eng_cls, "capture", None)
    if callable(orig_capture):
        def _a9_capture(self_cg, *args, **kwargs):
            ag_eng = getattr(self_cg.opt, "_ag_engine", None)
            if ag_eng is not None:
                ag_eng.finish_all()
                if ag_eng._deferred_a6_refresh is not None:
                    ag_eng._flush_deferred_a6_refresh()
            z1 = getattr(self_cg.opt, "zero1_adam", None)
            if z1 is not None and getattr(self_cg.opt, "use_zero1_adam", False):
                z1.wait_all_gather()
            return orig_capture(self_cg, *args, **kwargs)

        eng_cls.capture = _a9_capture

    orig_run_hidden = getattr(eng_cls, "run_hidden", None)
    if callable(orig_run_hidden):
        def _a9_run_hidden(self_cg, *args, **kwargs):
            ag_eng = getattr(self_cg.opt, "_ag_engine", None)
            if ag_eng is not None and (ag_eng.has_trunk_pending() or ag_eng._deferred_a6_refresh is not None):
                ag_eng.wait_muon_ready()
            out = orig_run_hidden(self_cg, *args, **kwargs)
            if ag_eng is not None and ag_eng.has_pending():
                ag_eng.finish_all()
            return out

        eng_cls.run_hidden = _a9_run_hidden

    orig_run_eager = getattr(eng_cls, "run_eager_segments", None)
    if callable(orig_run_eager):
        def _a9_run_eager_segments(self_cg, *args, **kwargs):
            ag_eng = getattr(self_cg.opt, "_ag_engine", None)
            if ag_eng is not None and (ag_eng.has_trunk_pending() or ag_eng._deferred_a6_refresh is not None):
                ag_eng.wait_muon_ready()
            out = orig_run_eager(self_cg, *args, **kwargs)
            if ag_eng is not None and ag_eng.has_pending():
                ag_eng.finish_all()
            return out

        eng_cls.run_eager_segments = _a9_run_eager_segments

    eng_cls._sr27_a9_cg_hooked = True
    return True


def _resolve_pre_mlp_cb(t, state: list):
    if t is None:
        return None
    cb = getattr(t, "_sr27_pre_mlp_cb", None)
    if cb is not None:
        return cb
    if len(state) > 1 and state[1] and isinstance(t, torch.Tensor):
        return state[1].get((int(t.data_ptr()), t.device))
    return None


def _wrap_sac_mm_on_mod(mod, state: list) -> bool:
    fn = getattr(mod, "sac_mm_linear_swiglu", None)
    if not callable(fn):
        return False
    if getattr(fn, "_sr27_is_mlp_wrapper", False):
        return True

    def _wrapped_sac_mm(*args, **kwargs):
        if state[0]:
            wg = args[1] if len(args) > 1 else kwargs.get("wg")
            cb = _resolve_pre_mlp_cb(wg, state)
            if cb is not None:
                cb()
        return fn(*args, **kwargs)

    _wrapped_sac_mm._sr27_is_mlp_wrapper = True
    _wrapped_sac_mm._sr27_inner_fn = fn
    mod.sac_mm_linear_swiglu = _wrapped_sac_mm
    return True


def _try_hook_sr43_sac(state: list | None) -> bool:
    """Idempotently wrap `sac_mm_linear_swiglu(h, wg, ...)` on `sr43_sac_ckpt` and/or `inkling_ckpt`
    (`Area A10` `sac_mm` / `sac_post` / `sac_full`) when exported on the module.
    """
    if state is None:
        return False
    any_hooked = False
    for mod_name in ("sr43_sac_ckpt", "inkling_ckpt"):
        try:
            mod = __import__(mod_name)
        except Exception:
            continue
        if _wrap_sac_mm_on_mod(mod, state):
            any_hooked = True
    return any_hooked


def _ensure_a6_mlp_hooked(g: dict, wrap_mlp_fn=None) -> None:
    """Idempotently wrap `_A6_MLP.refresh_model_mlp_cache` and `mlp_core{,_sac_mm}` (`Area A6` `sr41_mlp_packed`)
    so microbatch-0 `hidden()` entry never packs stale `b0` weights before `_unpack_stream` finishes, while keeping
    full `Attention-First` split `b0_L0` / `b0_rest` overlap!
    """
    a6_mod = g.get("_A6_MLP")
    if a6_mod is None:
        return
    orig_refresh = getattr(a6_mod, "refresh_model_mlp_cache", None)
    if callable(orig_refresh) and not getattr(orig_refresh, "_sr27_a6_wrapped", False):
        def _wrapped_a6_refresh(mdl):
            ref = getattr(mdl, "_sr27_eng_ref", None)
            eng = ref() if ref is not None else None
            if eng is not None and (eng._pending_b0 or eng._pending_b0_l0 or eng._pending_b0_rest):
                eng._defer_a6_mlp_refresh(mdl, orig_refresh, a6_mod)
                return
            return orig_refresh(mdl)

        _wrapped_a6_refresh._sr27_a6_wrapped = True
        _wrapped_a6_refresh._sr27_inner_fn = orig_refresh
        a6_mod.refresh_model_mlp_cache = _wrapped_a6_refresh
    if callable(wrap_mlp_fn):
        for _fn_name in ("mlp_core", "mlp_core_sac_mm"):
            _fn = getattr(a6_mod, _fn_name, None)
            if callable(_fn) and not getattr(_fn, "_sr27_is_mlp_wrapper", False):
                setattr(a6_mod, _fn_name, wrap_mlp_fn(_fn, 1))


def _ensure_inkling_ckpt_hooked(mlp_hook_state: list | None = None):
    """Idempotently hook `inkling_ckpt` block entrypoints (`split_block`, `sac_full_block`, `sac_mm_block`,
    `sac_post_block`, `dispatch_block`) and `sac_mm_linear_swiglu` when present, complementing outer-eager
    `M.grad_ckpt` and `blk0.mlp_res_query` hooks so stripped host `sac_full` ports work with 0 `inkling_ckpt` edits.
    """
    _try_hook_sr43_sac(mlp_hook_state)
    try:
        import inkling_ckpt as _ickpt
    except Exception:
        return
    for _bname in ("split_block", "sac_full_block", "sac_mm_block", "sac_post_block"):
        _orig_b = getattr(_ickpt, _bname, None)
        if callable(_orig_b) and not getattr(_orig_b, "_sr27_blk_wrapped", False):
            def _make_bwrap(_fn):
                def _hooked_blk(M, blk, hidden_states, normed_blocks, messages, meta):
                    cb = getattr(blk, "_sr27_ag_cb", None)
                    if cb is not None:
                        cb()
                    return _fn(M, blk, hidden_states, normed_blocks, messages, meta)

                _hooked_blk._sr27_blk_wrapped = True
                return _hooked_blk

            setattr(_ickpt, _bname, _make_bwrap(_orig_b))
    if getattr(_ickpt, "_sr27_split_hooked", False):
        return
    orig_dispatch = getattr(_ickpt, "dispatch_block", None)
    if callable(orig_dispatch):
        sac_hooked = [False]

        def _hooked_dispatch_block(M, blk, hidden_states, normed_blocks, messages, meta):
            st = getattr(M, "_sr27_mlp_hook_state", None)
            if st is not None and st[0] and not sac_hooked[0]:
                sac_hooked[0] = _try_hook_sr43_sac(st)
            cb = getattr(blk, "_sr27_ag_cb", None)
            if cb is not None:
                cb()
            return orig_dispatch(M, blk, hidden_states, normed_blocks, messages, meta)

        _ickpt.dispatch_block = _hooked_dispatch_block
    _ickpt._sr27_split_hooked = True


def _install_mlp_hooks_into_globals(blk0) -> list | None:
    """Idempotently wrap `_MLP_POST*`, outer-eager `_BLOCK_AR` / `_IAR2.block_attn_res_rms_norm` (`blk0.mlp_res_query`
    post-hook), `grad_ckpt`, `compile_blocks`, and `set_a6_mode` via `Block.forward.__globals__` (never `sys.modules`)
    so Layer-0/1 block-entry and Layer-0 `b0_L0` pre-MLP waits fire across eager, `torch.compile`, `G2_EPILOGUE`,
    `Area A6`, `inkling_ckpt.split_block`, `Area A10` `dispatch_block`, AND stripped host `sac_full` ports (`#aad67c1`)
    with zero `inkling_ckpt.py` edits and zero Dynamo guard churn.
    """
    cls_fwd = getattr(type(blk0), "forward", None)
    g = getattr(cls_fwd, "__globals__", None)
    if not isinstance(g, dict):
        fwd_fn = getattr(blk0, "forward", None)
        g = getattr(fwd_fn, "__globals__", None)
    if not isinstance(g, dict) or ("_MLP_POST" not in g and "_MLP_POST_NORMED" not in g):
        return None
    _ensure_a6_mlp_hooked(g)
    reapply_fn = g.get("_sr27_reapply_mlp_wrappers")
    state = g.get("_sr27_mlp_hook_state")
    if isinstance(state, list) and len(state) >= 1:
        if len(state) == 1:
            state.append({})
        if callable(reapply_fn):
            reapply_fn()
        _try_hook_sr43_sac(state)
        return state

    state = [0, {}]  # [armed_count, {(data_ptr, device): cb}] — handles detached q_leaf/wg in sac_v2_host

    def _wrap_mlp_fn(fn, wg_arg_idx: int):
        if getattr(fn, "_sr27_is_mlp_wrapper", False):
            return fn

        def _wrapped(*args, **kwargs):
            if state[0]:
                wg = args[wg_arg_idx] if len(args) > wg_arg_idx else kwargs.get("wg")
                cb = _resolve_pre_mlp_cb(wg, state)
                if cb is not None:
                    cb()
            return fn(*args, **kwargs)

        _wrapped._sr27_is_mlp_wrapper = True
        _wrapped._sr27_inner_fn = fn
        return _wrapped

    def _wrap_ar_post_fn(fn):
        if getattr(fn, "_sr27_is_ar_wrapper", False):
            return fn

        def _wrapped_ar(*args, **kwargs):
            res = fn(*args, **kwargs)
            if state[0]:
                q = args[2] if len(args) > 2 else kwargs.get("query")
                cb = _resolve_pre_mlp_cb(q, state)
                if cb is not None:
                    cb()
            return res

        _wrapped_ar._sr27_is_ar_wrapper = True
        _wrapped_ar._sr27_inner_fn = fn
        return _wrapped_ar

    def _reapply_mlp_wrappers():
        _ensure_a6_mlp_hooked(g, _wrap_mlp_fn)
        for fn_name, wg_idx in (
            ("_MLP_POST", 2),
            ("_MLP_POST_NORMED", 1),
            ("_MLP_POST_RES", 1),
            ("_MLP_POST_RES_K", 1),
        ):
            if fn_name in g and callable(g[fn_name]):
                g[fn_name] = _wrap_mlp_fn(g[fn_name], wg_idx)
        if "_BLOCK_AR" in g and callable(g["_BLOCK_AR"]):
            g["_BLOCK_AR"] = _wrap_ar_post_fn(g["_BLOCK_AR"])
        _iar2 = g.get("_IAR2")
        if _iar2 is not None and callable(getattr(_iar2, "block_attn_res_rms_norm", None)):
            _iar2.block_attn_res_rms_norm = _wrap_ar_post_fn(_iar2.block_attn_res_rms_norm)
        _gckpt = g.get("grad_ckpt")
        if callable(_gckpt) and not getattr(_gckpt, "_sr27_gckpt_wrapped", False):
            def _make_gckpt(_fn):
                def _wrapped_gckpt(target, *args, **kwargs):
                    cb = getattr(target, "_sr27_ag_cb", None)
                    if cb is not None:
                        cb()
                    return _fn(target, *args, **kwargs)

                _wrapped_gckpt._sr27_gckpt_wrapped = True
                _wrapped_gckpt._sr27_inner_fn = _fn
                return _wrapped_gckpt

            g["grad_ckpt"] = _make_gckpt(_gckpt)
        for _setter_name in ("set_a6_mode", "set_a6_mlp_enabled", "compile_blocks"):
            _orig_s = g.get(_setter_name)
            if callable(_orig_s) and not getattr(_orig_s, "_sr27_setter_wrapped", False):
                def _make_swrap(_sfn):
                    def _wrapped_setter(*args, **kwargs):
                        res = _sfn(*args, **kwargs)
                        _reapply_mlp_wrappers()
                        return res

                    _wrapped_setter._sr27_setter_wrapped = True
                    return _wrapped_setter

                g[_setter_name] = _make_swrap(_orig_s)

    g["_sr27_reapply_mlp_wrappers"] = _reapply_mlp_wrappers
    _reapply_mlp_wrappers()

    g["_sr27_mlp_hook_state"] = state
    _try_hook_sr43_sac(state)
    return state


class SR27AsyncAllGatherEngine:
    """Manages Part B v7 EDF `lm_head` + shape-adaptive `PolarExpress -> AllGather` overlap + split `b0_L0`/`b0_rest` SM90 unpack."""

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

        # Largest-group-first canonical bucket partitioning: `(D, I)` (`71-76%`), `(D, D)` (`18-22%`), `rest` (`4-9%`)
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

        self.b0_ois = [oi for k in self.b0_keys for oi in opt.groups[k]]
        self.b1_ois = [oi for k in self.b1_keys for oi in opt.groups[k]]
        self.b2_ois = [oi for k in self.b2_keys for oi in opt.groups[k]]
        assert len(self.b0_ois) + len(self.b1_ois) + len(self.b2_ois) == len(opt.muon_params), (
            f"Group bucket coverage mismatch: {len(self.b0_ois)} + {len(self.b1_ois)} + {len(self.b2_ois)} != {len(opt.muon_params)}"
        )

        # Stage-2 coalesced `b2_sh_slab -> w_act_b2_slab`, `_UnpackBucketPlan`s, `_unpack_stream`, and model hooks
        # are lazily allocated on first `enable_async_overlap=True` activation so standalone `ag_overlap=False`
        # instances allocate 0 extra bytes and install 0 hooks while still supporting `set_a9_mode(ag_overlap=True)`.
        self._async_resources_ready = False
        self._use_b2_slab = False
        self._b2_slab_authoritative = False
        self._b2_key_slices: list[tuple[tuple[int, int], int, int]] = []
        self._b2_sh_dst_views: list[torch.Tensor] = []
        self._b2_sh_dst_3d_views: list[torch.Tensor] = []
        self._b2_tot_views: list[torch.Tensor] = []
        self._b2_slab_views: list[torch.Tensor] = []
        self.b2_sh_numel = 0
        self.b2_sh_slab = None
        self.w_act_b2_slab = None

        self.bucket0 = None
        self.bucket0_l0 = None
        self.bucket0_rest = None
        self._has_split_b0 = False
        self._req_split_b0_ag = os.environ.get("OTINK_A9_SPLIT_B0_AG", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
        self._use_split_b0_ag = False
        self._b0_k_split = 0
        self._b0_split_l0_dst = None
        self._b0_split_rest_dst = None
        self._b0_split_layout_active = False
        self._b0_split_w_act_ver = -1
        self.bucket1 = None
        self.bucket2 = None

        # Zero-alloc `DualSurface` head fold metadata (compact active non-owner quads)
        self._head_rows_i32 = None
        self._head_active_quads_i32 = None
        self._head_rows_idempotent = False
        self._refresh_head_surface(opt)

        self._unpack_stream = None
        self._ev_b0_ready = None
        self._ev_b0_l0_ready = None
        self._ev_b0_rest_ready = None
        self._ev_b1_ready = None
        self._ev_b2_ready = None
        self._ev_head_ready = None

        self._pending_b0 = False
        self._pending_b0_l0 = False
        self._pending_b0_rest = False
        self._pending_b1 = False
        self._pending_b2 = False
        self._pending_head = False
        self._active_attn_first = False
        self._pre_mlp_armed = False
        self._deferred_a6_refresh = None
        self._ag_srcs_keepalive = []
        self._ag_works_keepalive = []
        self._prelaunched_srcs = []
        self._prelaunched_works = []
        self.last_hook_trace: list[str] = []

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
        self._defer_mlp_req = env_defer_mlp not in ("0", "false", "no", "off")
        self._mlp_hook_state = None
        self._blk0_gate_w = None
        self._blk0_mlp_res_q = None
        self._model_globals = None
        self._b0_is_pure_mlp = b0_pure_mlp
        self._defer_mlp_ag = False

        total_muon_bf16_bytes = sum(int(t.numel()) * int(t.element_size()) for t in opt.w_act_tot.values())
        self.muon_ag_total_mb = float(total_muon_bf16_bytes) / (1024.0 * 1024.0)
        attn_first_min_mb = float(os.environ.get("OTINK_A9_ATTN_FIRST_MIN_MB", str(DEFAULT_ATTN_FIRST_MIN_MB)))
        self._shape_prefers_attn_first = (self.muon_ag_total_mb >= attn_first_min_mb) and bool(self.b0_keys)
        self._force_head_first = os.environ.get("OTINK_A9_HEAD_FIRST", "0").strip().lower() in ("1", "true", "yes", "on")
        self.step_has_sync_barrier = False
        _try_hook_sr63_cuda_graphs()

        if self.enable_async_overlap:
            self._ensure_async_resources()

    def _ensure_async_resources(self):
        if self._async_resources_ready:
            return
        opt = self.opt
        model = opt.model
        L = self.num_layers

        self._use_b2_slab = (len(self.b2_keys) >= 2)
        self._b2_slab_authoritative = False
        self._b2_key_slices.clear()
        self._b2_sh_dst_views.clear()
        self._b2_sh_dst_3d_views.clear()
        self._b2_tot_views.clear()
        self._b2_slab_views.clear()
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

        self._use_split_b0_ag = False
        self._b0_k_split = 0
        self._b0_split_l0_dst = None
        self._b0_split_rest_dst = None
        self._b0_split_layout_active = False
        self._b0_split_w_act_ver = -1
        self.bucket0 = _UnpackBucketPlan(opt, self.b0_ois)
        if L >= 2 and self.b0_ois:
            later_param_ids = {id(p) for blk in model.layers[1:] for p in blk.parameters()}
            b0_l0_ois = [oi for oi in self.b0_ois if id(opt.muon_params[oi]) not in later_param_ids]
            b0_rest_ois = [oi for oi in self.b0_ois if id(opt.muon_params[oi]) in later_param_ids]
            if b0_l0_ois and b0_rest_ois:
                b0_split_src_override: dict[int, torch.Tensor] | None = None
                if self._req_split_b0_ag and dist.is_initialized() and opt.world > 1 and len(self.b0_keys) == 1:
                    key0 = self.b0_keys[0]
                    per_k0 = int(opt.P_sh[key0].shape[0])
                    k_sp = max((opt.param_to_slot[oi][1] % per_k0) for oi in b0_l0_ois) + 1
                    if 0 < k_sp < per_k0:
                        world = int(opt.world)
                        k_rest = per_k0 - k_sp
                        n_l0_tot = world * k_sp
                        w0_tot = opt.w_act_tot[key0]
                        self._use_split_b0_ag = True
                        self._b0_k_split = k_sp
                        self._b0_split_l0_dst = w0_tot[:n_l0_tot]
                        self._b0_split_rest_dst = w0_tot[n_l0_tot:]
                        b0_split_src_override = {}
                        for oi in self.b0_ois:
                            _, pos = opt.param_to_slot[oi]
                            owner_r = pos // per_k0
                            local_k = pos % per_k0
                            if local_k < k_sp:
                                split_pos = owner_r * k_sp + local_k
                            else:
                                split_pos = n_l0_tot + owner_r * k_rest + (local_k - k_sp)
                            b0_split_src_override[oi] = w0_tot[split_pos]
                self.bucket0_l0 = _UnpackBucketPlan(opt, b0_l0_ois, src_override=b0_split_src_override)
                self.bucket0_rest = _UnpackBucketPlan(opt, b0_rest_ois, src_override=b0_split_src_override)
                self._has_split_b0 = True
            else:
                self.bucket0_l0 = None
                self.bucket0_rest = None
                self._has_split_b0 = False
        else:
            self.bucket0_l0 = None
            self.bucket0_rest = None
            self._has_split_b0 = False

        self.bucket1 = _UnpackBucketPlan(opt, self.b1_ois)
        self.bucket2 = _UnpackBucketPlan(opt, self.b2_ois, src_override=b2_src_override)

        if self.use_cuda and self._unpack_stream is None:
            self._unpack_stream = torch.cuda.Stream(device=self.dev)
            self._ev_b0_ready = torch.cuda.Event(enable_timing=False)
            self._ev_b0_l0_ready = torch.cuda.Event(enable_timing=False)
            self._ev_b0_rest_ready = torch.cuda.Event(enable_timing=False)
            self._ev_b1_ready = torch.cuda.Event(enable_timing=False)
            self._ev_b2_ready = torch.cuda.Event(enable_timing=False)
            self._ev_head_ready = torch.cuda.Event(enable_timing=False)

        self._mlp_hook_state = _install_mlp_hooks_into_globals(model.layers[0]) if L > 0 else None
        self._blk0_gate_w = (
            getattr(getattr(model.layers[0], "gate_proj", None), "weight", None) if L > 0 else None
        )
        self._blk0_mlp_res_q = getattr(model.layers[0], "mlp_res_query", None) if L > 0 else None
        _cls_fwd = getattr(type(model.layers[0]), "forward", None) if L > 0 else None
        self._model_globals = getattr(_cls_fwd, "__globals__", None) if _cls_fwd is not None else None
        has_mlp_hook = (self._mlp_hook_state is not None) and (self._blk0_gate_w is not None)
        self._defer_mlp_ag = bool(self._defer_mlp_req and self._b0_is_pure_mlp and has_mlp_hook)
        self._install_model_hooks(model)
        self._async_resources_ready = True

    def set_async_overlap(self, enabled: bool):
        enabled = bool(enabled)
        if not enabled:
            self.finish_all()
            self.sync_b2_slab_to_w_act_tot()
            self.enable_async_overlap = False
            return
        self.enable_async_overlap = True
        self._ensure_async_resources()
        if not self._b2_slab_authoritative:
            self.sync_w_act_tot_to_b2_slab()

    @property
    def opt(self):
        o = self._opt_ref()
        assert o is not None, "ShardedInklingMuonH was garbage-collected while SR27AsyncAllGatherEngine is active"
        return o

    def _is_cuda_graph_trunk_active(self, ids: torch.Tensor | None = None, num_passes=None) -> bool:
        """Detect Area A11 (`sr63_cuda_graphs.GraphedTrunkEngine`) active on `opt.model`."""
        opt = self._opt_ref()
        if opt is None:
            return False
        model = getattr(opt, "model", None)
        cg_engine = getattr(model, "_cuda_graph_engine", None) if model is not None else None
        if cg_engine is None or not getattr(cg_engine, "ready", False) or getattr(cg_engine, "in_flight", False):
            return False
        if ids is None:
            return True
        c = getattr(model, "c", None) or {}
        n_passes = c.get("loop_num_passes", 1) if num_passes is None else int(num_passes)
        return bool(
            n_passes == 1
            and model.training
            and torch.is_grad_enabled()
            and (not torch.is_inference_mode_enabled())
            and isinstance(ids, torch.Tensor)
            and (ids.is_cuda or getattr(cg_engine, "_dryrun_cpu", False))
            and ids.ndim == 1
            and ids.numel() == getattr(cg_engine, "captured_N", -1)
        )

    def _use_attn_first_schedule(self) -> bool:
        return bool(
            self._defer_mlp_ag
            and self._shape_prefers_attn_first
            and (not self.step_has_sync_barrier)
            and (not self._is_cuda_graph_trunk_active())
        )

    def _use_head_first_schedule(self) -> bool:
        return bool(self.step_has_sync_barrier or self._force_head_first)

    def _canonicalize_b0_w_act_tot(self):
        """Restore canonical `(world, per_k, d_out, d_in)` ordering in `opt.w_act_tot[key0]` if `Attention-First`
        `split_b0_ag` wrote `[l0_split | rest_split]` in-place (`+0.00 B` persistent HBM) and no subsequent
        canonical write (`load_rank_state_dict`, `reset_from_model`, `Largest-First`) bumped `_version`.
        """
        if not self._b0_split_layout_active:
            return
        opt = self._opt_ref()
        if opt is None or (not self._use_split_b0_ag) or (not self.b0_keys):
            self._b0_split_layout_active = False
            return
        key0 = self.b0_keys[0]
        w_tot = opt.w_act_tot.get(key0)
        if w_tot is None or int(w_tot._version) != self._b0_split_w_act_ver:
            self._b0_split_layout_active = False
            return
        self.finish_all()
        world = int(opt.world)
        k_sp = int(self._b0_k_split)
        per_k = int(opt.P_sh[key0].shape[0])
        k_rest = per_k - k_sp
        d_out, d_in = key0
        l0_part = w_tot[: world * k_sp].view(world, k_sp, d_out, d_in)
        rest_part = w_tot[world * k_sp :].view(world, k_rest, d_out, d_in)
        canon = torch.cat([l0_part, rest_part], dim=1).reshape_as(w_tot)
        w_tot.copy_(canon)
        self._b0_split_layout_active = False

    def sync_w_act_tot_to_b2_slab(self):
        """Populate `w_act_b2_slab` from `opt.w_act_tot` (`__init__`, `reset_from_model`, `load_rank_state_dict`)."""
        if self._b0_split_layout_active:
            opt = self._opt_ref()
            if opt is not None and self.b0_keys:
                w_tot = opt.w_act_tot.get(self.b0_keys[0])
                if w_tot is None or int(w_tot._version) != self._b0_split_w_act_ver:
                    self._b0_split_layout_active = False
        if self._use_b2_slab and self._b2_tot_views:
            torch._foreach_copy_(self._b2_slab_views, self._b2_tot_views)
            self._b2_slab_authoritative = False

    def sync_b2_slab_to_w_act_tot(self):
        """Materialize canonical `opt.w_act_tot` for `rank_state_dict()` or synchronous mode."""
        self._canonicalize_b0_w_act_tot()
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
        self._refresh_head_surface(self.opt)
        if self.enable_async_overlap and not self._async_resources_ready:
            self._ensure_async_resources()
        if not self._async_resources_ready:
            return
        self.sync_w_act_tot_to_b2_slab()
        self.bucket0.refresh(self.opt)
        if self.bucket0_l0 is not None:
            self.bucket0_l0.refresh(self.opt)
        if self.bucket0_rest is not None:
            self.bucket0_rest.refresh(self.opt)
        self.bucket1.refresh(self.opt)
        self.bucket2.refresh(self.opt)

    rebuild_head_fold = refresh_metadata

    def _use_triton_kernels(self) -> bool:
        return _HAS_TRITON and (self.use_cuda or self._cpu_triton_interpret)

    def fold_head_surface_inplace(self, *, _bump_version: bool = True):
        opt = self.opt
        hsr = opt.head_surface_rows
        if hsr is None or hsr.numel() == 0:
            if _bump_version:
                _bump_param_versions([opt.head_act, opt.head])
            return
        if self._head_rows_idempotent and self._head_active_quads_i32 is not None and self._use_triton_kernels():
            n_active = int(self._head_active_quads_i32.shape[0])
            if n_active > 0:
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
        if _bump_version:
            _bump_param_versions([opt.head_act, opt.head])

    def _mark_model_weights_dirty(self):
        """Mark `model._ws_dirty = True` whenever raw-pointer Triton unpack updates `p.data`, complementing
        `_bump_param_versions` (`TensorImpl::_version`) so `Area A6` (`sr41_mlp_packed`) never reuses stale slabs.
        """
        opt = self._opt_ref()
        if opt is not None:
            mdl = getattr(opt, "model", None)
            if mdl is not None:
                mdl._ws_dirty = True

    def _defer_a6_mlp_refresh(self, mdl, orig_refresh, a6_mod):
        mdl._ws_dirty = True
        self._deferred_a6_refresh = (mdl, orig_refresh, a6_mod)
        layers = getattr(mdl, "layers", None)
        ptr_map = getattr(a6_mod, "_PTR_TO_PACKED", None)
        if layers and len(layers) > 0 and isinstance(ptr_map, dict):
            blk0 = layers[0]
            wg0 = blk0.gate_proj.weight
            wu0 = blk0.up_proj.weight
            wd0 = blk0.down_proj.weight
            dev_idx = int(wg0.device.index or 0) if wg0.is_cuda else -1
            pk0 = (int(wg0.data_ptr()), int(wu0.data_ptr()), int(wd0.data_ptr()), dev_idx)
            ptr_map.pop(pk0, None)

    def _refresh_a6_layer0_slice(self):
        if self._deferred_a6_refresh is None:
            return
        if not self._pending_b0_rest:
            self._flush_deferred_a6_refresh()
            return
        mdl, _orig_refresh, a6_mod = self._deferred_a6_refresh
        layers = getattr(mdl, "layers", None)
        cache = getattr(mdl, "_a6_mlp_cache", None)
        ptr_map = getattr(a6_mod, "_PTR_TO_PACKED", None)
        if (
            layers
            and len(layers) > 0
            and isinstance(cache, dict)
            and len(cache.get("dsts", ())) >= 3
            and len(cache.get("w_gu", ())) >= 1
            and len(cache.get("wd", ())) >= 1
            and isinstance(ptr_map, dict)
        ):
            blk0 = layers[0]
            wg0 = blk0.gate_proj.weight
            wu0 = blk0.up_proj.weight
            wd0 = blk0.down_proj.weight
            if cache.get("device") == wg0.device:
                torch._foreach_copy_(cache["dsts"][:3], [wg0.detach(), wu0.detach(), wd0.detach()])
                safe_ver = getattr(a6_mod, "_safe_ver", None)
                wg_v = int(safe_ver(wg0)) if callable(safe_ver) else int(wg0._version)
                wu_v = int(safe_ver(wu0)) if callable(safe_ver) else int(wu0._version)
                wd_v = int(safe_ver(wd0)) if callable(safe_ver) else int(wd0._version)
                dev_idx = int(wg0.device.index or 0) if wg0.is_cuda else -1
                pk0 = (int(wg0.data_ptr()), int(wu0.data_ptr()), int(wd0.data_ptr()), dev_idx)
                ptr_map[pk0] = (cache["w_gu"][0], cache["wd"][0], wg_v, wu_v, wd_v)
                if callable(getattr(a6_mod, "pack_gate_up_weight", None)):
                    blk0._a6_w_gu = cache["w_gu"][0]
                    blk0._a6_wd = cache["wd"][0]
        elif (
            layers
            and len(layers) > 0
            and cache is not None
            and hasattr(cache, "w_gu")
            and hasattr(cache, "wd")
        ):
            blk0 = layers[0]
            wg0 = blk0.gate_proj.weight
            wu0 = blk0.up_proj.weight
            wd0 = blk0.down_proj.weight
            inter = int(wg0.shape[0])
            cache.w_gu[0, :inter].copy_(wg0.detach())
            cache.w_gu[0, inter:].copy_(wu0.detach())
            cache.wd[0].copy_(wd0.detach())
            if callable(getattr(a6_mod, "pack_gate_up_weight", None)):
                blk0._a6_w_gu = cache.w_gu[0]
                blk0._a6_wd = cache.wd[0]

    def _flush_deferred_a6_refresh(self):
        pending = self._deferred_a6_refresh
        if pending is None:
            return
        self._deferred_a6_refresh = None
        mdl, orig_refresh, _a6_mod = pending
        mdl._ws_dirty = True
        orig_refresh(mdl)

    def unpack_all_sync(self):
        if not self._async_resources_ready:
            opt = self.opt
            if opt._param_copy_dsts:
                torch._foreach_copy_(opt._param_copy_dsts, opt._param_copy_srcs)
            _bump_param_versions(opt.muon_params)
            self._mark_model_weights_dirty()
            return
        self._canonicalize_b0_w_act_tot()
        self.sync_w_act_tot_to_b2_slab()
        use_triton = self._use_triton_kernels()
        self.bucket0.launch(use_triton)
        self.bucket1.launch(use_triton)
        self.bucket2.launch(use_triton)
        self._mark_model_weights_dirty()

    def warmup(self):
        """Pre-compiles Triton unpack & `DualSurface` fold kernels during untimed setup with 0.0 ULP side effects."""
        if not self._use_triton_kernels():
            return
        if self.enable_async_overlap and not self._async_resources_ready:
            self._ensure_async_resources()
        if not self._async_resources_ready:
            return
        self.finish_all()
        self._canonicalize_b0_w_act_tot()
        self.sync_w_act_tot_to_b2_slab()
        opt = self.opt
        saved_muon = [p.detach().clone() for p in opt.muon_params]
        saved_head_act = opt.head_act.detach().clone()
        saved_head = opt.head.detach().clone()
        if self._has_split_b0 and self._shape_prefers_attn_first:
            self.bucket0_l0.launch(True, _bump_version=False)
            self.bucket0_rest.launch(True, _bump_version=False)
        self.bucket0.launch(True, _bump_version=False)
        self.bucket1.launch(True, _bump_version=False)
        self.bucket2.launch(True, _bump_version=False)
        self.fold_head_surface_inplace(_bump_version=False)
        if saved_muon:
            torch._foreach_copy_([p.data for p in opt.muon_params], saved_muon)
        opt.head_act.data.copy_(saved_head_act)
        opt.head.data.copy_(saved_head)

    def _arm_pre_mlp_hook(self):
        if self._pre_mlp_armed or self._mlp_hook_state is None or self._blk0_gate_w is None:
            return
        cb = self._on_layer0_pre_mlp
        self._blk0_gate_w._sr27_pre_mlp_cb = cb
        if self._blk0_mlp_res_q is not None:
            self._blk0_mlp_res_q._sr27_pre_mlp_cb = cb
        if len(self._mlp_hook_state) > 1 and isinstance(self._mlp_hook_state[1], dict):
            ptr_cbs = self._mlp_hook_state[1]
            ptr_cbs[(int(self._blk0_gate_w.data_ptr()), self._blk0_gate_w.device)] = cb
            if self._blk0_mlp_res_q is not None:
                ptr_cbs[(int(self._blk0_mlp_res_q.data_ptr()), self._blk0_mlp_res_q.device)] = cb
        self._mlp_hook_state[0] += 1
        self._pre_mlp_armed = True

    def _disarm_pre_mlp_hook(self):
        if not self._pre_mlp_armed:
            return
        self._pre_mlp_armed = False
        if self._mlp_hook_state is not None and len(self._mlp_hook_state) > 1 and isinstance(self._mlp_hook_state[1], dict):
            ptr_cbs = self._mlp_hook_state[1]
            if self._blk0_gate_w is not None:
                ptr_cbs.pop((int(self._blk0_gate_w.data_ptr()), self._blk0_gate_w.device), None)
            if self._blk0_mlp_res_q is not None:
                ptr_cbs.pop((int(self._blk0_mlp_res_q.data_ptr()), self._blk0_mlp_res_q.device), None)
        if self._blk0_gate_w is not None:
            self._blk0_gate_w._sr27_pre_mlp_cb = None
        if self._blk0_mlp_res_q is not None:
            self._blk0_mlp_res_q._sr27_pre_mlp_cb = None
        if self._mlp_hook_state is not None and self._mlp_hook_state[0] > 0:
            self._mlp_hook_state[0] -= 1

    def _on_layer0_pre_mlp(self):
        if self.use_cuda and torch.cuda.is_current_stream_capturing():
            return
        self._disarm_pre_mlp_hook()
        if self._pending_b0_l0 or self._pending_b0:
            self.last_hook_trace.append("blk0_pre_mlp")
            self.wait_b0_l0()
            self.wait_b0()
        if self._deferred_a6_refresh is not None:
            self._refresh_a6_layer0_slice()

    def _maybe_release_keepalive(self):
        if not (
            self._pending_b0
            or self._pending_b0_l0
            or self._pending_b0_rest
            or self._pending_b1
            or self._pending_b2
            or self._pending_head
        ):
            self._ag_srcs_keepalive.clear()
            self._ag_works_keepalive.clear()
            self._prelaunched_srcs.clear()
            self._prelaunched_works.clear()

    def wait_b0(self):
        if self._pending_b0:
            if self.use_cuda:
                torch.cuda.current_stream(self.dev).wait_event(self._ev_b0_ready)
            self._pending_b0 = False
            self._maybe_release_keepalive()

    def wait_b0_l0(self):
        if self._pending_b0_l0:
            if self.use_cuda:
                torch.cuda.current_stream(self.dev).wait_event(self._ev_b0_l0_ready)
            self._pending_b0_l0 = False
            self._maybe_release_keepalive()

    def wait_b0_rest(self):
        if self._pending_b0_rest:
            if self.use_cuda:
                torch.cuda.current_stream(self.dev).wait_event(self._ev_b0_rest_ready)
            self._pending_b0_rest = False
            self._maybe_release_keepalive()

    def wait_b1(self):
        if self._pending_b1:
            if self.use_cuda:
                torch.cuda.current_stream(self.dev).wait_event(self._ev_b1_ready)
            self._pending_b1 = False
            self._maybe_release_keepalive()

    def wait_b2(self):
        if self._pending_b2:
            if self.use_cuda:
                torch.cuda.current_stream(self.dev).wait_event(self._ev_b2_ready)
            self._pending_b2 = False
            self._maybe_release_keepalive()

    def wait_head(self):
        if self._pending_head:
            if self.use_cuda:
                torch.cuda.current_stream(self.dev).wait_event(self._ev_head_ready)
            self._pending_head = False
            self._maybe_release_keepalive()

    def has_trunk_pending(self) -> bool:
        return (
            self._pending_b0
            or self._pending_b0_l0
            or self._pending_b0_rest
            or self._pending_b1
            or self._pending_b2
        )

    def has_pending(self) -> bool:
        return self.has_trunk_pending() or self._pending_head

    def _on_cudagraph_trunk_entry(self):
        """Wait all trunk (`b0/b1/b2` + `Part C` Adam) events before `GraphedTrunkEngine.run_hidden` replays
        `segments[0].fwd_graph`, while keeping `_pending_head` (`Head-Last`) overlapped across the entire trunk!
        """
        if self._pre_mlp_armed:
            self._disarm_pre_mlp_hook()
        if self.has_trunk_pending():
            self.last_hook_trace.append("cg_trunk_entry")
            self.wait_b0()
            self.wait_b0_l0()
            self.wait_b0_rest()
            self.wait_b1()
            self.wait_b2()
        opt = self._opt_ref()
        if opt is not None and getattr(opt, "use_zero1_adam", False) and getattr(opt, "zero1_adam", None) is not None:
            opt.zero1_adam.wait_all_gather()
        if self._deferred_a6_refresh is not None:
            self._flush_deferred_a6_refresh()
        self._active_attn_first = False

    wait_muon_ready = _on_cudagraph_trunk_entry

    def finish_all(self):
        if self._pre_mlp_armed:
            self._disarm_pre_mlp_hook()
        if self.has_pending():
            if self._pending_head:
                self.last_hook_trace.append("head_wait")
            self.wait_head()
            self.wait_b0()
            self.wait_b0_l0()
            self.wait_b0_rest()
            self.wait_b1()
            self.wait_b2()
        if self._deferred_a6_refresh is not None:
            self._flush_deferred_a6_refresh()
        self._active_attn_first = False

    def close(self):
        self._deferred_a6_refresh = None
        self.finish_all()
        opt = self._opt_ref()
        if opt is not None:
            model = getattr(opt, "model", None)
            if model is not None:
                model._sr27_eng_ref = None
                if len(model.layers) > 0:
                    blk0 = model.layers[0]
                    blk0._sr27_ag_cb = None
                    blk0._sr27_post_attn_cb = None
                if len(model.layers) > 1:
                    model.layers[1]._sr27_ag_cb = None
        self._blk0_gate_w = None
        self._blk0_mlp_res_q = None
        self._model_globals = None
        self._b2_key_slices.clear()
        self._b2_sh_dst_views.clear()
        self._b2_sh_dst_3d_views.clear()
        self._b2_tot_views.clear()
        self._b2_slab_views.clear()
        self.b2_sh_slab = None
        self.w_act_b2_slab = None
        self.bucket0 = None
        self.bucket0_l0 = None
        self.bucket0_rest = None
        self.bucket1 = None
        self.bucket2 = None
        self._has_split_b0 = False
        self._use_split_b0_ag = False
        self._b0_k_split = 0
        self._b0_split_l0_dst = None
        self._b0_split_rest_dst = None
        self._b0_split_layout_active = False
        self._b0_split_w_act_ver = -1
        self._use_b2_slab = False
        self._b2_slab_authoritative = False
        self._async_resources_ready = False
        self._ag_srcs_keepalive.clear()
        self._ag_works_keepalive.clear()
        self._prelaunched_srcs.clear()
        self._prelaunched_works.clear()

    def _install_model_hooks(self, model):
        _ensure_inkling_ckpt_hooked(self._mlp_hook_state)
        _try_hook_sr63_cuda_graphs()
        model._sr27_eng_ref = weakref.ref(self)

        def _get_eng():
            ref = getattr(model, "_sr27_eng_ref", None)
            return ref() if ref is not None else None

        def _cb_blk0_entry(*_a):
            eng = _get_eng()
            if eng is None or (eng.use_cuda and torch.cuda.is_current_stream_capturing()):
                return
            if eng._active_attn_first:
                if eng._pending_b1 or eng._pending_b2:
                    eng.last_hook_trace.append("blk0_entry")
                    eng.wait_b2()
                    eng.wait_b1()
            else:
                if eng._pending_b0 or eng._pending_b0_l0 or eng._pending_b0_rest or eng._pending_b1 or eng._pending_b2:
                    eng.last_hook_trace.append("blk0_entry")
                    eng.wait_b0()
                    eng.wait_b0_l0()
                    eng.wait_b0_rest()
                    eng.wait_b1()
                    eng.wait_b2()
                if eng._deferred_a6_refresh is not None:
                    eng._flush_deferred_a6_refresh()

        def _cb_blk1_entry(*_a):
            eng = _get_eng()
            if eng is None or (eng.use_cuda and torch.cuda.is_current_stream_capturing()):
                return
            if eng._pre_mlp_armed or eng._pending_b0 or eng._pending_b0_l0 or eng._pending_b0_rest:
                eng._disarm_pre_mlp_hook()
                eng.last_hook_trace.append("blk1_entry")
                eng.wait_b0()
                eng.wait_b0_l0()
                eng.wait_b0_rest()
            if eng._deferred_a6_refresh is not None:
                eng._flush_deferred_a6_refresh()

        if self.num_layers > 0:
            blk0 = model.layers[0]
            blk0._sr27_ag_cb = _cb_blk0_entry
            blk0._sr27_post_attn_cb = None
            if not getattr(blk0, "_sr27_pre_hook_installed", False):
                blk0.register_forward_pre_hook(
                    lambda mod, *_a: mod._sr27_ag_cb() if getattr(mod, "_sr27_ag_cb", None) is not None else None
                )
                blk0._sr27_pre_hook_installed = True

        if self.num_layers > 1:
            blk1 = model.layers[1]
            blk1._sr27_ag_cb = _cb_blk1_entry
            if not getattr(blk1, "_sr27_pre_hook_installed", False):
                blk1.register_forward_pre_hook(
                    lambda mod, *_a: mod._sr27_ag_cb() if getattr(mod, "_sr27_ag_cb", None) is not None else None
                )
                blk1._sr27_pre_hook_installed = True

        if getattr(model, "_sr27_hooks_installed", False):
            return

        _inst_hidden = model.__dict__.get("hidden") if hasattr(model, "__dict__") else model.hidden
        _mdl_cls = type(model)

        def _wrapped_hidden(*args, **kwargs):
            eng = _get_eng()
            if eng is not None and not (eng.use_cuda and torch.cuda.is_current_stream_capturing()):
                if eng.has_trunk_pending() and isinstance(eng._model_globals, dict):
                    _g = eng._model_globals
                    _gc = _g.get("grad_ckpt")
                    _mp = _g.get("_MLP_POST")
                    _a6 = _g.get("_A6_MLP")
                    if (
                        (callable(_gc) and not getattr(_gc, "_sr27_gckpt_wrapped", False))
                        or (callable(_mp) and not getattr(_mp, "_sr27_is_mlp_wrapper", False))
                        or (
                            _a6 is not None
                            and callable(getattr(_a6, "refresh_model_mlp_cache", None))
                            and not getattr(_a6.refresh_model_mlp_cache, "_sr27_a6_wrapped", False)
                        )
                    ):
                        _re = _g.get("_sr27_reapply_mlp_wrappers")
                        if callable(_re):
                            _re()
                if (eng.has_trunk_pending() or eng._deferred_a6_refresh is not None) and eng._is_cuda_graph_trunk_active(
                    args[0] if args else kwargs.get("ids"),
                    args[3] if len(args) > 3 else kwargs.get("num_passes"),
                ):
                    eng._on_cudagraph_trunk_entry()
            out = _inst_hidden(*args, **kwargs) if _inst_hidden is not None else _mdl_cls.hidden(model, *args, **kwargs)
            eng = _get_eng()
            if eng is not None and eng.has_pending() and not (eng.use_cuda and torch.cuda.is_current_stream_capturing()):
                eng.finish_all()
            return out

        def _drain_model_boundary():
            eng = _get_eng()
            if eng is None or (eng.use_cuda and torch.cuda.is_current_stream_capturing()):
                return
            if eng.has_pending():
                eng.finish_all()
            opt_i = eng._opt_ref()
            if opt_i is not None and getattr(opt_i, "use_zero1_adam", False) and getattr(opt_i, "zero1_adam", None) is not None:
                opt_i.zero1_adam.wait_all_gather()
            if eng._deferred_a6_refresh is not None:
                eng._flush_deferred_a6_refresh()

        orig_train = model.train

        def _wrapped_train(*args, **kwargs):
            mode = args[0] if args else kwargs.get("mode", True)
            if not mode:
                _drain_model_boundary()
            return orig_train(*args, **kwargs)

        orig_eval = model.eval

        def _wrapped_eval(*args, **kwargs):
            _drain_model_boundary()
            return orig_eval(*args, **kwargs)

        orig_state_dict = model.state_dict

        def _wrapped_state_dict(*args, **kwargs):
            _drain_model_boundary()
            return orig_state_dict(*args, **kwargs)

        model.hidden = _wrapped_hidden
        model.train = _wrapped_train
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
        """When `step_has_sync_barrier=True` (or `OTINK_A9_HEAD_FIRST=1`), launches `head_act_pad` BF16
        `AllGather` + `_unpack_stream` `DualSurface` fold as soon as Muon `ReduceScatter` frees `WORLD`
        (overlapping with `sq_muon` `all_reduce` on `pg_ctrl` + `b0` `PolarExpress` before `clock.stop()`).
        When unsynchronized (`not step_has_sync_barrier`), returns `False` so `run_post_rs_phase` places
        `head_act_pad` `AllGather` + fold **LAST** (`Head-Last` EDF), keeping `lm_head` off Layer-0's path!
        """
        if self.enable_async_overlap and not self._async_resources_ready:
            self._ensure_async_resources()
        async_ag = bool(self.use_cuda and self.enable_async_overlap and (not is_gloo))
        if not async_ag or prebuilt_head_bf16_sh is None or (not self._use_head_first_schedule()):
            return False
        if self.has_pending():
            self.finish_all()
        self.last_hook_trace.clear()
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
        if not head_prelaunched:
            if self.has_pending():
                self.finish_all()
            self.last_hook_trace.clear()

        if self.enable_async_overlap and not self._async_resources_ready:
            self._ensure_async_resources()

        opt = self.opt
        pg = self.ag_pg
        async_ag = bool(self.use_cuda and self.enable_async_overlap and (not is_gloo))
        use_attn_first = self._use_attn_first_schedule()
        use_head_first = self._use_head_first_schedule()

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

            def _exec_head():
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

            def _exec_b0(split_l0: bool):
                if self.b0_keys and self.bucket0.n_mats > 0:
                    key0 = self.b0_keys[0]
                    newP0_sh = self._run_muon_group_step(
                        opt, key0, muon_fn_col, muon_fn_row,
                        clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_scale_t,
                    )
                    if split_l0 and self._has_split_b0 and self._use_split_b0_ag and use_dist:
                        k_sp = self._b0_k_split
                        sh_l0 = newP0_sh[:k_sp]
                        sh_rest = newP0_sh[k_sp:]
                        ag_srcs.append(newP0_sh)
                        ag_srcs.append(sh_l0)
                        ag_srcs.append(sh_rest)
                        b0_l0_ag_work = dist.all_gather_into_tensor(
                            self._b0_split_l0_dst, sh_l0, group=pg, async_op=True
                        )
                        ag_works.append(b0_l0_ag_work)
                        with torch.cuda.stream(self._unpack_stream):
                            b0_l0_ag_work.wait()
                            self.bucket0_l0.launch(True)
                            self._ev_b0_l0_ready.record(self._unpack_stream)
                            self._pending_b0_l0 = True
                        b0_rest_ag_work = dist.all_gather_into_tensor(
                            self._b0_split_rest_dst, sh_rest, group=pg, async_op=True
                        )
                        ag_works.append(b0_rest_ag_work)
                        with torch.cuda.stream(self._unpack_stream):
                            b0_rest_ag_work.wait()
                            self.bucket0_rest.launch(True)
                            self._ev_b0_rest_ready.record(self._unpack_stream)
                            self._pending_b0_rest = True
                            self._pending_b0 = False
                        self._b0_split_layout_active = True
                        self._b0_split_w_act_ver = int(opt.w_act_tot[key0]._version)
                    else:
                        self._b0_split_layout_active = False
                        b0_ag_work = None
                        if use_dist:
                            ag_srcs.append(newP0_sh)
                            b0_ag_work = dist.all_gather_into_tensor(
                                opt.w_act_tot[key0], newP0_sh, group=pg, async_op=True
                            )
                            ag_works.append(b0_ag_work)
                        else:
                            opt.w_act_tot[key0].copy_(newP0_sh)

                        with torch.cuda.stream(self._unpack_stream):
                            if b0_ag_work is not None:
                                b0_ag_work.wait()
                            else:
                                self._unpack_stream.wait_stream(main_stream)
                            if split_l0 and self._has_split_b0 and (not self._use_split_b0_ag):
                                self.bucket0_l0.launch(True)
                                self._ev_b0_l0_ready.record(self._unpack_stream)
                                self._pending_b0_l0 = True
                                self.bucket0_rest.launch(True)
                                self._ev_b0_rest_ready.record(self._unpack_stream)
                                self._pending_b0_rest = True
                                self._pending_b0 = False
                            else:
                                self.bucket0.launch(True)
                                self._ev_b0_ready.record(self._unpack_stream)
                                self._pending_b0 = True
                                self._pending_b0_l0 = False
                                self._pending_b0_rest = False
                else:
                    self._pending_b0 = False
                    self._pending_b0_l0 = False
                    self._pending_b0_rest = False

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

            if (not head_prelaunched) and use_head_first:
                _exec_head()

            if use_attn_first:
                # Large-shape unsynchronized regime (`>= 384 MiB`: `520M`, `1.2B`):
                # Attention-First (`b2 -> b1 -> b0_L0/b0_rest -> head`) hides `b2 + b1` under `b0` PE,
                # defers `b0_L0` (`3` matrices) wait right to Layer-0 `_MLP_POST_NORMED`/`_MLP_POST`,
                # and hides `b0_rest` (`94.4-95.8%` of `b0` unpack) behind Layer-0 MLP (`waited at blk1`)!
                self._active_attn_first = True
                _exec_b2()
                _exec_b1()
                _exec_b0(split_l0=True)
                if self._pending_b0_l0 or self._pending_b0:
                    self._arm_pre_mlp_hook()
            else:
                # Small-shape (`130M`, `300M`) OR per-step synchronized (`clock.stop()`) regime:
                # Largest-First (`b0 -> b1 -> b2`) hides `73%` `b0` + `20%` `b1` inside `opt.step()`
                # with 1 coalesced `b2` `AllGather` and zero MLP/blk1 hooks!
                self._active_attn_first = False
                _exec_b0(split_l0=False)
                _exec_b1()
                _exec_b2()

            if (not head_prelaunched) and (not use_head_first):
                # Earliest-Deadline-First (`Head-Last`): `opt.head_act` is untouched until all `L` forward
                # layers of `model.hidden()` complete (`60-1,200 ms` later)!
                _exec_head()

            # Retain source shards until all `_unpack_stream` events finish (100% safe under AVOID_RECORD_STREAMS=1)
            self._ag_srcs_keepalive = ag_srcs
            self._ag_works_keepalive = ag_works

            # Finalize Adam on `main_stream` concurrently while final AG + unpack/fold fly!
            if aux_ar_work is not None:
                aux_ar_work.wait()
            if zero1_adam_stepped:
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
                _bump_param_versions(opt.adam_params)
            self._mark_model_weights_dirty()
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

        def _sync_launch_head():
            nonlocal head_ag_work
            if use_dist:
                if is_gloo:
                    dist.all_gather(list(opt.head_act_pad.chunk(opt.world, dim=0)), head_bf16_sh, group=pg)
                else:
                    ag_srcs.append(head_bf16_sh)
                    head_ag_work = dist.all_gather_into_tensor(opt.head_act_pad, head_bf16_sh, group=pg, async_op=True)
            else:
                opt.head_act_pad[:opt.head_vocab].copy_(head_bf16_sh[:opt.head_vocab])

        if (not self.enable_async_overlap) or use_head_first:
            _sync_launch_head()

        if self.enable_async_overlap:
            # Exercise the exact schedule (`Largest-First` vs `Attention-First`), coalesced `w_act_b2_slab`,
            # split `bucket0_l0`/`bucket0_rest`, and `Head-Last` / `Head-First` state machine on Gloo / `TRITON_INTERPRET=1`!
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
                            dist.all_gather(
                                list(self.w_act_b2_slab.unbind(0)), self.b2_sh_slab, group=pg
                            )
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

            if use_attn_first:
                _sync_exec_b2()
                _sync_exec_single_keys(self.b1_keys)
                if self._has_split_b0 and self._use_split_b0_ag and use_dist:
                    key0 = self.b0_keys[0]
                    newP0_bf16_sh = self._run_muon_group_step(
                        opt, key0, muon_fn_col, muon_fn_row,
                        clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_scale_t,
                    )
                    k_sp = self._b0_k_split
                    sh_l0 = newP0_bf16_sh[:k_sp].contiguous()
                    sh_rest = newP0_bf16_sh[k_sp:].contiguous()
                    if is_gloo:
                        dist.all_gather(list(self._b0_split_l0_dst.chunk(opt.world, dim=0)), sh_l0, group=pg)
                        dist.all_gather(list(self._b0_split_rest_dst.chunk(opt.world, dim=0)), sh_rest, group=pg)
                    else:
                        ag_srcs.extend((newP0_bf16_sh, sh_l0, sh_rest))
                        muon_ag_works.append(
                            dist.all_gather_into_tensor(self._b0_split_l0_dst, sh_l0, group=pg, async_op=True)
                        )
                        muon_ag_works.append(
                            dist.all_gather_into_tensor(self._b0_split_rest_dst, sh_rest, group=pg, async_op=True)
                        )
                    self._b0_split_layout_active = True
                    self._b0_split_w_act_ver = int(opt.w_act_tot[key0]._version)
                else:
                    self._b0_split_layout_active = False
                    _sync_exec_single_keys(self.b0_keys)
            else:
                self._b0_split_layout_active = False
                _sync_exec_single_keys(self.b0_keys + self.b1_keys)
                _sync_exec_b2()

            if not use_head_first:
                _sync_launch_head()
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
        if zero1_adam_stepped:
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
        if self._b0_split_layout_active and self.b0_keys:
            self._b0_split_w_act_ver = int(opt.w_act_tot[self.b0_keys[0]]._version)

        if self.enable_async_overlap:
            use_triton = self._use_triton_kernels()
            if use_head_first:
                self.fold_head_surface_inplace()
            if use_attn_first:
                self.bucket2.launch(use_triton)
                self.bucket1.launch(use_triton)
                did_split_b0 = self._has_split_b0 and (self._b0_split_layout_active or (not self._use_split_b0_ag))
                if did_split_b0:
                    self.bucket0_l0.launch(use_triton)
                    self.bucket0_rest.launch(use_triton)
                else:
                    self.bucket0.launch(use_triton)
                if not use_head_first:
                    self.fold_head_surface_inplace()
                if not self.use_cuda:
                    self._active_attn_first = True
                    self._pending_b2 = (self.bucket2.n_mats > 0)
                    self._pending_b1 = (self.bucket1.n_mats > 0)
                    if did_split_b0:
                        self._pending_b0_l0 = True
                        self._pending_b0_rest = True
                        self._pending_b0 = False
                    else:
                        self._pending_b0 = (self.bucket0.n_mats > 0)
                        self._pending_b0_l0 = False
                        self._pending_b0_rest = False
                    self._pending_head = True
                    if self._pending_b0_l0 or self._pending_b0:
                        self._arm_pre_mlp_hook()
            else:
                self.bucket0.launch(use_triton)
                self.bucket1.launch(use_triton)
                self.bucket2.launch(use_triton)
                if not use_head_first:
                    self.fold_head_surface_inplace()
                if not self.use_cuda:
                    self._active_attn_first = False
                    self._pending_b0 = (self.bucket0.n_mats > 0)
                    self._pending_b0_l0 = False
                    self._pending_b0_rest = False
                    self._pending_b1 = (self.bucket1.n_mats > 0)
                    self._pending_b2 = (self.bucket2.n_mats > 0)
                    self._pending_head = True
        else:
            if opt.head_surface_rows is not None:
                LEX.fold_surface_rows_(opt.head_act, opt.head_surface_rows)
            if opt._param_copy_dsts:
                torch._foreach_copy_(opt._param_copy_dsts, opt._param_copy_srcs)
            _bump_param_versions(opt.muon_params)
            _bump_param_versions([opt.head_act, opt.head])

        if opt.head_surface_rows is None:
            opt.head.copy_(opt.head_act[:opt.head_vocab])
        elif opt.world == 1:
            opt.head.copy_(opt.head_sh[:opt.head_vocab])
        if not zero1_adam_stepped:
            _bump_param_versions(opt.adam_params)
        self._mark_model_weights_dirty()


@torch.no_grad()
def verify_sr27_cuda(device: torch.device) -> dict:
    """Self-contained bit-exact unit verification for SM90 multi-tile unpack & active-quad `DualSurface` fold."""
    gen = torch.Generator(device="cpu").manual_seed(20261205)
    run_triton = _HAS_TRITON and (device.type == "cuda" or os.environ.get("TRITON_INTERPRET", "0") == "1")

    def _run_unpack_case(
        specs,
        dst_dtype,
        aligned_64: bool,
        any_trans: bool,
        bm: int = BLOCK_UNPACK_M,
        bn: int = BLOCK_UNPACK_N,
    ) -> float:
        srcs = [
            torch.randn((r, c), generator=gen, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
            for r, c, _ in specs
        ]
        dsts = [
            torch.empty((c, r) if tr else (r, c), device=device, dtype=dst_dtype)
            for r, c, tr in specs
        ]
        refs = [
            (s.T.contiguous() if tr else s.clone()).to(dtype=dst_dtype)
            for s, (_, _, tr) in zip(srcs, specs)
        ]
        eff_aligned = aligned_64 and all(
            (r % bm == 0) and (c % bn == 0) and (int(s.data_ptr()) % 16 == 0) and (int(d.data_ptr()) % 16 == 0)
            for (r, c, _), s, d in zip(specs, srcs, dsts)
        )
        if run_triton:
            cum = [0]
            meta = []
            for r, c, tr in specs:
                tr_n = (r + bm - 1) // bm
                tc_n = (c + bn - 1) // bn
                cum.append(cum[-1] + tr_n * tc_n)
                meta.extend([r, c, tc_n, 1 if tr else 0, 1 if dst_dtype == torch.bfloat16 else 0])
            total_tiles = cum[-1]
            n_mats = len(specs)
            log2_steps = max(1, (n_mats - 1).bit_length()) if n_mats > 1 else 1
            src_ptrs = torch.tensor([int(t.data_ptr()) for t in srcs], dtype=torch.int64, device=device)
            dst_ptrs = torch.tensor([int(t.data_ptr()) for t in dsts], dtype=torch.int64, device=device)
            cum_t = torch.tensor(cum, dtype=torch.int32, device=device)
            meta_t = torch.tensor(meta, dtype=torch.int32, device=device)
            tpc = 4
            grid = ((total_tiles + tpc - 1) // tpc,)
            _bucket_unpack_multitile_kernel[grid](
                src_ptrs,
                dst_ptrs,
                cum_t,
                meta_t,
                total_tiles,
                N_MATS=n_mats,
                LOG2_STEPS=log2_steps,
                SRC_BF16=True,
                ALL_DST_FP32=(dst_dtype == torch.float32),
                BLOCK_M=bm,
                BLOCK_N=bn,
                TILES_PER_CTA=tpc,
                ALL_ALIGNED_64=eff_aligned,
                ANY_TRANS=any_trans,
                num_warps=4 if (eff_aligned or (bm * bn <= 1024)) else 8,
            )
        else:
            torch._foreach_copy_(dsts, [s.T if tr else s for s, (_, _, tr) in zip(srcs, specs)])
        return max(float((d.float() - r.float()).abs().max().item()) for d, r in zip(dsts, refs))

    d_unaligned = _run_unpack_case([(64, 64, False), (50, 70, True), (128, 96, True), (33, 65, False)], torch.bfloat16, False, True)
    d_1d_f32 = _run_unpack_case([(128, 128, False), (64, 192, False), (128, 64, False)], torch.float32, True, False)
    d_2d_f32 = _run_unpack_case([(128, 192, True), (128, 192, False), (64, 128, True)], torch.float32, True, True)
    d_tail16_f32 = _run_unpack_case([(16, 128, True), (16, 192, False), (32, 128, True)], torch.float32, True, True, bm=16, bn=64)
    d_tail16_pred = _run_unpack_case([(12, 128, True), (8, 128, False), (16, 64, True)], torch.float32, False, True, bm=16, bn=64)
    unpack_diff = max(d_unaligned, d_1d_f32, d_2d_f32, d_tail16_f32, d_tail16_pred)
    if unpack_diff != 0.0:
        raise AssertionError(f"verify_sr27_cuda unpack diff {unpack_diff} != 0.0")

    fold_diff = 0.0
    for D in (128, 512):
        V = 512
        base_idx = torch.arange(V, dtype=torch.long)
        owners = (base_idx // 4) * 4
        surf = torch.stack((owners, owners, owners), dim=1).to(device=device)
        quads = build_active_surface_quads(surf, V=V, device=device)
        w_ref = torch.randn((V, D), generator=gen, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
        w_cand = w_ref.clone()
        LEX.fold_surface_rows_(w_ref, surf)
        if run_triton and int(quads.shape[0]) > 0:
            s1, s2, s3 = D // 2, (3 * D) // 4, (7 * D) // 8
            block_d = min(128, max(16, triton.next_power_of_2(s2 - s1)))
            _fold_head_active_quads_kernel[(int(quads.shape[0]),)](
                w_cand,
                quads,
                D_STRIDE=D,
                S1=s1,
                S2=s2,
                S3=s3,
                BLOCK_D=block_d,
                num_warps=1,
            )
        else:
            LEX.fold_surface_rows_(w_cand, surf)
        fold_diff = max(fold_diff, float((w_cand.float() - w_ref.float()).abs().max().item()))
    if fold_diff != 0.0:
        raise AssertionError(f"verify_sr27_cuda fold diff {fold_diff} != 0.0")
    return {"unpack_max_diff": unpack_diff, "fold_max_diff": fold_diff, "active_quads": int(quads.shape[0])}

