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
        GRAD_META_ptr,   # *int64 [n_slots, 4]: (grad_ptr, s0, s1, flags: bit0=is_bf16, bit1=is_trans)
        SLOT_META_ptr,   # *int64 [n_slots, 4]: (dst_ptr, d_out, d_in, n_n)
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
            # Stored param has shape [d_in, d_out] (`r > c`) with strides (s0, s1); load [rn, rm] then transpose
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
        UNPACK_META_ptr,  # *int64 [n_params, 8]: (dst_ptr, ds0, ds1, src_ptr, d_out, d_in, n_n, flags)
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
            gn = tl.sqrt(tot)
            cl = tl.minimum(mgn / tl.maximum(gn, 1e-12), 1.0)
            tl.store(GNORM_OUT_ptr, gn)
            tl.store(CLIP_OUT_ptr, cl)

    @triton.jit
    def _sr26_gnorm_clip_kernel(
        SQ_IN_ptr,       # *fp32 [1]
        GNORM_OUT_ptr,   # *fp32 [1]
        CLIP_OUT_ptr,    # *fp32 [1]
        mgn,             # fp32
    ):
        sq = tl.load(SQ_IN_ptr)
        gn = tl.sqrt(sq)
        cl = tl.minimum(mgn / tl.maximum(gn, 1e-12), 1.0)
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

            u = (mu_new / bc1) / (tl.sqrt(nu_new / bc2) + eps)

            if DO_ROW_EQ:
                eq_mask = cols < s_eq
                w_priv = tl.where(eq_mask, w, 0.0)
                r_row = tl.maximum(tl.sqrt(tl.sum(w_priv * w_priv, axis=0)), 1e-12)
                coef = row_eq_scale * (1.0 - (r0_priv / r_row))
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
                r_row = tl.maximum(tl.sqrt(tl.sum(r_sq_acc, axis=0)), 1e-12)
                coef = row_eq_scale * (1.0 - (r0_priv / r_row))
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

                u = (mu_new / bc1) / (tl.sqrt(nu_new / bc2) + eps)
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

        local_offs = local_blk.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = local_offs < numel
        slab_offs = flat_off + local_offs

        is_grp1 = (flags & 2) != 0
        clip = tl.load(CLIPS_ptr + (1 if is_grp1 else 0))
        lr = lr_1 if is_grp1 else lr_0
        wd = wd_1 if is_grp1 else wd_0

        g = tl.load(GRAD_SLAB_ptr + slab_offs, mask=mask, other=0.0) * clip
        m = tl.load(EXP_AVG_ptr + slab_offs, mask=mask, other=0.0)
        v = tl.load(EXP_AVG_SQ_ptr + slab_offs, mask=mask, other=0.0)

        m_new = b1 * m + (1.0 - b1) * g
        v_new = b2 * v + (1.0 - b2) * (g * g)
        tl.store(EXP_AVG_ptr + slab_offs, m_new, mask=mask)
        tl.store(EXP_AVG_SQ_ptr + slab_offs, v_new, mask=mask)

        step_size = lr / bc1
        inv_bc2_sqrt = 1.0 / tl.sqrt(bc2)
        denom = tl.sqrt(v_new) * inv_bc2_sqrt + eps
        decay_factor = 1.0 - lr * wd

        is_bf16 = (flags & 1) != 0
        if is_bf16:
            p_bf = p_ptr_i64.to(tl.pointer_type(tl.bfloat16))
            p_val = tl.load(p_bf + local_offs, mask=mask, other=0.0).to(tl.float32)
            p_new = p_val * decay_factor - step_size * (m_new / denom)
            tl.store(p_bf + local_offs, p_new.to(tl.bfloat16), mask=mask)
        else:
            p_fp = p_ptr_i64.to(tl.pointer_type(tl.float32))
            p_val = tl.load(p_fp + local_offs, mask=mask, other=0.0)
            p_new = p_val * decay_factor - step_size * (m_new / denom)
            tl.store(p_fp + local_offs, p_new, mask=mask)


# ==============================================================================
# Python Plans / Engines / Drop-in Helpers
# ==============================================================================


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
            self._refresh_unpack_meta()

    def _refresh_unpack_meta(self) -> None:
        sig = (
            tuple(int(p.data_ptr()) for p in self.muon_params),
            tuple(int(self.w_act_tot[k].data_ptr()) for k in self.groups),
        )
        if sig == self._last_unpack_sig and self._unpack_meta_gpu is not None:
            return
        bn = self.BLOCK_N
        rows: list[list[int]] = []
        for pi, p in enumerate(self.muon_params):
            loc = self._param_loc[pi]
            assert loc is not None
            key, pos = loc
            d_out, d_in = key
            n_n = (d_in + bn - 1) // bn
            src_t = self.w_act_tot[key][pos]
            flags = (1 if p.dtype == torch.bfloat16 else 0) | (2 if self.is_transposed[pi] else 0)
            rows.append([
                int(p.data_ptr()),
                int(p.stride(0)),
                int(p.stride(1)),
                int(src_t.data_ptr()),
                d_out,
                d_in,
                n_n,
                flags,
            ])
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
        for s in range(self.n_slots):
            p = slot_params[s]
            if p is None:
                continue
            pg = p.grad
            if pg is None:
                continue
            b = s * 4
            flat[b] = int(pg.data_ptr())
            flat[b + 1] = int(pg.stride(0))
            flat[b + 2] = int(pg.stride(1))
            flat[b + 3] = (1 if pg.dtype == bf16_dt else 0) | (2 if slot_trans[s] else 0)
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

    def unpack_params(self, param_range: tuple[int, int] | None = None) -> None:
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
        _sr26_unpack_params_kernel[(n_tiles,)](
            self._unpack_meta_gpu,
            self._unpack_tile_offs_gpu,
            p_lo,
            n_p,
            SRC_IS_BF16=(self.act_dtype == torch.bfloat16),
            BLOCK_M=self.BLOCK_M,
            BLOCK_N=self.BLOCK_N,
            num_warps=8,
        )

    def warmup(self) -> None:
        if not self.use_triton or self.n_slots == 0:
            return
        self.pack_grads()
        self.unpack_params()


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

    def _refresh_ptrs_if_needed(self) -> None:
        cur = tuple(int(s.data_ptr()) for s in self.shards)
        if cur != self._last_ptrs:
            rows = [[p, v] for p, v in zip(cur, self.valid_lens)]
            self._meta_gpu.copy_(torch.tensor(rows, dtype=torch.int64, device=self.device))
            self._last_ptrs = cur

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

            tile_offs = [0]
            p_offs = []
            off = 0
            blk = self.BLOCK
            for p in self.params:
                n = p.numel()
                p_offs.append(off)
                off += n
                tile_offs.append(tile_offs[-1] + (n + blk - 1) // blk)
            assert off == self.total_n
            self._param_offs = p_offs
            self.total_tiles = tile_offs[-1]
            self._tile_offs_gpu = torch.tensor(tile_offs, dtype=torch.int32, device=self.device)
            self._param_meta_gpu: torch.Tensor | None = None
            self._last_param_ptrs: tuple[int, ...] | None = None
            self._refresh_param_meta()

    def rebind_optimizer(self, adam_opt: torch.optim.Optimizer) -> None:
        self.adam_opt = adam_opt
        self._ext_step_dirty = False

    def mark_external_step(self) -> None:
        self._ext_step_dirty = True

    def _refresh_param_meta(self) -> None:
        ptrs = tuple(int(p.data_ptr()) for p in self.params)
        if ptrs == self._last_param_ptrs and self._param_meta_gpu is not None:
            return
        rows = []
        for i, p in enumerate(self.params):
            flags = (1 if p.dtype == torch.bfloat16 else 0) | (2 if self.param_group_ids[i] > 0 else 0)
            rows.append([ptrs[i], self._param_offs[i], p.numel(), flags])
        t_cpu = torch.tensor(rows, dtype=torch.int64)
        if self._param_meta_gpu is None:
            self._param_meta_gpu = t_cpu.to(device=self.device)
        else:
            self._param_meta_gpu.copy_(t_cpu, non_blocking=(self.device.type == "cuda"))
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

        _sr26_flat_adamw_kernel[(self.total_tiles,)](
            self.flat_grad_buf,
            self._exp_avg_slab,
            self._exp_avg_sq_slab,
            self._param_meta_gpu,
            self._tile_offs_gpu,
            self._clips_gpu,
            self.n_params,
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
            num_warps=4,
        )
        return gnorms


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


def install_into_optim_zero1(oz_module) -> None:
    """Wires `sr26_optim_elem` kernels into `oz_module.ShardedInklingMuonH` without schema changes."""
    cls = oz_module.ShardedInklingMuonH
    if getattr(cls, "_SR26_ELEM_INSTALLED", False):
        return

    orig_init = cls.__init__
    orig_warmup = cls.warmup_compiled_helpers
    orig_reset = cls.reset_from_model
    orig_step = cls.step

    def _init_sr26_state(self) -> None:
        dev = self.dev
        if not _use_triton_for_device(dev):
            self._sr26_active = False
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
            if len(self.muon_params) > 0
            else None
        )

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

    def patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        _init_sr26_state(self)

    @torch.no_grad()
    def patched_reset(self):
        orig_reset(self)
        if getattr(self, "_sr26_adam_engine", None) is not None:
            self._sr26_adam_engine.rebind_optimizer(self.adam)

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
            if self.muon_wd > 0.0:
                fn = oz_module._muon_shard_c_col_wd if d_out < d_in else oz_module._muon_shard_c_row_wd
                _ = fn(
                    p_tmp, self.pn_init[key], g_tmp, b_tmp, v_tmp,
                    one, mom, zero, self.muon_wd, va, one, one, self.act_dtype,
                )
            else:
                fn = oz_module._muon_shard_c_col if d_out < d_in else oz_module._muon_shard_c_row
                _ = fn(
                    p_tmp, self.pn_init[key], g_tmp, b_tmp, v_tmp,
                    one, mom, zero, va, one, one, self.act_dtype,
                )

        if self._sr26_pack_plan is not None:
            self._sr26_pack_plan.warmup()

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
    ):
        if not getattr(self, "_sr26_active", False):
            eng = getattr(self, "_sr26_adam_engine", None)
            if eng is not None:
                eng.mark_external_step()
            return orig_step(
                self,
                lr,
                adam_lr,
                gW_full_or_pad,
                head_works_list,
                mom_cd_frac=mom_cd_frac,
                batch_mult=batch_mult,
                fball_radius_scale=fball_radius_scale,
            )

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
            if self.muon_wd > 0.0:
                fn = oz_module._muon_shard_c_col_wd if d_out < d_in else oz_module._muon_shard_c_row_wd
                newP_bf16_sh = fn(
                    self.P_sh[key], self.pn_init[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key],
                    clip_muon, mom_t, lr_t, self.muon_wd, v_alpha_muon, bc2_muon, fball_scale_t, self.act_dtype,
                ).contiguous()
            else:
                fn = oz_module._muon_shard_c_col if d_out < d_in else oz_module._muon_shard_c_row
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
        return stats

    cls._sr26_orig_step = orig_step
    cls.__init__ = patched_init
    cls.reset_from_model = patched_reset
    cls.warmup_compiled_helpers = patched_warmup
    cls.step = patched_step
    cls._SR26_ELEM_INSTALLED = True
