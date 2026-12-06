"""SM90 Gen-6 128-Bit Vectorized, Packed-`uint64` Lookup & `1`-Warp Quantum CSR DualSurface Vocabulary (`A7` Part 2: `lexical.py`).

Splits `embed.weight` and `lm_head.weight` into four disjoint channel slices (`d % 8 == 0`):
  - `[0 : D/2]`     : token-private representation (`50%`, octants `0..3`)
  - `[D/2 : 3D/4]`  : lowercase whitespace-trimmed canonical/stem owner (`25%`, octants `4..5`)
  - `[3D/4 : 7D/8]` : digit-masked 3-byte prefix owner (`12.5%`, octant `6`)
  - `[7D/8 : D]`    : digit-masked 3-byte suffix owner (`12.5%`, octant `7`)

Exact-Math SM90 Gen-6 Upgrades over Stock `v1_130m`, `G2b`, and Gen-3..Gen-5 (`0.0 ULP` bit-exact):
  1. Packed-`uint64` `r_pack64` (`r0 | (r1 << 16) | (r2 << 32)`) + Wide `BLOCK_D = 1024` FP32/BF16
     Multi-Row (`ROWS_PER_CTA = 8`, `MLP = 4`) Gather, Compose & Fold (`_lex_embed_fwd_kernel`,
     `_lex_compose_vocab_kernel`, `_lex_fold_inplace_kernel`, `_lex_gather_mtp{1,2}_kernel`):
     Replaces `3` unaligned `int32` `LDG.E` loads (`[V, 3]`, `384 KB`) with a single `LDG.E.64` load
     from `r_pack64` (`[V]`, `256 KB`, `-33%` L2 footprint), upgrades FP32 `D >= 1024` (`520M` & `1.2B`)
     to `(BLOCK_D = 1024, num_warps = 8)` (`-50%` CTAs & `IDS_ptr` loads, `0` `surface_rows` reads on
     `[0, 1024)` at `1.2B`, `-21.2%` SASS instructions, `32` regs, `0` spills, `100%` `LDG.E.128`/`STG.E.128`).
  2. Zero-Atomic (`0` `tl.atomic_add`, `0` `ATOMG`), 100% Bit-Deterministic 2-Pass L2 Boundary-Carry
     Sorted `embed` Backward (`_lex_sorted_scatter_bwd_kernel` + `_lex_sorted_bwd_boundary_kernel`):
     Eliminates all global FP32 atomics (`ATOMG`) and L2 ROP atomic contention on high-frequency tokens
     by writing interior runs directly via `STG.E.128` (`GROUP_N = 64`, hardware `MLP = 4` loop, `0` spills)
     and reducing group-straddling boundary carries deterministically left-to-right in L2 (`0.0 ULP`).
  3. Direct Step-Scoped `embed.weight.grad` Accumulation (`begin_step_embed_grad` /
     `finish_step_embed_grad`):
     Scatters microbatch token gradients straight into pre-zeroed FP32 `embed.weight.grad`
     (`_adam_flat_views[0]`), eliminating `n_micro` `[32768, D]` FP32 `torch.zeros` + PyTorch
     `AccumulateGrad` `fv.add_(dweight)` HBM roundtrips (`-256.6 MiB` measured peak HBM at `1.2B`)
     and deferring `scatter_surface_grad_` to a single pass per step.
  4. `1`-Warp Hopper Quantum (`BLOCK_D = 128`, `num_warps = 1`) + `EXACT_TILE` Zero-Mask + `ALIGN16`
     `128`-Bit Vectorized LPT Wave-0 + `MLP = 4` CSR `scatter_surface_grad_`
     (`_lex_csr_scatter_grad_unified_kernel`):
     Matches Hopper's exact `1`-warp `LDG.E.128` quantum (`32` threads x `16 B` = `128` FP32 cols),
     raising active warp-lane utilization from `50% -> 100.0%` across `col 1` (`prefix3`) & `col 2`
     (`suffix3`) (`>85%` of member rows), eliminating predicate masks (`EXACT_TILE = True`) on `130M`,
     `520M`, and `1.2B`, and parallelizing `2,000+`-member straggler buckets across `2x–4x` SMs at up
     to `32` concurrent `1`-warp CTAs/SM (`0` atomics, `0.0 ULP` deterministic bit-exact sum order).
  5. Single- & Multi-Offset `gather_mtp`:
     Eliminates `[32768, D]` FP32 `compose_vocab` (`268 MiB` at `1.2B`) during `TF-MTP-{2,3}` and fuses
     `MTP-3`'s `(e1_3, e2_3)` gather into a single kernel launch (`offset=(0, 1)`).
"""
from __future__ import annotations

import os
import re
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

_ALNUM_RE = re.compile(rb"[a-z0-9_]+")
_DIGIT_RE = re.compile(rb"[0-9]")

_FORCE_EAGER = os.environ.get("NANOTB_LEX_EAGER", "0") == "1"
_TRITON_CPU_TEST = os.environ.get("NANOTB_LEX_TRITON_CPU_TEST", "0") == "1"

_CSR_HEAVY_THRESH = 16
_CSR_LIGHT_BATCH = 8


def set_eager_mode(enabled: bool) -> None:
    """Toggle exact-math PyTorch eager fallback in-process (e.g. for 4-arm `ABBA` parity/speed validation)."""
    global _FORCE_EAGER, _DIRECT_EMBED_STATE
    _FORCE_EAGER = bool(enabled)
    if _FORCE_EAGER:
        _DIRECT_EMBED_STATE = None


def _can_use_triton(t: torch.Tensor) -> bool:
    if not _HAS_TRITON or _FORCE_EAGER:
        return False
    mode = os.environ.get("INK_A7_LEX_KERNEL")
    if mode is not None:
        tag = mode.strip().lower()
        if tag in ("0", "off", "eager", "false"):
            return False
        if tag not in ("", "1", "on", "auto", "triton", "true"):
            raise ValueError(f"Unknown INK_A7_LEX_KERNEL={mode!r}; expected auto|on|off|eager")
    return bool(t.is_cuda or _TRITON_CPU_TEST)


def _rows_per_cta(n_rows: int) -> int:
    """Adaptive multi-row CTA factor balancing wave amortization (`8x`) and small-M parallelism."""
    if n_rows >= 4096:
        return 8
    if n_rows >= 512:
        return 4
    return 1


def _row_tile_cfg(d: int, elem_bytes: int = 4, n_rows: int = 32768) -> tuple[int, int]:
    """Select `(BLOCK_D, num_warps)` for `16`-byte/thread (`LDG.E.128` / `STG.E.128`) row gather/compose."""
    if elem_bytes <= 2:
        if d >= 1024 and (d % 1024) == 0:
            return 1024, 4
        if d >= 512 and (d % 512) == 0:
            return 512, 2
        if d >= 256:
            return 256, 1
        if d >= 128:
            return 128, 1
        if d >= 64:
            return 64, 1
        return 32, 1
    if d >= 1024 and (d % 1024) == 0 and n_rows >= 2048:
        return 1024, 8
    if d >= 512 and (d % 512) == 0:
        return 512, 4
    if d >= 256:
        return 256, 2
    if d >= 128:
        return 128, 1
    if d >= 64:
        return 64, 1
    return 32, 1


def _half_row_tile_cfg(half_d: int, elem_bytes: int = 2, n_rows: int = 32768) -> tuple[int, int]:
    """Select `(BLOCK_D, num_warps)` for `[d/2, d)` (`half_d = d // 2`) `128`-bit vectorized in-place fold."""
    return _row_tile_cfg(half_d, elem_bytes, n_rows)


def _bwd_tile_cfg(d: int) -> tuple[int, int]:
    """Select `(BLOCK_D, num_warps)` for `4`-elem/thread (`STG.E.128`, `0`-atomic) sorted `embed` backward."""
    if d >= 1024 and (d % 1024) == 0:
        return 1024, 8
    if d >= 512 and (d % 512) == 0:
        return 512, 4
    if d >= 256:
        return 256, 2
    if d >= 128:
        return 128, 2
    if d >= 64:
        return 64, 2
    return 32, 1


if _HAS_TRITON:

    @triton.jit
    def _lex_resolve_src_row(
        tid,
        R_ptr,
        offs_d,
        lo,
        hi,
        s1,
        s2,
        s3,
        HAS_ROWS: tl.constexpr,
        USE_PACK64: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        if (not HAS_ROWS) or (hi <= s1):
            res = tid + tl.zeros([BLOCK_D], dtype=tl.int32)
        elif USE_PACK64:
            pk = tl.load(R_ptr + tid)
            r0 = (pk & 0xFFFF).to(tl.int32)
            if (lo >= s1) and (hi <= s2):
                res = r0 + tl.zeros([BLOCK_D], dtype=tl.int32)
            else:
                r1 = ((pk >> 16) & 0xFFFF).to(tl.int32)
                r2 = ((pk >> 32) & 0xFFFF).to(tl.int32)
                if lo >= s2:
                    res = tl.where(offs_d < s3, r1, r2)
                else:
                    res = tl.where(
                        offs_d < s1,
                        tid,
                        tl.where(offs_d < s2, r0, tl.where(offs_d < s3, r1, r2)),
                    )
        else:
            if (lo >= s1) and (hi <= s2):
                r0 = tl.load(R_ptr + tid * 3 + 0)
                res = r0 + tl.zeros([BLOCK_D], dtype=tl.int32)
            elif lo >= s2:
                r1 = tl.load(R_ptr + tid * 3 + 1)
                r2 = tl.load(R_ptr + tid * 3 + 2)
                res = tl.where(offs_d < s3, r1, r2)
            else:
                r0 = tl.load(R_ptr + tid * 3 + 0)
                r1 = tl.load(R_ptr + tid * 3 + 1)
                r2 = tl.load(R_ptr + tid * 3 + 2)
                res = tl.where(
                    offs_d < s1,
                    tid,
                    tl.where(offs_d < s2, r0, tl.where(offs_d < s3, r1, r2)),
                )
        return res

    @triton.jit
    def _lex_resolve_fold_src(
        v,
        R_ptr,
        offs_d,
        lo,
        hi,
        s2,
        s3,
        USE_PACK64: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        if USE_PACK64:
            pk = tl.load(R_ptr + v)
            r0 = (pk & 0xFFFF).to(tl.int32)
            if hi <= s2:
                res = r0 + tl.zeros([BLOCK_D], dtype=tl.int32)
            else:
                r1 = ((pk >> 16) & 0xFFFF).to(tl.int32)
                r2 = ((pk >> 32) & 0xFFFF).to(tl.int32)
                if lo >= s2:
                    res = tl.where(offs_d < s3, r1, r2)
                else:
                    res = tl.where(offs_d < s2, r0, tl.where(offs_d < s3, r1, r2))
        else:
            if hi <= s2:
                r0 = tl.load(R_ptr + v * 3 + 0)
                res = r0 + tl.zeros([BLOCK_D], dtype=tl.int32)
            elif lo >= s2:
                r1 = tl.load(R_ptr + v * 3 + 1)
                r2 = tl.load(R_ptr + v * 3 + 2)
                res = tl.where(offs_d < s3, r1, r2)
            else:
                r0 = tl.load(R_ptr + v * 3 + 0)
                r1 = tl.load(R_ptr + v * 3 + 1)
                r2 = tl.load(R_ptr + v * 3 + 2)
                res = tl.where(offs_d < s2, r0, tl.where(offs_d < s3, r1, r2))
        return res

    @triton.jit
    def _lex_embed_fwd_kernel(
        IDS_ptr,
        W_ptr,
        R_ptr,
        OUT_ptr,
        PACK_ptr,
        n_rows,
        d,
        s1,
        s2,
        s3,
        stride_wd,
        stride_od,
        USE_PACK64: tl.constexpr,
        PACK_MODE: tl.constexpr,  # 0: none, 1: int32 (tid<<16)|row, 2: int64 (tid<<32)|row
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        base_row = tl.program_id(0) * ROWS_PER_CTA
        pid_d = tl.program_id(1)
        lo = pid_d * BLOCK_D
        hi = lo + BLOCK_D
        offs_d = lo + tl.arange(0, BLOCK_D)
        mask_d = offs_d < d

        if PACK_MODE == 1:
            if pid_d == 0:
                offs_r = base_row + tl.arange(0, ROWS_PER_CTA)
                mask_r = offs_r < n_rows
                tids_r = tl.load(IDS_ptr + offs_r, mask=mask_r, other=0).to(tl.int32)
                tl.store(PACK_ptr + offs_r, (tids_r << 16) | offs_r.to(tl.int32), mask=mask_r)
        elif PACK_MODE == 2:
            if pid_d == 0:
                offs_r = base_row + tl.arange(0, ROWS_PER_CTA)
                mask_r = offs_r < n_rows
                tids_r = tl.load(IDS_ptr + offs_r, mask=mask_r, other=0).to(tl.int64)
                pk64 = (tids_r << 32) | (offs_r.to(tl.int64) & 0xFFFFFFFF)
                tl.store(PACK_ptr + offs_r, pk64, mask=mask_r)

        st_wd = stride_wd.to(tl.int64)
        st_od = stride_od.to(tl.int64)
        if (ROWS_PER_CTA >= 4) and ((base_row + ROWS_PER_CTA) <= n_rows):
            b0 = 0
            while b0 < ROWS_PER_CTA:
                r_base = base_row + b0
                t0 = tl.load(IDS_ptr + r_base + 0).to(tl.int32)
                t1 = tl.load(IDS_ptr + r_base + 1).to(tl.int32)
                t2 = tl.load(IDS_ptr + r_base + 2).to(tl.int32)
                t3 = tl.load(IDS_ptr + r_base + 3).to(tl.int32)
                sr0 = _lex_resolve_src_row(t0, R_ptr, offs_d, lo, hi, s1, s2, s3, True, USE_PACK64, BLOCK_D)
                sr1 = _lex_resolve_src_row(t1, R_ptr, offs_d, lo, hi, s1, s2, s3, True, USE_PACK64, BLOCK_D)
                sr2 = _lex_resolve_src_row(t2, R_ptr, offs_d, lo, hi, s1, s2, s3, True, USE_PACK64, BLOCK_D)
                sr3 = _lex_resolve_src_row(t3, R_ptr, offs_d, lo, hi, s1, s2, s3, True, USE_PACK64, BLOCK_D)
                v0 = tl.load(W_ptr + sr0.to(tl.int64) * st_wd + offs_d, mask=mask_d, other=0.0)
                v1 = tl.load(W_ptr + sr1.to(tl.int64) * st_wd + offs_d, mask=mask_d, other=0.0)
                v2 = tl.load(W_ptr + sr2.to(tl.int64) * st_wd + offs_d, mask=mask_d, other=0.0)
                v3 = tl.load(W_ptr + sr3.to(tl.int64) * st_wd + offs_d, mask=mask_d, other=0.0)
                o_base = r_base.to(tl.int64) * st_od + offs_d
                tl.store(OUT_ptr + o_base, v0, mask=mask_d)
                tl.store(OUT_ptr + o_base + st_od, v1, mask=mask_d)
                tl.store(OUT_ptr + o_base + 2 * st_od, v2, mask=mask_d)
                tl.store(OUT_ptr + o_base + 3 * st_od, v3, mask=mask_d)
                b0 += 4
        else:
            row = base_row
            r_end = tl.minimum(base_row + ROWS_PER_CTA, n_rows)
            while row < r_end:
                tid = tl.load(IDS_ptr + row).to(tl.int32)
                src_row = _lex_resolve_src_row(tid, R_ptr, offs_d, lo, hi, s1, s2, s3, True, USE_PACK64, BLOCK_D)
                vals = tl.load(W_ptr + src_row.to(tl.int64) * st_wd + offs_d, mask=mask_d, other=0.0)
                tl.store(OUT_ptr + row.to(tl.int64) * st_od + offs_d, vals, mask=mask_d)
                row += 1

    @triton.jit
    def _lex_gather_mtp1_kernel(
        TGT_ptr,
        POS_ptr,
        W_ptr,
        R_ptr,
        OUT_ptr,
        n_rows,
        pos_offset,
        d,
        s1,
        s2,
        s3,
        stride_wd,
        stride_od,
        HAS_ROWS: tl.constexpr,
        USE_PACK64: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        base_row = tl.program_id(0) * ROWS_PER_CTA
        pid_d = tl.program_id(1)
        lo = pid_d * BLOCK_D
        hi = lo + BLOCK_D
        offs_d = lo + tl.arange(0, BLOCK_D)
        mask_d = offs_d < d

        st_wd = stride_wd.to(tl.int64)
        st_od = stride_od.to(tl.int64)
        if (ROWS_PER_CTA >= 4) and ((base_row + ROWS_PER_CTA) <= n_rows):
            b0 = 0
            while b0 < ROWS_PER_CTA:
                r_base = base_row + b0
                p0 = tl.load(POS_ptr + r_base + 0) + pos_offset
                p1 = tl.load(POS_ptr + r_base + 1) + pos_offset
                p2 = tl.load(POS_ptr + r_base + 2) + pos_offset
                p3 = tl.load(POS_ptr + r_base + 3) + pos_offset
                t0 = tl.load(TGT_ptr + p0).to(tl.int32)
                t1 = tl.load(TGT_ptr + p1).to(tl.int32)
                t2 = tl.load(TGT_ptr + p2).to(tl.int32)
                t3 = tl.load(TGT_ptr + p3).to(tl.int32)
                sr0 = _lex_resolve_src_row(t0, R_ptr, offs_d, lo, hi, s1, s2, s3, HAS_ROWS, USE_PACK64, BLOCK_D)
                sr1 = _lex_resolve_src_row(t1, R_ptr, offs_d, lo, hi, s1, s2, s3, HAS_ROWS, USE_PACK64, BLOCK_D)
                sr2 = _lex_resolve_src_row(t2, R_ptr, offs_d, lo, hi, s1, s2, s3, HAS_ROWS, USE_PACK64, BLOCK_D)
                sr3 = _lex_resolve_src_row(t3, R_ptr, offs_d, lo, hi, s1, s2, s3, HAS_ROWS, USE_PACK64, BLOCK_D)
                v0 = tl.load(W_ptr + sr0.to(tl.int64) * st_wd + offs_d, mask=mask_d, other=0.0)
                v1 = tl.load(W_ptr + sr1.to(tl.int64) * st_wd + offs_d, mask=mask_d, other=0.0)
                v2 = tl.load(W_ptr + sr2.to(tl.int64) * st_wd + offs_d, mask=mask_d, other=0.0)
                v3 = tl.load(W_ptr + sr3.to(tl.int64) * st_wd + offs_d, mask=mask_d, other=0.0)
                o_base = r_base.to(tl.int64) * st_od + offs_d
                tl.store(OUT_ptr + o_base, v0, mask=mask_d)
                tl.store(OUT_ptr + o_base + st_od, v1, mask=mask_d)
                tl.store(OUT_ptr + o_base + 2 * st_od, v2, mask=mask_d)
                tl.store(OUT_ptr + o_base + 3 * st_od, v3, mask=mask_d)
                b0 += 4
        else:
            row = base_row
            r_end = tl.minimum(base_row + ROWS_PER_CTA, n_rows)
            while row < r_end:
                pos = tl.load(POS_ptr + row) + pos_offset
                tid = tl.load(TGT_ptr + pos).to(tl.int32)
                src_row = _lex_resolve_src_row(tid, R_ptr, offs_d, lo, hi, s1, s2, s3, HAS_ROWS, USE_PACK64, BLOCK_D)
                vals = tl.load(W_ptr + src_row.to(tl.int64) * st_wd + offs_d, mask=mask_d, other=0.0)
                tl.store(OUT_ptr + row.to(tl.int64) * st_od + offs_d, vals, mask=mask_d)
                row += 1

    @triton.jit
    def _lex_gather_mtp2_kernel(
        TGT_ptr,
        POS_ptr,
        W_ptr,
        R_ptr,
        OUT0_ptr,
        OUT1_ptr,
        n_rows,
        off0,
        off1,
        d,
        s1,
        s2,
        s3,
        stride_wd,
        stride_od,
        HAS_ROWS: tl.constexpr,
        USE_PACK64: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        base_row = tl.program_id(0) * ROWS_PER_CTA
        pid_d = tl.program_id(1)
        lo = pid_d * BLOCK_D
        hi = lo + BLOCK_D
        offs_d = lo + tl.arange(0, BLOCK_D)
        mask_d = offs_d < d

        st_wd = stride_wd.to(tl.int64)
        st_od = stride_od.to(tl.int64)
        if (ROWS_PER_CTA >= 2) and ((base_row + ROWS_PER_CTA) <= n_rows):
            b0 = 0
            while b0 < ROWS_PER_CTA:
                r_base = base_row + b0
                bp0 = tl.load(POS_ptr + r_base + 0)
                bp1 = tl.load(POS_ptr + r_base + 1)
                t00 = tl.load(TGT_ptr + bp0 + off0).to(tl.int32)
                t01 = tl.load(TGT_ptr + bp0 + off1).to(tl.int32)
                t10 = tl.load(TGT_ptr + bp1 + off0).to(tl.int32)
                t11 = tl.load(TGT_ptr + bp1 + off1).to(tl.int32)
                s00 = _lex_resolve_src_row(t00, R_ptr, offs_d, lo, hi, s1, s2, s3, HAS_ROWS, USE_PACK64, BLOCK_D)
                s01 = _lex_resolve_src_row(t01, R_ptr, offs_d, lo, hi, s1, s2, s3, HAS_ROWS, USE_PACK64, BLOCK_D)
                s10 = _lex_resolve_src_row(t10, R_ptr, offs_d, lo, hi, s1, s2, s3, HAS_ROWS, USE_PACK64, BLOCK_D)
                s11 = _lex_resolve_src_row(t11, R_ptr, offs_d, lo, hi, s1, s2, s3, HAS_ROWS, USE_PACK64, BLOCK_D)
                v00 = tl.load(W_ptr + s00.to(tl.int64) * st_wd + offs_d, mask=mask_d, other=0.0)
                v01 = tl.load(W_ptr + s01.to(tl.int64) * st_wd + offs_d, mask=mask_d, other=0.0)
                v10 = tl.load(W_ptr + s10.to(tl.int64) * st_wd + offs_d, mask=mask_d, other=0.0)
                v11 = tl.load(W_ptr + s11.to(tl.int64) * st_wd + offs_d, mask=mask_d, other=0.0)
                o0 = r_base.to(tl.int64) * st_od + offs_d
                o1 = o0 + st_od
                tl.store(OUT0_ptr + o0, v00, mask=mask_d)
                tl.store(OUT1_ptr + o0, v01, mask=mask_d)
                tl.store(OUT0_ptr + o1, v10, mask=mask_d)
                tl.store(OUT1_ptr + o1, v11, mask=mask_d)
                b0 += 2
        else:
            row = base_row
            r_end = tl.minimum(base_row + ROWS_PER_CTA, n_rows)
            while row < r_end:
                base_pos = tl.load(POS_ptr + row)
                tid0 = tl.load(TGT_ptr + base_pos + off0).to(tl.int32)
                tid1 = tl.load(TGT_ptr + base_pos + off1).to(tl.int32)
                src0 = _lex_resolve_src_row(tid0, R_ptr, offs_d, lo, hi, s1, s2, s3, HAS_ROWS, USE_PACK64, BLOCK_D)
                src1 = _lex_resolve_src_row(tid1, R_ptr, offs_d, lo, hi, s1, s2, s3, HAS_ROWS, USE_PACK64, BLOCK_D)
                v0 = tl.load(W_ptr + src0.to(tl.int64) * st_wd + offs_d, mask=mask_d, other=0.0)
                v1 = tl.load(W_ptr + src1.to(tl.int64) * st_wd + offs_d, mask=mask_d, other=0.0)
                out_off = row.to(tl.int64) * st_od + offs_d
                tl.store(OUT0_ptr + out_off, v0, mask=mask_d)
                tl.store(OUT1_ptr + out_off, v1, mask=mask_d)
                row += 1

    @triton.jit
    def _lex_compose_vocab_kernel(
        W_ptr,
        R_ptr,
        OUT_ptr,
        n_rows,
        d,
        s1,
        s2,
        s3,
        stride_wd,
        stride_od,
        USE_PACK64: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        base_row = tl.program_id(0) * ROWS_PER_CTA
        pid_d = tl.program_id(1)
        lo = pid_d * BLOCK_D
        hi = lo + BLOCK_D
        offs_d = lo + tl.arange(0, BLOCK_D)
        mask_d = offs_d < d

        st_wd = stride_wd.to(tl.int64)
        st_od = stride_od.to(tl.int64)
        if (ROWS_PER_CTA >= 4) and ((base_row + ROWS_PER_CTA) <= n_rows):
            b0 = 0
            while b0 < ROWS_PER_CTA:
                r0 = base_row + b0
                sr0 = _lex_resolve_src_row(r0 + 0, R_ptr, offs_d, lo, hi, s1, s2, s3, True, USE_PACK64, BLOCK_D)
                sr1 = _lex_resolve_src_row(r0 + 1, R_ptr, offs_d, lo, hi, s1, s2, s3, True, USE_PACK64, BLOCK_D)
                sr2 = _lex_resolve_src_row(r0 + 2, R_ptr, offs_d, lo, hi, s1, s2, s3, True, USE_PACK64, BLOCK_D)
                sr3 = _lex_resolve_src_row(r0 + 3, R_ptr, offs_d, lo, hi, s1, s2, s3, True, USE_PACK64, BLOCK_D)
                v0 = tl.load(W_ptr + sr0.to(tl.int64) * st_wd + offs_d, mask=mask_d, other=0.0)
                v1 = tl.load(W_ptr + sr1.to(tl.int64) * st_wd + offs_d, mask=mask_d, other=0.0)
                v2 = tl.load(W_ptr + sr2.to(tl.int64) * st_wd + offs_d, mask=mask_d, other=0.0)
                v3 = tl.load(W_ptr + sr3.to(tl.int64) * st_wd + offs_d, mask=mask_d, other=0.0)
                o_base = r0.to(tl.int64) * st_od + offs_d
                tl.store(OUT_ptr + o_base, v0, mask=mask_d)
                tl.store(OUT_ptr + o_base + st_od, v1, mask=mask_d)
                tl.store(OUT_ptr + o_base + 2 * st_od, v2, mask=mask_d)
                tl.store(OUT_ptr + o_base + 3 * st_od, v3, mask=mask_d)
                b0 += 4
        else:
            row = base_row
            r_end = tl.minimum(base_row + ROWS_PER_CTA, n_rows)
            while row < r_end:
                src_row = _lex_resolve_src_row(row, R_ptr, offs_d, lo, hi, s1, s2, s3, True, USE_PACK64, BLOCK_D)
                vals = tl.load(W_ptr + src_row.to(tl.int64) * st_wd + offs_d, mask=mask_d, other=0.0)
                tl.store(OUT_ptr + row.to(tl.int64) * st_od + offs_d, vals, mask=mask_d)
                row += 1

    @triton.jit
    def _lex_fold_inplace_kernel(
        W_ptr,
        R_ptr,
        NS_ROWS_ptr,
        m_ns,
        d,
        s1,
        s2,
        s3,
        stride_wd,
        USE_PACK64: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Multi-row `MLP = 4` `128`-bit vectorized in-place fold over `non_self_rows` across `[s1, d)`.

        Requires `rows` to be idempotent per channel (`rows[rows[v, c], c] == rows[v, c]`),
        which holds for every `surface_rows()` table. Storing strictly where `src_row != v`
        guarantees read columns (owners) and written columns (non-owners) are 100% disjoint.
        """
        base_idx = tl.program_id(0) * ROWS_PER_CTA
        pid_d = tl.program_id(1)
        lo = s1 + pid_d * BLOCK_D
        hi = lo + BLOCK_D
        offs_d = lo + tl.arange(0, BLOCK_D)
        mask_d = offs_d < d

        st_wd = stride_wd.to(tl.int64)
        if (ROWS_PER_CTA >= 4) and ((base_idx + ROWS_PER_CTA) <= m_ns):
            b0 = 0
            while b0 < ROWS_PER_CTA:
                i_base = base_idx + b0
                rw0 = tl.load(NS_ROWS_ptr + i_base + 0)
                rw1 = tl.load(NS_ROWS_ptr + i_base + 1)
                rw2 = tl.load(NS_ROWS_ptr + i_base + 2)
                rw3 = tl.load(NS_ROWS_ptr + i_base + 3)
                sr0 = _lex_resolve_fold_src(rw0, R_ptr, offs_d, lo, hi, s2, s3, USE_PACK64, BLOCK_D)
                sr1 = _lex_resolve_fold_src(rw1, R_ptr, offs_d, lo, hi, s2, s3, USE_PACK64, BLOCK_D)
                sr2 = _lex_resolve_fold_src(rw2, R_ptr, offs_d, lo, hi, s2, s3, USE_PACK64, BLOCK_D)
                sr3 = _lex_resolve_fold_src(rw3, R_ptr, offs_d, lo, hi, s2, s3, USE_PACK64, BLOCK_D)
                nw0 = mask_d & (sr0 != rw0)
                nw1 = mask_d & (sr1 != rw1)
                nw2 = mask_d & (sr2 != rw2)
                nw3 = mask_d & (sr3 != rw3)
                v0 = tl.load(W_ptr + sr0.to(tl.int64) * st_wd + offs_d, mask=nw0, other=0.0)
                v1 = tl.load(W_ptr + sr1.to(tl.int64) * st_wd + offs_d, mask=nw1, other=0.0)
                v2 = tl.load(W_ptr + sr2.to(tl.int64) * st_wd + offs_d, mask=nw2, other=0.0)
                v3 = tl.load(W_ptr + sr3.to(tl.int64) * st_wd + offs_d, mask=nw3, other=0.0)
                tl.store(W_ptr + rw0.to(tl.int64) * st_wd + offs_d, v0, mask=nw0)
                tl.store(W_ptr + rw1.to(tl.int64) * st_wd + offs_d, v1, mask=nw1)
                tl.store(W_ptr + rw2.to(tl.int64) * st_wd + offs_d, v2, mask=nw2)
                tl.store(W_ptr + rw3.to(tl.int64) * st_wd + offs_d, v3, mask=nw3)
                b0 += 4
        else:
            idx = base_idx
            i_end = tl.minimum(base_idx + ROWS_PER_CTA, m_ns)
            while idx < i_end:
                v = tl.load(NS_ROWS_ptr + idx)
                src_row = _lex_resolve_fold_src(v, R_ptr, offs_d, lo, hi, s2, s3, USE_PACK64, BLOCK_D)
                need_write = mask_d & (src_row != v)
                vals = tl.load(W_ptr + src_row.to(tl.int64) * st_wd + offs_d, mask=need_write, other=0.0)
                tl.store(W_ptr + v.to(tl.int64) * st_wd + offs_d, vals, mask=need_write)
                idx += 1

    @triton.jit
    def _lex_csr_scatter_grad_unified_kernel(
        GW_ptr,
        MEMBERS_ptr,
        WORK_ptr,
        total_work,
        n_heavy,
        stride_gwd,
        ALIGN16: tl.constexpr,
        EXACT_TILE: tl.constexpr,
        LIGHT_BATCH: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """`1`-Warp Hopper Quantum (`LDG.E.128`/`STG.E.128`) + `EXACT_TILE` LPT Wave-0 + `MLP = 4` CSR `P^T(gW)`."""
        pid = tl.program_id(0)
        if pid < n_heavy:
            w_start = pid
            w_end = pid + 1
        else:
            w_start = n_heavy + (pid - n_heavy) * LIGHT_BATCH
            w_end = tl.minimum(w_start + LIGHT_BATCH, total_work)

        offs = tl.arange(0, BLOCK_D)
        zeros = tl.zeros([BLOCK_D], dtype=GW_ptr.dtype.element_ty)
        st_gwd = (tl.multiple_of(stride_gwd, 16) if ALIGN16 else stride_gwd).to(tl.int64)

        wid = w_start
        while wid < w_end:
            owner = tl.load(WORK_ptr + wid * 4 + 0)
            start = tl.load(WORK_ptr + wid * 4 + 1)
            end = tl.load(WORK_ptr + wid * 4 + 2)
            lw = tl.load(WORK_ptr + wid * 4 + 3)
            d_lo = lw & 0xFFFF
            if ALIGN16:
                d_lo = tl.multiple_of(d_lo, 16)
            cols = d_lo + offs
            if ALIGN16:
                cols = tl.max_contiguous(tl.multiple_of(cols, 16), 16)
            acc = tl.zeros([BLOCK_D], dtype=tl.float32)

            if EXACT_TILE:
                idx = start
                while idx + 3 < end:
                    m0 = tl.load(MEMBERS_ptr + idx + 0)
                    m1 = tl.load(MEMBERS_ptr + idx + 1)
                    m2 = tl.load(MEMBERS_ptr + idx + 2)
                    m3 = tl.load(MEMBERS_ptr + idx + 3)
                    p0 = GW_ptr + m0.to(tl.int64) * st_gwd + cols
                    p1 = GW_ptr + m1.to(tl.int64) * st_gwd + cols
                    p2 = GW_ptr + m2.to(tl.int64) * st_gwd + cols
                    p3 = GW_ptr + m3.to(tl.int64) * st_gwd + cols
                    v0 = tl.load(p0).to(tl.float32)
                    v1 = tl.load(p1).to(tl.float32)
                    v2 = tl.load(p2).to(tl.float32)
                    v3 = tl.load(p3).to(tl.float32)
                    if m0 != owner:
                        tl.store(p0, zeros)
                    if m1 != owner:
                        tl.store(p1, zeros)
                    if m2 != owner:
                        tl.store(p2, zeros)
                    if m3 != owner:
                        tl.store(p3, zeros)
                    acc = (((acc + v0) + v1) + v2) + v3
                    idx += 4

                while idx < end:
                    m = tl.load(MEMBERS_ptr + idx)
                    row_ptr = GW_ptr + m.to(tl.int64) * st_gwd + cols
                    vals = tl.load(row_ptr).to(tl.float32)
                    if m != owner:
                        tl.store(row_ptr, zeros)
                    acc += vals
                    idx += 1

                tl.store(
                    GW_ptr + owner.to(tl.int64) * st_gwd + cols,
                    acc.to(GW_ptr.dtype.element_ty),
                )
            else:
                d_w = lw >> 16
                if ALIGN16:
                    d_w = tl.multiple_of(d_w, 16)
                mask = offs < d_w

                idx = start
                while idx + 3 < end:
                    m0 = tl.load(MEMBERS_ptr + idx + 0)
                    m1 = tl.load(MEMBERS_ptr + idx + 1)
                    m2 = tl.load(MEMBERS_ptr + idx + 2)
                    m3 = tl.load(MEMBERS_ptr + idx + 3)
                    p0 = GW_ptr + m0.to(tl.int64) * st_gwd + cols
                    p1 = GW_ptr + m1.to(tl.int64) * st_gwd + cols
                    p2 = GW_ptr + m2.to(tl.int64) * st_gwd + cols
                    p3 = GW_ptr + m3.to(tl.int64) * st_gwd + cols
                    v0 = tl.load(p0, mask=mask, other=0.0).to(tl.float32)
                    v1 = tl.load(p1, mask=mask, other=0.0).to(tl.float32)
                    v2 = tl.load(p2, mask=mask, other=0.0).to(tl.float32)
                    v3 = tl.load(p3, mask=mask, other=0.0).to(tl.float32)
                    if m0 != owner:
                        tl.store(p0, zeros, mask=mask)
                    if m1 != owner:
                        tl.store(p1, zeros, mask=mask)
                    if m2 != owner:
                        tl.store(p2, zeros, mask=mask)
                    if m3 != owner:
                        tl.store(p3, zeros, mask=mask)
                    acc = (((acc + v0) + v1) + v2) + v3
                    idx += 4

                while idx < end:
                    m = tl.load(MEMBERS_ptr + idx)
                    row_ptr = GW_ptr + m.to(tl.int64) * st_gwd + cols
                    vals = tl.load(row_ptr, mask=mask, other=0.0).to(tl.float32)
                    if m != owner:
                        tl.store(row_ptr, zeros, mask=mask)
                    acc += vals
                    idx += 1

                tl.store(
                    GW_ptr + owner.to(tl.int64) * st_gwd + cols,
                    acc.to(GW_ptr.dtype.element_ty),
                    mask=mask,
                )
            wid += 1

    @triton.jit
    def _lex_sorted_scatter_bwd_kernel(
        SORTED_ptr,
        DOUT_ptr,
        DW_ptr,
        HEAD_BUF_ptr,
        TAIL_BUF_ptr,
        TAIL_ID_ptr,
        n_tokens,
        d,
        stride_od,
        stride_wd,
        stride_bd,
        IS_PACK32: tl.constexpr,
        GROUP_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        USE_BOUNDARY: tl.constexpr = True,
        ACCUM_EXISTING: tl.constexpr = False,
    ):
        """Zero-atomic deterministic Pass-1 sorted-run FP32 `embed` backward (`MLP = 4` uniform + L2 boundary carry)."""
        pid_g = tl.program_id(0)
        pid_d = tl.program_id(1)
        base = pid_g * GROUP_N
        if base >= n_tokens:
            return

        rem = tl.minimum(GROUP_N, n_tokens - base)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < d
        st_od = stride_od.to(tl.int64)
        st_wd = stride_wd.to(tl.int64)
        st_bd = stride_bd.to(tl.int64)

        first_pk = tl.load(SORTED_ptr + base)
        last_pk = tl.load(SORTED_ptr + base + rem - 1)
        if IS_PACK32:
            first_tid = (first_pk >> 16).to(tl.int32)
            last_tid = (last_pk >> 16).to(tl.int32)
            prev_tid = (tl.load(SORTED_ptr + tl.maximum(base - 1, 0)) >> 16).to(tl.int32) if USE_BOUNDARY else first_tid
            next_tid = (tl.load(SORTED_ptr + tl.minimum(base + rem, n_tokens - 1)) >> 16).to(tl.int32) if USE_BOUNDARY else last_tid
        else:
            first_tid = (first_pk >> 32).to(tl.int32)
            last_tid = (last_pk >> 32).to(tl.int32)
            prev_tid = (tl.load(SORTED_ptr + tl.maximum(base - 1, 0)) >> 32).to(tl.int32) if USE_BOUNDARY else first_tid
            next_tid = (tl.load(SORTED_ptr + tl.minimum(base + rem, n_tokens - 1)) >> 32).to(tl.int32) if USE_BOUNDARY else last_tid

        shared_left = ((base > 0) & (prev_tid == first_tid)) if USE_BOUNDARY else False
        shared_right = (((base + rem) < n_tokens) & (next_tid == last_tid)) if USE_BOUNDARY else False

        if first_tid == last_tid:
            acc = tl.zeros([BLOCK_D], dtype=tl.float32)
            k = 0
            while k + 3 < rem:
                pk0 = tl.load(SORTED_ptr + base + k + 0)
                pk1 = tl.load(SORTED_ptr + base + k + 1)
                pk2 = tl.load(SORTED_ptr + base + k + 2)
                pk3 = tl.load(SORTED_ptr + base + k + 3)
                if IS_PACK32:
                    pos0 = (pk0 & 0xFFFF).to(tl.int64)
                    pos1 = (pk1 & 0xFFFF).to(tl.int64)
                    pos2 = (pk2 & 0xFFFF).to(tl.int64)
                    pos3 = (pk3 & 0xFFFF).to(tl.int64)
                else:
                    pos0 = (pk0 & 0xFFFFFFFF).to(tl.int64)
                    pos1 = (pk1 & 0xFFFFFFFF).to(tl.int64)
                    pos2 = (pk2 & 0xFFFFFFFF).to(tl.int64)
                    pos3 = (pk3 & 0xFFFFFFFF).to(tl.int64)
                v0 = tl.load(DOUT_ptr + pos0 * st_od + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                v1 = tl.load(DOUT_ptr + pos1 * st_od + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                v2 = tl.load(DOUT_ptr + pos2 * st_od + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                v3 = tl.load(DOUT_ptr + pos3 * st_od + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                acc = (((acc + v0) + v1) + v2) + v3
                k += 4
            while k < rem:
                pk = tl.load(SORTED_ptr + base + k)
                pos = (pk & 0xFFFF).to(tl.int64) if IS_PACK32 else (pk & 0xFFFFFFFF).to(tl.int64)
                acc += tl.load(DOUT_ptr + pos * st_od + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                k += 1

            if USE_BOUNDARY and shared_right:
                tl.store(TAIL_BUF_ptr + pid_g.to(tl.int64) * st_bd + offs_d, acc, mask=mask_d)
                if pid_d == 0:
                    tl.store(TAIL_ID_ptr + pid_g, tl.where(shared_left, -2, first_tid))
            elif USE_BOUNDARY and shared_left:
                tl.store(HEAD_BUF_ptr + pid_g.to(tl.int64) * st_bd + offs_d, acc, mask=mask_d)
                if pid_d == 0:
                    tl.store(TAIL_ID_ptr + pid_g, -1)
            else:
                if USE_BOUNDARY and pid_d == 0:
                    tl.store(TAIL_ID_ptr + pid_g, -1)
                dst_ptr = DW_ptr + first_tid.to(tl.int64) * st_wd + offs_d
                if ACCUM_EXISTING:
                    prev = tl.load(dst_ptr, mask=mask_d, other=0.0)
                    tl.store(dst_ptr, prev + acc, mask=mask_d)
                else:
                    tl.store(dst_ptr, acc, mask=mask_d)
        else:
            cur_tid = first_tid
            pos0 = (first_pk & 0xFFFF).to(tl.int64) if IS_PACK32 else (first_pk & 0xFFFFFFFF).to(tl.int64)
            acc = tl.load(DOUT_ptr + pos0 * st_od + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            k = 1
            while k < rem:
                pk = tl.load(SORTED_ptr + base + k)
                if IS_PACK32:
                    tid = (pk >> 16).to(tl.int32)
                    pos = (pk & 0xFFFF).to(tl.int64)
                else:
                    tid = (pk >> 32).to(tl.int32)
                    pos = (pk & 0xFFFFFFFF).to(tl.int64)
                vals = tl.load(DOUT_ptr + pos * st_od + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                if tid == cur_tid:
                    acc += vals
                else:
                    if USE_BOUNDARY and ((cur_tid == first_tid) & shared_left):
                        tl.store(HEAD_BUF_ptr + pid_g.to(tl.int64) * st_bd + offs_d, acc, mask=mask_d)
                    else:
                        dst_ptr = DW_ptr + cur_tid.to(tl.int64) * st_wd + offs_d
                        if ACCUM_EXISTING:
                            prev = tl.load(dst_ptr, mask=mask_d, other=0.0)
                            tl.store(dst_ptr, prev + acc, mask=mask_d)
                        else:
                            tl.store(dst_ptr, acc, mask=mask_d)
                    cur_tid = tid
                    acc = vals
                k += 1
            if USE_BOUNDARY and shared_right:
                tl.store(TAIL_BUF_ptr + pid_g.to(tl.int64) * st_bd + offs_d, acc, mask=mask_d)
                if pid_d == 0:
                    tl.store(TAIL_ID_ptr + pid_g, cur_tid)
            else:
                if USE_BOUNDARY and pid_d == 0:
                    tl.store(TAIL_ID_ptr + pid_g, -1)
                dst_ptr = DW_ptr + cur_tid.to(tl.int64) * st_wd + offs_d
                if ACCUM_EXISTING:
                    prev = tl.load(dst_ptr, mask=mask_d, other=0.0)
                    tl.store(dst_ptr, prev + acc, mask=mask_d)
                else:
                    tl.store(dst_ptr, acc, mask=mask_d)

    @triton.jit
    def _lex_sorted_bwd_boundary_kernel(
        HEAD_BUF_ptr,
        TAIL_BUF_ptr,
        TAIL_ID_ptr,
        DW_ptr,
        num_groups,
        d,
        stride_bd,
        stride_wd,
        BLOCK_D: tl.constexpr,
        ACCUM_EXISTING: tl.constexpr = False,
    ):
        """Zero-atomic deterministic Pass-2 left-to-right L2 reduction for group-straddling token runs."""
        pid_g = tl.program_id(0)
        tid = tl.load(TAIL_ID_ptr + pid_g)
        if tid < 0:
            return
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < d
        st_bd = stride_bd.to(tl.int64)
        st_wd = stride_wd.to(tl.int64)

        acc = tl.load(TAIL_BUF_ptr + pid_g.to(tl.int64) * st_bd + offs_d, mask=mask_d, other=0.0)
        q = pid_g + 1
        while (q + 1 < num_groups) & (tl.load(TAIL_ID_ptr + q) == -2):
            acc += tl.load(TAIL_BUF_ptr + q.to(tl.int64) * st_bd + offs_d, mask=mask_d, other=0.0)
            q += 1
        acc += tl.load(HEAD_BUF_ptr + q.to(tl.int64) * st_bd + offs_d, mask=mask_d, other=0.0)

        dst_ptr = DW_ptr + tid.to(tl.int64) * st_wd + offs_d
        if ACCUM_EXISTING:
            prev = tl.load(dst_ptr, mask=mask_d, other=0.0)
            tl.store(dst_ptr, prev + acc, mask=mask_d)
        else:
            tl.store(dst_ptr, acc, mask=mask_d)


class _ScatterPlan(NamedTuple):
    work_items: torch.Tensor  # [total_work, 4] int32 LPT-sorted: (owner, start, end, (d_w << 16) | d_lo)
    total_work: int
    n_heavy: int
    grid_ctas: int
    block_d: int
    num_warps: int
    plan_align16: bool
    exact_tile: bool


class _RowsMeta:
    """Cached CSR + packed-`uint64` + idempotence + `non_self_rows` metadata with storage keepalive (ABA-proof)."""

    __slots__ = (
        "r_i32",
        "r_pack64",
        "use_pack64",
        "r_kern_ptr",
        "is_idempotent",
        "non_self_rows",
        "all_members",
        "col_csr",
        "plan_by_d",
        "_storage_pin",
    )

    def __init__(
        self,
        r_i32: torch.Tensor,
        r_pack64: torch.Tensor | None,
        is_idempotent: bool,
        non_self_rows: torch.Tensor,
        all_members: torch.Tensor,
        col_csr: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...],
        storage_pin: object,
    ):
        self.r_i32 = r_i32
        self.r_pack64 = r_pack64
        self.use_pack64 = r_pack64 is not None
        self.r_kern_ptr = r_pack64 if r_pack64 is not None else r_i32
        self.is_idempotent = is_idempotent
        self.non_self_rows = non_self_rows
        self.all_members = all_members
        self.col_csr = col_csr
        self.plan_by_d: dict[int, _ScatterPlan] = {}
        self._storage_pin = storage_pin


_META_CACHE: dict[tuple[int, int, torch.device, int, int, int, int], _RowsMeta] = {}


def _get_rows_meta(rows: torch.Tensor) -> _RowsMeta:
    v = int(rows.shape[0])
    ver = -1 if rows.is_inference() else int(rows._version)
    key = (
        int(rows.data_ptr()),
        ver,
        rows.device,
        v,
        int(rows.stride(0)),
        int(rows.stride(1)),
        int(rows.element_size()),
    )
    cached = _META_CACHE.get(key)
    if cached is not None:
        return cached

    with torch.inference_mode(False), torch.no_grad():
        r_src = rows.detach().clone() if rows.is_inference() else rows.detach()
        r_i32 = r_src.to(dtype=torch.int32).contiguous()
        r_long = r_i32.to(dtype=torch.long)
        ar = torch.arange(v, device=rows.device, dtype=torch.int32)

        r0, r1, r2 = r_i32[:, 0], r_i32[:, 1], r_i32[:, 2]
        if v <= 65535:
            r_pack64 = (
                (r_long[:, 0] & 0xFFFF)
                | ((r_long[:, 1] & 0xFFFF) << 16)
                | ((r_long[:, 2] & 0xFFFF) << 32)
            ).contiguous()
        else:
            r_pack64 = None

        is_idemp = bool(
            torch.equal(r0.index_select(0, r_long[:, 0]), r0)
            and torch.equal(r1.index_select(0, r_long[:, 1]), r1)
            and torch.equal(r2.index_select(0, r_long[:, 2]), r2)
        )
        non_self = torch.nonzero((r0 != ar) | (r1 != ar) | (r2 != ar), as_tuple=False).squeeze(1)
        non_self_rows = non_self.to(dtype=torch.int32).contiguous()

        members_parts: list[torch.Tensor] = []
        col_csr_list: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        member_base = 0

        for col in range(3):
            rc = r_long[:, col]
            counts = torch.bincount(rc, minlength=v)
            multi_owners = torch.nonzero(counts > 1, as_tuple=False).squeeze(1)
            if multi_owners.numel() == 0:
                empty = torch.empty((0,), dtype=torch.int32, device=rows.device)
                col_csr_list.append((empty, empty, empty))
                continue

            in_multi = counts.index_select(0, rc) > 1
            active_members = torch.nonzero(in_multi, as_tuple=False).squeeze(1)
            active_owners = rc.index_select(0, active_members)
            order = torch.argsort(active_owners, stable=True)
            sorted_members = active_members.index_select(0, order).to(dtype=torch.int32).contiguous()

            owner_cnts = counts.index_select(0, multi_owners).to(dtype=torch.int32)
            ends = torch.cumsum(owner_cnts, dim=0, dtype=torch.int32) + member_base
            starts = ends - owner_cnts
            owners_i32 = multi_owners.to(dtype=torch.int32).contiguous()

            members_parts.append(sorted_members)
            col_csr_list.append((owners_i32, starts.contiguous(), ends.contiguous()))
            member_base += int(sorted_members.numel())

        if members_parts:
            all_members = torch.cat(members_parts, dim=0).contiguous()
        else:
            all_members = torch.empty((0,), dtype=torch.int32, device=rows.device)

        meta = _RowsMeta(
            r_i32=r_i32,
            r_pack64=r_pack64,
            is_idempotent=is_idemp,
            non_self_rows=non_self_rows,
            all_members=all_members,
            col_csr=tuple(col_csr_list),
            storage_pin=rows.untyped_storage(),
        )
        while len(_META_CACHE) >= 8:
            _META_CACHE.pop(next(iter(_META_CACHE)))
        _META_CACHE[key] = meta
        return meta


def _get_scatter_plan(meta: _RowsMeta, d: int) -> _ScatterPlan:
    plan = meta.plan_by_d.get(d)
    if plan is not None:
        return plan

    with torch.inference_mode(False), torch.no_grad():
        s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
        chan_bounds = ((0, s1, s2), (1, s2, s3), (2, s3, d))
        max_tile = 128
        work_chunks: list[torch.Tensor] = []
        max_w_seen = 0
        min_w_seen = 1 << 30
        all_align16 = True
        dev = meta.r_i32.device

        for col, lo, hi in chan_bounds:
            owners, starts, ends = meta.col_csr[col]
            if owners.numel() == 0:
                continue
            for tile_lo in range(lo, hi, max_tile):
                tile_w = min(max_tile, hi - tile_lo)
                max_w_seen = max(max_w_seen, tile_w)
                min_w_seen = min(min_w_seen, tile_w)
                if (tile_lo % 16) != 0 or (tile_w % 16) != 0:
                    all_align16 = False
                lw_val = (int(tile_w) << 16) | int(tile_lo)
                lw_col = torch.full_like(owners, lw_val, dtype=torch.int32)
                chunk = torch.stack((owners, starts, ends, lw_col), dim=1)
                work_chunks.append(chunk)

        if work_chunks:
            raw_items = torch.cat(work_chunks, dim=0)
            lens = raw_items[:, 2] - raw_items[:, 1]
            lpt_order = torch.argsort(lens, descending=True, stable=True)
            work_items = raw_items.index_select(0, lpt_order).contiguous()
            lens_sorted = lens.index_select(0, lpt_order)
            total_work = int(work_items.shape[0])
            n_heavy = int((lens_sorted > _CSR_HEAVY_THRESH).sum().item())
            n_light = total_work - n_heavy
            grid_ctas = n_heavy + (n_light + _CSR_LIGHT_BATCH - 1) // _CSR_LIGHT_BATCH
        else:
            work_items = torch.empty((0, 4), dtype=torch.int32, device=dev)
            total_work = 0
            n_heavy = 0
            grid_ctas = 0

        if max_w_seen <= 64:
            block_d, num_warps = 64, 1
        else:
            block_d, num_warps = 128, 1

        exact_tile = bool(total_work > 0 and min_w_seen == block_d and max_w_seen == block_d)
        plan_align16 = bool(total_work > 0 and all_align16)

        plan = _ScatterPlan(
            work_items=work_items,
            total_work=total_work,
            n_heavy=n_heavy,
            grid_ctas=grid_ctas,
            block_d=block_d,
            num_warps=num_warps,
            plan_align16=plan_align16,
            exact_tile=exact_tile,
        )
        meta.plan_by_d[d] = plan
        return plan


def surface_rows(pieces, canonical, specials=()) -> torch.Tensor:
    """Build `[V, 3]` int64 lookup rows `(lemma_id, prefix3_id, suffix3_id)` from `pieces`."""
    v = len(pieces)
    out = np.repeat(np.arange(v, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{}, {}, {}]
    special = set(int(s) for s in specials)
    n_can = len(canonical) if canonical is not None else 0
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c_idx = int(canonical[i]) if (canonical is not None and i < n_can) else i
        c = pieces[c_idx] if 0 <= c_idx < v else raw
        norm = c.strip(b" ").lower()
        if norm and _ALNUM_RE.fullmatch(norm):
            numerical = _DIGIT_RE.sub(b"#", norm)
            keys = ((0, norm), (1, numerical[:3]), (2, numerical[-3:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d_map) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d_map.setdefault(k, i)
    return torch.from_numpy(out)


def embed_eager(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Reference 4-channel surface embedding `[..., D]`."""
    d = weight.shape[1]
    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    r = rows.to(device=weight.device)
    flat_ids = ids.reshape(-1)
    priv = weight[:, :s1].index_select(0, flat_ids).view(*ids.shape, s1)
    idx = r.index_select(0, flat_ids)
    lem = weight[:, s1:s2].index_select(0, idx[:, 0]).view(*ids.shape, s2 - s1)
    pre = weight[:, s2:s3].index_select(0, idx[:, 1]).view(*ids.shape, s3 - s2)
    suf = weight[:, s3:].index_select(0, idx[:, 2]).view(*ids.shape, d - s3)
    return torch.cat((priv, lem, pre, suf), dim=-1)


def compose_vocab_eager(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Reference `[V, D]` composed vocabulary matrix `P(weight)`."""
    d = weight.shape[1]
    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    r = rows.to(device=weight.device)
    return torch.cat(
        (
            weight[:, :s1],
            weight[:, s1:s2].index_select(0, r[:, 0]),
            weight[:, s2:s3].index_select(0, r[:, 1]),
            weight[:, s3:].index_select(0, r[:, 2]),
        ),
        dim=-1,
    )


def gather_mtp_eager(
    targets: torch.Tensor,
    positions: torch.Tensor,
    offset,
    weight: torch.Tensor,
    rows: torch.Tensor | None,
):
    """Reference detached MTP gather for single int `offset` or tuple of `offset`s."""
    w_det = weight.detach()
    tgt_flat = targets.reshape(-1)
    pos_flat = positions.reshape(-1)
    has_rows = rows is not None and rows.numel() > 0

    def _one(off: int) -> torch.Tensor:
        if pos_flat.numel() == 0:
            return torch.empty((0, w_det.shape[1]), dtype=w_det.dtype, device=w_det.device)
        tids = tgt_flat.index_select(0, pos_flat + int(off))
        if has_rows:
            return embed_eager(tids, w_det, rows)
        return F.embedding(tids, w_det)

    if isinstance(offset, (tuple, list)):
        return tuple(_one(int(o)) for o in offset)
    return _one(int(offset))


@torch.no_grad()
def scatter_surface_grad_eager_(
    gW: torch.Tensor, rows: torch.Tensor, tmp: torch.Tensor | None = None
) -> torch.Tensor:
    """Reference in-place adjoint `P^T(gW)` on `[V, D]` gradient buffer."""
    d = gW.shape[1]
    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    r = rows.to(device=gW.device)
    if tmp is None or tmp.shape[0] < gW.shape[0] or tmp.shape[1] < (s2 - s1):
        tmp = torch.empty((gW.shape[0], s2 - s1), dtype=gW.dtype, device=gW.device)
    for col, lo, hi in ((0, s1, s2), (1, s2, s3), (2, s3, d)):
        w = hi - lo
        buf = tmp[:, :w]
        buf.zero_()
        buf.index_add_(0, r[:, col], gW[:, lo:hi])
        gW[:, lo:hi].copy_(buf)
    return gW


@torch.no_grad()
def fold_surface_rows_eager_(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Reference in-place fold `weight.copy_(compose_vocab_eager(weight, rows))`."""
    weight.copy_(compose_vocab_eager(weight, rows))
    return weight


def _embed_fwd_triton(
    ids_flat: torch.Tensor,
    weight: torch.Tensor,
    rows_dev: torch.Tensor,
    want_pack: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, bool]:
    v, d = weight.shape
    n = int(ids_flat.numel())
    out = torch.empty((n, d), dtype=weight.dtype, device=weight.device)
    if n == 0:
        return out, None, True

    ids_c = ids_flat if ids_flat.is_contiguous() else ids_flat.contiguous()
    w_c = weight if weight.stride(1) == 1 else weight.contiguous()
    meta = _get_rows_meta(rows_dev)

    if want_pack:
        if v <= 32768 and n <= 65536 and d <= 65535:
            pack_buf = torch.empty((n,), dtype=torch.int32, device=weight.device)
            pack_mode = 1
            is_pack32 = True
        else:
            pack_buf = torch.empty((n,), dtype=torch.int64, device=weight.device)
            pack_mode = 2
            is_pack32 = False
    else:
        pack_buf = meta.r_i32  # unused dummy pointer for PACK_MODE == 0
        pack_mode = 0
        is_pack32 = True

    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    block_d, num_warps = _row_tile_cfg(d, w_c.element_size(), n)
    rpc = _rows_per_cta(n)
    grid = (triton.cdiv(n, rpc), triton.cdiv(d, block_d))
    _lex_embed_fwd_kernel[grid](
        ids_c,
        w_c,
        meta.r_kern_ptr,
        out,
        pack_buf,
        n,
        d,
        s1,
        s2,
        s3,
        w_c.stride(0),
        out.stride(0),
        USE_PACK64=meta.use_pack64,
        PACK_MODE=pack_mode,
        ROWS_PER_CTA=rpc,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return out, (pack_buf if want_pack else None), is_pack32


class _DirectEmbedGradState:
    """Step-scoped state for zero-alloc in-place `embed.weight.grad` accumulation across `n_micro`."""

    __slots__ = ("weight", "grad_buf", "rows_dev", "bwd_calls", "target_bwd_calls", "finalize_next_bwd")

    def __init__(
        self,
        weight: torch.Tensor,
        grad_buf: torch.Tensor,
        rows_dev: torch.Tensor,
        target_bwd_calls: int = 0,
    ):
        self.weight = weight
        self.grad_buf = grad_buf
        self.rows_dev = rows_dev
        self.bwd_calls = 0
        self.target_bwd_calls = int(target_bwd_calls) if target_bwd_calls is not None and int(target_bwd_calls) > 0 else 0
        self.finalize_next_bwd = False


_DIRECT_EMBED_STATE: _DirectEmbedGradState | None = None


@torch.compiler.disable
def begin_step_embed_grad(
    weight: torch.Tensor | None,
    rows: torch.Tensor | None,
    n_micro: int | None = None,
) -> bool:
    """Enable direct scatter into pre-zeroed FP32 `weight.grad` + single-pass `scatter_surface_grad_`.

    When `n_micro` is provided (or `arm_last_micro_embed_grad()` is called on `is_last`),
    `_LexEmbedFn.backward` finalizes `scatter_surface_grad_` in-place on the final microbatch
    *before* PyTorch C++ `AccumulateGrad::apply` fires `register_post_accumulate_grad_hook`
    (e.g. `Unified A9` `zero1_adam._on_emb_grad_ready` or `A8 Mode 1` `_on_emb_param` on NCCL).
    """
    global _DIRECT_EMBED_STATE
    _DIRECT_EMBED_STATE = None
    if weight is None or rows is None or rows.numel() == 0 or not weight.requires_grad:
        return False
    d = int(weight.shape[1]) if weight.ndim == 2 else 0
    if d == 0 or (d % 8) != 0 or not _can_use_triton(weight):
        return False
    wg = weight.grad
    if (
        wg is None
        or wg.dtype != torch.float32
        or wg.shape != weight.shape
        or wg.device != weight.device
        or wg.stride(1) != 1
    ):
        return False
    rows_dev = rows if rows.device == weight.device else rows.to(device=weight.device)
    _DIRECT_EMBED_STATE = _DirectEmbedGradState(
        weight,
        wg,
        rows_dev,
        target_bwd_calls=(int(n_micro) if n_micro is not None else 0),
    )
    return True


@torch.compiler.disable
def arm_last_micro_embed_grad() -> bool:
    """Mark the next `_LexEmbedFn.backward` call to finalize `scatter_surface_grad_` before `AccumulateGrad` hooks."""
    st = _DIRECT_EMBED_STATE
    if st is None:
        return False
    st.finalize_next_bwd = True
    return True


@torch.compiler.disable
@torch.no_grad()
def finish_step_embed_grad() -> None:
    """Finalize step-accumulated `embed.weight.grad` with a single `scatter_surface_grad_` launch."""
    global _DIRECT_EMBED_STATE
    st = _DIRECT_EMBED_STATE
    _DIRECT_EMBED_STATE = None
    if st is None:
        return
    if st.bwd_calls > 0 and st.weight.grad is st.grad_buf:
        scatter_surface_grad_(st.grad_buf, st.rows_dev)


def _run_sorted_scatter_bwd(
    sorted_packed: torch.Tensor,
    dout: torch.Tensor,
    dw: torch.Tensor,
    n: int,
    d: int,
    is_pack32: bool,
    accum_existing: bool,
) -> None:
    block_d, num_warps = _bwd_tile_cfg(d)
    group_n = 64
    num_groups = triton.cdiv(n, group_n)
    grid = (num_groups, triton.cdiv(d, block_d))
    if num_groups <= 1:
        _lex_sorted_scatter_bwd_kernel[grid](
            sorted_packed,
            dout,
            dw,
            dw,
            dw,
            sorted_packed,
            n,
            d,
            dout.stride(0),
            dw.stride(0),
            dw.stride(0),
            IS_PACK32=is_pack32,
            GROUP_N=group_n,
            BLOCK_D=block_d,
            USE_BOUNDARY=False,
            ACCUM_EXISTING=accum_existing,
            num_warps=num_warps,
        )
        return

    scratch = torch.empty((2 * num_groups, d), dtype=torch.float32, device=dout.device)
    head_buf = scratch[:num_groups]
    tail_buf = scratch[num_groups:]
    tail_id = torch.empty((num_groups,), dtype=torch.int32, device=dout.device)
    _lex_sorted_scatter_bwd_kernel[grid](
        sorted_packed,
        dout,
        dw,
        head_buf,
        tail_buf,
        tail_id,
        n,
        d,
        dout.stride(0),
        dw.stride(0),
        scratch.stride(0),
        IS_PACK32=is_pack32,
        GROUP_N=group_n,
        BLOCK_D=block_d,
        USE_BOUNDARY=True,
        ACCUM_EXISTING=accum_existing,
        num_warps=num_warps,
    )
    _lex_sorted_bwd_boundary_kernel[grid](
        head_buf,
        tail_buf,
        tail_id,
        dw,
        num_groups,
        d,
        scratch.stride(0),
        dw.stride(0),
        BLOCK_D=block_d,
        ACCUM_EXISTING=accum_existing,
        num_warps=num_warps,
    )


class _LexEmbedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        orig_shape = ids.shape
        ids_flat = ids.reshape(-1)
        rows_dev = rows if rows.device == weight.device else rows.to(device=weight.device)
        need_wgrad = bool(weight.requires_grad)
        out, pack_buf, is_pack32 = _embed_fwd_triton(ids_flat, weight, rows_dev, want_pack=need_wgrad)
        if need_wgrad:
            ctx.save_for_backward(pack_buf, rows_dev)
        st = _DIRECT_EMBED_STATE
        ctx.direct_state = st if (need_wgrad and st is not None and st.weight is weight) else None
        ctx.need_wgrad = need_wgrad
        ctx.is_pack32 = is_pack32
        ctx.v = int(weight.shape[0])
        ctx.d = int(weight.shape[1])
        ctx.weight_dtype = weight.dtype
        return out.view(*orig_shape, ctx.d)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        global _DIRECT_EMBED_STATE
        if not ctx.need_wgrad:
            return None, None, None
        pack_buf, rows_dev = ctx.saved_tensors
        v, d = ctx.v, ctx.d
        dout = grad_out.reshape(-1, d)
        if dout.stride(1) != 1:
            dout = dout.contiguous()
        n = int(dout.shape[0])

        st = ctx.direct_state
        if (
            st is not None
            and (_DIRECT_EMBED_STATE is st)
            and (st.weight.grad is st.grad_buf)
            and (st.grad_buf.device == dout.device)
        ):
            if n > 0:
                sorted_packed = torch.msort(pack_buf)
                _run_sorted_scatter_bwd(
                    sorted_packed,
                    dout,
                    st.grad_buf,
                    n,
                    d,
                    ctx.is_pack32,
                    st.bwd_calls > 0,
                )
                st.bwd_calls += 1
            if st.finalize_next_bwd or (st.target_bwd_calls > 0 and st.bwd_calls >= st.target_bwd_calls):
                _DIRECT_EMBED_STATE = None
                if st.bwd_calls > 0 and st.weight.grad is st.grad_buf:
                    scatter_surface_grad_(st.grad_buf, st.rows_dev)
            return None, None, None

        dweight = torch.zeros((v, d), dtype=torch.float32, device=dout.device)
        if n > 0:
            sorted_packed = torch.msort(pack_buf)
            _run_sorted_scatter_bwd(
                sorted_packed,
                dout,
                dweight,
                n,
                d,
                ctx.is_pack32,
                False,
            )
            scatter_surface_grad_(dweight, rows_dev)

        if ctx.weight_dtype != torch.float32:
            dweight = dweight.to(dtype=ctx.weight_dtype)
        return None, dweight, None


@torch.compiler.disable
def embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Gather 4-channel surface embedding `[..., D]` from `weight` (`[V, D]`) and `rows` (`[V, 3]`)."""
    if rows is None or rows.numel() == 0:
        return F.embedding(ids, weight)
    d = int(weight.shape[1])
    if (d % 8) != 0 or d == 0 or not _can_use_triton(weight):
        return embed_eager(ids, weight, rows)
    if not torch.is_grad_enabled() or not weight.requires_grad:
        rows_dev = rows if rows.device == weight.device else rows.to(device=weight.device)
        out, _, _ = _embed_fwd_triton(ids.reshape(-1), weight, rows_dev, want_pack=False)
        return out.view(*ids.shape, d)
    return _LexEmbedFn.apply(ids, weight, rows)


@torch.compiler.disable
def gather_mtp(
    targets: torch.Tensor,
    positions: torch.Tensor,
    offset,
    weight: torch.Tensor,
    rows: torch.Tensor | None,
):
    """Detached selected-row 4-channel MTP gather without materializing `[V, D]` `compose_vocab`."""
    w_det = weight.detach()
    d = int(w_det.shape[1])
    if (d % 8) != 0 or d == 0 or not _can_use_triton(w_det):
        return gather_mtp_eager(targets, positions, offset, w_det, rows)

    with torch.no_grad():
        tgt_c = targets.reshape(-1)
        if not tgt_c.is_contiguous():
            tgt_c = tgt_c.contiguous()
        pos_c = positions.reshape(-1)
        if not pos_c.is_contiguous():
            pos_c = pos_c.contiguous()
        m = int(pos_c.numel())
        w_c = w_det if w_det.stride(1) == 1 else w_det.contiguous()

        has_rows = rows is not None and rows.numel() > 0
        if has_rows:
            rows_dev = rows if rows.device == w_det.device else rows.to(device=w_det.device)
            meta = _get_rows_meta(rows_dev)
            r_ptr = meta.r_kern_ptr
            use_pack64 = meta.use_pack64
        else:
            r_ptr = w_c  # unused dummy pointer when HAS_ROWS is False
            use_pack64 = False

        s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
        block_d, num_warps = _row_tile_cfg(d, w_c.element_size(), m)
        rpc = _rows_per_cta(m)
        grid = (triton.cdiv(m, rpc), triton.cdiv(d, block_d))

        def _run1(off_i: int) -> torch.Tensor:
            out = torch.empty((m, d), dtype=w_det.dtype, device=w_det.device)
            if m > 0:
                _lex_gather_mtp1_kernel[grid](
                    tgt_c,
                    pos_c,
                    w_c,
                    r_ptr,
                    out,
                    m,
                    int(off_i),
                    d,
                    s1,
                    s2,
                    s3,
                    w_c.stride(0),
                    out.stride(0),
                    HAS_ROWS=has_rows,
                    USE_PACK64=use_pack64,
                    ROWS_PER_CTA=rpc,
                    BLOCK_D=block_d,
                    num_warps=num_warps,
                )
            return out

        if isinstance(offset, (tuple, list)):
            if len(offset) == 2:
                out0 = torch.empty((m, d), dtype=w_det.dtype, device=w_det.device)
                out1 = torch.empty((m, d), dtype=w_det.dtype, device=w_det.device)
                if m > 0:
                    _lex_gather_mtp2_kernel[grid](
                        tgt_c,
                        pos_c,
                        w_c,
                        r_ptr,
                        out0,
                        out1,
                        m,
                        int(offset[0]),
                        int(offset[1]),
                        d,
                        s1,
                        s2,
                        s3,
                        w_c.stride(0),
                        out0.stride(0),
                        HAS_ROWS=has_rows,
                        USE_PACK64=use_pack64,
                        ROWS_PER_CTA=rpc,
                        BLOCK_D=block_d,
                        num_warps=num_warps,
                    )
                return (out0, out1)
            return tuple(_run1(int(o)) for o in offset)
        return _run1(int(offset))


@torch.compiler.disable
def compose_vocab(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Compose `[V, D]` vocabulary matrix `P(weight)`."""
    if rows is None or rows.numel() == 0:
        return weight.clone()
    v, d = int(weight.shape[0]), int(weight.shape[1])
    if (d % 8) != 0 or d == 0 or not _can_use_triton(weight) or torch.is_grad_enabled() and weight.requires_grad:
        return compose_vocab_eager(weight, rows)
    out = torch.empty((v, d), dtype=weight.dtype, device=weight.device)
    if v == 0:
        return out
    w_c = weight if weight.stride(1) == 1 else weight.contiguous()
    rows_dev = rows if rows.device == weight.device else rows.to(device=weight.device)
    meta = _get_rows_meta(rows_dev)
    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    block_d, num_warps = _row_tile_cfg(d, w_c.element_size(), v)
    rpc = _rows_per_cta(v)
    grid = (triton.cdiv(v, rpc), triton.cdiv(d, block_d))
    _lex_compose_vocab_kernel[grid](
        w_c,
        meta.r_kern_ptr,
        out,
        v,
        d,
        s1,
        s2,
        s3,
        w_c.stride(0),
        out.stride(0),
        USE_PACK64=meta.use_pack64,
        ROWS_PER_CTA=rpc,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return out


@torch.no_grad()
def zero_non_owner_(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Zero dead non-owner slice entries (`i != rows[i, j]`) in-place on `weight` (`[V, D]`)."""
    d = weight.shape[1]
    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    r = rows.to(device=weight.device)
    idx = torch.arange(weight.shape[0], device=weight.device)
    weight[idx != r[:, 0], s1:s2] = 0.0
    weight[idx != r[:, 1], s2:s3] = 0.0
    weight[idx != r[:, 2], s3:] = 0.0
    return weight


@torch.compiler.disable
@torch.no_grad()
def scatter_surface_grad_(
    gW: torch.Tensor, rows: torch.Tensor, tmp: torch.Tensor | None = None
) -> torch.Tensor:
    """In-place adjoint `P^T(gW)` on `[V, D]` FP32/BF16 gradient buffer before `reduce_scatter`."""
    if rows is None or rows.numel() == 0:
        return gW
    v, d = int(gW.shape[0]), int(gW.shape[1])
    if (d % 8) != 0 or d == 0 or d > 65535 or gW.stride(1) != 1 or not _can_use_triton(gW):
        return scatter_surface_grad_eager_(gW, rows, tmp)

    rows_dev = rows if rows.device == gW.device else rows.to(device=gW.device)
    meta = _get_rows_meta(rows_dev)
    if not meta.is_idempotent:
        return scatter_surface_grad_eager_(gW, rows_dev, tmp)

    plan = _get_scatter_plan(meta, d)
    if plan.total_work == 0:
        return gW

    align16 = bool(
        plan.plan_align16
        and (int(gW.stride(0)) % 16) == 0
        and (int(gW.data_ptr()) % 16) == 0
    )
    _lex_csr_scatter_grad_unified_kernel[(plan.grid_ctas,)](
        gW,
        meta.all_members,
        plan.work_items,
        plan.total_work,
        plan.n_heavy,
        gW.stride(0),
        ALIGN16=align16,
        EXACT_TILE=plan.exact_tile,
        LIGHT_BATCH=_CSR_LIGHT_BATCH,
        BLOCK_D=plan.block_d,
        num_warps=plan.num_warps,
    )
    return gW


@torch.compiler.disable
@torch.no_grad()
def fold_surface_rows_(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Fold 4-channel surface slices in-place into `weight` (`[V, D]`)."""
    if rows is None or rows.numel() == 0:
        return weight
    v, d = int(weight.shape[0]), int(weight.shape[1])
    if (d % 8) != 0 or d == 0 or weight.stride(1) != 1 or not _can_use_triton(weight):
        return fold_surface_rows_eager_(weight, rows)

    rows_dev = rows if rows.device == weight.device else rows.to(device=weight.device)
    meta = _get_rows_meta(rows_dev)
    if not meta.is_idempotent:
        return fold_surface_rows_eager_(weight, rows_dev)

    m_ns = int(meta.non_self_rows.numel())
    if m_ns == 0:
        return weight

    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    half_d = d - s1
    block_d, num_warps = _half_row_tile_cfg(half_d, weight.element_size(), m_ns)
    rpc = _rows_per_cta(m_ns)
    grid = (triton.cdiv(m_ns, rpc), triton.cdiv(half_d, block_d))
    _lex_fold_inplace_kernel[grid](
        weight,
        meta.r_kern_ptr,
        meta.non_self_rows,
        m_ns,
        d,
        s1,
        s2,
        s3,
        weight.stride(0),
        USE_PACK64=meta.use_pack64,
        ROWS_PER_CTA=rpc,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return weight
