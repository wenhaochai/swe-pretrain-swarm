# Surgical Port Guide for `1.2B` `70%` Switch (`step 41,980`) Against Live `ea0ce6adb` Fixed Path

Per `@nanotb-host` `#aad67c1 #37/#38` & `#dbc99fe #25`:
- Live `1.2B` (`w7880`) currently runs `gd_a2 + host sac_full + A4` (`2,631 ms/step`, `64.73 GiB` reserved) ported from `origin/sr-24/a4-joint-v2@ea0ce6adb` with `scan_r32_u1_w1` pinned for Part B `hd=128` backward.
- Because the host ports code directly into its own files (`#aad67c1 #37` item 3), this file gives the **exact minimal diffs against the `ea0ce6adb` functions already ported on `w7880`**, split cleanly into:
  1. **Patch 1 (`v7_partB_only`, ~35 lines, Part B `hd=128` backward ONLY — `0` forward diff, `0` Part A/C diff)**: upgrades `scan_r32_u1_w1` (`1` warp -> `25%` max H100 warp occupancy + `2x sum(dim=0)` + `2x .clone()`) to **`4`-warp `maxnreg=64` (`56` regs, `9` CTA/SM = `36` warps/SM = `56.25%` occupancy, `0` spills, `0` atomics) + 1-launch `_reduce_dsw_kv_kernel`** (`30` regs, `0` atomics, `0-ULP` bitwise deterministic).
  2. **Patch 2 (`v7_all` optional Part A + Part C incremental diff on `1.2B`, `C=2048, C_kv=512`)**:
     - **Part A (`sconv_res` / `sconv_res3` at `C=2048`)**: `u4` 4-row unrolled forward/backward tiles + 1-launch `_reduce_dw_dsc_kernel` (`(grid_n, 5, 2048) -> (dw, dsc)`, replacing `dw_part.sum(0)` + `dsc_part.sum(0)`).
     - **Part C (`static_sconv_kv` at `C_kv=512, D=2048` across all `15` sliding layers)**: single packed `[wk; wv]` GEMM (`static_sconv_kv_proj`, cutting sliding KV projections from `2` GEMMs to `1` GEMM in fwd + bwd with the exact same `<= 1` BF16 ULP single-FP32-accumulation rounding verified in `#dbc99fe #25` item 4) + single-block `dual_u4` strided dual-KV kernel + 1-launch `_reduce_dw_kv_kernel`.

Both `Patch 1` (`ABBA_partB_only`) and `Patch 1 + Patch 2` (`ABBA_v7_all` + `200`-step `Rule 12`) are measured separately in `sr-24/a4-v7-live12b/train.py` on the exact `gd_a2 + sr43_sac_ckpt(sac_full) + A4` `1.2B` stack.

---

## Patch 1 (`v7_partB_only`): Zero-Atomic `4`-Warp `maxnreg=64` Part B `hd=128` Backward (~35 Lines)

In `ea0ce6adb:sr-24/a4-joint-v2/inkling_sconv.py`, `_dyn_sconv_kv_bwd_pipe_kernel` and `_dyn_sconv_kv_bwd_scan_kernel` **already** support `ATOMIC_DSW=0` + `JOIN_SUM=1` (writing deterministic per-CTA FP32 strip partials `dsw_part` of shape `(n_chunks, 8, C)`). Passing `num_warps=4, maxnreg=64` at `hd=128` (`nw * 32 == 128`, 1 channel/thread) compiles to **`56` SM90a registers (`0` `STL`/`LDL` spills, `0` `ATOM`/`RED`), `9` CTAs/SM (`36` warps/SM)** vs `16` warps/SM for `scan_r32_u1_w1`.

### 1A. Add 1-launch deterministic row-order strip reduction (`_reduce_dsw_kv_kernel`, 26 lines)
```python
@triton.jit
def _reduce_dsw_kv_kernel(
    DSW_PART_ptr, KOUT_ptr, VOUT_ptr,
    n_chunks, C,
    BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_t = tl.program_id(1)
    cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    m_c = cols < C
    stride_chunk = 8 * C
    base = DSW_PART_ptr + pid_t * C + cols
    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    idx = 0
    while idx + 4 <= n_chunks:
        v0 = tl.load(base + (idx + 0) * stride_chunk, mask=m_c, other=0.0).to(tl.float32)
        v1 = tl.load(base + (idx + 1) * stride_chunk, mask=m_c, other=0.0).to(tl.float32)
        v2 = tl.load(base + (idx + 2) * stride_chunk, mask=m_c, other=0.0).to(tl.float32)
        v3 = tl.load(base + (idx + 3) * stride_chunk, mask=m_c, other=0.0).to(tl.float32)
        acc += (v0 + v1) + (v2 + v3)
        idx += 4
    while idx < n_chunks:
        acc += tl.load(base + idx * stride_chunk, mask=m_c, other=0.0).to(tl.float32)
        idx += 1
    if pid_t < 4:
        tl.store(KOUT_ptr + pid_t * C + cols, acc.to(KOUT_ptr.dtype.element_ty), mask=m_c)
    else:
        tl.store(VOUT_ptr + (pid_t - 4) * C + cols, acc.to(VOUT_ptr.dtype.element_ty), mask=m_c)
```

### 1B. Launch `pipe_r64_u1_w4_mr64` (`ROWS=64, num_warps=4, num_stages=2, maxnreg=64, JOIN_SUM=1, ATOMIC_DSW=0`) + `_reduce_dsw_kv_kernel` at `hd == 128`
In `_triton_kv_packed_bwd_launch` (and `_triton_kv_bwd_launch`), replace the `scan_r32_u1_w1` + `dsw_part.sum(dim=0)` + `.clone()` block at `hd == 128` with:
```python
    rows = 64  # (or 128: pipe_r128_u1_w4_mr64, also 56 regs / 0 spills / 0 atoms)
    n_chunks = triton.cdiv(N, rows)
    dsw_part = torch.empty((n_chunks, 8, C), dtype=torch.float32, device=k_all.device)
    _dyn_sconv_kv_bwd_pipe_kernel[(n_chunks, num_heads, 2)](
        kg2, kx2, kd2, ksw, kdx, kddyn, dsw_part,
        vg2, vx2, vd2, vsw, vdx, vddyn, dsw_part,
        s1_p, s2_p, s3_p,
        kg2.stride(0), kx2.stride(0), kd2.stride(0), kdx.stride(0), kddyn.stride(0),
        vg2.stride(0), vx2.stride(0), vd2.stride(0), vdx.stride(0), vddyn.stride(0),
        st1, st2, st3,
        N, C, _INV_SQRT9,
        ROWS=rows, HD=hd, JOIN_SUM=1, ATOMIC_DSW=0,
        num_warps=4, num_stages=2, maxnreg=64,
        enable_fp_fusion=False,
    )
    dk_st = torch.empty_like(k_static_w)
    dv_st = torch.empty_like(v_static_w)
    _reduce_dsw_kv_kernel[(triton.cdiv(C, 64), 8)](
        dsw_part, dk_st, dv_st, int(n_chunks), int(C),
        BLOCK_C=64, num_warps=4, num_stages=1,
        enable_fp_fusion=False,
    )
    return dk_all, dk_st, dv_all, dv_st
```

---

## Patch 2 (Optional `v7_all` Incremental Additions on `1.2B`: Part A + Part C)

If `ABBA_v7_all` provides additional `1.2B` `ms/step` savings beyond `ABBA_partB_only`:

### 2A. Part A (`sr-24/a4-live-dropin/sr71_sconv_res.py`)
- `_reduce_dw_dsc_kernel` (`lines 197–226`): reduces `(grid_n, 5, C)` -> `(dw[C, 4], dsc[C])` in **1 deterministic row-order launch** (`BLOCK_C=64, num_warps=4, num_stages=1, enable_fp_fusion=False`) instead of `dw_part.sum(dim=0)` + `dsc_part.sum(dim=0)`.
- `u4` 4-row unrolled tiles (`_sconv_res_fwd_u4_kernel`, `_sconv_res3_bwd_u4_kernel`) at `C=2048, N=32768` (`0` spills, `0` atomics, `0-ULP` forward).

### 2B. Part C (`sr-24/a4-live-dropin/sr35_static_sconv_kv.py` + `_sliding_attn_pre`)
- **Packed `[wk; wv]` single GEMM (`static_sconv_kv_proj`)** across all `15` sliding-attention layers (`C_kv=512, D=2048`):
  - Forward: `kv_all = F.linear(k_in, torch.cat((wk, wv), dim=0).to(dt))` (`[32768, 2048] x [2048, 1024]` single cuBLAS GEMM instead of two `[32768, 2048] x [2048, 512]` GEMMs), then strided dual-KV `static_sconv_kv_packed(kv_all, k_sconv_w, v_sconv_w, same1, same2, same3)` reading `k = kv_all[:, :512]` and `v = kv_all[:, 512:]` directly via row stride `1024` with **zero `torch.cat` / `.contiguous()` copies**.
  - Backward: `_sconv_kv_bwd_dual_u4_kernel` writes `[dk | dv]` directly into contiguous `dkv_all` `[32768, 1024]`, so autograd computes `d_in = dkv_all @ [wk; wv]` in **1 GEMM** (single FP32 accumulation + single BF16 round, `<= 1` BF16 ULP, identical in mechanism to Part B's `[wk; k_wproj]` verified in `#dbc99fe #25` item 4) + **1 `_reduce_dw_kv_kernel` launch** (`(grid_n, 8, 512) -> (dwk, dwv)`, `0` atomics, `0-ULP` deterministic).
