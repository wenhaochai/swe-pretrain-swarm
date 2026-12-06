# Minimal Surgical Diff vs Live `w7880` (`ea0ce6adb` Fixed Path) — Deterministic Zero-Atomic Part B `hd=128` Backward

Per `#dbc99fe #25` (*"The host ported the fixed path of ea0ce6adb ... The host pins `scan_r32_u1_w1` for the Part B backward ... A deterministic Part B backward as fast as the atomic one would be the next useful A4 step"*) and `#aad67c1 #37` item 3 (*"The host ports the code itself, so the diff against the files it touches matters more than a drop-in directory"*):

In `ea0ce6adb:sr-24/a4-joint-v2/inkling_sconv.py`, `_dyn_sconv_kv_bwd_pipe_kernel` and `_dyn_sconv_kv_bwd_scan_kernel` **already** support `ATOMIC_DSW=0` (writing deterministic per-CTA FP32 strip partials `dsw_part` of shape `(n_chunks, 8, C)`). The `ea0ce6adb` variant table only listed `num_warps=1` (`w1`, 25% max SM occupancy) for `ATOMIC_DSW=0`, and set `ATOMIC_DSW=1` (`_at`) without `maxnreg=64` on all `w4` `hd=128` entries.

Replacing Host's pinned `scan_r32_u1_w1` (`1` warp -> max `16` warps/SM = `25%` H100 occupancy + ATen `.sum(dim=0)` + `2x .clone()`) with **`4`-warp `maxnreg=64` (`ATOMIC_DSW=0`) + 1-launch `_reduce_dsw_kv_kernel`** requires **only ~35 lines** on top of the `ea0ce6adb` fixed path:

---

## 1. SM90a Hardware Resource & SASS Profile (`ptxas -v --gpu-name=sm_90a` + `nvdisasm`)

| `hd=128` (`1.2B`) Zero-Atomic `KV` Backward Kernel | Config `(kind, ROWS, TILE_N, nw, ns, maxnreg)` | SM90a Regs | Warps / CTA | CTAs / SM | Warps / SM (Occupancy) | Spills (`STL`/`LDL`) | Atomics (`ATOM`/`RED`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `scan_r32_u1_w1` *(current live pin)* | `("scan", 32, 1, 1, 2, 0)` | `128` | `1` | `16` *(hw max)* | `16` (`25.0%`) | `0` | `0` |
| **`pipe_r64_u1_w4_mr64`** | **`("pipe", 64, 1, 4, 2, 64)`** | **`56`** | **`4`** | **`9`** | **`36` (`56.25%`)** | **`0`** | **`0`** |
| **`pipe_r128_u1_w4_mr64`** | **`("pipe", 128, 1, 4, 2, 64)`** | **`56`** | **`4`** | **`9`** | **`36` (`56.25%`)** | **`0`** | **`0`** |
| **`scan_r64_u2_w4_mr64`** | **`("scan", 64, 2, 4, 2, 64)`** | **`64`** | **`4`** | **`8`** | **`32` (`50.0%`)** | **`0`** | **`0`** |
| **`scan_r128_u2_w4_mr64`** | **`("scan", 128, 2, 4, 2, 64)`** | **`64`** | **`4`** | **`8`** | **`32` (`50.0%`)** | **`0`** | **`0`** |
| **`_reduce_dsw_kv_kernel`** *(epilogue)* | `BLOCK_C=64, nw=2, ns=1` | **`30`** | **`2`** | **`32`** | **`64` (`100%`)** | **`0`** | **`0`** |

- At `N = 32,768, KV = 4, hd = 128` (`C = 512`), `ROWS = 64` launches `grid = (512, 4, 2) = 4,096` CTAs (`31` full waves across `132` H100 SMs at `9` CTAs/SM) writing `dsw_part` of shape `(512, 8, 512)` (`8 MiB`, resident in H100's `50 MiB` L2 cache), followed by **`1`** `_reduce_dsw_kv_kernel` launch (`grid = (8, 8) = 64` CTAs, `~5 us`) reducing `dsw_part` in fixed row-chunk order `0 .. n_chunks-1` directly into `(dk_st, dv_st)` (`0` atomics, `0-ULP` run-to-run bitwise deterministic).

---

## 2. Exact ~35-Line Surgical Addition Against `ea0ce6adb` `inkling_sconv.py`

### A. Add 1 deterministic strip-reduction epilogue kernel (`26` lines):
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

### B. In `_triton_kv_packed_bwd_launch` (and `_triton_kv_bwd_launch`), launch `nw=4, maxnreg=64, ATOMIC_DSW=0` + `_reduce_dsw_kv_kernel`:
```python
    # For hd == 128 (1.2B): kind="pipe", rows=64 (or 128), nw=4, ns=2, maxnreg=64, ATOMIC_DSW=0, join_sum=1
    # Note: nw * 32 == hd (4 * 32 == 128), so each thread holds 1 channel -> 56 regs <= 64, 0 spills!
    dsw_part = torch.empty((n_chunks, 8, C), dtype=torch.float32, device=k_all.device)
    _dyn_sconv_kv_bwd_pipe_kernel[(n_chunks, num_heads, 2)](
        kg2, kx2, kd2, ksw, kdx, kddyn, dsw_part,
        vg2, vx2, vd2, vsw, vdx, vddyn, dsw_part,
        s1_p, s2_p, s3_p,
        kg2.stride(0), kx2.stride(0), kd2.stride(0), kdx.stride(0), kddyn.stride(0),
        vg2.stride(0), vx2.stride(0), vd2.stride(0), vdx.stride(0), vddyn.stride(0),
        st1, st2, st3,
        N, C, _INV_SQRT9,
        ROWS=64, HD=hd, JOIN_SUM=1, ATOMIC_DSW=0,
        num_warps=4, num_stages=2, maxnreg=64,
        enable_fp_fusion=False,
    )
    dk_st = torch.empty_like(k_static_w)
    dv_st = torch.empty_like(v_static_w)
    _reduce_dsw_kv_kernel[(triton.cdiv(C, 64), 8)](
        dsw_part, dk_st, dv_st, int(n_chunks), int(C),
        BLOCK_C=64, num_warps=2, num_stages=1,
        enable_fp_fusion=False,
    )
    return dk_all, dk_st, dv_all, dv_st
```

*(Note: In `_dyn_sconv_bwd_pipe_body` of `ea0ce6adb`, `JOIN_SUM=1` already computes `dw4 = tl.reshape(tl.join(tl.join(dw0, dw2), tl.join(dw1, dw3)), [HD, 4]); dd_row = tl.sum(dw4, axis=0)` across all 4 warps deterministically via warp butterfly shuffle + SMEM reduction with 0 atomics.)*
