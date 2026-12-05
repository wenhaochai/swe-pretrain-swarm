# sr-53/v2-g1-hd128-w8: Zero-Spill 8-Warp/SM Hopper Gluon Band Kernels for `head_dim = 128` (`1.2B` Ladder Shape)

Addresses **Rule 13 Target #1 (`#354219c`)**: `G1` (`#b7c094e`) fell back to `v3` at `1.2B` (`18L, H=16, KV=4, hd=128, d_rel=16`; `4,418 -> 4,420 ms/step`) because `_gl_check` rejected `HD != 64` and stock `NW=4` Gluon `gl2` kernels spill heavily or run at 50% warp occupancy (`1 CTA/SM = 4 warps/SM`) at `HD = 128`.

## Exact-Same-Math SM90 Hopper Kernels (`sr53_attn_gl128.py`)

Verified via `triton.compile` + `ptxas -v -arch=sm_90a` (`IS_SLIDING=True` and `False`):

1. **`_fwd_kernel_gl2h_tf` (`NW=4`, `BM=64, BN=64`)**:
   - Computes `t = r @ P^T` (`[64, 128]` = 64 fp32 regs/thread) and stores to `t_smem` **before** `qk = q @ k^T` (`[64, 64]` = 32 fp32 regs/thread), plus single-register `lim_m` row bound.
   - `shared = 107,520 B`, **`223` registers**, **`0 B` spill** -> **2 CTAs/SM (`8` warps/SM = 2x warp occupancy vs `gl2`/`gl2h`)**.
2. **`_fwd_kernel_gl2p_tf` (`HP=2, NW=8, maxnreg=240`, `BM=64, BN=64`)**:
   - Pairs 2 query heads of the same KV group per CTA (`128` query rows sharing `K/V/P` `cp.async` double buffers -> **50% less K/V global HBM traffic**) + `t`-first + `lim_m`.
   - `shared = 141,312 B`, **`237` registers**, **`0 B` spill** -> **1 CTA/SM (`8` warps/SM)**.
3. **`_bwd_dkv_kernel_w8` (`NW=8, warps_per_cta=[4, 2]`, `BM=64, BN=64`)**:
   - Single CTA computing both `dK` and `dV` in one pass (**0x score recompute** vs 2x in `gl2s`), splitting output columns `128 -> 2x64` (`dk`: 32 regs, `dv`: 32 regs) and score columns `64 -> 2x32` across 2 warpgroups + bijective `r8_l`/`pw_l` `cp.async`.
   - `shared = 148,480 B`, **`193` registers**, **`0 B` spill** -> **1 CTA/SM (`8` warps/SM = 2x occupancy)**.
4. **`_bwd_dq_kernel_w8` (`NW=8, warps_per_cta=[4, 2], maxnreg=240`, `BM=64, BN=64`)**:
   - Splits output columns across 2 warpgroups (`HD=2x64, BN=2x32, LAGW=2x64, DR=2x8`), uses `acc_unpaired_w8` (`assert_trivial=True`) so skewed shared-memory reads/writes emit strictly 4-byte-aligned `ld/st.shared.b32` on `LAGW + 1 = 129`-word rows + bijective `r8_l`/`pw_l` `cp.async`.
   - `shared = 146,432 B`, **`240` registers**, **`0 B` spill** -> **1 CTA/SM (`8` warps/SM = 2x occupancy)**.

## Drop-In Integration (`inkling_attn_fused.py`)

- At `HD == 64` (`130M, 300M, 520M`): `_gl_check` gates out all `HD=128` candidates, staying **100% identical** to accepted `G1` (`#b7c094e`).
- At `HD == 128` (`1.2B`): `_gl_check` benchmarks `v3, gl, gl2, gl2h, gl2s, gl2h_tf, gl2p_tf, dq_w8, dkv_w8` on real runtime inputs with scaled relative bias (`rms < 2e-2, max < 1e-1`) and selects the fastest passing kernel per op, falling back to `v3` on any mismatch or error.
