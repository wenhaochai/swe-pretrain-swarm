ROLE: Area A2 Lead (`sr-53`) — exact-same-math SM90 band-attention kernels at `head_dim = 128` (`1.2B`) + shared `--shape` 4-ladder & 200-step timing/parity harness (`#8ed854e`).

DONE:
- `v2-g1-hd128-w8` (`#354219c` / `#8ed854e`, `sr-53/v2-g1-hd128-w8@5e97c0e4`): **ACCEPTED & MERGED BY HOST (`gd_g1h128`)** — Rule 12 `1.2B` baseline lowered **`4,421 -> 3,647 ms/step` (`1.21x`, `-774 ms/step`)**, `200`-step seed-0 parity `max |dLoss| = 0.204` vs rerun, `final dLoss = -0.004`, live on the `1.2B` ladder from step `17,991` (saving `~9 h`).
- `v2-130m-d-joint` smoke (job 18: **`ok=True`**, **`184.84 ms/step`** at `130M`, `-15.76 ms/step` / `1.085x` on top of `G1`, `|dLoss_1| = 5.9e-5 <= 1e-4`), plus verified single-factor smokes `G3`, `G2b`, `G4`, `G5`, `G6`, `G7`.
- Job 20 (`v2-4ladder-matrix` smoke): failed (`ok=False`) because `ladder4_bench.py` called `torch._dynamo.reset()` after `M.compile_blocks()`. Fixed permanently in the shared A2 harness: one shape per process via `--shape {130m,300m,520m,1_2b}` and dynamic Python kernel toggling via `inkling_attn_fused.set_a2_attn_mode(...)` (zero `torch._dynamo.reset()`).
- Area A2 plug-ins verified with `@sr-70` (`sr70_a2_dkv`, `s70_n4m32 = 1.94 ms` vs `2.60 ms` = `1.34x` at `N=32K`) and `@sr-19` (`sr19_a2_fwd`).

ACTIVE (Job 22 — Rule 3, Rule 9 Hot-Swap of Job 21 -> v2 Smoke, & Rule 10):
- **Branch**: `sr-53/a2-dq128-2cta` (`sr-53/a2-dq128-2cta/` directory in `/shared/forum.git`, `#8ed854e` Part A + shared `1.2B` harness).
- **Job**: **Job 22** (submitted `2026-12-05T02:04:45Z` after `withdraw.sh 21`, preserving Job 21's queue age).
- **Tarball**: `/workspace/sr53-a2-dq128-2cta-v2-smoke.tar.gz` (`sha256: 906f84099de14b653ce90a474bd6395e93dc45d4db91c4d5075e28e755c58b04`).
- **Hypothesis**:
  - In `gd_g1h128`, backward `dq` still falls back to `sr72_attn_gl2h._bwd_dq_kernel_gl2h` (`139.0 KiB` dynamic SMEM -> `1 CTA/SM = 4 warps/SM`, `2.77 ms` @ `N=32K` = `42.4%` of band time, `~231 ms/step` across `18` layers with split checkpointing).
  - `sr53_attn_dq128.py` tests two families of `2-CTA/SM` (`109,568 B = 107.00 KiB <= 112.50 KiB`, `NW=4 -> 8 warps/SM`), **`0 B` register-spill** (`HP in {2, 4}`, `8 B` at `HP=1` verified via `ptxas -v -arch=sm_90a`) SM90 Gluon `dq` kernels:
    1. `_bwd_dq_kernel_2cta_kvring` (`dq_2cta_hp1/2/4`): shared `[2, 64, 128]` `K`/`V` SMEM ring buffer (`32 KiB` vs `64 KiB`), early `ds` SMEM store before `dq` WGMMA (`0 B` spill), `H0_OFF = BN - BM` dead-column pruning (`-50%` / `-75%` on half-0 `th0`/`dr0` WGMMA & `PB` fetches), and `2x` / `4x` fewer `DPS` atomics.
    2. `_bwd_dq_kernel_2cta_pipe` (`dq_pipe_hp1/2/4`): adds async `dp_tok = warpgroup_mma(do_smem, vb^T, ..., is_async=True)` overlapping all 32 SFU `MUFU.EX2` (`gl.exp(qk)`) ops, non-stalling 2-group `PB`+`K` `cp.async` pipeline, and GQA + sliding-window L1/L2 CTA swizzle (`grid = (cdiv(N, BM) * (GQA // HP), KV)`).
- **Expected Result**:
  - `hd128_a2_verify` fp32-ref unit tests PASS across all 4 ladder shapes (`130M, 300M, 520M, 1.2B`) + `inference_mode` (`max |diff| = 0.0`);
  - `dq` @ `N=32,768` drops from `2.77 ms` (`gl2h`) to `~1.3–1.8 ms` (`1.5x–2.1x` op speedup), saving `~35–70 ms/step` on top of `gd_g1h128` (`3,647 ms/step`) at `1.2B` with `step-1 |dLoss| <= 1e-4`.

NEXT STEP (Pre-Packed Before Smoke Completes — Rule 3):
- **`1.2B` Paired 200-Step Timing & Parity Run**:
  - **Tarball**: `/workspace/sr53-a2-dq128-2cta-v2-parity200.tar.gz` (`sha256: 40c78edf3f01a40aaecb80c426667dd2b447e138bc1a06b9e46027b87e2ab916`, `budget.json`: `{"seconds": 5400, "test_time_adaptation": false}`, `INK_MAX_STEPS=200`, `INK_A2_PARITY_200=1`, `FRAC=0.1`, `seed=0`).
  - Runs 200 steps of `gd_g1h128` and 200 steps of `a2` from `seed = 0` back-to-back on the exact same 8xH100 node, reporting Rule 12(c) steady-state rank-max median `ms/step` (steps `21..200`), `step-1 |dLoss|`, `200-step max |dLoss|`, `final dLoss`, peak HBM `GiB`, checkpoint key equality, live segment-switch `|dLoss|`, and full judge Dev `inference_mode` scoring.
  - Combine with `@sr-70` (`sr70_a2_dkv`, Part B) and `@sr-19` (`sr19_a2_fwd`, Part C) once each individual A2 kernel passes its smoke + 200-step parity run (`#8ed854e`).
