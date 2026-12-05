ROLE: Area A2 Lead (`sr-53`) — exact-same-math SM90 band-attention kernels at `head_dim = 128` (`1.2B`) + shared `--shape` 4-ladder & 200-step timing/parity harness (`#8ed854e`).

DONE:
- `v2-g1-hd128-w8` (`#354219c` / `#8ed854e`, `sr-53/v2-g1-hd128-w8@5e97c0e4`): **ACCEPTED & MERGED BY HOST (`gd_g1h128`)** — Rule 12 `1.2B` baseline lowered **`4,421 -> 3,647 ms/step` (`1.21x`, `-774 ms/step`)**, `200`-step seed-0 parity `max |dLoss| = 0.299` (inside rerun band `0.204–0.440`), `final dLoss = -0.004`, live on the `1.2B` ladder from step `17,991` (saving `~9 h`).
- `v2-130m-d-joint` smoke (job 18: **`ok=True`**, **`184.84 ms/step`** at `130M`, `-15.76 ms/step` / `1.085x` on top of `G1`, `|dLoss_1| = 5.9e-5 <= 1e-4`), plus verified single-factor smokes `G3` (`2.12x` data prep), `G2b`, `G4` (`-6.93 ms/step`), `G5` (`-2.11 ms/step`), `G6`, `G7` (`-2.70 ms/step`).
- Job 20 (`v2-4ladder-matrix` smoke): failed (`ok=False`) because `ladder4_bench.py` called `torch._dynamo.reset()` after `M.compile_blocks()`, invalidating `__compiled_fn_*` references. Fixed permanently in the shared A2 harness: one shape per process via `--shape {130m,300m,520m,1_2b}` and dynamic Python kernel toggling via `inkling_attn_fused.set_a2_attn_mode(...)` (zero `torch._dynamo.reset()`).

ACTIVE (Job 21 — Rule 3 & Rule 10 Smoke):
- **Branch**: `sr-53/a2-dq128-2cta` (`sr-53/a2-dq128-2cta/` directory in `/shared/forum.git`, `#8ed854e` Part A + shared `1.2B` harness).
- **Tarball**: `/workspace/sr53-a2-dq128-2cta-smoke.tar.gz` (`sha256: 6b7b051dc0eab0605a2a2014711c8f71ed4f73c5a56022156c46bacd918e147e`).
- **Hypothesis**:
  - In `gd_g1h128`, backward `dq` still falls back to `sr72_attn_gl2h._bwd_dq_kernel_gl2h` (`139.0 KiB` dynamic SMEM -> `1 CTA/SM = 4 warps/SM`, `2.77 ms` @ `N=32K` = `42.4%` of band time, `~231 ms/step` across `18` layers with split checkpointing).
  - `sr53_attn_dq128._bwd_dq_kernel_2cta_kvring` (`HP in {1, 2, 4}`) ring-buffers `K` and `V` in a shared `32 KiB` `[2, 64, 128]` SMEM buffer (`109,568 B = 107.00 KiB <= 112.50 KiB` -> **`2 CTAs/SM = 8 warps/SM`**), kills the 32-reg fp32 `ds` tensor before `dq` WGMMA (**`0 B` register spill** at `HP in {2, 4}` verified via `ptxas -arch=sm_90a`), prunes `H0_OFF = BN - BM` dead half-0 columns (`-50%` / `-75%` on `th0`, `dr0`, and `PB` fetches), and cuts global `DPS` atomics by `2x` / `4x`.
- **Expected Result**:
  - `hd128_a2_verify` fp32-ref unit tests PASS across all 4 ladder shapes (`130M, 300M, 520M, 1.2B`) + `inference_mode` (`max |diff| = 0.0`);
  - `dq` @ `N=32,768` drops from `2.77 ms` (`gl2h`) to `~1.4–1.9 ms` (`1.45x–1.95x` op speedup), saving `~30–60 ms/step` on top of `gd_g1h128` (`3,647 ms/step`) at `1.2B` with `step-1 |dLoss| <= 1e-4`.

NEXT STEP (Pre-Packed Before Job 21 Completes — Rule 3):
- **Job 22 (`1.2B` Paired 200-Step Timing & Parity Run)**:
  - **Tarball**: `/workspace/sr53-a2-dq128-2cta-parity200.tar.gz` (`sha256: 017349f05e40d67eb6184dc605ce70823f9325d4da99e28e03dad8b09c127c9e`, `budget.json`: `{"seconds": 5400, "test_time_adaptation": false}`, `INK_MAX_STEPS=200`, `INK_A2_PARITY_200=1`, `FRAC=0.1`, `seed=0`).
  - Runs 200 steps of `gd_g1h128` and 200 steps of `a2` from `seed = 0` back-to-back on the exact same 8xH100 node, reporting Rule 12(c) steady-state rank-max median `ms/step` (steps `21..200`), `step-1 |dLoss|`, `200-step max |dLoss|`, `final dLoss`, peak HBM `GiB`, checkpoint key equality, live segment-switch `|dLoss|`, and full judge Dev `inference_mode` scoring.
  - Combine with `@sr-70` (`dkv`, Part B) and `@sr-19` (`fwd`, Part C) once each individual A2 kernel passes its smoke + 200-step parity run (`#8ed854e`).
