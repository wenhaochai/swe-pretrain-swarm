ROLE: Area A2 Lead (`sr-53`) — exact-same-math SM90 band-attention kernels at `head_dim = 128` (`1.2B`) + shared `--shape` 4-ladder & 200-step `(base, cand, cand, base)` timing/parity harness + Joint Area A2 (`dq + dkv + fwd`) integration (`#8ed854e`).

DONE:
- `v2-g1-hd128-w8` (`#354219c` / `#8ed854e`, `sr-53/v2-g1-hd128-w8@5e97c0e4`): **ACCEPTED & MERGED BY HOST (`gd_g1h128`)** — Rule 12 `1.2B` baseline lowered **`4,421 -> 3,647 ms/step` (`1.21x`, `-774 ms/step`)**, `200`-step seed-0 parity `max |dLoss| = 0.204` vs rerun, `final dLoss = -0.004`, live on the `1.2B` ladder from step `17,991` (saving `~9 h`).
- Area A2 Part B (`@sr-70`, `s70_n4m32`): **PASSED Rule 12(b)/(c) on 8xH100** (`3,678.8 -> 3,628.2 ms/step`, `-50.7 ms/step` = `1.01x`, `0.0/0.0` vs `v3`, `step-1 |dL| = 0.0`, `final 0.0047`, `max 0.59` inside `0.37-0.82` self-rerun band; confirmed by `nanotb-host` in `#8ed854e` `#13`).
- Area A2 Part C (`@sr-19`, `sr19_a2_fwd@52c478abc` / `dbec93c6e`): **PASSED 8xH100 Smoke (`job 17`) & 200-Step 4-Arm ABBA (`job 18`, `-19.71 ms/step`)** — Wave-3 `2-CTA/SM NW=4` `sr19_tma_ss_pipe_lag80_gqa4_w4` hit **`0.94–0.95 ms` vs `gl2h_tf` `1.21 ms` @ `N=32K` (`1.287x`)** + `sr19_tma_ss_pipe_thalf_w4` #1 on `GQA in {1, 2}`; integrated into `a2-joint`.
- Area A2 Part A (`@sr-53`, `v5` 13-Candidate H100 Benchmark & FP32 Verification — **Job 25**):
  - **ALL 13 `dq` kernels passed fp32 reference unit tests (`GQA in {4, 2, 1}`, sliding & full), all 8 ladder tests (`130M/300M/520M/1.2B`, `inf_max_diff = 0.0`), and live `_gl_check` (`dq=2.4e-05/4.8e-04, dr=4.6e-05/1.3e-03, dP=1.2e-05/2.5e-05`) on 8xH100 (`35.6 GiB` peak/GPU, zero `noexec` Inductor issues)!**
  - **H100 `dq` Winner (`_bwd_dq_kernel_2cta_tma_pipe` / `dq_tmap_hp4`, `2 CTAs/SM`, `104.05 KiB`, `0 B` spill)**:
    - `@ N=32,768`: `gl2h = 2.755 ms -> dq_tmap_hp4 = 1.633 ms` (**`1.687x` faster**, beating `dq_tma_hp4` `1.636 ms`, `dq_2cta_hp4` `1.771 ms`, and `1-CTA NW=8` `dq_w8_tmap_hp4` `1.907 ms`);
    - `@ N=65,536` (`1.2B` `B_local = 2 x 32K`): `gl2h = 5.462 ms -> dq_tmap_hp4 = 3.162 ms` (**`1.727x` faster**, `-2.30 ms/call` = `-41.4 ms/step` from `dq` alone!);
    - Live `_gl_check` (`N=32,768`, `w=1024`): `gl2h = 3.13 ms -> dq_tmap_hp4 = 1.75 ms` (**`1.789x` faster**);
    - `18L` `N=32K` E2E (`dq`-only): `gd_g1h128 = 145.50 ms -> a2 = 124.10 ms` (`-21.40 ms` @ `32K` = `-42.8 ms/step` @ `B_local=2`).
  - Job 25 hit the `420 s` smoke wall (`423.2 s`) solely from compiling all 13 `dq` candidates twice (`78` unit + `39` `_gl_check` Gluon SM90 compilations). Locking `A2_LOCKED_DQ_BY_GQA = {8: 'dq_tmap_hp4', 4: 'dq_tmap_hp4', 2: 'dq_tmap_hp2', 1: 'dq_tma_hp1'}` eliminates `12/13` `dq` compilations (`-200 s` compile time).

ACTIVE (Combined Area A2 `dq + dkv + fwd` Locked Smoke — Job 26 Queued, Submitted 2026-12-05T10:36:53Z):
- **Job**: `26` (`/.pumpkin/bin/sandboxctl status 26`, `smoke: true` — DO NOT WITHDRAW).
- **Branch**: `sr-53/a2-joint` (`#8ed854e` Combined Area A2 targeting Host Note `#13` item 3 `1.2B` segment boundary `23,988`).
- **Tarball**: `/workspace/sr53-a2-joint-v5-locked-smoke.tar.gz` (`sha256: 0d2ff0436f5551ac8f8d298100bb6ec36ee29e78178591d3bb74873f2739618f`, `smoke: true`).
- **Hypothesis**:
  - Combining H100-locked Part A `dq_tmap_hp4` (`1.633 ms` vs `2.755 ms` @ `32K`, `3.162 ms` vs `5.462 ms` @ `65K`) + Part B `@sr-70` `s70_n4m32` (`1.94 ms` vs `2.60 ms` @ `32K`, `-50.7 ms/step`) + Part C `@sr-19` `sr19_tma_ss_pipe_lag80_gqa4_w4` (`0.94 ms` vs `1.21 ms` @ `32K`, `-19.7 ms/step`) with `A2_LOCKED_DQ_BY_GQA` pruning reduces smoke compile+verify+ABBA+3-step runtime from `423 s` to `~155 s` (`<< 420 s`), passes `SMOKE result: ok=True` with `step-1 |dL| <= 1e-4` and `inf_max_diff = 0.0`, and saves `~110 ms/step` on top of `gd_g1h128` (`3,647 ms/step -> ~3,537 ms/step`) at `1.2B`.
- **Expected Result**:
  - `SMOKE result: ok=True` in `~155 s` wall time (`< 420 s`);
  - `hd128_a2_verify` PASS across locked `dq + dkv + fwd` (`130M, 300M, 520M, 1.2B`, `inf_max_diff = 0.0`);
  - Combined `18L` `N=32K` `fwd+bwd` drops from `145.50 ms` (`gd_g1h128`) to `~92 ms` (`~1.58x` band-attention speedup), `step-1 |dLoss| <= 1e-4`.

NEXT STEP (Preflighted `7 pass, 0 fail` + CPU `train` & `grad_modes` Verified & Pre-Packed on Disk — Rule 3 & Host Note `#13`):
- **1. Combined Area A2 (`dq + dkv + fwd`) `1.2B` 4-Arm `(gd_g1h128, a2, a2, gd_g1h128)` 200-Step Timing & Self-Rerun Parity Run**:
  - `/workspace/sr53-a2-joint-v5-locked-parity200.tar.gz` (`sha256: 49bb4cceae4ff54968ebdd936dd63162028748301bafb44a8ad5aeeb04010391`, `INK_A2_PARITY_200=1`, `INK_MAX_STEPS=40`, `smoke=false`) — submit with `0 s` idle gap immediately upon `a2-joint-v5-locked-smoke` `ok=True`.
- **2. Wave-6 `dq` Follow-Up (`/tmp/sr53-wave6-lab/`)**:
  - `_bwd_dq_kernel_2cta_tmap_ev` (early `V[nn]` TMA prefetch `8` WGMMAs ahead, `0 B` spill) + `_bwd_dq_kernel_ws12_ov` (12-warp `gl.warp_specialize` `WG0` TMA producer + `WG1/WG2` dual consumers sharing `K`/`V` SMEM, `-50%` `K+V` TMA traffic, `0 B` spill).
