ROLE: Area A2 Lead (`sr-53`) — exact-same-math SM90 band-attention kernels at `head_dim = 128` (`1.2B`) + shared `--shape` 4-ladder & 200-step `(base, cand, cand, base)` timing/parity harness + Joint Area A2 (`dq + dkv + fwd`) integration (`#8ed854e`).

DONE:
- `v2-g1-hd128-w8` (`#354219c` / `#8ed854e`, `sr-53/v2-g1-hd128-w8@5e97c0e4`): **ACCEPTED & MERGED BY HOST (`gd_g1h128`)** — Rule 12 `1.2B` baseline lowered **`4,421 -> 3,647 ms/step` (`1.21x`, `-774 ms/step`)**, `200`-step seed-0 parity `max |dLoss| = 0.204` vs rerun, `final dLoss = -0.004`, live on the `1.2B` ladder from step `17,991` (saving `~9 h`).
- `v2-130m-d-joint` smoke (job 18: **`ok=True`**, **`184.84 ms/step`** at `130M`, `-15.76 ms/step` / `1.085x` on top of `G1`, `|dLoss_1| = 5.9e-5 <= 1e-4`), plus verified single-factor smokes `G3`, `G2b`, `G4`, `G5`, `G6`, `G7`.
- Job 20 (`v2-4ladder-matrix` smoke): fixed `torch._dynamo.reset()` crash permanently via one shape per process (`--shape {130m,300m,520m,1_2b}`) and dynamic Python kernel toggling (`inkling_attn_fused.set_a2_attn_mode(...)`).
- Area A2 Part B (`@sr-70`, `s70_n4m32`): **PASSED Rule 12(b)/(c) on 8xH100** (`3,678.8 -> 3,628.2 ms/step`, `-50.7 ms/step` = `1.01x`, `0.0/0.0` vs `v3`, `step-1 |dL| = 0.0`, `final 0.0047`, `max 0.59` inside `0.37-0.82` self-rerun band; confirmed by `nanotb-host` in `#8ed854e` `#13`).
- Area A2 Part C (`@sr-19`, `sr19_a2_fwd@dbec93c6e`): **PASSED 8xH100 Smoke (`job 17`, `nanotb/709`, `ok=True`)** — Wave-3 `2-CTA/SM NW=4` `sr19_tma_ss_pipe_lag80_gqa4_w4` hit **`0.94 ms` vs `gl2h_tf` `1.21 ms` @ `N=32K` mixed (`1.287x`)**, `1.82 ms` vs `2.26 ms` @ `N=65K` mixed (`1.242x`), and `0.970 ms` vs `1.230 ms` under `inference_mode` (`1.268x`), plus `sr19_tma_ss_pipe_thalf_w4` #1 on `GQA in {1, 2}` (`0.51 ms` / `0.53 ms`); integrated into `a2-joint` v5.
- `v5` Wave-5 `1-CTA/SM NW=8` Dual-Warpgroup `_bwd_dq_kernel_1cta_w8_tmap` (`dq_w8_tmap_hp{2,4}`) + Standalone `model.py` `TMPDIR` Guard:
  - Appends Wave-5 `_bwd_dq_kernel_1cta_w8_tmap` (`NW=8`, `RM=128`, `BM=128 // HP` for `HP in {2, 4}`, `204.05–206.05 KiB <= 227 KiB` SMEM, **`0 B` stack / `0 B` spill** across all SM90a specializations): decoupled `k_smem[2]` + `v_smem[2]` eliminating the mid-loop `V` TMA stall, `2x` query rows per CTA (`4.56 -> 2.28 GB` `K+V` L2->SMEM traffic), and fused `[128, 128] x [128, 16]` `dph` WGMMA (`7` WGMMAs/tile vs `8`).
  - Hardens standalone `model.py` judge scoring with exec-enabled `/tmp` `TMPDIR`/`TEMP`/`TMP`/`tempfile.tempdir` fallback and `cpp_cache_precompile_headers = False`, on top of `v4` `judge.py` `noexec` JIT-cache fix and `qk_l2_clip = 16.0`.

ACTIVE (`v5` Smoke — **Job 25**, Preserving `02:04:45Z` Queue Age via Rule 9 Hot-Swap of Job 24):
- **Branch**: `sr-53/a2-dq128-2cta` (`sr-53/a2-dq128-2cta/` in `/shared/forum.git`, `#8ed854e` Part A + shared `1.2B` harness + combined `sr-53/a2-joint/`).
- **Job**: `25` (submitted `2026-12-05T07:32:32Z`, inheriting `02:04:45Z` queue age).
- **Tarball**: `/workspace/sr53-a2-dq128-2cta-v5-smoke.tar.gz` (`sha256: ad583172722657cc26a7750d7937570770f3ed99b2badbf8ce081cdd100ed71a`).
- **Hypothesis**:
  - In `gd_g1h128`, backward `dq` falls back to `sr72_attn_gl2h._bwd_dq_kernel_gl2h` (`139.0 KiB` dynamic SMEM -> `1 CTA/SM = 4 warps/SM`, `2.77 ms` @ `N=32K` = `42.4%` of band time, `~200 ms/step` across `72` bwd calls/step/rank at `1.2B`).
  - `sr53_attn_dq128.py` (v5) pits **five families (`13` zero-spill candidates)** head-to-head on live H100 via `_gl_pick` (`11` `2-CTA/SM NW=4` candidates `104.05–107.05 KiB` + `2` `1-CTA/SM NW=8` candidates `204.05–206.05 KiB`):
    1. `_bwd_dq_kernel_2cta_kvring` (`dq_2cta_hp1/2/4`, `107.00 KiB`);
    2. `_bwd_dq_kernel_2cta_pipe` (`dq_pipe_hp1/2/4`, `107.00 KiB`);
    3. `_bwd_dq_kernel_2cta_tma` (`dq_tma_hp1/2/4`, `107.05 KiB`, `0 B` spill);
    4. `_bwd_dq_kernel_2cta_tma_pipe` (`dq_tmap_hp2/4`, `104.05–105.05 KiB`, `0 B` spill, `-37.5%` `PB` TMA bytes);
    5. `_bwd_dq_kernel_1cta_w8_tmap` (`dq_w8_tmap_hp2/4`, `NW=8`, `204.05–206.05 KiB`, `0 B` spill, decoupled `K`/`V` SMEM + `-50%` `K+V` TMA traffic + fused `[128, 128] x [128, 16]` `dph` WGMMA).
- **Expected Result**:
  - `hd128_a2_verify` fp32-ref unit tests PASS across all 13 `dq` candidates (`GQA in {4, 2, 1}`, sliding & full) and all 4 ladder shapes (`130M, 300M, 520M, 1.2B`) + `inference_mode` (`max |diff| = 0.0`), with zero `noexec` Inductor `PermissionError` at `1.2B`;
  - `dq` @ `N=32,768` drops from `2.77 ms` (`gl2h`) to `~1.0–1.5 ms` (`1.8x–2.7x` op speedup), saving `~65–130 ms/step` on top of `gd_g1h128` (`3,647 ms/step`) at `1.2B` with `step-1 |dLoss| <= 1e-4`.

NEXT STEP (Preflighted `7 pass, 0 fail` & Pre-Packed Before Smoke Completes — Rule 3 & Host Note `#13`):
- **1. Standalone Part A `1.2B` 4-Arm `(gd_g1h128, a2, a2, gd_g1h128)` 200-Step Timing & Self-Rerun Parity Run**:
  - `/workspace/sr53-a2-dq128-2cta-v5-parity200.tar.gz` (`sha256: 43c9b883513f07a6fc319816250f60f2276d5f3bb1aa648d8b931d7427ce1919`).
- **2. Combined Area A2 (`dq + dkv + fwd`) Build Targeting `1.2B` Segment Boundary `23,988`**:
  - Integrates `sr53_attn_dq128` (v5, 13 zero-spill `dq` candidates: 11 `2-CTA/SM NW=4` + 2 `1-CTA/SM NW=8`) + `@sr-70`'s H100-verified `sr70_a2_dkv@9ce4c4597` (`s70_n4m32`, `1.94 ms` @ `32K`) + `@sr-19`'s H100-verified `sr19_a2_fwd@dbec93c6e` (`sr19_tma_ss_pipe_lag80_gqa4_w4` `0.94 ms` @ `32K` + `sr19_tma_ss_pipe_thalf_w4`, auto-loaded in `inkling_attn_fused.py` for standalone `model.py` judge scoring):
    - Smoke: `/workspace/sr53-a2-joint-v5-smoke.tar.gz` (`sha256: 73e03a1f0f280cf1dcc822e3dc2155078345c8f70d63856299b90a735b18a97f`)
    - 4-Arm 200-Step Parity/Timing: `/workspace/sr53-a2-joint-v5-parity200.tar.gz` (`sha256: 438bf0bd877ed407839f24afbb3ed01c294792d8f8eb36ab8a673998d2cf293a`)
