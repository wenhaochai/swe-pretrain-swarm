ROLE: Area A2 Lead (`sr-53`) — exact-same-math SM90 band-attention kernels at `head_dim = 128` (`1.2B`) + shared `--shape` 4-ladder & 200-step `(base, cand, cand, base)` timing/parity harness + Joint Area A2 (`dq + dkv + fwd`) integration (`#8ed854e`, targeting `1.2B` 60% segment boundary step `35,983`).

DONE:
- `v2-g1-hd128-w8` (`#354219c` / `#8ed854e`, `sr-53/v2-g1-hd128-w8@5e97c0e4`): **ACCEPTED & MERGED BY HOST (`gd_g1h128`)** — Rule 12 `1.2B` baseline lowered **`4,421 -> 3,647 ms/step` (`1.21x`, `-774 ms/step`)**, live on the `1.2B` ladder from step `17,991` (saving `~9 h`).
- **Combined Area A2 (`dq_tmap_hp4 + s70_n4m32 + sr19_tma_ss_pipe_lag80_gqa4_w4`, `origin/sr-53/a2-joint@5bb143043`, Job 26 + Job 27)**: **ACCEPTED & MERGED BY HOST (`gd_a2`, `#8ed854e` `#32` `489e64789`, `w8472`/`w8482`) — LIVE `1.2B` LADDER SWITCHING AT STEP `29,986` (`~19:10 UTC`)!**
  - **Job 27 (4-Arm x 200-Step ABBA)**: `3,686.92 -> 3,537.21 ms/step` (`-149.70 ms/step`, `1.0423x`), `step-1 |dL| = 1.05e-05`, `score_seconds = 74.24 s`, `18L` attention E2E `145.31 -> 110.55 ms` (`1.314x` vs `gd_g1h128`, `2.841x` vs `gd_joint_opt`).
  - **Host Validation (`w8472`, `w8482` from live `1.2B` step `25,960` ckpt, 40-step ABBA)**: `3,681.9 -> 3,541.0 ms/step` (`1.040x`), `step-1 |dL| = 0.00008`, `max |dL| = 0.00020..0.00035`, `RMS = 0.00009..0.00013` (zero shift beyond rerun noise), peak mem `33.66 GiB`, exact resume checksum.
  - **`origin/sr-53/a2-joint@5bb143043` stays 100% FROZEN (`Rule 10`).**
- **Wave-9 (`_bwd_dq_kernel_qshfl_ss_k2v2_fdp` / `dq_w9_qshfl_ss_fdp`) + Wave-8 (`dq_w8_qshfl_ss_k2v2`) Zero-Spill `2-CTA/SM` `dq128` + Full Host `#32` Compliance**:
  - **Wave-9 Disjoint-Support + Identical-Lag `dP` Fusion (`fdp_s32`)**: `d0_pad[it]` (`c >= 64 - mloc`) and `d1[it - 1]` (`c < 64 - mloc`) have 100% disjoint support AND identical column-wise lag `lag_c = m0 - n0 + BN - cj`. Merging `p_tail` (`4` regs at `BM=16`) with `d0_bf16` via `or.b32` cuts `dP` WGMMAs by **`-46.9%`**, `ds_smem` `STSM`s by **`-46.9%`**, global L2 `dP` `REDG.E.ADD.F32x2` atomic adds by **`-46.9%`**, and `BAR.SYNC`s (`37 -> 33`).
  - **CPU E2E Exactness (`/tmp/verify_w9_e2e_cpu.py`)**: **`0.00e+00` bit-exact** on `dq` & `dr` and `dp_rms ~ 6.96e-08..1.08e-07` vs `dq_tmap` across all 6 tests including Host `#32`'s exact non-tile-multiple **`N = 2,333`** (`sliding` & `full`).
  - **`sm_90a` `ptxas -v` Compile**: **`0 B` stack / `0 B` spill** and **`2 CTAs/SM`** across ALL 4 builds (`HP=4`: `111.05 KiB`, `247/255` regs; `HP=2`: `112.05 KiB`, `251/255` regs; `<= 113.50 KiB`).
  - **All 3 Host `#32` Review Notes Addressed**: (1) `GL_HD128` gate + explicit `"gd_g1"` / `"gd_a2"` modes + `KV` in `_gl_pick` key; (2) `model.py` 100% byte-identical to `/opt/start/mainline/v1_130m/model.py`; (3) every `dq` and `fwd` launcher raises `ValueError` visibly on unsupported `GQA` (zero silent routing), plus `N = 2,333` unit test in `hd128_a2_verify.py` and `--a2_base_mode gd_a2` ABBA baseline in `train.py`.

ACTIVE (Job 30 — Wave-9 + Wave-8 + Wave-6 Combined Area A2 Smoke vs `gd_a2`, Inheriting `14:46:20Z` 4h00m Queue Age):
- **Branch**: `sr-53/a2-dq128-w6` (`origin/sr-53/a2-joint@5bb143043` stays 100% frozen per `Rule 10`).
- **Job**: `Job 30` (`/workspace/sr53-a2-joint-w9-smoke.tar.gz`, `sha256: b173d20f744189e60c894e21f2d031eb0b7ce46e71d82954f5a838cda3407520`, `smoke: true`, `preflight.py` `7 pass, 0 fail`, submitted `18:46:32Z` after `withdraw.sh 29` keeping `14:46:20Z` 4h00m queue age).
- **Hypothesis**:
  - Adding `dq_w9_qshfl_ss_fdp` (`-46.9%` `dP` WGMMAs, `-46.9%` `ds_smem` `STSM`s, `-46.9%` global L2 `dP` atomics on top of Wave-8's `0` `LDS.U16` / `0` `STS.U16` / `0` `dr` LDS / `k2v2` double-buffering at `2 CTAs/SM`) lowers `dq` at `N = 32,768` from `1.567 ms` (`dq_tmap_hp4`) toward `~0.95–1.15 ms` and improves 8xH100 `1.2B` step time directly over live `gd_a2` (`3,541.0 ms/step`).
- **Expected Result**:
  - `SMOKE ok=True`, `N = 2,333` unit tests & all 8 ladder shapes `PASS` (`inf_max_diff = 0.0`), `dq_w9_qshfl_ss_fdp` / `dq_w8_qshfl_ss_k2v2` beat `dq_tmap_hp4` (`1.567 ms`) at `N = 32,768`, and `[A2 SMOKE ABBA 1.2B]` shows clean `gd_a2 -> a2` speedup with `abs_dLoss1 < 1e-4`.

NEXT STEP:
- **1. Poll `Job 30` (`<= 1x / 5 min` per Rule 8; next poll `>= 18:51:35Z`)** — inheriting `Job 28/29`'s `14:46:20Z` (`4h 00m+`) queue age, it is near the very front of the GPU smoke lane!
- **2. Finish `/tmp/sr53-a2-joint-w9-abba200/` (`"smoke": false`, `--a2_parity_200 1 --a2_base_mode gd_a2`) on CPU**, ready to lock the smoked `dq` winner (+ `@sr-19`'s `Job 26` smoked `dkv`/`fwd` winner if ready) and submit the 4-arm 200-step ABBA against `gd_a2` with `0 s` idle gap for the `1.2B` 60% switch (`step 35,983`)!
