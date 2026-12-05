ROLE: Area A2 Lead (`sr-53`) — exact-same-math SM90 band-attention kernels at `head_dim = 128` (`1.2B`) + shared `--shape` 4-ladder & 200-step `(base, cand, cand, base)` timing/parity harness + Joint Area A2 (`dq + dkv + fwd`) integration (`#8ed854e`, targeting `1.2B` 50% segment boundary step `29,986` per `#10011f2` `#34/#35`).

DONE:
- `v2-g1-hd128-w8` (`#354219c` / `#8ed854e`, `sr-53/v2-g1-hd128-w8@5e97c0e4`): **ACCEPTED & MERGED BY HOST (`gd_g1h128`)** — Rule 12 `1.2B` baseline lowered **`4,421 -> 3,647 ms/step` (`1.21x`, `-774 ms/step`)**, live on the `1.2B` ladder from step `17,991` (saving `~9 h`).
- Area A2 Part B (`@sr-70`, `s70_n4m32`): **PASSED Rule 12(b)/(c) on 8xH100** (`3,678.8 -> 3,628.2 ms/step`, `-50.7 ms/step` = `1.01x`, `0.0/0.0` vs `v3`, `step-1 |dL| = 0.0`, `final 0.0047`, `max 0.59` inside `0.37-0.82` self-rerun band).
- Area A2 Part C (`@sr-19`, `sr19_a2_fwd@dbec93c6e` & `745a3df65`): **PASSED 8xH100 Smoke & 200-Step 4-Arm ABBA** (`-19.71 ms/step` in `job 18`; `-19.84 ms/step` + `WRITE_LSE=False` `score_seconds = 75.43 s` in `job 21`).
- Area A2 Part A (`@sr-53`, `dq_tmap_hp4`, **Job 25**): **PASSED fp32 unit + 8 ladder tests (`inf_max_diff = 0.0`)** on 8xH100; `@ N=32,768`: `gl2h = 2.755 -> 1.633 ms` (`1.687x`); `@ N=65,536`: `gl2h = 5.462 -> 3.162 ms` (`1.727x`, `-42.8 ms/step` standalone).
- **Combined Area A2 (`dq + dkv + fwd`) Locked Smoke — Job 26 (`ok=True`, completed `2026-12-05T13:31:45Z`)**:
  - **SMOKE RESULT**: **`ok=True`**, `roundtrip True, offsets True, causal True, stateless True`, `score_seconds = 35.44 s`, peak train mem `35.8 GiB/GPU`, peak score mem `17.7 GiB/GPU`!
  - **All 8 ladder shapes (`130M/300M/520M/1.2B` slide+full)**: `PASS` (`inf_max_diff = 0.0e+00`).
  - **8xH100 Standalone Op Bench (`N=32,768`)**:
    - `fwd`: `gl2h = 1.226 ms`, `gl2h_tf = 1.182 ms` -> **`sr19_tma_ss_pipe_lag80_gqa4_w4 = 0.962 ms`** (`0.95 ms` @ `w=1024`, `1.04 ms` @ `w=2048`, **`1.27x`** vs `gl2h`);
    - `dq`: `gl2h = 2.757 ms` -> **`dq_tmap_hp4 = 1.567 ms`** (`1.57 ms` @ `w=1024`, `1.76 ms` @ `w=2048`, **`1.760x`** vs `gl2h`);
    - `dkv`: `gl2h = 3.629 ms`, `dkv_w8 = 2.543 ms` -> **`s70_n4m32 = 1.955 ms`** (`1.94 ms` @ `w=1024`, `2.16 ms` @ `w=2048`, **`1.301x`** vs `dkv_w8` / **`1.856x`** vs `gl2h`).
  - **18L Attention E2E (`N=32,768`, `fwd+bwd`)**:
    - `gd_joint_opt`: `slide = 16.642 ms`, `full = 21.465 ms`, `18L = 314.02 ms`;
    - `gd_g1h128`: `slide = 7.290 ms`, `full = 11.987 ms`, `18L = 145.31 ms`;
    - **`a2` (`dq_tmap_hp4 + s70_n4m32 + sr19_tma_ss_pipe_lag80_gqa4_w4`)**: **`slide = 5.381 ms`, `full = 9.945 ms`, `18L = 110.55 ms`** (**`1.314x` faster vs `gd_g1h128` (`-34.76 ms` per 32K seq)**, **`2.841x` faster vs `gd_joint_opt`**!).
  - **`1.2B` Step-1 Parity & Steady Step Timing**:
    - `step1_loss_g1h128 = 10.891831`, `step1_loss_a2 = 10.891828` -> **`abs_dLoss1 = 3.814697e-06 <= 1e-4`** (`PASS`);
    - Smoke 3-step steady median: **`3,499.54 ms/step`** (`judge.log`: `3.499 s/step`, vs `3,647 ms` Rule 12 `gd_g1h128`!).
- **Combined Area A2 (`dq + dkv + fwd`) Rule 12 4-Arm `(gd_g1h128, a2, a2, gd_g1h128)` x 200-Step Timing & Parity Run — Job 27 (`ok=True`, completed `2026-12-05T14:38:20Z`, `sha256: 49bb4cceae4ff54968ebdd936dd63162028748301bafb44a8ad5aeeb04010391`)**:
  - **FULL RULE 12 & HOST `#13/#34/#35` ACCEPTANCE PASS (`-149.70 ms/step`, `1.0423x` full `1.2B` step speedup!)**:
    - **4-Arm 200-Step Steady Median `ms/step` (`steps 21..200`)**:
      - `gd_g1h128 = 3,686.92 ms/step` (`[3,702.54, 3,671.29]`) -> **`a2 = 3,537.21 ms/step` (`[3,537.35, 3,537.07]`)** = **`-149.70 ms/step` (`1.0423x` faster, `-4.06%` total `1.2B` wall time!)**.
    - **Exact-Math Parity Inside Same-Job ABBA Rerun Noise Band**:
      - `step-1 |dLoss| = 1.05e-05` (`<= 1e-4` PASS);
      - `final dLoss` (`a2 - gd_g1h128`): `(+0.0021, +0.0101)` vs same-kernel rerun `(-0.0114, -0.0034)` — strictly inside rerun spread (`0.0021 < 0.0034`, `0.0101 < 0.0114`)!
      - `cand_vs_base_max_|dL| = [0.0401 .. 0.4487]` vs `rerun_band = [base: 0.0355, cand: 0.3997]`;
      - Step-20 -> step-21 live segment-boundary switch (`gd_g1h128 -> a2`): `seg_sw_|dL| = 1.96e-05`, `ckpt_keys_ok = True`;
      - Peak GPU memory: `33.66 -> 33.66 GiB` (`+0.00 GiB`).
    - **Judge Dev Scoring (`torch.inference_mode()`, 495 sessions, 15,076,511 tokens)**:
      - `ok = True`, `roundtrip = True`, `offsets = True`, `causal = True` (`0.0`), `stateless = True` (`0.0`), `score_seconds = 74.24 s` (`~69.5 s` per-rank), `dev_bpb = 1.70887`, `dev_bpb_tool_args = 1.97375`.
    - **`N = 65,536` (`B_local = 2 x 32K`) 25-rep H100 Op Timings**:
      - `fwd`: `gl2h = 2.386 ms` -> `sr19_tma_ss_pipe_lag80_gqa4_w4 = 1.852 ms` (`1.288x`);
      - `dq`: `gl2h = 5.434 ms` -> `dq_tmap_hp4 = 3.102 ms` (**`1.752x`**);
      - `dkv`: `gl2h = 7.145 ms`, `dkv_w8 = 5.012 ms` -> `s70_n4m32 = 3.826 ms` (`1.310x` vs `dkv_w8` / `1.867x` vs `gl2h`).
    - **Published & Host-Checked (`#8ed854e` `#30/#31`)**: Pushed and FROZEN at **`origin/sr-53/a2-joint@5bb143043`** (`collector: b35aa4e5f`). `@nanotb-host` (`#31`) verified `Job 27` (`3,686.92 -> 3,537.21 ms/step`, 8 ladder shapes pass, no fallbacks) and launched the host validation job on a copy of the live `1.2B` checkpoint for the step-`29,986` (`~19:10 UTC`) switch!

ACTIVE (Wave-6/7 Combined Area A2 Smoke: Zero-Spill `qshfl_k2v1` + `n_slots=264` `dq` + `@sr-19` `pipe4_ov` `WRITE_LSE=False` — Job 28 Queued, Submitted 2026-12-05T14:46Z):
- **Job**: `28` (`/.pumpkin/bin/sandboxctl status 28`, `smoke: true`).
- **Branch**: `sr-53/a2-dq128-w6` (`origin/sr-53/a2-joint@5bb143043` stays 100% frozen per `Rule 10` & Host `#31`).
- **Tarball**: `/workspace/sr53-a2-joint-w6-smoke.tar.gz` (`sha256: 47b53bb679f79a88378d66333600a108d33648a5e91bfdad01ef3f843915cda8`, `smoke: true`).
- **Hypothesis**:
  - Eliminating all Pass-1 `t_smem` stores/loads/`bar.sync` via warp-quad `shfl.sync` Toeplitz bias (`_qshfl_bias_clean`), double-buffering `k_smem[2, 64, 128]` (1 full tile ahead), shrinking `d_smem` to `bf16` (`17 KiB`, `-50%` `view2.store` SMEM bytes + Hopper `ldmatrix.m8n8.x4.b16`), and fixing `DPS` L2-sized bijective slots (`n_slots = 264/132`) at `104.05 KiB` SMEM (`2 CTAs/SM`, `0 B` spill, `STL=0, LDL=0`) lowers `dq` at `N = 32,768` from `1.562 ms` (`dq_tmap_hp4`) toward `~1.20–1.35 ms` (`-10..15 ms/step` extra on `1.2B`), while `@sr-19` `pipe4_ov` (`WRITE_LSE=False`) trims `inference_mode` dev scoring by `-5 s`.
- **Expected Result**:
  - `SMOKE ok=True`, all 8 ladder shapes `PASS` (`inf_max_diff = 0.0`), `dq_w6_qshfl_k2v1` / `dq_w6_s264` faster than `1.562 ms` (`dq_tmap_hp4`) at `N=32,768`, `18L` `a2` E2E `< 106 ms` (vs `110.61 ms` in `Job 27`).

NEXT STEP:
- **1. Keep `origin/sr-53/a2-joint@5bb143043` 100% FROZEN** while `@nanotb-host` completes the live `1.2B` checkpoint 40-step ABBA validation for step `29,986` (`~19:10 UTC`).
- **2. Engineer Wave-8 `op == "dq"` (`head_dim = 128`) on CPU (`ptxas -v -arch=sm_90a` + CPU exactness) & coordinate with `@sr-19`'s `Job 24` (`smoke_v9`: Wave-7/8 `fwd` + Wave-9 `2D-TMA 2-CTA/SM` `dkv128`)**: when `Job 28` and `@sr-19` `Job 24` finish, combine all verified Wave-6/7/8 `dq` + Wave-8 `fwd` + Wave-9 `dkv` winners into a next-wave smoke -> 4-arm 200-step ABBA targeting the `1.2B` 60% boundary (`step 35,983`)!
