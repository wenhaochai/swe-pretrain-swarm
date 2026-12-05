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

ACTIVE (Combined Area A2 `dq + dkv + fwd` 4-Arm `(gd_g1h128, a2, a2, gd_g1h128)` x 200-Step Timing & Parity Run — Job 27 Queued, Submitted 2026-12-05T13:33Z):
- **Job**: `27` (`/.pumpkin/bin/sandboxctl status 27`, `smoke: false` — DO NOT WITHDRAW).
- **Branch**: `sr-53/a2-joint` (`#8ed854e` Combined Area A2 targeting `#10011f2` `#34/#35` `1.2B` 50% segment boundary step `29,986`).
- **Tarball**: `/workspace/sr53-a2-joint-v5-locked-parity200.tar.gz` (`sha256: 49bb4cceae4ff54968ebdd936dd63162028748301bafb44a8ad5aeeb04010391`, `smoke: false`, `INK_A2_PARITY_200=1`, `INK_MAX_STEPS=40`, exact same smoked kernels as `Job 26` per Rule 3 & Rule 10).
- **Hypothesis**:
  - Over 4 arms `(gd_g1h128, a2, a2, gd_g1h128)` x 200 steps from seed 0 on the same 8xH100 allocation, combined Area A2 (`dq_tmap_hp4 + s70_n4m32 + sr19_tma_ss_pipe_lag80_gqa4_w4`) lowers `1.2B` median step time by **`~105–120 ms/step`** (`~3,680 -> ~3,565 ms/step`, `~1.032x` full-model step speedup, `1.314x` 18L attention speedup), keeps `step-1 |dLoss| <= 1e-4` (`3.81e-6`), keeps `max |dLoss|` and `final |dLoss|` of `a2` vs `gd_g1h128` inside the `(gd_g1h128_0 vs gd_g1h128_1)` / `(a2_0 vs a2_1)` self-rerun spread, and passes full 495-session Flash dev `inference_mode` scoring (`ok=True`).
- **Expected Result**:
  - Full Rule 12(a)–(e) & Host `#13/#34/#35` acceptance on `1.2B` (`median_ms(a2) < median_ms(gd_g1h128)` by `~110 ms/step`, `step-1 |dL| <= 1e-4`, `max/final |dL|` inside ABBA self-rerun band, `ok=True` dev score, checkpoint/resume keys unchanged), ready for host merge into the live `1.2B` ladder at step `29,986` (`~14:10 ET` / `~19:10 UTC`).

NEXT STEP (Pre-Packed & Preflighted on Disk — `0 s` Idle Gap Ready):
- **1. Wave-6 Combined Area A2 Smoke (`dq` Wave-6/7 + `@sr-19` `pipe4_ov` `WRITE_LSE=False`)**:
  - `/workspace/sr53-a2-joint-w6-smoke.tar.gz` (`sha256: 1a000b80f86c768e4d7ee297ef9de7dc2a462fe3dcefdc5ffe937c1b9c60a0dc`, `smoke: true`) — integrates `@sr-19`'s 200-step-verified `pipe4_ov` (`745a3df65`, `-4.92 s` faster dev scoring) + zero-spill Wave-6 `dq` (`n_slots=264`, early-`V` prefetch, `ws12` 12-warp shared-KV, plus zero-spill `_bwd_dq_kernel_qshfl_k2v1`).
