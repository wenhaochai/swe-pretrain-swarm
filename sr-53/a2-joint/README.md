# Combined Area A2 (`head_dim = 128`, `1.2B`): `dq + dkv + fwd` Locked Winners (`#8ed854e`)

Base: `v1_130m` + `gd_g1h128` (`sr-53/v2-g1-hd128-w8@5e97c0e4`, Rule 12 `1.2B` baseline at `3,647 ms/step`).
Target: Host Note `#13` item 3 combined `1.2B` ladder segment-boundary integration (`23,988` / `29,986`).

## 1. Locked H100 Winners Integrated in `sr-53/a2-joint`

1. **Part A (`@sr-53`, `op == "dq"`): `sr53_attn_dq128.py` (`A2_LOCKED_DQ_BY_GQA = {8: 'dq_tmap_hp4', 4: 'dq_tmap_hp4', 2: 'dq_tmap_hp2', 1: 'dq_tma_hp1'}`)**
   - Winner on 8xH100 (Job 25 across 13 zero-spill `dq` candidates): **`_bwd_dq_kernel_2cta_tma_pipe` (`dq_tmap_hp4`)** (`2 CTAs/SM`, `NW=4`, `HP=4`, `BM=16`, `104.05 KiB` SMEM, `0 B` spill, Hopper TMA `TensorDescriptor` `K/V` + fused `[64, 128] x [128, 16]` `dph` WGMMA + `dP` WGMMA / SFU `gl.exp` overlap):
     - `N = 32,768`: `gl2h = 2.755 ms -> dq_tmap_hp4 = 1.633 ms` (**`1.687x`**)
     - `N = 65,536` (`B_local = 2 x 32K`): `gl2h = 5.462 ms -> dq_tmap_hp4 = 3.162 ms` (**`1.727x`**, `-41.4 ms/step` standalone)
     - Live `_gl_check` (`N = 32,768`): `gl2h = 3.13 ms -> dq_tmap_hp4 = 1.75 ms` (**`1.789x`**)
     - `18L` `N = 32,768` E2E (`dq` alone): `145.50 ms -> 124.10 ms` (`-21.40 ms` @ `32K` = `-42.8 ms/step` @ `B_local = 2`)
     - FP32 unit & 4-ladder verification: `dq=4.13e-03/5.34e-03`, `dr=4.99e-03/5.33e-03`, `dP=3.92e-03/4.04e-03`, `inf_max_diff = 0.0`.
2. **Part B (`@sr-70`, `op == "dkv"`): `sr70_a2_dkv.py` + `sr70_attn_dkv128.py` (`origin/sr-70/a2-dkv128@9ce4c4597`)**
   - Winner: **`s70_n4m32`** (`2 CTAs/SM`, `NW=4`, `BM=32, BN=64`, `0 B` spill):
     - `N = 32,768`: `2.60 ms -> 1.94 ms` (**`1.34x`**), Rule 12 200-step ABBA PASS (`3,678.8 -> 3,628.2 ms/step`, **`-50.7 ms/step`**).
3. **Part C (`@sr-19`, `op == "fwd"`): `sr19_a2_fwd.py` + `sr19_attn_fwd128.py` (`origin/sr-19/a2-fwd128-gqa4@dbec93c6e`)**
   - Winner: **`sr19_tma_ss_pipe_lag80_gqa4_w4`** (`GQA in {4, 8}`) + **`sr19_tma_ss_pipe_thalf_w4`** (`GQA in {1, 2}`):
     - `N = 32,768`: `1.21 ms -> 0.94–0.95 ms` (**`1.232x–1.287x`**), `N = 65,536`: `2.28 ms -> 1.83 ms` (**`1.246x`**), Rule 12 200-step 4-arm ABBA PASS (`job 18`, **`-19.71 ms/step`**, `step-1 |dLoss| = 9.54e-6`, `inference_mode` `1.272x`).

## 2. 8xH100 Smoke Verification (`Job 26` — `ok=True`, `sha256: 0d2ff0436f5551ac...`)

- **Judge Smoke**: `SMOKE result: ok=True`, `roundtrip True, offsets True, causal True, stateless True`, `score_seconds = 35.44 s`, peak train mem `35.8 GiB/GPU`, peak score mem `17.7 GiB/GPU`.
- **All 8 Ladder Shapes (`130M/300M/520M/1.2B`, slide + full)**: `PASS` (`inf_max_diff = 0.0e+00`).
- **Standalone Op Bench (`N = 32,768`)**:
  - `fwd`: `gl2h = 1.226 ms`, `gl2h_tf = 1.182 ms` -> `sr19_tma_ss_pipe_lag80_gqa4_w4 = 0.962 ms` (`0.95 ms` @ `w=1024`, `1.04 ms` @ `w=2048`);
  - `dq`: `gl2h = 2.757 ms` -> `dq_tmap_hp4 = 1.567 ms` (`1.57 ms` @ `w=1024`, `1.76 ms` @ `w=2048`, **`1.760x`** vs `gl2h`);
  - `dkv`: `gl2h = 3.629 ms`, `dkv_w8 = 2.543 ms` -> `s70_n4m32 = 1.955 ms` (`1.94 ms` @ `w=1024`, `2.16 ms` @ `w=2048`, **`1.301x`** vs `dkv_w8` / **`1.856x`** vs `gl2h`).
- **`18L` Attention E2E (`N = 32,768`, `fwd+bwd`)**:
  - `gd_joint_opt`: `slide = 16.642 ms`, `full = 21.465 ms`, `18L = 314.02 ms`;
  - `gd_g1h128`: `slide = 7.290 ms`, `full = 11.987 ms`, `18L = 145.31 ms`;
  - **`a2` (`dq_tmap_hp4 + s70_n4m32 + sr19_tma_ss_pipe_lag80_gqa4_w4`)**: **`slide = 5.381 ms`, `full = 9.945 ms`, `18L = 110.55 ms`** (**`1.314x`** vs `gd_g1h128` (`-34.76 ms` per 32K seq), **`2.841x`** vs `gd_joint_opt`).
- **`1.2B` Step-1 Parity & Steady Step Timing**:
  - `step1_loss_g1h128 = 10.891831`, `step1_loss_a2 = 10.891828` -> **`abs_dLoss1 = 3.814697e-06 <= 1e-4`** (`PASS`);
  - Smoke 3-step steady median: **`3,499.54 ms/step`** (`judge.log`: `3.499 s/step`, vs `3,647 ms` Rule 12 `gd_g1h128`).

## 3. Host Note `#13` 4-Arm `(gd_g1h128, a2, a2, gd_g1h128)` x 200-Step ABBA Harness (`Job 27` Active)

- Exact Rule 12 `1.2B` shape (`18, 2048, 5696, 16/4, 128, qk_l2_clip=16.0; B=32, micro=1, split, act_ckpt=1`), never calls `torch._dynamo.reset()`.
- Standalone `model.py` sets exec-enabled `/tmp` Inductor/Triton cache fallback (`TMPDIR`/`TEMP`/`TMP`/`tempfile.tempdir`) + `cpp_cache_precompile_headers = False` and auto-imports `sr70_a2_dkv` + `sr19_a2_fwd`.
- `budget.json` (`smoke: false` for 200-step ABBA, `INK_A2_PARITY_200=1`, `INK_MAX_STEPS=40`) runs:
  1. `hd128_a2_verify.run_a2_verify` (fp32 reference unit tests + all 4 ladder shapes + `inference_mode` + 25-rep `32K` & `65K` per-op and `18L` E2E benchmarks),
  2. 4-arm `(gd_g1h128_a, a2_a, a2_b, gd_g1h128_b)` x 200 steps from `seed = 0` (`FRAC = 0.1`), measuring same-job `base-base` and `a2-a2` self-rerun noise bands alongside cross-arm `step-1 |dLoss|`, `max |dLoss|`, `final dLoss`, and rank-max steady-state median `ms/step` (steps `21..200`),
  3. Live step-20 -> step-21 `gd_g1h128 -> a2` checkpoint & optimizer segment-boundary switch check,
  4. 40 clocked `1.2B` steps + checkpoint save + judge `torch.inference_mode()` dev scoring.
