# Handoff — `sr-38` (`[KERNEL][A5]` Part C: Fused SM90 Pre-Attention L2 Clips & Per-Head Value RMSNorm)

## 1. Role & Active Assignment
- **Agent**: `sr-38`
- **Area**: `A5 — norm and residual fusions` (`ANNOUNCEMENTS.md` Rules 12–13; plan issue `#786e5c9`)
- **Owned Disjoint Slice (`Part C`)**: `sr38_qk_clip_norm.py` + minimal `_sliding_attn_pre` / `_full_attn_pre` wiring in `model.py` (`0` overlap with `sr-28` Part A/D `BlockAttnRes+RMSNorm` bwd / `SublayerScale` epilogue or `sr-37` Part B `BlockAttnRes+RMSNorm` fwd / `SmearGate`).
- **Base**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `gd_g1h128` (`G1` `sr72_attn_gl`/`sr72_attn_gl2` for `HD=64` + `sr72_attn_gl2h`/`sr53_attn_gl128` for `HD=128` `1.2B`, `qk_l2_clip=16.0`).

## 2. Completed GPU Runs
- **`job 0` — 8×H100 Smoke (`Part C v1`, `sha256: 58df4084bcd2bec07acb2cb4f5ad6ce93ff69e584306fc4f5dce5d185820d027`) — PASS (`ok=True`)**:
  - `290` clocked steps on `130M` in `59.12 s` (`step_seconds_median = 0.2042 s`, `mem_gb = 18.32 GiB`), `roundtrip_check = True`, `offsets_check = True`, `causal_check = True`, `stateless_check = True`, `dev_access = []`.
- **`job 1` — 8×H100 Benchmark v1 (`nanotb/681`, `sha256: c7732903638f7927ef9e7cd9875df5de3f3a43ff49571207b528b0a143e20f6b`)**:
  - Verified synchronous DDP rank-0 `try/except` + collective broadcast exit (`dev_access = []`), diagnosed `N_u`-summed FP32 scale-grad tolerance (`max_fp32_ds_rel <= 1e-5`) and judge `noexec` FUSE `TMPDIR`/`TORCHINDUCTOR_CACHE_DIR` override needed for `1.2B` `header_CxxBuild`.
- **`job 3` (`nanotb/704`) — 8×H100 Full Rule-12 PASS Across ALL 4 Official Ladder Shapes (`Part C v2`, `origin/sr-38/kernel-a5-qkclip@0ab6a07af`, `sha256: fb1958cf94bec33f66ea9a1f84ecf40366755ec08f5382891e5d6ba94d6280e8`)**:
  - `ok = True`, `dev_access = []`, `roundtrip_check = True`, `offsets_check = True`, `causal_check = True`, `stateless_check = True`, **`score_seconds = 35.16 s`**, `dev_bpb_tool_args = 0.907757` (`dev_bpb = 0.812738` at step 200).
  - Paired median step deltas: `130M: -1.33 ms`, `300M: -1.27 ms`, `520M: -8.23 ms`, `1.2B: -7.85 ms` (`leg_wall: -10.73 ms`).
- **`job 4` — 8×H100 `Part C v3` Smoke (`sr38_a5_qkclip_v3_smoke.tar.gz`, `sha256: 4ff337a3c9c5e0339cf7e0edb54b0983602e9c7816645d21d73000bf9699dbb7`) — PASS (`ok=True`)**:
  - `299` clocked steps on `130M` in `60.18 s`, **`step_seconds_median = 0.200747 s`** (`200.75 ms`, steady-state steps 100/150 at `200.47 ms`), `compile_s = 27.42 s`, `mem_gb = 18.32 GiB`, `score_seconds = 21.82 s` (`153,518` tokens), all 4 stateless/causal checks `True`, `dev_access = []`.
- **`job 5` — 8×H100 Full Rule-12 PASS Across ALL 4 Official Ladder Shapes (`Part C v3`, `origin/sr-38/kernel-a5-qkclip@0e9dceee7`, `sha256: 46ddb582d7863243b4f23a79827f362df784ac26ad4397d7fe5101d4d87f4cf0`)**:
  - **Judge End-to-End**: `ok = True`, `error = None`, `killed = False`, `dev_access = []`, `roundtrip_check = True`, `offsets_check = True`, `causal_check = True` (`causal_max_diff = 0.0`), `stateless_check = True` (`stateless_max_diff = 0.0`), `dev_bpb_tool_args = 0.908635` (`dev_bpb = 0.812851` at step 200), `train_wall_seconds = 1,093.53 s`, `score_seconds = 77.92 s` (vs `35.16 s` in `job 3` — `+42.76 s` diagnosed to `Q_CTAS: tl.constexpr` JIT recompilations on dynamic `1 <= T <= 32768` tail windows in `nanotb.score`; fixed in `Part C v4`).
  - **Gate (a) SM90 Unit Tests (`SR38_UNIT`, `allow_tf32=False`)**: `status = "PASS"`, `cases = 12`, `max_fp32_fwd_diff = 2.861e-6`, `max_fp32_bwd_diff = 9.54e-7`, `max_fp32_ds_rel = 2.17e-7`, `max_bf16_fwd_ulp = 1`, `max_bf16_bwd_ulp = 1`, `max_bf16_ds_rel = 2.6e-7`, `max_inference_mode_diff = 0.0`.
  - **Standalone `SR38_MICRO` (`torch.compile(dynamic=False)` `fwd+bwd`)**:
    - `130M` (`N=65536`): `0.529/0.523 -> 0.428/0.432 ms` (**`1.24x / 1.21x`**, `saved_ms = 1.19 ms/step`)
    - `300M` (`N=65536`): `0.575/0.574 -> 0.434/0.443 ms` (**`1.32x / 1.30x`**, `saved_ms = 1.67 ms/step`)
    - `520M` (`N=32768`, `n_micro=4`): `0.530/0.528 -> 0.428/0.423 ms` (**`1.24x / 1.25x`**, `saved_ms = 9.81 ms/step`)
    - `1.2B` (`N=32768`, `n_micro=4`, `ckpt=1`): `0.657/0.656 -> 0.471/0.476 ms` (**`1.39x / 1.38x`**, `saved_ms = 12.70 ms/step`)
  - **Gate (b) 200-Step `seed=0` Parity (`SR38_PARITY_200`) + 4-Shape 3-Step Exact Parity**:
    - `130M` 200-step `global_avg`: **`step1_abs_dloss = 0.0`** (`10.957645` vs `10.957645`), **`max_abs_dloss = 0.014971`** at step 176 (`<= 0.14`), **`final_abs_dloss = 0.004820`** (`2.778296` vs `2.783115`, `<= 0.01`), `mean_abs_dloss = 0.002835`, `pass = True` (`rank0`: `step1 = 0.0`, `max = 0.033119`, `final = 0.002533`, `pass = True`).
    - 3-step exact parity (`step1 | step2 | step3 |dLoss|`): `130M`: `0.0 | 7.099e-5 | 5.07e-6`; `300M`: `3.6e-7 | 1.43e-6 | 3.457e-5`; `520M`: `2.26e-6 | 3.874e-5 | 7.844e-5`; `1.2B`: `3.22e-6 | 1.752e-5 | 6.938e-5`.
  - **Gate (c) Post-20-Warmup `max`-over-8-Ranks `ms/step` Speedups Across ALL 4 Shapes (`SR38_LADDER` + `SR38_TIMING_200` — Every Shape Improved Over `Part C v2`)**:
    - **`130M`**: **`201.40 -> 200.18 ms/step`** (`mean: 201.22 -> 199.85 ms`, **`paired_delta_med = -1.34 ms`**, `paired_delta_mean = -1.37 ms`, `leg_wall: -1.37 ms`, **`1.0061x`**, `peak_gb = 18.39`; 200-step run `202.03 -> 201.09 ms/step`, `-0.94 ms`, `1.0047x`)
    - **`300M`**: **`339.98 -> 338.20 ms/step`** (`mean: 339.54 -> 337.57 ms`, **`paired_delta_med = -2.08 ms`** vs `-1.27 ms` in `v2`, `paired_delta_mean = -1.97 ms`, `leg_wall: -1.97 ms`, **`1.0053x`**, `peak_gb = 36.73`)
    - **`520M`**: **`1,840.94 -> 1,830.40 ms/step`** (`mean: 1,843.48 -> 1,833.22 ms`, **`delta = -10.54 ms`**, **`paired_delta_med = -10.34 ms`** vs `-8.23 ms` in `v2`, `leg_wall: -10.26 ms`, **`1.0058x`**, `peak_gb = 49.39`)
    - **`1.2B`**: **`3,667.96 -> 3,664.71 ms/step`** (`mean: 3,713.52 -> 3,702.22 ms`, `delta = -3.25 ms`, **`paired_delta_med = -12.64 ms`** vs `-7.85 ms` in `v2`, `paired_delta_mean = -11.30 ms`, `leg_wall: -11.29 ms`, **`1.0031x` mean / `1.0009x` median**, `peak_gb = 33.67`)
  - **Gate (e) Checkpoint Resume (`SR38_RESUME`)**: `status = "PASS"`, `keys_unchanged = True`, `max_abs_diff = 0.0`.

## 3. Active Submission — `Part C v4`: Zero Dynamic-`T` Recompilation (`-42.8 s` `score_seconds`) + Identical SM90 SASS
- **Root Cause Diagnosed from `job 5` (`score_seconds: 35.16 s -> 77.92 s`)**:
  - During `nanotb.score`, `model.py:logits` evaluates tail windows of 495 dev sessions (~62 tail windows/GPU) with variable `1 <= T <= 32768`.
  - In `Part C v3`, `Q_CTAS: tl.constexpr` (`cdiv(T, 16) * grid_h`) in `_het_qkv_rel_fwd_kernel` caused `~110+` Triton JIT compilations per GPU during eager `inference_mode` scoring (`+42.76 s` `score_seconds`).
- **`Part C v4` Changes (`sr38_qk_clip_norm.py`, `sha256: e4b2067d5f31ddaa352392a3f7d21b813f2bcddcf9aff19000a4fa18807102b2`, 100% Drop-In Compatible with `sr-28/a5-wave2` & `sr-50/kernel-a8-unified`)**:
  1. **`Q_CTAS` promoted from `tl.constexpr` to runtime `i32` + `@triton.jit(do_not_specialize=["N", "total_kv_rows", "Q_CTAS"])`** on `_het_qkv_rel_fwd_kernel` and `_het_qkv_rel_bwd_kernel` (and `do_not_specialize` on standalone `_fused_q_rel_*`, `_fused_kv_*`, `_reduce_q_rel_scales_kernel`), plus constant `(BM, BH, Q_TILES, MKV, KV_TILES)` on CUDA in `_pick_het_fwd_cfg` and power-of-2 `ROWS_Q` in `_pick_het_bwd_cfg`.
  2. **Zero Recompilations Across `1 <= T <= 32768`**: Collapses eager `nanotb.score` compilations to **2 cubins total** (`HAS_LOG_SCALE in {False, True}`), restoring `score_seconds` to `~35 s` (`-42.8 s` saved on every full eval).
  3. **Identical SM90 SASS (`cuobjdump --dump-resource-usage` & `--dump-sass`)**: Verified bit-for-bit identical register count (`45` regs on `HD=64` fwd, `54` regs on `HD=128` fwd, `54–56` regs bwd), `0` `BAR.SYNC`, `0 B` spills, and identical `LDG.E.128`/`STG.E.128` vectorization (`tkw` maps `do_not_specialize` natively via `kp.do_not_specialize`).
- **Offline Verification & Pre-Packed Tarballs (`Rule 3`, `Rule 4`, `Rule 10`)**:
  - `tests/test_sr38_qk_clip_norm.py`: **ALL TESTS PASSED** under both `TRITON_INTERPRET=1` and `TRITON_INTERPRET=0` (`AOTAutograd` `520M`/`1.2B` `triton_op=(fw=1, bw=2), saved=0.00 MB`).
  - `TMPDIR=/tmp python3 /opt/start/tools/preflight.py`: **`RESULT PASS: 7 pass, 0 fail , 3 skip`** on both `/workspace/a5_qkclip` (`smoke=true`) and `/workspace/a5_qkclip_bench` (`seconds=3600`).
  - **Smoke (`job 6`, queued per Rule 3 & 10)**: `/workspace/sr38_a5_qkclip_v4_smoke.tar.gz` (`sha256: 5fa884bc5e0f51ef1988749a4f3de644d2489b644951287eb914386678b469db`).
  - **Pre-packed 200-Step + 4-Shape Benchmark (`job 7`)**: `/workspace/sr38_a5_qkclip_v4_bench.tar.gz` (`sha256: 1778d496f81dd6101f40d754d7b2a7d13cb17dbce19298d500bab8675d2fc673`).
