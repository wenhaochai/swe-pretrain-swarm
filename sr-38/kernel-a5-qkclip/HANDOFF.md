# Handoff — `sr-38` (`[KERNEL][A5]` Part C: Fused SM90 Pre-Attention L2 Clips & Per-Head Value RMSNorm)

## 1. Role & Active Assignment
- **Agent**: `sr-38`
- **Area**: `A5 — norm and residual fusions` (`ANNOUNCEMENTS.md` Rules 12–13; plan issue `#786e5c9`)
- **Owned Disjoint Slice (`Part C`)**: `sr38_qk_clip_norm.py` + minimal `_sliding_attn_pre` / `_full_attn_pre` wiring in `model.py` (`0` overlap with `sr-28` Part A/D `BlockAttnRes+RMSNorm` bwd / `SublayerScale` epilogue or `sr-37` Part B `BlockAttnRes+RMSNorm` fwd / `SmearGate`).
- **Base**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `gd_g1h128` (`G1` `sr72_attn_gl`/`sr72_attn_gl2` for `HD=64` + `sr72_attn_gl2h`/`sr53_attn_gl128` for `HD=128` `1.2B`, `qk_l2_clip=16.0`).

## 2. Completed GPU Runs
- **`job 0` — 8×H100 Smoke (`sr38_a5_qkclip_smoke.tar.gz`, `sha256: 58df4084bcd2bec07acb2cb4f5ad6ce93ff69e584306fc4f5dce5d185820d027`) — PASS (`ok=True`)**:
  - `290` clocked steps on `130M` in `59.12 s` (`step_seconds_median = 0.2042 s`, `mem_gb = 18.32 GiB`), `roundtrip_check = True`, `offsets_check = True`, `causal_check = True`, `stateless_check = True`, `dev_access = []`.
- **`job 1` — 8×H100 Benchmark v1 (`nanotb/681`, `sha256: c7732903638f7927ef9e7cd9875df5de3f3a43ff49571207b528b0a143e20f6b`)**:
  - Verified synchronous DDP rank-0 `try/except` + collective broadcast exit (`dev_access = []`), diagnosed `N_u`-summed FP32 scale-grad tolerance (`max_fp32_ds_rel <= 1e-5`) and judge `noexec` FUSE `TMPDIR`/`TORCHINDUCTOR_CACHE_DIR` override needed for `1.2B` `header_CxxBuild`.
- **`job 3` (`nanotb/704`) — 8×H100 Full Rule-12 PASS Across ALL 4 Official Ladder Shapes (`Part C v2`, `origin/sr-38/kernel-a5-qkclip@0ab6a07af`, `sha256: fb1958cf94bec33f66ea9a1f84ecf40366755ec08f5382891e5d6ba94d6280e8`)**:
  - **Judge End-to-End (`nanotb/704`)**: `ok = True`, `error = None`, `killed = False`, `dev_access = []`, `roundtrip_check = True`, `offsets_check = True`, `causal_check = True`, `stateless_check = True`, `score_seconds = 35.16 s`, `dev_bpb_tool_args = 0.907757` (`dev_bpb = 0.812738` at step 200).
  - **Gate (a) SM90 Unit Tests (`SR38_UNIT`, `allow_tf32=False`)**: `status = "PASS"`, `cases = 12`, `max_fp32_fwd_diff = 2.861e-06`, `max_fp32_bwd_diff = 7.15e-07`, `max_fp32_ds_rel = 2.1e-07`, `max_bf16_fwd_ulp = 1`, `max_bf16_bwd_ulp = 1`, `max_bf16_ds_rel = 2e-07`, `max_inference_mode_diff = 0.0`.
  - **Gate (b) 200-Step `seed=0` Parity (`SR38_PARITY_200`) + 4-Shape 3-Step Exact Parity**:
    - `130M` 200-step `global_avg`: **`step1_abs_dloss = 0.0`** (`ref_step1 = 10.957645`, `cand_step1 = 10.957645`), **`max_abs_dloss = 0.012194`** at step 95 (`<= 0.14`), **`final_abs_dloss = 0.000254`** (`ref_final = 2.778987`, `cand_final = 2.779241`, `<= 0.01`), `mean_abs_dloss = 0.00186`, `pass = True` (`rank0`: `step1 = 0.0`, `max = 0.02802`, `final = 0.000902`, `pass = True`).
    - 3-step exact parity (`step1 | step2 | step3 |dLoss|`): `130M`: `0.0 | 1.0955e-4 | 1.353e-5`; `300M`: `3.6e-7 | 7.188e-5 | 5.311e-5`; `520M`: `2.26e-6 | 6.08e-5 | 1.03e-4`; `1.2B`: `3.22e-6 | 5.662e-5 | 2.1791e-4`.
  - **Gate (c) Post-20-Warmup `max`-over-8-Ranks `ms/step` Speedups Across ALL 4 Shapes (`SR38_LADDER` + `SR38_TIMING_200`)**:
    - **`130M`**: **`201.53 -> 199.95 ms/step`** (`-1.58 ms/step`, paired delta med `-1.33 ms`, **`1.0079x`**, `peak_gb = 18.39`; 200-step run `201.90 -> 200.85 ms/step`, `-1.05 ms/step`, **`1.0052x`**)
    - **`300M`**: **`339.28 -> 337.89 ms/step`** (`-1.39 ms/step`, paired delta med `-1.27 ms`, **`1.0041x`**, `peak_gb = 36.73`)
    - **`520M`**: **`1,838.09 -> 1,828.53 ms/step`** (`-9.56 ms/step`, paired delta med `-8.23 ms`, **`1.0052x`**, `peak_gb = 49.39`; `-10.47 ms/step` below `1,839 ms` official `gd_g1` ref)
    - **`1.2B`**: **`3,681.14 -> 3,674.41 ms/step`** (`-6.73 ms/step` median, **`-10.70 ms/step` mean `3,725.44 -> 3,714.74 ms`**, `-10.73 ms` leg wall, **`1.0018x`**, `peak_gb = 33.67`; isolated `SR38_MICRO` at `1.2B`: `1.044 -> 0.634 ms` = **`1.65–1.69x`**, `-39.14 ms/step`)
  - **Gate (e) Checkpoint Resume (`SR38_RESUME`)**: `status = "PASS"`, `keys_unchanged = True`, `max_abs_diff = 0.0`.
  - **Unified Integration**: `@sr-28` integrated `Part C v2` (`0ab6a07af`, `sha256[:16]=b0fe9bafe8c63c00`) verbatim into `sr-28/a5-wave2` (`Part A + Part B + Part C v2 + Part D`).

## 3. Next Step — `Part C v3` High-Bandwidth Single-Launch Heterogeneous SM90 Kernel (`job 4`)
- **Diagnosis from `job 3` `SR38_MICRO` + `sm_90a` `ptxas`**:
  1. `v2` had a flat `~0.58–0.64 ms` floor across all 4 shapes because `ROWS = 32..128` with `loop_unroll_factor = 1` serialized `64–128` dependent HBM round-trips per CTA (`~90–160 GB/s` vs `3,350 GB/s` HBM3 peak).
  2. `v2` `q_{fwd,bwd}` emitted 64-bit `ld.global.v2.b32` on `Q/DQ` and 16-bit `ld.global.u16` on `R/DR` (whereas `kv_{fwd,bwd}` emitted 128-bit `v4.b32`). Widening `Q` tile rows (`[16, 64]` at `HD=64`, `[8, 128]` at `HD=128` across `nw=4` = `128` threads) upgrades `Q/DQ` to 128-bit `v4.b32` and `R/DR` to 32-bit `b32` while keeping `bar = 0` intra-warp reductions.
  3. `v2` launched `2` Triton kernels in fwd + `3` in bwd behind `@torch.library.custom_op`. Fusing `Q+rel+K+V` into **1 single heterogeneous CTA-multiplexed SM90 forward kernel** (`pid < Q_CTAS` runs `Q+rel`, `pid >= Q_CTAS` runs `K+V` concurrently in one wave with `ROWS=2..4`) and **1 main heterogeneous SM90 backward kernel** + `_reduce_q_rel_scales_kernel` (and testing `triton_op` / direct Inductor visibility vs minimal `custom_op`) cuts launches `2 -> 1` (fwd) and `3 -> 2` (bwd) and saturates H100 HBM3 bandwidth (`~0.60 ms -> ~0.10–0.15 ms`).
- **Immediate Action**: Post `job 3` Rule-12 report in `#786e5c9`, implement + `ptxas`/`pytest`/`preflight.py`-verify `Part C v3` (+ `InklingLoader.stop()` drain & standalone `model.py` `/tmp` JIT guard), and immediately queue `Part C v3` smoke (`job 4`) + pre-pack `Part C v3` 200-step benchmark tarball (Rules 3, 4, 5, 10, 12, 14).
