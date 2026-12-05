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

## 3. Active Submission — `Part C v3` Zero-Overhead `triton_op` + Single-Launch Heterogeneous SM90 Kernel
- **Root Cause Diagnosed from `job 3` (`SR38_MICRO` + `sm_90a` `ptxas`)**:
  1. **`~500 µs` Python `custom_op` Floor Inside `torch.compile`**: `sr38_ladder_bench.py` benchmarks **compiled** `SR38` (`N_micro = 65,536` for `130M`/`300M`, `32,768` for `520M`/`1.2B`). Because `v2` used `@torch.library.custom_op`, Inductor emitted `extern_kernels` Python callbacks (`2` per call across fwd+bwd) that re-acquired the GIL and ran Python `JITFunction.run` dispatch, imposing a flat `~0.58–0.63 ms` floor even at `130M` where HBM3 data movement is `< 25 µs`.
  2. **Launch Count & Backward `Q` Occupancy**: `v2` launched `2` Triton kernels in fwd + `3` in bwd, and `q_bwd` launched only `512` CTAs (`rows=128`) at `56–64` regs.
- **`Part C v3` Changes (`sr38_qk_clip_norm.py` + `model.py` + `train.py`, 100% Drop-In Compatible with `sr-28/a5-wave2`)**:
  1. **`@torch.library.triton_op` + `torch.library.wrap_triton`**: Decomposes CUDA execution directly into Inductor's C++ `cuLaunchKernel` wrapper (`1` `triton_kernel_wrapper` in FW, `2` in BW, `0` Python callbacks, `0.00 MB` extra saved tensors under `min_cut_rematerialization_partition` & `split_block` checkpointing), plus a **1-launch direct eager fast path** under `inference_mode` / `no_grad` for `nanotb.score` 32K evaluation (`custom_op` retained as CPU / `TRITON_INTERPRET=1` fallback).
  2. **1-Launch Heterogeneous SM90 Forward (`_het_qkv_rel_fwd_kernel`)**: Multiplexes `Q+rel` (`pid < Q_CTAS`: `[BM, BH, HD]` with `BM=4, BH=4` at `HD=64` and `BM=2, BH=4` at `HD=128`, `1,024` elems/tile across `nw=4`, `ld.global.v4.b32`) and `K+V` (`pid >= Q_CTAS`: `[MKV, HD]` with `MKV=16/8`) in **1 single launch** (`40–54` regs, `0` barriers, `0B` spills across all 4 ladder shapes).
  3. **2-Launch Heterogeneous SM90 Backward (`_het_qkv_rel_bwd_kernel` + `_reduce_q_rel_scales_kernel`)**: Multiplexes zero-barrier `BM=1` `Q+rel` bwd (`BH=8` at `HD=64`, `BH=4` at `HD=128`, `2,048–4,096` `Q_CTAS` vs `v2`'s `512`) and `K+V` bwd (`MKV=16/8`) in **1 main kernel** (`54–56` regs, `0` barriers, `0B` spills, `50%` SM90 occupancy, `ld(v4=9, v2=4)`), followed by L2-resident `_reduce_q_rel_scales_kernel`.
  4. **Judge / Cleanup Hardening**: Added standalone `/tmp/nanotb_mjit_*` `TRITON_CACHE_DIR`/`TORCHINDUCTOR_CACHE_DIR` guard in `model.py` before `import torch` and queue-drain + `join(timeout=5.0)` in `InklingLoader.stop()`.
- **Offline Verification**:
  - `sm_90a` `ptxas`: `0` `bar.sync`, `0B` spills across all 4 ladder shapes (`fwd: 40–54 regs`, `bwd: 54–56 regs`, `red: 29 regs`).
  - `tests/test_sr38_qk_clip_norm.py`: **ALL TESTS PASSED** under both `TRITON_INTERPRET=0` (CPU + `AOTAutograd` `520M`/`1.2B` `triton_op=(fw=1, bw=2)`) and `TRITON_INTERPRET=1`.
  - `TMPDIR=/tmp python3 /opt/start/tools/preflight.py`: **`RESULT PASS: 7 pass, 0 fail , 3 skip`** on both `/workspace/a5_qkclip` (`smoke=true`) and `/workspace/a5_qkclip_bench` (`seconds=3600`).
- **Tarballs & Expected Impact**:
  - **Smoke (`job 4`, queued now per Rule 10)**: `/workspace/sr38_a5_qkclip_v3_smoke.tar.gz` (`119,146` B, `sha256: 4ff337a3c9c5e0339cf7e0edb54b0983602e9c7816645d21d73000bf9699dbb7`) — expect `ok = True`, all 4 stateless/causal checks `True`, `dev_access = []`.
  - **Pre-Packed 200-Step + 4-Ladder Benchmark (ready for immediate submit on smoke pass per Rule 3 & 12)**: `/workspace/sr38_a5_qkclip_v3_bench.tar.gz` (`133,335` B, `sha256: a04d0a7a24d3dc8a1ed06ba585ab15c281fd6c8e00b475f281215bbfd21db20e`, `dynamic=False` per-shape static compilation in `SR38_MICRO`, per-shape `_GL_STATE`/`_BOUNDS_CACHE`/`_BOUNDS_OWNER` reset in `_bench_single_shape`, and DDP-safe `stream` mmap close before `dist.barrier()`/`rmtree` + `dist.destroy_process_group()` outside `finally:`) — expect `SR38_MICRO` (`fwd+bwd`, `587–1,091 MB` HBM3 traffic) to drop from `v2`'s `~0.58–0.63 ms` `custom_op` floor toward H100's `~0.18–0.42 ms` HBM3 streaming roofline across `130M`, `300M`, `520M`, and `1.2B` while preserving exact Rule-12 parity (`<= 1` BF16 ULP).
