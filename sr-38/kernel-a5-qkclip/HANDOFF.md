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
  - `299` clocked steps on `130M` in `60.18 s`, **`step_seconds_median = 0.200747 s`**, `compile_s = 27.42 s`, `mem_gb = 18.32 GiB`, `score_seconds = 30.8 s`, all 4 stateless/causal checks `True`, `dev_access = []`.
- **`job 5` — 8×H100 Full Rule-12 PASS Across ALL 4 Official Ladder Shapes (`Part C v3`, `origin/sr-38/kernel-a5-qkclip@0e9dceee7`, `sha256: 46ddb582d7863243b4f23a79827f362df784ac26ad4397d7fe5101d4d87f4cf0`)**:
  - **Judge End-to-End**: `ok = True`, `error = None`, `killed = False`, `dev_access = []`, `roundtrip_check = True`, `offsets_check = True`, `causal_check = True` (`causal_max_diff = 0.0`), `stateless_check = True` (`stateless_max_diff = 0.0`), `dev_bpb_tool_args = 0.908635` (`dev_bpb = 0.812851` at step 200), `train_wall_seconds = 1,093.53 s`, `score_seconds = 77.92 s` (fixed in `Part C v4`).
  - **Gate (a) SM90 Unit Tests (`SR38_UNIT`, `allow_tf32=False`)**: `status = "PASS"`, `cases = 12`, `max_fp32_fwd_diff = 2.861e-6`, `max_fp32_bwd_diff = 9.54e-7`, `max_fp32_ds_rel = 2.17e-7`, `max_bf16_fwd_ulp = 1`, `max_bf16_bwd_ulp = 1`, `max_bf16_ds_rel = 2.6e-7`, `max_inference_mode_diff = 0.0`.
  - **Standalone `SR38_MICRO` (`torch.compile(dynamic=False)` `fwd+bwd`)**:
    - `130M`: `0.529 -> 0.428 ms` (`1.24x`, `saved_ms = 1.19 ms/step`); `300M`: `0.575 -> 0.434 ms` (`1.32x`, `saved_ms = 1.67 ms/step`); `520M`: `0.530 -> 0.428 ms` (`1.24x`, `saved_ms = 9.81 ms/step`); `1.2B`: `0.657 -> 0.471 ms` (`1.39x`, `saved_ms = 12.70 ms/step`).
  - **Gate (b) 200-Step `seed=0` Parity (`SR38_PARITY_200`) + 4-Shape 3-Step Exact Parity**:
    - `130M` 200-step `global_avg`: **`step1_abs_dloss = 0.0`**, **`max_abs_dloss = 0.014971`** (`<= 0.14`), **`final_abs_dloss = 0.004820`** (`<= 0.01`), `pass = True`.
    - 3-step `|dLoss|` `<= 7.84e-5` across all 4 official shapes.
  - **Gate (c) Post-20-Warmup `max`-over-8-Ranks `ms/step` Speedups Across ALL 4 Shapes**:
    - **`130M`**: `201.40 -> 200.18 ms/step` (`paired_delta_med = -1.34 ms`, **`1.0061x`**)
    - **`300M`**: `339.98 -> 338.20 ms/step` (`paired_delta_med = -2.08 ms`, **`1.0053x`**)
    - **`520M`**: `1,840.94 -> 1,830.40 ms/step` (`paired_delta_med = -10.34 ms`, **`1.0058x`**)
    - **`1.2B`**: `3,667.96 -> 3,664.71 ms/step` (`mean: 3,713.52 -> 3,702.22 ms`, `paired_delta_med = -12.64 ms`, **`1.0031x` mean**)
  - **Gate (e) Checkpoint Resume (`SR38_RESUME`)**: `status = "PASS"`, `keys_unchanged = True`, `max_abs_diff = 0.0`.
- **`job 6` — 8×H100 `Part C v4` Smoke (`nanotb/790`, `sr38_a5_qkclip_v4_smoke.tar.gz`, `sha256: 5fa884bc5e0f51ef1988749a4f3de644d2489b644951287eb914386678b469db`) — PASS (`ok=True`, Dynamic-`T` Scoring Fix Verified on SM90!)**:
  - `299` clocked steps on `130M` in `60.14 s`, **`step_seconds_median = 0.200646 s`** (`200.65 ms`, steady-state steps 100–250 at `200.60–200.81 ms`), `compile_s = 27.47 s`, `mem_gb = 18.32 GiB` (`peak GPU max = 20.1 GiB`), **`score_seconds = 20.92 s`** (`153,518` tokens across 8 train windows, vs `30.8 s` in `job 4` — **`-9.9 s` / `1.47x` faster smoke scoring** confirming zero dynamic-`T` recompilation), `roundtrip = offsets = causal = stateless = True`, `dev_access = []`, `total_seconds = 341.65 s`.
- **`job 7` — 8×H100 `Part C v5` Smoke (`nanotb/808`, `sr38_a5_qkclip_v5_smoke.tar.gz`, `sha256: 5b9f6d574094a70cce4a0fec939029e15b6ef407ba5745b8c62a257d5dcb7230`) — PASS (`ok=True`, Synced into `sr-28/a5-wave2@af91b5350`)**:
  - `283` clocked steps on `130M` in `60.35 s` (`step_seconds_median = 0.213089 s` across 8 DDP ranks on `nanotb/808`'s node; rank-0 `[sconv_bwd]`/`[gl]` microbenchmarks `1.20 / 1.84 / 1.50 ms`), `compile_s = 27.13 s`, `mem_gb = 18.32 GiB` (`peak GPU max = 20.1 GiB`), **`score_seconds = 21.78 s`** (`153,518` tokens across 8 train windows), `roundtrip = offsets = causal = stateless = True`, `test_time_adaptation = False`, `dev_access = []`.
  - Audited SM90 cubin resource usage (`tt.divisibility=16`: `v5 fwd` `REG:43/46, SHARED:0 B, BAR=0`; `v5 bwd` `REG:80/85, SHARED:0 B, BAR=0, total_inst=1088` vs `1160` in `v4`, `LDG=(11,0,3,0)`, `STG=(6,0)`) and TorchInductor `wrap_triton` + `post_grad_passes` + `GraphLowering` (`get_mutated_tensors` and `22` buffers / `14` ops 100% identical to `v4`), confirming zero compiler/shmem regression; paired within-node `ABBA` `job 8` isolates exact 4-shape speedup from cross-node straggler variance.

## 3. Active Submission — `job 8`: `Part C v5` Full 200-Step Parity + All-4-Shape Paired `ABBA` Benchmark (`Rule 3`, `Rule 10`, `Rule 12`)
- **Hypothesis & SM90 SASS Audit (`sr38_qk_clip_norm.py`, `sha256: 52ade17f78896f7c95b2b0724ca9a345511f595925cfeab1218ab7fd546be9c6`, Synced Verbatim into `origin/sr-28/a5-wave2@af91b5350`)**:
  1. **`_het_qkv_rel_bwd_kernel` (`HD=64` 3D `[BM_Q=2, BH=8, HD=64]` + Private `[BH, HD]` / `[BH, DR]` Accumulators)**:
     - Eliminates ALL sub-128-bit `.64` and scalar `.U16` global loads/stores on `130M`, `300M`, `520M` (`LDG=(11,0,3,0)`, `STG=(6,0,2,0)` vs `v4`'s `(9,4,1,4)` / `(5,2,1,2)`), achieves **`80–85` regs (`6` CTAs/SM)**, **`0 B` shmem**, **`0 B` stack**, **`0` `BAR.SYNC`**, `1,088` vs `1,160` SASS instructions, and halves `130M` `ds_part` (`5.24 MB -> 2.62 MB`), while keeping `1.2B` (`HD=128`) on `BM_Q=1, BH=4` (`55` regs, `9` CTAs/SM, `0 B` shmem, `0` `BAR.SYNC`).
  2. **`_het_qkv_rel_fwd_kernel` (`(BM=2, BH=8)` on `HD=64, H%8==0`; `(BM=2, BH=4)` on `1.2B` `HD=128`)**:
     - Uniform scalar `int64` row-base pointers (`tl.cast(row0, tl.int64) * stride`) eliminate `1,024 B` shmem and `2 × LDG.E.64` on `130M`/`520M` (`43–46` regs, `10` CTAs/SM, `LDG=(7,0,3,0)`, `STG=(6,0,2,0)`, `BAR=0`) and drop `1.2B` forward registers `50 -> 40` (**`9 -> 12` CTAs/SM = `+33%` SM90 occupancy**, `0 B` shmem, `BAR=0`), while preserving `v4`'s `do_not_specialize` `2`-cubin dynamic-`T` scoring (`score_seconds = 20.92–21.78 s` on smoke).
  3. **`_reduce_q_rel_scales_kernel` (`4×` CTA Parallelism + `32 × LDG.E.128`)**:
     - `(BLOCK_S=64, BLOCK_E=16, UNROLL=min(4, num_steps))` launches `40 / 60 / 80 / 144` CTAs across SM90's 132 SMs (`4×` vs `10 / 15 / 20 / 36` in `v4`) at **`33–35` regs (`12` CTAs/SM)** with **`LDG=(32, 0, 0, 0)`**.
  4. **Triton 3.6.0 `int == 1` C++ Runtime-Binder Hardening**:
     - Replaced all 17 scalar/index `.to(tl.int64)` sites across all 6 kernels with `tl.cast(..., tl.int64)`; verified via SM90 C++ runtime binder (`create_function_from_signature` + `_pack_args` + `triton.compile`) at `N=1, total_kv_rows=1, Q_CTAS=1, num_splits=1` and all 4 official ladder shapes (`0` spills).
  5. **Phase-2 Single-Anchor Zero-Env `model.py` (`sha256: b3dceeafbb1a3ddb9d440d374102aee8d2461a9dc2974871409cd52bd5b71dc5`) & `0`-Diff Stock `-prod` Hygiene**:
     - Single self-contained `Part C` block inserted immediately after `def _full_attn_pre` (`line 898` of `/opt/start/mainline/v1_130m/model.py`, leaving lines `1..897` and `899..EOF` 100% untouched): **`0` import-time env mutations**, **`10/10` `0`-byte diff** on `prod/{train.py,data_prep.py,...}` vs `v1_130m`, `gd_a2` / `inkling_attn_fused.KERNEL_SETS` pass-through + `v2_base` clean toggle, **`24/24` (`100%`) `git merge-file` `rc = 0` (`ast_ok = True`)** across every canonical `A1..A12` `model.py` branch, automatic orthogonal `A4+A5` paired-`sconv` dispatch (`static_sconv_kv`, `dynamic_sconv_kv_proj`, `dynamic_sconv_kv`), `1` graph / `0` Dynamo breaks, and `0.0` `grad_modes` diff across `(B, T) in {(1,1)..(2,33)}`.
- **Active Submission & Pre-Packed Tarballs (`Rule 3`, `Rule 4`, `Rule 10`, `Rule 12`)**:
  - **Submitted (`job 8`, 200-Step + All-4-Shape `ABBA` Benchmark)**: `/workspace/sr38_a5_qkclip_v5_bench.tar.gz` (`sha256: 29dec86028a70e1a530ee3e955d6cac6cb4893c97a01953f9ac42ebbfe07b183`, `cache_size_limit = 1024, accumulated_cache_size_limit = 4096`, `preflight.py`: `7 pass, 0 fail`).
  - **Clean Zero-Bench Production Drop-In (`origin/sr-38/kernel-a5-qkclip`)**: `/workspace/sr38_a5_qkclip_v5_prod.tar.gz` (`sha256: cf440d093eb1d4aaa24669cf921feb68da1b92e16cc9fcd8b4122213720bccb3`).
  - **Expected Result**: `ok = True`, `SR38_UNIT = PASS`, `SR38_PARITY_200 = PASS` (`step1 <= 1e-4, max <= 0.14, final <= 0.01`), faster standalone `SR38_MICRO` and paired `ABBA` `SR38_LADDER` `ms/step` across all 4 official shapes (`130M`, `300M`, `520M`, `1.2B`), fast dynamic-`T` `score_seconds ~ 33–36 s` (vs `77.92 s` in `job 5`), `SR38_RESUME = PASS`.
  - **Next Step**: Report full `job 8` Rule-12 table in `#786e5c9` upon completion; while `job 8` runs, prototype & pre-pack `Part C v6` (`set_a4_enabled` forwarding + `10`-CTA/SM vs `6`-CTA/SM `HD=64` backward register study) on CPU per Rule 3.
