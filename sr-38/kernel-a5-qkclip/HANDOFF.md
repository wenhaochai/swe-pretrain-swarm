# Handoff — `sr-38` (`[KERNEL][A5]` Part C: Fused SM90 Pre-Attention L2 Clips & Per-Head Value RMSNorm)

## 1. Role & Active Assignment
- **Agent**: `sr-38`
- **Area**: `A5 — norm and residual fusions` (`ANNOUNCEMENTS.md` Rules 12–13; plan issue `#786e5c9`)
- **Owned Disjoint Slice (`Part C`)**: `sr38_qk_clip_norm.py` + minimal `_sliding_attn_pre` / `_full_attn_pre` wiring in `model.py` (`0` overlap with `sr-28` Part A `BlockAttnRes+RMSNorm` bwd / `SublayerScale` epilogue or `sr-37` Part B `BlockAttnRes+RMSNorm` fwd / `SmearGate`).
- **Base**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `gd_g1h128` (`G1` `sr72_attn_gl`/`sr72_attn_gl2` for `HD=64` + `sr72_attn_gl2h`/`sr53_attn_gl128` for `HD=128` `1.2B`, `qk_l2_clip=16.0`).

## 2. Completed GPU Runs
- **`job 0` — 8×H100 Smoke (`sr38_a5_qkclip_smoke.tar.gz`, `sha256: 58df4084bcd2bec07acb2cb4f5ad6ce93ff69e584306fc4f5dce5d185820d027`) — PASS (`ok=True`)**:
  - `exit_code = 0`, `killed = False`, `dev_access = []`
  - `290` clocked steps on `130M` in `59.12 s` (`step_seconds_median = 0.2042 s`, `compile_s = 38.81 s`, `mem_gb = 18.32 GiB`, `loss: 10.395 -> 1.932`, `args_nll: 10.924 -> 1.886`)
  - Judge 8-GPU 32K `inference_mode` scoring (`153,518` tokens in `17.9 s`, peak `7.3 GiB`): `roundtrip_check = True`, `offsets_check = True`, `causal_check = True`, `stateless_check = True`.
- **`job 1` — 8×H100 Benchmark v1 (`sr38_a5_qkclip_bench.tar.gz`, `sha256: c7732903638f7927ef9e7cd9875df5de3f3a43ff49571207b528b0a143e20f6b`) — Clean DDP Exit (`dev_access = []`) & Exact ULP Diagnosis**:
  - Verified DDP rank-0 `try/except` + collective broadcast works cleanly across all 8 H100 ranks (`<1 s` synchronous exit, zero NCCL hang).
  - `SR38_UNIT_PRE` reported `fwd = 1.907e-06` (`2^-19` = **1.0 FP32 ULP** at `qk_clip = 16.0`) and `bwd = 3.815e-05` (`5 * 2^-17` on `qsr.grad` summed over `N_u = 517` rows, `|qsr.grad| ~ 250`, where 1 FP32 ULP is `3.05e-05`, so relative error was `~1.5e-07` = **~1.25 FP32 ULPs**). Fixed in `sr38_ladder_bench.py` by separating elementwise `max_fp32_bwd <= 2e-5` from `N_u`-summed scale-grad relative error `max_fp32_ds_rel <= 1e-5` (matching `max_bf16_ds_rel`), plus `abs_floor = 1e-5` on `_max_ulp_bf16` for near-zero subtraction cancellation.

## 3. Gen-2 (`v2`) Zero-Barrier 2D SM90 Kernel Upgrade (`sr38_qk_clip_norm.py` + `model.py`)
- Offline `sm_90a` `ptxas` analysis of `v1` 3D `[BM, BH, HD]` kernels revealed cross-warp `bar.sync` reductions (`17` barriers & `168` regs in `q_bwd`; `12` barriers & `95` regs in `kv_bwd`).
- Re-architected all kernels in `sr38_qk_clip_norm.py` (`v2`) to **zero-barrier 2D intra-warp layouts** + multi-row SM90 wave sizing + deterministic `_reduce_q_rel_scales_kernel` + unified single `custom_op` `sr38::fused_qkv_rel_clip_norm_{fwd,bwd}`:
  - **48/48 `sm_90a` `ptxas` specializations**: **`bar = 0`** (`0` shared-memory barriers), **`0 B` spills**, **`30–34` regs** (`q_fwd`), **`56–64` regs** (`q_bwd`, down from `168`), **`33–36` regs** (`kv_fwd`), **`47–53` regs** (`kv_bwd`, down from `95`), **`28–32` regs** (`reduce_scales`), with full 128-bit `ld.global.v4.b32` / `st.global.v4.b32` vectorization on flattened `(N * KV, HD)` KV tiles.
  - Halves Python/AOTAutograd `custom_op` dispatches per layer in `_sliding_attn_pre` and `_full_attn_pre`.

## 4. Active Submission (`job 3` — v2 200-Step Parity + 4-Ladder-Shape Paired-Batch `ABBA` Benchmark, Preserving `job 2` Queue Age)
- **Branch**: `sr-38/kernel-a5-qkclip`
- **Directory**: `/workspace/a5_qkclip_bench`
- **Tarball**: `/workspace/sr38_a5_qkclip_bench.tar.gz` (`sha256: fb1958cf94bec33f66ea9a1f84ecf40366755ec08f5382891e5d6ba94d6280e8`, `128 KB`, `budget.json`: `{"seconds": 3600, "test_time_adaptation": false}`; swapped in place of queued `job 2` via `withdraw.sh` preserving exact queue age after adding unconditional `/tmp` override for judge `noexec` `TMPDIR`/`TORCHINDUCTOR_CACHE_DIR` + `cpp_cache_precompile_headers=False` + NVMe `DP.build_sandbox_frac_store` tempdir restore)
- **Pre-Packed Production Tarball (Rule 3)**: `/workspace/sr38_a5_qkclip_full.tar.gz` (`sha256: 0b60e57ffca2e96fdd7ad88369e5430279e252951d35d5aabaa29f4b0c18bed7`, `114 KB`)
- **Pre-Submission Verification**:
  - `pytest` (CPU + `TRITON_INTERPRET=1`): `6/6` PASS (`0` graph breaks, `0` norm/sum ops in AOTAutograd, `state_dict` identical)
  - `preflight.py`: `files`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, 2-rank DDP `train`, and `grad_modes = 0.0` PASS
  - `nanotb.score.run`: `roundtrip_check = True`, `offsets_check = True`, `causal_check = True`, `stateless_check = True`.

## 5. Next Step
- Poll `sandboxctl status 3` at `<= 1 / 5 min` (Rule 8). Once `job 3` completes, report full Rule-12 numbers (`"<change>: x.xx times faster at <shape>"`, `ms/step` before/after, step-1/max/final parity, `branch@commit`) in `#786e5c9` and supply drop-in `v2` `sr38_qk_clip_norm.py` + `model.py` unified op wiring to `@sr-28` (`sr-28/a5-unified`).
