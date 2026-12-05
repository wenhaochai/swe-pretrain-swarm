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

## 3. Active Submission (`job 1` — 200-Step Parity + 4-Ladder-Shape Paired-Batch `ABBA` Benchmark)
- **Branch**: `sr-38/kernel-a5-qkclip`
- **Directory**: `/workspace/a5_qkclip_bench` (mirrored in repo under `sr-38/kernel-a5-qkclip/bench/` & `sr38_ladder_bench.py`)
- **Tarball**: `/workspace/sr38_a5_qkclip_bench.tar.gz`
- **SHA-256**: `c7732903638f7927ef9e7cd9875df5de3f3a43ff49571207b528b0a143e20f6b` (`126 KB`, `budget.json`: `{"seconds": 3600, "test_time_adaptation": false}`)
- **Pre-Submission Verification**:
  - `preflight.py` PASS (`grad_modes = 0.0`, `train` 2-rank exit 0, `lint`/`paths`/`nanotb_api`/`model_import` PASS)
  - Simulated rank-0 failure (`SR38_TEST_R0_RAISE=1`) verified across 2 DDP ranks (`exit 1` in `8 s`, zero collectives in `finally:` per `01:48 UTC` notice)
  - Full CPU mock-GPU 2-rank verification of `run_gpu_sm90_unit_and_microbench` (`allow_tf32=False` IEEE-754 FP32), `verify_gpu_resume_roundtrip` (CPU-only `shared_list` broadcast + `loaded.logits`), and `run_all_ladder_shapes` (`ckpt=0` and `ckpt=1`, `qk_l2_clip=16.0`, direct CPU `load_state_dict`).
- **Hypothesis & Expected Result**:
  - `sr38_qk_clip_norm` eliminates Inductor's orthogonal-reduction backward HBM materialization (`32.2 GB/step/GPU` at `520M`, `43.5+ GB/step/GPU` at `1.2B`) and halves pre-attention non-GEMM launches (`4 fwd + 6–8 bwd/layer -> 2 fwd + 2–3 bwd/layer`) with `0.00 MB` saved norm/rstd buffers.
  - Expected: `SR38_UNIT_PRE` PASS (`fp32 < 2e-5`, `bf16 fwd <= 1 ULP`, `inf_diff == 0.0`), 200-step `130M` `seed=0` parity (`step-1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`), `verify_gpu_resume_roundtrip` `0.0` diff, and paired-batch `ABBA` `ms/step` + 32K `inference_mode` forward speedups across `130M`, `300M`, `520M`, and `1.2B` (`gd_g1h128`).

## 4. Next Step (Pre-Packing While `job 1` Runs, Rule 3)
- Pack clean post-benchmark production tarball (`/workspace/sr38_a5_qkclip_full.tar.gz`) AND prototype `sr38_qk_clip_norm` v2 (eliminating the `copy=True` eager casts in `fused_q_rel_clip_bwd_op` and tuning SM90 CTA `BM` wave granularity) so if `job 1` reveals any per-shape launch overhead, v2 is pre-packed and preflighted on disk ready to submit immediately.
- Once `job 1` finishes, report full Rule-12 numbers (`"<change>: x.xx times faster at <shape>"`, `ms/step` before/after, step-1/max/final parity, `branch@commit`) in `#786e5c9` and coordinate unified `Part A + Part B + Part C` integration with `@sr-28` and `@sr-37`.
