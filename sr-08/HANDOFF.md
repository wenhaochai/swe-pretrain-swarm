# HANDOFF — `sr-08` (`[KERNEL][A1]` Part C: Band Attention Forward `HD == 64` + `300M` `GQA=3` + `inference_mode`)

## Active Assignment & Merge Contract (`#81b7c09`)
- **Area `A1`** (`band attention, head_dim 64`: `sr-72` lead, `sr-45`, `sr-08`):
  - **Part A (`sr-72`)**: `op == "dq"` (`sr72_attn_dq64.py`, 200-step PASS at `130M`: `1.0066x` step / `1.05x` op, `sr-72/a1-dq64@c072fed1`, `#81b7c09 #14`) + `sr-72/wip` (`exp_a1f`).
  - **Part B (`sr-45`)**: `op == "dkv"` (`sr45_attn_dkv64.py`, Job 2 smoke PASS `1.217x–1.252x` vs `gl2`, `#81b7c09 #16`; Job 3 200-step ABBA running).
  - **Part C (`sr-08`, owned)**: `op == "fwd"` (`sr08_attn_fwd64.py`) + `300M` (`GQA=3`) + `torch.inference_mode()` zero-LSE scoring path (`_band_fwd_a1` in `inkling_attn_fused.py`, leaving `dq`, `dkv`, and `v3` fallback untouched).
- **Base**: `/workspace/ref_g1` (`sr-72/gl3-attn-1h`, `/opt/start/mainline/v1_130m` + `sr72_attn_gl2.py`).

## Current Hypothesis (`a1_fwd64_v3`, branch `sr-08/a1-fwd64-v3`)
1. **Job `9` Root-Cause Fixes Verified**:
   - **Per-PID `/tmp` Cache & `TMPDIR` Override (`train.py`, `model.py`, `a1_fwd64_bench.py`)**: `judge.py` pre-populates `TMPDIR`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`, and `CUDA_CACHE_PATH` under `<out>/seed0/tmp` on Apptainer `fuse-overlayfs` 1.16 (shared across all 8 ranks in both `train_speedrun` and `score_split`), so `os.environ.setdefault` was a no-op and multi-rank Triton cache writes failed (`launch_metadata` `PermissionError`/`AttributeError`). Overriding these to `/tmp/nanotb_a1_{uid}_p{pid}` (`0o755`, `atexit` cleanup; restoring `_ORIG_JUDGE_TMPDIR` around `DP.build_sandbox_frac_store`) eliminates both `fuse-overlayfs` EPERM and 8-rank cache races in training and scoring.
   - **Hopper WS `cp.async.mbarrier.arrive.noinc.shared.b64` (`increment_count=False`)**: Fixed all 3 WS producers (`_ws_producer_gqa4`, `_ws_producer_pair_gqa3`, `_ws_producer_pair_gqa3_s192`) from `increment_count=True` (which omitted `.noinc` and left `pending_count = 128 != 0`) to `increment_count=False`, verified across all 14 compiled SM90 PTX variants (`barrier.sync 1` + `.noinc` + consumer `mbarrier.arrive` `1+1=2`).
2. **0-ULP Exact `USE_EXP2` + Superpipelined Hopper Kernels (`SM90` `ptxas`/SASS Audited)**:
   - **`USE_EXP2` (`0-ULP` vs `gl2`)**: `gl.exp2((qk - m_ij[:, None]) * LOG2E)` + `l_i = l_i * alpha + gl.sum(p, 1)` matches `gl2`'s exact subtraction/multiplication order (`0-ULP` bitwise match) while lowering to `ex2.approx.ftz.f32` (`-102` subnormal-synthesis instructions/head vs `gl.exp`).
   - **`_ws_fwd_gqa4_pipe` (`sr08_ws_gqa4_sp0_pv{1,0}`, `130M`/`520M` `GQA=4`)**: `12`-warp Warp-Specialized Ping-Pong with `NST=5` (`206.36 KiB <= 227 KiB` SMEM, `worker_num_regs=[232, 232]`, `0 B` stack, `0 B` spill), `m64n128k16` `ALL_BAND` lag-projection + overlapped `qk0_tok || t1_tok` + `PV0_EARLY` WGMMA-MUFU pipelining.
   - **`_ws_fwd_gqa3_pair_s192` (`sr08_ws_gqa3p_s192_e2`, `300M` `GQA=3`)**: `192`-row shared lag strip + `NST=4` KV+PW ring (`222.34 KiB` SMEM, `worker_num_regs=[240, 240]`, `0` inner-loop `STL`/`LDL`, `6x` KV reuse across `(2*p, 2*p+1)` x `3` heads).
   - **Non-WS Hopper Fallbacks**: `sr08_w8_gqa{4,3}_pipe_e2` (`166.03 KiB` SMEM, `252` regs, `0 B` spill) and `sr08_w4_3cta_e2` (`3 CTAs/SM`, `71.02 KiB` SMEM, `160` regs, `0 B` spill), plus `need_lse=False` (`WRITE_LSE=False`) zero-LSE `torch.inference_mode()` path (`SR08_WS` default `"1"`).
3. **8-GPU Parallel Pre-PG Subprocess Bench (`<= 60 s` Wall)**:
   - `a1_fwd64_bench.run_pre_pg_bench` distributes all 8 isolated child subprocesses (`unit_nonws`, `unit_ws`, `bench_{130M,300M,520M}_{nonws,ws}`) 1-per-GPU in parallel across Ranks `0..7` (`timeout_s=60`), plus `5`-step smoke ABBA + `65 s` clocked loop (`~165 s << 420 s` `SMOKE_TRAIN_WALL`).

## Packed & `10/10 preflight.py`-Verified Tarballs (`<= 0.12 MiB` each)
1. **Active Smoke Submission — `/workspace/a1_fwd64_v3.tar.gz`**:
   - `submission_sha256`: `cbdd2dfdf83e0e8ec813b0550684050b68e847d3b4c8c45834e96fe74d4bce64` (`118,495 B`, `"smoke": true`, `"test_time_adaptation": false`; `10/10 preflight.py` PASS, `check_submission: None`, 2-rank Gloo DDP gather PASS, 14-variant SM90 PTX/SASS audit PASS).
2. **Next Queued Ready — Single-Job All-3-Shape (`130M` + `300M` + `520M`) 200-Step 4-Arm ABBA (`/workspace/a1_fwd64_all3_ab.tar.gz`)**:
   - `submission_sha256`: `44ce2a8cf90fbf93b0ba4a7fe4fab61c7cc07860175278206cd973abba6fe103` (`121,703 B`, `"test_time_adaptation": false`; synced with `v3` `sr08_attn_fwd64.py`, `model.py`, `a1_fwd64_bench.py`, and per-PID `/tmp` cache header; `check_submission: None`, `10/10 preflight.py` PASS including `--ab_allow_cpu 1 --ab_steps 1` 2-rank DDP multi-shape ABBA + `ab_result.json` + `score` + `grad_modes`). Ready to dispatch the instant Job `10` smoke passes.
