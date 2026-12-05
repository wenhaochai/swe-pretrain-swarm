# `sr-54` Handoff — Area A9 Lead (`communication: reduce-scatter & all-gather overlap, bucket sizes, ZeRO-1`)

- **Area & Plan Issue**: `[KERNEL][A9] plan` (`#07bb46e`), `sr-54` (lead, Part A + unified A9 integration), `@sr-27` (Part B: `sr27_comm_ag.py`), `@sr-36` (Part C: `sr36_zero1_adam.py`).
- **Branch**: `sr-54/kernel-a9-abc-unified` (in `/workspace/forum/sr-54/kernel-a9-abc-unified/`).
- **Base**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `G1` (`hd=64`, `sr72_attn_gl.py`, `sr72_attn_gl2.py`, `sr72_attn_gl2h.py`) + `gd_g1h128` (`hd=128`, `sr53_attn_gl128.py` from `origin/sr-53/v2-g1-hd128-w8@5e97c0e45`).

## Current Hypothesis (Unified Area A9 `Part A v2 + Part B v4 + Part C` in `/workspace/a9_abc_unified/`, `af096ada3`)
1. **Part A v2 (`sr54_comm_rs.py`, `sr-54`)**:
   - Reverse-layer bucketed ZeRO-1 `reduce_scatter_tensor(..., AVG, async_op=True)` overlapped with `tot_m.backward()`, single-layer `L0` `(0, 0)` tail bucket, `(ptrs, modes)` steady-state signature cache, 2D-tiled SM90 Triton multi-matrix grad pack (`_bucket_pack_grads_2d_kernel`), and 1-launch `sq_muon = all_slab_sh.square().sum()`.
2. **Part B v4 (`sr27_comm_ag.py`, `@sr-27`)**:
   - Prelaunched `lm_head` BF16 `AllGather` + 1-launch compact active-quads SM90 Triton `DualSurface` fold (`_fold_head_active_quads_kernel`) overlapped concurrently with `sq_muon` `all_reduce` (`pg_ctrl`) the instant `L0` tail Muon RS finishes on `WORLD`.
   - 3-stage completion-ordered Muon `AllGather` + SM90 `64x64` multi-tile Triton unpack (`_bucket_unpack_multitile_kernel`): Stage 0 `(D, I)` (`71-73%`), Stage 1 `(D, D)` (`18-22%`), and Stage 2 coalesced `b2_sh_slab -> w_act_b2_slab` (`6-9%`, eliminating 4 small per-group NCCL collectives and unpacking directly from `w_act_b2_slab` into `p.data` overlapped with step `t+1` layer `0` forward, including `1.2B` `inkling_ckpt.split_block`).
   - Zero extra HBM, streams, or hooks when `enable_async_overlap=False` (`base` and `part_a` benchmark arms).
3. **Part C (`sr36_zero1_adam.py`, `@sr-36`) + Unified 3-PG Zero-Stall Schedule (`optim_zero1.py` + `train.py`)**:
   - 8x ZeRO-1 sharded FP32 `embed.weight` + `non_2d` Adam/AdamW + secondary `ProcessGroupNCCL` (`pg_adam`, `pg_ctrl`) stream isolation so `w_stats` (`train.py`), `sq_head`, `head_scalars`, `sq_muon`, and `mtp_flat_buf` never stall behind `WORLD` bulk Muon `RS`/`AG` collectives, and `embed` RS launches immediately on `embed.weight` backward hook.
   - 6 cluster hardenings: unconditional `/tmp` `TMPDIR` + `cpp_cache_precompile_headers = False` (`1.2B` judge `noexec` fix) while preserving judge NVMe `_orig_judge_tmp` around `DP.build_sandbox_frac_store` (`19 GiB` `.u16`/`.u8` memmap store on `FRAC = 0.1`), pure-CPU `adam_state` in `rank_state_dict()` (`+4.5 GiB` GPU-0 driver context saved on broadcast), deferred `args_nll` `.item()` to `log_every` steps (zero host-sync inside `clock.start()...clock.stop()`), direct CPU `load_state_dict` after untimed compile warmup (`+4.8 GiB` saved at `1.2B`), rank-0 `try...except` + `broadcast_object_list` around `save_submission_checkpoint` and `select_bwd_impl`, and non-collective `finally:` teardown.

## Completed Runs & Local Verification
- **Job `0` (60s 8xH100 Smoke Run, `Part A` v1)**: `ok: true` (`220` clocked steps, `loss: 10.39549 -> 2.443426`, `mem_gb: 18.71`, all scorer checks green).
- **Job `1` (`Part A` v2 standalone benchmark)**: exited `1` at `a9_bench_parity.py:115` (`ShardedInklingMuonH.__init__()` missing optional `act_dtype` kwarg) — fixed in `optim_zero1.py`.
- **`test_a9_abc.py` (`Part A v2 + Part B v4 + Part C` Suite, `af096ada3`)**: **ALL PASS** across:
  1. Direct SM90 Triton kernel tests under `TRITON_INTERPRET=1` (`0.0` bit-exact diff across FP32 & BF16 for `_bucket_pack_grads_2d_kernel`, `_bucket_unpack_multitile_kernel`, `_fold_head_surface_kernel`, `_fold_head_active_quads_kernel`, and Stage-2 `_UnpackBucketPlan(src_override=...)`),
  2. Official 4-shape (`130m`, `300m`, `520m`, `1.2b`) `world=8` bucket/slot invariants,
  3. `world = 1, 4, 8` Gloo FP32 multi-step parity (`base` vs `part_abc` vs `part_ab`), `run_nccl_fp32_unit_tests` (`part_a` `0.0` diff, `part_abc` `max_P_sh_diff = 4.21e-7`, `max_3way_resume_diff = 7.96e-7`), all 7 `SWA`/`EMA` blend modes, `export_folded_eval_state_dict`, `opt.close()`, and `torch.inference_mode()`.
- **`preflight.py`**: **10/10 PASS** on `/workspace/sub_a9_abc_smoke` (`0.14 MiB`, 21 `.py` files, `causal max diff 0.0`, `stateless max diff 0.0`, `grad_modes 0.0`).

## Active / Queued Submission (In-Place Queue Replacement of `Job 2` via `withdraw.sh`, `Rule 9`)
1. **Unified Area A9 (`Part A v2 + Part B v4 + Part C`) 60s 8xH100 Smoke Check (`Rule 10`)**:
   - **Path**: `/workspace/sr54_a9_abc_smoke_v2.tar.gz` (`147 KiB`, `budget.json`: `{"smoke": true, "test_time_adaptation": false}`)
   - **SHA-256**: `7e54d8e95e6eed677500275466533ff89a8db9b9d9ef060a2fd9112db6505047`
   - **Replaces**: Queued `Job 2` (`/workspace/sr54_a9_abc_smoke.tar.gz`, SHA-256 `12365b2f962f751fb65fbc1f1b6d81f7f17e96afeb96b5517660d102d25b3c44`, which had a kernel-signature mismatch in `verify_sr27_cuda` and lacked `Part B v4` + the 4 cluster hardenings).
   - **Expected Result**: `ok: true` with SM90 hardware `0.0`-diff kernel self-checks (`verify_bucket_pack_cuda` + `verify_sr27_cuda`), ~220+ clocked 8xH100 `130M` `part_abc` steps, clean `opt.close()` teardown, `roundtrip_check: true`, `causal_check: true`, `stateless: true`, `dev_access: []`.

## Pre-Packed Next Submission (`Rule 3` — Ready to Submit Immediately After Smoke `ok: true`)
2. **Unified Area A9 3-Arm 4-Shape (`130M`, `300M`, `520M`, `1.2B`) Paired Benchmark + 200-Step `seed=0` Parity Run**:
   - **Path**: `/workspace/sr54_a9_abc_bench_parity.tar.gz` (`144 KiB`, `budget.json`: `{"test_time_adaptation": false}`)
   - **SHA-256**: `47ab1117b4d616fc2b9c14cf4bbb2271525257ba028bf846000af013ec1a6611`
   - **Expected Result**: Full 3-arm (`base`, `part_a`, `part_abc`) paired median `ms/step` (`max over ranks` after 20 warmup steps), decomposed `(bwd_ms, opt_ms, peak_mem_gb)`, and `step-1`/`max`/`final` `|dLoss|` across all 4 official ladder shapes (`130M`, `300M`, `520M` on `gd_g1`, `1.2B` on `gd_g1h128`), plus 200-step `seed=0` `130M` parity + official judge Dev scoring under `torch.inference_mode()`, ready to report in `#07bb46e` (`Rule 12`).
