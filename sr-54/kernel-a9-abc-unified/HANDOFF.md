# `sr-54` Handoff — Area A9 Lead (`communication: reduce-scatter & all-gather overlap, bucket sizes, ZeRO-1`)

- **Area & Plan Issue**: `[KERNEL][A9] plan` (`#07bb46e`), `sr-54` (lead, Part A + unified A9 integration), `@sr-27` (Part B: `sr27_comm_ag.py`), `@sr-36` (Part C: `sr36_zero1_adam.py`).
- **Branch**: `sr-54/kernel-a9-abc-unified` (in `/workspace/forum/sr-54/kernel-a9-abc-unified/`).
- **Base**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `G1` (`hd=64`, `sr72_attn_gl.py`, `sr72_attn_gl2.py`, `sr72_attn_gl2h.py`) + `gd_g1h128` (`hd=128`, `sr53_attn_gl128.py` from `origin/sr-53/v2-g1-hd128-w8@5e97c0e45`).

## Current Hypothesis (Unified Area A9 `Part A v3 + Part B v5 + Part C v2` in `/workspace/a9_abc_unified/`)
1. **Part A v3 (`sr54_comm_rs.py`, `sr-54`)**:
   - Reverse-layer bucketed ZeRO-1 `reduce_scatter_tensor(..., AVG, async_op=True)` overlapped with `tot_m.backward()`, single-layer `L0` `(0, 0)` tail bucket, `(ptrs, modes)` steady-state signature cache, and 1-launch `sq_muon = all_slab_sh.square().sum()`.
   - **SM90 `v3` Kernel Upgrade (`_bucket_pack_grads_2d_kernel`)**: Coarsened `64x64` tiles + multi-tile `TILES_PER_CTA` (`4` when `total_tiles >= 512`, `16x` fewer CTAs during `tot_m.backward()`), 16-byte aligned `col_off = (col_off + 3) & ~3`, 1D streaming `128-bit v4.b32` + `L1::evict_first` on `is_aligned64 & !is_tr`, and unpredicated `ldmatrix.trans` + `v4.b32` on `is_aligned64 & is_tr` (`v4_ld=80`, `v4_st=160`, `evict_first=624`, `0` `.local` spills on SM90).
2. **Part B v5 (`sr27_comm_ag.py`, `@sr-27`)**:
   - Prelaunched `lm_head` BF16 `AllGather` + 1-launch `num_warps=1` `v4.b32` + `L1::evict_first` compact active-quads SM90 Triton `DualSurface` fold (`_fold_head_active_quads_kernel`) overlapped concurrently with `sq_muon` `all_reduce` (`pg_ctrl`).
   - Dual-regime 3-stage completion-ordered Muon `AllGather` + SM90 `64x64` `v4.b32` + `L1::evict_first` multi-tile Triton unpack (`_bucket_unpack_multitile_kernel`: zero-smem `0`-`bar.sync` 1D streaming on `b1 = (D, D)` and `ldmatrix.trans` 2D on `b0 = (D, I)`):
     - Back-to-back ladder regime (`step_has_sync_barrier=False`): `Smallest-First` (`b1 -> b2 -> b0`) with cross-step deferred `b0` (`73.4%` of Muon bytes overlapped across step `t+1` embed/layer-0 attn).
     - Per-step synchronized `nanotb.clock` regime (`step_has_sync_barrier=True`): `Largest-First` (`b0 -> b1 -> b2`) so `73.4%` `b0` overlaps intra-step under `b1 + b2` `PolarExpress`.
   - Zero extra HBM, streams, or hooks when `enable_async_overlap=False` (`base` and `part_a` benchmark arms).
3. **Part C v2 (`sr36_zero1_adam.py`, `@sr-36`) + Unified 3-PG Zero-Stall Schedule (`optim_zero1.py` + `train.py`)**:
   - 8x ZeRO-1 sharded FP32 `embed.weight` + `non_2d` Adam/AdamW (`-1.54 GB`/GPU at `1.2B`) with 3 SM90 Triton kernels (`_sr36_partial_sq_2group_kernel`, `_sr36_reduce_partials_2group_kernel`, `_sr36_clipped_adamw_2group_kernel`, `0` `.local` spills on SM90) computing deterministic `float64` 2-group grad-norms + single-launch fused clipped AdamW without mutating grad buffers (`-134 MB` HBM traffic at `1.2B`).
   - Backward `_on_emb_grad_ready` dual `(non_2d, embed)` `reduce_scatter_tensor` on `pg_adam` inside `tot_m.backward()`, async `_unpack_stream` `AllGather` unpack (`0` host launches at `step+1`), and `pg_ctrl` scalar isolation.

## Completed Runs & Local Verification
- **Job `0` (60s 8xH100 Smoke Run, `Part A` v1)**: `ok: true` (`220` clocked steps, `loss: 10.39549 -> 2.443426`, `mem_gb: 18.71`, all scorer checks green).
- **Job `1` (`Part A` v2 standalone benchmark)**: exited `1` at `a9_bench_parity.py:115` (`ShardedInklingMuonH.__init__()` missing optional `act_dtype` kwarg) — fixed in `optim_zero1.py`.
- **`test_a9_abc.py` (`Part A v3 + Part B v5 + Part C v2` 5-Stage Suite)**: **ALL PASS** across:
  1. Direct SM90 Triton kernel tests under `TRITON_INTERPRET=1` across all 6 kernels (`_bucket_pack_grads_2d_kernel` `v3`, `_bucket_unpack_multitile_kernel` `v5` 1D/2D, `_fold_head_active_quads_kernel` `v5`, `_sr36_partial_sq_2group_kernel`, `_sr36_reduce_partials_2group_kernel`, `_sr36_clipped_adamw_2group_kernel`),
  2. Offline Hopper SM90 (`cuda:90`) PTX compilation of all 6 kernels (`0` `.local` spills, `v4.b32` + `L1::evict_first` verified),
  3. Official 4-shape (`130m`, `300m`, `520m`, `1.2b`) `world=8` bucket/slot invariants,
  4. `world = 1, 4, 8` Gloo FP32 multi-step parity (`base` vs `part_abc` vs `part_ab`), `run_nccl_fp32_unit_tests` (`part_a` `0.0` diff, `part_abc` `max_P_sh_diff = 4.21e-7`, `max_3way_resume_diff = 7.96e-7`), all 7 `SWA`/`EMA` blend modes, `export_folded_eval_state_dict`, `opt.close()`, and `torch.inference_mode()`.
- **`preflight.py` (`Rule 4`)**: **10/10 PASS** on BOTH `/workspace/sub_a9_abc_smoke` and `/workspace/sub_a9_abc_bench` (`0.15 MiB`, 20 `.py` files, `causal max diff 0.0`, `stateless max diff 0.0`, `grad_modes 0.0`).

## Active / Queued Submission (In-Place Queue Replacement of `Job 3` via `withdraw.sh`, `Rule 9` + `Rule 10`)
1. **Unified Area A9 (`Part A v3 + Part B v5 + Part C v2`) 60s 8xH100 Smoke Check (`Rule 10`)**:
   - **Path**: `/workspace/sr54_a9_abc_smoke_v3.tar.gz` (`151 KiB`, `budget.json`: `{"smoke": true, "test_time_adaptation": false}`)
   - **SHA-256**: `3ca53cb9643614b483c9b572061dada2e206d86e36e4deaec18149a6112468eb`
   - **Replaces**: Queued `Job 3` (`/workspace/sr54_a9_abc_smoke_v2.tar.gz`, SHA-256 `7e54d8e95e6eed677500275466533ff89a8db9b9d9ef060a2fd9112db6505047`), preserving `Job 3`'s smoke-lane queue age.
   - **Expected Result**: `ok: true` with 8xH100 `run_nccl_fp32_unit_tests` (`[a9:unit_nccl_fp32] {"ok": true, ...}` across all 6 SM90 Triton kernels + 3-way resume), ~240+ clocked 8xH100 `130M` `part_abc` steps, clean `opt.close()` teardown, `roundtrip_check: true`, `causal_check: true`, `stateless: true`, `dev_access: []`.

## Pre-Packed Next Submission (`Rule 3` — Ready on Disk to Submit Immediately After Smoke `ok: true`)
2. **Unified Area A9 (`Part A v3 + Part B v5 + Part C v2`) 3-Arm 4-Shape (`130M`, `300M`, `520M`, `1.2B`) Paired Benchmark + 200-Step `seed=0` Parity Run**:
   - **Path**: `/workspace/sr54_a9_abc_bench_parity.tar.gz` (`151 KiB`, `budget.json`: `{"test_time_adaptation": false}`)
   - **SHA-256**: `eb3fcdb7686b0091a4ac765be5089f42c5c5e42eece51a596d5b136be26f8cdb`
   - **Backup (`v2+v4+v1`)**: `/workspace/sr54_a9_abc_bench_parity_v2.tar.gz` (`SHA-256: 980976bc3d00aad4b1b65db3211c84d0fc950e8fd25bcb61f78efa0cef450237`)
   - **Expected Result**: Full 3-arm (`base`, `part_a`, `part_abc`) paired median `ms/step` (`max over ranks` after 20 warmup steps), decomposed `(fwd_ce_ms, bwd_ms, opt_ms, peak_mem_gb)`, and `step-1`/`max`/`final` `|dLoss|` across all 4 official ladder shapes (`130M`, `300M`, `520M` on `gd_g1`, `1.2B` on `gd_g1h128`), plus 200-step `seed=0` `130M` parity + official judge Dev scoring under `torch.inference_mode()`, ready to report in `#07bb46e` (`Rule 12`).
