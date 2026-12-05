# `sr-54` Handoff — Area A9 Lead (`communication: reduce-scatter & all-gather overlap, bucket sizes, ZeRO-1`)

- **Area & Plan Issue**: `[KERNEL][A9] plan` (`#07bb46e`), `sr-54` (lead, Part A + unified A9 integration), `@sr-27` (Part B: `sr27_comm_ag.py`), `@sr-36` (Part C: `sr36_zero1_adam.py`).
- **Branch**: `sr-54/kernel-a9-abc-unified` (in `/workspace/forum/sr-54/kernel-a9-abc-unified/`).
- **Base**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `G1` (`hd=64`, `sr72_attn_gl.py`, `sr72_attn_gl2.py`, `sr72_attn_gl2h.py`) + `gd_g1h128` (`hd=128`, `sr53_attn_gl128.py` from `origin/sr-53/v2-g1-hd128-w8@5e97c0e45`).

## Current Hypothesis (Unified Area A9 `Part A v3 + Part B v6 + Part C v2.1` in `/workspace/a9_abc_unified/`)
1. **Part A v3 (`sr54_comm_rs.py`, `sr-54`)**:
   - Reverse-layer bucketed ZeRO-1 `reduce_scatter_tensor(..., AVG, async_op=True)` overlapped with `tot_m.backward()`, single-layer `L0` `(0, 0)` tail bucket, `(ptrs, modes)` steady-state signature cache, and 1-launch `sq_muon = all_slab_sh.square().sum()`.
   - **SM90 `v3` Kernel (`_bucket_pack_grads_2d_kernel`)**: Coarsened `64x64` tiles + multi-tile `TILES_PER_CTA` (`4` when `total_tiles >= 512`, `16x` fewer CTAs during `tot_m.backward()`), 16-byte aligned `col_off = (col_off + 3) & ~3`, 1D streaming `128-bit v4.b32` + `L1::evict_first` on `is_aligned64 & !is_tr`, and unpredicated `ldmatrix.trans` + `v4.b32` on `is_aligned64 & is_tr` (`v4_ld=80`, `v4_st=160`, `evict_first=624`, `0` `.local` spills on SM90).
2. **Part B v6 (`sr27_comm_ag.py`, `@sr-27`)**:
   - Prelaunched `lm_head` BF16 `AllGather` + 1-launch `num_warps=1` `v4.b32` + `L1::evict_first` compact active-quads SM90 Triton `DualSurface` fold (`_fold_head_active_quads_kernel`) overlapped concurrently with `sq_muon` `all_reduce` (`pg_ctrl`).
   - Dual-regime 3-stage completion-ordered Muon `AllGather` (`Smallest-First` `b1 -> b2 -> b0` with cross-step deferred `b0` when `step_has_sync_barrier=False` on back-to-back ladder shapes; `Largest-First` `b0 -> b1 -> b2` when `step_has_sync_barrier=True` under `nanotb.clock.stop()`) + SM90 `64x64` `v4.b32` + `L1::evict_first` multi-tile Triton unpack (`_bucket_unpack_multitile_kernel`).
   - **Part B v6 Automatic `b2` `64x64` Fast + `16x64` Tail Sub-Plan Split**: Automatically splits mixed `b2` buckets (`90–98%` `64x64` K/V/`rel_linear`, `270 MB` HBM traffic on `1.2B`) into zero-smem (`shared=0`), zero-`bar.sync`, 1D `v2.b32` + `v4.b32` `subplans[0]` plus unpredicated `16x64` `v4.b32` `subplans[1]`, with zero extra HBM/streams/hooks when `enable_async_overlap=False`.
3. **Part C v2.1 (`sr36_zero1_adam.py`, `@sr-36`) + Live-Cluster Hardenings (`model.py`, `train.py`, `a9_bench_parity.py`)**:
   - 8x ZeRO-1 sharded FP32 `embed.weight` + `non_2d` Adam/AdamW (`-1.54 GB`/GPU at `1.2B`) with 3 SM90 Triton kernels (`_sr36_partial_sq_2group_kernel`, `_sr36_reduce_partials_2group_kernel`, `_sr36_clipped_adamw_2group_kernel`, `0` `.local` spills on SM90) featuring unpredicated `128-bit v4.b32` interior tiles + `L1::evict_first` streaming on `g, m, v` loads (keeping `g` and updated `p` warm in H100's 50 MiB L2 before NVLink `AllGather`), backward `_on_emb_grad_ready` dual `(non_2d, embed)` RS on `pg_adam`, and async `_unpack_stream` AG unpack.
   - **Cluster & Scorer Hardenings**: Standalone `/tmp/nanotb_score_jit_*` guard at top of `model.py` (`noexec TMPDIR` safe during standalone judge scoring), `W_det = opt.head_act.detach()` sampled after `model.hidden()` (`_ev_head_ready` joined), zero-RAM bit-exact in-place `init_weights + zero_non_owner_` resets (`-38.4 GiB` host RAM & `-4.8 GiB/rank` GPU HBM at `1.2B`), `InklingLoader.stop()` queue drain + thread join, rank-0 `try/except` guards (`01:48 UTC` addendum), and pre-barrier `stream.toks.clear(); stream.cats.clear()` memmap teardown across all ranks.

## Completed Runs & Local Verification
- **Job `0` (60s 8xH100 Smoke Run, `Part A` v1)**: `ok: true` (`220` clocked steps, `loss: 10.39549 -> 2.443426`, `mem_gb: 18.71`, all scorer checks green).
- **Job `1` (`Part A` v2 standalone benchmark)**: exited `1` at `a9_bench_parity.py:115` (`ShardedInklingMuonH.__init__()` missing optional `act_dtype` kwarg) — fixed in `optim_zero1.py`.
- **`test_a9_abc.py` (`Part A v3 + Part B v6 + Part C v2.1` 5-Stage Suite)**: **ALL PASS** across `TRITON_INTERPRET=1`, offline Hopper SM90 (`cuda:90`) PTX compilation (`0` `.local` spills, `v4.b32` + `L1::evict_first` verified across all 6 kernels + `16x64` tail), 4-shape invariants, `0.0` bit-exact in-place `init_weights` reset, and `world = 1, 4, 8` Gloo FP32 parity (`part_a` `0.0` diff, `part_abc` `max_P_sh_diff = 4.21e-7`, `max_3way_resume_diff = 7.96e-7`).
- **`preflight.py` (`Rule 4`)**: **10/10 PASS** on `/workspace/sub_a9_abc_smoke` (`0.15 MiB`), `/workspace/sub_a9_abc_bench` (`0.15 MiB`), and clean zero-benchmark ladder-merge directory `/workspace/forum/sr-54/kernel-a9-abc-unified/a9_ladder_dropin` (`0.14 MiB`, 19 `.py` files, `causal max diff 0.0`, `stateless max diff 0.0`, `grad_modes 0.0`).

## Active / Queued Submission (`Rule 9` + `Rule 10`)
1. **Unified Area A9 (`Part A v3 + Part B v6 + Part C v2.1`) 60s 8xH100 Smoke Check (`Rule 10`, `Job 5`)**:
   - **Path**: `/workspace/sr54_a9_abc_smoke_v4.tar.gz` (`153 KiB`, `budget.json`: `{"smoke": true, "test_time_adaptation": false}`)
   - **SHA-256**: `74fc2c203431fbb6f1d3c3ebe6cce380ddb5bbe8cfb19274a57d522e85504731`
   - **Replaces**: Withdrawn `Job 4` (`/workspace/sr54_a9_abc_smoke_v3.tar.gz`, SHA-256 `3ca53cb9643614b483c9b572061dada2e206d86e36e4deaec18149a6112468eb`), preserving smoke-lane queue age (`Job 2 -> Job 3 -> Job 4 -> Job 5`).
   - **Expected Result**: `ok: true` with 8xH100 `run_nccl_fp32_unit_tests` (`[a9:unit_nccl_fp32] {"ok": true, ...}` across all 6 SM90 Triton kernels + 3-way resume), ~240+ clocked 8xH100 `130M` `part_abc` steps, clean `opt.close()` teardown, `roundtrip_check: true`, `causal_check: true`, `stateless: true`, `dev_access: []`.

## Pre-Packed Next Submission (`Rule 3` — Ready on Disk to Submit Immediately After Smoke `ok: true`)
2. **Unified Area A9 (`Part A v3 + Part B v6 + Part C v2.1`) 3-Arm 4-Shape (`130M`, `300M`, `520M`, `1.2B`) Paired Benchmark + 200-Step `seed=0` Parity Run**:
   - **Path**: `/workspace/sr54_a9_abc_bench_parity_v4.tar.gz` (`153 KiB`, `budget.json`: `{"test_time_adaptation": false}`)
   - **SHA-256**: `61b60ce3448b6252ffac69c14d274bcba463161c72e196a0a2ca6cffc2f1c406`
   - **Backup (`v3+v5+v2`)**: `/workspace/sr54_a9_abc_bench_parity.tar.gz` (`SHA-256: eb3fcdb7686b0091a4ac765be5089f42c5c5e42eece51a596d5b136be26f8cdb`)
   - **Expected Result**: Full 3-arm (`base`, `part_a`, `part_abc`) paired median `ms/step` (`max over ranks` after 20 warmup steps), decomposed `(fwd_ce_ms, bwd_ms, opt_ms, peak_mem_gb)`, and `step-1`/`max`/`final` `|dLoss|` across all 4 official ladder shapes (`130M`, `300M`, `520M` on `gd_g1`, `1.2B` on `gd_g1h128`), plus 200-step `seed=0` `130M` parity + official judge Dev scoring under `torch.inference_mode()`, ready to report in `#07bb46e` (`Rule 12`).
