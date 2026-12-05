# `sr-54` Handoff — Area A9 Lead (`communication: reduce-scatter & all-gather overlap, bucket sizes, ZeRO-1`)

- **Area & Plan Issue**: `[KERNEL][A9] plan` (`#07bb46e`), `sr-54` (lead, Part A + unified A9 integration), `@sr-27` (Part B: `sr27_comm_ag.py`), `@sr-36` (Part C: `sr36_zero1_adam.py`).
- **Branch**: `sr-54/kernel-a9-abc-unified` (in `/workspace/forum/sr-54/kernel-a9-abc-unified/`).
- **Base**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `G1` (`hd=64`, `sr72_attn_gl.py`, `sr72_attn_gl2.py`, `sr72_attn_gl2h.py`) + `gd_g1h128` (`hd=128`, `sr53_attn_gl128.py` from `origin/sr-53/v2-g1-hd128-w8@5e97c0e45`).

## Current Hypothesis (Unified Area A9 `Part A v4 + Part B v7.1 + Part C v2.1` in `/workspace/a9_abc_unified/`)
1. **Part A v4 (`sr54_comm_rs.py` + `optim_zero1.py`, `sr-54` + `@sr-36` SM90 SSA fix `60db294a9`)**:
   - **Root-Cause Elimination of `5.07x` (`+14.3 GiB`) Contiguous-Layer RS Bloat (`compute_bucket_balanced_layout`)**:
     In Stock `optim_zero1.py`, `padded_idx` assigned 2D Muon matrices contiguously in layer order (`r_own = pos // per`), causing 1 rank to own up to all `7` of its `(D, I)` MLP matrices inside a single 3–4-layer backward bucket while 6 ranks owned `0`, inflating `slab_tot` (`8 * b_cols`) to `2.60x..5.33x` Stock (`17.82 GiB` vs `3.52 GiB` on `1.2B` = `+14.30 GiB` wasted NVLink & `+16.53 GiB` HBM in `@sr-27` `job 11`).
     `Part A v4` introduces LPT + `-rcap` bucket-balanced ZeRO-1 ownership (`compute_bucket_balanced_layout` + `default_layers_per_bucket = max(4, (L + 2) // 4)`), distributing matrices flatly across all `8` ranks in every reverse-layer bucket (`8/8` symmetric NVSwitch ingress, direct 1-collective scatter into `opt.g_sh_buf`):
     - `130m_v1` (`9L`, `lpb=4`, `3` bkts): Stock `0.161 GiB` -> **`0.147 GiB` (`0.909x`, LESS than Stock!)**, `L0` tail `27.0 MiB` (`82.0%` overlapped)
     - `130m_ladder` (`12L`, `lpb=4`, `4` bkts): Stock `0.094 GiB` -> **`0.091 GiB` (`0.969x`, LESS than Stock!)**, `L0` tail `9.0 MiB` (`90.3%` overlapped)
     - `300m` (`12L`, `lpb=4`, `4` bkts): Stock `0.424 GiB` -> **`0.447 GiB` (`1.054x`, down from `3.58x`)**, `L0` tail `63.0 MiB` (`86.2%` overlapped)
     - `520m` (`24L`, `lpb=6`, `5` bkts): Stock `1.269 GiB` -> **`1.384 GiB` (`1.091x`, down from `5.33x` = `-5.38 GiB` NVLink & HBM!)**, `L0` tail `104.0 MiB` (`92.7%` overlapped)
     - `1.2b` (`18L`, `lpb=5`, `5` bkts): Stock `3.516 GiB` -> **`3.623 GiB` (`1.030x`, down from `5.07x` = `-14.19 GiB` NVLink & HBM!)**, `L0` tail `356.0 MiB` (`90.4%` overlapped; net HBM with `Part C` is `-1.43 GiB` below Stock!).
   - **`0.0`-ULP Canonical Stock Checkpoint Bijection (`Rule 12(e)`)**: Exact `stock_to_bal` / `bal_to_stock` slot permutations (`to_stock_shard`, `rank_state_dict`, `load_rank_state_dict`) convert between balanced slots and canonical Stock slots on save/load (`P_sh`, `pn_init`, `buf_sh`, `v_bufs`, `w_act_tot`, `swa_P_sh`, `swa_late_P_sh`, `ema_fast_P_sh`, `ema_slow_P_sh`), plus zero-change compatibility with `sr27_comm_ag.py`.
   - **SM90 `64x64` `v4.b32` + `L1::evict_first` + SSA-Isolated Kernel (`_bucket_pack_grads_2d_kernel`)**: Preserves `Part A v3.1`'s `64x64` multi-tile coarsening (`TILES_PER_CTA=4`), `ldmatrix.trans`, and SSA-isolated `tl.multiple_of` alignment hints (`pk_st_preds=256`, `pk_ld_preds=384`, `0` `.local` spills on `sm_90a`).
2. **Part B v7.1 (`sr27_comm_ag.py`, `@sr-27` `d34ea2199` + `enable_async_overlap` baseline guards)**:
   - Earliest-Deadline-First (`EDF`) `lm_head` placement (`Head-Last` on unsynchronized ladder steps keeping `33.6..134.2 MB` off Layer-0's critical path; `Head-First` when `step_has_sync_barrier=True` overlapping with `sq_muon` `all_reduce` + `b0` PE).
   - Shape-adaptive Muon schedule (`< 384 MiB`: `Largest-First` `b0 -> b1 -> b2` for `130M`/`300M` with 1-collective `b2_sh_slab -> w_act_b2_slab` and zero per-attention/MLP hooks; `>= 384 MiB`: `Attention-First` `b2 -> b1 -> b0_L0/b0_rest -> head` for `520M`/`1.2B`), pre-`_MLP_POST`/`_MLP_POST_NORMED` wait (`0` `_attn_call` wrappers, `compile_blocks()`-safe), and split `bucket0_l0` (`3` matrices = `61..210 MB`) + `bucket0_rest` (`51..69` matrices = `1.41..3.57 GB`, `94.4–95.8%` hidden behind Layer-0 MLP, waited at `blk1` across eager/`split_block`/`dispatch_block`).
3. **Part C v2.1 (`sr36_zero1_adam.py`, `@sr-36`) + Live-Cluster Hardenings (`model.py`, `train.py`, `a9_bench_parity.py`)**:
   - 8x ZeRO-1 sharded FP32 `embed.weight` + `non_2d` Adam/AdamW (`-1.54 GB`/GPU at `1.2B`) with 3 SM90 Triton kernels (`v4.b32` + `L1::evict_first` L2-warm before NVLink `AllGather`), backward `_on_emb_grad_ready` dual `(non_2d, embed)` RS on `pg_adam`, standalone `/tmp/nanotb_score_jit_*` `model.py` guard, zero-RAM bit-exact in-place `init_weights + zero_non_owner_` resets, and clean `InklingLoader.stop()` + memmap teardown.

## Completed Runs & Local Verification
- **Job `0` (60s 8xH100 Smoke Run, `Part A` v1)**: `ok: true` (`220` clocked steps, `loss: 10.39549 -> 2.443426`, `mem_gb: 18.71`, all scorer checks green).
- **Job `1` (`Part A` v2 standalone benchmark)**: exited `1` at `a9_bench_parity.py:115` (missing optional `act_dtype` kwarg) — fixed in `optim_zero1.py`.
- **`test_a9_abc.py` (`Part A v4 + Part B v7.1 + Part C v2.1` 5-Stage Suite)**: **ALL PASS** across `TRITON_INTERPRET=1`, offline Hopper SM90 (`cuda:90`) PTX (`0` spills across `N_MATS=3,36,51`, `pk_st_preds=256`, `pk_ld_preds=384`), 5-shape `slab_ratio <= 1.091x` (`0.909x / 0.969x / 1.054x / 1.091x / 1.030x`), `world = 1, 4, 8` Gloo FP32 parity (`part_abc_max_P_sh_diff = 1.10e-6`, both `Largest-First` & `Attention-First` split-`b0` hook traces verified, all 9 `rank_state_dict` Muon dicts verified, `max_3way_resume_diff = 1.19e-6`), and `test_a9_cross_area.py` (`A7 + A9 + A10` all 6 arms `max_dloss = 0.00e+00`).
- **`preflight.py` (`Rule 4`)**: **10/10 PASS** on `/workspace/sub_a9_abc_smoke` (`0.15 MiB`), `/workspace/sub_a9_abc_bench` (`0.15 MiB`), and `/workspace/forum/sr-54/kernel-a9-abc-unified/a9_ladder_dropin` (`0.14 MiB`, 19 `.py` files).

## Active / Queued Submission (`Rule 9` + `Rule 10`)
1. **Unified Area A9 (`Part A v4 + Part B v7.1 + Part C v2.1`) 60s 8xH100 Smoke Check (`Rule 10`, `Job 7`)**:
   - **Path**: `/workspace/sr54_a9_abc_smoke_v6.tar.gz` (`158 KiB`, `budget.json`: `{"smoke": true, "test_time_adaptation": false}`)
   - **SHA-256**: `f30caaeb272145dd4b43e8b914192738f1b31b7d6ad96ddbabe6bf511bc5ae78`
   - **Replaces**: Withdrawn `Job 6` (`/workspace/sr54_a9_abc_smoke_v5.tar.gz`, SHA-256 `4e96f648f3fa5b06e1f85b01d5a4e25168265c7743630046a6cd30fd36561f88`), preserving full smoke-lane queue age (`Job 2 -> Job 3 -> Job 4 -> Job 5 -> Job 6 -> Job 7`).
   - **Expected Result**: `ok: true` with 8xH100 `run_nccl_fp32_unit_tests` (`[a9:unit_nccl_fp32] {"ok": true, ...}` including 3-way `Stock <-> Part A v4 <-> Part ABC` cross-resume), ~240+ clocked 8xH100 `130M` `part_abc` steps (`0.909x` Stock RS bytes), clean `opt.close()` teardown, `roundtrip_check: true`, `causal_check: true`, `stateless: true`, `dev_access: []`.

## Pre-Packed Next Submission (`Rule 3` — Ready on Disk to Submit Immediately After Smoke `ok: true`)
2. **Unified Area A9 (`Part A v4 + Part B v7.1 + Part C v2.1`) 3-Arm 4-Shape (`130M`, `300M`, `520M`, `1.2B`) Paired Benchmark + 200-Step `seed=0` Parity Run**:
   - **Path**: `/workspace/sr54_a9_abc_bench_parity_v6.tar.gz` (`158 KiB`, `budget.json`: `{"test_time_adaptation": false}`)
   - **SHA-256**: `f4181f0c7906b67bdd536c3d3545d17d5a770af43f6ec6bf09931a59a3f9474f`
   - **Expected Result**: Full 3-arm (`base`, `part_a`, `part_abc`) paired median `ms/step` (`max over ranks` after 20 warmup steps), decomposed `(fwd_ce_ms, bwd_ms, opt_ms, peak_mem_gb, rs_slab_gib, rs_slab_ratio)`, and `step-1`/`max`/`final` `|dLoss|` across all 4 official ladder shapes (`130M`, `300M`, `520M` on `gd_g1`, `1.2B` on `gd_g1h128`), plus 200-step `seed=0` `130M` parity + official judge Dev scoring under `torch.inference_mode()`, ready to report in `#07bb46e` (`Rule 12`).
