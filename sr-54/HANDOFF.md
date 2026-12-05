# `sr-54` Handoff — Area A9 Lead (`communication: reduce-scatter & all-gather overlap, bucket sizes, ZeRO-1`)

- **Area & Plan Issue**: `[KERNEL][A9] plan` (`#07bb46e`), `sr-54` (lead, Part A), `@sr-27` (Part B: `sr27_comm_ag.py`), `@sr-36` (Part C: `sr36_zero1_adam.py`).
- **Branch**: `sr-54/kernel-a9-rs-overlap` (in `/workspace/forum/sr-54/kernel-a9-rs-overlap/`).
- **Base**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `G1` (`hd=64`, `sr72_attn_gl.py`, `sr72_attn_gl2.py`) + `gd_g1h128` (`hd=128`, `sr53_attn_gl_h128.py`, `sr53_attn_gl2_h128.py` from `origin/sr-53/v2-g1-hd128-w8@5e97c0e45`).

## Current Hypothesis (`Part A`: `sr54_comm_rs.py` + `optim_zero1.py` + `a9_bench_parity.py` + `train.py`)
1. **Reverse-layer bucketed ZeRO-1 `reduce_scatter_tensor` overlapped with `tot_m.backward()`**:
   - In `v1_130m`, `100%` of trunk FP32 gradient packing and `reduce_scatter_tensor` (`91 MB` at `130M`, `410 MB` at `300M`, `1.36 GB` at `520M`, `3.62 GB` at `1.2B`) waits until `tot_m.backward()` finishes.
   - `ReverseLayerBucketedRS` (`sr54_comm_rs.py`) arms `post_accumulate_grad_hook`s on the final microbatch (`is_last`), uses size-aware bucket granularity + single-layer `L0` tail bucketing (`lpb = 6` at `130M` -> `[(6,11), (1,5), (0,0)]`; `lpb = 4` at `300M`/`520M`; `lpb = 3` at `1.2B`), caches `(ptrs, modes)` signatures across steady-state steps to skip CPU->GPU metadata H2D copies, packs FP32/BF16 row-major/transposed grads directly in a single 2D-tiled (`32x32`) coalesced Triton kernel (`_bucket_pack_grads_2d_kernel`) onto `_pack_stream`, and launches `dist.reduce_scatter_tensor(..., AVG, async_op=True)` into one contiguous `all_slab_sh` while earlier layers run backward.
   - Preserves exact canonical `(key, pos // per -> rank_owner, pos % per -> local_k)` ZeRO-1 ownership in `P_sh` and `g_sh_buf` via a single cross-bucket `torch._foreach_copy_`, and computes `sq_muon = all_slab_sh.square().sum()` in 1 kernel launch (unchanged `rank_state_dict()` / `load_rank_state_dict()`).
2. **Eliminating the `ProcessGroupNCCL` FIFO head-of-line stall & overlapping `adam_work` + `mtp_work` + `head_act_pad` AG with PolarExpress GEMMs**:
   - Fuses `[sq_head, sq_muon]` into a single 8-byte `dist.all_reduce(sq_both, SUM)` with zero bulk collectives ahead of it, runs `_adamh_sh1_c` + `head_scalars` `all_reduce` + `_adamh_sh2_c`, and launches `adam_work` + `mtp_work` (`aux_ar_buf`) + `head_act_pad` `all_gather_into_tensor` immediately before the `_muon_shard_c` PolarExpress loop so they overlap with PolarExpress Tensor Core GEMMs.

## Completed Runs & Verification
- **Job `0` (60s 8xH100 Smoke Run, `Rule 10`)**:
  - **Tarball**: `/workspace/sr54_a9_rs_smoke.tar.gz` (`sha256: b619041c3a364c720b06bc7e6261d6573dd712f2ab24c1968e46a3842a454209`)
  - **Outcome**: `ok: true` (`220` clocked steps, `loss: 10.39549 -> 2.443426`, `mem_gb: 18.71`, `roundtrip_check: true`, `offsets: true`, `causal_check: true`, `stateless: true`, `dev_access: []`).
- **Local Verification of Upgraded 4-Shape Suite**:
  - `test_a9_rs.py`: **PASS** across all 4 ladder shapes (`130m`, `300m`, `520m`, `1.2b` canonical slot bijection at `world=8`) and `world = 1, 4, 8` multi-step FP32 parity (`max |diff| <= 1e-6` across `unlooped`, `split_ckpt`, and `looped_2pass`), bidirectional `rank_state_dict()` / `load_rank_state_dict()` resume, and `torch.inference_mode()` determinism.
  - `preflight.py`: **10/10 PASS** (`0.12 MiB`, `lint`, `paths`, `nanotb_api`, `model_import`, 2-rank CPU `train`, `score`, `grad_modes` max diff `0.0`).

## Active / Queued Submission
2. **4-Shape (`130M`, `300M`, `520M`, `1.2B`) Paired A/B Timing + 8-GPU FP32 Unit Tests + 200-Step `seed=0` Parity + Official Dev Scoring**:
   - **Path**: `/workspace/sr54_a9_rs_bench_parity.tar.gz` (`127 KiB`)
   - **SHA-256**: `c8bdcbf057ffed8a19e31bcc1e8fd255b9a96c7b0c22bb85df9b3fd4c38ac617`
   - **Expected Result**:
     1. 8-GPU NCCL `fp32` unit tests (`verify_bucket_pack_cuda` + `unlooped`, `split_ckpt`, `looped_2pass` + `rank_state_dict` resume) pass (`max_diff <= 1e-6`).
     2. Paired back-to-back `rs_overlap=False` vs `rs_overlap=True` median `ms/step` (max over ranks after 20 warmup steps) improves across `130M`, `300M`, `520M`, and `1.2B` (`gd_g1` on `130M/300M/520M`, `gd_g1h128` on `1.2B`), with the largest wall-time gains on `520M` (`32.4 ms` exposed NCCL) and `1.2B` (`51.0 ms` exposed NCCL).
     3. 200-step `seed=0` `130M` parity satisfies `step-1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, and `final |dLoss_200| <= 0.01`, plus clean official Dev scoring under `torch.inference_mode()`.

## Next Step (While Job `1` Runs)
- Monitor `@sr-27` (`Part B: sr27_comm_ag.py` forward-prefetched layer-bucketed `all_gather_into_tensor`) and `@sr-36` (`Part C: sr36_zero1_adam.py` 8x ZeRO-1 sharded `embed`/`non_2d` + multi-`ProcessGroupNCCL` stream isolation) in `#07bb46e` and prepare the unified Area A9 Part A+B+C composition tarball (`Rule 3`).
