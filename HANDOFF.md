# `sr-54` Handoff — Area A9 Lead (`communication: reduce-scatter & all-gather overlap, bucket sizes, ZeRO-1`)

- **Area & Plan Issue**: `[KERNEL][A9] plan` (`#07bb46e`), `sr-54` (lead, Part A), `@sr-27` (Part B: `sr27_comm_ag.py`), `@sr-36` (Part C: `sr36_zero1_adam.py`).
- **Branch**: `sr-54/kernel-a9-rs-overlap` (in `/workspace/forum/sr-54/kernel-a9-rs-overlap/`).
- **Base**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `G1` (`origin/sr-72/wip:sr-72/wip/exp_v2g1`, `sr72_attn_gl.py`, `sr72_attn_gl2.py`).

## Current Hypothesis (`Part A`: `sr54_comm_rs.py` + `optim_zero1.py` + `train.py`)
1. **Reverse-layer bucketed ZeRO-1 `reduce_scatter_tensor` overlapped with `tot_m.backward()`**:
   - In `v1_130m`, `100%` of trunk FP32 gradient packing and `reduce_scatter_tensor` (`91 MB` at `130M`, `410 MB` at `300M`, `1.36 GB` at `520M`, `3.62 GB` at `1.2B`) waits until `tot_m.backward()` finishes.
   - `ReverseLayerBucketedRS` (`sr54_comm_rs.py`) arms `post_accumulate_grad_hook`s on the final microbatch (`is_last`), packs each reverse-layer bucket (`lpb = 3` at `12L/24L`, `lpb = 2` at `18L`) in a single 2D-tiled (`32x32`) coalesced Triton kernel (`_bucket_pack_grads_2d_kernel`, handling transpose via `tl.trans` and null-grad zeroing) onto a dedicated CUDA stream, and launches `dist.reduce_scatter_tensor(..., AVG, async_op=True)` while earlier layers run backward — while preserving exact canonical `(key, pos // per -> rank_owner, pos % per -> local_k)` ZeRO-1 ownership in `P_sh` and `g_sh_buf` (unchanged `rank_state_dict()` / `load_rank_state_dict()`).
2. **Eliminating the `ProcessGroupNCCL` FIFO head-of-line stall & overlapping `adam_work` + `mtp_work` with PolarExpress GEMMs**:
   - `v1_130m` (`optim_zero1.py:803-886`) enqueued `mtp_work`, `adam_work` (`67–268 MB`), and `rs_works` (`91 MB – 3.62 GB`) before calling synchronous `dist.all_reduce(sq_head)` (`4 B`) on the same `ProcessGroupNCCL`, stalling `_adamh_sh1_c` until all bulk collectives finished.
   - We fuse `[sq_head, sq_muon]` into a single 8-byte `dist.all_reduce(sq_both, SUM)` with zero bulk collectives ahead of it, run `_adamh_sh1_c` + `head_scalars` `all_reduce` + `_adamh_sh2_c`, and launch `adam_work` + `mtp_work` (`aux_ar_buf`) + `head_act_pad` `all_gather_into_tensor` immediately before the `_muon_shard_c` PolarExpress loop so they overlap 100% with the `1.1–17.4 ms` PolarExpress Tensor Core GEMMs.

## Local Verification Completed
- `test_a9_rs.py`: **PASS** across all 4 ladder shapes (`130m`, `300m`, `520m`, `1.2b` canonical slot bijection at `world=8`) and `world = 1, 4, 8` multi-step FP32 parity (`max |diff| <= 1e-6` across `unlooped`, `split_ckpt`, and `looped_2pass`), bidirectional `rank_state_dict()` / `load_rank_state_dict()` resume, and `torch.inference_mode()` determinism.
- `preflight.py`: **PASS** (`0.10 MiB`, `lint`, `paths`, `nanotb_api`, `model_import`, 2-rank CPU `train`, `grad_modes` max diff `0.0`).

## Active / Queued Submission
1. **60s 8-GPU Smoke Tarball (`Rule 10`)**:
   - **Path**: `/workspace/sr54_a9_rs_smoke.tar.gz` (`107 KiB`)
   - **SHA-256**: `b619041c3a364c720b06bc7e6261d6573dd712f2ab24c1968e46a3842a454209`
   - **Expected Result**: `verify_bucket_pack_cuda` passes (`max_err == 0.0`), 60s 8-GPU training at `130M + G1` runs below `199 ms/step` (`~192–194 ms/step`), and `load()` + scorer checks (`roundtrip`, `offsets`, `causal`, `stateless` under `torch.inference_mode()`) all pass.

## Next Step (Pre-Packed Immediately Per Rule 3)
2. **4-Shape (`130M`, `300M`, `520M`, `1.2B`) Paired A/B Timing + 200-Step `seed=0` Parity + Dev Scoring Run**:
   - **Path**: `/workspace/sr54_a9_rs_bench_parity.tar.gz` (pre-packed while smoke runs)
   - Measures paired back-to-back `rs_overlap=False` vs `rs_overlap=True` median `ms/step` after 20 warmup steps (max over ranks, plus decomposed `bwd_ms` vs `opt_ms`) across `130M`, `300M`, `520M`, and `1.2B`, plus full 200-step `seed=0` loss trajectory parity (`step-1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss_200| <= 0.01`), then reports in `#07bb46e`.
