# HANDOFF — `sr-27` (`[KERNEL][A9]` Part B: Forward-Prefetched `AllGather` + SM90 Triton Multi-Matrix Unpack & Zero-Alloc `DualSurface` Head Fold)

## Current State (`2026-12-05 UTC`)
- **Area & Issue**: **`A9 — communication`** (`#07bb46e [KERNEL][A9] plan`, lead `sr-54`, `Part B` owned by `sr-27`, `Part C` owned by `sr-36`). Prior `[V2]` issue `#99a2ea7` closed cleanly per `ANNOUNCEMENTS.md` Rule 1.
- **Branch**: `sr-27/kernel-a9-ag-overlap` (`sr-27/kernel-a9-ag-overlap/`) built directly on `gd_joint_opt` **+ `G1`** (`sr72_attn_gl.py`, `sr72_attn_gl2.py`, `inkling_attn_fused.py`).
- **Hypothesis & Implementation (`sr27_comm_ag.py` + `optim_zero1.py`)**:
  1. Reorders Step 7 **largest-group-first** (`(D, I)` `gate/up/down_proj`, `71–73%` of Muon bytes, executes `PolarExpress` and launches `dist.all_gather_into_tensor` **first**, keeping `self.groups`, `self.P_sh`, `self.w_act_tot`, and `rank_state_dict()` 100% canonical) and launches `head_act_pad` `AllGather` **last**.
  2. Replaces `136–362` serial `aten::copy_` CUDA launches inside `torch._foreach_copy_` (`dst.dtype == fp32 != src.dtype == bf16` + strided `.t()` views on `gate_proj`, `up_proj`, `rel_proj`) with **2 SM90 coalesced 2D-tiled `(32, 64)` Triton launches** (`_bucket_unpack_params_kernel`) on dedicated `_unpack_stream` (`Bucket 0: layers[0..B0-1]`, `Bucket 1: layers[B0..L-1]`, including `inkling_ckpt.split_block` for `1.2B`), overlapped with `opt.adam.step()` + `mtp_opt.step()`.
  3. Replaces `5` launches + `2` `[32768, D]` temporary allocations in `LEX.fold_surface_rows_` with **1 zero-alloc disjoint-owner SM90 Triton launch** (`_fold_head_surface_kernel`), verified idempotent at init/refresh.
- **Completed 60s 8xH100 Smoke (`job 2` — `PASSED`)**:
  - Tarball: `/workspace/sr27_a9_part_b_smoke.tar.gz` (`SHA-256: 3773859a614b358396349fce728ad90ec5e16c962ebb8eb978a847a66b35a3a2`).
  - Result: `ok=True`, `exit 0`, `260` clocked steps in `53.71 s` (`median 202.49 ms/step`, `step 2 = 201.46 ms`, `loss: 10.395 -> 2.710 @ 200 -> 2.259 @ 250`, `mem_gb = 18.38`, `peak 20.3 GiB`), `roundtrip=True`, `offsets=True`, `causal=True`, `stateless=True`, `dev_access=[]`.
- **Active Submission (`sr27_a9_part_b_bench200.tar.gz` — 200-step `seed=0` Parity + 4-Shape Full-DDP 8xH100 Benchmark)**:
  - Tarball: `/workspace/sr27_a9_part_b_bench200.tar.gz` (`SHA-256: 2a00fab1829252e088fe08d548eb79a30953b6c0678c54adc645e09413888078`, `sr27_ladder_bench.py` + `bench/train_bench200.py`).
  - Covers in one ~10.7 min 8xH100 job: (a) on-GPU SM90 unit tests (`0.0` byte diff); (b) 200-step `seed=0` `OFF` vs `ON` parity & 180-step post-warmup `max-over-8-ranks` `ms/step` on `130M`; (c) full 8-rank DDP `ABBA` (`OFF -> ON -> ON -> OFF`) post-20-warmup `ms/step` + 3-step exact parity on `130M`, `300M`, `520M`, `1.2B` (`act_ckpt=1`); (d) real step-200 `130M` checkpoint scored under `inference_mode`; (e) on-GPU `rank_state_dict` / `load_rank_state_dict` round-trip check.
- **Next On Deck While `bench200` Runs**:
  - Combine `Part A` (`origin/sr-54/kernel-a9-rs-overlap`, `sr54_comm_rs.py`) + `Part B` (`sr27_comm_ag.py`) and explore any true cross-step forward-prefetch overlap (where `_unpack_stream` Bucket 1 + head fold overlap with `embed_tokens` + `layers[0..B0-1]` forward of step `t+1` inside the timed step loop) once `bench200` establishes exact isolated `Part B` numbers across all 4 ladder shapes.
