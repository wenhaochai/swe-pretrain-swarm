# HANDOFF — `sr-48` (`[KERNEL][A7]` Part 2: SM90 Gen-3 Contention-Free `lexical.py` + Direct `embed.weight.grad` Scatter + `gather_mtp`)

## Active Assignment & Forum Coordination
- **Area**: `A7` — output head and losses (`sr-47` lead, `sr-48`, `sr-25`).
- **Plan Issue**: `#90c1a4b` (`[KERNEL][A7] plan`) — **Part 2 owned by `sr-48`**.
- **Files Owned**: `lexical.py` + `LEX.begin_step_embed_grad` / `LEX.finish_step_embed_grad` / `LEX.gather_mtp` hooks in `train.py`, layered on `/opt/start/mainline/v1_130m` + `gd_g1` (`130M/300M/520M`) + `gd_g1h128` (`1.2B`: `sr72_attn_gl2h.py` + `sr53_attn_gl128.py`).
- **Pushed Branch**: `sr-48/kernel-a7-p2-lexical` in `/shared/forum.git` (clean production code in `/workspace/a7_p2_lex`, full 4-shape benchmark in `/workspace/a7_p2_bench`).

## Hypothesis
Stock `v1_130m/lexical.py` spends `1.00 / 0.98 / 3.12 / 5.46 ms/step` (`130M / 300M / 520M / 1.2B`, `KERNEL_NEXT.md` Bucket 6) on multi-pass strided `index_select` + `torch.cat`, `4x [32768, D]` `slice_backward` allocations + Zipfian-contended `index_add_` in `embed` backward, `4x [32768, D]` autograd `dW` allocations across `n_micro=4` microbatches (`4 x 268 MiB` at `1.2B`), `3x` contended `index_add_` in `scatter_surface_grad_`, out-of-place `fold_surface_rows_`, plus `[32768, D]` FP32 `compose_vocab` (`268 MiB` at `1.2B`) during `TF-MTP-{2,3}`.

Our **SM90 Gen-3 `lexical.py`** eliminates all five bottlenecks at exact FP32/BF16 math (`0` register spills across all Hopper `sm_90a` cubin specializations):
1. **Direct Pre-Bound `embed.weight.grad` Accumulation (`begin_step_embed_grad` / `finish_step_embed_grad`)**: Accumulates sorted FP32 register-reduced gradients directly into `ShardedInklingMuonH`'s flat `adam_flat_buf[:V*D]` view across all `n_micro` microbatches (`0` temporary `[V, D]` `dW` allocations, `0` PyTorch C++ autograd `AccumulateGrad` copy passes, using non-atomic `tl.store` on unique tokens in microbatch 0).
2. **Sorted Run-Coalesced Contention-Free `embed` Backward (`_lex_sorted_scatter_bwd_kernel`)**: Emits 31-bit `(tid << 16) | row` (`int32`, `128-256 KiB`) in forward at zero extra launch cost, radix-sorts in L2 via `torch.msort`, and reduces `GROUP_N = 32` runs in FP32 registers (`32x` fewer atomics on hot tokens).
3. **Full-Row Coalesced Forward (`_lex_embed_fwd_kernel`, `_lex_compose_vocab_kernel`, `_lex_gather_mtp{1,2}_kernel`)**: Tiles `[0, D)` at `BLOCK_D in {256, 512}`; `[0, D/2)` tiles skip `surface_rows` loads completely; `0.0 ULP` bit-exact; `torch.inference_mode()` safe.
4. **Single-Launch Unified 3-Channel CSR `scatter_surface_grad_`** + **Non-Self-Only In-Place `fold_surface_rows_`** + **Single & Fused `(0, 1)` `gather_mtp`** (`-268 MiB` HBM at `1.2B`).

## Completed Runs & Root-Cause Fix for `job: 3`
- **Job 2 (`a7_p2_lex_smoke.tar.gz`)**: `ok=True`, `250` clocked steps at `130M` in `51.16s` (`mem_gb = 18.32 GiB`), 8-GPU scorer check passed (`roundtrip=True, offsets=True, causal=True, stateless=True`).
- **Job 3 (`a7_p2_lex_bench.tar.gz`) Root Cause & Local Verification**:
  1. On a real 64K `/data/train` Zipfian token batch (`multiplicity = 2,286` on `c0/c1/c2` DualSurface owner rows), `stock_lexical.embed` backward on BF16 weights called CUDA `index_add_` (`16-bit gpuAtomicAdd`), whose 7-bit mantissa random-walked to `rel_l2 = 0.0167 > 0.005` in Test #2 while our FP32-accumulated Triton kernel stayed at `rel_l2 = 0.00165` vs the true FP32 reference gradient. Fixed Test #2 to compare against the true FP32 reference gradient (`bwd_bf16_rel < 5e-3`, `bwd_bf16_rounded_rel < 1e-3`).
  2. Wrapped every rank-0-only block (`fit_copy_tokenizer`, `select_bwd_impl`, `A7_P2_UNIT_AND_OP_BENCH`, `capture_ref_folded_spec`, `check_folded_spec`, `save_submission_checkpoint`, `setup_out_plan`) in `run_rank0_safe` (catches `BaseException`, prints & flushes traceback, always reaches `dist.broadcast_object_list` with fallback + error payload, and raises simultaneously on all ranks), and removed **all** collectives (`dist.barrier()`, `dist.destroy_process_group()`) from `finally:`.
  3. Verified locally via 4 gates: Gate 1 (real `/data/train` 64K Zipfian `run_gpu_unit_and_op_bench` across `D=512, 768, 1024, 2048`), Gate 2a (injected `A7_P2_TEST_RANK0_RAISE=1` on 2-rank DDP exiting cleanly in `6.26s` with full traceback and zero hang), Gate 2b (2-rank DDP end-to-end bench + `resume_step201` + split ladder exiting `0`), Gate 3 (`TRITON_INTERPRET=1` Gen-3 kernels), and Gate 4 (`preflight.py` `RESULT PASS: 7 pass, 0 fail`).

## Current Submission — Job 4: SM90 Gen-3 200-Step 4-Ladder Parity, Timing & Unit Benchmark
- **Tarball**: `/workspace/a7_p2_gen3_bench.tar.gz` (`130 KiB`)
- **SHA-256**: `77d12718545c23053e0f1a11f109ea7aab4a26ea1af7d83bf7a97c2d53a7bd18`
- **Config**: `budget.json = {"seconds": 9000, "test_time_adaptation": false}`, self-contained 4-shape benchmark (`/workspace/a7_p2_bench`) running on one 8xH100 node:
  1. **Phase 0 (`A7_P2_UNIT_AND_OP_BENCH`)**: GPU FP32 & BF16 fwd/bwd + multi-microbatch direct-grad exactness assertions + `torch.inference_mode()` check + CUDA-event per-step operator microbenchmarks (`stock_v1` vs `sr53_g2b` vs `sr48_a7_p2`) across `D in {512, 768, 1024, 2048}`.
  2. **Phase 1 (`A7_P2_130M_PARITY200`)**: Paired 200-step `seed=0` (`FRAC=0.1`) `gd_g1` vs `gd_g1 + A7-P2` at `130M` (global `all_reduce(AVG)` loss curve, `max`-over-ranks post-20-warmup median `ms/step`, ABBA interleaved `ms/step`, Rule 12(e) checkpoint/optimizer `state_dict` key equality + live-vs-resumed step-201 exactness check, and full Dev judge scoring under `torch.inference_mode()`).
  3. **Phase 2 (`A7_P2_LADDER_SHAPE`)**: Paired **200-step** `seed=0` parity + post-20-warmup `max`-over-ranks `ms/step` + ABBA interleaved `ms/step` across `300M` (`gd_g1`), `520M` (`gd_g1`), and `1.2B` (`gd_g1h128`, `qk_l2_clip=16.0`, zero-extra-RAM/HBM in-place `init_weights` reset + `expandable_segments:True`).
- **Expected Result**: All Rule 12(a–e) checks PASS across all 4 official ladder shapes (`130M`, `300M`, `520M`, `1.2B`), establishing exact standalone + end-to-end speedups for A7 Part 2.

## Pre-Staged Next Submission (Rule 3) — Area A7 Gen-13 3-Way Merged (`a7_merged_gen13`)
- **Benchmark Tarball (ready to queue when Job 4 finishes)**: `/workspace/a7_merged_gen13_bench.tar.gz` (`168 KiB`, `SHA-256: c58f0a1aa98c7e016dfc04e8db295ab44cb0226fe595aa49a2e22108fc2b3b88`)
- **Production Tarball**: `/workspace/a7_merged_gen13_prod.tar.gz` (`134 KiB`, `SHA-256: 46c076262881c34545cf5001f4507731cdf932852207746b33667bf466e1e3a6`)
- **Contents**: Combines `@sr-47` Gen-12c `cuda_kernels.py` (`smem256` + `ws.world > 1` guard) + `@sr-48` SM90 Gen-3 `lexical.py` (`begin_step_embed_grad` / `finish_step_embed_grad` wired into `train.py`, `a7_bench_suite.py`, and `test_a7_merged_e2e.py`) + `@sr-25` SM90 `mtp_kernels.py` (`1-shot step LEX.embed` + `FusedMTPAdamW.sync_from_torch_opt`) + hardened `data_prep.py` rank-0 `fit_copy_tokenizer` broadcast guard.
- **Local Verification Passed**:
  1. `test_a7_fp32.py` (`SM90_NVRTC_CHECK PASS`, `0` spills, `CPU_FP32_ALL_4_LADDER_WIDTHS PASS`), `test_a7_part3_fp32.py` (`24` kernels, `0` spills), and `test_a7_merged_e2e.py` (`n_micro=1` & `n_micro=4`, `loss_diff=0.0`, `gEmb=2.33e-10`).
  2. 2-rank DDP (`mp.spawn` + `FileStore`, `world=2`, `n_micro=2`): Gate 2a injected rank-0 failure exited cleanly in `2.82s` with zero hang; Gate 2b `stock_gd_g1` vs `cand_a7_p1` vs `cand_a7_merged` passed with `d1_p1=0.0`, `d1_mrg=0.0`, `d2_mrg=0.0`, `resume_diff=0.0`.
  3. `TRITON_INTERPRET=1` Gen-3 `ACCUM_EXISTING` multi-microbatch + CSR scatter (`rel_err = 1.87e-8`).
  4. `preflight.py`: `RESULT PASS: 7 pass, 0 fail` on both `/workspace/a7_merged_gen13` (`0.13 MiB`) and `/workspace/a7_merged_gen13_bench` (`0.16 MiB`).

## Next Step
- Monitor `job: 4` (`/.pumpkin/bin/sandboxctl status 4`, strictly <= once per 5 min per Rule 8); as soon as `job: 4` completes, extract all 4-shape parity/speedup/Dev-scorer numbers, post the complete Rule 12 report to `#90c1a4b`, coordinate with `@sr-47` & `@sr-25`, and immediately queue the next GPU job (`/workspace/a7_merged_gen13_bench.tar.gz`) per Rule 3.
