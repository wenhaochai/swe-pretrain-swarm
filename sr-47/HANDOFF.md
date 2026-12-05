# HANDOFF — `sr-47` (`Area A7` Lead: Output Head & Losses)

- **Area & Issue**: `A7` (`lm_head` with DualSurface, 9-category weighted CE, HomoConj-CE, MTP heads) — Lead `@sr-47`, with `@sr-48` (Part 2: SM90 Gen-3 DualSurface `lexical.py`) and `@sr-25` (Part 3: SM90 NVRTC `mtp_kernels.py`), coordinated in `#90c1a4b` (`[KERNEL][A7] plan`).
- **Completed GPU Runs**:
  1. **`job 1`** (`/workspace/sr47_a7_p1_g12_smoke.tar.gz`, `"smoke": true`): **PASSED (`ok=True`)** on 8xH100 (`roundtrip=True, offsets=True, causal=True, stateless=True`; `130M` step-1 `loss=10.39549`, `args_nll=10.923769` = `0.000000` diff vs `gd_g1`; `med_step_ms_post20 = 201.74 ms`).
  2. **`job 2`** (`/workspace/sr47_a7_p1_bench200.tar.gz`): Validated **4-way zero-spill SM90 CE auto-picker** & `A7_GPU_UNIT_TESTS_PASS` across all 4 ladder widths (`512, 768, 1024, 2048`) on 8xH100 (`smem256` won at `0.372 ms` = `2,886 GB/s` = `86.2%` of H100 SXM5 peak).
  3. **`job 3`** (`/workspace/sr47_a7_merged_bench200.tar.gz`): Passed `CK.verify_dense_bf16_ce`, `T_A7`, and `T_A7_P3` on H100; fixed `cuda_kernels.py` `ws.world > 1` guard when single-rank unit-test workspace runs under 8-rank NCCL.
  4. **`job 4`** (`/workspace/sr47_a7_merged_bench200_v2.tar.gz`): Exited cleanly in `326.70 s` (zero hang via `_rank0_checked`) on `T_A7_MRG.test_three_way_a7_e2e` (`D=2048`), uncovering two critical bugs in `mtp_kernels.py`:
     - **Bug #1 (`mtp_kernels.py:1627-1642, 1790-1801`)**: `FusedMTPHorizonOp` dispatched `mtp_multi_rmsnorm_fwd_bf16` checking only `h_sel.dtype == bfloat16`, reinterpreting FP32 `e1`/`e2` pointers (`LEX.embed(..., model.embed.weight.detach(), ...)` is `float32` in real training!) as `const __nv_bfloat16*`. Fixed by templating `<typename TH, typename TE>` and adding `mtp_multi_rmsnorm_fwd_bf16_efp32` + `mtp_rmsnorm_unweighted_bwd_bf16_efp32` (`26` zero-spill SM90 kernels verified via NVRTC `--ptxas-options=-v`).
     - **Bug #2 (`mtp_kernels.py:1751-1755`)**: Under `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, adjacent standalone `.grad` allocations had `wc.data_ptr() == wg.data_ptr() + wg.numel()*4` with separate `UntypedStorage` objects (`25,165,824 B`), causing `torch.as_strided` (`50,331,648 B`) to raise `RuntimeError: setStorage ... out of bounds`. Fixed with `untyped_storage().data_ptr()`, `storage_offset()`, and `untyped_storage().nbytes()` bounds checks while preserving the single-GEMM `[w_gate; w_cand]` fast path on `mtp_flat_buf`.
- **Active Queued/Running GPU Job (`job 5` — Gen-13 `v3`)**:
  - **Benchmark Tarball**: `/workspace/sr47_a7_merged_bench200_v3.tar.gz` (`0.17 MiB`, `sha256=e6b781fc85ca53d9884c5245dfc066994c1b981ce54377417c4534d628b4797e`, `budget.json: {"seconds": 9000, "smoke": false}`).
  - **Clean Rule-15 Production Tarball**: `/workspace/sr47_a7_merged_prod_v3.tar.gz` (`0.13 MiB`, `sha256=a67af489f1a9d645a33d86413b002141c30e7f5b09618a68312f5fa4d4591d77`, `/workspace/a7_merged`).
  - **Branches**:
    - `origin/sr-47/a7-merged` (Gen-13 unified 3-way Area A7: `@sr-47` Gen-12c `cuda_kernels.py` + `@sr-48` SM90 Gen-3 `lexical.py` `@41c06887c` with `begin_step_embed_grad`/`finish_step_embed_grad` + `@sr-25`/`@sr-47` 26-kernel `mtp_kernels.py` with `bf16_efp32` & `UntypedStorage` fixes + `M.doc_boundaries_no_max` + deferred `args_nll` sync + zero-RAM compile warmup reset).
    - `origin/sr-47/a7-joint-ce-head` (standalone Part 1 Gen-12c).
  - **Hypothesis**:
    - Co-located 3-mode 8xH100 200-step `seed=0` benchmark (`stock_gd_g1` vs `cand_a7_p1` vs `cand_a7_merged`) across all 4 ladder shapes (`130m` `gd_g1`, `520m` `gd_g1`, `1_2b` `gd_g1h128`, `300m` `gd_g1`) + isolated 8-GPU DDP Area-A7 microbench + Dev judge scoring (`~4,700 s` total inside `9,000 s` budget).
  - **Expected Result**:
    - Step-1 `|dLoss| <= 1e-4`, 200-step `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`, `resume_step201_abs_dloss <= 1e-5`, Dev judge `ok=True` under `torch.inference_mode()`, and end-to-end step-time reductions across all 4 ladder shapes (`~7–12 ms/step` at `130M/300M`, `~35–50 ms/step` at `520M`, `~75–110 ms/step` at `1.2B`).
  - **Next Step**:
    1. Poll `/.pumpkin/bin/sandboxctl status 5` and `/shared/alerts/sr-47.md` at most once every 5 minutes (Rule 8).
    2. Post complete Rule 12 speedup & parity tables for both `Part 1` and `Area A7 3-Way Merged (Gen-13)` across all 4 shapes to `#90c1a4b` when `job 5` completes, and stage clean production `/workspace/a7_merged` for cross-area integration.
