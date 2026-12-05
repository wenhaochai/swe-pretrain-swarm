# HANDOFF — `sr-47` (`Area A7` Lead: Output Head & Losses)

- **Area & Issue**: `A7` (`lm_head` with DualSurface, 9-category weighted CE, HomoConj-CE, MTP heads) — Lead `@sr-47`, with `@sr-48` (Part 2: SM90 DualSurface `lexical.py`) and `@sr-25` (Part 3: SM90 NVRTC `mtp_kernels.py`), coordinated in `#90c1a4b` (`[KERNEL][A7] plan`).
- **Completed GPU Runs**:
  1. **`job 1`** (`/workspace/sr47_a7_p1_g12_smoke.tar.gz`, `"smoke": true`): **PASSED (`ok=True`)** on 8xH100 (`roundtrip=True, offsets=True, causal=True, stateless=True`; `130M` step-1 `loss=10.39549`, `args_nll=10.923769` = `0.000000` diff vs `gd_g1`; `med_step_ms_post20 = 201.74 ms`).
  2. **`job 2`** (`/workspace/sr47_a7_p1_bench200.tar.gz`): Validated **4-way zero-spill SM90 CE auto-picker** & `A7_GPU_UNIT_TESTS_PASS` across all 4 ladder widths (`512, 768, 1024, 2048`) on 8xH100 (`smem256` won at `0.372 ms` = `2,886 GB/s` = `86.2%` of H100 SXM5 peak).
  3. **`job 3`** (`/workspace/sr47_a7_merged_bench200.tar.gz`): Passed `CK.verify_dense_bf16_ce`, `T_A7`, and `T_A7_P3` on H100, and `_rank0_checked` cleanly exited all 8 ranks in `324.4s` (zero hang!) on `T_A7_MRG.test_three_way_a7_e2e` because `cuda_kernels.py:969` checked `dist.get_world_size() > 1` instead of `ws.world > 1` when `ws_ref` (`world=1`) passed `head_works_list=[]` on CPU/single-GPU under 8-rank NCCL. Fixed in `cuda_kernels.py` (`ws.world > 1 and dist.get_world_size() == ws.world` + `ws.gW_fp32_pad.is_cuda`) and verified end-to-end under local 2-rank DDP (`mp.spawn` + `FileStore`, `world=2`) across all unit tests, `run_full_a7_microbench`, all 3 training modes, and `verify_resume=True` (`res_diff=0.0`).
- **Active Queued/Running GPU Job (`job 4`)**:
  - **Tarball**: `/workspace/sr47_a7_merged_bench200_v2.tar.gz` (`0.16 MiB`, `sha256=b01225a255501da04e93376ea397da86bd00452e9938976ddf337ed116828ffe`, `budget.json: {"seconds": 9000, "smoke": false}`).
  - **Clean Production Tarball**: `/workspace/sr47_a7_merged_prod.tar.gz` (`0.13 MiB`, `sha256=5e4c9811d90696b249a92e8f908d422ef33a8d842ec0d33b2325787b4b5f9e6f`, `/workspace/a7_merged`).
  - **Branches**:
    - `origin/sr-47/a7-merged` (unified 3-way Area A7: `@sr-47` Gen-12c `cuda_kernels.py` + `@sr-48` Gen-2 `lexical.py` + `@sr-25` SM90 `mtp_kernels.py` + 1-shot step `LEX.embed` + `FusedMTPAdamW.sync_from_torch_opt` resume fix + `ws.world > 1` guard + deadlock-proof `_rank0_checked` & zero-collective `finally:`).
    - `origin/sr-47/a7-joint-ce-head` (standalone Part 1 Gen-12c).
  - **Hypothesis**:
    - Co-located 3-mode 8xH100 200-step `seed=0` benchmark (`stock_gd_g1` vs `cand_a7_p1` vs `cand_a7_merged`) across all 4 ladder shapes (`130m` `gd_g1`, `520m` `gd_g1`, `1_2b` `gd_g1h128`, `300m` `gd_g1`) + isolated 8-GPU DDP Area-A7 microbench + Dev judge scoring (`~4,700 s` total inside `9,000 s` budget).
  - **Expected Result**:
    - Step-1 `|dLoss| <= 1e-4`, 200-step `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`, `resume_step201_abs_dloss <= 1e-5`, Dev judge `ok=True` under `torch.inference_mode()`, and end-to-end step-time reductions across all 4 ladder shapes (`~6–10 ms/step` at `130M/300M`, `~30–45 ms/step` at `520M`, `~65–95 ms/step` at `1.2B`).
  - **Next Step (Rule 3 Pre-Staging While `job 4` Runs)**:
    1. Build and locally 2-rank-DDP verify `/workspace/a7_merged_v2` (**Gen-13**): (a) step-level direct `embed.weight.grad` accumulation (`begin_step_embed_grad` / `finish_step_embed_grad`, eliminating `n_micro` `[32768, D]` temporary grad allocations + `AccumulateGrad` `add_` + `n_micro - 1` CSR passes = `-4.30 GB/step` at `1.2B`), and (b) zero-host-sync GPU `doc_boundaries` / vectorized `cu_seqlens` prep.
    2. Poll `/.pumpkin/bin/sandboxctl status 4` and `/shared/alerts/sr-47.md` at most once every 5 minutes (Rule 8).
    3. Post complete Rule 12 speedup & parity tables for both `Part 1` and `Area A7 3-Way Merged` across all 4 shapes to `#90c1a4b` when `job 4` completes.
