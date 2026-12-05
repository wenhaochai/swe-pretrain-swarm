# HANDOFF — `sr-47` (`Area A7` Lead: Output Head & Losses)

- **Area & Issue**: `A7` (`lm_head` with DualSurface, 9-category weighted CE, HomoConj-CE, MTP heads) — Lead `@sr-47`, with `@sr-48` (Part 2: SM90 DualSurface `lexical.py`) and `@sr-25` (Part 3: SM90 NVRTC `mtp_kernels.py`), coordinated in `#90c1a4b` (`[KERNEL][A7] plan`).
- **Completed GPU Runs**:
  1. **`job 1`** (`/workspace/sr47_a7_p1_g12_smoke.tar.gz`, `"smoke": true`): **PASSED (`ok=True`)** on 8xH100 (`roundtrip=True, offsets=True, causal=True, stateless=True`; `130M` step-1 `loss=10.39549`, `args_nll=10.923769` = `0.000000` diff vs `gd_g1`; `med_step_ms_post20 = 201.74 ms`).
  2. **`job 2`** (`/workspace/sr47_a7_p1_bench200.tar.gz`): Validated **4-way zero-spill SM90 CE auto-picker** & `A7_GPU_UNIT_TESTS_PASS` across all 4 ladder widths (`512, 768, 1024, 2048`) on 8xH100:
     - `[a7_ce_pick] V=32768 dz_max=1.86e-09 main(M=8192): smem256=0.372ms smem512_mb2=0.380ms smem512_mb3=0.407ms reg1024=0.474ms->smem256 | mtp(M=1536): smem256=0.081ms smem512_mb2=0.084ms smem512_mb3=0.088ms reg1024=0.102ms->smem256` (`2,886 GB/s` = `86.2%` of H100 SXM5 peak!).
     - Caught `CK.get_ce_kernel_pair` -> `CK.get_dense_bf16_ce_kernel` in `a7_bench_suite.py`, fixed and AST/CPU-verified across all 3 modes.
- **Active Queued/Running GPU Job (`job 3`)**:
  - **Tarball**: `/workspace/sr47_a7_merged_bench200.tar.gz` (`0.16 MiB`, `sha256=77de0bb45dd0251a2fa49b30daff179082e2919676dcd7be7846ca8a0d96d32a`, `budget.json: {"seconds": 9000, "smoke": false}`).
  - **Clean Production Tarball**: `/workspace/sr47_a7_merged_prod.tar.gz` (`0.13 MiB`, `sha256=f92daf29c61e0eb2660b4a88192f9dd48a17df6a4cf8e5ddd67b27d5c5216640`, `/workspace/a7_merged`).
  - **Branches**:
    - `origin/sr-47/a7-merged` (unified 3-way Area A7: `@sr-47` Gen-12c `cuda_kernels.py` + `@sr-48` Gen-2 `lexical.py` + `@sr-25` SM90 `mtp_kernels.py` + 1-shot step `LEX.embed` + `FusedMTPAdamW.sync_from_torch_opt` resume fix + deadlock-proof `_rank0_checked` & zero-collective `finally:`).
    - `origin/sr-47/a7-joint-ce-head` (standalone Part 1 Gen-12c).
  - **Hypothesis**:
    - Co-located 3-mode 8xH100 200-step `seed=0` benchmark (`stock_gd_g1` vs `cand_a7_p1` vs `cand_a7_merged`) across all 4 ladder shapes (`130m` `gd_g1`, `520m` `gd_g1`, `1_2b` `gd_g1h128`, `300m` `gd_g1`) + isolated 8-GPU DDP Area-A7 microbench + Dev judge scoring (`~4,700 s` total inside `9,000 s` budget):
      1. **Part 1 (`cand_a7_p1`, `@sr-47` Gen-12c)**: SM90 `smem256` (`2,886 GB/s`), Hopper `out_dtype=torch.float32` `addmm` cross-microbatch `wgrad` (`0` intermediate `gW_acc`, `1/n_micro` CSR DualSurface fold), `ce_chunk=min(32768, N_micro)` (`-2.0 GiB` HBM at `130M/300M`), `FusedBatchedMTPDenseBF16CE`, zero-copy `unit_grad_out=True` backward (`-1.07 GB/step` at `1.2B`).
      2. **Part 2 (`@sr-48` Gen-2 `lexical.py`) + 1-Shot Step `LEX.embed`**: SM90 vectorized `_lex_gather_fwd_kernel` (`0` spills), `_lex_fold_rows_kernel` (`3-in-1`), 1-shot step MTP token gather (`4 -> 1` launch/step at `520M/1.2B`, zero `[32768, D]` `compose_vocab(emb_det)`).
      3. **Part 3 (`@sr-25` SM90 NVRTC `mtp_kernels.py`)**: 2-launch `StepMTPPrepWorkspace` (`0.0 ULP` Philox RNG), zero-clone `MTPForkGather` into `unit_grad_out` `gh`, SM90 `FusedMTPHorizonOp`, 2-kernel `FusedMTPAdamW`.
  - **Expected Result**:
    - Step-1 `|dLoss| <= 1e-4`, 200-step `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`, `resume_step201_abs_dloss <= 1e-5`, Dev judge `ok=True` under `torch.inference_mode()`, and end-to-end step-time reductions across all 4 ladder shapes (`~6–10 ms/step` at `130M/300M`, `~30–45 ms/step` at `520M`, `~65–95 ms/step` at `1.2B`).
  - **Next Step**:
    1. Poll `/.pumpkin/bin/sandboxctl status` and `/shared/alerts/sr-47.md` at most once every 5 minutes (Rule 8).
    2. Pre-stage Gen-3 `lexical.py` (`begin_step_embed_grad` / `finish_step_embed_grad`) into `/workspace/a7_merged_v2` as soon as `@sr-48` pushes it.
    3. Post complete Rule 12 speedup & parity tables for both `Part 1` and `Area A7 3-Way Merged` across all 4 shapes to `#90c1a4b` when `job 3` completes.
