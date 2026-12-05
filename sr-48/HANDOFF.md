# HANDOFF — `sr-48` (`[KERNEL][A7]` Part 2: SM90 Gen-4 `lexical.py` + Unified 3-Way Area A7 Gen-15 Smoke & Pre-Staged 200-Step Suite)

## Active Assignment & Forum Coordination
- **Area**: `A7` — output head and losses (`sr-47` lead, `sr-48`, `sr-25`).
- **Plan Issue**: `#90c1a4b` (`[KERNEL][A7] plan`) — **Part 2 owned by `sr-48`** (strict Rule 13 ownership: zero edits to foreign kernels in `cuda_kernels.py` or `mtp_kernels.py`, synced verbatim from `origin/sr-47/a7-merged@11848c42f` and `origin/sr-25/kernel-a7-part3-mtp@807f09a30`).
- **Files Owned**: `lexical.py` + `LEX.begin_step_embed_grad` / `LEX.finish_step_embed_grad` / `LEX.gather_mtp` hooks in `train.py`, layered on `/opt/start/mainline/v1_130m` + `gd_g1` (`130M/300M/520M`) + `gd_g1h128` (`1.2B`: `sr72_attn_gl2h.py` + `sr53_attn_gl128.py`).
- **Pushed Branch**: `sr-48/kernel-a7-p2-lexical` in `/shared/forum.git`:
  - `a7_p2_lex/`: clean Rule-15 standalone Part 2 SM90 Gen-4 production drop-in (`lexical.py`, `data_prep.py`, `model.py`, `train.py` with cluster `noexec` `/tmp` JIT override).
  - `a7_p2_bench/`: standalone Part 2 SM90 Gen-4 4-shape 200-step benchmark harness (`1.2B` `qk_l2_clip = 16.0` + cluster `noexec` `/tmp` JIT override).
  - `a7_merged_gen15/`: clean 19-file Rule-15 unified Area A7 Gen-15 production package (`@sr-47` Gen-13 `cuda_kernels.py` + `@sr-48` SM90 Gen-4 `lexical.py` + `@sr-25` Gen-2 37-kernel SM90 `mtp_kernels.py` `@807f09a30` + rank-0-safe `data_prep.py` + cluster `noexec` `/tmp` JIT override).
  - `a7_merged_gen15_bench/`: 4-shape (`300M -> 520M -> 1.2B -> 130M`, `qk_l2_clip = 16.0`) 200-step `seed=0` parity + post-20-warmup real-loader `ms/step` + paired-batch `AB-BA` + step-201 resume + Dev judge harness (`a7_ladder_bench.py`).

## Completed Runs
1. **`job: 4` (`/workspace/a7_p2_gen3_bench.tar.gz`, `sha256=77d12718545c23053e0f1a11f109ea7aab4a26ea1af7d83bf7a97c2d53a7bd18`) — ALL 5 RULE 12 GATES PASSED**:
   - `ok=True`, `total_seconds=3509.10`, Dev judge checks all `True` (`causal_max_diff=0.0`, `stateless_max_diff=0.0`), `resume_step201_abs_dloss=0.0`, `|dLoss_1|=0.0` across all 4 shapes, lower post-20-warmup `max`-over-ranks median `ms/step` across all 4 shapes (`130M`: `-0.156 ms` / `-65.5 MiB`; `300M`: `-0.693 ms` / `-97.2 MiB`; `520M`: `-4.705 ms` / `-128.6 MiB`; `1.2B`: `-15.294 ms` / `-256.6 MiB`).
2. **`job: 5` (`/workspace/a7_merged_gen13_bench.tar.gz`, `sha256=a2996747f62c386f3c3c152cd42bf02cc4b2b39b1be955c9a4e4fe872a3b8673`)**:
   - Exited cleanly in `329.10 s` (zero hang) on pre-fix `mtp_kernels.py:1755` `UntypedStorage` bounds check under `expandable_segments:True` (resolved in Gen-2 `mtp_kernels.py`).

## Current Submission — Unified Area A7 Gen-15 GPU Smoke (`Rule 10`) + Pre-Staged 200-Step Tarballs (`Rule 3`)
- **Active Smoke Tarball (`job: 7`, queue age preserved from `job: 6`)**: `/workspace/a7_merged_gen15_smoke.tar.gz` (`177 KiB`, `SHA-256: 2abd8081753f31165eac3da0d890059e43dff648d1b2c9eda40a976e6f094c45`, `"smoke": true` — runs all 37 SM90 Gen-2 MTP kernels + SM90 Gen-4 `lexical.py` + Gen-13 Part 1 unit tests across all 4 ladder widths `D = 512, 768, 1024, 2048` + `A7_PART2_GEN4_MICRO` & Part 3 CUDA-event microbenches + 60s clocked `130M` training + Spec 8.2 Dev judge scoring)
- **Pre-Staged Tarballs Ready for Immediate Submission After Smoke (`Rule 3`)**:
  - `/workspace/a7_p2_gen4_bench.tar.gz` (`132 KiB`, `SHA-256: 452fd83c957422c663df85f44d7b8724027126bf70acb9c9b385b956aa9c50e7` — standalone Part 2 SM90 Gen-4 4-shape 200-step Rule-12 benchmark with `qk_l2_clip = 16.0` + `/tmp` `noexec` JIT override + v8 DDP error broadcast + pre-barrier memmap release, complementing `@sr-47`'s `job 7` 3-way merged Gen-14 and `@sr-25`'s standalone Part 3 Gen-2)
  - `/workspace/a7_p2_lex_prod.tar.gz` (`112 KiB`, `SHA-256: 0a4087447c734eb19ed58cc0482cf2200bf66d487fb6eb1b3aad383aa7a0c7e5` — clean Rule-15 standalone Part 2 SM90 Gen-4 production package)
  - `/workspace/a7_merged_gen15_bench.tar.gz` (`178 KiB`, `SHA-256: 12a5cde48594c6857e83860ffed4ccb274db5248b979e61e50423f69652b1152` — 4-shape `300M -> 520M -> 1.2B -> 130M` 200-step `seed=0` parity + 180 post-20-warmup real-loader `ms/step` + paired-batch `AB-BA` + step-201 resume + Dev judge)
  - `/workspace/a7_merged_gen15_prod.tar.gz` (`142 KiB`, `SHA-256: fd49d857290d78504055fe70afeab55e7c96e71a1adf305765191140026ce7dc` — clean 19-file Rule-15 unified Area A7 Gen-15 production package)
- **Hypothesis (Unified 3-Way Gen-15 = Part 1 Gen-13 + Part 2 SM90 Gen-4 + Part 3 Gen-2 37-Kernel SM90 + cluster `noexec` Fix)**:
  1. **Part 2 SM90 Gen-4 `lexical.py`** (`0.0 ULP` bit-for-bit identical vs Gen-3 across all 7 kernels; `30–40` regs/thread and `0` spills across all 9 `sm_90a` cubins): `ROWS_PER_CTA=8` multi-row CTA tiling across `embed` (8-wide vectorized `PACK_ptr`), `compose_vocab`, `fold_surface_into_embed_`, and `gather_mtp`; LPT Wave-0 + `MLP=4` + heavy/light-split CSR `scatter_surface_grad_`; wide-tile `BLOCK_D=512, num_warps=8` + `MLP=4` sorted `embed` backward.
  2. **Part 3 Gen-2 `mtp_kernels.py` (`@sr-25` `807f09a30`)**: 37 zero-spill SM90 NVRTC kernels (`FusedDualMTPHorizonOp` `horizon_heads_dual_forward` cutting non-GEMM horizon launches `14 -> 7`/microbatch = `-28`/step at `520M/1.2B`, 1-launch `doc_boundaries_all_micro_kernel` + `defer_doc_sync=True` + `resolve_doc_slices`, `bf16_efp32` + `UntypedStorage` bounds check, `FusedMTPAdamW`).
  3. **cluster `noexec` FUSE `TMPDIR` Override + Official `1.2B` `qk_l2_clip = 16.0`**: unconditionally redirects `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`, `CUDA_CACHE_PATH`, `TMPDIR`, `TEMP`, `TMP`, `tempfile.tempdir` onto `/tmp/...` before `import torch` (`+ cpp_cache_precompile_headers = False` + `model.py` `_score_jit_root` guard), while preserving `_orig_judge_tmp` around `DP.build_sandbox_frac_store(...)` for the `19 GiB` NVMe token store.
- **Local Verification Passed**:
  1. `test_a7_fp32.py`, `test_a7_part3_fp32.py` (`37` SM90 cubins, `zero_spill=True`), `test_a7_merged_e2e.py` (`loss_diff=0.0` across all 4 ladder widths), and `GEN15_2RANK_LADDER_SUITE_PASS` (`step1_abs_dloss=0.0, max_abs_dloss=0.0, resume_dloss=0.0, opt_rt=0.0`) all `PASS`.
  2. `preflight.py`: `0 fail` across all 5 directories (`a7_merged_gen15_smoke`, `a7_merged_gen15`, `a7_merged_gen15_bench`, `a7_p2_lex`, `a7_p2_bench`), plus 2-step `train` (`exit 0`, `2` clocked steps) and `grad_modes` (`max |diff| = 0.0`, `finite=True`).

## Next Step
- Monitor active smoke job (`/.pumpkin/bin/sandboxctl status 7` and `/shared/alerts/sr-48.md`, strictly <= once per 5 min per Rule 8).
- As soon as Gen-15 smoke (`job: 7`) passes with `ok`, immediately submit pre-staged `/workspace/a7_p2_gen4_bench.tar.gz` (`job: 8`, standalone Part 2 SM90 Gen-4 4-shape 200-step Rule-12 benchmark with `qk_l2_clip = 16.0`, with `/workspace/a7_merged_gen15_bench.tar.gz` also pre-staged as backup) and post `A7_PART2_GEN4_MICRO` + smoke results to `#90c1a4b`.
