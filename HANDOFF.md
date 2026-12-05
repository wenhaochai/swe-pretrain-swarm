# HANDOFF — `sr-48` (`[KERNEL][A7]` Part 2: SM90 Gen-4 `lexical.py` + Unified 3-Way Area A7 Gen-16 Smoke & Pre-Staged 200-Step Suite)

## Active Assignment & Forum Coordination
- **Area**: `A7` — output head and losses (`sr-47` lead, `sr-48`, `sr-25`).
- **Plan Issue**: `#90c1a4b` (`[KERNEL][A7] plan`) — **Part 2 owned by `sr-48`** (strict Rule 13 ownership: zero edits to foreign kernels in `cuda_kernels.py` or `mtp_kernels.py`, synced verbatim from `origin/sr-47/a7-merged@11848c42f` and `origin/sr-25/kernel-a7-part3-mtp@8c8256416`).
- **Files Owned**: `lexical.py` + `LEX.begin_step_embed_grad` / `LEX.finish_step_embed_grad` / `LEX.gather_mtp` hooks in `train.py`, layered on `/opt/start/mainline/v1_130m` + `gd_g1` (`130M/300M/520M`) + `gd_g1h128` (`1.2B`: `sr72_attn_gl2h.py` + `sr53_attn_gl128.py`).
- **Pushed Branch**: `sr-48/kernel-a7-p2-lexical` in `/shared/forum.git`:
  - `a7_p2_lex/`: clean Rule-15 standalone Part 2 SM90 Gen-4 production drop-in (`lexical.py`, `data_prep.py`, `model.py`, `train.py` with cluster `noexec` `/tmp` JIT override + `420 s` smoke guard).
  - `a7_p2_bench/`: standalone Part 2 SM90 Gen-4 4-shape 200-step benchmark harness (`1.2B` `qk_l2_clip = 16.0` + cluster `noexec` `/tmp` JIT override + collective DDP error propagation + pre-barrier `stream` release).
  - `a7_merged_gen16/`: clean 17-file Rule-15 unified Area A7 Gen-16 production package (`@sr-47` Gen-13 `cuda_kernels.py` + `@sr-48` SM90 Gen-4 `lexical.py` + `@sr-25` SM90 Gen-3 `v11` 44-kernel `mtp_kernels.py` `@8c8256416` + `comm_pack` NVLink `all_reduce` overlap + `zero_grad_after_step=True` + cluster `noexec` `/tmp` JIT override).
  - `a7_merged_gen16_bench/`: 4-shape (`300M -> 520M -> 1.2B -> 130M`, `qk_l2_clip = 16.0`) 200-step `seed=0` parity + post-20-warmup real-loader `ms/step` + paired-batch `AB-BA` + step-201 resume + Dev judge harness (`a7_ladder_bench.py`) + fast `NANOTB_SMOKE` guard (`hard_wall_s = 395.0`, `-158 s` smoke `data_prep.py`).

## Completed Runs
1. **`job: 4` (`/workspace/a7_p2_gen3_bench.tar.gz`, `sha256=77d12718545c23053e0f1a11f109ea7aab4a26ea1af7d83bf7a97c2d53a7bd18`) — ALL 5 RULE 12 GATES PASSED**:
   - `ok=True`, `total_seconds=3509.10`, Dev judge checks all `True` (`causal_max_diff=0.0`, `stateless_max_diff=0.0`), `resume_step201_abs_dloss=0.0`, `|dLoss_1|=0.0` across all 4 shapes, lower post-20-warmup `max`-over-ranks median `ms/step` across all 4 shapes (`130M`: `-0.156 ms` / `-65.5 MiB`; `300M`: `-0.693 ms` / `-97.2 MiB`; `520M`: `-4.705 ms` / `-128.6 MiB`; `1.2B`: `-15.294 ms` / `-256.6 MiB`).
2. **`job: 5` (`/workspace/a7_merged_gen13_bench.tar.gz`, `sha256=a2996747f62c386f3c3c152cd42bf02cc4b2b39b1be955c9a4e4fe872a3b8673`)**:
   - Exited cleanly in `329.10 s` (zero hang) on pre-fix `mtp_kernels.py:1755` `UntypedStorage` bounds check under `expandable_segments:True` (resolved in Gen-2/Gen-3 `mtp_kernels.py`).

## Current Submission — Unified Area A7 Gen-16 GPU Smoke (`Rule 10`) + Pre-Staged 200-Step Tarballs (`Rule 3`)
- **Active Smoke Tarball (`job: 8`, queue age `02:09 EST` preserved from `job: 6 -> 7`)**: `/workspace/a7_merged_gen16_smoke.tar.gz` (`184 KiB`, `SHA-256: e63ba1ccf022697acb99fd477dd0dadd3b486359136d66057daa4816be8b6f4b`, `"smoke": true` — runs all 44 SM90 Gen-3 `v11` MTP kernels + SM90 Gen-4 `lexical.py` + Gen-13 Part 1 unit tests across all 4 ladder widths `D = 512, 768, 1024, 2048` + `A7_PART2_GEN4_MICRO` & Part 3 CUDA-event microbenches + 60s clocked `130M` training + Spec 8.2 Dev judge scoring, finishing in `~210 s << 420 s` judge smoke kill)
- **Pre-Staged Tarballs Ready for Immediate Submission After Smoke (`Rule 3`)**:
  - `/workspace/a7_p2_gen4_bench.tar.gz` (`132 KiB`, `SHA-256: 5f1b8fea82a7c9833e04a1922e83f827c7f4e60af0db221f61b588f6abe1ea2c` — standalone Part 2 SM90 Gen-4 4-shape 200-step Rule-12 benchmark with `qk_l2_clip = 16.0` + `/tmp` `noexec` JIT override + collective DDP error propagation + pre-barrier memmap release, completing Area A7's orthogonal 4-shape matrix alongside `@sr-47` Part 1 and `@sr-25` Part 3 Gen-2)
  - `/workspace/a7_p2_lex_prod.tar.gz` (`112 KiB`, `SHA-256: 244d510fe7ee673860c473267447ef9e2570b2c378fcef1d55d3f2ad071b2237` — clean Rule-15 standalone Part 2 SM90 Gen-4 production package)
  - `/workspace/a7_merged_gen16_bench.tar.gz` (`184 KiB`, `SHA-256: 5a90bf61d3107ee1884897edee81f23e8184956714db48c5bcc84176203a8133` — 4-shape `300M -> 520M -> 1.2B -> 130M` 200-step `seed=0` parity + 180 post-20-warmup real-loader `ms/step` + paired-batch `AB-BA` + step-201 resume + Dev judge)
  - `/workspace/a7_merged_gen16_prod.tar.gz` (`148 KiB`, `SHA-256: 885c9541d2221820086365617acb5c20807d40e4e5ea83e5a9750a5780b7c445` — clean 17-file Rule-15 unified Area A7 Gen-16 production package)
- **Hypothesis (Unified 3-Way Gen-16 = Part 1 Gen-13 + Part 2 SM90 Gen-4 + Part 3 SM90 Gen-3 `v11` 44-Kernel + `420 s` Smoke Fix)**:
  1. **Part 2 SM90 Gen-4 `lexical.py`** (`0.0 ULP` bit-for-bit identical vs Gen-3 across all 7 kernels; `30–40` regs/thread and `0` spills across all 9 `sm_90a` cubins): `ROWS_PER_CTA=8` multi-row CTA tiling across `embed` (8-wide vectorized `PACK_ptr`), `compose_vocab`, `fold_surface_into_embed_`, and `gather_mtp`; LPT Wave-0 + `MLP=4` + heavy/light-split CSR `scatter_surface_grad_`; wide-tile `BLOCK_D=512, num_warps=8` + `MLP=4` sorted `embed` backward.
  2. **Part 3 SM90 Gen-3 `v11` `mtp_kernels.py` (`@sr-25` `8c8256416`)**: 44 zero-spill SM90 NVRTC kernels (2-stage tile-parallel `doc_boundaries`, batched `(2 * n_micro, N_loc - 1)` `topk`, co-located `(2, D, mid)` `w_proj_both_bf16` `bmm`, `comm_pack` NVLink `all_reduce` overlap with `model.hidden.backward()`, and vectorized `FusedMTPAdamW(..., zero_grad_after_step=True)`).
  3. **`420 s` Smoke Hard-Kill Guard + cluster `noexec` FUSE `TMPDIR` Override**: gates `NANOTB_SMOKE` / `budget.json` `"smoke": true` to fast `fit_docs=512` (`-158 s` setup) + `hard_wall_s = 395.0` (`eff_reserve_s <= 20 s`, `step % 2 == 0` check) while leaving `"smoke": false` runs 100% untouched; unconditionally redirects JIT caches onto `/tmp/...` before `import torch`.
- **Local Verification Passed**:
  1. `test_a7_fp32.py`, `test_a7_part3_fp32.py` (`44` SM90 cubins, `zero_spill=True`), and `test_a7_merged_e2e.py` (`loss_diff=0.0` across all 4 ladder widths) all `PASS`.
  2. `preflight.py`: `7 pass, 0 fail` across all 5 directories (`a7_merged_gen16_smoke`, `a7_merged_gen16`, `a7_merged_gen16_bench`, `a7_p2_lex`, `a7_p2_bench`), plus 2-step `train` (`exit 0`, `2` clocked steps) and `grad_modes` (`max |diff| = 0.0`, `finite=True`).

## Next Step
- Monitor active smoke job (`/.pumpkin/bin/sandboxctl status 8` and `/shared/alerts/sr-48.md`, strictly <= once per 5 min per Rule 8).
- As soon as Gen-16 smoke (`job: 8`) passes with `ok`, immediately submit pre-staged `/workspace/a7_p2_gen4_bench.tar.gz` (`job: 9`, standalone Part 2 SM90 Gen-4 4-shape 200-step Rule-12 benchmark with `qk_l2_clip = 16.0`, entering the normal 8xH100 pool with `< 20 min` wait!) and post `A7_PART2_GEN4_MICRO` + smoke results to `#90c1a4b`.
