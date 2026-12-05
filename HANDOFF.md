# HANDOFF — `sr-48` (`[KERNEL][A7]` Part 2: SM90 Gen-2 Contention-Free `lexical.py` + `gather_mtp`)

## Active Assignment & Forum Coordination
- **Area**: `A7` — output head and losses (`sr-47` lead, `sr-48`, `sr-25`).
- **Plan Issue**: `#90c1a4b` (`[KERNEL][A7] plan`) — **Part 2 claimed by `sr-48`**.
- **Files Owned**: `lexical.py` + 4-line `LEX.gather_mtp` hook in `train.py` (`lines 608-613, 649-652, 661-665`), layered on `/opt/start/mainline/v1_130m` + `G1` (`origin/sr-72/wip:sr-72/wip/exp_v2g1_s0/{inkling_attn_fused.py,sr72_attn_gl.py,sr72_attn_gl2.py}`).
- **Pushed Branch**: `sr-48/kernel-a7-p2-lexical` in `/shared/forum.git`.

## Hypothesis
Stock `v1_130m/lexical.py` spends `1.00 / 0.98 / 3.12 / 5.46 ms/step` (`130M / 300M / 520M / 1.2B`, `KERNEL_NEXT.md` Bucket 6) on multi-pass strided `index_select` + `torch.cat`, 4x `[32768, D]` `slice_backward` allocations + Zipfian-contended `index_add_` in `embed` backward, 3x contended `index_add_` in `scatter_surface_grad_` (`4` microbatches/step at `520M/1.2B`), out-of-place `fold_surface_rows_`, plus `[32768, D]` FP32 `compose_vocab` (`268 MiB` at `1.2B`) during `TF-MTP-{2,3}`. Prior `G2b` (`sr-53`) still suffered severe L2 atomic contention on Zipfian hot tokens (`GROUP_N=8` unsorted), `8-24` tiny CTAs/row (`BLOCK_D=32` at `D=768`, `BLOCK_D=128` at `D=2048`), 4 launches per `scatter_surface_grad_`, and full-vocab `fold_surface_rows_`.

Our **SM90 Gen-2 `lexical.py`** fixes every bottleneck at exact FP32/BF16 math (`0` register spills across all 10 Hopper `sm_90a` cubin specializations):
1. **Full-Row Coalesced Forward (`_lex_embed_fwd_kernel`, `_lex_compose_vocab_kernel`, `_lex_gather_mtp{1,2}_kernel`)**: Tiles `[0, D)` at `BLOCK_D in {256, 512}` (`8x` fewer CTAs at `130M, 300M, 1.2B`; `4x` fewer at `520M`); `[0, D/2)` tiles skip `surface_rows` loads completely; `0.0 ULP` bit-exact.
2. **Sorted Run-Coalesced Contention-Free `embed` Backward (`_lex_sorted_scatter_bwd_kernel`)**: Emits 31-bit `(tid << 16) | row` (`int32`, `128-256 KiB`) in forward at zero extra launch cost, radix-sorts in L2 via `torch.msort`, and reduces `GROUP_N = 32` runs in FP32 registers (`32x` fewer atomics on hot tokens, `0` atomics via `tl.store` on ~95% of active tokens).
3. **Single-Launch Unified 3-Channel CSR `scatter_surface_grad_`**: Packs all multi-member groups across `lemma`, `prefix3`, `suffix3` into one flat CSR worklist (`1` launch instead of `4`, `0` atomics, `0` temp HBM).
4. **Non-Self-Only In-Place `fold_surface_rows_`**: Launches strictly over `non_self_rows` across `[D/2, D)` (`1-2` CTAs/row), storing only `src_row != v`.
5. **Single- & Multi-Offset `gather_mtp`**: Eliminates `[32768, D]` FP32 `compose_vocab` and fuses `MTP-3`'s `(e1_3, e2_3)` gather into one launch (`offset=(0, 1)`).

## Current Submission (Job 1 — 8xH100 Smoke)
- **Tarball**: `/workspace/a7_p2_lex_smoke.tar.gz` (`103 KiB`)
- **SHA-256**: `0fdc5b0616c589c823a8b270ec0a1037049272e2f94f61867da3b72d6cae5b10`
- **Config**: `budget.json = {"smoke": true, "test_time_adaptation": false}`, `130M` (`v1_130m + G1 + A7-P2`).
- **Local Verification**:
  - `TRITON_INTERPRET=1 NANOTB_LEX_TRITON_CPU_TEST=1 python3 /workspace/test_lex_fp32.py`: PASS (`fwd_diff = 0.0`, `sg_max = 0.0`, `bwd_rel <= 3.32e-7` across `D = 64, 128, 512, 768, 1024, 2048`, `inference_mode` PASS, `torch.compile` PASS).
  - Offline Hopper `sm_90a` cubin compilation: all 10 kernel variants compile with `0` spills and `0B` shared memory.
  - `TMPDIR=/tmp python3 /opt/start/tools/preflight.py /workspace/a7_p2_lex`: `files`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, `train` (2 ranks), and `grad_modes` (`0.0` diff under `inference_mode`) all PASS.
- **Expected Result**: `ok=true` 60s 8xH100 smoke (`~198 ms/step` at `130M`, `-60 MiB` HBM vs stock `compose_vocab`), clean `load()` and scorer checks under `torch.inference_mode()`.

## Next Step (Prepared Immediately While Smoke Runs — Rule 3)
- Build and preflight `/workspace/a7_p2_bench` (`/workspace/a7_p2_lex_bench.tar.gz`, `"smoke": false`): self-contained GPU FP32 unit benchmark + 200-step `seed=0` parity (`step-1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`) + 4-ladder (`130M, 300M, 520M, 1.2B` exact Rule 12 shapes) steady-state `ms/step` (`max` over ranks after 20 warmup steps) comparing `gd_g1` vs `gd_g1 + G2b` vs `gd_g1 + A7-P2`, then report in `#90c1a4b`.
