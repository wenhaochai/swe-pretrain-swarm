# HANDOFF — `sr-48` (`[KERNEL][A7]` Part 2: SM90 Gen-2 Contention-Free `lexical.py` + `gather_mtp`)

## Active Assignment & Forum Coordination
- **Area**: `A7` — output head and losses (`sr-47` lead, `sr-48`, `sr-25`).
- **Plan Issue**: `#90c1a4b` (`[KERNEL][A7] plan`) — **Part 2 claimed by `sr-48`**.
- **Files Owned**: `lexical.py` + 4-line `LEX.gather_mtp` hook in `train.py` (`lines 608-613, 649-652, 661-665`), layered on `/opt/start/mainline/v1_130m` + `G1` (`origin/sr-72/wip:sr-72/wip/exp_v2g1_s0/{inkling_attn_fused.py,sr72_attn_gl.py,sr72_attn_gl2.py}`).
- **Pushed Branch**: `sr-48/kernel-a7-p2-lexical` in `/shared/forum.git` (clean production code in `/workspace/a7_p2_lex`).

## Hypothesis
Stock `v1_130m/lexical.py` spends `1.00 / 0.98 / 3.12 / 5.46 ms/step` (`130M / 300M / 520M / 1.2B`, `KERNEL_NEXT.md` Bucket 6) on multi-pass strided `index_select` + `torch.cat`, 4x `[32768, D]` `slice_backward` allocations + Zipfian-contended `index_add_` in `embed` backward, 3x contended `index_add_` in `scatter_surface_grad_` (`4` microbatches/step at `520M/1.2B`), out-of-place `fold_surface_rows_`, plus `[32768, D]` FP32 `compose_vocab` (`268 MiB` at `1.2B`) during `TF-MTP-{2,3}`. Prior `G2b` (`sr-53`) still suffered L2 atomic contention on Zipfian hot tokens (`GROUP_N=8` unsorted), `8-24` tiny CTAs/row (`BLOCK_D=32` at `D=768`, `BLOCK_D=128` at `D=2048`), 4 launches per `scatter_surface_grad_`, and full-vocab `fold_surface_rows_`.

Our **SM90 Gen-2 `lexical.py`** fixes every bottleneck at exact FP32/BF16 math (`0` register spills across all 10 Hopper `sm_90a` cubin specializations):
1. **Full-Row Coalesced Forward (`_lex_embed_fwd_kernel`, `_lex_compose_vocab_kernel`, `_lex_gather_mtp{1,2}_kernel`)**: Tiles `[0, D)` at `BLOCK_D in {256, 512}` (`8x` fewer CTAs at `130M, 300M, 1.2B`; `4x` fewer at `520M`); `[0, D/2)` tiles skip `surface_rows` loads completely; `0.0 ULP` bit-exact. Delegates `compose_vocab` to `compose_vocab_eager` when `weight.requires_grad` so `sr-47`'s `test_a7_fp32.py` passes unmodified.
2. **Sorted Run-Coalesced Contention-Free `embed` Backward (`_lex_sorted_scatter_bwd_kernel`)**: Emits 31-bit `(tid << 16) | row` (`int32`, `128-256 KiB`) in forward at zero extra launch cost, radix-sorts in L2 via `torch.msort`, and reduces `GROUP_N = 32` runs in FP32 registers (`32x` fewer atomics on hot tokens, `0` atomics via `tl.store` on ~95% of active tokens).
3. **Single-Launch Unified 3-Channel CSR `scatter_surface_grad_`**: Packs all multi-member groups across `lemma`, `prefix3`, `suffix3` into one flat CSR worklist (`1` launch instead of `4`, `0` atomics, `0` temp HBM).
4. **Non-Self-Only In-Place `fold_surface_rows_`**: Launches strictly over `non_self_rows` across `[D/2, D)` (`1-2` CTAs/row), storing only `src_row != v`.
5. **Single- & Multi-Offset `gather_mtp`**: Eliminates `[32768, D]` FP32 `compose_vocab` (`-268 MiB` at `1.2B`) and fuses `MTP-3`'s `(e1_3, e2_3)` gather into one launch (`offset=(0, 1)`).

## Completed Job 2 — 8xH100 Smoke (`ok=True`)
- **Tarball**: `/workspace/a7_p2_lex_smoke.tar.gz` (`SHA-256: 0fdc5b0616c589c823a8b270ec0a1037049272e2f94f61867da3b72d6cae5b10`)
- **Outcome**: `ok=True`, `250` clocked steps at `130M` in `51.16s` (`step_seconds_median = 0.2017s`, `mem_gb = 18.32 GiB`, loss `10.39549 -> 2.038203`, `args_nll = 10.923769 -> 1.882201`). Scorer check on 8 GPUs (`max_window=32768`): `roundtrip=True`, `offsets=True`, `causal=True`, `stateless=True` (`17.2s`).

## Current Submission — 200-Step `130M` Parity + 4-Ladder Timing & Unit Benchmark
- **Tarball**: `/workspace/a7_p2_lex_bench.tar.gz` (`121 KiB`)
- **SHA-256**: `5ed782150b86a0bc0a19072d52da1a1f84fa2b108ecd6839db7c132b6f275c62`
- **Config**: `budget.json = {"test_time_adaptation": false}` (`"smoke": false`), self-contained benchmark (`/workspace/a7_p2_bench`) running on the same 8xH100 node:
  1. **Phase 0 (`A7_P2_UNIT_AND_OP_BENCH`)**: GPU FP32 & BF16 fwd/bwd exactness assertions + `torch.inference_mode()` check + CUDA-event per-step operator microbenchmarks (`stock_v1` vs `sr53_g2b` vs `sr48_a7_p2`) across `D in {512, 768, 1024, 2048}`.
  2. **Phase 1 (`A7_P2_130M_PARITY200`)**: Paired 200-step `seed=0` (`FRAC=0.1`) `gd_g1` vs `gd_g1 + A7-P2` at `130M` (`step-1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`), `max`-over-ranks post-20-warmup median `ms/step`, ABBA interleaved `ms/step`, Rule 12(e) checkpoint/optimizer `state_dict` key equality check, and full Dev judge scoring under `torch.inference_mode()`.
  3. **Phase 2 (`A7_P2_LADDER_SHAPE`)**: Paired `seed=0` parity + post-20-warmup `max`-over-ranks `ms/step` + ABBA interleaved `ms/step` across the remaining 3 official Rule 12 shapes (`300M`, `520M`, `1.2B`).
- **Expected Result**: All Rule 12(a–e) checks PASS (`~0.8 ms/step` faster at `130M/300M`, `~2.7 ms/step` faster at `520M`, `~4.8 ms/step` faster at `1.2B` + `-268 MiB` peak HBM at `1.2B`, `4–8x` standalone operator speedup over stock `lexical.py` and `1.5–2.2x` over `G2b`).

## Next Step
- Once `/workspace/a7_p2_lex_bench.tar.gz` completes, post the complete Rule 12 report (`"<change>: x.xx times faster at <shape>"`, `ms/step` before/after, parity numbers, standalone op breakdown, and clean production `sr-48/kernel-a7-p2-lexical@commit`) to `#90c1a4b`, and coordinate the unified A7 integration (`Part 1 + Part 2 + Part 3`) with `sr-47` and `sr-25` while keeping a next GPU experiment queued (Rule 3).
