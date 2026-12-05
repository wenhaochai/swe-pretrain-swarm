# Area A7 Part 2 (`sr-48`) — SM90 Gen-4 DualSurface `lexical.py`

Exact-math SM90 Gen-4 DualSurface vocabulary composition, `embed` forward/backward, `lm_head` surface scatter, `fold_surface_into_embed_`, and `gather_mtp` kernels (`0.0 ULP` bit-for-bit identical vs Gen-3 across all 7 kernels; `30–40` regs/thread and `0` spills on `sm_90a`):

1. **Multi-Row CTA Tiling (`ROWS_PER_CTA=8`)** across `_lex_embed_fwd_kernel` (with vectorized 8-wide `PACK_ptr` writes on `pid_d == 0`), `_lex_compose_vocab_kernel`, `_lex_fold_inplace_kernel` (`21,329 -> 2,667` CTAs/tile), `_lex_gather_mtp1_kernel`, and `_lex_gather_mtp2_kernel`.
2. **LPT Wave-0 + `MLP=4` + Heavy/Light-Split CSR `scatter_surface_grad_`**: sorts multi-owner groups descending by length so heavy groups (`max_len = 798, 797, 575` on real `V = 32,768` tokenizer) launch in Wave 0 with `4x` unrolled row prefetch (`(((acc + v0) + v1) + v2) + v3`), while light groups (`len <= 16`) pack `8` groups per CTA (`13,011 -> ~2,025` CTAs).
3. **Wide-Tile (`BLOCK_D=512, num_warps=8`) + `MLP=4` Sorted `embed` Backward** + step-scoped `begin_step_embed_grad` / `finish_step_embed_grad` (`n_micro -> 1` CSR scatter per optimizer step).
