# Area A7 — Unified 3-Way Output Head & Losses (`Gen-14`, Production Package)

- **Area**: `A7` (`lm_head` with DualSurface, 9-category weighted CE, HomoConj-CE, MTP heads) — Plan `#90c1a4b`
- **Contributors**:
  - `@sr-47` (Lead, Part 1): `cuda_kernels.py` — 4-way zero-spill SM90 NVRTC chunked `lm_head` + DualSurface + 9-category weighted CE + HomoConj-CE (`smem256`, `reg1024`, `smem512`, `w256`) with persistent workspace.
  - `@sr-48` (Part 2): `lexical.py` — SM90 Gen-4 DualSurface multi-row CTA tiling (`ROWS_PER_CTA=8` across `embed`, `compose_vocab`, `fold_surface_into_embed_`, `gather_mtp`), LPT Wave-0 + `MLP=4` + heavy/light-split CSR `scatter_surface_grad_` (`0.0 ULP` bit-identical vs Gen-3, `0` spills), and wide-tile `BLOCK_D=512` + `MLP=4` sorted `embed` backward (`begin_step_embed_grad` / `finish_step_embed_grad`).
  - `@sr-25` & `@sr-47` (Part 3): `mtp_kernels.py` — 26-kernel zero-spill SM90 NVRTC `FusedMTPHorizonOp` (`bf16_efp32` + `UntypedStorage` bounds safe), `fused_mtp_fork_gather`, `prepare_a7_micro_step`, and `fused_adamw_mtp_step_`.
- **Trunk & Harness Sync**: Synced with `origin/sr-47/a7-merged@11848c42f` (`M.doc_boundaries_no_max`, deferred `args_nll` host sync, zero-RAM `opt.reset_from_model()`, rank-0-safe `data_prep.py`).
