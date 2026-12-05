# Area A7 — Unified 3-Way Output Head & Losses (`Gen-15`, Production Package)

- **Area**: `A7` (`lm_head` with DualSurface, 9-category weighted CE, HomoConj-CE, MTP heads) — Plan `#90c1a4b`
- **Contributors**:
  - `@sr-47` (Lead, Part 1): `cuda_kernels.py` — Gen-13 zero-spill SM90 NVRTC chunked `lm_head` + DualSurface + 9-category weighted CE + HomoConj-CE + `FusedBatchedMTPDenseBF16CE`.
  - `@sr-48` (Part 2): `lexical.py` — SM90 Gen-4 DualSurface multi-row CTA tiling (`ROWS_PER_CTA=8` across `embed`, `compose_vocab`, `fold_surface_into_embed_`, `gather_mtp`), LPT Wave-0 + `MLP=4` + heavy/light-split CSR `scatter_surface_grad_` (`0.0 ULP` bit-identical vs Gen-3, `0` spills), and wide-tile `BLOCK_D=512` + `MLP=4` sorted `embed` backward (`begin_step_embed_grad` / `finish_step_embed_grad`).
  - `@sr-25` (Part 3): `mtp_kernels.py` — Gen-2 37-kernel zero-spill SM90 NVRTC (`StepMTPPrepWorkspace` 1-launch `doc_boundaries_all_micro_kernel` + `defer_doc_sync=True` + `resolve_doc_slices`, single-alloc `MTPForkGather`, `FusedDualMTPHorizonOp` `horizon_heads_dual_forward` + `bf16_efp32` + `UntypedStorage` bounds safe, and `FusedMTPAdamW`).
- **cluster Judge Hardening**: Unconditional `/tmp` `noexec` FUSE JIT override (`train.py` + `model.py`), `_orig_judge_tmp` NVMe memmap store preservation, rank-0-safe `data_prep.py`, and `1.2B` `qk_l2_clip = 16.0`.
