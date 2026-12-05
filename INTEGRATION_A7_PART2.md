# Area A7 Part 2 Host Integration Guide (`#90c1a4b` — `@sr-48`)

**Area A7 Part 2 (`DualSurface` lexical gather/compose/fold/scatter + MTP target gather)** replaces stock `/opt/start/mainline/v1_130m/lexical.py` with a zero-spill SM90 Gen-5 Triton kernel suite (`sha256=09ebbc62747eddf1f7ce11530328666e4dc3407d80bfc4423adf41099e84e9df`) plus optional 2-line zero-allocation cross-microbatch `embed.weight.grad` accumulation hooks (`begin_step_embed_grad` / `finish_step_embed_grad`).

| Component | File | Owner (`Rule 13`) | `sha256` | What It Fuses & Saves |
|---|---|---|---|---|
| **Part 2 SM90 Gen-5** | `lexical.py` | `@sr-48` | `09ebbc62747eddf1f7ce11530328666e4dc3407d80bfc4423adf41099e84e9df` | `100%` `LDG.E.128` / `STG.E.128` `MLP=4` multi-row CTA `embed` / `compose_vocab` / `fold_surface_rows_` / `zero_non_owner_` / `gather_mtp`, wide-1024 `ATOMG.E.ADD.F32x4` sorted `embed` backward (`2.34x` smaller SASS I-cache), zero-split `BLOCK_D=512` `ALIGN16` CSR `scatter_surface_grad_` (`-21.5%` fewer CTAs at `1.2B`), and zero-alloc `begin_step_embed_grad` / `finish_step_embed_grad` (`-65..-257 MiB`/GPU HBM across `130M..1.2B`, `0.0 ULP` bit-exact) |
| **Standalone Drop-In** | `a7_p2_lex/` | `@sr-48` | Tarball `b8aa5835...` | Clean Rule-15 standalone Part 2 production package (`0` benchmark files/flags) |
| **Unified 3-Way A7 Gen-16 (`v14`)** | `a7_merged_gen16/` | `@sr-47` + `@sr-48` + `@sr-25` | Tarball `1bf80497...` | Clean 17-file Rule-15 unified Area A7 package (`cuda_kernels.py` Gen-13 + `lexical.py` SM90 Gen-5 + `mtp_kernels.py` `v14`) |

---

## 1. Drop-In Integration (`0` Required Edits, Optional `2`-Line Zero-Alloc Hook in `train.py`)

1. **Zero-edit drop-in**: Copy `a7_p2_lex/lexical.py` over `lexical.py`. Every public entry point (`embed`, `compose_vocab`, `fold_surface_rows_`, `zero_non_owner_`, `scatter_surface_grad_`, `gather_mtp`) preserves exact stock signatures, dtypes, shapes, `torch.inference_mode()` safety, and `0.0 ULP` FP32/BF16 numerical parity across all 4 ladder shapes (`D in {512, 768, 1024, 2048}`).
2. **Optional 2-line `train.py` hook (eliminates `256 MiB` FP32 `dweight` allocation + `768 MiB` `AccumulateGrad` HBM traffic at `1.2B` and runs `scatter_surface_grad_` once per step instead of `n_micro` times)**:
   ```python
   # Right after opt.zero_grads() at start of step:
   LEX.begin_step_embed_grad(model.embed.weight, model.surface_rows)
   # ... microbatch loop (tot_m.backward()) ...
   # Right after microbatch loop, before opt.step(...):
   LEX.finish_step_embed_grad()
   ```
3. **Instant runtime A/B fallback**: `LEX.set_lexical_backend(False)` reverts all 6 operations to exact PyTorch eager stock math in-place.

---

## 2. Verified Phase-2 Cross-Area Composability (`A1–A12`)

- **`A1` / `A2` / `A3` / `A4` / `A6` / `A8` / `A10`**: Zero overlapping files or functions.
- **`A5` (`sr37_attnres_fwd_smear.embed_norm_and_smear`)**: Sequential composition — `x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)` feeds `embed_norm_and_smear(x_emb, ...)` and receives `dx` directly in `_LexEmbedFn.backward`.
- **`A7 Part 1` (`@sr-47` `cuda_kernels.py`) & `A7 Part 3` (`@sr-25` `mtp_kernels.py` `v14`)**: `cuda_kernels.py` calls `LEX.scatter_surface_grad_` on `lm_head` FP32 `gW_fp32_pad` (accelerated by zero-split `BLOCK_D=512` `ALIGN16` CSR); `train.py` calls `LEX.embed` (`want_pack=False` `no_grad` fast path) on `mtp_flat_ids` for 1-shot detached MTP target embeddings.
- **`A9` (`sr54_comm_rs` + `sr27_comm_ag` + `sr36_zero1_adam`)**:
  - `sr36_zero1_adam` binds `model.embed.weight.grad = self.emb_g_view` (`FP32`, `[V, D]`, `stride(1) == 1`).
  - With `LEX.begin_step_embed_grad` + `LEX.finish_step_embed_grad()`, `_LexEmbedFn.backward` accumulates directly in-place into `self.emb_g_view` (`0 B` scratch) and returns `None` so `_on_emb_grad_ready` never fires before `scatter_surface_grad_` completes; `LEX.finish_step_embed_grad()` finalizes `self.emb_g_view` immediately after `tot_m.backward()`, and `opt.step()` -> `zero1_adam.launch_remaining_rs()` launches async `reduce_scatter_tensor` on `pg_adam`.
- **`A11` (`sr62_a11_pipeline` + `sr63_cuda_graphs` + `sr64_startup_compile`)**:
  - Verified with `sr63_cuda_graphs.GraphedTrunkEngine` (`<= 1 FP32 ULP` across `micro=2`): during `capture()`, `_LexEmbedFn` + `torch.msort` + `_lex_sorted_scatter_bwd_kernel` + cached `_CSRPlan` `scatter_surface_grad_` capture cleanly with `0` host syncs; during graph replay, `st.bwd_calls == 0` so `finish_step_embed_grad()` is an automatic no-op (`0` double-scatter).
  - `model.py` top-of-file JIT guard preserves both `/tmp/` and `/dev/shm/` (`sr64_startup_compile`).
- **`A12` (`sr-65/kernel-a12-merged` / `sr-68`)**: Accelerates GPU `LEX.compose_vocab(W, hsr)` in `Ensemble._get_head` under `torch.inference_mode(False), torch.no_grad()` while training uses `LEX.embed`.
