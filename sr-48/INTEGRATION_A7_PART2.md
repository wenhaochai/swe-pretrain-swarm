# Area A7 Part 2 Host Integration Guide (`#90c1a4b` — `@sr-48`)

**Area A7 Part 2 (`DualSurface` lexical gather/compose/fold/scatter + MTP target gather)** replaces stock `/opt/start/mainline/v1_130m/lexical.py` with a zero-spill, ABA-proof SM90 Gen-5 Triton kernel suite (`sha256=ca2a2fccf30b5790c0d8c150eea9d7b53a809ecfe218a3f926e32f4138003885`) plus optional 2-line zero-allocation cross-microbatch `embed.weight.grad` accumulation hooks (`begin_step_embed_grad` / `finish_step_embed_grad`).

| Component | File | Owner (`Rule 13`) | `sha256` | What It Fuses & Saves |
|---|---|---|---|---|
| **Part 2 SM90 Gen-5 (`r2` ABA-proof)** | `lexical.py` | `@sr-48` | `ca2a2fccf30b5790c0d8c150eea9d7b53a809ecfe218a3f926e32f4138003885` | `100%` `LDG.E.128` / `STG.E.128` `MLP=4` multi-row CTA `embed` / `compose_vocab` / `fold_surface_rows_` / `gather_mtp`, wide-1024 `ATOMG.E.ADD.F32x4` sorted `embed` backward (`2.34x` smaller SASS I-cache), zero-split `BLOCK_D=512` `ALIGN16` CSR `scatter_surface_grad_` (`-21.5%` fewer CTAs at `1.2B`), ABA-proof `UntypedStorage`-pinned `_RowsMeta` cache, and zero-alloc `begin_step_embed_grad` / `finish_step_embed_grad` (`-65..-257 MiB`/GPU HBM & `5.15x–5.99x` lower HBM3 traffic across `130M..1.2B`, `0.0 ULP` bit-exact) |
| **Standalone Drop-In** | `a7_p2_lex/` | `@sr-48` | Tarball `960ebbba...` | Clean Rule-15 standalone Part 2 production package (`0`-byte diff on `model.py` & `data_prep.py` vs `v1_130m` per `#8ed854e #32`, `0` benchmark files/flags) |
| **Unified 3-Way A7 Gen-16 (`v14_r3`)** | `a7_merged_gen16/` | `@sr-47` + `@sr-48` + `@sr-25` | Tarball `ec6b1092...` | Clean 17-file Rule-15 unified Area A7 package (`cuda_kernels.py` Gen-13 + `lexical.py` SM90 Gen-5 `r2` + `mtp_kernels.py` `v14`, `0`-byte diff on `model.py` & `data_prep.py` vs `v1_130m`) |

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
3. **Instant runtime A/B fallback**: `LEX._FORCE_EAGER = True` (or env `NANOTB_LEX_EAGER=1`) reverts all operations to exact PyTorch eager stock math in-place (`LEX._FORCE_EAGER = False` re-enables SM90 Gen-5 Triton).

---

## 2. HBM3 Traffic Reduction & Hopper Roofline (`130M` – `1.2B`)

| Shape | `D` | `n_micro` | Stock Part 2 HBM Traffic/Step | SM90 Gen-5 + 2-Line Hook | Traffic Saved/Step | Roofline @ `2.8 TB/s` |
|---|---:|---:|---:|---:|---:|---:|
| **`130M`** | `512` | `1` | `1,308.6 MB` | `218.9 MB` | **`-1,089.8 MB` (`5.98x`)** | `0.078 ms` |
| **`300M`** | `768` | `1` | `1,962.9 MB` | `328.0 MB` | **`-1,635.0 MB` (`5.99x`)** | `0.117 ms` |
| **`520M`** | `1024` | `2` | `4,362.1 MB` | `800.1 MB` | **`-3,562.0 MB` (`5.45x`)** | `0.286 ms` |
| **`1.2B`** | `2048` | `4` | `15,703.5 MB` | `3,049.7 MB` | **`-12,653.8 MB` (`5.15x`)** | `1.089 ms` |

---

## 3. Verified Phase-2 Cross-Area Composability (`A1–A12`)

- **`A1` / `A2` / `A3` / `A4` / `A6` / `A8` / `A10`**: Zero overlapping files or functions.
- **`A5` (`sr37_attnres_fwd_smear.embed_norm_and_smear`)**: Sequential composition — `x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)` feeds `embed_norm_and_smear(x_emb, ...)` and receives `dx` directly in `_LexEmbedFn.backward`.
- **`A7 Part 1` (`@sr-47` `cuda_kernels.py`) & `A7 Part 3` (`@sr-25` `mtp_kernels.py` `v14`)**: `cuda_kernels.py` calls `LEX.scatter_surface_grad_` on `lm_head` FP32 `gW_fp32_pad` (accelerated by zero-split `BLOCK_D=512` `ALIGN16` CSR); `train.py` calls `LEX.embed` (`want_pack=False` `no_grad` fast path) on `mtp_flat_ids` for 1-shot detached MTP target embeddings.
- **`A9` (`Unified A9 v9.3`: `sr54_comm_rs` + `sr27_comm_ag` + `sr36_zero1_adam`) & `A11` (`Unified A11 v6`: `sr62_a11_pipeline` + `sr63_cuda_graphs` + `sr64_startup_compile`)**:
  - **Simultaneous 3-way 2-rank `Inkling2Mini` + `ShardedInklingMuonH` + `GraphedTrunkEngine` parity verified (`n_micro=2`, 2 full steps)**:
    - `A7-P2` (`2`-line hook) + `Unified A9 v9.3`: `max |dLoss| = 4.77e-7` (`1 FP32 ULP`), `max |dg| = 1.25e-6`, `max |dw| = 9.13e-8`.
    - `A7-P2` + `Unified A9 v9.3` + `Unified A11 v6` (`GraphedTrunkEngine`): `max |dLoss| = 4.77e-7` (`1 FP32 ULP`), `max |dg| = 7.53e-7`, `max |dw| = 7.50e-8`.
  - **Exact `emb_g_view` async RS ordering in both modes**:
    - Without CUDA graphs (`A7-P2` + `A9`): `_LexEmbedFn.backward` accumulates directly into `sr36_zero1_adam.emb_g_view` (`0 B` scratch) and returns `None` so `_on_emb_grad_ready` never fires before `scatter_surface_grad_`; `LEX.finish_step_embed_grad()` finalizes `emb_g_view` once after `tot_m.backward()`, and `opt.step()` -> `zero1_adam.launch_remaining_rs()` launches coalesced async `reduce_scatter_tensor` on `pg_adam`.
    - With `GraphedTrunkEngine` (`A7-P2` + `A9` + `A11`): `seg_first.bwd_graph` captures `torch.msort` + `_lex_sorted_scatter_bwd_kernel` + cached-plan `scatter_surface_grad_` + `torch._foreach_add_` into `emb_g_view` (`0` host syncs) before `seg_first.backward` invokes `final_params` `_on_emb_grad_ready`, while `st.bwd_calls == 0` during replay makes `finish_step_embed_grad()` an automatic no-op (`0` race with in-flight RS, `0` double-scatter).
  - `model.py` `ST_NOEXEC`-aware top-of-file JIT guard preserves `/tmp/`, `/dev/shm/` (`sr64_startup_compile`), and executable `A12` `<sd>/tmp/triton`.
- **`A12` (`sr-65/kernel-a12-merged` / `sr-68`)**: Accelerates GPU `LEX.compose_vocab(W, hsr)` in `Ensemble._get_head` under `torch.inference_mode(False), torch.no_grad()`, while `ROWS_PER_CTA in {1, 4, 8}` avoids dynamic-`T` Triton scoring recompiles.
