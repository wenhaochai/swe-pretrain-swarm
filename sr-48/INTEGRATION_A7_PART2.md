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
   # Right after opt.zero_grads() at start of step (skip when A11 GraphedTrunkEngine is active,
   # since seg_0.bwd_graph captures embed backward + scatter_surface_grad_ + _foreach_add_ directly):
   if gt_engine is None:
       LEX.begin_step_embed_grad(model.embed.weight, model.surface_rows)
   # ... microbatch loop (tot_m.backward()) ...
   # Right after microbatch loop, before opt.step(...):
   if gt_engine is None:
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

## 3. Verified Phase-2 Cross-Area Composability (`A1–A12` Full 12-of-12 Stack)

- **`A1` / `A2` (`sr-53/a2-joint@5bb143043` `gd_a2`) / `A3` (`sr-20/a3_v3_prod`) / `A4` / `A6` / `A8` (`sr-50/kernel-a8-unified` Mode 2 `v4`) / `A10` (`sr-59/a10_prod` `v11` `sac_mm/split`)**: Zero overlapping files or functions (`ENV_DIFF = {}` on `import model` per `#8ed854e #32` item 5).
- **`A5` (`sr37_attnres_fwd_smear.embed_norm_and_smear`) + `A12` (`a12_infer_trunk.infer_embed_smear` & `Ensemble._get_head_weight`) + `A7 Part 2` (`LEX.embed` & `LEX.compose_vocab`)**:
  - During training, `x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)` feeds `_SR37.embed_norm_and_smear(x_emb, ...)` and receives `dx` directly in `_LexEmbedFn.backward`.
  - During `torch.inference_mode()` scoring (`nanotb.score` / `GRAD_PY`), both `a12_infer_trunk.infer_embed_smear` (`L1139`, when `surface_rows` is live) and `Ensemble._get_head_weight` (`L1555`, `LEX.compose_vocab(W, hsr)`) hit SM90 Gen-5's `want_pack=False` `InferenceTensor`-safe Triton fast paths (`ROWS_PER_CTA in {1, 4, 8}`, `0` dynamic-`T` recompiles).
  - **Phase-2 Merge Guard (`Inkling2Mini.hidden` `A12 + A5 + A7` `else:` nesting)**: both `A12` and `A5` indent `Inkling2Mini.hidden`'s embed+smear block under `if ...: ... else:`. Naive `git merge-file` aligns the two `else:` lines and drops `LEX.embed(...)`. Keep `LEX.embed` + `_SR37.embed_norm_and_smear` nested inside `A12`'s `else:` branch:
    ```python
    if _A12T is not None and _A12T.infer_embed_enabled(ids, self.training, self.emb_drop_p):
        hidden_states = _A12T.infer_embed_smear(self, ids, doc_start, eps)
    else:
        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            x_emb = self.embed(ids)
        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)
        if _SR37 is not None and _SR37.use_triton(x_emb, 0):
            hidden_states = _SR37.embed_norm_and_smear(
                x_emb, self.embed_norm, self.smear_proj, self.smear_bias, same1, eps, act_dt
            )
        else:
            hidden_states = rms_norm(x_emb, self.embed_norm, eps).to(act_dt)
            ...
    ```
- **`A7 Part 1` (`@sr-47` `cuda_kernels.py` Gen-13) & `A7 Part 3` (`@sr-25` `mtp_kernels.py` `v14`)**: `cuda_kernels.py` calls `LEX.scatter_surface_grad_` on `lm_head` FP32 `gW_fp32_pad` (accelerated by zero-split `BLOCK_D=512` `ALIGN16` CSR); `train.py` calls `LEX.embed` (`want_pack=False` `no_grad` fast path) on `mtp_flat_ids` for 1-shot detached MTP target embeddings.
- **`A9` (`Unified A9 v10.2`: `sr54_comm_rs` + `sr27_comm_ag` + `sr36_zero1_adam`) & `A11` (`Unified A11 v7`: `sr62_a11_pipeline` + `sr63_cuda_graphs` + `sr64_startup_compile`)**:
  - **Simultaneous 2-rank DDP parity verified across 3-way (`A7-P2 + A9 + A11`), 4-way (`A7 + A8 + A9 + A11`), and Full 12-of-12 (`A1..A12`, `42 .py` files, `preflight.py` `6/6 PASS`, `ENV_DIFF = {}`)**:
    - `A7-P2` (`2`-line hook) + `Unified A9` + `Unified A11` (`GraphedTrunkEngine`, `n_micro=2`): `max |dLoss| = 4.77e-7` (`1 FP32 ULP`), `max |dg| = 7.53e-7`, `max |dw| = 7.50e-8`.
    - Full `12-of-12` (`A1..A12` with canonical `v14_r3` A7 triplet `71daaf66 + ca2a2fcc + 7d33f631`): `d_losses = [0.0, 0.0, 4.77e-7, 9.54e-7]` (`0–2` FP32 ULPs over 4 multi-microbatch steps), `grad_modes_diff = 0.0`, `causal_diff = 0.0`.
  - **Exact `emb_g_view` async RS ordering in both modes**:
    - Without CUDA graphs (`A7-P2` + `A9`): `_LexEmbedFn.backward` accumulates directly into `sr36_zero1_adam.emb_g_view` (`0 B` scratch) and returns `None` so `_on_emb_grad_ready` never fires before `scatter_surface_grad_`; `LEX.finish_step_embed_grad()` finalizes `emb_g_view` once after `tot_m.backward()`, and `opt.step()` -> `zero1_adam.launch_remaining_rs()` launches coalesced async `reduce_scatter_tensor` on `pg_adam`.
    - With `GraphedTrunkEngine` (`A7-P2` + `A9` + `A11`): `seg_first.bwd_graph` captures `torch.msort` + `_lex_sorted_scatter_bwd_kernel` + cached-plan `scatter_surface_grad_` + `torch._foreach_add_` into `emb_g_view` (`0` host syncs) before `seg_first.backward` invokes `final_params` `_on_emb_grad_ready`, while `st.bwd_calls == 0` during replay makes `finish_step_embed_grad()` an automatic no-op (`0` race with in-flight RS, `0` double-scatter).
