# Host Port Guide — Area `A7` Part 2 (`lexical.py` SM90 Gen-6r2) for Live `1.2B` `step 41,980` (`#aad67c1 #37/#38`)

## 1. Kernel File & Determinism / Import Audit (`#aad67c1 #37/#38` & `#dbc99fe #25`)
- **File**: `lexical.py` (`@sr-48`, Wave-2 branch `origin/sr-48/a7-p2-gen6`, directory `sr-48/a7_p2_gen6_prod/lexical.py`)
- **`sha256`**: `71cd943a68847bce47bcbd1f0666b091738900d7e8ad1398d21dccb236b4f082`
- **Import side effects**: **`0`** (`ENV_DIFF == {}` under `python3 -I`, `0` `torch._dynamo.config` mutations, `0` `torch.library` / `custom_op` registrations, `0` autograd tensors saved under `no_grad` / `inference_mode`)
- **Atomics**: **`0` `tl.atomic_*` instructions anywhere in `lexical.py`** (`0` `ATOM` / `ATOMG` / `RED` across all `22/22` `sm_90a` SASS cubins, `0` register spills; 2-pass L2 boundary-carry reduction in `_run_sorted_scatter_bwd` + disjoint CSR owner-row reduction in `_lex_csr_scatter_grad_unified_kernel` -> **100% run-to-run bit-deterministic**)
- **Runtime selectors**: **`0`** (static `D`-bucketed tile dispatch, zero warmup autotuning)
- **Forward exactness**: **`0.0 ULP` (`torch.equal` bit-identical)** to stock `/opt/start/mainline/v1_130m/lexical.py` across `embed`, `compose_vocab`, `fold_surface_rows_`, `zero_non_owner_`, and `gather_mtp` in both FP32 and BF16 (`D in {512, 768, 1024, 2048}`)
- **In-process `ABBA` toggle**: `LEX.set_eager_mode(True)` / `LEX.set_eager_mode(False)` or `os.environ["INK_A7_LEX_KERNEL"] = "eager" | "auto"` (zero Dynamo recompiles since `LEX.*` runs outside `M.compile_blocks()`)

---

## 2. Why Part 2 Still Matters on `step 41,980 -> 59,972` (`70% -> 100%` of `1.2B`)
Although `HomoConj-CE` (`beta_conj`) and `TF-MTP-{2,3}` (`lam2`, `lam3`) step off at `65%` (`step 38,981`), **`DualSurface` (`LEX.embed` forward/backward + `LEX.scatter_surface_grad_` on `embed` & `lm_head` + `LEX.fold_surface_rows_` on `opt.head_act`) runs on 100% of the remaining `17,992` steps (`71,968` microbatches at `n_micro = 4`)**:
- Eliminates **`-256 MiB` persistent FP32 `dweight`** per microbatch + **`-192 MiB` transient gather/scatter intermediates** per rank (`64.73 GiB -> ~64.29 GiB` reserved on `gd_a2 + sac_full + A4`).
- Eliminates **`~12.1 GB/step`** of HBM3 traffic (`4x` per-microbatch `scatter_surface_grad_` -> `1x` per step + `128`-bit `LDG.E.128` / `STG.E.128` gather, fold, sorted backward, and 1-warp Hopper CSR owner scatter).

---

## 3. Minimal Touched-File Diff (`0` Lines in `model.py`, `sac_full`, `optim_zero1.py`, `cuda_kernels.py`, `data_prep.py`)

### Option A — Pure Drop-In (`0`-Line Diff in `train.py`)
Replace `lexical.py` with `sr-48/a7_p2_gen6_prod/lexical.py` (`71cd943a...`). **`0` lines changed in any other file.** Accelerates `LEX.embed` fwd/bwd, `LEX.fold_surface_rows_` (`opt.head_act`), `LEX.scatter_surface_grad_` (`embed` & `lm_head`), and `LEX.compose_vocab` (`inference_mode` eval/export).

### Option B — Recommended `+2 / -0` Line Hook in `train.py` (`-256 MiB` Zero-Alloc Cross-Microbatch `embed.weight.grad` + `1x/step` CSR Scatter)
Replace `lexical.py` (`71cd943a...`) and apply **`sr-48/HOST_PORT_A7_PART2_TRAIN_HOOK.patch`** (`git apply --check`-verified against `v1_130m/train.py`, adding **2 lines** around the microbatch loop at `step >= 41,980` where `mtp_active == False`; if also used on `< 65%` steps or `130M/300M/520M`, optionally include the 2 `LEX.gather_mtp` lines below):

```diff
--- a/train.py
+++ b/train.py
@@ -592,6 +592,7 @@
             w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None
 
             opt.zero_grads()
+            LEX.begin_step_embed_grad(model.embed.weight, model.surface_rows, n_micro=n_micro)
             mtp_flat_buf.zero_()
             ...
             for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(micro_inputs):
                 ...
                 tot_m.backward()
 
+            LEX.finish_step_embed_grad()
```

*(Optional `< 65%` MTP target gather fusion — eliminates full `[32768, D]` `emb_det = LEX.compose_vocab(...)` materialization when `mtp_active == True`:)*
```diff
-            emb_det = None
-            if mtp_active:
-                emb_det = model.embed.weight.detach()
-                if model.surface_rows is not None and model.surface_rows.numel() > 0:
-                    emb_det = LEX.compose_vocab(emb_det, model.surface_rows)
             ...
-                        e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))
+                        e1_2 = LEX.gather_mtp(tgt_1d, idx2, 0, model.embed.weight, model.surface_rows)
             ...
-                        e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))
-                        e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))
+                        e1_3, e2_3 = LEX.gather_mtp(tgt_1d, idx3, (0, 1), model.embed.weight, model.surface_rows)
```

*(Note on `n_micro=n_micro`: passing `n_micro=n_micro` finalizes `scatter_surface_grad_` in-place on `is_last` inside `_LexEmbedFn.backward` **before** C++ `AccumulateGrad::apply` fires any `register_post_accumulate_grad_hook`, making it natively race-free with both stock `optim_zero1` and `A8`/`A9` backward-overlap hooks; calling `LEX.finish_step_embed_grad()` in `finally:` safely clears module state on exception.)*
