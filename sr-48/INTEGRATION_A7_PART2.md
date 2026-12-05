# Area A7 Part 2 Host Integration Guide (`#90c1a4b` — `@sr-48`)

**Area A7 Part 2 (`DualSurface` lexical gather/compose/fold/scatter + MTP target gather)** replaces stock `/opt/start/mainline/v1_130m/lexical.py` with a zero-spill, **zero-atomic, 100% bit-deterministic** SM90 Gen-6r2 Triton kernel suite (`sha256=71cd943a68847bce47bcbd1f0666b091738900d7e8ad1398d21dccb236b4f082`; frozen Wave-1 SM90 Gen-5 `r2` remains available at `ca2a2fccf30b5790c0d8c150eea9d7b53a809ecfe218a3f926e32f4138003885`) plus optional 2-line zero-allocation cross-microbatch `embed.weight.grad` accumulation hooks (`begin_step_embed_grad` / `finish_step_embed_grad`).

| Component | File | Owner (`Rule 13`) | `sha256` | What It Fuses & Saves |
|---|---|---|---|---|
| **Wave-2 Part 2 SM90 Gen-6r2 (`sr-48/a7-p2-gen6`)** | `a7_p2_gen6_prod/lexical.py` | `@sr-48` | `71cd943a68847bce47bcbd1f0666b091738900d7e8ad1398d21dccb236b4f082` | **`0` atomics across all `22/22` `sm_90a` cubins** (2-pass L2 boundary-carry sorted `embed` bwd + 1-warp Hopper CSR `scatter_surface_grad_` -> **100% run-to-run bit-deterministic**), packed-`uint64` `r_pack64` (`-33%` L2), wide `(BLOCK_D=1024, num_warps=8)` FP32/BF16 gather/compose/fold (`pid_d==0` skips `surface_rows` at `1.2B`), `INK_A7_LEX_KERNEL` / `set_eager_mode` in-process `ABBA` toggle, and native `n_micro=n_micro` pre-`AccumulateGrad` real-NCCL `A9`/`A8` hook finalization (`-65..-257 MiB`/GPU HBM & `5.15x–5.99x` lower HBM3 traffic, `0.0 ULP` forward bit-exact) |
| **Wave-2 Unified 3-Way A7 Gen-17 (`sr-48/a7-p2-gen6`)** | `a7_merged_gen17_prod/` | `@sr-47` + `@sr-48` + `@sr-25` | Tarball `ff128579...` | Clean 17-file Rule-15 Wave-2 package (`cuda_kernels.py` Gen-14r3 `a9e30f5d` + `lexical.py` SM90 Gen-6r2 `71cd943a` + `mtp_kernels.py` `v15r2` `79c4b8b2` + `shared_buf_bf16` / `n_micro` `train.py` `72035216`; **all 3 parts have `0` backward gradient atomics** and `INK_A7_{CE,LEX,MTP}_KERNEL` toggles; `0`-byte diff on `model.py` & `data_prep.py` vs `v1_130m`) |
| **Frozen Wave-1 Part 2 SM90 Gen-5 (`r2` ABA-proof)** | `a7_p2_lex/lexical.py` | `@sr-48` | `ca2a2fccf30b5790c0d8c150eea9d7b53a809ecfe218a3f926e32f4138003885` | Frozen Wave-1 (`origin/sr-48/kernel-a7-p2-lexical@bf488c3a6`, `Rule 17`; standalone tarball `960ebbba...`, unified Gen-16 tarball `ec6b1092...`, 8xH100 `job 9` `ok=True`) |

*(For the dedicated `#aad67c1 #37/#38` Live-`1.2B` `step 41,980` 2-line `train.py` port diff, see `HOST_PORT_A7_PART2_STEP41980.md`.)*

---

## 1. Drop-In Integration (`0` Required Edits, Optional `2`-Line Zero-Alloc Hook in `train.py`)

1. **Zero-edit drop-in**: Copy `a7_p2_gen6_prod/lexical.py` (`71cd943a...`) over `lexical.py`. Every public entry point (`embed`, `compose_vocab`, `fold_surface_rows_`, `zero_non_owner_`, `scatter_surface_grad_`, `gather_mtp`) preserves exact stock signatures, dtypes, shapes, `torch.inference_mode()` safety (`0` autograd tensors saved under `no_grad`/`inference_mode`), `0.0 ULP` FP32/BF16 forward bit-exactness, and **100% run-to-run bit-deterministic zero-atomic backward** across all 4 ladder shapes (`D in {512, 768, 1024, 2048}`).
2. **Optional 2-line `train.py` hook (eliminates `256 MiB` FP32 `dweight` allocation + `768 MiB` `AccumulateGrad` HBM traffic at `1.2B` and runs `scatter_surface_grad_` once per step instead of `n_micro` times)**:
   ```python
   # Right after opt.zero_grads() at start of step (skip when A11 GraphedTrunkEngine is active):
   if gt_engine is None:
       LEX.begin_step_embed_grad(model.embed.weight, model.surface_rows, n_micro=n_micro)
   # ... microbatch loop (tot_m.backward()) ...
   # Right after microbatch loop, before opt.step(...):
   if gt_engine is None:
       LEX.finish_step_embed_grad()
   ```
3. **Instant runtime `ABBA` toggle & Host `#dbc99fe #25` / `#aad67c1 #37/#38` Audit (`PASS` under `python3 -I`)**:
   - `LEX.set_eager_mode(True)` (or `os.environ["INK_A7_LEX_KERNEL"] = "eager"`) reverts all operations to exact PyTorch eager stock math in-place (`LEX.set_eager_mode(False)` / `"auto"` re-enables SM90 Triton; unknown values raise `ValueError`).
   - **`0` import-time or runtime mutations** to `os.environ` (`ENV_DIFF == {}`) or `torch._dynamo.config`, **`0` `torch.library` / `custom_op` registrations**, **`0` runtime autotuners**, and **`0` atomics** anywhere in `lexical.py`.

---

## 2. HBM3 Traffic Reduction & Hopper Roofline (`130M` – `1.2B`)

| Shape | `D` | `n_micro` | Stock Part 2 HBM Traffic/Step | SM90 Gen-6r2 + 2-Line Hook | Traffic Saved/Step | Roofline @ `2.8 TB/s` |
|---|---:|---:|---:|---:|---:|---:|
| **`130M`** | `512` | `1` | `1,308.6 MB` | `218.9 MB` | **`-1,089.8 MB` (`5.98x`)** | `0.078 ms` |
| **`300M`** | `768` | `1` | `1,962.9 MB` | `328.0 MB` | **`-1,635.0 MB` (`5.99x`)** | `0.117 ms` |
| **`520M`** | `1024` | `2` | `4,362.1 MB` | `800.1 MB` | **`-3,562.0 MB` (`5.45x`)** | `0.286 ms` |
| **`1.2B`** | `2048` | `4` | `15,703.5 MB` | `3,049.7 MB` | **`-12,653.8 MB` (`5.15x`)** | `1.089 ms` |

- **Sustained `1.2B` Value Across `step 41,980 -> 59,972` (`70% -> 100%` segment)**:
  - Even after `HomoConj-CE` and `TF-MTP` schedule turn-off at `65%` (`step 38,981`), `DualSurface` (`LEX.embed` + `begin/finish_step_embed_grad` + CSR `scatter_surface_grad_` + `fold_surface_rows_`) runs on **100% of remaining `17,992` steps** (`71,968` microbatches), eliminating `-256 MiB` persistent `dweight` + `-192 MiB` transient fold/scatter buffers (`64.73 -> ~64.29 GiB` reserved on `gd_a2 + sac_full + A4`) and saving `~12.1 GB/step` of HBM3 traffic to `100%` completion.

---

## 3. Verified Phase-2 Cross-Area Composability (`A1–A12` Full 12-of-12 Stack)

- **`A1` / `A2` (`gd_a2`) / `A3` / `A4` (`scan_r32_u1_w1`) / `A6` / `A8` / `A10` (`sac_full`)**: Zero overlapping files or functions (`ENV_DIFF == {}`).
- **`A5` (`sr37_attnres_fwd_smear.embed_norm_and_smear`) + `A12` (`a12_infer_trunk.infer_embed_smear` & `Ensemble._get_head_weight`) + `A7 Part 2` (`LEX.embed` & `LEX.compose_vocab`)**:
  - Keep `LEX.embed` + `_SR37.embed_norm_and_smear` nested inside `A12`'s `else:` branch in `Inkling2Mini.hidden`.
  - Under `torch.inference_mode()` scoring, `LEX.embed` and `LEX.compose_vocab` hit `want_pack=False` `InferenceTensor`-safe Triton fast paths (`0` dynamic-`T` recompiles).
- **`A7 Part 1` (`@sr-47` `cuda_kernels.py` Gen-14r3 `a9e30f5d`) & `A7 Part 3` (`@sr-25` `mtp_kernels.py` `v15r2` `79c4b8b2`)**: `cuda_kernels.py` omits dead `ce_ws.surf_tmp` (`-64 MiB` at `1.2B`) and calls `LEX.scatter_surface_grad_` directly on `gW_fp32_pad`; `train.py` shares `ce_ws.buf_bf16` (`-96 MiB` at `1.2B`) and uses `LEX.embed` on `mtp_flat_ids`.
- **`A9` (`Unified A9`) & `A8` (`Mode 1` Backward Overlap) & `A11` (`GraphedTrunkEngine`)**:
  - Passing `n_micro=n_micro` in `LEX.begin_step_embed_grad(model.embed.weight, model.surface_rows, n_micro=n_micro)` finalizes `scatter_surface_grad_` in-place on `is_last` inside `_LexEmbedFn.backward` *before* C++ `AccumulateGrad::apply` fires `zero1_adam._on_emb_grad_ready` or `_on_emb_param` (`0.0 ULP` bit-identical to Option A/B on 4-rank simulated-NCCL, `-256 MiB` zero-alloc across all `n_micro`, `1x/step` CSR scatter, and `100%` early backward `emb` RS overlap).
