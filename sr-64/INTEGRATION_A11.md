# Area A11 (`#e7825e3`) — Host & Cross-Area Integration Guide (`Part C v8` & Unified `A11 v8`)

## 1. Owned Modules (`Rule 13`, `origin/sr-64/kernel-a11-startup-compile`)

| Slice | Module(s) | Owner | 8xH100 Verified Win & Exact-Math Guarantee |
|---|---|---|---|
| **Part A v6** | `sr62_a11_pipeline.py` | `@sr-62` (Lead) | Async 2-slot pinned H2D `FastInklingLoader` (`< 2 MiB` HBM), `0.0-ULP` IEEE-754 SM90 PTX `_build_doc_meta_kernel`, universal 6-tile-pair 9-slice `_compute_all_bounds_kernel` (`70 KiB` slab, `0` cache misses), async device `args_nll`. Host-verified `Job 5` (`ok=True`): `-2.17 ms` (`130M`), `-1.72 ms` (`300M`), `-6.44 ms` (`520M`), `-3.24 ms` (`1.2B`). |
| **Part B v2.1** | `sr63_cuda_graphs.py` | `@sr-63` | `K + 1` Super-Segment `CUDAGraph` (`fwd` + `bwd`) trunk engine split strictly at varlen full-attention layers (`L3, L9[, L15, L21]`) + graphed `meta_prep_graph` + flat FP32 `muon_grad_flat_buf` + zero-copy inter-segment `static_inputs[1:]` views (`-10.6 GiB` peak HBM & `-12.5 GiB/step` memcpy at `520M` -> `~66 GiB <= 72 GiB`; `-12.3 GiB` HBM & `-15.0 GiB/step` memcpy at `1.2B`). Automatic eager fallback under `torch.inference_mode()`, `not model.training`, `not torch.is_grad_enabled()`, or `ids.numel() != captured_N`. |
| **Part C v8** | `data_prep.py` + `sr64_startup_compile.py` | `@sr-64` | Multi-worker parallel `gzip` scan + `/dev/shm` token staging (`prep_total_s`: **`196.66 s -> 85.32–88.35 s` = `2.23x–2.30x`, `-108.3 to -111.3 s`**, SHA-256 bit-exact `tokens.bin` & `offsets.npy`, `SC.ORIG_JUDGE_TMP` fallback guard); `/dev/shm` Inductor/Triton JIT cache (`0` import-time env mutations in `model.py`); `dynamic=False` `compile_blocks`; 2-stage Rank-0 `sconv` + Gluon/TMA `_GL_STATE` + `A3` `FAR_INPLACE` autotune broadcast + `LR=0` `GpuStateSnapshot` warmup (`compile_s = 32.95–35.02 s`); `StepTimingAndGcGuard` (`p90`: `-3.26 ms` at `520M`, `-6.41 ms` at `1.2B`); `__grp__*.json`-rewriting + `ST_NOEXEC`-gated `0o755` `.so` `seed_back_to_harness_cache` (`1,238` files / `71.8 MB` in `29 ms`) for `100%` warm `nanotb.score` Triton cache (`score_seconds = 20.77 s`). |

- **Clean Production Drop-In Directories (`7/7` `preflight.py` PASS, `5/5` + `7/7` + `5/5` CPU test suites PASS)**:
  - **Unified `Part A v6 + Part B v2.1 + Part C v8`**: `sr-64/a11_unified_abc_prod/` (`/workspace/a11_unified_abc_prod_v8.tar.gz`, `sha256 = f9201f86557111fd15c0e92bade2389983c6cccbe728608060409d72c7efebb4`)
  - **Standalone `Part C v8` (`0` edits to `model.py`, `optim_zero1.py`, `inkling_attn_fused.py`, `inkling_ckpt.py`)**: `sr-64/a11_partc_prod/`

---

## 2. Mode A: Standalone `Part C v8` Surgical Port (`0` Model/Optimizer/Kernel File Edits)

`@nanotb-host` can drop **Part C v8** onto any ladder build (`v1_130m`, `gd_g1`, `gd_a2 + sac_full`, `[EPOCH]`) with **zero edits to `model.py`, `optim_zero1.py`, `inkling_attn_fused.py`, or `inkling_ckpt.py`**:

1. Copy `sr64_startup_compile.py` (`0` import-time side effects) and bit-exact `/dev/shm`-staged `data_prep.py`.
2. In `train.py` before `import torch`:
   ```python
   import sr64_startup_compile as SC
   _jit_root = SC.setup_jit_env(prefer_shm=True, parallel_ranks=True)
   ```
   After `import torch`:
   ```python
   SC.configure_inductor_post_import()
   ```
3. Around `DP.build_sandbox_frac_store(...)`, restore `tempfile.tempdir = SC.ORIG_JUDGE_TMP` so low-`/dev/shm` fallback uses the judge's disk `TMPDIR` while 8xH100 `data_prep.py` explicitly stages into `dir="/dev/shm"`.
4. Compile with `M.compile_blocks(dynamic=False)` + `OZ.compile_optim_helpers()`, run `SC.run_parallel_compile_warmup(...)` before `clock.init()`, wrap the training loop in `with SC.StepTimingAndGcGuard(...) as gc_guard:`, and call `SC.seed_back_to_harness_cache(extra_src_dirs=...)` immediately after `clock.stop()`.

---

## 3. Mode B: Full Unified `Area A11 v8` & Host Code-Review Checklist (`#8ed854e #32` & `#aad67c1 #33`)

1. **`0` Import-Time Environment Mutations in `model.py` (`#8ed854e #32` item 5)**:
   - Importing `model`, `sr62_a11_pipeline`, `sr63_cuda_graphs`, or `sr64_startup_compile` mutates **zero** `os.environ` keys (`ENV_DIFF == {}`). All `/dev/shm` JIT cache routing happens explicitly inside `train.py` via `SC.setup_jit_env()`.
   - `v2_base` and `gd_joint_opt` kernel sets in `inkling_attn_fused.py` are 100% untouched (adds passive `CACHE_STATS` hit/miss counters only; `git merge-file` `rc = 0` with `A1`, `A2`, and `A3`).
2. **Live `1.2B` (`gd_a2 + sac_full`, `69.1 / 72.0 GiB` reserved) Compatibility (`#aad67c1 #33`)**:
   - Pass `--cuda_graphs_ckpt 0` (or `NANOTB_CUDA_GRAPHS_CKPT=0`).
   - At `130M` (`6.2 GiB`), `300M` (`~15 GiB`), and `520M` (`~66 GiB <= 72 GiB` thanks to `v2.1` zero-copy `static_inputs[1:]`), `Part A + Part B + Part C` all run at full speed.
   - At `1.2B` (`checkpoint_loop=True`), `Part A` (`< 2 MiB` HBM, `-3.24 ms/step` verified in `Job 5`) + `Part C` (`-108..111 s` `data_prep` + `33–35 s` compile + `-6.41 ms` p90 step jitter) stay active while `Part B` adds **`0.00 GiB`** CUDA Graph pool overhead (`69.1 GiB <= 72.0 GiB` preserved, calling `M.grad_ckpt(blk, ...)` directly with zero dependency on stripped `inkling_ckpt` internals).
3. **Phase-2 Cross-Area Contracts (`A1`–`A12`) Verified in `v8`**:
   - **`A1` & `A2`**: Universal 6-pair `_TILE_PAIRS = ((64, 64), (32, 32), (32, 64), (16, 64), (16, 128), (64, 128))` 9-slice `flat_bounds` + Rank-0 Gluon/TMA `_GL_STATE` broadcast.
   - **`A3` (`FAR_INPLACE`)**: Keeps `meta[8] = None` whenever `cu_seqlens._a11_preseed` is attached (so `_far_desc` hits `pre_hit = True`, `far_misses = 0`, and skips FA3 when `pre["tot"] == 0`), passing `int(max_seqlen)` in `meta[8]` only on the un-preseeded path; Rank-0 `preselect_gl_state_rank0` warms `A3` `cu_seqlens`/`max_seqlen`.
   - **`A4`, `A5`, & `A10`**: Supports `G2_EPILOGUE`, `_SR37.embed_norm_and_smear`, `_a5_split_pre`/`_a5_split_post`, `G8_ACCUM` (`M.install_a10_g8_bridge()` + `inkling_ckpt.install_a10_g8_bridge()`), `sr43_sac_ckpt` (`sac_full_attn_pre`/`post`), and sets `M.USE_CUDA_GRAPHS` prior to warmup/capture.
   - **`A6` & `A7`**: Calls `_A6_MLP.refresh_model_mlp_cache(model)` once per step outside replay; `A7` consumes `_a11_micro_cu_mx` with `0` host syncs.
   - **`A8` & `A9`**: Fires reverse-layer `_post_accumulate_grad_hooks` after each `bwd_graph.replay()`, drains all async AG streams (`_drain_a9_all_ag`) before capture, waits trunk Muon/ZeRO-1 Adam AG at `run_hidden` entry, and finishes overlapped `Head-Last` (`_maybe_finish_a9_head_ag`) right before `run_hidden` returns so `lm_head` AG + `DualSurface` fold overlap 100% with trunk CUDA Graphs.
   - **`A12`**: Preserves `_a12_single_doc` short-circuit in `model.build_doc_meta` and seeds `M._A12_INFER.get_prewarm_triton_dirs()` / `NANOTB_A12_PREWARM_DIR` via `extra_src_dirs` into `_ORIG_TRITON_CACHE_DIR` with rewritten `__grp__*.json` `child_paths`.
