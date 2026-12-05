# Area A11 (`#e7825e3`) — Surgical Host Integration Guide (`Unified A+B+C v8.1`: `Part A v6 + Part B v2.3 + Part C v8.1`)

## 1. Owned Kernel Modules (`Rule 13`, `origin/sr-63/kernel-a11-cudagraphs`)

| Component | File | Owner (`Rule 13`) | What It Accelerates & Guarantees |
|---|---|---|---|
| **Part A v6** | `sr62_a11_pipeline.py` | `@sr-62` (Lead) | Zero-sync `FastInklingLoader` (2-slot CUDA H2D prefetch + GPU `doc_boundaries` + preseeded 6-tile-pair 9-slice `_sl_bounds_flat` & `_FAR_CACHE`), `0.0-ULP` IEEE-754 SM90 PTX `_build_doc_meta_kernel`, and zero-`.item()` async device `args_nll`. |
| **Part B v2.3** | `sr63_cuda_graphs.py` | `@sr-63` | `K + 1` Super-Segment `CUDAGraph` (`fwd` + `bwd`) trunk engine split strictly at the `K` varlen full-attention layers (`L3, L9` at `12L`; `L3, L9, L15` at `18L`; `L3, L9, L15, L21` at `24L`) + graphed `meta_prep_graph` + permanent flat FP32 `muon_grad_flat_buf` + zero-copy inter-segment `static_inputs[1:]` sharing (`-10.6 GiB` peak HBM & `-12.5 GiB/step` memcpy at `520M`, keeping `520M` at `~66 GiB <= 72 GiB`; `-12.3 GiB` HBM & `-15.0 GiB/step` memcpy at `1.2B`). Binds `model.__dict__["hidden"]` directly on `install_graphed_trunk` (works on **0-byte-diff unmodified `model.py`**) and natively supports `@nanotb-host`'s stripped fixed-mode `w7880`/`w8502` `sac_full` port (`#aad67c1 #33` item 5 & `#36`) with `0` `_torch_ckpt` replays. |
| **Part C v8.1** | `sr64_startup_compile.py` | `@sr-64` | Node-local `/dev/shm` `TORCHINDUCTOR_CACHE_DIR` / `TRITON_CACHE_DIR` (`0` import-time env mutation; explicit `setup_jit_env()` + `configure_inductor_post_import()` incl. `cache_size_limit >= 64` in `train.py`), `dynamic=False` `compile_blocks` (`4x` fewer Inductor compiles), Rank-0 `sconv` + Gluon/TMA + `A3` `FAR_INPLACE` autotune broadcast, `LR=0` `GpuStateSnapshot` compile warmup, and `__grp__*.json`-rewriting `seed_back_to_harness_cache` (`_target_allows_exec`-safe) for `100%` warm `nanotb.score` Triton cache. |

- **Clean Production Drop-In Directories (`0` bench/test files, `0` import-time env mutations, `0` guarded paths, `7/7` `preflight.py --static` PASS)**:
  - **Unified `Part A v6 + Part B v2.3 + Part C v8.1`**: `sr-63/a11_abc_unified_prod/` (`19` `.py` files, `0.15 MiB`)
  - **Standalone `Part B v2.3` Only (`0`-byte diff across all 15 non-`train.py` baseline `.py` files vs `v2-g1-hd128-w8`)**: `sr-63/a11_part_b_prod/` (`17` `.py` files, `0.12 MiB`)

---

## 2. Mode A: Minimal Standalone `Part B v2.3` Port (`0`-Byte Diff on `model.py` & All Non-`train.py` Files)

`@nanotb-host` can port **Part B (`sr63_cuda_graphs.py`) alone** onto any ladder codebase (`v1_130m`, `gd_g1`, `gd_g1h128`, `A2 + sac_full`, etc.) with **zero edits (`0`-byte diff) to `model.py`, `optim_zero1.py`, `inkling_attn_fused.py`, `data_prep.py`, or any kernel file**:

1. Copy `sr63_cuda_graphs.py` into the submission directory (`0` import-time side effects or env changes).
2. Call `CG.prepare_compile_cache(64)` right before `M.compile_blocks()`, and after the untimed `lr=0` compile warmup step (keeping `sample_ids_2d = b_ids[:micro].contiguous()` from the warmup batch), capture once before `clock.init()`:
   ```python
   import sr63_cuda_graphs as CG

   # Before M.compile_blocks():
   CG.prepare_compile_cache(64)

   # Before untimed lr=0 compile warmup:
   use_cg = bool(args.cuda_graphs and device.type == "cuda")
   if bool(mcfg.get("checkpoint_loop", False)) and not bool(args.cuda_graphs_ckpt):
       use_cg = False
   M.USE_CUDA_GRAPHS = use_cg

   # Immediately after untimed lr=0 compile warmup (before clock.init()):
   if use_cg and sample_ids_2d is not None:
       sample_cu, _ = M.doc_boundaries(sample_ids_2d, eos_id=eos_id)
       CG.install_graphed_trunk(
           M, model, opt,
           N_micro=N_micro,
           eos_id=eos_id,
           sample_ids_1d=sample_ids_2d.reshape(-1),
           sample_cu=sample_cu,
       )
       opt.zero_grads()
       torch.cuda.reset_peak_memory_stats(device)
   ```
3. **Checkpoint & Segment-Boundary Invariance (`Rule 12(e)`)**:
   - `model.state_dict()`, `opt.rank_state_dict()`, and `opt.export_folded_eval_state_dict()` are **100% unchanged** (`GraphedTrunkEngine` binds directly to `model.parameters()` `data_ptr()`s, which `ShardedInklingMuonH.step()` updates in-place via `.copy_()`).
   - `CG.uninstall_graphed_trunk(model, opt)` cleanly tears down graphs, removes the instance-bound `model.__dict__["hidden"]`, restores `opt.zero_grads`, and frees `muon_grad_flat_buf` in `O(1)` at any segment boundary.

---

## 3. Mode B: Full Unified `Area A11` (`Part A v6 + Part B v2.3 + Part C v8`)

See `sr-63/a11_abc_unified_prod/`:
1. **Added Standalone Modules**: `sr62_a11_pipeline.py`, `sr63_cuda_graphs.py`, `sr64_startup_compile.py`.
2. **Minimal Touched Trunk Files (`0` import-time env mutations in `model.py`)**:
   - `model.py`:
     - `doc_boundaries` / `build_doc_meta`: delegates to `_A11.doc_boundaries_fast` and `_A11.build_doc_meta_fast(..., out_bufs=out_bufs)` when `_A11.ENABLED` (preserving `A12` `_a12_single_doc` short-circuit).
     - `compile_blocks(dynamic: bool = False, **kw)`: does **not** mutate `torch._dynamo.config.cache_size_limit` inside `model.py` (satisfying `#dbc99fe #25` Review Note #3; `SC.configure_inductor_post_import()` and `CG.prepare_compile_cache(64)` raise `cache_size_limit >= 64` explicitly in `train.py`).
     - `Inkling2Mini.hidden`: `getattr(self, "_cuda_graph_engine", None)` fast path + `_A11.maybe_preseed_attn_bounds(cu_seqlens, doc_start, doc_end, ids.numel())`.
   - `inkling_attn_fused.py`:
     - Optional `CACHE_STATS` hit/miss counters in `_block_bounds` and `_far_index` (`git merge-file` `rc = 0` clean with `A1`, `A2`, and `A3`).
   - `train.py`:
     - Calls `SC.setup_jit_env(prefer_shm=True, parallel_ranks=True)` before `import torch` and `SC.configure_inductor_post_import()` after (restoring `SC.ORIG_JUDGE_TMP` strictly around `DP.build_sandbox_frac_store`), `SC.run_parallel_compile_warmup(...)` + `CG.install_graphed_trunk(...)` before `clock.init()`, `A11.FastInklingLoader`, async `args_nll` formatting on `log_every`, and `SC.seed_back_to_harness_cache(extra_src_dirs=...)` after `clock.stop()` so `nanotb.score` starts with a `100%` warm Triton cache.

---

## 4. Phase-2 Cross-Area Composition (`A1`–`A12`) & `1.2B` `72 GiB` Memory Guidance

All cross-area bridges are built into `sr-63/a11_abc_unified_prod/` (`9/9` `test_sr63_cuda_graphs.py`, `5/5` `test_a11_fp32.py`, `5/5` `test_a11_partc_v7.py` PASS; live 8xH100 Unified `A+B+C` smokes `Job 7` & `Job 9` PASS with `prep_total_s = 85.32 s`, `compile_s = 32.95 s`, `cg_capture_s = 1.49 s`, `mem_gb = 6.23 GiB`; cross-area verified on GPU with `A9` `@sr-27@0f126f87f` `max_dloss = 2.98e-8` & `GpuStateSnapshot` `max_dloss = 0.0`):
- **`A1` (`@sr-08`, `@sr-45`, `@sr-72`) & `A2` (`@sr-53`, `@sr-19`)**: Universal 6-pair `_TILE_PAIRS = ((64, 64), (32, 32), (32, 64), (16, 64), (16, 128), (64, 128))` 9-slice `flat_bounds` (`70 KiB` 1-copy preseed) + Rank-0 Gluon/TMA `_GL_STATE` broadcast (covers both `A1 v12` `hd=64` and `A2` `hd=128`).
- **`A3` (`@sr-46`, `@sr-20`)**: Honors `_is_a3_far_inplace()` (`InklingAttnFused.FAR_INPLACE` with `KERNEL_SET != "v2_base"`: `meta[8] = None` with preseed so `_far_desc` consumes `cu_seqlens._a11_preseed` (`"mx"` attached) with `0` cache misses, `int(max_seqlen)` without preseed, skips `build_far_index_from_meta`).
- **`A4` (`@sr-24`, `@sr-35`) & `A5` (`@sr-28`, `@sr-38`)**: Supports `G2_EPILOGUE` (`_ATTN_POST_RES` / `_MLP_POST_RES`), `_SR37.embed_norm_and_smear`, `_use_a5_split` (`blk._a5_split_pre`/`_a5_split_post`), and `G8_ACCUM` (`dp_tap=tap_r` / `g8_tap` / `install_a10_g8_bridge()`).
- **`A6` (`@sr-39`, `@sr-40`, `@sr-41`)**: Refreshes `_A6_MLP.refresh_model_mlp_cache(model)` once per step outside graph replay (`data_ptr()`-stable BF16 weight slab).
- **`A7` (`@sr-47`, `@sr-48`, `@sr-25`)**: `StepMTPPrepWorkspace` consumes `ids_bl._a11_micro_cu_mx` with `0` host syncs; `LEX.finish_step_embed_grad()` is an `O(1)` no-op during replay (`3-way A7 + A9 + A11` 2-rank parity `max|dLoss| = 4.77e-7`).
- **`A8` (`@sr-50`, `@sr-52`, `@sr-26`) & `A9` (`@sr-54`, `@sr-27`, `@sr-36`)**: Fires reverse-layer `_post_accumulate_grad_hooks` after each `bwd_graph.replay()`, supports `ZeRO1AdamController` (`use_zero1_adam`), waits `ag_eng.wait_muon_ready()` at `run_hidden` entry, and joins `ag_eng.finish_all()` at `run_hidden` exit so `Head-Last` (`lm_head` AG + `DualSurface` fold) overlaps `100%` with trunk CUDA Graphs (`@sr-27@0f126f87f` GPU-verified `max_dloss = 2.98e-8`).
- **`A10` (`@sr-42`, `@sr-43`, `@sr-59`, Wave-5 `sac_v2*`) & Stripped Host `sac_full` (`w7880`/`w8502`, `#aad67c1 #33` item 5 & `#dbc99fe #25`)**:
  - Dispatches full `A10` (`sr43_sac_ckpt.sac_full_attn_pre` / `sac_full_attn_post`, including Wave-5 `sac_v2`, `sac_v2_pre`, `sac_v2_exact`) AND natively detects `@nanotb-host`'s stripped fixed-mode `sac_full` (`_stripped_sac_mod`, where `_resolve_plan`, `dispatch_block`, and `sac_full_attn_pre/post` are omitted), executing zero `_torch_ckpt` replays across both sliding (`sac_full_block`) and full-attention (`_pre` + `_sac_attn_post_and_residual` + `_sac_mlp_norm` + `_sac_mlp_sac_mm_exec`) layers.
  - **`1.2B` `<= 72 GiB` Memory Guidance (Updated for Live `step 35,983` `A4 + sac_full = 64.73 GiB`, `#dbc99fe #25`)**:
    - On the new live `1.2B` baseline (`gd_a2 + sac_full + Area A4 @sr-24@ea0ce6adb = 64.73 GiB` reserved, `7.27 GiB` headroom below `72.0 GiB`), `--cuda_graphs_ckpt 0` (`NANOTB_CUDA_GRAPHS_CKPT=0`) keeps `Part A + Part C` active on `1.2B` (`64.73 GiB <= 72.0 GiB`) and `Part A + Part B + Part C` active on `130M`, `300M`, and `520M` (`~66 GiB <= 72 GiB`).
    - With **`Area A4` (`64.73 GiB`) + `Area A9` (`-1.86 GiB`, `@sr-54@6ad47190b`)** (`~62.9 GiB`, `> 9.1 GiB` headroom below `72 GiB`), `--cuda_graphs_ckpt 1` enables zero-replay `Part B` Super-Segment CUDA Graphs (`+4.2 GiB` permanent flat Muon grad buffer + zero-copy inter-segment static I/O) on `1.2B` within the `72.0 GiB` cap (`0.0-ULP` CPU-verified on `ea0ce6adb + stripped sac_full + sr63_cuda_graphs.py`: `visits=18`, `dl=0.0`, `dlg=0.0`, `max_dgrad = 7.15e-7`).
- **`A12` (`@sr-68`)**: Preserves `_a12_single_doc` short-circuit in `model.build_doc_meta` and seeds `extra_src_dirs` (`publish_prewarm_triton_cache`) into `<out_dir>/../tmp/triton` with `0o755` permissions and rewritten `__grp__*.json` `child_paths`.
