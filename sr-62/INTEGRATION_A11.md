# Area A11 Host & Cross-Area Integration Guide (`#e7825e3` — `sr-62/a11_unified_abc_merge`)

## 1. Executive Summary & Verified 8xH100 Results

Area A11 (`sr-62` Lead, `@sr-63`, `@sr-64`) eliminates host/device launch & sync stalls, cold-start data/compile wall time, and eager trunk Python/dispatcher overhead at **exact-same math** (`0.0 ULP` integer bounds/masks/indices, **`0.0 ULP` IEEE-754 SM90 PTX `log_scale`**, bit-exact data order, `0.0` `inference_mode` / `causal` / `stateless` diff, **`0` import-time environment mutations in `model.py`**):

1. **Part A (`sr62_a11_pipeline.py` — `@sr-62`, Host-Verified `Job 5` `ok=True` across all 4 ladder shapes)**:
   - Async pinned-staging batch prefetcher (`AsyncBatchLoader`) overlapping `doc_boundaries` + `ToolArgsTokenTagger` + `mtp_NextToken` + H2D copy on a dedicated non-blocking copy stream (`+0.00 GiB` HBM: `< 2 MiB` total).
   - 1-launch zero-sync Triton `_build_doc_meta_kernel` using `tl.div_rn` + `_tl_libdevice.log` + inline SM90 IEEE-754 `mul.rn.f32`/`add.rn.f32` (**`0.0 ULP` max diff vs PyTorch FP32 across all `N=65,536` positions**).
   - Universal 6-tile-pair (`(64,64), (32,32), (32,64), (16,64), (16,128), (64,128)`) 9-slice `_compute_all_bounds_kernel` (`70 KiB` slab) + zero-sync `_build_far_index_kernel` (`0` cache misses across `115,200` bounds hits & `6,400` far-index hits in `Job 5`; automatically skipped when `A3` `FAR_INPLACE=True`).
   - Standalone `Part A` 200-step 4-arm ABBA 8xH100 results (`Job 5`, `ok=True`):
     - `130M`: `202.51 -> 200.33 ms/step` (**`1.0109x`**, `-2.17 ms/step`, `|dL_1|=4e-6`, `ckpt_ok=True`)
     - `300M`: `340.37 -> 338.64 ms/step` (**`1.0051x`**, `-1.72 ms/step`, `|dL_1|=5e-6`, `ckpt_ok=True`)
     - `520M`: `1851.89 -> 1845.45 ms/step` (**`1.0035x`**, `-6.44 ms/step`, `|dL_1|=9e-6`, `|dL_end|=0.00117`, `ckpt_ok=True`)
     - `1.2B`: `3661.28 -> 3658.04 ms/step` (**`1.0009x`**, `-3.24 ms/step`, `|dL_1|=1e-6`, `ckpt_ok=True`)

2. **Part B (`sr63_cuda_graphs.py` `v2.1/v7` — `@sr-63`, Smoke `Job 4` & Unified Smoke `Job 7` `ok=True`)**:
   - Captures all deterministic fixed-shape trunk subgraphs between varlen full-attention layers (`L3, L9[, L15, L21]`) as paired forward + backward `torch.cuda.CUDAGraph` Super-Segments (`3` segments on `12L`, `4` on `18L`, `5` on `24L`) sharing one private `graph_pool_handle()`.
   - **Zero-Copy Inter-Segment `static_inputs` (`v2.1`)**: Wires `seg[j+1].static_inputs[1:]` (`q_in`, `h`, `*all_nbs`) directly onto `seg[0..j].static_outputs` (`0.00 GiB` extra static input buffers, saving **`-10.6 GiB` peak capture HBM & `-12.5 GiB/step` memcpy at `520M`** -> `~66 GiB <= 72 GiB`).
   - **Live `1.2B` (`A2 + sac_full`, `69.1 / 72.0 GiB` reserved) Compatibility (`#aad67c1 #34`)**: Setting `--cuda_graphs_ckpt 0` (`NANOTB_CUDA_GRAPHS_CKPT=0`, i.e. `use_cg = args.cuda_graphs and not mcfg.get("checkpoint_loop", False)`) keeps `Part B` `CUDAGraph` replay ON across `130M` (`6.2 GiB`), `300M`, and `520M` (`~66 GiB <= 72 GiB`) while adding **`0.00 GiB`** pool overhead at `1.2B` (`69.1 GiB <= 72.0 GiB` preserved for `A2 + sac_full`).

3. **Part C (`data_prep.py` + `sr64_startup_compile.py` `v7` — `@sr-64`, Unified Smoke `Job 7` `ok=True`)**:
   - Parallel multi-worker `gzip` scan + `/dev/shm` token staging (`prep_total_s`: `196.66 s -> 85.32 s` on 8xH100 in `Job 7`, **`2.30x`, `-111.34 s`**, bit-exact `tokens.bin` & `offsets.npy`).
   - `/dev/shm` Triton/Inductor JIT cache + 2-stage overlapped Rank-0 `_GL_STATE` autotune broadcast + parallel 8-rank `torch.compile` warmup (`compile_s = 32.95 s` in `Job 7`, `1,238` files / `71.81 MB` seeded back in `28.95 ms`).
   - Rewrites `__grp__*.json` `child_paths` to `abs_target_root` when seeding `_ORIG_TRITON_CACHE_DIR` (`0o755`, `.so` filtered on `noexec` mounts) so `nanotb.score` subprocesses hit 100% warm Triton cubins after `/dev/shm` `atexit` cleanup (`21.6 s` 8-GPU smoke scoring in `Job 7`).

---

## 2. Clean Drop-In Layout & Host Code-Review Checklist (`#8ed854e #33` & `#aad67c1 #34`)

- **Clean Production Directory**: `sr-62/a11_unified_abc_merge/` on `origin/sr-62/kernel-a11-input-sync` (`/workspace/a11_unified_abc_merge_v7.tar.gz`, `sha256=f042ba27f8248b232db5da6147be0284b3c8f4a8eb340454188badb3bdaf3802`).
- **Standalone Added Modules (`3` files)**:
  1. `sr62_a11_pipeline.py` (`@sr-62`, Part A)
  2. `sr63_cuda_graphs.py` (`@sr-63`, Part B)
  3. `sr64_startup_compile.py` (`@sr-64`, Part C)
- **Stock Files Touched (Zero Import-Time Env Mutations in `model.py`)**:
  - `model.py`: **0** `os.environ` (`TRITON_CACHE_DIR` / `TMPDIR`) edits (`ENV_DIFF == {}` on `import model`); `v2_base` 100% untouched; 4 minimal optional hooks (`import sr62_a11_pipeline`, `build_doc_meta` fast-path wrapper, `cache_size_limit >= 64`, and `Inkling2Mini.hidden` `cg_engine` / `prebuilt_meta` dispatch).
  - `inkling_attn_fused.py`: `v2_base` and `gd_joint_opt` untouched; adds lightweight `CACHE_STATS` counters only (`git merge-file` `rc = 0` across `A1`, `A2`, and `A3 v3`).
  - `data_prep.py`: bit-exact `/dev/shm`-staged multi-worker `build_sandbox_frac_store`.
  - `train.py`: wires `SC.setup_jit_env()`, `A11.AsyncBatchLoader`, `SC.run_parallel_compile_warmup(...)`, `CG.install_graphed_trunk(...)` (gated by `--cuda_graphs` and `--cuda_graphs_ckpt`), and `SC.seed_back_to_harness_cache()`.
- **Full 12-of-12 Campaign Super-Stack Verified (`A1..A12`)**:
  - Independently execution-verified with `A1 + A2 + A3 v3 + A4 + A5 + A6 + A7 + A8 + A9 + A10 + A11 v7 + A12` (`d_losses = [0.0, 0.0, 4.77e-7, 9.54e-7]`, `grad_modes = 0.0`, `causal = 0.0`, `stateless = 0.0`, exact `state_dict()` keys & resume across all 4 ladder shapes).
