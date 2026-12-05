# Area A11 Host & Cross-Area Integration Guide (`#e7825e3` — `sr-62/a11_unified_abc_merge`)

## 1. Executive Summary & Verified 8xH100 Results

Area A11 (`sr-62` Lead, `@sr-63`, `@sr-64`) eliminates host/device launch & sync stalls, cold-start data/compile wall time, and eager trunk Python/dispatcher overhead at **exact-same math** (`0.0 ULP` integer bounds/masks/indices, **`0.0 ULP` IEEE-754 SM90 PTX `log_scale`**, bit-exact data order, `0.0` `inference_mode` / `causal` / `stateless` diff, **`0` import-time environment mutations**):

1. **Part A (`sr62_a11_pipeline.py` `v8` — `@sr-62`, Host-Verified `Job 5` `ok=True` across all 4 ladder shapes)**:
   - Async pinned-staging batch prefetcher (`FastInklingLoader`) overlapping `doc_boundaries` + 6-tile-pair 9-slice `_pack_bounds_slab_np` (`70 KiB`) + `far_meta_from_cu_np` + H2D copy on a dedicated non-blocking copy stream (`+0.00 GiB` HBM: `< 2 MiB` total).
   - 1-launch zero-sync Triton `_build_doc_meta_kernel` using `tl.div_rn` + `_tl_libdevice.log` + inline SM90 IEEE-754 `mul.rn.f32`/`add.rn.f32` (**`0.0 ULP` max diff vs PyTorch FP32 across all `N=65,536` positions**).
   - Zero-`model.py` / zero-`inkling_attn_fused.py`-edit installer `A11.install_into_model(M)` (`torch.inference_mode()`-safe `_version = -2` O(1) idempotence check + automatic stock `_IAF._ensure_bounds_owner` fallback + `A3` `FAR_INPLACE` `"mx"` compatibility).
   - Standalone `Part A` 200-step 4-arm ABBA 8xH100 results (`Job 5`, `ok=True`, `0` misses across `115,200` bounds & `6,400` far hits):
     - `130M`: `202.51 -> 200.33 ms/step` (**`1.0109x`**, `-2.17 ms/step`, `|dL_1|=4e-6`, `ckpt_ok=True`)
     - `300M`: `340.37 -> 338.64 ms/step` (**`1.0051x`**, `-1.72 ms/step`, `|dL_1|=5e-6`, `ckpt_ok=True`)
     - `520M`: `1851.89 -> 1845.45 ms/step` (**`1.0035x`**, `-6.44 ms/step`, `|dL_1|=9e-6`, `|dL_end|=0.00117`, `ckpt_ok=True`)
     - `1.2B`: `3661.28 -> 3658.04 ms/step` (**`1.0009x`**, `-3.24 ms/step`, `|dL_1|=1e-6`, `ckpt_ok=True`)

2. **Part B (`sr63_cuda_graphs.py` `v2.3 / v8` — `@sr-63@376e24a44`, Smoke `Job 4` & Unified Smoke `Job 7` `ok=True`)**:
   - Captures all deterministic fixed-shape trunk subgraphs between varlen full-attention layers (`L3, L9[, L15, L21]`) as paired forward + backward `torch.cuda.CUDAGraph` Super-Segments (`3` segments on `12L`, `4` on `18L`, `5` on `24L`) sharing one private `graph_pool_handle()`.
   - **Zero-`model.py`-Edit Instance Binding**: `install_graphed_trunk` binds `model.__dict__["hidden"] = _sr63_hidden` directly on unmodified `Inkling2Mini` instances (inspecting `prebuilt_meta` kwarg support and cleanly restoring on `uninstall_graphed_trunk`).
   - **Zero-Copy Inter-Segment `static_inputs`**: Wires `seg[j+1].static_inputs[1:]` (`q_in`, `h`, `*all_nbs`) directly onto `seg[0..j].static_outputs` (saving **`-10.6 GiB` peak capture HBM & `-12.5 GiB/step` memcpy at `520M`** -> `~66 GiB <= 72 GiB`).
   - **Native Stripped-Host `sac_full` Zero-Replay Dispatch (`Part B v2.3`, `#aad67c1 #33` item 5)**: Automatically detects stripped fixed-mode `sac_full` (`sac_full_block` + `_sac_attn_post_and_residual` / `_sac_mlp_norm` / `_sac_mlp_sac_mm_exec`, with or without `save_sc` or `STATS`) and runs zero `_torch_ckpt` replays at `0.0` ULP; opaque custom checkpoints without split hooks auto-skip cleanly (`+0.00 GiB`).
   - **Live `1.2B` `<= 72 GiB` Guidance**:
     - On standalone `A2 + sac_full` (`68.84 / 72.0 GiB` reserved), pass `--cuda_graphs_ckpt 0` (`NANOTB_CUDA_GRAPHS_CKPT=0`, `+0.00 GiB` HBM at `1.2B`, while `Part B` stays active on `130M`, `300M`, and `520M`).
     - When stacked with `Area A4` (`-5.50 GiB`) + `Area A9` (`-1.86 GiB`) (`~61.5 GiB` base on `1.2B`), `--cuda_graphs_ckpt 1` runs full zero-replay `sac_full` inside `GraphedTrunkEngine` well below `72 GiB`.

3. **Part C (`data_prep.py` + `sr64_startup_compile.py` `v8` — `@sr-64@ad08fce79`, Unified Smoke `Job 7` `ok=True`)**:
   - Parallel multi-worker `gzip` scan + `/dev/shm` token staging (`prep_total_s`: `196.66 s -> 85.32 s` on 8xH100 in `Job 7`, **`2.30x`, `-111.34 s`**, bit-exact `tokens.bin` & `offsets.npy`).
   - `/dev/shm` Triton/Inductor JIT cache + 2-stage overlapped Rank-0 `_GL_STATE` autotune broadcast + `_drain_opt_async` (`A9` `finish_async_ag`/`finish_all`/`zero1_adam.wait_all_gather`) around `GpuStateSnapshot` (`compile_s = 32.95 s` in `Job 7`, `1,238` files / `71.81 MB` seeded back in `28.95 ms`).
   - Rewrites `__grp__*.json` `child_paths` to `abs_target_root` when seeding `_ORIG_TRITON_CACHE_DIR` (`0o755`, `.so` filtered on `noexec` mounts) so `nanotb.score` subprocesses hit 100% warm Triton cubins after `/dev/shm` `atexit` cleanup (`21.6 s` 8-GPU smoke scoring in `Job 7`).

---

## 2. Clean Production Drop-In (`sr-62/a11_unified_abc_merge` — `v8`)

- **Clean Production Directory**: `sr-62/a11_unified_abc_merge/` on `origin/sr-62/kernel-a11-input-sync` (`/workspace/a11_unified_abc_merge_v8.tar.gz`, `sha256=00e67997eb923b143d3caddc03216d7257442dc6420a2ce128c3f4705999b3f0`).
- **3-Way Byte-Verified Convergence**:
  - `sr64_startup_compile.py` is **100% byte-for-byte identical** across `sr-62`, `sr-63@376e24a44`, and `sr-64@ad08fce79`.
  - `sr63_cuda_graphs.py` includes all `Part B v2.3` (`@sr-63@376e24a44`) stripped `sac_full` zero-replay + zero-`model.py`-edit dispatch plus `torch.inference_mode()` `_version = -2` safety.
  - `ZERO_IMPORT_ENV_DIFF` verified under `python3 -I`; bidirectional `step 35,983 <-> 35,984` checkpoint hot-swap verified (`0.0` hidden/logits diff, exact `state_dict()` & `rank_state_dict()` keys).

---

## 3. Zero-`model.py` / Zero-`inkling_attn_fused.py`-Edit Port into Live `w7880` (`step 35,983`)

To port Area A11 into live `w7880` (`gd_a2 + sac_full` + any stacked `A3/A4/A5/A6/A7/A8/A9/A12` modules) **without modifying a single byte of `w7880/model.py` or `w7880/inkling_attn_fused.py`**:

1. Copy `{sr62_a11_pipeline.py, sr63_cuda_graphs.py, sr64_startup_compile.py}` (and `data_prep.py` if cold-starting data) into `w7880/`.
2. In `w7880/train.py`:
   ```python
   import sr64_startup_compile as SC
   SC.setup_jit_env()  # before importing triton / model (train.py only; never in model.py)

   import model as M
   import sr62_a11_pipeline as A11
   import sr63_cuda_graphs as CG

   A11.install_into_model(M)      # 0-diff model.py & inkling_attn_fused.py installer
   CG.prepare_compile_cache(64)   # before M.compile_blocks()
   ```
3. Replace `InklingLoader(...)` with `A11.FastInklingLoader(..., micro=args.micro, eos_id=EOS_ID, window=mcfg["sliding_window_size"], rel_ext=mcfg["rel_extent"], device=device)` and read `(cu, mx) = ids_loc._a11_micro_cu_mx[m_i]`.
4. After `SC.run_parallel_compile_warmup(...)` (and `SC.seed_back_to_harness_cache()` on rank 0):
   - On standalone `w7880` (`A2 + sac_full` at `68.84 GiB`): set `NANOTB_CUDA_GRAPHS_CKPT=0` (`+0.00 GiB` HBM on `1.2B`, `Part A + Part C` active).
   - Once `A4 + A9` (`~61.5 GiB` on `1.2B`) are stacked: keep `NANOTB_CUDA_GRAPHS_CKPT=1` so `CG.install_graphed_trunk(M, model, opt, N_micro=args.micro * T, eos_id=EOS_ID, sample_ids_1d=...)` runs zero-replay graphed `sac_full` at `1.2B` too.
