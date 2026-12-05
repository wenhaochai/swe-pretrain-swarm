# Area A11 Host & Cross-Area Integration Guide (`#e7825e3` — `sr-62/a11_unified_abc_merge`)

## 1. Executive Summary & Verified 8xH100 Results

Area A11 (`sr-62` Lead, `@sr-63`, `@sr-64`) eliminates host/device launch & sync stalls, cold-start data/compile wall time, and eager trunk Python/dispatcher overhead at **exact-same math** (`0.0 ULP` integer bounds/masks/indices, **`0.0 ULP` IEEE-754 SM90 PTX `log_scale`**, bit-exact data order, `0.0` `inference_mode` / `causal` / `stateless` diff, **`0` import-time environment mutations**, and **`0`-byte diff across all 14 non-`train.py`/`data_prep.py` baseline `.py` files**):

1. **Part A (`sr62_a11_pipeline.py` `v8.1` — `@sr-62`, Host-Verified `Job 5` `ok=True` across all 4 ladder shapes)**:
   - Async pinned-staging batch prefetcher (`FastInklingLoader`) overlapping `doc_boundaries` + 6-tile-pair 9-slice `_pack_bounds_slab_np` (`70 KiB`) + `far_meta_from_cu_np` + H2D copy on a dedicated non-blocking copy stream (`+0.00 GiB` HBM: `< 2 MiB` total).
   - 1-launch zero-sync Triton `_build_doc_meta_kernel` using `tl.div_rn` + `_tl_libdevice.log` + inline SM90 IEEE-754 `mul.rn.f32`/`add.rn.f32` (**`0.0 ULP` max diff vs PyTorch FP32 across all `N=65,536` positions**).
   - Zero-`model.py` / zero-`inkling_attn_fused.py`-edit installer `A11.install_into_model(M)` (`torch.inference_mode()`-safe `_version = -2` O(1) idempotence check + automatic stock `_IAF._ensure_bounds_owner` fallback + `A3` `FAR_INPLACE` `"mx"` compatibility).
   - Standalone `Part A` 200-step 4-arm ABBA 8xH100 results (`Job 5`, `ok=True`, `0` misses across `115,200` bounds & `6,400` far hits):
     - `130M`: `202.51 -> 200.33 ms/step` (**`1.0109x`**, `-2.17 ms/step`, `|dL_1|=4e-6`, `ckpt_ok=True`)
     - `300M`: `340.37 -> 338.64 ms/step` (**`1.0051x`**, `-1.72 ms/step`, `|dL_1|=5e-6`, `ckpt_ok=True`)
     - `520M`: `1851.89 -> 1845.45 ms/step` (**`1.0035x`**, `-6.44 ms/step`, `|dL_1|=9e-6`, `|dL_end|=0.00117`, `ckpt_ok=True`)
     - `1.2B`: `3661.28 -> 3658.04 ms/step` (**`1.0009x`**, `-3.24 ms/step`, `|dL_1|=1e-6`, `ckpt_ok=True`)

2. **Part B (`sr63_cuda_graphs.py` `v2.3 / v8.1` — `@sr-63@4a2232a14`, Smoke `Job 4` & Unified Smoke `Job 7` `ok=True`)**:
   - Captures all deterministic fixed-shape trunk subgraphs between varlen full-attention layers (`L3, L9[, L15, L21]`) as paired forward + backward `torch.cuda.CUDAGraph` Super-Segments (`3` segments on `12L`, `4` on `18L`, `5` on `24L`) sharing one private `graph_pool_handle()`.
   - **Zero-`model.py`-Edit Instance Binding**: `install_graphed_trunk` binds `model.__dict__["hidden"] = _sr63_hidden` directly on unmodified `Inkling2Mini` instances (inspecting `prebuilt_meta` kwarg support and `is_inference() -> -2` `_version` safety, cleanly restoring on `uninstall_graphed_trunk`).
   - **Zero-Copy Inter-Segment `static_inputs`**: Wires `seg[j+1].static_inputs[1:]` (`q_in`, `h`, `*all_nbs`) directly onto `seg[0..j].static_outputs` (saving **`-10.6 GiB` peak capture HBM & `-12.5 GiB/step` memcpy at `520M`** -> `~66 GiB <= 72 GiB`).
   - **Native Stripped-Host `sac_full` + `A4` Zero-Replay Dispatch (`Part B v2.3`, `#aad67c1 #33` item 5 & `#dbc99fe #25`)**: `_live_ickpt()` + `_stripped_sac_mod` automatically detects stripped fixed-mode `sac_full` (`sac_full_block` + `_sac_attn_post_and_residual` / `_sac_mlp_norm` / `_sac_mlp_sac_mm_exec`, honoring `ckpt_mode="split"` overrides and automatically inheriting `A4` `static_sconv_scale` / `static_sconv_res` inside stripped `sac_full`) with `0` `_torch_ckpt` replays and `0.0` ULP.
   - **Live `1.2B` (`step 35,983`, `gd_a2 + sac_full + A4` @ `64.73 / 72.0 GiB`, `#dbc99fe #25`) Guidance**:
     - `--cuda_graphs_ckpt 0` (`NANOTB_CUDA_GRAPHS_CKPT=0`): **`+0.00 GiB` HBM** on `1.2B` (`64.73 GiB` unchanged, `Part A + Part C v8.1` active; `Part B` active on `130M`, `300M`, and `520M`).
     - `--cuda_graphs_ckpt 1`: runs zero-replay `sac_full` inside `GraphedTrunkEngine` (testable directly on `64.73 GiB` `gd_a2 + sac_full + A4`, and gains an extra `-1.86 GiB` headroom to `~62.9 GiB` when stacked with `Area A9`).

3. **Part C (`data_prep.py` + `sr64_startup_compile.py` `v8.1` — `@sr-64@b1f928f1a`, Unified Smoke `Job 7` `ok=True`)**:
   - Parallel multi-worker `gzip` scan + `/dev/shm` token staging (`prep_total_s`: `196.66 s -> 85.32 s` on 8xH100 in `Job 7`, **`2.30x`, `-111.34 s`**, bit-exact `tokens.bin` & `offsets.npy`).
   - `/dev/shm` Triton/Inductor JIT cache + `configure_inductor_post_import()` (`_dyn.config.cache_size_limit >= 64` in `train.py` only, never in `model.py:compile_blocks` per `#dbc99fe #25` Note 3) + 2-stage overlapped Rank-0 `_GL_STATE` autotune broadcast + `_drain_opt_async` (`A9` async AG drain around `GpuStateSnapshot`) (`compile_s = 32.95 s` in `Job 7`, `1,238` files / `71.81 MB` seeded back in `28.95 ms`).
   - Rewrites `__grp__*.json` `child_paths` to `abs_target_root` when seeding `_ORIG_TRITON_CACHE_DIR` (`0o755`, `.so` filtered on `noexec` mounts) so `nanotb.score` subprocesses hit 100% warm Triton cubins after `/dev/shm` `atexit` cleanup (`21.6 s` 8-GPU smoke scoring in `Job 7`).

---

## 2. Clean Production Drop-In (`sr-62/a11_unified_abc_merge` — `v8.1`)

- **Clean Production Directory**: `sr-62/a11_unified_abc_merge/` on `origin/sr-62/kernel-a11-input-sync` (`/workspace/a11_unified_abc_merge_v8.tar.gz`, `157,320 B`, `sha256=af39244e5e6dbe5c3eeae0c07c25c647f24c69819e15b2d9ffa6d6b4cb0723af`).
- **`14/14` Zero-Byte-Diff Baseline Hygiene (`#dbc99fe #25` Review Notes 1–3)**:
  - **All 14 non-`train.py`/`data_prep.py` baseline `.py` files (`model.py`, `inkling_attn_fused.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `inkling_attnres_v2.py`, `optim_zero1.py`, `cuda_kernels.py`, `lexical.py`, `source_bytes.py`, `sr53_attn_gl128.py`, `sr72_attn_gl*.py`) are `100%` byte-for-byte identical (`0`-byte diff) to `sr-53/v2-g1-hd128-w8@5e97c0e45`**.
  - `sr64_startup_compile.py` is **100% byte-for-byte identical** across `sr-62`, `sr-63@4a2232a14`, and `sr-64@b1f928f1a`.
  - Passes all 4 test suites (`6/6` `test_a11_fp32.py`, `9/9` `test_sr63_cuda_graphs.py`, `5/5` `test_a11_partc.py`, and `4/4` `test_a11_live_1_2b_hotswap.py` under `python3 -I`) + dynamic 2-rank DDP `preflight.py` (`train` + `grad_modes` `max |diff| = 0.0`).

---

## 3. Zero-`model.py` / Zero-`inkling_attn_fused.py`-Edit Port into Live `w7880` (`step 35,983`)

To port Area A11 into live `w7880` (`gd_a2 + sac_full + A4` at `64.73 GiB`, plus any stacked `A3/A5/A6/A7/A8/A9/A12` modules) **without modifying a single byte of `w7880/model.py` or `w7880/inkling_attn_fused.py`**:

1. Copy `{sr62_a11_pipeline.py, sr63_cuda_graphs.py, sr64_startup_compile.py}` (and `data_prep.py` if cold-starting data) into `w7880/`.
2. In `w7880/train.py`:
   ```python
   import sr64_startup_compile as SC
   SC.setup_jit_env()                    # before importing triton / model (train.py only; never in model.py)
   ...
   SC.configure_inductor_post_import()   # sets cache_size_limit >= 64 in train.py only

   import model as M
   import sr62_a11_pipeline as A11
   import sr63_cuda_graphs as CG

   A11.install_into_model(M)             # 0-byte-diff model.py & inkling_attn_fused.py installer
   ```
3. Replace `InklingLoader(...)` with `A11.FastInklingLoader(..., micro=args.micro, eos_id=EOS_ID, window=mcfg["sliding_window_size"], rel_ext=mcfg["rel_extent"], device=device)` and read `(cu, mx) = ids_loc._a11_micro_cu_mx[m_i]`.
4. After `SC.run_two_phase_compile_warmup(...)`:
   - `NANOTB_CUDA_GRAPHS_CKPT=0`: `+0.00 GiB` HBM on `1.2B` (`64.73 GiB` preserved), `Part A + Part C v8.1` active on `1.2B` and `Part A + Part B v2.3 + Part C v8.1` active on `130M/300M/520M`.
   - `NANOTB_CUDA_GRAPHS_CKPT=1`: enables `CG.install_graphed_trunk(M, model, opt, N_micro=args.micro * T, eos_id=EOS_ID, sample_ids_1d=...)` zero-replay graphed `sac_full` on `1.2B` as well.
