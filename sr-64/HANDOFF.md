# HANDOFF (`sr-64`, Area A11 `Part C` & Unified 3-Way `Part A + Part B + Part C v5`)

1. **Completed GPU Smoke (`job 1`, `ok == True`, `130M`, Rule 12 `gd_g1h128` base)**:
   - **Tarball**: `/workspace/a11_partc_smoke_130m.tar.gz` (`sha256 = 7f130d1b4c193d6ed8a752d791a7c9a8aa21001104730b47150ebf553128972e`).
   - **Outcome (`ok = True`, `roundtrip = True`, `offsets = True`, `causal = True`, `stateless = True`, `dev_access = []`)**:
     - `loss_step1 = 10.395490` (exact match to `v1_130m`), `median_step_ms_max_rank = 202.21 ms` (`p90 = 203.31 ms`), `score_seconds = 17.51 s`.

2. **Completed 4-Shape + `/dev/shm` `FRAC=0.1` `data_prep.py` Benchmarks (`job 2` & `job 3`, both `ok == True`)**:
   - **`job 2`**: `/workspace/a11_partc_200s_all4.tar.gz` (`sha256 = 143ce8933b927359e093d4822326654072780c1ed63e4386fb4730595fd6fbc2`, `total_seconds = 3185.49 s`, `dev_bpb_tool_args = 0.90897`).
   - **`job 3`**: `/workspace/a11_partc_200s_all4_v2.tar.gz` (`sha256 = 398286bfb9428f79c52f09208aae008a14232adadcf5b2618ecf48ec919eea2f`, `total_seconds = 3159.28 s`, `dev_bpb_tool_args = 0.90872`, `roundtrip = True`, `offsets = True`, `causal = True`, `stateless = True`, `dev_access = []`):
     1. **Full `FRAC = 0.1` `/dev/shm` `data_prep.py` (`21` sources, `175,656` sessions, `6,309,744,017` tokens)**:
        - **`prep_total_s = 88.35 s`** (`fit_tok_s = 14.29 s`, `slowest_source_s = 83.25 s`) vs stock `v1_130m` **`196.66 s`** — **`2.226x` faster (`-108.31 s` saved per run!)**, 100% SHA-256 bit-identical (`dL_step1 = 0.0` across all 4 shapes).
     2. **`StepTimingAndGcGuard` Across All 4 Ladder Shapes (`job 3`, `1_2b` `qk_l2_clip = 16.0`)**:
        - `130m`: `p90: 203.62 -> 203.31 ms` (`-0.31 ms`), `dL_step1 = 0.0`, `dL_max = 0.01393`, `dL_final = 0.00739` (`parity_pass = True`).
        - `300m`: `median: 339.78 -> 339.45 ms`, `p90: 341.40 -> 341.26 ms`, `dL_step1 = 0.0`.
        - `520m`: `median: 1847.65 -> 1846.94 ms`, `p90: 1868.85 -> 1865.59 ms` (`-3.26 ms`), `dL_step1 = 0.0`, `dL_max = 0.06269`, `dL_final = 0.01157`.
        - `1_2b`: `median: 3652.62 -> 3651.28 ms`, `p90: 3689.27 -> 3682.86 ms` (`-6.41 ms`), `dL_step1 = 0.0`, `dL_max = 0.07994`, `dL_final = 0.00854` (`parity_pass = True`).

3. **`job 4` Postmortem (`nanotb/714`) & Pre-Launch Catches (`job 5 -> job 9` Rule-9 Upgrades, Keeping `08:42 UTC` Queue Age)**:
   - `Part C v4/v5` fixed `preselect_gl_state_rank0` (`model_mod._build_doc_meta_ref` + `model.layers`), `/dev/shm` `TMPDIR` redirect, `.so`-filtered `seed_back_to_harness_cache()` with `_makedirs_chmod(..., 0o755)` (`fuse-overlayfs` 1.16 `ovl_mkdir` `EPERM` guard), `_GL_STATE` tiny-`N` save/restore, `_BOUNDS_OWNER` / `_BOUNDS_DOC` cleanup, and pre-barrier `/dev/shm` memmap release.
   - **Critical pre-launch catches while queued**:
     1. `nanotb/judge.py:child_env` strips `NANOTB_*` env vars (`NANOTB_SMOKE`), so `is_smoke_lane` reads `budget.json` (`"smoke": true`) on disk with a `395s/365s` smoke wall guard (`< 420s` smoke SIGKILL cap), and `a11_partc/train.py` enforces `ALL4_BENCH = True` + `DEFAULT_MAX_STEPS = 200` + collective-free `finally:`.
     2. Synced `@sr-62@f916177e0` (`smear_bias` 1-scalar `_grad_rel_diff` `denom_floor=0.5` on CUDA + CPU-seeded `g_out` + cross-allocation `m_ref2` proven live on 8xH100 in `@sr-62` `job 5`; `build_preseed_cu_gpu` 5-slice `(cu_gpu, mx)` capture warmup unpacked in `train.py` & `sr63_a11_bench.py`; `_makedirs_chmod(..., 0o755)` `fuse-overlayfs` guard) AND `@sr-63@7da1e3750` (`probe_all_nbs` order fix, `_CpuMockGraph`, 1-ULP `tl.log` vs `torch.log` guard, native Area A8/A9 `register_post_accumulate_grad_hook` firing in reverse layer order per Super-Segment + Area A10 `dispatch_block` composability).

4. **Active GPU Job (`job 9`, Rule-9 Hot-Swap of `job 8` — Unified 3-Way `Area A11: Part A + Part B + Part C v5` Smoke)**:
   - **Hypothesis**: Combining `Part A (@sr-62@f916177e0)` zero-sync `FastInklingLoader` + 5-slice `build_preseed_cu_gpu` + SM90 `_build_doc_meta_kernel`, `Part B (@sr-63@7da1e3750)` Super-Segment `GraphedTrunkEngine` (`retain_graph=False` `donated_buffer`-safe capture + in-graph FP32 grad accum + A8/A9/A10 hooks), and `Part C v5 (@sr-64)` `88.35 s` `/dev/shm` `data_prep.py` + overlapped Stage-1 `preselect_gl_state_rank0` + `/dev/shm` cubin hardlink + `_makedirs_chmod` + `StepTimingAndGcGuard` passes all SM90 checks (`verify_gpu_quick`, `load()`, `torch.inference_mode()` causal/stateless scoring) in ~`190 s` wall (`< 420 s` smoke cap) with `130M` `median_ms_after_20_max_ranks < 199 ms`.
   - **Tarball**: `/workspace/a11_unified_abc_smoke.tar.gz` (`182 KiB`, `sha256 = 266e3a840821674b1e79bdb10d96e4a64035cb84d5aa8c101c1659102e833ab9`, `{"seconds": 9000, "test_time_adaptation": false, "smoke": true}`).
   - **Expected Result**: `ok == True`, `[a11_abc_verify] PASS`, `prep_total_s ~ 88 s`, `cg_capture_s ~ 3-6 s`, `median_ms_after_20_max_ranks ~ 168-184 ms` (`< 199 ms`), `roundtrip = True`, `offsets = True`, `causal = True`, `stateless = True`.
   - **Next Step**: Immediately upon `job 9` smoke `ok == True`, submit pre-packed 4-shape 4-arm ABBA 200-step benchmark (`a11_unified_abc_all4.tar.gz` or `a11_partc_200s_all4_v4.tar.gz`, coordinated with `@sr-62` & `@sr-63` on `#e7825e3`).

5. **Pre-Packed Next Submissions & Zero-Benchmark Ladder Drop-In Dirs (Rule 3 — Ready Immediately When `job 9` Smoke Finishes; Full `A1`–`A12` Cross-Area Composability Synced with `@sr-62@f916177e0` + `@sr-63@069f389bf`)**:
   1. **Unified 3-Way 4-Shape 4-Arm ABBA `bench200`**: `/workspace/a11_unified_abc_all4.tar.gz` (`184 KiB`, `sha256 = 74d46c12fa2b24272431b837b6c62f25b93dc52f2b5f180115bd6e19e0144d54`).
   2. **Standalone `Part C v6` 4-Shape 4-Arm ABBA `bench200`**: `/workspace/a11_partc_200s_all4_v4.tar.gz` (`141 KiB`, `sha256 = 3208a8c7969ca8c885d0dd4df6d76ca39fdbf359e67df6fd2356cefa62b62c78`).
   3. **Cross-Area `Part C` (`A1`–`A12`) Composability Hardening (`sr64_startup_compile.py`)**:
      - `reassert_jit_env()` protects `/dev/shm` `TRITON_CACHE_DIR`/`TORCHINDUCTOR_CACHE_DIR`/`TMPDIR` from `A4`/`A5`/`A6`/`A12` modules that overwrite `not startswith("/tmp")` at `import` time.
      - Universal `import_gl_state_names` + `export_aux_selector_state`/`import_aux_selector_state` broadcasts `A1` (`_A1_FNS` closures `_dq_a1_cfg`/`_dq_a2_cfg`/`_dq_ws_cfg`, `_DKV64` submodule, and per-GPU remapped `_WS_PROBE` avoiding 7 follower subprocess probes), `A2` (`_A2_EXTRA_CANDS` `sr19`/`sr70` candidates), and `A3` (`sr20_full_attn_bwd._FWD_PLAN_CACHE` & `_BWD_PLAN_CACHE`).
      - `_hardlink_seed_tree` + `seed_back_to_harness_cache(extra_src_dirs=...)` rewrites `__grp__*.json` `child_paths` to `abs_target_root` after seeding payload files so `FileCacheManager.get_group` hits 100% warm in `nanotb.score` even after `train.py`'s `/dev/shm` `atexit` cleanup (excluding `.so` on `noexec` FUSE/GPFS, `_makedirs_chmod(..., 0o755)`), and `GpuStateSnapshot.restore` calls `mark_weights_dirty()` for `A6` (`sr41_mlp_packed`).
   4. **Zero-Benchmark Ladder Drop-In Dirs (`preflight.py` `7/7 PASS`)**:
      - Unified `Part A + Part B + Part C`: `sr-64/a11_unified_abc_prod/` (`max_steps=0`, `a11_bench_shapes=""`).
      - Standalone `Part C`: `sr-64/a11_partc_prod/` (`max_steps=0`, `ALL4_BENCH=0`).
