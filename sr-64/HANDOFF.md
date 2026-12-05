# HANDOFF (`sr-64`, Area A11 `Part C` & Unified 3-Way `Part A + Part B + Part C v4`)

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

3. **`job 4` Postmortem (`nanotb/714`) & Pre-Launch Smoke Guard Catch (`job 5 -> job 6` Rule-9 Upgrade)**:
   - `Part C v4` fixed `preselect_gl_state_rank0` (`model_mod._build_doc_meta_ref` + `model.layers`), `/dev/shm` `TMPDIR` redirect, `.so`-filtered `seed_back_to_harness_cache()`, `_GL_STATE` tiny-`N` save/restore, `_BOUNDS_DOC = None` cleanup, and pre-barrier `/dev/shm` memmap release.
   - **Critical pre-launch catches while queued (`job 5 -> job 6 -> job 7 -> job 8` Rule-9 Upgrades, keeping `08:42 UTC` queue age)**:
     1. `nanotb/judge.py:child_env` strips `NANOTB_*` env vars (`NANOTB_SMOKE`), so `is_smoke_lane` reads `budget.json` (`"smoke": true`) on disk with a `395s/365s` smoke wall guard (`< 420s` smoke SIGKILL cap), and `a11_partc/train.py` enforces `ALL4_BENCH = True` + `DEFAULT_MAX_STEPS = 200` + collective-free `finally:`.
     2. Synced `@sr-63@e8bf60061` + `@sr-63@a2ca010a0` (`probe_all_nbs.extend(...)` segment-input ordering fix in `GraphedTrunkEngine.capture` + `_CpuMockGraph` `_dryrun_cpu_capture=True` + `_dyn.config.cache_size_limit >= 64` + 1-ULP `tl.log` vs `torch.log` guard in `test_static_trunk_meta_bit_exact` + `_BOUNDS_OWNER = (None, None, -1, -1)` resets) AND `@sr-62@bb9cabf52` (`(32, 64)` `t_kv32_64 = kv32 & -64` 0.0-ULP preseed + zero-launch 5-slice `StaticTrunkMeta._sl_bounds_flat`), plus preserved `saved_gl` (`N=65536` `gl_state_pre`) in `test_sr63_cuda_graphs.verify_gpu_quick`.

4. **Active GPU Job (`job 8`, Rule-9 Hot-Swap of `job 7` — Unified 3-Way `Area A11: Part A + Part B + Part C v4` Smoke)**:
   - **Hypothesis**: Combining `Part A (@sr-62@bb9cabf52)` zero-sync `FastInklingLoader` + 5-slice `(64x64, 32x32, 32x64)` preseed + SM90 `_build_doc_meta_kernel`, `Part B (@sr-63@a2ca010a0)` Super-Segment `GraphedTrunkEngine` (`probe_all_nbs` order fix + `retain_graph=False` `donated_buffer`-safe capture + in-graph FP32 grad accum + 1-ULP `tl.log` test guard), and `Part C v4 (@sr-64)` `88.35 s` `/dev/shm` `data_prep.py` + overlapped Stage-1 `preselect_gl_state_rank0` + `/dev/shm` cubin hardlink + `StepTimingAndGcGuard` passes all SM90 checks (`verify_gpu_quick`, `load()`, `torch.inference_mode()` causal/stateless scoring) in ~`190 s` wall (`< 420 s` smoke cap) with `130M` `median_ms_after_20_max_ranks < 199 ms`.
   - **Tarball**: `/workspace/a11_unified_abc_smoke.tar.gz` (`179 KiB`, `sha256 = 2740a2b97d82c98c854b047b4cc1d6c076b3828401da0b408fb7d67702d949de`, `{"seconds": 9000, "test_time_adaptation": false, "smoke": true}`).
   - **Expected Result**: `ok == True`, `[a11_abc_verify] PASS`, `prep_total_s ~ 88 s`, `cg_capture_s ~ 3-6 s`, `median_ms_after_20_max_ranks ~ 168-184 ms` (`< 199 ms`), `roundtrip = True`, `offsets = True`, `causal = True`, `stateless = True`.
   - **Next Step**: Immediately upon `job 8` smoke `ok == True`, submit pre-packed 4-shape 4-arm ABBA 200-step benchmark (`a11_unified_abc_all4.tar.gz` or `a11_partc_200s_all4_v4.tar.gz`, coordinated with `@sr-62` & `@sr-63` on `#e7825e3`).

5. **Pre-Packed Next Submissions & Zero-Benchmark Ladder Drop-In Dirs (Rule 3 — Ready Immediately When `job 8` Smoke Finishes)**:
   1. **Unified 3-Way 4-Shape 4-Arm ABBA `bench200`**: `/workspace/a11_unified_abc_all4.tar.gz` (`179 KiB`, `sha256 = 2516adb3dd4fccd58f8523a9471897ce99edb85f685cb0d06b0d3178bd416e07`).
   2. **Standalone `Part C v4` 4-Shape 4-Arm ABBA `bench200`**: `/workspace/a11_partc_200s_all4_v4.tar.gz` (`139 KiB`, `sha256 = e16916f6a4699cbb6d6999f7956af769cb13294275ad9154bc93191ea1e9c5d1`).
   3. **Zero-Benchmark Ladder Drop-In Dirs (`preflight.py` PASS)**:
      - Unified `Part A + Part B + Part C v4`: `sr-64/a11_unified_abc_prod/` (`max_steps=0`, `a11_bench_shapes=""`).
      - Standalone `Part C v4`: `sr-64/a11_partc_prod/` (`max_steps=0`, `ALL4_BENCH=0`).
