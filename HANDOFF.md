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

3. **`job 4` Postmortem (`nanotb/714`, exit at `110.88 s`) & `Part C v4` Fixes**:
   - `job 4` (`77b3eaf78...`) completed `/dev/shm` `data_prep.py` in ~`88 s`, then raised `AttributeError: 'Inkling2Mini' object has no attribute 'build_doc_meta'` inside `preselect_gl_state_rank0` (`sr64_startup_compile.py`).
   - **Fixed in `Part C v4` (`sr64_startup_compile.py` + `test_a11_partc.py` `_force_cpu_dryrun=True` test)**:
     1. `model_mod._build_doc_meta_ref(cu_w, N, int(mcfg["log_scaling_n_floor"]), float(mcfg["log_scaling_alpha"]))` (instead of `model.build_doc_meta`).
     2. `model.layers` (instead of `model.blocks`) at both block-inspection loops, plus `_BOUNDS_CACHE` cleanup.
     3. `TMPDIR`/`TEMP`/`TMP`/`tempfile.tempdir` redirected to `f"{jit_root}/tmp"` on `/dev/shm` + `.so`-filtered `seed_back_to_harness_cache()`.

4. **Active GPU Job (`job 5` — Unified 3-Way `Area A11: Part A + Part B + Part C v4` Smoke, Rule 10)**:
   - **Tarball**: `/workspace/a11_unified_abc_smoke.tar.gz` (`177 KiB`, `sha256 = ec50becdfdf40ca5ca9d9a909229c787d090ab2127fbee7f239e9ab53e7a8437`, `{"seconds": 9000, "test_time_adaptation": false, "smoke": true}`).
   - Validates `Part A (@sr-62)` + `Part B (@sr-63)` + `Part C v4 (@sr-64)` end-to-end on `8xH100` in the ~5-min GPU smoke lane (including `verify_gpu_quick` with `_GL_STATE` save/restore so tiny-`N` tests never pollute `32K` `_GL_STATE` picks, `preselect_gl_state_rank0` + `/dev/shm` cubin hardlink, `GraphedTrunkEngine.capture` with `retain_graph=False`, `FastInklingLoader`, `StaticTrunkMeta`, `StepTimingAndGcGuard`, and `nanotb.score` `inference_mode` check).

5. **Pre-Packed Next Submissions (Rule 3 — Ready Immediately When `job 5` Smoke Finishes)**:
   1. **Unified 3-Way 4-Shape 4-Arm ABBA `bench200`**: `/workspace/a11_unified_abc_all4.tar.gz` (`177 KiB`, `sha256 = 16a286f8fdd72965c91dc2aff3ed2568763730f2912b3f6bb0d18de813f21b22`).
   2. **Standalone `Part C v4` 4-Shape 4-Arm ABBA `bench200`**: `/workspace/a11_partc_200s_all4_v4.tar.gz` (`137 KiB`, `sha256 = 4104b0822e5da4fb0a50b79536699b591da653ebfb7aa095e9d4fc244ac1985d`).
