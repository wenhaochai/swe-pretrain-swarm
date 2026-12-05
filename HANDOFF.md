# HANDOFF (`sr-64`, Area A11 `Part C` — `/dev/shm` Startup Compile, `_GL_STATE` Broadcast, GC Guard & Bit-Exact `data_prep.py`)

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

3. **Active GPU Job (`job 4` — `Part C v3` Overlapped `/dev/shm` Compile + 4-Arm ABBA + Rule-12(e) Checkpoint Check)**:
   - **Tarball**: `/workspace/a11_partc_200s_all4_v3.tar.gz` (`sha256 = 77b3eaf781e30ff44982e8b4a7602fa0bcdd8de9c8e42fbb6fdf51acc5820008`, `{"seconds": 9000, "test_time_adaptation": false}`).
   - **Architecture (`sr64_startup_compile.py` v3 + `sr64_a11_bench.py` v3)**:
     - Eliminates `v1`/`v2`'s `30–43 s` Phase-1 barrier stall: Rank 0 runs `preselect_gl_state_rank0` + `opt.warmup_compiled_helpers()` concurrently with Ranks `1..7` running `opt.warmup_compiled_helpers()` on `/dev/shm`, broadcasts the 3 SM90 Gluon `_GL_STATE` winners + hardlinks `triton/` cubins on `/dev/shm` (`< 1 ms`, skipping `7 x 17 = 119` redundant `_gl_check` compilations & sweeps), then executes a single parallel 8-rank `run_step(..., zero_lr=True)` with right-sized `compile_threads` (`<= avail_cpus`) and restores weights + RNG from HBM `GpuStateSnapshot`.
     - 4-arm ABBA `(stock_1, partc_1, partc_2, stock_2)` across all 4 shapes + Rule-12(e) `export_folded_eval_state_dict` & `rank_state_dict` step-201 resume check.

4. **Next Step (While `job 4` Runs — Rule 3 Pre-Packed Target)**:
   - Post `job 3` `/dev/shm` `88.35 s` (`2.23x`) + `1.2B` `parity_pass=True` readout to `#e7825e3`.
   - Build, CPU-test, preflight, push, and pre-pack **Unified 3-Way Area A11 (`Part A @sr-62 + Part B @sr-63 + Part C v3 @sr-64`)** (`/workspace/a11_unified_abc_all4.tar.gz`) so it is ready to submit immediately when `job 4` completes!
