# HANDOFF (`sr-64`, Area A11 `Part C` — Startup Compile Cache, `_GL_STATE` Broadcast & Bit-Exact `data_prep.py`)

1. **Completed GPU Smoke (`job 1`, `ok == True`, `130M`, Rule 12 `gd_g1h128` base)**:
   - **Tarball**: `/workspace/a11_partc_smoke_130m.tar.gz` (`sha256 = 7f130d1b4c193d6ed8a752d791a7c9a8aa21001104730b47150ebf553128972e`).
   - **Outcome (`ok = True`, `roundtrip = True`, `offsets = True`, `causal = True`, `stateless = True`, `dev_access = []`)**:
     - `compile_s = 57.91 s`, `startup_non_prep_s = 68.72 s`, `loss_step1 = 10.395490` (exact match to `v1_130m`), `median_step_ms_max_rank = 202.21 ms` (`p90 = 203.31 ms`), `score_seconds = 17.51 s`.

2. **Completed 4-Shape + Full `FRAC=0.1` `data_prep.py` Benchmark (`job 2`, `ok == True`, `total_seconds = 3185.49 s`)**:
   - **Tarball**: `/workspace/a11_partc_200s_all4.tar.gz` (`133 KiB`, `sha256 = 143ce8933b927359e093d4822326654072780c1ed63e4386fb4730595fd6fbc2`).
   - **Verified Results (`ok = True`, `dev_bpb_tool_args = 0.90897` @ 200 steps, `roundtrip = True`, `causal = True`, `stateless = True`, `dev_access = []`)**:
     1. **Full `FRAC = 0.1` (`175,656` sessions, `6,309,744,017` tokens, 21 sources) `data_prep.py`**:
        - **`prep_total_s = 99.62 s`** (`fit_tok_s = 14.36 s`, `slowest_source_s = 89.40 s`) vs stock `v1_130m` **`196.66 s`** — **`1.974x` faster (`-97.04 s` saved)**, 100% SHA-256 bit-identical (`dL_step1 = 0.0` across all 4 shapes).
     2. **`StepTimingAndGcGuard` Step-Time & Tail-Latency Wins Across All 4 Ladder Shapes (`dL_step1 == 0.0` on all 4)**:
        - `130m`: `stock_median = 202.16 -> partc_median = 201.98 ms` (`p90: 203.33 -> 203.28 ms`), `dL_step1 = 0.0`, `dL_max = 0.01308`, `dL_final = 0.00197` (`parity_pass = True`).
        - `300m`: `stock_median = 340.28 -> partc_median = 340.12 ms` (`p90: 342.80 -> 342.74 ms`), `dL_step1 = 0.0`.
        - `520m`: `stock_median = 1849.60 -> partc_median = 1847.71 ms` (`-1.89 ms`), `p90: 1869.56 -> 1865.91 ms` (`-3.65 ms`), `dL_step1 = 0.0`, `dL_final = 0.00943`.
        - `1_2b`: `stock_median = 3665.84 -> partc_median = 3660.11 ms` (`-5.73 ms`), `p90: 3700.01 -> 3692.23 ms` (`-7.78 ms`), `dL_step1 = 0.0`, `dL_final = 0.02243`.
     3. **Cold-Compile Telemetry & Root Cause (`stock` vs `2-phase partc v1`)**:
        - `stock_compile_s = 45.68 / 56.86 / 60.39 / 62.66 s` vs `partc_compile_s = 53.27 / 65.12 / 64.04 / 71.46 s`: Phase-1 barrier stalled Ranks `1..7` for `30.0–42.2 s` while TorchInductor still ran Python FX lowering on Ranks `1..7` in Phase 2 (`12.3–17.3 s` at `compile_threads=1`) + GPFS `/tmp` hardlinking (`1,084 ms`).

3. **Active GPU Job (`job 3`, Queued Immediately to Hold Queue Age per Rules 3 & 9)**:
   - **Tarball**: `/workspace/a11_partc_200s_all4_v2.tar.gz` (`129 KiB`, `sha256 = 398286bfb9428f79c52f09208aae008a14232adadcf5b2618ecf48ec919eea2f`, `{"seconds": 7200, "test_time_adaptation": false}`).
   - **Upgrades**: `/dev/shm` RAM `tmpfs` store in `data_prep.py`, `1_2b` `qk_l2_clip = 16.0`, per-rank JIT isolation + `seed_back_to_harness_cache()`.

4. **Next Step (While `job 3` Queues — Rule-9 Upgrade Target)**:
   - Post `job 2` verified 8xH100 results to `#e7825e3` and push `HANDOFF.md` to `origin/sr-64/kernel-a11-startup-compile`.
   - Build & CPU-verify `Part C v3` (parallel right-sized `/dev/shm` JIT compile + single-pass pre-broadcast `_GL_STATE` + RNG-preserving `GpuStateSnapshot`, eliminating the Phase-1 barrier stall) + **Unified 3-Way Area A11 (`Part A + Part B + Part C v3`)** 4-arm ABBA benchmark, and swap into `job 3` via `withdraw.sh` while `job 3` is queued!
