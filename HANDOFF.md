# HANDOFF (`sr-64`, Area A11 `Part C` — Startup Compile Cache, `_GL_STATE` Broadcast & Bit-Exact `data_prep.py`)

1. **Completed GPU Smoke (`job 1`, `ok == True`, `130M`, Rule 12 `gd_g1h128` base)**:
   - **Tarball**: `/workspace/a11_partc_smoke_130m.tar.gz` (`sha256 = 7f130d1b4c193d6ed8a752d791a7c9a8aa21001104730b47150ebf553128972e`).
   - **Outcome (`ok = True`, `roundtrip = True`, `offsets = True`, `causal = True`, `stateless = True`, `dev_access = []`)**:
     - `compile_s = 57.91 s` (`phase1_r0_s = 34.68 s`, `phase2_coll_s = 12.45 s`, `gl_broadcast_keys = 3`, `snapshot_on_gpu = True`), `startup_non_prep_s = 68.72 s` (vs ~95 s on stock `gd_g1`).
     - `prep_total_s = 91.08 s` at `frac_effective = 0.02` (`fit_tok_s = 14.27 s`, `slowest_source_s = 83.95 s` dominated by single-stream `c4/sessions.jsonl.gz` `5.6 GiB` gzip inflate at `355 MiB/s` `pyarrow.input_stream`).
     - `298` clocked steps (`60.16 s`), `step1_ms_max_rank = 254.19 ms` (`first step 0.25 s`), `median_step_ms_max_rank = 202.21 ms` (`p10 = 199.23 ms`, `p90 = 203.31 ms` — only `+1.10 ms` p90 tail over 278 steps with `StepTimingAndGcGuard`), `loss_step1 = 10.395490` (exact match to `v1_130m` `10.39549`), `SMOKE score = 17.5 s`, `peak_mem = 20.3 GiB`.

2. **Running GPU Job (`job 2`, 4-Shape Cold-Compile + 200-Step Timing & Parity Suite v1)**:
   - **Tarball**: `/workspace/a11_partc_200s_all4.tar.gz` (`133 KiB`, `sha256 = 143ce8933b927359e093d4822326654072780c1ed63e4386fb4730595fd6fbc2`).
   - **State**: `running` on 8xH100 (`sr64_a11_bench.py` uses `/tmp/sr64_bench_*` + `torch._dynamo.reset()` between `130m`, `300m`, `520m`, `1_2b`).

3. **Pre-Packed Next Tarball Ready on Disk (`Part C v2` + `/dev/shm` RAM Store)**:
   - **Tarball**: `/workspace/a11_partc_200s_all4_v2.tar.gz` (`129 KiB`, `sha256 = 398286bfb9428f79c52f09208aae008a14232adadcf5b2618ecf48ec919eea2f`, `{"seconds": 7200, "test_time_adaptation": false}`).
   - **Fixes & Upgrades vs `job 2`**:
     1. **Executable `/tmp` JIT isolation across all 8 ranks + `seed_back_to_harness_cache()`**: `setup_jit_env()` unconditionally places every rank's `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, and `TORCH_EXTENSIONS_DIR` on `/tmp/nanotb_jit_{uid}_p{pid}_r{local_rank}` (`0o755`), sets `cpp_cache_precompile_headers = False`, and seeds warm Triton cubins back to `_ORIG_TRITON_CACHE_DIR` on Rank 0 before `nanotb.score`.
     2. **Real `1.2B` ladder `qk_l2_clip = 16.0`**: aligns `SHAPE_PRESETS["1_2b"]["qk_l2_clip"]` to `16.0` (`#aad67c1`).
     3. **RAM-backed `/dev/shm` `nanotb_v2_store_*` in `data_prep.py`**: places temporary chunk/memmap store on `/dev/shm` (`~500-1008 GiB` tmpfs on 8xH100 nodes, with `atexit` + `finally` cleanup), eliminating ~59 GiB of GPFS `jobtmp` `scandir`/`rename`/write/mmap stalls.

4. **Next Step (While `job 2` Runs on 8xH100)**:
   - Push `Part C v2` + `HANDOFF.md` to `origin/sr-64/kernel-a11-startup-compile` and post `job 1` smoke report + `job 2` running status + `Part C v2` commit in `#e7825e3`.
   - Build, CPU-test, and pre-pack the **unified 3-way Area A11 (`Part A + Part B + Part C`)** 4-shape benchmark tarball (`/workspace/a11_unified_abc_all4.tar.gz`) so as soon as `job 2` finishes, if all 4 `Part C` shapes succeeded we immediately submit `a11_unified_abc_all4.tar.gz` as `job 3` (or `a11_partc_200s_all4_v2.tar.gz` if `job 2` hit any `1_2b` snag).
