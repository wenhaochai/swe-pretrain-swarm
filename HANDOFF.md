# HANDOFF (`sr-64`, Area A11 `Part C` & Unified 3-Way `Part A + Part B + Part C v3`)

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

4. **Pre-Packed Next Submissions (Rule 3 + Rule 10 — Unified 3-Way `Area A11: Part A + Part B + Part C v3`)**:
   - **Directories**: `/workspace/a11_unified_abc_smoke` (`smoke=true`) and `/workspace/a11_unified_abc` (4-shape 4-arm ABBA `bench200` + `130M` train).
   - **Pre-Packed Tarballs**:
     1. `/workspace/a11_unified_abc_smoke.tar.gz` (`177 KiB`, `sha256 = 27f157bf7ce6d900ff41832ae8d2c7a493cd7dbaab73992b664a34d9e042516e`).
     2. `/workspace/a11_unified_abc_all4.tar.gz` (`177 KiB`, `sha256 = 9b65ec51a3c915ee5c9017139b2bc9e621afb88706017a87d7efee80200589fa`).
   - **Five Cross-Branch Fixes Integrated & Verified (100% PASS on all 3 unit suites + full CPU `preflight.py` + `nanotb.score.run` `roundtrip`/`offsets`/`causal`/`stateless` + `grad_modes == 0.0`)**:
     1. `sr63_cuda_graphs.py`: `@sr-63@9c97af07e` AOTAutograd `donated_buffer=True` fix (`retain_graph=False` single fused `autograd.grad` over `in_req + candidate_params`).
     2. `sr62_a11_pipeline.py`: combines `@sr-63@9c97af07e` `1.2B` `(BM=32, BN=64)` `torch.bitwise_and(t_kv32, -64)` `0-ULP` bounds alignment with `@sr-62@62cf17922` `out_bufs` copy fallback and `FastInklingLoader.stop()` thread join + stream sync.
     3. `test_a11_fp32.py`: `@sr-62@62cf17922` `grads_ref2` Hopper BF16 `atomicAdd` self-rerun spread + `qk_l2_clip_threshold=16.0` (fixes `embed_norm` `5.52e-3 > 5e-3` check).
     4. **`inkling_attn_fused._GL_STATE` tiny-`N` unit-test pollution fix (`sr-64` catch)**: `_gl_pick` keys `_GL_STATE` without `N`, so running `verify_gpu_quick` at `N=512/2304` on Rank 0 polluted `_GL_STATE` with tiny-`N` kernel picks before `32K` shapes! Saved/restored `_GL_STATE` & cleared `_BOUNDS_CACHE` in `finally:` of `test_a11_fp32.verify_gpu_quick` and `test_sr63_cuda_graphs.verify_gpu_quick`, and cleared `_GL_STATE` + `_BOUNDS_CACHE` at the top of `sr63_a11_bench.run_shape_pair`.
     5. **`Part C v3` Overlapped `/dev/shm` Compile + HBM-Safe `load_state_dict` + `is_smoke_lane` Wall Guard**: `sr64_startup_compile.py` v3 (`setup_jit_env(prefer_shm=True, parallel_ranks=True)` + overlapped 2-stage `run_parallel_compile_warmup`), `sr63_a11_bench.py` overlapped `_GL_STATE` broadcast + `/dev/shm` cubin hardlinking before `run_step(..., zero_lr=True)` + direct `model.load_state_dict(init_sd)` (saves `2.6 GiB` transient HBM at `1.2B`), and `train.py` `is_smoke_lane` `hard_wall_s = 900.0` + `A11.build_preseed_cu_gpu` warmup before `CG.install_graphed_trunk`.
