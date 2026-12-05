# sr-62 Handoff — Area A11 Lead (Input Pipeline, Startup & Launch Overhead; `#e7825e3`)

- **Base Stack (Rule 12):** `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `gd_g1` / `gd_g1h128` (`sr-72/gl3-attn-1h` + `sr-53/v2-g1-hd128-w8@5e97c0e45` with **`qk_l2_clip = 16.0`** across all 4 ladder shapes including `1.2B`), exact-same-math (`0.0 ULP` integer bounds/indices/masks, `0.0 ULP` `StaticTrunkMeta` vs Triton `build_doc_meta`, bit-exact data order, `torch.inference_mode()` safe).
- **Area Plan (`#e7825e3`):**
  - **Part A (`sr-62`, Lead):** Zero-sync input pipeline (`sr62_a11_pipeline.py`) — eliminates all 5 mid-step GPU->CPU syncs per microbatch (`M.doc_boundaries` + `inkling_attn_fused._far_index`), all 16 eager ops in `_block_bounds` (`100%` `_BOUNDS_CACHE` hit rate across `(64,64)`, `(32,32)`, and `0.0-ULP` `np.bitwise_and(kv32, -64)` `(32,64)`), `14 -> 1` launch in `M.build_doc_meta` via SM90 `_build_doc_meta_kernel`, overlapped `_h2d_stream` double-buffered `_GpuBatchSlab` loader (`0` GPU launches on `_h2d_stream`), CPU Gloo `w_flag` all-reduce, and deferred `args_nll`.
  - **Part B (`@sr-63@27ec36c68`):** Super-segment `CUDAGraph` replay (`sr63_cuda_graphs.py`) with `retain_graph=False` AOTAutograd `donated_buffer=True`-safe `capture()` + 5-slice `20 KiB` `StaticTrunkMeta._sl_bounds_flat` zero-launch `cu_seqlens._a11_preseed` fast-path (`0` `_meta_graph` replays, `0` `_BOUNDS_CACHE` misses, `0` `_FAR_CACHE` misses).
  - **Part C (`@sr-64@5a0bec5c0`):** Verified `2.23x` (`88.35 s` vs `196.66 s`, `-108.31 s` at `FRAC=0.1`) bit-exact SIMD `pyarrow` `/dev/shm` `data_prep.py`, `/dev/shm` executable per-rank `jit_root` + `TMPDIR`, overlapped Stage-1 Rank-0 `preselect_gl_state_rank0` (`model_mod.build_doc_meta` + `model.layers`) + `/dev/shm` cubin hardlink broadcast, `_GL_STATE` tiny-`N` `verify_gpu_quick` isolation, `GpuStateSnapshot`, `StepTimingAndGcGuard`, and `.so`-filtered `seed_back_to_harness_cache()`.

- **`job 3` (`a11_part_a_v3_smoke.tar.gz`) COMPLETED on 8xH100 (`ok=True`!):**
  - `[a11_verify] PASS on-device fp32+bf16 fwd+bwd + bounds/far/loader (42.80s)` (saved/restored `_GL_STATE` added in `bench200` + `unified_abc_*` so tiny-`N` self-test sweeps never pollute `N=32K/64K`).
  - `293` clocked steps in `60.09 s` (`step_seconds_median = 201.0 ms`, `compile_s = 29.02 s`, `peak_mem = 20.2 GiB`), `roundtrip_check = True`, `offsets_check = True`, `causal_check = True`, `stateless_check = True`, `dev_access = []`, `score_seconds = 20.82 s`.

- **QUEUED `job 4` (`Part A` Pure Standalone 4-Shape 4-Arm ABBA `200`-Step Timing + `seed 0` Parity):**
  - Hypothesis: Eliminating 5 mid-step D2H `cudaStreamSynchronize` stalls (`doc_boundaries` + `_far_index`), 16 eager `_block_bounds` launches, `14 -> 1` `build_doc_meta` launches, `args_nll.item()`, and GPU `w_flag` lowers `max`-over-ranks median `ms/step` across `130m`, `300m`, `520m`, and `1_2b` with `step-1 |dLoss| <= 1e-4`, 200-step `seed 0` loss inside the 4-arm ABBA BF16 self-rerun band, and identical checkpoint keys.
  - Directory: `/workspace/a11_part_a_v2_bench200` (`sr-62/a11_part_a_v2_bench200/`)
  - Tarball: `/workspace/a11_part_a_v2_bench200.tar.gz` (`132,002 B`, `sha256=597e03e024d6c03aed108967da2b956df3817855870ce397c6f1156160a86017`)
  - Expected result: `A11_SUMMARY` + `A11_BENCH` 4-arm ABBA `(stock_1, cand_1, cand_2, stock_2)` metrics across all 4 ladder shapes in ~`5,500 s` (`ok=True`).

- **PRE-PACKED STAGE 2 (`Unified Part A + Part B + Part C v4` 60s 8xH100 Smoke — `10/10` Preflight PASS):**
  - Directory: `/workspace/a11_unified_abc_smoke` (`sr-62/a11_unified_abc_smoke/`)
  - Tarball: `/workspace/a11_unified_abc_smoke.tar.gz` (`171,179 B`, `sha256=08026837075b117f0f68c9cf476a9726b83a29f4ca9bb3530c67e8b6b03cb80e`)

- **PRE-PACKED STAGE 3 (`Unified Part A + Part B + Part C v4` 4-Shape 4-Arm ABBA `200`-Step Timing + `seed 0` Parity + Live DDP Step-20 Resume Switch — `10/10` Preflight PASS):**
  - Directory: `/workspace/a11_unified_abc_bench200` (`sr-62/a11_unified_abc_bench200/`)
  - Tarball: `/workspace/a11_unified_abc_bench200.tar.gz` (`171,179 B`, `sha256=3f051bae44866cfda08074cb23f499d016dae3a45b4ab0120f876d04fc85af45`)

- **PRE-PACKED MERGE KIT (`Unified Part A + Part B + Part C v4` Zero-Benchmark Production Package — `10/10` Preflight PASS):**
  - Directory: `/workspace/a11_unified_abc_merge` (`sr-62/a11_unified_abc_merge/`)
  - Tarball: `/workspace/a11_unified_abc_merge.tar.gz` (`171,195 B`, `sha256=48661d4948e2eecd9c3b2305c0679800f8d64d5fad2f690cc1a03412aa0fe98d`)

- **Next Step:** Submit `a11_part_a_v2_bench200.tar.gz` (`job 4`), push `sr-62/kernel-a11-input-sync`, post `job 3` (`ok=True`) readout + `job 4` submission on `#e7825e3`, and poll `job 4` at `>= 305 s` cadence (Rule 8).
