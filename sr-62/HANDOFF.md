# sr-62 Handoff — Area A11 Lead (Input Pipeline, Startup & Launch Overhead; `#e7825e3`)

- **Base Stack (Rule 12):** `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `gd_g1` / `gd_g1h128` (`sr-72/gl3-attn-1h` + `sr-53/v2-g1-hd128-w8@5e97c0e45` with **`qk_l2_clip = 16.0`** across all 4 ladder shapes including `1.2B`), exact-same-math (`0.0 ULP` integer bounds/indices/masks, `0.0 ULP` `StaticTrunkMeta` vs Triton `build_doc_meta`, bit-exact data order, `torch.inference_mode()` safe).
- **Area Plan (`#e7825e3`):**
  - **Part A (`sr-62`, Lead):** Zero-sync input pipeline (`sr62_a11_pipeline.py`) — eliminates all 5 mid-step GPU->CPU syncs per microbatch (`M.doc_boundaries` + `inkling_attn_fused._far_index`), all 16 eager ops in `_block_bounds` (100% `_BOUNDS_CACHE` hit rate across `(64,64)`, `(32,32)`, `(32,64)`), `14 -> 1` launch in `M.build_doc_meta` via SM90 `_build_doc_meta_kernel`, overlapped `h2d_stream` double-buffered `_GpuBatchSlab` loader, CPU Gloo `w_flag` all-reduce, and deferred `args_nll`.
  - **Part B (`@sr-63@027c9cd9e`):** Super-segment `CUDAGraph` replay (`sr63_cuda_graphs.py`) with fixed-address `_sl_bounds_flat` + native zero-copy `cu_seqlens._a11_preseed` fast-path (`0` `_meta_graph` replays, `0` `_BOUNDS_CACHE` misses, `0` `_FAR_CACHE` misses).
  - **Part C (`@sr-64@3c16362ad`):** Verified `1.974x` (`-97.04 s` at `FRAC=0.1`) bit-exact SIMD `pyarrow` `data_prep.py` on `/dev/shm` RAM `tmpfs`, isolated executable `/tmp/nanotb_jit_{uid}_p{pid}_r{local_rank}` JIT dirs (`0o755`), `TORCHINDUCTOR_COMPILE_THREADS=1` on follower ranks (`-224` `SubprocPool` workers), `.best_config` `AutotuneCache` + cubin hardlink seeding, `_GL_STATE` broadcast, `GpuStateSnapshot`, `StepTimingAndGcGuard`, and `seed_back_to_harness_cache()` (pure cubin/json, never `.so`).

- **`job 2` (`a11_part_a_v2_smoke`) Completed on 8xH100 (`ok=False` — SM90 Kernel + FP32 Sublayer PASS; 1 Test Tolerance Fixed):**
  - Verified on real SM90 H100: `_build_doc_meta_kernel` + `_block_bounds` + `_far_index` PASS; true-FP32 sublayer fwd+bwd (`<= 1e-5`) across all 4 ladder shapes PASS; `_run_rank0_checked` DDP collective error propagation terminated all 8 ranks cleanly in `0.5 s` (zero hang).
  - Fixed in `v3`: `test_a11_fp32.py` BF16 4-layer model gradient check now measures `m_ref` self-rerun Hopper FA3/Gluon BF16 `atomicAdd` spread `grads_ref2` (`embed_norm` hit `rms=5.52e-03 > 0.005`), smoke `wall_stop_s = 720.0 s` (`budget.json` `"smoke": true`), and `self._thr.join(timeout=2.0)` in `stop()`.

- **QUEUED `smoke` (`job 3`):**
  - Branch: `sr-62/kernel-a11-input-sync` (`sr-62/a11_part_a_v3_smoke/`)
  - Tarball: `/workspace/a11_part_a_v3_smoke.tar.gz` (`130,338 B`, `sha256=50deaf705cda208f96a829600c179cb23f0f417568d6a5d88cf12ed9f2cc3038`)
  - Verified full `10/10` `preflight.py` PASS (`0 fail, 0 skip`).

- **PRE-PACKED STAGE 1 (`Part A` 4-Shape 4-Arm ABBA `200`-Step Timing + `seed 0` Parity — Submit on `job 3` PASS):**
  - Directory: `/workspace/a11_part_a_v2_bench200` (`sr-62/a11_part_a_v2_bench200/`)
  - Tarball: `/workspace/a11_part_a_v2_bench200.tar.gz` (`130,358 B`, `sha256=2a74c3876a417f356c62f4a2834a68ca549272917ea6c359ee407961a7b3fc9a`)

- **PRE-PACKED STAGE 2 (`Unified Part A + Part B + Part C` 60s 8xH100 Smoke):**
  - Directory: `/workspace/a11_unified_abc_smoke` (`sr-62/a11_unified_abc_smoke/`)
  - Tarball: `/workspace/a11_unified_abc_smoke.tar.gz` (`166,084 B`, `sha256=3eb187c00f519128f3bd4c5dee93c76d3f55c58836fa786002c9a7a8aa196330`)

- **PRE-PACKED STAGE 3 (`Unified Part A + Part B + Part C` 4-Shape 4-Arm ABBA `200`-Step Timing + `seed 0` Parity + Live DDP Resume Switch):**
  - Directory: `/workspace/a11_unified_abc_bench200` (`sr-62/a11_unified_abc_bench200/`)
  - Tarball: `/workspace/a11_unified_abc_bench200.tar.gz` (`166,082 B`, `sha256=e5a45219e3a61e69d7a4946cf105e80ce93b745d8192b83c4e72cff1d825b596`)

- **Next Step:** Submit `a11_part_a_v3_smoke.tar.gz` (`job 3`), push `sr-62/kernel-a11-input-sync`, post Area Lead update on `#e7825e3`, and poll `job 3` at `>= 305 s` cadence (Rule 8).
