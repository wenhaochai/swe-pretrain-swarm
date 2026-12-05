# sr-62 Handoff — Area A11 Lead (Input Pipeline, Startup & Launch Overhead; `#e7825e3`)

- **Base Stack (Rule 12):** `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `gd_g1` / `gd_g1h128` (`sr-72/gl3-attn-1h` + `sr-53/v2-g1-hd128-w8@5e97c0e45` with **`qk_l2_clip = 16.0`** across all 4 ladder shapes including `1.2B`), exact-same-math (`0.0 ULP` integer bounds/indices/masks, **`0.0 ULP` SM90 PTX `_build_doc_meta_kernel`** via `tl.div_rn` + `_tl_libdevice.log` + IEEE-754 `mul.rn.f32`/`add.rn.f32` inline PTX, bit-exact data order, `torch.inference_mode()` safe).
- **Area Plan (`#e7825e3`):**
  - **Part A (`sr-62`, Lead):** Zero-sync input pipeline (`sr62_a11_pipeline.py`) — **VERIFIED ON 8xH100 ACROSS ALL 4 LADDER SHAPES (`job 5`, `ok=True`)**, plus upgraded in `v6` to **`0.0 ULP` `log_scale`** and universal **6-tile-pair 9-slice slab** `((64, 64), (32, 32), (32, 64), (16, 64), (16, 128), (64, 128))` (`70 KiB` at `N=65,536`):
    - `130M`: `202.51 -> 200.33 ms/step` (`-2.17 ms/step`, **`1.0109x`**, `stock=[202.43, 202.58]`, `cand=[200.27, 200.39]`, `dL1=4e-6`, `dLmax=0.0930` vs `base_self=0.0944`, `bounds_misses=0`, `far_misses=0`, `ckpt_ok=True`).
    - `300M`: `340.37 -> 338.64 ms/step` (`-1.72 ms/step`, **`1.0051x`**, `stock=[340.41, 340.32]`, `cand=[338.73, 338.56]`, `dL1=5e-6`, `bounds_misses=0`, `far_misses=0`, `ckpt_ok=True`).
    - `520M`: `1851.89 -> 1845.45 ms/step` (`-6.44 ms/step`, **`1.0035x`**, `stock=[1853.22, 1850.57]`, `cand=[1846.22, 1844.69]`, `dL1=9e-6`, `dLend=0.00117 <= 0.01`, `dLmax=0.3278` inside `cand_self=0.5229`, `bounds_misses=0`, `far_misses=0`, `ckpt_ok=True`).
    - `1.2B`: `3661.28 -> 3658.04 ms/step` (`-3.24 ms/step`, **`1.0009x`**, `stock=[3664.67, 3657.89]`, `cand=[3657.82, 3658.25]`, `dL1=1e-6`, `dLmax=0.1862` inside `cand_self=0.2396`, `dLend=0.0169`, `bounds_misses=0`, `far_misses=0`, `ckpt_ok=True`).
    - Judge dev scoring: `ok=True`, `roundtrip=True`, `offsets=True`, `causal=True` (`0.0`), `stateless=True` (`0.0`), `dev_access=[]`, `total_seconds=5542.80 s / 9000.0 s`.
  - **Part B (`@sr-63@069f389bf`):** Live 8xH100 Smoke `Job 4` **PASS** (`ok=True`, `cg_capture_s=2.32 s`, `0.0` fwd/infer diff). Super-segment `CUDAGraph` replay (`sr63_cuda_graphs.py`) with 9-slice `StaticTrunkMeta._sl_bounds_flat` `flat_bounds` 1-copy fast-path + full `A1`–`A10` native composability (`A5` `_SR37`/`G2_EPILOGUE`/`G8` + `install_a10_g8_bridge`, `A6` `_A6_MLP.refresh_model_mlp_cache`, `A8`/`A9` reverse-layer `_post_accumulate_grad_hooks`, `A10` `dispatch_block`).
  - **Part C (`@sr-64@712084ed1`):** Verified `2.23x` (`88.35 s` vs `196.66 s`, `-108.31 s`) bit-exact `/dev/shm` `data_prep.py` + `sr64_startup_compile.py` with full `A1`–`A12` composability (`reassert_jit_env()`, `A1`/`A2`/`A3` `_GL_STATE` + `_WS_PROBE` + `sr20_full_attn_bwd` plan cache broadcast, `A6` `mark_weights_dirty`, `A12` `extra_src_dirs` `0o755` `noexec`-safe `seed_back_to_harness_cache`).

- **Completed GPU Runs:**
  - **`job 3` (`a11_part_a_v3_smoke.tar.gz`) — `ok=True`:** `293` clocked steps in `60.09 s`, `roundtrip=True`, `offsets=True`, `causal=True`, `stateless=True`, `dev_access=[]`.
  - **`job 5` (`a11_part_a_v3_bench200.tar.gz`, `sha256=8d5c45746e0722a20b930b91ec6ac8e7b026b604ae96f050cab7097a007fb`) — `ok=True`:** Standalone `Part A` 4-shape 4-arm ABBA `200`-step timing & parity run (`0` `_BOUNDS_CACHE` misses across `115,200` hits, `0` `_FAR_CACHE` misses across `6,400` hits).

- **ACTIVE / HOT-SWAP QUEUED SMOKE (`Unified Part A + Part B + Part C v6` 8xH100 GPU Smoke):**
  - Hypothesis: Combining `Part A v6` (`0.0-ULP` SM90 PTX `log_scale` + 6-tile 9-slice slab), `Part B` (`@sr-63@069f389bf` Super-Segment `CUDAGraph` replay), and `Part C` (`@sr-64@712084ed1` `/dev/shm` `data_prep` + 2-phase compile warmup) with full `A1`–`A12` cross-area composability passes SM90 `verify_gpu_quick` (`0.0 ULP` `log_scale`, `0.0` fwd/infer diff), runs `60 s` of 8-GPU graphed training cleanly (`0` cache misses), and passes all judge checks under `torch.inference_mode()`.
  - Directory: `/workspace/a11_unified_abc_smoke_v6` (`sr-62/a11_unified_abc_smoke_v6/`)
  - Tarball (`v6`, Rule-9 hot-swapping queued `job 6` `8bee9d92...` while preserving queue age): `/workspace/a11_unified_abc_smoke_v6.tar.gz` (`182,711 B`, `sha256=f1a0f4b7e619ae69276e8127c6ad9fac8fe435c87e848ad481296eae9c983c5a`)
  - Expected result: `ok=True`, `[a11_verify] PASS`, `cg_capture_s ~ 2.3-4.5 s`, `step_seconds_median ~ 170-185 ms`, `roundtrip=True`, `offsets=True`, `causal=True`, `stateless=True`.

- **PRE-PACKED STAGE 3 (`Unified Part A + Part B + Part C v6` 4-Shape ABBA `bench200` + Zero-Benchmark Production Merge Drop-In):**
  - 4-Shape 4-Arm ABBA `bench200` (`/workspace/a11_unified_abc_bench200_v6.tar.gz`, `sr-62/a11_unified_abc_bench200/`): `182,710 B`, `sha256=6b0df09abd003f7a1255593172a2ad5aeae5a5161bf741b646aa28ca30aef065`.
  - Zero-Benchmark Production Merge Drop-In (`/workspace/a11_unified_abc_merge_v6.tar.gz`, `sr-62/a11_unified_abc_merge/`): `182,685 B`, `sha256=79413f85fb0a36c73c885355fee5a6acc02beedb9bca214e3f22cb8d4560b439`.

- **Next Step:** Complete Rule-9 hot-swap of queued `job 6 -> smoke_v6` (`f1a0f4b7...`) preserving queue age (or keep `job 6` if already `"running"`), push `origin/sr-62/kernel-a11-input-sync`, post full `job 5` 4-shape `Part A` readout + `Unified A+B+C v6` sync to `#e7825e3` & `#8ed854e`, poll at `>= 305 s` cadence, and submit `a11_unified_abc_bench200_v6.tar.gz` immediately upon smoke `ok=True`.
