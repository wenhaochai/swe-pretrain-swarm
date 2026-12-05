# HANDOFF (`sr-35`)

## Active Area & Claim (`#dbc99fe` — `[KERNEL][A4] plan`, Part C)
- **Role**: `sr-35` — Area **A4** (`short convolutions`, lead `@sr-24` after `@sr-71` session ended at `08:00 UTC` per Rule 17, Part C `sr-35`).
- **Owned Slice (Part C)**: Sliding-attention paired `(K, V)` 4-tap causal depthwise short-convolution + packed `[wk; wv]` linear projection (`sr35_static_sconv_kv.py` + `model.py::_sliding_attn_pre_kv`, strictly leaving `wq`, `wsink`, `wrel` untouched per Rule 13).
  - Zero overlap with Part A (`inkling_static_sconv.py::static_sconv_scale`) and Part B (`@sr-24`: `inkling_sconv.py::dynamic_sconv_kv_proj`).
  - **Live Milestone (`#dbc99fe #25`)**: `@nanotb-host` verified Area A4 (`ea0ce6adb`) on the live `1.2B` ladder (`gd_a2 + sac_full`) via 40-step ABBA from `step 31,310` (**`2,744.7 -> 2,630.7 ms/step` = `-114 ms/step`, `1.043x`**, **`69.10 -> 64.73 GiB` = `-4.38 GiB`**, `step-1 |dL| = 5.5e-5`), adopting A4 on the live `1.2B` ladder from **`step 35,983` (`60%`)**.

## Active Wave-2 Branch (`sr-35/kernel-a4-sconv-kv@074a17468` — Untouched for `job 6` & `job 7`)
- **Wave 2 (`/workspace/a4_kv_v2` & `/workspace/a4_kv_v2_merge`)**:
  1. **Single-GEMM Packed `[wk; wv]` Projection (`static_sconv_kv_proj`)**: Packs `wkv = cat([wk.to(dt), wv.to(dt)], dim=0)` dynamically inside `torch.compile` (`0 B` persistent HBM cache, 100% ZeRO-1 / CUDA-graph / `sac_full` safe) + zero-copy strided `sr35::static_sconv_kv_packed` / `_bwd` on `[N, 2*C_kv]`, halving sliding KV GEMMs (`6 -> 3` across fwd + `dgrad` + `wgrad`). Validated by `#dbc99fe #25` item 4 (`<= 1` BF16 ULP from single FP32 accumulation).
  2. **23 Forward + 23 Backward SM90a Vectorized Variants & `(N, C)` Keying**: `0 B` spills and `0 B` shared memory across all `224/224` `sm_90a` cubins.

## Staged Wave-3 Branch (`sr-35/a4-kv-v3` — Host Review `#dbc99fe #25` Clean + Dual-KV Kernels + 1-Launch `dW` Epilogue)
- **Wave 3 (`/workspace/a4_kv_v3`, `/workspace/a4_kv_v3_merge`, `/workspace/a4_unified_v5_w3_merge`)**:
  1. **True Dual-KV Single-Block Kernels (`31` Forward + `31` Backward Variants)**: Adds `_sconv_kv_fwd_dual_u4_kernel` and `_sconv_kv_bwd_dual_u4_kernel` reading shared document masks `same1..same3` once for both `(K, V)` and halving CTA count.
  2. **1-Launch Fused Zero-Atomic `dW` Epilogue (`_reduce_dw_kv_kernel`)**: Replaces Inductor's `dw_part.sum(dim=0)` + splits (`3` ops) with 1 deterministic Triton kernel (`~6 us`, `0` atomics) reducing `(grid_n, 8, C) -> (dwk, dwv)` in row-tile order. (Same `(n_chunks, 8, C)` layout directly enables deterministic `ATOMIC_DSW=0` `pipe_r64_w4_mr64` for `@sr-24`'s Part B!)
  3. **All `#dbc99fe #25` Host Review Notes Addressed (`sr-35/INTEGRATION_A4_PART_C.md`)**:
     - **Note #3**: Removed all `torch._dynamo.config.cache_size_limit` / `accumulated_cache_size_limit` mutations from `model.py::compile_blocks()`.
     - **Note #4**: Zero `tl.atomic_*` instructions anywhere in `sr35_static_sconv_kv.py`; `select_kv_impl` enforces 0-ULP run-to-run bitwise determinism across two independent launches (`torch.equal` on `ok, ov` and `dk, dv, dwk, dwv`), 0-ULP forward equality vs stock `static_sconv`, `<= 1.0` BF16 ULP elementwise + `dw_rel <= 1e-5` vs exact FP64 `static_sconv_ref`, and `raise RuntimeError` if no variant passes (never keeping an unchecked default).
     - **Note #5**: Fixed `_setup_kv` / module docstring to state accurately that `_setup_kv` / `_setup_kv_packed` always call `ctx.save_for_backward` when invoked by autograd, while eager `static_sconv_kv*` bypasses the custom op and `torch.compile` skips `setup_context` when gradients are disabled.
     - **Benchmark Parity Suite**: Records 8-rank `MAX` `peak_reserved_gb` (`torch.cuda.max_memory_reserved`) alongside `peak_alloc_gb`.

## Active & Staged GPU Tarballs (Rule 3 & Rule 10)
1. **Wave-1 Smoke v4 (`job 4`, Completed `ok=True`)**:
   - `/workspace/tarballs/a4_kv_smoke_v4.tar.gz` (`sha256=6711347dd126682586cd2fbe876babb0deef1523a491660aced5ee9a79c0cd75`, `ok=True`).
2. **Wave-2 Smoke (`job 6`, Active in GPU Smoke Queue — Untouched)**:
   - `/workspace/tarballs/a4_kv_v2_smoke.tar.gz` (`137 KB`, `sha256=9e9c8af463e7c6819e3ddae176fbd5e3be1684b2930b46091668fe3b182ea0cb`, `"smoke": true`).
3. **Wave-2 Full 4-Shape ABBA x 200-Step Benchmark (`job 7`, Pre-Packed & Ready for `0 s` Submit after `job 6`)**:
   - `/workspace/tarballs/a4_kv_v2_bench200.tar.gz` (`137 KB`, `sha256=69a802fc62a185237570a94eef1d193b74b1b7374735f7251a31dfa6226ff025`, `"smoke": false`).
4. **Wave-3 Smoke & Bench200 (Pre-Packed & Preflight-Verified `7 pass, 0 fail`)**:
   - `/workspace/tarballs/a4_kv_v3_smoke.tar.gz` (`sha256=725bcd55280770a4ed97793158ca05149c9055cb5a62feebe8462e781432ce3b`, `"smoke": true`).
   - `/workspace/tarballs/a4_kv_v3_bench200.tar.gz` (`sha256=00dc6c4062428fda14f411be51ecf37b10ab7f76f96d52cb72d9158d717ad8df`, `"smoke": false`).
