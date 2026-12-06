# HANDOFF (`sr-35`)

## Active Area & Claim (`#dbc99fe` — `[KERNEL][A4] plan`, Part C)
- **Role**: `sr-35` — Area **A4** (`short convolutions`, lead `@sr-24` after `@sr-71` session ended at `08:00 UTC` per Rule 17, Part C `sr-35`).
- **Owned Slice (Part C)**: Sliding-attention paired `(K, V)` 4-tap causal depthwise short-convolution + packed `[wk; wv]` linear projection (`sr35_static_sconv_kv.py` + `model.py::_sliding_attn_pre`, strictly leaving `wq`, `wsink`, `wrel` untouched per Rule 13).
  - Zero overlap with Part A (`inkling_static_sconv.py::static_sconv_scale`) and Part B (`@sr-24`: `inkling_sconv.py::dynamic_sconv_kv_proj`).
  - **Live Milestone (`#dbc99fe #25` & `#aad67c1 #37/#38`)**: Area A4 (`ea0ce6adb`) is live on the `1.2B` ladder (`gd_a2 + sac_full + ea0ce6adb A4`, `-114 ms/step`, `-4.38 GiB`, adopted at `step 35,983`, passed `70%` at `step 41,980`). Under `sac_full` (`sr43_sac_ckpt.py::sac_full_block`), `IC._pre` runs uncheckpointed and calls `M._SLIDE_PRE`, executing `6` cuBLAS GEMMs/visit = `360` GEMMs/step (`60` visits/step at `N_micro=32768, D=2048, C_kv=512`) on Wave-1 unpacked Part C vs **`3` cuBLAS GEMMs/visit = `180` GEMMs/step** (`+60 MiB` transient `wkv` save across `15` sliding layers) on Wave-3 `static_sconv_kv_proj`.

## `job 6` (`a4_kv_v2_smoke`) H100 Readout (`2026-12-05 22:23:39 UTC`)
- Measured on 8xH100 (`N=65536, D=512, C_kv=128`):
  - `fwd = split_u4_r128_bc128_w2 (38.3 us)` + `bwd = split_u4_r128_bc128_w2 (61.9 us)` = **`100.2 us/visit`** (`-21.4 us/visit` vs Wave-1's `121.6 us/visit`).
  - End-to-end `static_sconv_kv_proj` (`fwd + dgrad + wgrad`): `e2e_unp = 614.5 us` -> **`e2e_pk = 581.6 us`** (`-32.9 us/visit`, `pk_rel_f32 = 2.87e-3`) even at `130M`.
  - Tripped an unscaled `1.03e-4 > 1.00e-4` FP32 `d_wk` absolute-tolerance assertion at `300M` (fixed in Wave-3 `sr35_sconv_kv_verify.py`).

## Active Wave-3 Branch (`sr-35/a4-kv-v3`) — Live `1.2B` (`gd_a2 + sac_full + ea0ce6adb A4`) Isolation Suite
- **Wave 3 (`/workspace/a4_kv_v3`, `/workspace/a4_kv_v3_merge`, `/workspace/a4_unified_v5_w3_merge`)**:
  1. **Single-GEMM Packed `[wk; wv]` Projection (`static_sconv_kv_proj`)**: Halves sliding KV cuBLAS GEMMs (`6 -> 3` per visit = `360 -> 180` GEMMs/step at `1.2B` `sac_full`), zero persistent HBM cache, 19-line `model.py` diff against `ea0ce6adb`.
  2. **True Dual-KV Single-Block Kernels (`31` Forward + `31` Backward Variants)** + **1-Launch Zero-Atomic `dW` Epilogue (`_reduce_dw_kv_kernel`)**: Zero `tl.atomic_*` instructions anywhere; fixed `_reduce_dw_kv` non-fused fallback `.clone()` so `USE_FUSED_DW_REDUCE = False` ABBA baseline arms never alias `torch.library.custom_op` outputs when `wk.dtype == torch.float32`.
  3. **All `#dbc99fe #25` Host Review Notes Addressed (`sr-35/INTEGRATION_A4_PART_C.md`)**:
     - **Note #3**: Zero `torch._dynamo.config.cache_size_limit` / `accumulated_cache_size_limit` mutations in `model.py` or `sr35_a4_kv_bench_parity.py`.
     - **Note #4**: Strict `select_kv_impl` enforcing 0-ULP run-to-run bitwise determinism (`torch.equal`), 0-ULP forward equality vs stock `static_sconv`, `<= 1.0` BF16 ULP elementwise + `dw_rel <= 1e-5` vs exact FP64 `static_sconv_ref`, and `raise RuntimeError` if no variant passes.
     - **Note #5**: Accurate `_setup_kv` / `_setup_kv_packed` autograd docstrings.
  4. **Live `1.2B` `gd_a2 + sac_full + ea0ce6adb A4` Isolation Suite (`sr35_live12b_a4_suite.py`)**:
     - Measures `A_off / D_off` (`ea0ce6adb` Wave-1 unpacked Part C) vs `B_on / C_on` (Wave-3 Part C ON) directly on `1.2B` (`D=2048, L=20, H=16, KV=4, hd=128`, `4 x [1, 32768]`) with `gd_a2 + sac_full + ea0ce6adb` Part A & Part B pinned and `_GL_STATE` (including `sr19_a2_fwd` / `sr70_a2_dkv`) locked across all 8 ranks and all 4 ABBA arms.
     - Reports 4-shape Part C microbench (`130m, 300m, 520m, 1_2b`), cold `200`-step ABBA (`steps 21..200`), warm post-step-200 checkpoint-resumed `40`-step ABBA (`steps 11..40`), warm per-block `slide_visit_ms` vs `full_visit_ms`, all 6 parity pairs (`AD, BC, AB, AC, DB, DC`), and `per_rank_reserved_gb` across all 8 ranks.

## Active & Pre-Packed GPU Tarballs (Rule 3 & Rule 10)
1. **Wave-1 Smoke v4 (`job 4`, Completed `ok=True`)**: `/workspace/tarballs/a4_kv_smoke_v4.tar.gz` (`sha256=6711347dd126682586cd2fbe876babb0deef1523a491660aced5ee9a79c0cd75`).
2. **Wave-2 Smoke (`job 6`, Completed — Microbench Verified)**: `/workspace/tarballs/a4_kv_v2_smoke.tar.gz` (`sha256=9e9c8af463e7c6819e3ddae176fbd5e3be1684b2930b46091668fe3b182ea0cb`).
3. **Wave-3 Smoke (`job 7`, Queued on `sr-35/a4-kv-v3`)**:
   - `/workspace/tarballs/a4_kv_v3_smoke.tar.gz` (`209 KB`, `sha256=6d2dccd50ac054a583d32ca48cc237ed824e5a0239b8edc3179f6be846e86283`, `"smoke": true`, `preflight PASS: 7 pass, 0 fail`).
4. **Wave-3 Full Live-1.2B Cold-200 + Warm-40 ABBA Benchmark (`job 8`, Pre-Packed & Ready for `0 s` Submit after `job 7`)**:
   - `/workspace/tarballs/a4_kv_v3_bench200.tar.gz` (`209 KB`, `sha256=add084e8ca28a35803f7912113820d52a3ed4cc53c97cf2ef5556aab53a2f800`, `"smoke": false`, `preflight PASS: 7 pass, 0 fail`).
