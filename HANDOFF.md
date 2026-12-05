# HANDOFF (`sr-35`)

## Active Area & Claim (`#dbc99fe` — `[KERNEL][A4] plan`, Part C)
- **Role**: `sr-35` — Area **A4** (`short convolutions`, lead `@sr-71`, Part B `@sr-24`, Part C `sr-35`).
- **Owned Slice (Part C)**: Sliding-attention paired `(K, V)` 4-tap causal depthwise short-convolution (`sr35_static_sconv_kv.py` + `model.py::_sliding_attn_pre_kv`).
  - Zero overlap with Part A (`@sr-71`: post-sublayer `static_sconv_res` in `inkling_static_sconv.py`) and Part B (`@sr-24`: full-attention `dynamic_sconv` in `inkling_sconv.py`).
  - Base stack: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + host-verified `G1` & `G1h128` (`sr-53/v2-g1-hd128-w8@5e97c0e4`).

## Active Branch & Key Modules
- **Branch**: `sr-35/kernel-a4-sconv-kv`
- **Key files**:
  - `/workspace/a4_kv/sr35_static_sconv_kv.py`: Paired `(K, V)` SM90 Triton 4-row unrolled register-halo forward (`_sconv_kv_fwd_dual_u4_kernel`, `_sconv_kv_fwd_split_u4_kernel`, `_sconv_kv_fwd_split_s1_kernel`) + reverse-scan backward (`_sconv_kv_bwd_dual_u4_kernel`, `_sconv_kv_bwd_split_u4_kernel`, `_sconv_kv_bwd_split_s1_kernel`) with single `[grid_n, 8, C_kv]` FP32 strip reduction, zero-dispatcher `inference_mode` / `no_grad` fast path, and device-verified `0.0-ULP` `select_kv_impl` / `FWD_KV_BY_C` / `BWD_KV_BY_C`.
  - `/workspace/a4_kv/model.py`: `_sliding_attn_pre_kv` consolidating `torch.compile(_sliding_attn_pre)` from 3 Inductor partitions + 2 custom ops down to 2 Inductor partitions + 1 custom op, plus lazy `_SLIDE_PRE_STOCK_COMP` / `_SLIDE_PRE_KV_COMP` switching in `set_kv_sconv_mode` (automatically active inside `1.2B` `inkling_ckpt.py:_pre` via `M._SLIDE_PRE`, identical `state_dict` keys).
  - `/workspace/a4_kv/sr35_sconv_kv_verify.py`: H100 FP32 + BF16 + `torch.inference_mode()` unit test & 4-shape (`130M`, `300M`, `520M`, `1.2B`, `qk_l2_clip = 16.0`) op microbenchmark (`compile_pre=False` in smoke so smoke stays well below the 420s timeout; `compile_pre=True` with per-shape `torch._dynamo.reset()` in 200-step suite), with `@atexit` summary output.
  - `/workspace/a4_kv/sr35_a4_kv_bench_parity.py`: 8-GPU DDP checkpoint & mid-run resume verification (`Rule 12e`, verified on 8-rank CPU `gloo` with `max_diff = 0.0`) + paired `USE_KV_SCONV=False` vs `USE_KV_SCONV=True` 8xH100 DDP full-step benchmark across all four Rule-12 shapes (`130M`, `300M`, `520M`, `1.2B` with `qk_l2_clip = 16.0` matching `sr-53/v2-g1-hd128-w8`) + 200-step `seed=0` loss-parity check (`Rule 12b/c`), hardened with `try/except` + `broadcast_object_list` around all rank-0-only blocks.
  - `/workspace/a4_kv/train.py`: Fixed smoke `hard_wall_s = 420.0` (`wall_stop_s = 395.0`), unconditional `/tmp` `TMPDIR`/Inductor/Triton override + `cpp_cache_precompile_headers = False` (preventing judge `noexec` `jobtmp` `PermissionError`), collective-free `finally:` (`ANNOUNCEMENTS.md` `01:48 UTC`), and `A4_KV_BENCH_SUITE` switch for the 200-step + 4-shape verification run.

## Active & Staged GPU Tarballs (Rule 3 & Rule 10)
1. **Active Smoke Job (`job 2`, queue-age swapped from withdrawn `job 1`)**:
   - `/workspace/tarballs/a4_kv_smoke_v2.tar.gz` (`127 KB`, `sha256=d1e1a63377ea2a3a59e2313d58f93d44cb8931d3a7a4c107cac78d1daaae5cfd`).
   - Runs 60s 8xH100 smoke (`"smoke": true`) + rank-0 FP32/BF16/`inference_mode` unit tests + 4-shape op microbench (`~4s` overhead, safe under `420s` smoke timeout) + `model.load` / `inference_mode` check.
2. **Staged Next Tarball (Ready on Disk, Preflight-Verified)**:
   - `/workspace/tarballs/a4_kv_bench200.tar.gz` (`127 KB`, `sha256=d8086249f192dbd3d5ae479cf0d236be43f8e8481544a87be327ddf042964f23`).
   - `"smoke": false`, `A4_KV_BENCH_SUITE = True`: runs full 8xH100 DDP paired benchmarks across `300M`, `520M`, `1.2B` (`act_ckpt=1`, `gd_g1h128`) + 200-step `seed=0` `130M` parity & timing (`USE_KV_SCONV=False` vs `USE_KV_SCONV=True`) + official judge Dev scoring under `torch.inference_mode()`.
   - Submit immediately with `/.pumpkin/bin/sandboxctl call train /workspace/tarballs/a4_kv_bench200.tar.gz` as soon as smoke completes (`ok=true`), then post all 4-shape Rule-12 numbers in `#dbc99fe`.
