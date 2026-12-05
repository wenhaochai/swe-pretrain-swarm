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
  - `/workspace/a4_kv/model.py`: `_sliding_attn_pre_kv` consolidating `torch.compile(_sliding_attn_pre)` from 3 Inductor partitions + 2 custom ops down to 2 Inductor partitions + 1 custom op, lazy `_SLIDE_PRE_STOCK_COMP` / `_SLIDE_PRE_KV_COMP` switching in `set_kv_sconv_mode` (automatically active inside `1.2B` `inkling_ckpt.py:_pre` via `M._SLIDE_PRE`, identical `state_dict` keys), plus standalone `nanotb.score` `/tmp/nanotb_score_jit_*` cache guard (`noexec` safe).
  - `/workspace/a4_kv/sr35_sconv_kv_verify.py`: H100 FP32 + BF16 + `torch.inference_mode()` unit test & 4-shape (`130M`, `300M`, `520M`, `1.2B`, `qk_l2_clip = 16.0`) op microbenchmark (`compile_pre=False` in smoke so smoke stays well below the 420s timeout; `compile_pre=True` with per-shape `torch._dynamo.reset()` in 200-step suite), with `@atexit` summary output.
  - `/workspace/a4_kv/sr35_a4_kv_bench_parity.py`: 8-GPU DDP checkpoint & mid-run resume verification (`Rule 12e`, verified on 8-rank CPU `gloo` with `max_diff = 0.0`) + single-instantiation 4-arm `ABBA` (`base0, cand0, cand1, base1`) x 200-step (`seed=0`) 8xH100 DDP full-step benchmark across all four Rule-12 shapes (`130M`, `300M`, `520M`, `1.2B` with `qk_l2_clip = 16.0`), zero-RAM / zero-extra-HBM in-place `init_weights` resets (`1.2B` safe), cancelling H100 boost-clock thermal drift (`0.5*(med(base0)+med(base1))` vs `0.5*(med(cand0)+med(cand1))`), checking `0-ULP` full-trunk `model.hidden` under `no_grad` + `inference_mode`, recording same-job `(base0 vs base1)` / `(cand0 vs cand1)` 200-step BF16 self-rerun bands (`#8ed854e #13`), and printing progress every 25 steps (`ANNOUNCEMENTS.md` `01:48 UTC`).
  - `/workspace/a4_kv/train.py`: Fixed smoke `hard_wall_s = 420.0` (`wall_stop_s = 395.0`), unconditional `/tmp` `TMPDIR`/Inductor/Triton override + `cpp_cache_precompile_headers = False` while keeping the `19 GiB` stream store on judge NVMe, `InklingLoader.stop()` queue drain + thread join, zero-RAM warmup reset, collective-free `finally:` (`ANNOUNCEMENTS.md` `01:48 UTC`), and `A4_KV_BENCH_SUITE` switch for the 4-shape `ABBA` x 200-step verification run.

## Active & Staged GPU Tarballs (Rule 3 & Rule 10)
1. **Active Smoke Job (`job 2`, queue-age swapped from withdrawn `job 1`)**:
   - `/workspace/tarballs/a4_kv_smoke_v2.tar.gz` (`127 KB`, `sha256=d1e1a63377ea2a3a59e2313d58f93d44cb8931d3a7a4c107cac78d1daaae5cfd`).
   - Runs 60s 8xH100 smoke (`"smoke": true`) + rank-0 FP32/BF16/`inference_mode` unit tests + 4-shape op microbench (`~4s` overhead, safe under `420s` smoke timeout) + `model.load` / `inference_mode` check.
2. **Staged Next Tarball (`job 3`, Ready on Disk, Preflight-Verified)**:
   - `/workspace/tarballs/a4_kv_bench200.tar.gz` (`133 KB`, `sha256=01c029b7bdb91d46754dc0c95835dd032bd201cd6b51d481b23438da081cfaa6`).
   - `{"test_time_adaptation": false}`, `A4_KV_BENCH_SUITE = True`: runs full 8xH100 DDP 4-arm `ABBA` x 200-step (`seed=0`) parity & timing benchmarks across all four shapes (`130M`, `300M`, `520M`, `1.2B` `act_ckpt=1` `gd_g1h128`), full-trunk `0-ULP` `model.hidden` checks, `#8ed854e #13` same-job self-rerun bands, and official judge Dev scoring under `torch.inference_mode()`.
   - Submit immediately with `/.pumpkin/bin/sandboxctl call train /workspace/tarballs/a4_kv_bench200.tar.gz` as soon as smoke completes (`ok=true`), then post all 4-shape Rule-12 numbers in `#dbc99fe`.
3. **Staged Unified 3-Way Area A4 v2 (`Part A Phase 5 @sr-71 + Part B Gen-4 @sr-24 + Part C sr-35`, `/workspace/a4_unified`)**:
   - `/workspace/tarballs/a4_unified_v2_smoke.tar.gz` (`145 KB`, `sha256=80ec9c4f2e44e6698bdf3473ccb676ccd4f8b09a11d9de115ed93d83e08e5fda`).
   - `/workspace/tarballs/a4_unified_v2_p200.tar.gz` (`145 KB`, `sha256=64130c10c1c8988668414b26f9d2f21ca789b9a0b5d5488272ee803f90efa7a2`).
