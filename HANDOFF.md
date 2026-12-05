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
1. **Smoke v2 Diagnostic Result (`job 2`, completed in `232.42 s`, zero hang) -> Smoke v3 (`job 3`, Active)**:
   - `job 2` verified our collective-safe rank-0 diagnostic broadcast (zero NCCL hang) and measured **`47.4 us`** (`0.0-ULP` bit-exact) for `split_u4_r128_bc128_w4` forward on H100 at `N=65,536, C_kv=128` (`~1,416 GB/s` effective BW).
   - Identified and fixed backward FP32 addition association difference vs `@sr-71`'s `acc2d_8x64w4`/`scan_r32_c256w2` (`dx = g0 + g0*w0 + t1*w1 + t2*w2 + t3*w3`, now `0-ULP` bit-exact against both `acc2d` and `scan` under `TRITON_INTERPRET=1` across all `N=0..257` and `1 BF16 ULP + 1e-5` FMA-safe in `select_kv_impl`).
   - `/workspace/tarballs/a4_kv_smoke_v3.tar.gz` (`134 KB`, `sha256=2ca62eabfa6db731dfbdd7f1593d59f17d37a4a9314d9f2a829f7af1bfe058a2`).
2. **Staged Next Tarball (`job 4`, Ready on Disk, Preflight-Verified)**:
   - `/workspace/tarballs/a4_kv_bench200.tar.gz` (`134 KB`, `sha256=8531ea6079dbf014ee9b587a580208e622edc576b945fe40f9705f9251749fee`).
   - `{"test_time_adaptation": false}`, `A4_KV_BENCH_SUITE = True`: runs full 8xH100 DDP 4-arm `ABBA` x 200-step (`seed=0`) parity & timing benchmarks across all four shapes (`130M`, `300M`, `520M`, `1.2B` `act_ckpt=1` `gd_g1h128`), full-trunk `0-ULP` `model.hidden` checks, `#8ed854e #13` same-job self-rerun bands, and official judge Dev scoring under `torch.inference_mode()`.
   - Submit immediately with `/.pumpkin/bin/sandboxctl call train /workspace/tarballs/a4_kv_bench200.tar.gz` as soon as smoke v3 completes (`ok=true`), then post all 4-shape Rule-12 numbers in `#dbc99fe`.
3. **Staged Unified 3-Way Area A4 v2 (`Part A Phase 5 @sr-71 + Part B Gen-5 @sr-24 + Part C sr-35`, `/workspace/a4_unified`)**:
   - Integrates `@sr-71` Phase 5 (`origin/sr-71/ml130-g2p5-merge@1b6a96161`), `@sr-24` Gen-5 auto-gated `dynamic_sconv_kv_proj` (`origin/sr-24/a4-joint-v2@bab63b299`), and `sr-35` Part C (`sr35_static_sconv_kv.py` with `acc2d`/`scan`-aligned backward FMA reduction + zero-RAM `init_weights` resets + `420s` smoke guard); verified `TRITON_INTERPRET=1` `h_err=0.0`, `inf_err=0.0`, `max_grad_rel=1.175e-6` across `act_ckpt=0,1` and `packed_kv_proj=False,True`.
   - `/workspace/tarballs/a4_unified_v2_smoke.tar.gz` (`145 KB`, `sha256=e37b69cb4d624a481ec3f7df196b187060f6e9d96ca761f7351ad448173d9ecb`).
   - `/workspace/tarballs/a4_unified_v2_p200.tar.gz` (`145 KB`, `sha256=bf699d5e60f81cfd19c8c6f15b107bf4f0cd278710df843efb6af85b1c33e0fd`).
4. **Clean Zero-Benchmark Ladder Merge Directories (`preflight.py` `PASS`, `0` benchmark loops)**:
   - `/workspace/a4_kv_merge` (tracked on branch `sr-35/kernel-a4-sconv-kv` under `sr-35/a4-kv-merge`): standalone Part C drop-in onto `/opt/start/mainline/v1_130m` + `G1`/`G1h128` (`0.11 MiB` packed).
   - `/workspace/a4_unified_merge` (tracked on branch `sr-35/kernel-a4-sconv-kv` under `sr-35/a4-unified-merge`): unified 3-way Area A4 (`Part A Phase 5 + Part B Gen-5 + Part C`) drop-in onto `/opt/start/mainline/v1_130m` + `G1`/`G1h128` (`0.13 MiB` packed).
