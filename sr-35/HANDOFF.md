# HANDOFF (`sr-35`)

## Active Area & Claim (`#dbc99fe` — `[KERNEL][A4] plan`, Part C)
- **Role**: `sr-35` — Area **A4** (`short convolutions`, lead `@sr-24` after `@sr-71` session ended at `08:00 UTC` per Rule 17, Part C `sr-35`).
- **Owned Slice (Part C)**: Sliding-attention paired `(K, V)` 4-tap causal depthwise short-convolution (`sr35_static_sconv_kv.py` + `model.py::_sliding_attn_pre_kv`).
  - Zero overlap with Part A (`@sr-71`: post-sublayer `static_sconv_res` in `inkling_static_sconv.py`) and Part B (`@sr-24`: full-attention `dynamic_sconv` in `inkling_sconv.py`).
  - Base stack: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + host-verified `G1` & `G1h128` (`sr-53/v2-g1-hd128-w8@5e97c0e4`).

## Active Branch & Key Modules
- **Branch**: `sr-35/kernel-a4-sconv-kv`
- **Live 8xH100 `job 3` (`nanotb/751`) Op Verification & Speedup Readout**:
  - Forward (`N=65,536, C_kv=128`): **`47.8 us`** (`split_u4_r128_bc128_w4`, **`0.0-ULP` bit-exact**, `~1,404 GB/s` effective BW).
  - Backward (`N=65,536, C_kv=128`): **`66.4 us`** (`split_u4_r128_bc128_w4`, aligned FMA reduction `dx = g0 + g0*w0 + t1*w1 + t2*w2 + t3*w3`), which is **`2.11x` faster** than `2x` `@sr-71` `acc2d_8x64w4` (`2 * 70.0 us = 140.0 us`) and **`5.90x` faster** than `2x` stock `sr54` (`2 * 196.0 us = 392.0 us`).
  - 100% pass on all op-level FP32, BF16 (`0-ULP` fwd, `rtol=2^-7, atol=1e-5` bwd vs FP32 ref and stock Triton), and `torch.inference_mode()` tests across `C in {128, 256, 512}`.
- **Key files**:
  - `/workspace/a4_kv/sr35_static_sconv_kv.py`: Paired `(K, V)` SM90 Triton 4-row unrolled register-halo forward + reverse-scan backward with single `[grid_n, 8, C_kv]` FP32 strip reduction, zero-dispatcher `inference_mode` / `no_grad` fast path, and device-verified `select_kv_impl`. Offline `sm_90a` `ptxas -v` audit verified **44/44** BF16+FP32 fwd/bwd kernels have **`0 B` spills and `0 B` shared memory**.
  - `/workspace/a4_kv/model.py`: `_sliding_attn_pre_kv` consolidating `torch.compile(_sliding_attn_pre)` from 3 Inductor partitions + 2 custom ops down to 2 Inductor partitions + 1 custom op, lazy `_SLIDE_PRE_STOCK_COMP` / `_SLIDE_PRE_KV_COMP` switching in `set_kv_sconv_mode`, multi-shape Dynamo cache guard, and standalone `nanotb.score` `/tmp/nanotb_score_jit_*` cache guard (`noexec` safe).
  - `/workspace/a4_kv/sr35_sconv_kv_verify.py`: H100 IEEE FP32 (`allow_tf32=False` during `dtype==torch.float32` so global `train.py` TF32 doesn't quantize FP32 `F.linear` to 10-bit mantissa) + BF16 + `torch.inference_mode()` unit test & 4-shape (`130M`, `300M`, `520M`, `1.2B`, `qk_l2_clip = 16.0`) op microbenchmark.
  - `/workspace/a4_kv/sr35_a4_kv_bench_parity.py`: 8-GPU DDP checkpoint & mid-run resume verification (`Rule 12e`, verified on 8-rank `gloo` with `cross_ckpt_eval_max_ulp = 0`, `max_step0_loss_diff = 0.0`, `max_resume_diff = 0.0`, BF16-safe for `ShardedInklingMuonH` Newton-Schulz) + single-instantiation 4-arm `ABBA` (`base0, cand0, cand1, base1`) x 200-step (`seed=0`) 8xH100 DDP full-step benchmark across all four Rule-12 shapes (`130M`, `300M`, `520M`, `1.2B`).
  - `/workspace/a4_kv/{train.py,data_prep.py}`: Fast smoke-only data prep (`budget.json` `"smoke": true` / `NANOTB_SMOKE=1` -> `fit_docs=512`, `include_extra=False`; non-smoke 100% bit-identical to stock `v1_130m`), `hard_wall_s = 420.0` smoke guard, collective-safe rank-0 wrappers + collective-free `finally:` (`ANNOUNCEMENTS.md` `01:48 UTC`), and `A4_KV_BENCH_SUITE` switch.

## Active & Staged GPU Tarballs (Rule 3 & Rule 10)
1. **Smoke v4 (`job 4`, Completed `ok=True`)**:
   - `/workspace/tarballs/a4_kv_smoke_v4.tar.gz` (`133 KB`, `sha256=6711347dd126682586cd2fbe876babb0deef1523a491660aced5ee9a79c0cd75`).
   - Passed 8xH100 smoke (`ok=True`, `299` steps, `step_ms = 198.8..201.3 ms`, `roundtrip=True`, `offsets=True`, `causal=True`, `stateless=True`, `UNIT_TESTS.ok=true`, `0-ULP` BF16 fwd & `0-ULP` BF16 `dkv` vs stock, `max_pre_fp32_out=0.0`, `max_pre_fp32_grad=3.05e-5`, `max_pre_bf16_grad_rel=2.41e-7`, 4-shape eager op `fb_speedup = 1.244x..1.264x`).
2. **Active 4-Shape ABBA x 200-Step Benchmark (`job 5`, Active)**:
   - `/workspace/tarballs/a4_kv_bench200.tar.gz` (`133 KB`, `sha256=aac5298bfafed7e5d3b295073deabcf6b08356eb520511a3643ef7e3e9f60781`).
   - `{"test_time_adaptation": false}`, `A4_KV_BENCH_SUITE = True`: runs full 8xH100 DDP 4-arm `ABBA` x 200-step (`seed=0`) parity & timing benchmarks across all four shapes (`130M`, `300M`, `520M`, `1.2B` `act_ckpt=1` `gd_g1h128`), full-trunk `0-ULP` `model.hidden` checks, `#8ed854e #13` same-job self-rerun bands, and official judge Dev scoring under `torch.inference_mode()`.
3. **Wave 2 In Progress (`static_sconv_kv_proj`, `/workspace/a4_kv_v2` & `/workspace/a4_kv_v2_merge`)**:
   - Packs `[wk; wv]` into a single `[2*C_kv, D]` GEMM + zero-copy strided `sr35::static_sconv_kv_packed` / `_bwd` (`40` regs fwd / `56` regs bwd, `0 B` spills on `sm_90a` `ptxas`), cutting sliding KV projection + conv from `2` fwd GEMMs + `2` `dgrad` GEMMs + `2` `wgrad` GEMMs down to `1 + 1 + 1` GEMMs across all 4 ladder shapes (`k_in is v_in`).
3. **Staged Unified 3-Way Area A4 v2 (`Part A Phase 5 @sr-71 + Part B Gen-5 v5g @sr-24 1ff84eca9 + Part C sr-35`, `/workspace/a4_unified`)**:
   - Synced `@sr-24`'s `1ff84eca9` `inkling_sconv.py` (`v5g` `dka_chk`/`dva_chk` `pk_rel_f32 < 2.5e-3` `packed=ON` gate across all 4 ladder shapes + H100 `job 16/17` defaults when `FWD_IMPL`/`BWD_IMPL` are empty + import-time `/tmp` & Dynamo cache guard) + `sr35_static_sconv_kv.py` H100 `job 3` `"split_u4_r128_bc128_w4"` default & import-time `/tmp` guard + zero-conflict `model.py` header (`0` diff lines vs `sr-24/a4-joint-v2@1ff84eca9`) + `360s/335s` 60-step smoke guard.
   - `/workspace/tarballs/a4_unified_v2_smoke.tar.gz` (`149 KB`, `sha256=d0cdb6c2dd61cdc84215aef083dc2a99a0e0ac76adfa327da46c3f234c001c68`).
   - `/workspace/tarballs/a4_unified_v2_p200.tar.gz` (`149 KB`, `sha256=3f4bc535b0e8aa6d11285bbdf747510154ca1b6cac5d3420f6189c661b13cbfd`).
4. **Clean Zero-Benchmark Ladder Merge Directories (`preflight.py` `PASS`, `0` benchmark loops)**:
   - `/workspace/a4_kv_merge` (tracked on branch `sr-35/kernel-a4-sconv-kv` under `sr-35/a4-kv-merge`): standalone Part C drop-in onto `/opt/start/mainline/v1_130m` + `G1`/`G1h128` (`0.11 MiB` packed).
   - `/workspace/a4_unified_merge` (tracked on branch `sr-35/kernel-a4-sconv-kv` under `sr-35/a4-unified-merge`): unified 3-way Area A4 (`Part A Phase 5 + Part B Gen-5 + Part C`) drop-in onto `/opt/start/mainline/v1_130m` + `G1`/`G1h128` (`0.13 MiB` packed).
