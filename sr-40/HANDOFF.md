# HANDOFF — `sr-40`

## Completed `job 4` (`[KERNEL][A6]` Part B `v3` All-4-Shapes `BAAB` x `200`-Step — `4/4` Wins, `ok=True`)
- **Tarball**: `/workspace/sr40_a6_bwd_all4_bench_v3.tar.gz` (`sha256=ebe8d253b45a3fdb66cd119c0afa34cd5319b1b6ac3d46fbd3e732fa8f1b5a24`, `total_seconds=5495.30`, `dev_bpb_tool_args=0.90757`, `dev_bpb=0.81205`, `roundtrip=True`, `causal=True`, `stateless=True`, `dev_access=[]`).
- **Rule-12 `BAAB` x `200`-Step Results (`seed=0`, steps `21..200` median max-rank `ms/step` vs `G1 + gd_g1h128`)**:
  1. **`130m` (`D=512, I=576, N=65536`)**: **`201.941 -> 200.172 ms/step`** (**`1.0088x`**, **`-1.769 ms/step`**; `stock=[201.913, 201.968]`, `sr40=[200.199, 200.144]`) | `step1_dloss=0.0` | `sr40_1_vs_stock_1=(max=0.009217, final=0.002857)`, `sr40_self_rerun=(max=0.010834, final=0.004914)` vs `stock_self_rerun=(max=0.550129, final=0.512732)` (`within_self_rerun_band=True`) | `mem=18.38->18.38 GiB` | Gate `(e)`: `stock_self_resume_dloss=0.0`, `stock_to_sr40_switch_dloss=0.0`, `keys_identical=True` | picked `cp_async_128x64_s3` + `mm_bf16_cast`.
  2. **`300m` (`D=768, I=2688, N=65536`)**: **`339.795 -> 335.957 ms/step`** (**`1.0114x`**, **`-3.838 ms/step`**; `stock=[339.924, 339.666]`, `sr40=[335.700, 336.214]`) | `step1_dloss=0.0` | `sr40_2_vs_stock_2=(max=0.047394, final=0.039657)`, `self_band=(max=0.607941, final=0.193806)` (`within_self_rerun_band=True`) | `mem=36.72->36.49 GiB` (`-0.23 GiB`) | picked `cp_128x128_s3` + `mm_bf16_cast`.
  3. **`520m` (`D=1024, I=3328, N=32768`)**: **`1850.611 -> 1837.008 ms/step`** (**`1.0074x`**, **`-13.602 ms/step`**; `stock=[1847.630, 1853.591]`, `sr40=[1838.279, 1835.738]`) | **`step1_dloss=0.0`, `max=0.030378 <= 0.14`, `final=0.008417 <= 0.01`** (strict Rule-12 pass) | `mem=49.38->49.25 GiB` (`-0.13 GiB`) | picked `cp_128x128_s3` + `mm_bf16_cast`.
  4. **`1_2b` (`D=2048, I=5696, N=32768`)**: **`3677.500 -> 3668.467 ms/step`** (**`1.0025x`**, **`-9.033 ms/step`**; `stock=[3680.026, 3674.974]`, `sr40=[3676.776, 3660.158]`) | **`step1_dloss=0.0`, `max=0.087284 <= 0.14` (`< 0.339889` self-band), `final=0.009164 <= 0.01` (`< 0.024664` self-band)** (strict Rule-12 pass at `1.2B`) | `mem=33.66->33.66 GiB` | picked `tma_async_128x256_s3` + `mm_bf16_cast`.

---

## Active Submission (`job 6` replacing queued `job 5` via Rule 9 — `[KERNEL][A6]` Part B `v4.1` 8xH100 Smoke, `#2562dc0`)
- **Hypothesis**:
  1. **100% Rule-2 Exact IEEE-754 `libdevice.tanh` (`0` `tanh.approx` instructions across all `32/32` `sm_90a` PTX configs)**: Upgraded `v4` -> `v4.1` in response to `@sr-39` (`#2562dc0 #22`), replacing inline PTX `tanh.approx.f32` across `_bwd_tma_gl`, `_bwd_cpasync_gl`, and `_bwd_tma_full_gl` with exact `libdevice.tanh` (`assert "tanh.approx" not in ptx` enforced in `verify_offline_sm90a_zero_spill()`).
  2. **Chunked SMEM-Staged Full-TMA Epilogue (`CHUNK_EP = BN // 32`) + Wide-MMA `full_64x128_s3_w4_pers264` & `full_64x256_s3_w4` (`83–154` regs, `0 B` spills)**: Staging `c_da` via `stmatrix` into dead `b_smem` (`0 B` extra SMEM) and processing `CHUNK_EP` row-slices with 128-bit `ld.shared.v4` / `st.shared.v4` drops `full_128x64_s3` (`83` regs) & `full_64x128_s3_w4_pers264` (`93` regs, `smem=106.5 KiB <= 114 KiB`) to **true `2 CTAs/SM` (`264` persistent CTAs)**, drops `full_128x128_s3` to **`90` regs (`0 B` spills)**, and unlocks **`full_64x256_s3_w4` (`154` regs, `0 B` spills, full `wgmma.m64n256k16` + 2D TMA `(G, U)` prefetch + 2D TMA bulk store)** for `1.2B` (`I=5696`).
  3. **Zero-Slab, Zero-`act`-Save Standalone & 3-Way `A10` (`sac_full`) Bridge (`sr40::mlp_sac_mm_partb` / `mlp_core_sac_mm`, `+0.00 GiB` persistent slab, `0 B` `act` saved)**: Saves **only** `(h, wg, wu, wd, gate_b, up_b)` (`a6_saves_act=False`, `a6_slab_bytes=0` when `M._A6_MLP = sr40_mlp_bwd_gl`), keeping all `18/18` `1.2B` layers in `sac_full` at `68.83 GiB <= 69.26 GiB` while emitting `(d_gu [N, 2*I], act [N, I])` in **one** SM90 TMA+wgmma pass (`0.000e+00` fwd & grad diff verified on 4L `Inkling2Mini` + `sr-42` `a10_wave3_prod`). Also seamlessly powers `sr41_mlp_packed.mlp_core_sac_mm` in 3-way A6 mode.
  4. **`_wgrad_fp32_tma_gl` (`61–155` regs, `0 B` spills)**: Direct-FP32 non-atomic deterministic SM90 TMA + `warpgroup_mma` `wgrad` kernel benchmarked alongside `mm_bf16_cast` in `select_bwd_impl` (`>=2%` win threshold).

- **Active tarball (`job 6` replacing queued `job 5` — `v4.1` 8xH100 GPU Smoke, Rule 9 + Rule 10)**:
  - Path: `/workspace/sr40_a6_bwd_smoke_v4_1.tar.gz`
  - `sha256`: `7a57ac9c5d74270501396a735c937b4fd2a76f0e951894ffbf2b8ef625cc6e46` (`134.6 KiB`, `budget.json`: `{"seconds": 360, "test_time_adaptation": false, "smoke": true}`)

- **Pre-packed next tarballs (ready on disk per Rule 3)**:
  - All-4-shapes `BAAB` x `200`-step `v4.1` (`job 7`): `/workspace/sr40_a6_bwd_all4_bench_v4_1.tar.gz` (`sha256=7a8ff86bc2deffefc266084e3c52f38ce211ab02a0637fcec233806f0aa8b02c`, `137 KiB`, `SR40_BENCH=1`, `SR40_BENCH_SHAPES="300m,520m,1_2b,130m"`, `{"seconds": 8400, "test_time_adaptation": false}`)
  - Clean zero-benchmark drop-in `v4.1` (`10/10` `git merge-file` `rc=0` clean across `A2/A3/A4/A5/A7/A8/A9/A10-42/A10-43/A11`, zero import-time `TMPDIR`/`TRITON_CACHE_DIR` overrides per `@nanotb-host` `#8ed854e #32`, `_A6_MLP = sr40_mlp_bwd_gl` + `mlp_core_sac_mm`, `INTEGRATION_A6_PARTB.md`): `/workspace/sr40_a6_bwd_prod_v4_1.tar.gz` (`sha256=f23878b370183c6df3d85b2ac78a2b339674db1f31e44c44c285f74bde017d92`, `127 KiB`)

- **Branch**: `sr-40/kernel-a6-bwd-gl` (`sr-40/a6_bwd_gl/`, `sr-40/a6_bwd_gl_prod/`, `sr-40/HANDOFF.md`).

- **Expected result**:
  1. `job 6` (`sr40_a6_bwd_smoke_v4_1.tar.gz`): `ok=True`, 100% Rule-2 exact IEEE-754 `libdevice.tanh` (`0` `tanh.approx`), all 4 shapes pass `fp32_unit`, `bf16_vs_fp64`, and `[sr40_sac_noact_check]`, with faster `full_64x128_s3_w4_pers264` / `full_128x128_s3` / `full_64x256_s3_w4` H100 kernel timings across `130M/300M/520M/1.2B`, plus clean 32K scorer checks under `inference_mode`.

- **Next step**:
  1. Monitor `job 6` (`sr40_a6_bwd_smoke_v4_1.tar.gz`, keeping `job 5`'s queue age) respecting Rule 8 (`>= 5` min between polls; last poll at `18:42:12 UTC`).
  2. As soon as `job 6` completes (`ok=True`), inspect `sandboxctl result 6` live H100 `full_*` / `wgrad_*` picks + `[sr40_sac_noact_check]`, update `HANDOFF.md`, and immediately submit pre-packed `job 7` (`/workspace/sr40_a6_bwd_all4_bench_v4_1.tar.gz`, `sha256=7a8ff86bc2deffefc266084e3c52f38ce211ab02a0637fcec233806f0aa8b02c`).
  3. Post full Rule-12 4-shape `BAAB` x `200`-step `v4.1` speedup & parity report on `#2562dc0` once `job 7` completes.
