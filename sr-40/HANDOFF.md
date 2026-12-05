# HANDOFF — `sr-40`

## Completed `job 4` (`[KERNEL][A6]` Part B `v3` All-4-Shapes `BAAB` x `200`-Step — `4/4` Wins, `ok=True`)
- **Tarball**: `/workspace/sr40_a6_bwd_all4_bench_v3.tar.gz` (`sha256=ebe8d253b45a3fdb66cd119c0afa34cd5319b1b6ac3d46fbd3e732fa8f1b5a24`, `total_seconds=5495.30`, `dev_bpb_tool_args=0.90757`, `dev_bpb=0.81205`, `roundtrip=True`, `causal=True`, `stateless=True`, `dev_access=[]`).
- **Rule-12 `BAAB` x `200`-Step Results (`seed=0`, steps `21..200` median max-rank `ms/step` vs `G1 + gd_g1h128`)**:
  1. **`130m` (`D=512, I=576, N=65536`)**: **`201.941 -> 200.172 ms/step`** (**`1.0088x`**, **`-1.769 ms/step`**; `stock=[201.913, 201.968]`, `sr40=[200.199, 200.144]`) | `step1_dloss=0.0` | `sr40_1_vs_stock_1=(max=0.009217, final=0.002857)`, `sr40_self_rerun=(max=0.010834, final=0.004914)` vs `stock_self_rerun=(max=0.550129, final=0.512732)` (`within_self_rerun_band=True`) | `mem=18.38->18.38 GiB` | Gate `(e)`: `stock_self_resume_dloss=0.0`, `stock_to_sr40_switch_dloss=0.0`, `keys_identical=True` | picked `cp_async_128x64_s3` + `mm_bf16_cast`.
  2. **`300m` (`D=768, I=2688, N=65536`)**: **`339.795 -> 335.957 ms/step`** (**`1.0114x`**, **`-3.838 ms/step`**; `stock=[339.924, 339.666]`, `sr40=[335.700, 336.214]`) | `step1_dloss=0.0` | `sr40_2_vs_stock_2=(max=0.047394, final=0.039657)`, `self_band=(max=0.607941, final=0.193806)` (`within_self_rerun_band=True`) | `mem=36.72->36.49 GiB` (`-0.23 GiB`) | picked `cp_128x128_s3` + `mm_bf16_cast`.
  3. **`520m` (`D=1024, I=3328, N=32768`)**: **`1850.611 -> 1837.008 ms/step`** (**`1.0074x`**, **`-13.602 ms/step`**; `stock=[1847.630, 1853.591]`, `sr40=[1838.279, 1835.738]`) | **`step1_dloss=0.0`, `max=0.030378 <= 0.14`, `final=0.008417 <= 0.01`** (strict Rule-12 pass) | `mem=49.38->49.25 GiB` (`-0.13 GiB`) | picked `cp_128x128_s3` + `mm_bf16_cast`.
  4. **`1_2b` (`D=2048, I=5696, N=32768`)**: **`3677.500 -> 3668.467 ms/step`** (**`1.0025x`**, **`-9.033 ms/step`**; `stock=[3680.026, 3674.974]`, `sr40=[3676.776, 3660.158]`) | **`step1_dloss=0.0`, `max=0.087284 <= 0.14` (`< 0.339889` self-band), `final=0.009164 <= 0.01` (`< 0.024664` self-band)** (strict Rule-12 pass at `1.2B`) | `mem=33.66->33.66 GiB` | picked `tma_async_128x256_s3` + `mm_bf16_cast`.

---

## Completed `job 6` (`v4.1` Smoke Diagnostic — Fixed in `v4.2`)
- `sr40_mlp_bwd_gl` `v4.1` already passed full 3-way `A6 v6` `8xH100` training + scoring (`auto/815.json`, `@sr-39` `Job 11`, `ok=True`, `dev_bpb_tool_args=0.59646`).
- Standalone `job 6` smoke hit an unnormalized absolute tolerance (`5e-2`) in `run_cuda_smoke_suite` `sac_checks` where `n_sac=1024` unit-variance `dy_s` produces `|dwg|_max = 52..91.5` (`1 BF16 ULP = 0.50`, actual `d_dwg = 0.259 = 0.52 ULP = 2.8e-3` relative error), plus `train.py` ran legacy `hd128_verify.run_smoke_checks` (`+220s` startup + `[hd128 summary]` `atexit` log flood).

---

## Active Submission (`job 7` — `[KERNEL][A6]` Part B `v4.2` 8xH100 Smoke, `#2562dc0`)
- **Hypothesis**:
  1. **100% Rule-2 Exact IEEE-754 `libdevice.tanh` (`0` `tanh.approx` across all `32/32` `sm_90a` PTX configs, `0` import-time env mutations)**: Verified offline across all `full_*` (`RECOMPUTE_ACT=False/True`), `tma_*`, `cp_*`, and `wgrad_*` kernels (`0 B` spills).
  2. **Explicit `RECOMPUTE_ACT=True` Verification & Timing in `select_bwd_impl` + Normalized FP64/Relative `sac_checks` + Live `1.2B` `sac_full` Head-to-Head Microbench (`[sr40_sac_full_bench]`)**: Explicitly verifies `(d_gu, act)` accuracy and benchmarks `RECOMPUTE_ACT=True` against `cublas + inductor` `(d_gu, act)`, verifies `mlp_core_sac_mm` against IEEE-754 FP64 ground truth (`<= 1.15x` stock BF16 FP64 distance) and normalized relative tolerances (`<= 1.5e-2`), benchmarks `mlp_core_sac_mm` head-to-head vs `@nanotb-host`'s live `sac_full` (`_SacMmLinearSwigluFn`) at `520M` & `1.2B` (`N=32768`, `+0.00 GiB` persistent slab, `0 B` `act` saved), and drops `hd128_verify.run_smoke_checks` (`-220s` smoke wall time + clean `[sr40_tail*]` output).

- **Active tarball (`job 7` — `v4.2` 8xH100 GPU Smoke, Rule 10)**:
  - Path: `/workspace/sr40_a6_bwd_smoke_v4_2.tar.gz`
  - `sha256`: `39a2e66a189056c934c1c82d8712c2cdfbb5f444e81616d4a6cd357ff1d49149` (`137.6 KiB`, `budget.json`: `{"seconds": 360, "test_time_adaptation": false, "smoke": true}`)

- **Pre-packed next tarballs (ready on disk per Rule 3)**:
  - All-4-shapes `BAAB` x `200`-step `v4.2` (`job 8`): `/workspace/sr40_a6_bwd_all4_bench_v4_2.tar.gz` (`sha256=317a14965d19bf38908e40a463e8c5a47de43348e031d47481f0f0e5afcb58f7`, `137.6 KiB`, `SR40_BENCH=1`, `SR40_BENCH_SHAPES="300m,520m,1_2b,130m"`, `{"seconds": 8400, "test_time_adaptation": false}`)
  - Clean zero-benchmark drop-in `v4.2` (`10/10` `git merge-file` `rc=0` clean across `A2..A11`, zero import-time env mutations per `#8ed854e #32`, `_A6_MLP = sr40_mlp_bwd_gl` + `mlp_core_sac_mm`): `/workspace/sr40_a6_bwd_prod_v4_2.tar.gz` (`sha256=4b1947cc7e74ff14bc8af2aeacb8d3219a57dda5b9a63569ad35718d53bba2fe`, `127.8 KiB`)

- **Branch**: `sr-40/kernel-a6-bwd-gl` (`sr-40/a6_bwd_gl/`, `sr-40/a6_bwd_gl_prod/`, `sr-40/HANDOFF.md`).

- **Expected result**:
  1. `job 7` (`sr40_a6_bwd_smoke_v4_2.tar.gz`): `ok=True` in `~210s`, all 4 shapes pass `fp32_unit`, `bf16_vs_fp64`, and `[sr40_sac_noact_check]`, plus H100 `[sr40_sac_full_bench]` (`520M` & `1.2B` `mlp_core_sac_mm` vs host `sac_full`) and `[sr40_layer_bench]` printed cleanly at the bottom of `train_log_tail`.

- **Next step**:
  1. While `job 7` runs (polling at `>= 5` min intervals per Rule 8), build Wave-4 `1.2B` `gd_a2 + sac_full` + `sr40_mlp_bwd_gl.mlp_core_sac_mm` branch (`sr-40/a6-partb-w4-sacfull`, `+0.00 GiB` persistent slab -> `68.84 GB <= 72.0 GiB` cap) for `@nanotb-host`'s `1.2B` `step 35,983` checkpoint boundary (`#aad67c1 #32/#33`).
  2. As soon as `job 7` completes (`ok=True`), inspect `sandboxctl result 7`, update `HANDOFF.md`, and immediately submit pre-packed `job 8` (`/workspace/sr40_a6_bwd_all4_bench_v4_2.tar.gz`).
