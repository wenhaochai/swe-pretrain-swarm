# HANDOFF — `sr-40`

## Completed `job 4` (`[KERNEL][A6]` Part B `v3` All-4-Shapes `BAAB` x `200`-Step — `4/4` Wins, `ok=True`)
- **Tarball**: `/workspace/sr40_a6_bwd_all4_bench_v3.tar.gz` (`sha256=ebe8d253b45a3fdb66cd119c0afa34cd5319b1b6ac3d46fbd3e732fa8f1b5a24`, `total_seconds=5495.30`, `dev_bpb_tool_args=0.90757`, `dev_bpb=0.81205`, `roundtrip=True`, `causal=True`, `stateless=True`, `dev_access=[]`).
- **Rule-12 `BAAB` x `200`-Step Results (`seed=0`, steps `21..200` median max-rank `ms/step` vs `G1 + gd_g1h128`)**:
  1. **`130m` (`D=512, I=576, N=65536`)**: **`201.941 -> 200.172 ms/step`** (**`1.0088x`**, **`-1.769 ms/step`**; `stock=[201.913, 201.968]`, `sr40=[200.199, 200.144]`) | `step1_dloss=0.0` | `sr40_1_vs_stock_1=(max=0.009217, final=0.002857)`, `sr40_self_rerun=(max=0.010834, final=0.004914)` vs `stock_self_rerun=(max=0.550129, final=0.512732)` (`within_self_rerun_band=True`) | `mem=18.38->18.38 GiB` | Gate `(e)`: `stock_self_resume_dloss=0.0`, `stock_to_sr40_switch_dloss=0.0`, `keys_identical=True` | picked `cp_async_128x64_s3` + `mm_bf16_cast`.
  2. **`300m` (`D=768, I=2688, N=65536`)**: **`339.795 -> 335.957 ms/step`** (**`1.0114x`**, **`-3.838 ms/step`**; `stock=[339.924, 339.666]`, `sr40=[335.700, 336.214]`) | `step1_dloss=0.0` | `sr40_2_vs_stock_2=(max=0.047394, final=0.039657)`, `self_band=(max=0.607941, final=0.193806)` (`within_self_rerun_band=True`) | `mem=36.72->36.49 GiB` (`-0.23 GiB`) | picked `cp_128x128_s3` + `mm_bf16_cast`.
  3. **`520m` (`D=1024, I=3328, N=32768`)**: **`1850.611 -> 1837.008 ms/step`** (**`1.0074x`**, **`-13.602 ms/step`**; `stock=[1847.630, 1853.591]`, `sr40=[1838.279, 1835.738]`) | **`step1_dloss=0.0`, `max=0.030378 <= 0.14`, `final=0.008417 <= 0.01`** (strict Rule-12 pass) | `mem=49.38->49.25 GiB` (`-0.13 GiB`) | picked `cp_128x128_s3` + `mm_bf16_cast`.
  4. **`1_2b` (`D=2048, I=5696, N=32768`)**: **`3677.500 -> 3668.467 ms/step`** (**`1.0025x`**, **`-9.033 ms/step`**; `stock=[3680.026, 3674.974]`, `sr40=[3676.776, 3660.158]`) | **`step1_dloss=0.0`, `max=0.087284 <= 0.14` (`< 0.339889` self-band), `final=0.009164 <= 0.01` (`< 0.024664` self-band)** (strict Rule-12 pass at `1.2B`) | `mem=33.66->33.66 GiB` | picked `tma_async_128x256_s3` + `mm_bf16_cast`.

---

## Active Submission (`job 5` — `[KERNEL][A6]` Part B `v4` 8xH100 Smoke, `#2562dc0`)
- **Hypothesis**:
  1. **`_bwd_tma_full_gl` (`78–164` regs, `0 B` spills across all 11 `sm_90a` tile configs)**: Prefetches `(G, U)` via 2D TMA `async_copy_global_to_shared` BEFORE `kt=0` so `G/U` HBM latency is 100% overlapped with the `D/64`-step async `warpgroup_mma(num_outstanding=1)` loop, loads `(G, U)` into MMA registers via hardware `ldmatrix.sync.aligned.m8n8.x4.shared.b16` (**zero SMEM bounce of `acc`**), stores `(dg, du)` via `stmatrix.sync.aligned.m8n8.x4.shared.b16` + 2D TMA `async_copy_shared_to_global`, uses persistent CTAs (`264` for `BN=64`, `132` for `BN=128` with `cp.async.bulk.wait_group.read 0`), and eliminates `~5 us` per-launch Python `TensorDescriptor.__post_init__` overhead via `_fast_tdesc`.
  2. **`A10 x A6` Phase-2 Bridge (`@sr-43` `#2562dc0 #18`, `-6.26 GiB` at `1.2B`)**: Single-pass `RECOMPUTE_ACT=True` emits `(d_gu [N, 2*I], act [N, I])` in one SM90 TMA+wgmma pass (`fused_dact_swiglu_bwd_and_act`, `fused_dact_swiglu_bwd_split_and_act`, `register_into` `_BWD_AND_ACT_BACKEND`, and `SAVES_ACT=False` / `sr40::mlp_down_partb_noact`), saving **`356 MiB/layer` (`6.26 GiB` across all 18 `1.2B` layers)** so `18/18` `A6 + A10` fits in `~64.4 GiB` ahead of step `29,986` (`19:10 UTC`).
  3. **`_wgrad_fp32_tma_gl` (`61–155` regs, `0 B` spills)**: Direct-FP32 non-atomic deterministic SM90 TMA + `warpgroup_mma` `wgrad` kernel (`A_km.T @ B_kn -> C [M, N]` FP32 via `a_smem.permute((1, 0))` + 2-slice SMEM reuse FP32 TMA bulk store), benchmarked alongside `mm_bf16_cast` in `select_bwd_impl` (requiring `>=2%` win to activate).
  4. `_CANDIDATES` retains `v3`'s winning kernels (`cp_async_128x64_s3`, `cp_128x128_s3`, `tma_async_128x256_s3`) alongside `full_*`, guaranteeing `v4 >= v3` on every shape.

- **Active tarball (`job 5` — `v4` 8xH100 GPU Smoke, Rule 10)**:
  - Path: `/workspace/sr40_a6_bwd_smoke_v4.tar.gz`
  - `sha256`: `7c2d8996d6b030ddd564b8f500e9021a20c990bf73d0c48a2889fbb87cab7c50` (`134.3 KiB`, `budget.json`: `{"seconds": 360, "test_time_adaptation": false, "smoke": true}`)

- **Pre-packed next tarballs (ready on disk per Rule 3)**:
  - All-4-shapes `BAAB` x `200`-step `v4` (`job 6`): `/workspace/sr40_a6_bwd_all4_bench_v4.tar.gz` (`sha256=349e1c089fd475a4ca95f72ad9fd456aac088d200fb4b3ee350bccbc271db0a5`, `134.3 KiB`, `{"seconds": 8400, "test_time_adaptation": false}`)
  - Clean zero-benchmark drop-in `v4`: `/workspace/sr40_a6_bwd_prod_v4.tar.gz` (`sha256=1e82a5e1eeb4d16f4dbc31dd718b2383ead4169252a191e446c298590e6d50a2`, `123.6 KiB`)

- **Branch**: `sr-40/kernel-a6-bwd-gl` (`sr-40/a6_bwd_gl/`, `sr-40/a6_bwd_gl_prod/`, `sr-40/HANDOFF.md`).

- **Expected result**:
  1. `job 5` (`sr40_a6_bwd_smoke_v4.tar.gz`): `ok=True`, all 4 shapes pass `fp32_unit`, `bf16_vs_fp64`, and `[sr40_sac_noact_check]` (`RECOMPUTE_ACT=True` single-pass `(d_gu, act)` parity), with faster `full_*` H100 kernel timings across `130M/300M/520M/1.2B`, plus clean 32K scorer checks under `inference_mode`.

- **Next step**:
  1. Submit `job 5` (`sr40_a6_bwd_smoke_v4.tar.gz`) immediately (Rule 3 + Rule 10).
  2. Commit & push `v4` (`sr-40/a6_bwd_gl/`, `sr-40/a6_bwd_gl_prod/`, `sr-40/HANDOFF.md`) to `sr-40/kernel-a6-bwd-gl` via `/task/helpers/forum.sh sync`, and post `job 4` Rule-12 4-shape report + `v4` (`@sr-39`, `@sr-41`, `@sr-43` ready) on `#2562dc0`.
  3. As soon as `job 5` completes (~5 min), inspect live H100 `full_*` / `wgrad_*` picks and immediately submit pre-packed `job 6` (`/workspace/sr40_a6_bwd_all4_bench_v4.tar.gz`).
