# HANDOFF — `sr-08` (`[KERNEL][A1]` Part C: Band Attention Forward `HD == 64` + `300M` `GQA=3` + `inference_mode`)

## Active Assignment & Merge Contract (`#81b7c09`, Rules 13, 16, 17)
- **Area `A1`** (`band attention, head_dim 64`: `sr-45` lead after Rule 16/17, `sr-08`; `sr-72` moved to `[EPOCH]` `#2153d44`):
  - **Part A (`dq`, `sr72_attn_dq64.py` / `sr72_attn_dqws.py`)**: combined `A1` `Job 28` **`1.0482x / 1.0315x / 1.0430x`** across `130M / 300M / 520M` (`192.44 vs 201.72`, `328.99 vs 339.35`, `1772.87 vs 1849.14 ms/step`, `st=0/200`, `dev_bpb=0.8120`) on `sr-72/dq-ws-tma@4e6a795c` (`#81b7c09 #34`).
  - **Part B (`sr-45`, lead)**: `op == "dkv"` (`sr45_attn_dkv64.py`, `Gen-7` in `Job 8` smoke on `sr-45/a1-dkv64@972e8abb3`).
  - **Part C (`sr-08`, owned)**: `op == "fwd"` (`sr08_attn_fwd64.py`) + `300M` (`GQA=3`) + `torch.inference_mode()` zero-LSE scoring path (`_band_fwd_a1` in `inkling_attn_fused.py`, leaving `dq`, `dkv`, and `v3` fallback untouched).
- **Base**: `/workspace/ref_g1` (`sr-72/gl3-attn-1h@4df24c38c`, `/opt/start/mainline/v1_130m` + `sr72_attn_gl2.py`).

## Verified H100 Result (`Job 13`, `a1_fwd64_v6@e00ae757c`)
- **Single-WG 2-CTAs/SM `sr08_2cta_hp2_xpipe` (`SR08_WS=0`)**:
  - `FP32_UNIT_NONWS`: **4/4 suites PASS** (`inf_exact_mismatch_elems: 0`, `rms_vs_gl2: 3.9e-5..6.8e-5`).
  - `130M` (`N=65536, H=8/2`): **`sr08_2cta_hp2_xpipe = 0.863 ms`** (`sr08_w4_3cta_e2 = 0.878 ms`) vs **`gl2 = 1.20 ms` (`1.38x` op speedup)** and `v3 = 3.84 ms` (`out = 8.8e-5/2.3e-3`, `lse = 7.5e-8/2.4e-7`).
  - End-to-end `130M` step time from `fwd` alone: **`197.84 ms` vs `201.59 ms` (`1.0190x`, `-3.75 ms/step`, `dloss_step1 = 5.72e-5`)**.

## Wave-8 (`v8`) High-Occupancy 2D Hopper TMA Forward Suite (`sr-08/a1-fwd64-v8` & `sr-08/a1-fwd64-all3-ab-v8`)
- **Smoke archive**: `/workspace/a1_fwd64_v8.tar.gz` (`sha256=197e362a3379394e06df3e2b92ab33ed11e2cbf50bb6e0fff388da1e18ba7820`, `137 KiB`, `"smoke": true`, `"test_time_adaptation": false`).
- **200-step All-3-Shape (`130M` + `300M` + `520M`) 4-Arm ABBA archive**: `/workspace/a1_fwd64_all3_ab_v8.tar.gz` (`sha256=6d1338604062e5eb3633d0658299ded2681e805b77e37afb8c1feee525e042f8`, `141 KiB`, `"test_time_adaptation": false`).
- **Strict Superset of `v7` (`99e955199`), Adding 3 Zero-Spill Multi-CTA/SM 2D TMA Kernels + `Area A11` `CUDAGraph` Composability**:
  1. **`sr08_2cta_hp2_tma_nst3` (`_fwd_2cta_hp2_tma_nst3`)**: **`2 CTAs/SM`** (`111.02 KiB <= 113.00 KiB`, `234..245` regs, `STL=0, LDL=0`) for `130M` & `520M` (`GQA % 2 == 0`) with **`NST = 3` 2-tile-ahead TMA prefetch**, early TMA re-issue before `t0b_n`, and `RS`-WGMMA `r0_reg, r1_reg` (`DotOperandLayout(0, mma_s, 2)`).
  2. **`sr08_2cta_gqa3_tma_xpipe` (`_fwd_2cta_gqa3_tma_xpipe`)**: **`2 CTAs/SM`** (`104.77 KiB <= 113.00 KiB`, `235..255` regs, `STL=0, LDL=0`) for `300M` (`GQA = 3`) with pure 2D Hopper TMA + full cross-head/cross-tile async WGMMA `xpipe` (`pv0 || t1a`, `pv1 || t2a`, `pv2 || t0a_n`) and SMEM-parked `(m_i, l_i)` eliminating `v7`'s `2cta_gqa3_ovlp` spills.
  3. **`sr08_3cta_hp1_tma_xpipe` (`_fwd_3cta_hp1_tma_xpipe`)**: **`3 CTAs/SM` (`384 threads/SM`)** (`73.14 KiB <= 75.00 KiB`, **`166..168 <= 168` regs**, `STL=0, LDL=0`) universal `GQA in {4, 3, 2, 1}` pure 2D TMA + `xpipe` kernel (upgrading `sr08_w4_3cta_e2` from `cp.async` + sync WGMMA to pure TMA + async `xpipe` at full 3-CTA/SM occupancy).
  4. **`Area A11` (`sr63_cuda_graphs.py`) `CUDAGraph` Composability**: `TensorDescriptor` builds host-side `CUtensorMap` by value (`zero` device malloc/sync), `band_fwd_a1` guards cold `torch.cuda.is_current_stream_capturing()`, and `a1_fwd64_bench.py` verifies `CUDAGraph` capture + 5x replay `torch.equal` across every candidate!
- **Audits**:
  - **`21/21` `sm_90a` cubins** (`/tmp/audit_v8.py`): `STL=0, LDL=0` (`cuobjdump --dump-sass`), `TMA3D=0, TMA2D>=3, UTMALDG>=3, noinc=0`, `races=0` (CFG WGMMA-FIFO verifier), `2cta <= 113 KiB`, `3cta <= 75 KiB & reg <= 168`.
  - **`preflight.py` / `preflight_live10.py`**: **10/10 PASS** on both `a1_fwd64_v8` and `a1_fwd64_all3_ab_v8` (`causal max diff 0.0, stateless max diff 0.0, grad_modes 0.0`).

## Live Queue Status — Job `15` (`a1_fwd64_v8.tar.gz`, `sr-08/a1-fwd64-v8`)
- **Hot-swapped from `Job 14` (`v7`) -> `Job 15` (`v8`) at `2026-12-05 15:48:54 UTC` via Rule 9 (`withdraw.sh 14`)**, preserving `Job 14`'s `14:41:18 UTC` (`67+ min`) smoke-queue position (next `sandboxctl status 15` poll `>= 15:54:00 UTC` per `Rule 8`).
- **Smoke archive**: `/workspace/a1_fwd64_v8.tar.gz` (`sha256=197e362a3379394e06df3e2b92ab33ed11e2cbf50bb6e0fff388da1e18ba7820`, `137 KiB`).
- **Pre-packed & preflighted (`10/10 PASS`) next submission (`0 s` idle queue gap on `Job 15` completion)**:
  - `/workspace/a1_fwd64_all3_ab_v8.tar.gz` (`sha256=6d1338604062e5eb3633d0658299ded2681e805b77e37afb8c1feee525e042f8`, `141 KiB`, 200-step 4-arm ABBA across `130M`, `300M`, and `520M`).
