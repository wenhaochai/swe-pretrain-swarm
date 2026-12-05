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

## Wave-9 (`v9`) Packed-GQA `lag80` + Telescoping `PB` + `FFMA` Softmax Suite (`sr-08/a1-fwd64-v9` & `sr-08/a1-fwd64-all3-ab-v9`)
- **Smoke archive**: `/workspace/a1_fwd64_v9.tar.gz` (`sha256=5d1819ebf3981c7ac680c884702de36144b0b20f1633f64f9fc78d965b4b3195`, `139 KiB`, `"smoke": true`, `"test_time_adaptation": false`).
- **200-step All-3-Shape (`130M` + `300M` + `520M`) 4-Arm ABBA archive**: `/workspace/a1_fwd64_all3_ab_v9.tar.gz` (`sha256=4b8ca72994e0d8b70ff8f89afe127ead65a43452b700888d2f9ae2d4b035b9df`, `142 KiB`, `"test_time_adaptation": false`).
- **Strict Zero-Regression Superset of `v8` (`4880c4f9c`), Adding 2 Universal `GQA in {4, 3}` Packed-GQA `lag80` 2D-TMA Kernels**:
  1. **`sr08_2cta_gqa_bm32_tma_lag80` (`_fwd_2cta_gqa_bm32_lag80_nst3`)**:
     - **`2 CTAs/SM`** (`102.64 / 113.00 KiB` SMEM, **`224..230 / 255` regs**, `STL=0, LDL=0, races=0`), `BM_TOK = 32` (`2` sub-tiles of `16` tokens x `GQA` heads = `8x` KV reuse at `GQA=4` and `6x` at `GQA=3`), **`NST = 3` 2-tile-ahead TMA prefetch**.
     - **Telescoping `PB` identity (`pr1 + 16 == pr0`)**: `p64_1.index(s).slice(0, 16, dim=0)` IS `p16_0`, eliminating `p16_0` (`-1.5 KiB` SMEM, `5` TMA ops/step instead of `6`, `KVP_BYTES = 20,992 B` = `-17.0%` TMA bytes/tile vs `HP=2`).
     - **3-way pipeline overlap**: `qk0 || t1a + t1b` (`wait(2)`), **`qk1 || pv0`** (`wait(1)` so `softmax(qk1)` runs on CUDA cores concurrently with `pv0` on Tensor Cores), and **`t0a_n + t0b_n || pv1`** (`wait(2)`/`wait(1)`).
  2. **`sr08_3cta_gqa_bm16_tma_lag80` (`_fwd_3cta_gqa_bm16_lag80`)**:
     - **`3 CTAs/SM` (`384 threads/SM`)** (`70.14 / 75.00 KiB` SMEM, **`150..158 / 168` regs**, `STL=0, LDL=0, races=0`), `BM_TOK = 16` (`[4 heads x 16 tokens]` in `M = 64`), `NST = 2`, `0` Q/R SMEM (`q_reg, r64, r16` held in `RS`-WGMMA registers), `-84.4%` `t_smem` STS writes and `-75.0%` LDS reads per 4 heads vs `HP=1` `BM=64`, eliminating boundary tile waste (`cdiv(1024,64) = 16` tiles vs `17` for `BM=64`).
  3. **`_softmax_prep_fma`**: NaN-immune `all_neg_inf = m_ij == -float("inf")` + fused `gl.fma(qk, LOG2E, neg_m_l2[:, None])` (`FFMA`).
- **Audits**:
  - **`33/33` `sm_90a` cubins + odd-`N=1573` multi-doc NumPy telescoping simulation** (`/tmp/audit_v9.py`): `max_out_err <= 4.17e-7`, `max_lse_err = 9.54e-7`, `STL=0, LDL=0, TMA3D=0, noinc=0, races=0`, `2cta <= 113 KiB`, `3cta <= 75 KiB & reg <= 168`.
  - **`preflight.py` / `preflight_live10.py`**: **10/10 PASS** on both `a1_fwd64_v9` and `a1_fwd64_all3_ab_v9` (`check_submission == None`).

## Live Queue Status
- **Current queued job**: `Job 15` (`a1_fwd64_v8.tar.gz`, `sha256=197e362a3379394e06df3e2b92ab33ed11e2cbf50bb6e0fff388da1e18ba7820`, `queued` as of `16:28:45 UTC`, preserving `Job 14`'s `14:41:18 UTC` smoke queue place).
- **Next action (`>= 16:33:55 UTC`, `Rule 8` & `Rule 9`)**:
  - If `Job 15` is still `queued`, hot-swap `Job 15` -> `a1_fwd64_v9.tar.gz` (`sha256=5d1819ebf3981c7ac680c884702de36144b0b20f1633f64f9fc78d965b4b3195`) via `/opt/start/tools/withdraw.sh 15 /workspace/a1_fwd64_v8.tar.gz` + `sandboxctl call train /workspace/a1_fwd64_v9.tar.gz` (preserving `14:41:18 UTC` queue age).
  - Pre-packed & preflighted (`10/10 PASS`) follow-on (`0 s` idle gap): `/workspace/a1_fwd64_all3_ab_v9.tar.gz` (`sha256=4b8ca72994e0d8b70ff8f89afe127ead65a43452b700888d2f9ae2d4b035b9df`, 200-step 4-arm ABBA across `130M`, `300M`, and `520M`).
