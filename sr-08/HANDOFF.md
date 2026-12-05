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

## Wave-10 (`v10`) Warp-Specialized Packed-GQA `BM=64` Cross-WG Telescoping `lag80` + High-Occupancy Suite (`sr-08/a1-fwd64-v10` & `sr-08/a1-fwd64-all3-ab-v10`)
- **Smoke archive**: `/workspace/a1_fwd64_v10.tar.gz` (`sha256=d09153d2d6fa0bc70de5205f0d19c996dae58ba5e5e7f9fe346c6fd0cc38c719`, `141 KiB`, `"smoke": true`, `"test_time_adaptation": false`).
- **200-step All-3-Shape (`130M` + `300M` + `520M`) 4-Arm ABBA archive**: `/workspace/a1_fwd64_all3_ab_v10.tar.gz` (`sha256=e8189c0b6bde31d463e01f837bf171b4a97a0b12aa607e4a717ebb723e33a3b6`, `144 KiB`, `"test_time_adaptation": false`).
- **Strict Zero-Regression Superset of `v9` (`99cffcbb1`), Adding Universal `GQA in {4, 3}` Warp-Specialized `BM=64` Cross-WG Telescoping `lag80` (`sr08_ws_gqa_bm64_tma_lag80`)**:
  1. **`sr08_ws_gqa_bm64_tma_lag80` (`_ws_fwd_gqa_bm64_tma_lag80`, universal `GQA in {4, 3}`)**:
     - **Architecture**: `2 Consumer WGs + 1 Dedicated TMA Producer WG = 384 threads` (`worker_num_warps=[4, 4]`, **`worker_num_regs=[240, 240]`**, `setmaxnreg=[..., inc 240, inc 240, ...]`), `1 CTA/SM`, **`NST = 5` ring buffer** (`220.59 / 227.00 KiB` SMEM, **`STL=0, LDL=0, races=0`**), `BM_TOK = 64` (**`16x`** `KV` reuse at `GQA=4` and **`12x`** `KV` reuse at `GQA=3`), zero new `_block_bounds` calls (reuses cached `(64, 64)` `kv_lo`).
     - **`300M` (`GQA=3`) breakthrough**: replaces `16` warps (`512` threads) at `128..160` regs (`_ws_fwd_gqa3_3wg_tma_xpipe`) with **`12` warps (`384` threads) at `240` regs**, eliminating consumer register pressure while keeping full `BM=64` `12x` KV reuse and dedicated 5-stage TMA producer prefetch.
     - **Cross-WG Telescoping `PB` (`p16_smem [NST, 16, DR]` + `p64_smem [4 * NST, 64, DR]`)**: `5` 2D TMA ops (`p_base = REL - 1 - (m0 - n0 + 64)`, `p_base + {16, 32, 48, 64}`) serve all 4 query sub-tiles (`s0..s3`) across both consumer WGs (`KVP_BYTES = 25,088 B` = **`-48.9%`** TMA bytes vs `2cta_hp2` and **`-40.2%`** vs `2cta_bm32_lag80`, plus `-23.8%` `t_smem` STS writes vs `ws_gqa4_tma_xpipe`).
     - **Branch-free 3-way async pipeline**: 2D TMA hardware zero-fills OOB rows (`< 0` and `>= REL`) of `pb_rev = pb.flip(0).contiguous()`, enabling a single branch-free loop (`qk0 || t1a + t1b`, `qk1 || pv0`, `t0a_n + t0b_n || pv1`) across all sliding and full-32K layers with `STL=0, LDL=0`.
  2. **Retains all `v9` + `v8` + `v7` + `v6` pure-TMA & single-WG runners**: `sr08_2cta_gqa_bm32_tma_lag80` (`2 CTAs/SM`, `NST=3`), `sr08_3cta_gqa_bm16_tma_lag80` (`3 CTAs/SM`), `sr08_ws_gqa4_tma_xpipe`, `sr08_ws_gqa3_3wg_tma_xpipe`, `sr08_2cta_hp2_tma_nst3`, `sr08_2cta_gqa3_tma_xpipe`, `sr08_3cta_hp1_tma_xpipe`, and verified `sr08_2cta_hp2_xpipe` (`0.863 ms`).
- **Audits**:
  - **`39/39` `sm_90a` cubins + odd-`N=1573` multi-doc NumPy cross-WG telescoping simulation** (`/tmp/audit_v10.py`): `max_out_err = 4.17e-7`, `max_lse_err = 9.54e-7`, `STL=0, LDL=0, TMA3D=0, noinc=0, races=0`, `2cta <= 113 KiB`, `3cta <= 75 KiB & reg <= 168`, `ws_bm64 = 220.59 <= 227 KiB`.
  - **`preflight_live10.py` + `nanotb.judge.check_submission`**: **10/10 PASS** & `check_submission == None` on both `a1_fwd64_v10` and `a1_fwd64_all3_ab_v10`.

## Live Queue Status — Job `17` (`a1_fwd64_v10.tar.gz`, `sr-08/a1-fwd64-v10`)
- **Hot-swapped from `Job 16` (`v9`) -> `Job 17` (`v10`) at `2026-12-05 17:24:59 UTC` (`epoch=1796491499`) via Rule 9 (`withdraw.sh 16`)**, preserving `Job 14`'s `14:41:18 UTC` (`163+ min`) smoke-queue position (next `sandboxctl status 17` poll strictly `>= 17:30:10 UTC` / `epoch >= 1796491810` per `Rule 8`).
- **Smoke archive**: `/workspace/a1_fwd64_v10.tar.gz` (`sha256=d09153d2d6fa0bc70de5205f0d19c996dae58ba5e5e7f9fe346c6fd0cc38c719`, `141 KiB`).
- **Expected H100 result**: `sr08_ws_gqa_bm64_tma_lag80` and `sr08_2cta_gqa_bm32_tma_lag80` benchmarked head-to-head across `130M`, `300M` (`GQA=3`), and `520M` (`0.72..0.82 ms` target on `130M`, `<= 0.90 ms` on `300M`), `0/200` `GL_STRESS` bitwise mismatches, `SMOKE ok` (`causal=0.0, stateless=0.0`).
- **Pre-packed & preflighted (`10/10 PASS`) next submission (`0 s` idle queue gap on smoke completion)**:
  - `/workspace/a1_fwd64_all3_ab_v10.tar.gz` (`sha256=e8189c0b6bde31d463e01f837bf171b4a97a0b12aa607e4a717ebb723e33a3b6`, `144 KiB`, 200-step 4-arm ABBA across `130M`, `300M`, and `520M`).
