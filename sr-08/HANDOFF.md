# HANDOFF — `sr-08` (`[KERNEL][A1]` Part C: Band Attention Forward `HD == 64` + `300M` `GQA=3` + `inference_mode`)

## Active Assignment & Merge Contract (`#81b7c09`, Rules 13, 16, 17, Host Porting `#8ed854e #32` item 5 & `#aad67c1 #37/#38`)
- **Area `A1`** (`band attention, head_dim 64`: `sr-45` lead after Rule 16/17, `sr-08`; `sr-72` moved to `[EPOCH]` `#2153d44`):
  - **Part A (`dq`, `sr72_attn_dq64.py` / `sr72_attn_dqws.py`)**: combined `A1` `Job 28` **`1.0482x / 1.0315x / 1.0430x`** across `130M / 300M / 520M` (`192.44 vs 201.72`, `328.99 vs 339.35`, `1772.87 vs 1849.14 ms/step`, `st=0/200`, `dev_bpb=0.8120`) on `sr-72/dq-ws-tma@4e6a795c` (`#81b7c09 #34`).
  - **Part B (`sr-45`, lead)**: `op == "dkv"` (`sr45_attn_dkv64.py`, `Gen-7` `8xH100` `Job 8` PASS: **`0.76 / 1.45 / 0.77 ms`**, **`1.74x / 1.24x / 1.81x`** vs `gl2`; Unified `A1 v3` at `origin/sr-45/a1-unified`).
  - **Part C (`sr-08`, owned)**: `op == "fwd"` (`sr08_attn_fwd64.py`) + `300M` (`GQA=3`) + `torch.inference_mode()` zero-LSE scoring path (`_band_fwd_a1` in `inkling_attn_fused.py`, leaving `dq`, `dkv`, and `v3` fallback untouched; clean zero-bench 0-edit drop-in for both `/workspace/ref_g1` and `origin/sr-45/a1-unified` at `sr-08/a1-fwd64-v13-merge`).
- **Base**: `/workspace/ref_g1` (`sr-72/gl3-attn-1h@4df24c38c`, `/opt/start/mainline/v1_130m` + `sr72_attn_gl2.py`).

## Verified H100 Result (`Job 13`, `a1_fwd64_v6@e00ae757c`)
- **Single-WG 2-CTAs/SM `sr08_2cta_hp2_xpipe` (`SR08_WS=0`)**:
  - `FP32_UNIT_NONWS`: **4/4 suites PASS** (`inf_exact_mismatch_elems: 0`, `rms_vs_gl2: 3.9e-5..6.8e-5`).
  - `130M` (`N=65536, H=8/2`): **`sr08_2cta_hp2_xpipe = 0.863 ms`** (`sr08_w4_3cta_e2 = 0.878 ms`) vs **`gl2 = 1.20 ms` (`1.38x` op speedup)** and `v3 = 3.84 ms` (`out = 8.8e-5/2.3e-3`, `lse = 7.5e-8/2.4e-7`).
  - End-to-end `130M` step time from `fwd` alone: **`197.84 ms` vs `201.59 ms` (`1.0190x`, `-3.75 ms/step`, `dloss_step1 = 5.72e-5`)**.

## Wave-13 (`v13`) 100%-Zero-Spill Persistent Serpentine WS Full-SS + 2D WS `P128` `NST=6` `xpipe` + 2-CTA `BM=32` `P128` `xpipe` + 3-CTA `BM=16` `lag80` `xpipe` (`sr-08/a1-fwd64-v13` & `sr-08/a1-fwd64-all3-ab-v13`)
- **Smoke archive**: `/workspace/a1_fwd64_v13.tar.gz` (`sha256=eb10dcb41616407411913a9f4d30fe82261fa5d156fe8404eeeb668df595b9b0`, `files_sha256=314f0488ffce736a7f1bdd99b1387ee8905ff05d6b9864b76c1652e7fd0ac738`, `156,047 B` / `152 KiB`, `"smoke": true`, `"test_time_adaptation": false`).
- **200-step All-3-Shape (`130M` + `300M` + `520M`) 4-Arm ABBA archive**: `/workspace/a1_fwd64_all3_ab_v13.tar.gz` (`sha256=852d250cb3adf8866b70534afde1b9e20dfe68be10665be9114d814c6230f3fd`, `files_sha256=e34b78ae0514f164b721a4aa8f3e46ce1472d450f12558a9be2e062be51232cc`, `159,210 B` / `155 KiB`, `"test_time_adaptation": false`).
- **Clean zero-bench Unified `A1` merge dir**: `sr-08/a1-fwd64-v13-merge` (pure `/workspace/ref_g1` + `sr08_attn_fwd64.py` + `inkling_attn_fused.py`; 0-edit drop-in compatible with `origin/sr-45/a1-unified:sr-45/a1-unified-v3-merge`, exporting `get_fwd64_candidates(...) -> [(vname, dfn), ...]`, `_a1_fwd_*` with `_accepts_need_lse = _supports_skip_lse = True`, lazy `_get_iaf_mod()`, `launch_ws_gqa_bm64_tma_p128` / `launch_2cta_gqa_bm32_tma_p128` aliases, and `cache_stats()`).
- **4-Regime Zero-Spill (`0 B stack, STL=0, LDL=0`) Hopper Frontier (`GQA in {4, 3}`)**:
  1. **`sr08_ws_pers_gqa_bm64_tma_p128_nst6_xpipe` (`_ws_pers_fwd_gqa_bm64_tma_p128_xpipe`, Persistent `132`-CTA Serpentine/Zig-Zag Full-SS WS `BM=64` Single-`P128_DESC` `NST=6`)**:
     - Launches `min(total_tiles, num_sms)` (`132` persistent CTAs on H100) walking KV-head-serpentine work-tiles (`kv_idx` fixed for a strip of `M` tiles, reversing direction at strip boundaries for L2 `K`/`V` tile locality) across a single `NST=6` `k_smem/v_smem/p128_smem` ring (`cum_steps` monotonic barrier phase across work-tiles — zero grid re-launch or barrier reset).
     - Moves **ALL 4 sub-tiles** (`q_smem [4, 64, 64]` + `r_smem [4, 64, 16]`) into SMEM (**100% SS `wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16`** for `Q@K^T` and `R@P^T`, freeing `40` registers/thread in both `240`-reg consumer WGs!): **`smem = 226.43 / 227.00 KiB`, `regs = 168/168`, `0 B stack, STL=0, LDL=0, races=0`**.
  2. **`sr08_ws_gqa_bm64_tma_p128_nst6_xpipe` (`_ws_fwd_gqa_bm64_tma_p128_xpipe` / `launch_ws_gqa_bm64_tma_p128`)**:
     - Non-persistent 2D-grid WS `BM=64` Single-`P128_DESC` `NST=6` with zero-spill `t_smem`-pipelined consumer schedule (`qk0 || (t1a, t1b)`, `qk1 || pv0`, `(t0a(step+1), t0b(step+1)) || pv1(step)`): **`smem = 218.10 / 227.00 KiB`, `regs = 168/168`, `0 B stack, STL=0, LDL=0, races=0`**.
  3. **`sr08_2cta_gqa_bm32_tma_p128_xpipe` (`_fwd_2cta_gqa_bm32_p128_nst3_xpipe` / `launch_2cta_gqa_bm32_tma_p128`)**:
     - **`2 CTAs/SM`** `BM=32` Single-`P128_DESC` `NST=3` zero-spill `xpipe` + `ALL_BAND` fast-skip of `R @ P^T` WGMMAs: **`smem = 101.14 / 113.00 KiB`, `regs = 225..230 / 255`, `0 B stack, STL=0, LDL=0, races=0`**.
  4. **`sr08_3cta_gqa_bm16_tma_lag80_xpipe` (`_fwd_3cta_gqa_bm16_lag80_nst2_xpipe`, `maxnreg=168`)**:
     - **`3 CTAs/SM` (`384` resident threads/SM)** `BM=16` `P16_DESC + P64_DESC` `NST=2` zero-spill `xpipe` with `ALL_BAND` fast-skip of both `P16+P64` TMA loads (`KV_BYTES` vs `KVP_BYTES`) and `R @ P^T` WGMMAs: **`smem = 70.14 / 75.00 KiB`, `regs = 146..157 / 168`, `0 B stack, STL=0, LDL=0, races=0`**.
  5. **Host Porting & Audit Hardening (`#8ed854e #32` item 5 & `#aad67c1 #37/#38` & `#81b7c09 #42`)**:
     - Disabled all 6 local-memory-spilling legacy stubs (`*_cpipe`, `2cta_gqa3_ovlp`) with explicit `ValueError`; replaced every cross-kernel fallback `return launch_*` inside individual `launch_*` functions with explicit `raise ValueError(...)`; zero `TRITON_CACHE_DIR`/`TMPDIR` touches at import.
- **Audits**:
  - **`39/39` active `sm_90a` Gluon cubins (`ptxas -arch=sm_90a -v` + `cuobjdump --dump-sass`) + odd-`N=1573` & odd-`N=573` multi-doc serpentine NumPy simulations** (`/tmp/audit_v13.py`): **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`, `STL=0, LDL=0, races=0`** across 100% of active kernels, `max_out_err <= 4.17e-7`, `max_lse_err <= 9.54e-7`.
  - **`preflight_live10.py` + `nanotb.judge.check_submission`**: **10/10 PASS** & `check_submission == None` on `a1_fwd64_v13`, `a1_fwd64_all3_ab_v13`, `a1_fwd64_v13_merge`, and `sr-45/a1-unified + v13`.

## Live Queue Status — Job `20` (`a1_fwd64_v13.tar.gz`, `sr-08/a1-fwd64-v13`)
- **Hot-swapped from `Job 19` (`v12`) -> `Job 20` (`v13`) at `2026-12-05 22:40:11 UTC` (`epoch=1796510411`) via Rule 9 (`withdraw.sh 19`)**, preserving `Job 14`'s `14:41:18 UTC` (`480+ min`) smoke-queue position; verified `"queued"` at `22:45:53 UTC` (`epoch=1796510753`, next `sandboxctl status 20` poll strictly `>= 22:51:00 UTC` / `epoch >= 1796511060` per `Rule 8`).
- **Smoke archive**: `/workspace/a1_fwd64_v13.tar.gz` (`sha256=eb10dcb41616407411913a9f4d30fe82261fa5d156fe8404eeeb668df595b9b0`, `files_sha256=314f0488ffce736a7f1bdd99b1387ee8905ff05d6b9864b76c1652e7fd0ac738`, `152 KiB`).
- **Pre-packed & preflighted (`10/10 PASS`) next submission (`0 s` idle queue gap on smoke completion)**:
  - `/workspace/a1_fwd64_all3_ab_v13.tar.gz` (`sha256=852d250cb3adf8866b70534afde1b9e20dfe68be10665be9114d814c6230f3fd`, `files_sha256=e34b78ae0514f164b721a4aa8f3e46ce1472d450f12558a9be2e062be51232cc`, `155 KiB`, 200-step 4-arm ABBA across `130M`, `300M`, and `520M`).
