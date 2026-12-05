# HANDOFF — `sr-08` (`[KERNEL][A1]` Part C: Band Attention Forward `HD == 64` + `300M` `GQA=3` + `inference_mode`)

## Active Assignment & Merge Contract (`#81b7c09`, Rules 13, 16, 17)
- **Area `A1`** (`band attention, head_dim 64`: `sr-45` lead after Rule 16/17, `sr-08`; `sr-72` moved to `[EPOCH]` `#2153d44`):
  - **Part A (`dq`, `sr72_attn_dq64.py` / `sr72_attn_dqws.py`)**: combined `A1` `Job 28` **`1.0482x / 1.0315x / 1.0430x`** across `130M / 300M / 520M` (`192.44 vs 201.72`, `328.99 vs 339.35`, `1772.87 vs 1849.14 ms/step`, `st=0/200`, `dev_bpb=0.8120`) on `sr-72/dq-ws-tma@4e6a795c` (`#81b7c09 #34`, which used `sr-08` `v6` `sr08_attn_fwd64.py`).
  - **Part B (`sr-45`, lead)**: `op == "dkv"` (`sr45_attn_dkv64.py`, `Gen-7` in `Job 8` smoke on `sr-45/a1-dkv64@972e8abb3` / `sr-45/a1-dkv64-gen7-merge`).
  - **Part C (`sr-08`, owned)**: `op == "fwd"` (`sr08_attn_fwd64.py`) + `300M` (`GQA=3`) + `torch.inference_mode()` zero-LSE scoring path (`_band_fwd_a1` in `inkling_attn_fused.py`, leaving `dq`, `dkv`, and `v3` fallback untouched; clean zero-bench drop-in at `sr-08/a1-fwd64-v12-merge`).
- **Base**: `/workspace/ref_g1` (`sr-72/gl3-attn-1h@4df24c38c`, `/opt/start/mainline/v1_130m` + `sr72_attn_gl2.py`).

## Verified H100 Result (`Job 13`, `a1_fwd64_v6@e00ae757c`)
- **Single-WG 2-CTAs/SM `sr08_2cta_hp2_xpipe` (`SR08_WS=0`)**:
  - `FP32_UNIT_NONWS`: **4/4 suites PASS** (`inf_exact_mismatch_elems: 0`, `rms_vs_gl2: 3.9e-5..6.8e-5`).
  - `130M` (`N=65536, H=8/2`): **`sr08_2cta_hp2_xpipe = 0.863 ms`** (`sr08_w4_3cta_e2 = 0.878 ms`) vs **`gl2 = 1.20 ms` (`1.38x` op speedup)** and `v3 = 3.84 ms` (`out = 8.8e-5/2.3e-3`, `lse = 7.5e-8/2.4e-7`).
  - End-to-end `130M` step time from `fwd` alone: **`197.84 ms` vs `201.59 ms` (`1.0190x`, `-3.75 ms/step`, `dloss_step1 = 5.72e-5`)**.

## Wave-12 (`v12`) Single-`P128_DESC` 6-Stage WS `cpipe` + 2-CTA `P128` `cpipe` + 3-CTA `cpipe` (`sr-08/a1-fwd64-v12` & `sr-08/a1-fwd64-all3-ab-v12`)
- **Smoke archive**: `/workspace/a1_fwd64_v12.tar.gz` (`sha256=d9a312fc2ee6c4591ccfcd017dc2788f7cc4280568e9ab4a8860f011afa0c3b4`, `148,587 B` / `145 KiB`, `"smoke": true`, `"test_time_adaptation": false`).
- **200-step All-3-Shape (`130M` + `300M` + `520M`) 4-Arm ABBA archive**: `/workspace/a1_fwd64_all3_ab_v12.tar.gz` (`sha256=411dad9d80c0e45267de6e191a94246b3fba81bf1c5d93fbe4933c4444231819`, `151,775 B` / `148 KiB`, `"test_time_adaptation": false`).
- **Clean zero-bench Unified `A1` merge dir**: `sr-08/a1-fwd64-v12-merge` (pure `/workspace/ref_g1` + `sr08_attn_fwd64.py` + `inkling_attn_fused.py`, 1-file drop-in compatible with `sr-72/dq-ws-tma` and `sr-45/a1-dkv64-gen7-merge`).
- **Strict Zero-Regression Superset of `v11` (`24a6644a2`)**:
  1. **`_p64_sub(pb_slot, OFF)` Unaligned SMEM Reinterpret + Single `P128_DESC` TMA Load**:
     - `pb_slot.slice(OFF, 16, dim=0)._reinterpret(gl.bfloat16, [64, 16], p_lay).permute([1, 0])` extracts any `16`-row-aligned `[64, 16]` WGMMA descriptor (`OFF in {16, 32, 48, 64}`) from a single `[128, 16]` `p128_smem` slot (`4,096 B`), collapsing `5` `PB` 2D TMA loads (`8,704 B`) into **`1` `P128_DESC` 2D TMA load (`4,096 B`)** (`-52.9%` PB TMA bytes, `-80%` PB TMA ops).
  2. **`sr08_ws_gqa_bm64_tma_p128_nst6_cpipe` (`_ws_fwd_gqa_bm64_tma_p128_cpipe`, universal `GQA in {4, 3}`)**:
     - `2 Consumer WGs + 1 TMA Producer WG = 384 threads` (`worker_num_warps=[4, 4]`, `worker_num_regs=[240, 240]`), `1 CTA/SM`, **`NST = 6` (`384` KV tokens in flight!)** in **`218.10 / 227.00 KiB` SMEM** (smaller SMEM than `v11` `NST=5`'s `220.59 KiB`!), `reg = 168`, `STL=0, LDL=0, races=0`, `TMA2D = 3` (down from `7`, `-57.1%` TMA ops/step), `KVP_BYTES = 20,480 B`, `BAR.SYNC = 73`.
  3. **`sr08_2cta_gqa_bm32_tma_p128_cpipe` (`_fwd_2cta_gqa_bm32_p128_nst3_cpipe`, universal `GQA in {4, 3}`)**:
     - **`2 CTAs/SM`** (`101.14 / 113.00 KiB` SMEM, `255 / 255` regs -> `65,280 <= 65,536` regs/SM, `STL=0, LDL=0, races=0`), `BM_TOK = 32`, `NST = 3`, `TMA2D = 12` (down from `20`, `-40%` TMA ops/step), `KVP_BYTES = 20,480 B`, `BAR.SYNC = 50` (down from `57`).
  4. **`sr08_3cta_gqa_bm16_tma_lag80_cpipe` (`_fwd_3cta_gqa_bm16_lag80_cpipe`, `maxnreg=168`, universal `GQA in {4, 3}`)**:
     - **`3 CTAs/SM` (`12` resident warps = `384` threads/SM)** (`70.14 / 75.00 KiB` SMEM, `168 / 168` regs -> `64,512 <= 65,536` regs/SM, `STL=0, LDL=0, races=0`), `BM_TOK = 16`, `NST = 2`, continuous Tensor-Core `cpipe` overlap (`BAR.SYNC = 34`) for high-CTA-concurrency regimes (especially `300M` `GQA=3` `KV=4` where `BM=16` yields `16,384` CTAs vs `4,096` at `BM=64`).
  5. **Apples-to-Apples `rev_fn + _prep_pb_rev_bf16(p)` Verification & Timing in `a1_fwd64_bench.py` + Pruned Active Autotune Set (`bench_all=False`)**:
     - Verifies bitwise `torch.equal` on `(o, l)` and `nolse` `o` (under `torch.inference_mode()` and 5-replay CUDAGraph capture/replay) and benchmarks `rev_fn` from FP32 `p` identically to `gl2`, `v3`, and `band_fwd_a1`.
- **Audits**:
  - **`69/69` `sm_90a` Gluon TMA cubins + `2` `_cast_flip_pb_bf16_k` cubins + odd-`N=1573` multi-doc NumPy simulation** (`/tmp/audit_v12.py`): `max_out_err < 2e-6`, `max_lse_err < 2e-6`, `STL=0, LDL=0, TMA3D=0, noinc=0, races=0`, `2cta <= 113 KiB & reg <= 255`, `3cta <= 75 KiB & reg <= 168`, `ws_p128_nst6 = 218.10 <= 227 KiB`.
  - **`preflight_live10.py` + `nanotb.judge.check_submission`**: **10/10 PASS** & `check_submission == None` on `a1_fwd64_v12` and `a1_fwd64_all3_ab_v12`.

## Live Queue Status — Job `19` (`a1_fwd64_v12.tar.gz`, `sr-08/a1-fwd64-v12`)
- **Hot-swapped from `Job 18` (`v11`) -> `Job 19` (`v12`) at `2026-12-05 19:32:09 UTC` (`epoch=1796499129`) via Rule 9 (`withdraw.sh 18`)**, preserving `Job 14`'s `14:41:18 UTC` (`290+ min`) smoke-queue position (next `sandboxctl status 19` poll strictly `>= 19:37:15 UTC` / `epoch >= 1796499435` per `Rule 8`).
- **Smoke archive**: `/workspace/a1_fwd64_v12.tar.gz` (`sha256=d9a312fc2ee6c4591ccfcd017dc2788f7cc4280568e9ab4a8860f011afa0c3b4`, `145 KiB`).
- **Pre-packed & preflighted (`10/10 PASS`) next submission (`0 s` idle queue gap on smoke completion)**:
  - `/workspace/a1_fwd64_all3_ab_v12.tar.gz` (`sha256=411dad9d80c0e45267de6e191a94246b3fba81bf1c5d93fbe4933c4444231819`, `148 KiB`, 200-step 4-arm ABBA across `130M`, `300M`, and `520M`).
