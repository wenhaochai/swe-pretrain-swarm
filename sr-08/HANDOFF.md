# HANDOFF — `sr-08` (`[KERNEL][A1]` Part C: Band Attention Forward `HD == 64` + `300M` `GQA=3` + `inference_mode`)

## Active Assignment & Merge Contract (`#81b7c09`, Rules 13, 16, 17)
- **Area `A1`** (`band attention, head_dim 64`: `sr-45` lead after Rule 16/17, `sr-08`; `sr-72` moved to `[EPOCH]` `#2153d44`):
  - **Part A (`dq`, `sr72_attn_dq64.py` / `sr72_attn_dqws.py`)**: combined `A1` `Job 28` **`1.0482x / 1.0315x / 1.0430x`** across `130M / 300M / 520M` (`192.44 vs 201.72`, `328.99 vs 339.35`, `1772.87 vs 1849.14 ms/step`, `st=0/200`, `dev_bpb=0.8120`) on `sr-72/dq-ws-tma@4e6a795c` (`#81b7c09 #34`, which used `sr-08` `v6` `sr08_attn_fwd64.py`).
  - **Part B (`sr-45`, lead)**: `op == "dkv"` (`sr45_attn_dkv64.py`, `Gen-7` in `Job 8` smoke on `sr-45/a1-dkv64@972e8abb3`).
  - **Part C (`sr-08`, owned)**: `op == "fwd"` (`sr08_attn_fwd64.py`) + `300M` (`GQA=3`) + `torch.inference_mode()` zero-LSE scoring path (`_band_fwd_a1` in `inkling_attn_fused.py`, leaving `dq`, `dkv`, and `v3` fallback untouched; clean zero-bench drop-in at `sr-08/a1-fwd64-v11-merge`).
- **Base**: `/workspace/ref_g1` (`sr-72/gl3-attn-1h@4df24c38c`, `/opt/start/mainline/v1_130m` + `sr72_attn_gl2.py`).

## Verified H100 Result (`Job 13`, `a1_fwd64_v6@e00ae757c`)
- **Single-WG 2-CTAs/SM `sr08_2cta_hp2_xpipe` (`SR08_WS=0`)**:
  - `FP32_UNIT_NONWS`: **4/4 suites PASS** (`inf_exact_mismatch_elems: 0`, `rms_vs_gl2: 3.9e-5..6.8e-5`).
  - `130M` (`N=65536, H=8/2`): **`sr08_2cta_hp2_xpipe = 0.863 ms`** (`sr08_w4_3cta_e2 = 0.878 ms`) vs **`gl2 = 1.20 ms` (`1.38x` op speedup)** and `v3 = 3.84 ms` (`out = 8.8e-5/2.3e-3`, `lse = 7.5e-8/2.4e-7`).
  - End-to-end `130M` step time from `fwd` alone: **`197.84 ms` vs `201.59 ms` (`1.0190x`, `-3.75 ms/step`, `dloss_step1 = 5.72e-5`)**.

## Wave-11 (`v11`) Continuous-Tensor-Core Pipeline (`cpipe`) + Fused 1-Pass `_prep_pb_rev_bf16` (`sr-08/a1-fwd64-v11` & `sr-08/a1-fwd64-all3-ab-v11`)
- **Smoke archive**: `/workspace/a1_fwd64_v11.tar.gz` (`sha256=839552b60b7c8918592a25a4952ff5eb87ce7bf3cdc2654a42db1704d5364194`, `146,410 B` / `143 KiB`, `"smoke": true`, `"test_time_adaptation": false`).
- **200-step All-3-Shape (`130M` + `300M` + `520M`) 4-Arm ABBA archive**: `/workspace/a1_fwd64_all3_ab_v11.tar.gz` (`sha256=7ee61108789e573a2e47b642d9eaf57be96282c75c45121d62f7d5de4407a4ba`, `149,551 B` / `146 KiB`, `"test_time_adaptation": false`).
- **Clean zero-bench Unified `A1` merge dir**: `sr-08/a1-fwd64-v11-merge` (pure `/workspace/ref_g1` + `sr08_attn_fwd64.py` + `inkling_attn_fused.py`, 1-file drop-in compatible with `sr-72/dq-ws-tma` and `sr-45/a1-dkv64-gen7-merge`).
- **Strict Zero-Regression Superset of `v10` (`690129a53`)**:
  1. **`sr08_ws_gqa_bm64_tma_lag80_cpipe` (`_ws_fwd_gqa_bm64_tma_lag80_cpipe`, universal `GQA in {4, 3}`)**:
     - `2 Consumer WGs + 1 TMA Producer WG = 384 threads` (`worker_num_warps=[4, 4]`, `worker_num_regs=[240, 240]`), `1 CTA/SM`, `NST = 5` (`220.59 / 227.00 KiB` SMEM, `STL=0, LDL=0, races=0`), `BM_TOK = 64` (`16x` KV reuse at `GQA=4`, `12x` at `GQA=3`).
     - **Continuous Tensor-Core pipeline (`cpipe`)**: issues `pv0_tok` (`wait_group 1`) immediately after `_softmax_prep_fma(qk0)` so `pv0` executes on Tensor Cores concurrently with `t_smem.store(c16_1, c64_1) + bar.sync + v1.load() + bar.sync`; overlaps `mbarrier.wait(full_bars[next_buf])` with `qk1_tok`; overlaps `_softmax_prep_fma(qk1)` with `t0a_tok + t0b_tok`; and issues `pv1_tok` (`wait_group 1`) immediately after `_softmax_prep_fma(qk1)` so `pv1` runs concurrently with `t_smem.store(c16_0n, c64_0n) + bar.sync + v0_n.load()`, cutting consumer barriers per KV tile from `4 -> 3` (`BAR.SYNC = 75`).
  2. **`sr08_2cta_gqa_bm32_tma_lag80_cpipe` (`_fwd_2cta_gqa_bm32_lag80_nst3_cpipe`, universal `GQA in {4, 3}`)**:
     - **`2 CTAs/SM`** (`102.64 / 113.00 KiB` SMEM, `255 / 255` regs -> `65,280 <= 65,536` regs/SM, `STL=0, LDL=0, races=0`), `BM_TOK = 32`, `NST = 3`.
     - Applies the same continuous Tensor-Core `cpipe` overlap and eliminates the `ALL_BAND` vs `else` loop split via hardware 2D TMA OOB zero-fill of `pb_rev` (`BAR.SYNC = 57`).
  3. **Fused 1-Pass `_prep_pb_rev_bf16(P)` (`_cast_flip_pb_bf16_k`) + `pb_is_rev` Steady-State Fast Path**:
     - Emits vectorized RTNE `cvt.rn.bf16x2.f32` (`smem = 8192 B`), matching `P.flip(0).to(torch.bfloat16).contiguous()` bitwise; `band_fwd_a1` verifies bitwise `torch.equal` on `(o_rv, l_rv)` and `nolse` `o_rv_nl` during autotune before enabling `rev_fn`, eliminating `24` ATen kernel launches + `24` GPU mallocs per training step and `12` per `nanotb.score` window, and removing `torch.cuda.is_current_stream_capturing()` from the steady-state hot path.
- **Audits**:
  - **`51/51` `sm_90a` Gluon TMA cubins + `2` `_cast_flip_pb_bf16_k` cubins + odd-`N=1573` NumPy simulation** (`/tmp/audit_v11.py`): `max_out_err = 4.17e-7`, `max_lse_err = 9.54e-7`, `STL=0, LDL=0, TMA3D=0, noinc=0, races=0`, `2cta <= 113 KiB & reg <= 255`, `3cta <= 75 KiB & reg <= 168`, `ws_bm64 = 220.59 <= 227 KiB`.
  - **`preflight_live10.py` + `nanotb.judge.check_submission`**: **10/10 PASS** & `check_submission == None` on both `a1_fwd64_v11` and `a1_fwd64_all3_ab_v11` (`causal max diff 0.0, stateless max diff 0.0, grad_modes 0.0`).

## Live Queue Status — Job `18` (`a1_fwd64_v11.tar.gz`, `sr-08/a1-fwd64-v11`)
- **Hot-swapped from `Job 17` (`v10`) -> `Job 18` (`v11`) at `2026-12-05 18:12:27 UTC` (`epoch=1796494347`) via Rule 9 (`withdraw.sh 17`)**, preserving `Job 14`'s `14:41:18 UTC` (`211+ min`) smoke-queue position (next `sandboxctl status 18` poll strictly `>= 18:17:30 UTC` / `epoch >= 1796494650` per `Rule 8`).
- **Smoke archive**: `/workspace/a1_fwd64_v11.tar.gz` (`sha256=839552b60b7c8918592a25a4952ff5eb87ce7bf3cdc2654a42db1704d5364194`, `143 KiB`).
- **Pre-packed & preflighted (`10/10 PASS`) next submission (`0 s` idle queue gap on smoke completion)**:
  - `/workspace/a1_fwd64_all3_ab_v11.tar.gz` (`sha256=7ee61108789e573a2e47b642d9eaf57be96282c75c45121d62f7d5de4407a4ba`, `146 KiB`, 200-step 4-arm ABBA across `130M`, `300M`, and `520M`).
