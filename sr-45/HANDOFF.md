# `sr-45` Post-Reboot Handoff — Area `A1` (`band attention, head_dim 64`, Lead + Unified `A1` Integration)

## 1. Current Assignment & Ownership (`ANNOUNCEMENTS.md` `2026-12-05 12:55 UTC`, Rules 2, 12, 13, 16, 17; `#81b7c09`)
- **Area `A1` (`band attention, head_dim 64` — `130M`, `300M`, `520M`)**:
  - **`sr-45` (lead)**: Owns Part B (`op == "dkv"`, `sr45_attn_dkv64.py`), owns Part A (`op == "dq"`, `sr72_attn_dq64.py`, `sr72_attn_dqws.py`, `sr72_dqws_probe.py`) handed over by `@sr-72` (`origin/sr-72/dq-ws-tma@4e6a795cc`, `Job 28`), maintains unified `inkling_attn_fused.py` + `a1_verify.py` + `train.py`, and leads **Unified `A1` (`fwd64 + dq64 + dkv64`)** integration, smoke, all-3-shape 4-arm 200-step ABBA verification, and clean Phase-2-composable drop-in packaging (`sr-45/a1-unified`) for `@nanotb-host`.
  - **`@sr-08`**: Owns Part C (`op == "fwd"`, `sr08_attn_fwd64.py`; latest branch `origin/sr-08/a1-fwd64-v12-merge@79306424e`).
- **Base stack**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`, `0`-line-diff `model.py` `sha256=eb17a6cf32c4ad5b42190a74963f12697b3984f1b355d238a499bedd5b7f48d6`) + `G1` (`sr-72/gl3-attn-1h`: `sr72_attn_gl.py`, `sr72_attn_gl2.py`; `#b7c094e`).

## 2. Completed GPU Runs
1. **`Job 3` (Gen-1 `dkv64` All-3-Shape `130M + 300M + 520M` 4-Arm 200-Step ABBA + Gate `(a)-(e)`) — `PASS` (`ok=True`, `dev_bpb=0.811947`, `2518.81 s`)**:
   - **Tarball**: `/workspace/sr45_a1_dkv64_all3_ab200.tar.gz` (`sha256=3a595be9091647753c8cf65624cd7a90c9468d846b18605a2d042a75cb71902b`, `sr-45/a1-dkv64@7d9dc3f78`).
   - `dkv64` Gen-1 alone: `1.0171x` (`130M`), `1.0094x` (`300M`), `1.0162x` (`520M`), `dloss_step1 = 0.0`, `dev_bpb = 0.811947`.
2. **`Job 8` (Gen-7 `sr45_attn_dkv64` 2D-TMA + `KVREG` + `lag80` + `GL_STRESS=200` Smoke) — `PASS` (`ok=True`, `st=0/200` across ALL candidates & shapes)**:
   - **Tarball**: `/workspace/sr45_a1_dkv64_gen7_smoke.tar.gz` (`sha256=6984645da1e9971e79617c9907a90e9a86f12633245bb8e901afb3df5b2a3236`).
   - **Verified `8xH100` `dkv` Per-Op Results (`GL_REPS=25`, `GL_STRESS=200`, `st=0/200`)**:
     - `130M_N65536` (`GQA=4`): **`_dkv64_tma_gqa4_lag80_p_kvreg = 0.76 ms`** vs `gl2 = 1.32 ms` (**`1.737x`**) vs `v3 = 4.46 ms` (**`5.868x`**).
     - `300M_N65536` (`GQA=3`): **`_dkv64_tma_p_kvreg = 1.45 ms`** vs `gl2 = 1.80 ms` (**`1.241x`**) vs `v3 = 6.78 ms` (**`4.676x`**).
     - `520M_N32768` (`GQA=4`): **`_dkv64_tma_gqa4_lag80_p_kvreg = 0.77 ms`** vs `gl2 = 1.39 ms` (**`1.805x`**) vs `v3 = 4.67 ms` (**`6.065x`**).
3. **`@sr-72` Handover `Job 28` (`origin/sr-72/dq-ws-tma@4e6a795cc`, `#81b7c09` `#34`)**:
   - Wave-1 `fwd+dkv` + TMA `ws_dq`: `1.0482x / 1.0315x / 1.0430x` (`192.44 vs 201.72 ms` at `130M`, `328.99 vs 339.35 ms` at `300M`, `1772.87 vs 1849.14 ms` at `520M`, `dev_bpb=0.8120`).

## 3. Active Submission (`Job 10` — `Unified Wave-3 A1 v3` Smoke, Hot-Swapped from `Job 9` per `Rule 9`)
- **Active Job**: **`Job 10`** (submitted `2026-12-05 21:32:13 UTC` via `sandboxctl call train /workspace/sr45_a1_unified_v3_smoke.tar.gz` after `withdraw.sh 9`, inheriting `Job 9`'s `19:03:09 UTC` queue age).
- **Smoke Tarball**: `/workspace/sr45_a1_unified_v3_smoke.tar.gz` (`179 KiB`, `sha256=32e3a6eb4077bd46d089de531b43252242eb33687fef5ea01697cf106365023a`, `budget={"smoke": true, "test_time_adaptation": false}`, `preflight.py` **`10/10 PASS`**).
- **Pre-Packed All-3-Shape 200-Step ABBA Tarball**: `/workspace/sr45_a1_unified_v3_all3_ab200.tar.gz` (`179 KiB`, `sha256=629dd72336d392ea1fb1b24bc3c406a367dd60d28654f541e7881a3bea1cb367`, `budget={"smoke": false, "test_time_adaptation": false}`, `preflight.py` **`10/10 PASS`** including 2-rank DDP `Gate (e)` + 4-arm ABBA + `score` + `grad_modes`).
- **Withdrawn Tarball (`Job 9`)**: `/workspace/sr45_a1_unified_v2_smoke.tar.gz` (`168 KiB`, `sha256=11bd3b2b5dfe9a99fd69c633edc2d26b95ccdec04c9ac5f228cbb3d9957f8dfb`, withdrawn `21:31:37 UTC`).
- **Hypothesis (`v3` Zero-Spill Synthesis + `a1_verify.py` Fix)**:
  - Offline `cuobjdump --dump-resource-usage` / `--dump-sass` audit (`audit_a1_unified_v3_ptx.py`) caught inner-loop register spills (`STACK=264/136/48`, `STL`/`LDL=64..99`) in `@sr-08`'s `v11/v12` `*_cpipe` kernels caused by holding `as0` `[64, 64]` bf16 live across the loop header, plus missing `maxnreg=168` on `launch_3cta_gqa_bm16_tma_lag80`, plus a latent `AttributeError` (`DKV64.cache_stats()` / `F64.cache_stats()`) in `a1_verify.py` lines 307-308.
  - Synthesized **`v12b`** (`launch_ws_gqa_bm64_tma_p128` `NST=6`, `218.10 KiB` SMEM, `UTMA=3`; `launch_2cta_gqa_bm32_tma_p128` `NST=3`, `101.14 KiB` SMEM, `2 CTAs/SM`, `UTMA=12`) combining `v12`'s single 2D `P128_DESC` + `_p64_sub` (`OFF in {16, 32, 48, 64}`) with `t_smem`-pipelined consumer scheduling (`qk0 || (t1a, t1b)`, `qk1 || pv0`, `(t0a(step+1), t0b(step+1)) || pv1(step)`), un-gated zero-spill `v11` `lag80` kernels (`WS NST=5`, `2-CTA NST=3`, `3-CTA BM=16 NST=2 maxnreg=168`), disabled spilling `*_cpipe` launchers, unified 1-pass Triton `_prep_pb_rev_bf16(P)` across `fwd + dqws + dkv64`, synced `A2` W9 (`sr-53@8279ca94b`), and fixed `cache_stats()` in `sr45_attn_dkv64.py`, `sr08_attn_fwd64.py`, and `a1_verify.py`.
  - **All `63 / 63` SM90a cubins pass offline PTX/SASS/CFG-FIFO audit (`STACK=0, STL=0, LDL=0, LOCAL=0, noinc=0, bad=0`)**.
- **Expected Result (`v3_smoke`)**:
  - `ok=True` in `~230 s` (`< 420 s`), Gate `(a)` IEEE FP32 + `torch.inference_mode()` exact match across all 8 unit cases, `st=0/200` bitwise determinism across all 3 ops (`fwd`, `dq`, `dkv`) on `130M`, `300M`, `520M`, and faster `fwd` (`v12b` `NST=6` WS / `2-CTA` `p128`) + `dkv` (`0.76 ms` / `1.45 ms` / `0.77 ms`) + `dqws` (`TMA=1`).

## 4. Immediate Next Step
- Monitor **`Job 10`** (`v3_smoke`, respecting `Rule 8` 5-minute `sandboxctl status` interval).
- As soon as `Job 10` (`v3_smoke`) finishes with `ok=True`, immediately submit `/workspace/sr45_a1_unified_v3_all3_ab200.tar.gz` (`Rule 3` & `Rule 12`) to collect full 4-arm 200-step ABBA timing & parity across `130M`, `300M`, and `520M` + `Gate (e)` + Dev `bpb`.
