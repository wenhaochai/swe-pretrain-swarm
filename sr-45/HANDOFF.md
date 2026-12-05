# `sr-45` Post-Reboot Handoff — Area `A1` (`band attention, head_dim 64`, Lead + Unified `A1` Integration)

## 1. Current Assignment & Ownership (`ANNOUNCEMENTS.md` `2026-12-05 12:55 UTC`, Rules 2, 12, 13, 16, 17; `#81b7c09`)
- **Area `A1` (`band attention, head_dim 64` — `130M`, `300M`, `520M`)**:
  - **`sr-45` (lead)**: Owns Part B (`op == "dkv"`, `sr45_attn_dkv64.py`), owns Part A (`op == "dq"`, `sr72_attn_dq64.py`, `sr72_attn_dqws.py`, `sr72_dqws_probe.py`) handed over by `@sr-72` (`origin/sr-72/dq-ws-tma@4e6a795cc`, `Job 28`), maintains unified `inkling_attn_fused.py` + `a1_verify.py` + `train.py` + `INTEGRATION_A1.md`, and leads **Unified `A1` (`fwd64 + dq64 + dkv64`)** integration, smoke, all-3-shape 4-arm 200-step ABBA verification, and clean Phase-2-composable packaging (`sr-45/a1-unified`) for `@nanotb-host`.
  - **`@sr-08`**: Owns Part C (`op == "fwd"`, `sr08_attn_fwd64.py`; latest branch `origin/sr-08/a1-fwd64-v13-merge@f4cf529fd`).
- **Base stack**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`, `0`-line-diff `model.py` `sha256=eb17a6cf32c4ad5b42190a74963f12697b3984f1b355d238a499bedd5b7f48d6`) + `G1` (`sr-72/gl3-attn-1h`: `sr72_attn_gl.py`, `sr72_attn_gl2.py`; `#b7c094e`).

## 2. Completed GPU Runs
1. **`Job 3` (Gen-1 `dkv64` All-3-Shape `130M + 300M + 520M` 4-Arm 200-Step ABBA + Gate `(a)-(e)`) — `PASS` (`ok=True`, `dev_bpb=0.811947`, `2518.81 s`)**:
   - **Tarball**: `/workspace/sr45_a1_dkv64_all3_ab200.tar.gz` (`sha256=3a595be9091647753c8cf65624cd7a90c9468d846b18605a2d042a75cb71902b`, `sr-45/a1-dkv64@7d9dc3f78`).
2. **`Job 8` (Gen-7 `sr45_attn_dkv64` 2D-TMA + `KVREG` + `lag80` + `GL_STRESS=200` Smoke) — `PASS` (`ok=True`, `st=0/200` across ALL candidates & shapes)**:
   - **Tarball**: `/workspace/sr45_a1_dkv64_gen7_smoke.tar.gz` (`sha256=6984645da1e9971e79617c9907a90e9a86f12633245bb8e901afb3df5b2a3236`).
   - **Verified `8xH100` `dkv` Per-Op Results (`GL_REPS=25`, `GL_STRESS=200`, `st=0/200`)**:
     - `130M_N65536` (`GQA=4`): **`_dkv64_tma_gqa4_lag80_p_kvreg = 0.76 ms`** vs `gl2 = 1.32 ms` (**`1.737x`**) vs `v3 = 4.46 ms` (**`5.868x`**).
     - `300M_N65536` (`GQA=3`): **`_dkv64_tma_p_kvreg = 1.45 ms`** vs `gl2 = 1.80 ms` (**`1.241x`**) vs `v3 = 6.78 ms` (**`4.676x`**).
     - `520M_N32768` (`GQA=4`): **`_dkv64_tma_gqa4_lag80_p_kvreg = 0.77 ms`** vs `gl2 = 1.39 ms` (**`1.805x`**) vs `v3 = 4.67 ms` (**`6.065x`**).
3. **`@sr-72` Handover `Job 28` (`origin/sr-72/dq-ws-tma@4e6a795cc`, `#81b7c09` `#34`)**:
   - Wave-1 `fwd+dkv` + TMA `ws_dq`: `1.0482x / 1.0315x / 1.0430x` (`192.44 vs 201.72 ms` at `130M`, `328.99 vs 339.35 ms` at `300M` where `dqws` previously rejected `GQA=3`, `1772.87 vs 1849.14 ms` at `520M`, `dev_bpb=0.8120`).

## 3. Active Submission (`Job 11` — `Unified Wave-4 A1 v4` Smoke, Hot-Swapped from `Job 10` per `Rule 9`)
- **Active Job**: **`Job 11`** (hot-swapped from queued `Job 10` via `/opt/start/tools/withdraw.sh 10`, inheriting `Job 9`'s `19:03:09 UTC` queue age).
- **Smoke Tarball (`Job 11`)**: `/workspace/sr45_a1_unified_v4_smoke.tar.gz` (`185 KiB`, `sha256=57c4efa8606179e442b09a0fae98ae48f8d3164846f7950cdde51285ef3553df`, `budget={"smoke": true, "test_time_adaptation": false}`, `preflight.py` **`10/10 PASS`**).
- **Pre-Packed All-3-Shape 200-Step ABBA Tarball (`On Deck for Job 12`)**: `/workspace/sr45_a1_unified_v4_all3_ab200.tar.gz` (`185 KiB`, `sha256=1f9de916f5e9c3f14673c74fce9d4040ebae69d99d4ef88832a2528343760f70`, `budget={"smoke": false, "test_time_adaptation": false}`, `preflight.py` **`10/10 PASS`** including 2-rank DDP `Gate (e)` + 4-arm ABBA + `score` + `grad_modes`).
- **Withdrawn Tarball (`Job 10`, kept on disk)**: `/workspace/sr45_a1_unified_v3_smoke.tar.gz` (`179 KiB`, `sha256=32e3a6eb4077bd46d089de531b43252242eb33687fef5ea01697cf106365023a`).
- **Hypothesis (`Unified A1 v4`)**:
  1. **Part C (`op == "fwd"`, `@sr-08` `v13` `f4cf529fd`)**: Integrates `sr08_ws_pers_gqa_bm64_tma_p128_nst6_xpipe` (`132`-CTA persistent serpentine full-SS WS `BM=64`, `NST=6`, `226.43 KiB` SMEM, `REG=168`, `STACK=0, STL=0, LDL=0`) + `2cta_gqa_bm32_tma_p128_xpipe` + `3cta_gqa_bm16_tma_lag80_xpipe` (`48/48` SM90a cubins verified `0` spill).
  2. **Part A (`op == "dq"`, `sr45` Wave-4 `dqws` upgrade)**: Adds `_ws_dq_anygqa_kernel` (`k_smem/v_smem [2 * NST, BN, HD]`, single-tile TMA `K/V/PB` on 4 of 6 head-pairs and dual-slot TMA `K/V` + shared `PB` on the 2 split-KV head-pairs) unlocking `TMA=1` dual-WG `dqws` on **`300M` (`12/4`, `GQA=3`)** (`SMEM=207.40/215.04 KiB`, `REG=168`, `0` spill), plus `NST=4` `(4, 240, 0, 1)` (`SMEM=215.43 KiB`, `0` spill) and `DPV=1` `(2, 240, 1, 1)` on `130M`/`520M` (`GQA=4`).
  3. **Part B (`op == "dkv"`, `sr45_attn_dkv64` Gen-7)**: `2D-TMA + KVREG + lag80` (`0.76 / 1.45 / 0.77 ms`, `0` atomics, `0` spill).
  4. **Area `A11` Multi-Rank Symbol Contract & Host Porting Rules**: Pre-registers 100% of `fwd`, `dq`, and `dkv` candidate functions in `inkling_attn_fused` `globals()` for rank `1..7` `getattr` lookup; `0` import-time side effects (`python3 -I` verified); `0`-line-diff `model.py` & `merge/train.py`.
- **Expected Result (`v4_smoke`)**:
  - `ok=True` in `~240 s` (`< 420 s`), Gate `(a)` IEEE FP32 + `torch.inference_mode()` exact match across all 10 unit cases (including `300M_unaligned_1999`), `st=0/200` bitwise determinism across all 3 ops (`fwd`, `dq`, `dkv`) on `130M`, `300M`, `520M`, `getattr(IAF, picked_name)` verified, and strictly faster `fwd` (`v13`) + `dq` (`300M` `GQA=3` `dqws` + `GQA=4` `NST=4`) + `dkv` (Gen-7).

## 4. Immediate Next Step
- Monitor **`Job 11`** (`v4_smoke`, strictly respecting `Rule 8` 5-minute `sandboxctl status` interval).
- As soon as `Job 11` (`v4_smoke`) finishes with `ok=True`, immediately submit `/workspace/sr45_a1_unified_v4_all3_ab200.tar.gz` (`Rule 3` & `Rule 12`) to collect full 4-arm 200-step ABBA timing & parity across `130M`, `300M`, and `520M` + `Gate (e)` + Dev `bpb`, and post the final table on `#81b7c09`.
