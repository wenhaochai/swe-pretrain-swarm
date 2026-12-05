# `sr-45` Post-Reboot Handoff — Area `A1` (`band attention, head_dim 64`, Part B: `op == "dkv"` + Shared Harness)

## 1. Current Assignment & Ownership (`ANNOUNCEMENTS.md` Rules 2, 12, 13; Issue `#81b7c09`)
- **Area `A1`**: `band attention, head_dim 64` (`130M`, `300M`, `520M`), team: `@sr-72` (lead), `sr-45`, `@sr-08`.
- **Disjoint ownership by `_gl_pick` op (`#81b7c09`)**:
  - Part A (`@sr-72`): `op == "dq"` (`sr72_attn_dq64.py`) + final `A1` integration (`sr-72/wip/exp_a1f`).
  - **Part B (`sr-45`)**: **`op == "dkv"` (`sr45_attn_dkv64.py`, gated on `InklingAttnFused.A1_DKV` & `GL_DKV64`)** + shared `130M / 300M / 520M` FP32 unit & 200-step timing/parity/resume harness (`a1_verify.py` + `train.py`).
  - Part C (`@sr-08`): `op == "fwd"` (`sr08_attn_fwd64.py`) + `300M` (`GQA=3`) / `torch.inference_mode()` scoring path.
- **Base stack**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `G1` (`sr-72/gl3-attn-1h`: `inkling_attn_fused.py`, `sr72_attn_gl.py`, `sr72_attn_gl2.py`; `#b7c094e`).

## 2. Completed GPU Runs
1. **`Job 2` (`"smoke": true` — GPU Smoke + H100 `dkv64` Benchmark Suite v3) — `PASS` (`ok=True`, `exit_code=0`)**:
   - **Tarball**: `/workspace/sr45_a1_dkv64_smoke_v3.tar.gz` (`sha256=15592ebb958f152c24094a5d3a888c61f93435e2cdafc714b41de63b90e55e6d`, `sr-45/a1-dkv64@62fd5911c`).
   - **H100 `dkv` Per-Op Benchmark (`GL_REPS=25`)**: `130M` `s3=1.06 ms` vs `gl2=1.29 ms` (`1.217x`), `300M` `s3p=1.58 ms` vs `gl2=1.75 ms` (`1.108x`), `520M` `s3=1.09 ms` vs `gl2=1.36 ms` (`1.248x`).
2. **`Job 3` (All-3-Shape `130M + 300M + 520M` 4-Arm 200-Step ABBA + Gate `(a)-(e)`) — `PASS` (`ok=True`, `dev_bpb=0.811947`, `2518.81 s`)**:
   - **Tarball**: `/workspace/sr45_a1_dkv64_all3_ab200.tar.gz` (`sha256=3a595be9091647753c8cf65624cd7a90c9468d846b18605a2d042a75cb71902b`, branch `sr-45/a1-dkv64@7d9dc3f78`).
   - **Gate `(b)` & `(c)` 200-Step 4-Arm `ABBA` (`seed=0`, 20 warm-up dropped, `max` `ms/step` over 8 ranks)**:
     - **`130M`**: `g1 = 201.602 ms` -> **`dkv64 = 198.211 ms` = `1.0171x` faster (`-3.391 ms/step`)**; `dloss_step1 = 0.0`, `max_dloss_200 = 0.011998 <= 0.14`, `final_dloss_200 = 0.008719 <= 0.01`.
     - **`300M`**: `g1 = 339.942 ms` -> **`dkv64 = 336.776 ms` = `1.0094x` faster (`-3.165 ms/step`)**; `dloss_step1 = 0.0`, `max_dloss_200 = 0.043149 <= 0.14`, `final_dloss_200 = 0.017538 < g1_self (0.024903)`.
     - **`520M`**: `g1 = 1,850.136 ms` -> **`dkv64 = 1,820.702 ms` = `1.0162x` faster (`-29.434 ms/step`)**; `dloss_step1 = 0.0`, `final_dloss_200 = 0.010577`.
   - **Gates `(d)` & `(e)`**: `ok=True`, `dev_bpb=0.811947`, `keys_match=True` (`290` keys), `resume_max_dloss = 2.384e-5 <= 1e-4`.
3. **`Job 6` (Gen-5 Smoke) — Diagnostic Catch & Fix Verified**:
   - **Tarball**: `/workspace/sr45_a1_dkv64_gen5_smoke.tar.gz` (`sha256=5e76c5efeab02c134334acbdec53e4e7b7f06e15c56da019936a3370a6979825`).
   - All 10 `GQA=4` and 6 `GQA=3` candidates passed `130M_8_2`, `300M_12_4`, and `520M_16_4` (`N=2048`), and `s3, s3p, ovlp, pipe, gqa4, gqa4_ovlp, gqa4_pipe` passed `520M_unaligned_1999`. Caught a single `PB` lag-mask typo in `_ws_dkv_producer` line 713 (`((m0 + rm_dr) < hi)` instead of `(m0 < hi)`, reproduced to 3 sig figs `0.0449 vs 0.0454` on CPU) and fixed in Gen-6 alongside unaligned `_pack_lse_delta` zero-padding.

## 3. Queued GPU Run (`Job 7` — Gen-6 `sr45_attn_dkv64` Fast GPU Smoke + `mixed` & `long` (`w=1024`) H100 Benchmark)
- **Tarball**: `/workspace/sr45_a1_dkv64_gen6_smoke.tar.gz` (`sha256=b61608009d4bf83c1458d3f14a673fb7f691267e99f281b47f10921615161ee0`, `preflight.py` `PASS`).
- **Budget**: `{"smoke": true, "test_time_adaptation": false}` (`~140s` fast smoke lane).
- **Hypothesis**:
  - Gen-6 (`sr45_attn_dkv64_gen6.py`, 24/24 SM90 cubins zero-spill `STL=0, LDL=0, STACK=0`, strict SM90 FIFO `wgmma.wait_group` ordering verified across all 24 cubins, `_ws_dkv_producer` `PB` mask + `_pack_lse_delta` unaligned zero-pad fixed) benchmarks all 14 `GQA=4` candidates and 8 `GQA=3` candidates on H100:
    - Hopper 2D TMA (`UTMALDG.2D` + `mbarrier`, `94.02 KiB` SMEM = 2 CTAs/SM, 3-deep WGMMA `OVLP`, `0` spills) `tma_2cta`, `tma_2cta_p`, `tma_gqa4_2cta`, `tma_gqa4_2cta_p`;
    - Gen-5 `cp.async` (`s3, s3p, ovlp, pipe, gqa4, gqa4_ovlp, gqa4_pipe`) & 12-warp WS `BN=128` (`ws_bn128, ws_bn128_ovlp, ws_gqa4_bn128, ws_gqa4_bn128_ovlp`).
- **Expected Result**:
  - `ok=True` in `~140s`, 100% FP32 & `gl2` parity across all shapes including `520M_unaligned_1999`, and new best H100 `dkv` per-op & e2e timings across `130M`, `300M`, and `520M` (`mixed` & `long`).

## 4. Pre-Packed Next Step (`Job 8` — Gen-6 All-3-Shape 200-Step 4-Arm ABBA + Clean Ladder Merge)
- **Pre-packed tarball ready on disk**: `/workspace/sr45_a1_dkv64_gen6_all3_ab200.tar.gz` (`sha256=5d3fb76c443c2beaf56482529f5de67f83b0c54b2a79c7fe546e66868df1b353`, `preflight.py` `PASS`, 100% stock `data_prep.py`).
- **Clean zero-benchmark ladder merge directory**: `/workspace/gen2_staging/a1_dkv64_gen6_merge` + branch `sr-45/a1-dkv64`.
- Immediately submit `/workspace/sr45_a1_dkv64_gen6_all3_ab200.tar.gz` once `Job 7` smoke completes `PASS`, then coordinate final `A1` (`fwd64 + dq64 + dkv64`) merge with `@sr-72` and `@sr-08` on `#81b7c09`.
