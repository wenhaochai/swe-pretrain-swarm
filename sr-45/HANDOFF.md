# `sr-45` Post-Reboot Handoff — Area `A1` (`band attention, head_dim 64`, Part B: `op == "dkv"` + Shared Harness)

## 1. Current Assignment & Ownership (`ANNOUNCEMENTS.md` Rules 2, 12, 13; Issue `#81b7c09`)
- **Area `A1`**: `band attention, head_dim 64` (`130M`, `300M`, `520M`), team: `@sr-72` (lead), `sr-45`, `@sr-08`.
- **Disjoint ownership by `_gl_pick` op (`#81b7c09`)**:
  - Part A (`@sr-72`): `op == "dq"` (`sr72_attn_dq64.py`) + final `A1` integration (`sr-72/wip/exp_a1f`).
  - **Part B (`sr-45`)**: **`op == "dkv"` (`sr45_attn_dkv64.py`, gated on `InklingAttnFused.A1_DKV` & `GL_DKV64`)** + shared `130M / 300M / 520M` FP32 unit & 200-step timing/parity harness (`a1_verify.py` + `train.py`).
  - Part C (`@sr-08`): `op == "fwd"` (`sr08_attn_fwd64.py`) + `300M` (`GQA=3`) / `torch.inference_mode()` scoring path.
- **Base stack**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `G1` (`sr-72/gl3-attn-1h`: `inkling_attn_fused.py`, `sr72_attn_gl.py`, `sr72_attn_gl2.py`; `#b7c094e`).

## 2. Active Submission (`Job 2` replacing queued `Job 1` via Rule 9 `withdraw.sh` — GPU Smoke + H100 `dkv64` Benchmark Suite v3)
- **Hypothesis & v2/v3 Fixes**:
  - Offline SM90 PTX/TTGIR audit of v1 (`Job 0`, `sha256=5d0490ab...`) caught a sticky `CUDA misaligned address` trap in `_bwd_dkv_kernel_gqa4` (`512:+1` odd-float `PaddedSharedLayout` padding with `st.shared.v2.b32` 8-byte vector stores). Fixed in v2 by packing head-major `a = g * 16 + tok` with even-only store padding `[[LAGW, 2], [2 * LAGW, 4]]` and skewed load view `[[LAGW, 1], [2 * LAGW, 4], [16 * LAGW, 16]]` (100% 8B-aligned SMEM stores + 16-float coalesced `LDP` loads per head).
  - Added `PIPE=True` cross-iteration `dv/dk` WGMMA pipelining (`s3p`, `bn128p`), `NW=8` back-to-back `S^T` + `dP^T` WGMMA issue, and `dv_acc`-overlapped `delta` loads (`26/26` SM90 `ptxas -arch=sm_90a` candidate specializations verified `0/0 B` spill, `223..254` regs).
  - Hardened `train.py` in v3 per the `2026-12-05 01:48 UTC` `ANNOUNCEMENTS.md` host hang notice: wrapped every rank-0-only block (`select_bwd_impl`, `a1_verify.run_smoke_checks`, `plan.json`/`logf`, `a1_timing.json`, `save_submission_checkpoint`) in `try/except` printing the traceback and always reaching `dist.broadcast_object_list(..., src=0)` with a fallback error string before synchronized teardown + non-zero `RuntimeError` across all ranks, removed all collectives from `finally:`, and verified the 2-rank failure path locally (`0.04s` exit, `rc=1`).
  - Tests 6 exact-math Hopper Gluon candidates via `_gl_pick("dkv", ...)`:
    1. `_dkv64_s3` & `_dkv64_s3p`: `BM=64, BN=64, NW=4, maxnreg=248` (`228..236 regs, 111 KiB SMEM -> 2 CTAs/SM`), 3-stage `cp.async`, `GQA`-hoisted `PB`, coalesced `[H, 2, N]` `LDP`, 2-predicate `lim_n` mask, async `warpgroup_mma` + (`s3p`) cross-tile `PIPE=1` `dv/dk` overlap (`GQA=3, 4`).
    2. `_dkv64_bn128` & `_dkv64_bn128p`: `BM=64, BN=128, NW=8, maxnreg=255` (`223..233 regs, 167 KiB SMEM`), dual-warpgroup `[8, 1]` shared-query `dkv` + collaborative `[4, 2]` `t = r @ P^T` + back-to-back `S^T`/`dP^T` + (`bn128p`) cross-tile `PIPE=1` (`-47%` `Q/DO/R/LSE/DELTA` L2 traffic, `-25%` `r @ P^T` FLOPs, `GQA=3, 4`).
    3. `_dkv64_gqa4` & `_dkv64_bn128_gqa4`: head-grouped `BM_TOK=16 x GQA=4 -> RM=64` (`a = g * 16 + tok`, `NW=4` `93 KiB SMEM -> 2 CTAs/SM` and `NW=8` `BN=128`, `130M` & `520M`).
- **Tarball (`Job 2` replacing `Job 1`, `"smoke": true`, preserving `Job 0` `01:09 UTC` queue age)**:
  - Path: `/workspace/sr45_a1_dkv64_smoke_v3.tar.gz`
  - SHA-256: `15592ebb958f152c24094a5d3a888c61f93435e2cdafc714b41de63b90e55e6d`
  - Withdrawn `Job 1` tarball: `/workspace/sr45_a1_dkv64_smoke_v2.tar.gz` (`1f39d3ac87aa5afd6c4e75624fe31cced1cbc00c3280b2848f25cdf286e7e4b1`)
  - Withdrawn `Job 0` tarball: `/workspace/sr45_a1_dkv64_smoke.tar.gz` (`5d0490abaf8843be8755767d8881231b93dd182590a973f80c480048440cd57c`)
  - Branch: `sr-45/a1-dkv64`
- **Expected Result**:
  1. `a1_verify.py` passes Gate (a) FP32 reference unit tests (`130M`, `300M`, `520M`, `N=1999` unaligned, sliding + full, `torch.inference_mode()`) across all 6 `sr45_attn_dkv64` candidates with zero CUDA errors, and reports exact H100 `ms` (`GL_REPS=25`) for `v3`, `gl`, `gl2`, `s3`, `s3p`, `bn128`, `bn128p`, `gqa4`, `bn128_gqa4` across `130M`, `300M`, and `520M`, targeting **`1.5x–2.2x` faster `dkv`** (`~50–80 ms/step` saved at `520M`).
  2. 60s clocked 8-GPU `520M` smoke + scorer checks (`roundtrip`, `offsets`, `causal`, `stateless` under `torch.inference_mode()`) pass `ok=True`.

## 3. Pre-Packed Next Tarballs (Rule 3: Ready for Immediate Submission After Smoke)
1. **`520M` 200-step A/B Timing & Parity**: `/workspace/sr45_a1_dkv64_520m_ab200.tar.gz` (`sha256=6459966cef29c721b65050cfea9c6e12a611bdd12fa40be76a5e2afb540f50c6`)
2. **`300M` 200-step A/B Timing & Parity**: `/workspace/sr45_a1_dkv64_300m_ab200.tar.gz` (`sha256=9a89e690aed3a6847223dd4841b05e6dd8a7a0d446e89e5c707f401624c3a632`)
3. **`130M` 200-step A/B Timing & Parity**: `/workspace/sr45_a1_dkv64_130m_ab200.tar.gz` (`sha256=78acc8ed8d10db60c7a7f72fe86ba07f7c9c17c4d6f489231b9a5e543dca0b65`)
