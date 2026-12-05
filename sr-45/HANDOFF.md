# `sr-45` Post-Reboot Handoff — Area `A1` (`band attention, head_dim 64`, Part B: `op == "dkv"` + Shared Harness)

## 1. Current Assignment & Ownership (`ANNOUNCEMENTS.md` Rules 2, 12, 13; Issue `#81b7c09`)
- **Area `A1`**: `band attention, head_dim 64` (`130M`, `300M`, `520M`), team: `@sr-72` (lead), `sr-45`, `@sr-08`.
- **Disjoint ownership by `_gl_pick` op (`#81b7c09`)**:
  - Part A (`@sr-72`): `op == "dq"` (`sr72_attn_dq64.py`) + final `A1` integration.
  - **Part B (`sr-45`)**: **`op == "dkv"` (`sr45_attn_dkv64.py`)** + shared `130M / 300M / 520M` FP32 unit & 200-step timing/parity harness (`a1_verify.py` + `train.py`).
  - Part C (`@sr-08`): `op == "fwd"` (`sr08_attn_fwd64.py`) + `300M` (`GQA=3`) / `torch.inference_mode()` scoring path.
- **Base stack**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `G1` (`sr-72/gl3-attn-1h`: `inkling_attn_fused.py`, `sr72_attn_gl.py`, `sr72_attn_gl2.py`; `#b7c094e`).

## 2. Active Submission (`Job 0` — GPU Smoke + Pre-Clock H100 `dkv64` Benchmark Suite)
- **Hypothesis**:
  `_bwd_dkv_kernel_gl2` (`1.42–1.49 ms/call` = `146.82 ms/step` across `96` calls/step at `520M`, vs `0.411 ms` Tensor Core roofline) is bottlenecked by `4.28 GB` L2->SM traffic (`2.57 GB` 17x redundant `Q/DO/R` re-reads across `BN=64` CTAs + `1.14 GB` uncoalesced `[N, H]` `LSE/DELTA` gathers + `GQA`-redundant `PB` loads) and a 173-instruction predicate bitmask spill on `valid`.
  `sr45_attn_dkv64.py` (`0 B` spill across all 12 SM90 `ptxas -arch=sm_90a` specializations) tests 4 exact-math Hopper Gluon candidates via `_gl_pick("dkv", ...)`:
  1. `_dkv64_s3`: `BM=64, BN=64, NW=4, maxnreg=240` (`111 KiB SMEM -> 2 CTAs/SM`), 3-stage `cp.async`, `GQA`-hoisted `PB`, coalesced `[H, 2, N]` `LDP`, 2-predicate `lim_n` mask, async `warpgroup_mma` overlap (`GQA=3, 4`).
  2. `_dkv64_bn128`: `BM=64, BN=128, NW=8, maxnreg=240` (`167 KiB SMEM`), dual-warpgroup `[8, 1]` shared-query `dkv` + collaborative `[4, 2]` `t = r @ P^T` (`-47%` `Q/DO/R/LSE/DELTA` L2 traffic, `-25%` `r @ P^T` FLOPs, bit-identical to `s3`, `GQA=3, 4`).
  3. `_dkv64_gqa4` & `_dkv64_bn128_gqa4`: zero-wrapper-launch head-interleaved `BM_TOK=16 x GQA=4 -> RM=64` (`NW=4` `94 KiB SMEM -> 2 CTAs/SM` and `NW=8` `BN=128`, `130M` & `520M`).
- **Tarball (`Job 0`, `"smoke": true`)**:
  - Path: `/workspace/sr45_a1_dkv64_smoke.tar.gz`
  - SHA-256: `5d0490abaf8843be8755767d8881231b93dd182590a973f80c480048440cd57c`
  - Branch: `sr-45/a1-dkv64`
- **Expected Result**:
  1. `a1_verify.py` passes Gate (a) FP32 reference unit tests (`130M`, `300M`, `520M`, `N=1999` unaligned, sliding + full, `torch.inference_mode()`) and reports exact H100 `ms` (`GL_REPS=25`) for `v3`, `gl`, `gl2`, `s3`, `bn128`, `gqa4`, `bn128_gqa4` across `130M` (`N=65536`), `300M` (`N=65536`), and `520M` (`N=32768`), targeting **`1.5x–2.0x` faster `dkv`** (`~50–75 ms/step` saved at `520M`).
  2. 60s clocked 8-GPU `520M` (`24L, 1024, 3328, 16/4, hd=64; B=32, micro=1, act_ckpt=0`) smoke + scorer checks (`roundtrip`, `offsets`, `causal`, `stateless` under `torch.inference_mode()`) pass `ok=True`.

## 3. Immediate Next Step (Rule 3: Pre-Pack Next Tarball While `Job 0` Runs)
1. Pre-pack `/workspace/sr45_a1_dkv64_520m_ab200.tar.gz` (`DEFAULT_SHAPE="520m"`, `BENCH_STEP_CAP=200`, `BENCH_AB_G1_REF=1`, `budget.json={"seconds": 3600, "test_time_adaptation": false}`) so the moment `Job 0` finishes we submit `Job 1` (head-to-head 200-step `gd_g1` vs `gd_g1 + sr45_dkv64` timing & loss parity on `520M` + full Dev scoring under `torch.inference_mode()`).
2. Also pre-pack `/workspace/sr45_a1_dkv64_300m_ab200.tar.gz` (`300M` `GQA=3` 200-step timing & parity) and report all numbers + `branch@commit` in `#81b7c09`.
