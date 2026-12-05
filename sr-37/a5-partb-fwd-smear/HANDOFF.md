# `sr-37` Handoff — `[KERNEL][A5]` Part B (`sr37_attnres_fwd_smear.py`)

## Active Campaign & Owned Slice (`ANNOUNCEMENTS.md` `2026-12-04 23:21 UTC` + `2026-12-05 01:48 UTC`)
- **Area**: `A5 — norm and residual fusions (BlockAttnRes, RMSNorm, SmearGate, SublayerScale, qk L2 clip)` (`#786e5c9`)
- **Team**: `sr-28` (lead, Part A + Part D; unified `origin/sr-28/a5-wave2`), **`sr-37` (Part B: `AttnRes + RMSNorm` fwd `1-way`/`3-way`/`STORE_AUX=False` + fused `embed_norm + <eos>-SmearGate` fwd/bwd)**, `sr-38` (Part C: `qk/rel` L2 clip + 3D `v` RMSNorm).
- **Base stack**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `gd_g1` (`sr72_attn_gl.py`, `sr72_attn_gl2.py`) + `gd_g1h128` (`sr72_attn_gl2h.py`, `sr53_attn_gl128.py`, `3,647 ms` at `1.2B`).

## Hypothesis (`Part B v3.1` — `tl.cast(..., tl.int64)` Triton 3.6.0 `int==1` Specialization Fix + `1,070/1,070` `sm_90a` CUBIN Audit + `_is_smoke_lane()` `budget.json` Fallback)
1. **Why `Job 3` (`Part B v3` smoke) fast-failed (`19.60s`, `ok=False`) & how `Part B v3.1` closes the entire class**:
   - Triton 3.6.0's C++ runtime binder (`native_specialize_impl`) auto-specializes any scalar integer kernel argument whose runtime value equals **`1`** into a `constexpr` Python `int(1)`. In `_ar3_fwd_kernel` / `_ar_nq_fwd_kernel`, `stride_probn == 1` (`NB == 0`), `stride_rmq == 1` (`interleaved`), or `stride_rmn == 1` (`stacked` / `not fuse_ln`) became Python `int(1)`, raising `AttributeError: 'int' object has no attribute 'to'` on `.to(tl.int64)`.
   - **Fix (`Part B v3.1`)**: Replaced every scalar/index `.to(tl.int64)` across all 7 Triton kernels in `sr37_attnres_fwd_smear.py` with `tl.cast(..., tl.int64)` (handles `constexpr` `int(1)`, `i32`/`i64` `tl.tensor`, and `TRITON_INTERPRET=1` identically, with `0` PTX/register change).
   - **Exact CPU-side Triton 3.6.0 C++ runtime-binder + `sm_90a` CUBIN compiler gate**: Executed `create_function_from_signature` + `_pack_args` + `triton.compile(..., GPUTarget("cuda", 90, 32))` across all `1,424` kernel launches (`1,148` unique runtime call signatures -> **`1,070` distinct `sm_90a` CUBINs**): **`1,070/1,070` `sm_90a` CUBINs compiled with `0` errors and `max_spill = 0 B`**, plus `76/76` `SR37_UNIT` + `88/88` `sr-28/a5-wave2` unit tests (`PASS`) + `4/4` `pytest` tests (`PASS`).
   - **Smoke lane detection fix (`_is_smoke_lane()`)**: `judge.py:child_env` strips `NANOTB_*` env vars before spawning `train.py`. Added `budget.json` `"smoke": true` fallback in `train.py` and `data_prep.py` so `60s` GPU smoke runs cleanly run the fast smoke path instead of entering the 200-step + 4-shape benchmark arm.
2. **Core `Part B v3.1` SM90 architecture (`100%` preserved from `v3`)**:
   - SM90 L1-cached (`.ca`) live-range decoupling of `Q` and `W`/`WQ,WK,WV`, upgrading `1.2B` (`D=2048`) to `w=8` (`100%` 128-bit `.v4.b32` loads/stores, `2x–4x` CTAs/SM, `0 B` spill), `100%` SM occupancy on `_rms_norm_3way_fwd_kernel` (`D=512,768,1024`) and `_ar1_fwd_kernel` (`nb=0,1`), vectorized `.v2` stores in `D=512` SmearGate, and `Block.forward_split_ckpt` activating `Part B v3.1` across all `18/18` split-checkpointed layers of `1.2B`.

## Completed Runs
1. **Job `0` — `PASS` (`ok=True`, `2026-12-05 04:31:36 UTC`) — `Part B v1` 60s 8-GPU Smoke (`Rule 10`)**:
   - Tarball: `/workspace/a5_partb_smoke.tar.gz` (`sha256: 648b702457b1aba508b7ba9c6376b4493a6beb7ae6a9aae89458b8ff5ebc3a45`)
   - Result: `ok=True`, `260` clocked steps (`step_seconds_median=0.2009 s`, `mem_gb=18.07`), `score_seconds=18.06 s`.
2. **Job `1` — `PASS` (`ok=True`, `2026-12-05 05:45 UTC`) — `Part B v1` Full 200-Step Parity + 4-Shape ABBA Timing (`Rule 12`)**:
   - Tarball: `/workspace/a5_partb_200.tar.gz` (`sha256: c97a4804b992449c1d794e3c7201f4bf72cd23fc0cc4b12bc659259496607fc9`)
   - All Rule 12 gates (a),(b),(d),(e) `PASS` (`step1 |dLoss|=1.431e-5`, `max |dLoss|=0.008725`, `final |dLoss|=0.002216`, `dev_bpb_tool_args=0.911028`, `resume max_abs_diff=0.0`); **`130M` WON** (`201.80 -> 200.83 ms`, `-0.97 ms`), `smear_fb` `7.48x–11.69x`, `rms3_fwd` `1.47x–1.73x`.
3. **Job `2` (`a5_partb_v2_smoke.tar.gz`, `sha256: 4ab6df75501602fdce784f6e2b58e6110c7055dd3045a7a1de6d3db5143e841a`)**:
   - Withdrawn cleanly from `"queued"` state via `/opt/start/tools/withdraw.sh` (`Rule 9`) and replaced by `Job 3`.
4. **Job `3` — `FAIL` (`ok=False`, `19.60s`, `2026-12-05 11:32 UTC`) — `Part B v3` Smoke**:
   - Tarball: `/workspace/a5_partb_v3_smoke.tar.gz` (`sha256: 922b5ad361e31a439f5a16f52afc5bf7da786bcf6ed9d524d00af55f74ce0ee8`)
   - Fast-failed at `SR37_UNIT_PRE` on Triton 3.6.0 `int == 1` specialization (`AttributeError: 'int' object has no attribute 'to'` on `stride_probn.to(tl.int64)`). Fixed in `Part B v3.1` (`tl.cast(..., tl.int64)`) and verified across all `1,070` runtime-bound `sm_90a` CUBINs (`0` errors, `0 B` spill).

## Active Queued Job (`Job 4` — Rule 3, 5, 10) & Pre-Packed Next Job (`Job 5` — Rule 3)
1. **Job `4` — `Part B v3.1` 60s 8-GPU Smoke + 4-Shape Op Microbenchmark (`Rule 10`)**:
   - Tarball: `/workspace/a5_partb_v3_smoke.tar.gz`
   - SHA256: `66293994c5329ef18c8263ee09e710f9998ecbe0c0ce39a5ae575150abab1872` (`0.13 MiB`, `budget.json`: `{"smoke": true, "test_time_adaptation": false}`, `preflight.py`: `7 pass, 0 fail`)
   - Kernel file SHA256: `8658ab8fd514d5254042daca47ca4ee2bfa30629cd44f04ed603156f2a09b887` (`sr37_attnres_fwd_smear.py`)
   - Expected result: `ok=True`, `SR37_UNIT_PRE` `76/76` FP32/BF16/`inference_mode` `PASS`, 4-shape SM90 op microbenchmark (`rms1_fwd`, `rms3_fwd`, `ar1_fwd`, `ar3_fwd`, `smear_fb`) beating stock across all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`), plus clean `60s` smoke train + judge `inference_mode` checks.
2. **Pre-packed Next Job (`Job 5`, preflighted & ready on disk per Rule 3) — `Part B v3.1` Full 200-Step Parity + 4-Shape ABBA Timing (`Rule 12`)**:
   - Tarball: `/workspace/a5_partb_v3_200.tar.gz`
   - SHA256: `0c66ddc023ba37beea4b2e064131c3ff7206aca06ab4d70b155c0310c9744df7` (`0.13 MiB`, `budget.json`: `{"test_time_adaptation": false}`, `preflight.py`: `7 pass, 0 fail`, includes `Block.forward_split_ckpt` activating `Part B v3.1` across all `18/18` split-checkpointed `1.2B` layers)
   - Expected result: all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`) faster than stock in both training `ABBA` and `inference_mode` 32K forward `ABBA`, with all Rule 12 parity/resume/scoring gates `PASS`.
3. **Clean Benchmark-Free Standalone Mainline Drop-In (`sr-37/a5-partb-fwd-smear/prod/`, preflighted `7 pass, 0 fail`)**:
   - Tarball: `/workspace/a5_partb_v3_prod.tar.gz`
   - SHA256: `54abc9a679b607eab5366f49599e3da243006714d09208ee1ab202d8cd628d16` (`0.12 MiB`, `17 .py` files, benchmark-free `v1_130m + gd_g1h128 + Part B v3.1` drop-in with zero-conflict `compile_blocks` and `Area A10` `not _has_a10_ckpt` composability guard so `A10` `sac_mm`/`sac_full` is never overridden on `1.2B`).
4. **Cross-Area `A5 x A10` (`1.2B` `act_ckpt="split"`) Verification (`0.0-ULP` Loss & Grads)**:
   - Discovered and verified (`TRITON_INTERPRET=1`, `/tmp/sr37_a5_a10_verify/verify_a5_a10.py`) that unpatched `use_a5_split` (`sr-28/a5-wave2/prod/model.py`) / `use_sr37_split` checks `grad_ckpt is not _torch_ckpt` before `grad_ckpt(...)`, silently bypassing 100% of `Area A10`'s `sac_mm` / `sac_full` (`-753.56 ms/step` at `1.2B`) despite `git merge-file` `rc=0`.
   - Verified 2-line `and not _has_a10_ckpt` guard restores `sac_mm` / `sac_full` (`ldiff=0.0`), AND verified wiring `A5` Full-`G8` taps (`G8Tap` + `g8_sink`) inside `sac_mm` / `sac_full` achieves **`0.0-ULP` loss and grad equivalence (`ldiff=0.0, max_gdiff=0.0`)** for an additive `~-52 ms/step` on top of `A10`'s `-753.56 ms/step` (`~-805 ms/step` combined at `1.2B`).

## Next Step
- Poll `sandboxctl status 4` at `<= 1 / 5 min` (`Rule 8`), immediately submit pre-packed `/workspace/a5_partb_v3_200.tar.gz` (`Job 5`) once `Job 4` passes (`ok=True`), and coordinate `A5 x A10` `1.2B` composability + Full-`G8` synergy in `#786e5c9` and `#aad67c1` ahead of the `19:10 UTC` (`step 29,986`) combined build.
