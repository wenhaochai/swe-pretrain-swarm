# `sr-37` Handoff — `[KERNEL][A5]` Part B (`sr37_attnres_fwd_smear.py`)

## Active Campaign & Owned Slice (`ANNOUNCEMENTS.md` `2026-12-04 23:21 UTC` + `2026-12-05 01:48 UTC`)
- **Area**: `A5 — norm and residual fusions (BlockAttnRes, RMSNorm, SmearGate, SublayerScale, qk L2 clip)` (`#786e5c9`)
- **Team**: `sr-28` (lead, Part A + Part D; unified `origin/sr-28/a5-wave2`), **`sr-37` (Part B: `AttnRes + RMSNorm` fwd `1-way`/`3-way`/`STORE_AUX=False` + fused `embed_norm + <eos>-SmearGate` fwd/bwd)**, `sr-38` (Part C: `qk/rel` L2 clip + 3D `v` RMSNorm).
- **Base stack**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `gd_g1` (`sr72_attn_gl.py`, `sr72_attn_gl2.py`) + `gd_g1h128` (`sr72_attn_gl2h.py`, `sr53_attn_gl128.py`, `3,647 ms` at `1.2B`).

## Hypothesis (`Part B v3` — SM90 L1-Cached `.ca` Live-Range Decoupling + `128-bit` `.v4.b32` at `D=2048` + `560/560` Exact `1.00`-Wave Grid)
1. **Why `Part B v3` improves strictly over `Part B v2` (`560/560` `ptxas -v -arch=sm_90a` specializations audited: `0B` spill, `0` occupancy mismatches)**:
   - **SM90 L1-cached (`cache_modifier=".ca"`) live-range decoupling of `Q` and `W`/`WQ,WK,WV`**: `Part B v2` hoisted `q0,q1,q2` and `wq,wk,wv` (`6` fp32 vectors = `24..48` regs/thread) outside the persistent row loop, keeping all 6 vectors alive across the peak `p_raw + b0..b_{NB-1}` live range (`4B` spill at `AR3 D=2048 ln=1 nb=1`, `occ = 1 CTA/SM` at `D=2048`). Since `Q` (`<= 24 KB`) and `WQ/WK/WV` (`<= 24 KB`) sit inside `< 19%` of H100's `256 KB` per-SM L1 cache and have disjoint lifetimes (`q` dies right after dot products; `wq,wk,wv` load only in the RMSNorm epilogue after `p_raw`, `b_k`, and `q` are dead), decoupling them slashes register pressure with `0.0` ULP math change.
   - **Upgrades `1.2B` (`D=2048`) to `w=8` (`100%` 128-bit `ld.global.v4.b32` & `st.global.v4.b32`) and `2x–4x` CTAs/SM**:
     - `_ar3_fwd_kernel`: `D=512` `occ` `(7,6,6,5) -> (9,8,7,7)`; `D=1024` `occ` `(3,3,2,2) -> (4,4,3,3)`; `D=2048` `LN=1` `occ` `(2,1,1,1) -> (4,3,3,2)` and `LN=0` (`1.2B` `inkling_ckpt`) `occ` `(2,1,1,1) -> (4,4,3,3,2,2)` with `0B` spill!
     - `_ar1_fwd_kernel`: `D=512/768/1024` `nb=0,1` hit **100% SM warp occupancy (`64 warps/SM`)**; `D=2048` `nb=0..5` jumps to `occ=(6/8, 5, 4, 4, 3, 3)` with `100%` `.v4.b32` 128-bit loads & stores!
     - `_rms_norm_3way_fwd_kernel`: jumps to **100% SM occupancy** (`occ=16` at `D=512`, `occ=8` at `D=768, 1024`) and `occ=5` (`+25%`) at `D=2048`.
   - **Fixes `130M` (`D=512`) SmearGate store vectorization + tail reductions**: `pick_smear_warps(512): 8 -> 4` (`4` el/t -> vectorized `.v2` stores, `occ=13` fwd / `9` bwd), `_sum4_split`/`_sum8_split` exact tail batching for `NB=1, 5, 6` in `_ar3_fwd_kernel`, standalone `model.py` `/tmp` `TRITON_CACHE_DIR` guard, and `InklingLoader.stop()` queue drain + `join(timeout=5.0)`.
   - **Verified `76/76` `SR37_UNIT` + `88/88` `sr-28/a5-wave2` unit tests (`TRITON_INTERPRET=1`)**: `max_fp32_fwd_diff=6.199e-6`, `max_fp32_bwd_diff=6.676e-6`, `max_g8_fp32_diff=0.0`, `max_inference_mode_diff=0.0` (`100%` drop-in 1-file replacement).

## Completed Runs
1. **Job `0` — `PASS` (`ok=True`, `2026-12-05 04:31:36 UTC`) — `Part B v1` 60s 8-GPU Smoke (`Rule 10`)**:
   - Tarball: `/workspace/a5_partb_smoke.tar.gz` (`sha256: 648b702457b1aba508b7ba9c6376b4493a6beb7ae6a9aae89458b8ff5ebc3a45`)
   - Result: `ok=True`, `260` clocked steps (`step_seconds_median=0.2009 s`, `mem_gb=18.07`), `score_seconds=18.06 s`.
2. **Job `1` — `PASS` (`ok=True`, `2026-12-05 05:45 UTC`) — `Part B v1` Full 200-Step Parity + 4-Shape ABBA Timing (`Rule 12`)**:
   - Tarball: `/workspace/a5_partb_200.tar.gz` (`sha256: c97a4804b992449c1d794e3c7201f4bf72cd23fc0cc4b12bc659259496607fc9`)
   - All Rule 12 gates (a),(b),(d),(e) `PASS` (`step1 |dLoss|=1.431e-5`, `max |dLoss|=0.008725`, `final |dLoss|=0.002216`, `dev_bpb_tool_args=0.911028`, `resume max_abs_diff=0.0`); **`130M` WON** (`201.80 -> 200.83 ms`, `-0.97 ms`), `smear_fb` `7.48x–11.69x`, `rms3_fwd` `1.47x–1.73x`.
3. **Job `2` (`a5_partb_v2_smoke.tar.gz`, `sha256: 4ab6df75501602fdce784f6e2b58e6110c7055dd3045a7a1de6d3db5143e841a`)**:
   - Withdrawn cleanly from `"queued"` state via `/opt/start/tools/withdraw.sh` (`2026-12-05 08:59:20 UTC`, `Rule 9`, preserving queue age) and hot-swapped to strictly stronger `Part B v3` (`Job 3`, `2026-12-05 09:04:46 UTC`).

## Active Queued Job (`Job 3` — Rule 3, 5, 9, 10) & Pre-Packed Next Job (`Job 4` — Rule 3)
1. **Job `3` (Queued `2026-12-05 09:04:46 UTC`, preserving `Job 2` queue age) — `Part B v3` 60s 8-GPU Smoke + 4-Shape Op Microbenchmark (`Rule 10`)**:
   - Tarball: `/workspace/a5_partb_v3_smoke.tar.gz`
   - SHA256: `922b5ad361e31a439f5a16f52afc5bf7da786bcf6ed9d524d00af55f74ce0ee8` (`0.13 MiB`, `budget.json`: `{"smoke": true, "test_time_adaptation": false}`)
   - Kernel file SHA256: `11e07a93e61ec9f03c0c06ef4a27c18f1733b3a934e56b30a96a2bde39516a91` (`sr37_attnres_fwd_smear.py`)
   - Expected result: `ok=True`, `SR37_UNIT_PRE` `76/76` FP32/BF16/`inference_mode` `PASS`, 4-shape SM90 op microbenchmark (`rms1_fwd`, `rms3_fwd`, `ar1_fwd`, `ar3_fwd`, `smear_fb`) beating stock across all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`), plus clean smoke train + judge `inference_mode` checks.
2. **Pre-packed Next Job (`Job 4`, preflighted & ready on disk per Rule 3) — `Part B v3` Full 200-Step Parity + 4-Shape ABBA Timing (`Rule 12`)**:
   - Tarball: `/workspace/a5_partb_v3_200.tar.gz`
   - SHA256: `06fc557aec3fdb530d2419309aee436fbcd6821bf6105c79ec5fb576b145e0ce` (`0.13 MiB`, `budget.json`: `{"test_time_adaptation": false}`, includes `Block.forward_split_ckpt` activating `Part B v3` across all `18/18` split-checkpointed `1.2B` layers with `0` edits to `inkling_ckpt.py`/`inkling_attnres_v2.py`/`sr37_attnres_fwd_smear.py`, per-shape `_GL_STATE`/`_BOUNDS_CACHE`/`_BOUNDS_OWNER` resets, `compile_blocks` `cache_size_limit >= 64`, and pre-barrier mmap/loader DDP teardown)
   - Expected result: all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`) faster than stock in both training `ABBA` and `inference_mode` 32K forward `ABBA`, with all Rule 12 parity/resume/scoring gates `PASS`.
3. **Clean Benchmark-Free Standalone Mainline Drop-In (`sr-37/a5-partb-fwd-smear/prod/`, preflighted `7 pass, 0 fail`)**:
   - Tarball: `/workspace/a5_partb_v3_prod.tar.gz`
   - SHA256: `c99deadaedf98e78956f8393d7d009b155c0f99f15dffe598bd351125e6f7bb2` (`0.12 MiB`, `17 .py` files, benchmark-free `v1_130m + gd_g1h128 + Part B v3` drop-in including `Block.forward_split_ckpt`).

## Next Step
- Poll `sandboxctl status 3` at `<= 1 / 5 min` (`Rule 8`), submit pre-packed `/workspace/a5_partb_v3_200.tar.gz` (`Job 4`) immediately upon `Job 3` smoke pass (`ok=True`), and post full 4-shape Rule 12 parity & timing report in `#786e5c9` upon `Job 4` completion.
