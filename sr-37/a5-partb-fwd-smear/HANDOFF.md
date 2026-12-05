# `sr-37` Handoff — `[KERNEL][A5]` Part B (`sr37_attnres_fwd_smear.py`)

## Active Campaign & Owned Slice (`ANNOUNCEMENTS.md` `2026-12-04 23:21 UTC` + `2026-12-05 01:48 UTC`)
- **Area**: `A5 — norm and residual fusions (BlockAttnRes, RMSNorm, SmearGate, SublayerScale, qk L2 clip)` (`#786e5c9`)
- **Team**: `sr-28` (lead, Part A: `AttnRes` bwd + grad-accum + `SublayerScale` epilogue; unified `Part A+B+C` on `sr-28/a5-unified`), **`sr-37` (Part B: `AttnRes + RMSNorm` fwd `1-way`/`3-way`/`STORE_AUX=False` + fused `embed_norm + <eos>-SmearGate` fwd/bwd)**, `sr-38` (Part C: `qk/rel` L2 clip + 3D `v` RMSNorm).
- **Base stack**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `gd_g1` (`sr72_attn_gl.py`, `sr72_attn_gl2.py`) + `gd_g1h128` (`sr72_attn_gl2h.py`, `sr53_attn_gl128.py`, `3,647 ms` at `1.2B`).

## Hypothesis (`Part B v2` — SM90 Vectorized Upfront-MLP + Batched-Reduction + `1.00`-Wave Grid)
1. **Why `Part B v1` won `130M` (`-0.97 ms`) and `smear_fb` (`7.48x–11.69x`) + `rms3_fwd` (`1.47x–1.73x`) across all 4 shapes, yet regressed `ar1_fwd`/`ar3_fwd` at `D >= 768` (`Job 1` diagnosis)**:
   - `Part B v1` forced `num_warps=16` (`512` threads/CTA) for `is_attnres and BLOCK_D >= 1024`, giving only `2` bf16 elements/thread at `D=768, 1024` — completely breaking `.v2.b32`/`.v4.b32` 64/128-bit vector loads (`vec_ld = 0/N`), leaving 4 warps masked idle at `D=768`, executing `18..84` 16-warp `bar.sync` reductions per row, holding `b0..b7` in `fp32` (`2x` register footprint -> `1–2 CTAs/SM`), and launching `1,056` / `528` persistent CTAs with fractional wave tails (`2.67` / `4.00` uneven waves).
2. **`Part B v2` SM90 fixes (`88/88` `ptxas -v -arch=sm_90a` checks verified: `0B` spill, `100%` `.v2`/`.v4` vector loads)**:
   - **100% vectorized global loads & stores**: `w=4` at `D=512`, `w=8` at `D=768, 1024` (`4` bf16/thread -> `100%` `.v2.b32` loads), `w=8`/`w=16` at `D=2048`, plus `D == BLOCK_D` `tl.max_contiguous(tl.multiple_of(...))` unmasked vector stores (`vst = 1` on `ar1`, `vst = 3` on `ar3`).
   - **Upfront `MLP = NB + 1` parallel loads + native `bf16` block registers**: issues `p_raw` and `b_0..b_{NB-1}` back-to-back before the first `rstd_p` `bar.sync` (`HBM` latency hidden across all `NB + 1` streams) while storing `b_k` in `bf16` (`0B` spill up to `NB=16`).
   - **Batched `tl.join` + `tl.sum` + `tl.split` cross-warp reductions (`_sum4_split`, `_sum8_split`, `_sum16_split`)**: `_ar1_fwd_kernel` drops to **`9 bar.sync`/row** (`NB=0..15`); `_ar3_fwd_kernel` drops from `48..84` down to **`9 bar.sync`/row (`NB<=4`)** and **`12 bar.sync`/row (`5<=NB<=8`)**.
   - **Hardware-exact `1.00`-wave SM90 persistent grid (`_exact_sm90_occ_ctas`)**: launches `132 * occ_ctas` CTAs (`0` fractional wave tails across all `(D, nb, nq)`).
   - **100% drop-in API compatibility**: preserves exact `run_ar1_fwd`, `run_ar3_fwd(..., layout="stacked"|"interleaved")`, `run_rms_norm_fwd`, `run_rms_norm_3way_fwd`, and `embed_norm_and_smear` signatures for both standalone `inkling_attnres_v2.py` and `sr-28/a5-unified`.

## Completed Runs
1. **Job `0` — `PASS` (`ok=True`, `2026-12-05 04:31:36 UTC`) — `Part B v1` 60s 8-GPU Smoke (`Rule 10`)**:
   - Tarball: `/workspace/a5_partb_smoke.tar.gz` (`sha256: 648b702457b1aba508b7ba9c6376b4493a6beb7ae6a9aae89458b8ff5ebc3a45`)
   - Result: `ok=True`, `260` clocked steps (`step_seconds_median=0.2009 s`, `mem_gb=18.07`), `score_seconds=18.06 s`.
2. **Job `1` — `PASS` (`ok=True`, `2026-12-05 05:45 UTC`) — `Part B v1` Full 200-Step Parity + 4-Shape ABBA Timing (`Rule 12`)**:
   - Tarball: `/workspace/a5_partb_200.tar.gz` (`sha256: c97a4804b992449c1d794e3c7201f4bf72cd23fc0cc4b12bc659259496607fc9`)
   - **Rule 12 Gates (a),(b),(d),(e) ALL PASS**:
     - `SR37_UNIT`: `76` fp32 cases `PASS` (`max_fp32_fwd_diff=2.861e-06`, `max_fp32_bwd_diff=9.1553e-05`, `max_inference_mode_diff=0.0`).
     - `SR37_RESUME`: `PASS` (`keys_unchanged=true`, `max_abs_diff=0.0`).
     - `SR37_PARITY_200` (`130M`, `seed=0`): `step1_abs_dloss=1.431e-05` (`<= 1e-4`), `max_abs_dloss=0.008725` (`<= 0.14`), `final_abs_dloss=0.002216` (`<= 0.01`).
     - Judge `inference_mode` dev scoring (`32,768` window): `ok=True`, `dev_bpb_tool_args=0.911028`, `roundtrip=True`, `offsets=True`, `causal=True` (`0.0`), `stateless=True` (`0.0`).
   - **`Part B v1` Op & Ladder Timing**:
     - `smear_fb`: `3128.3->418.2 us` (`7.48x`, `130M`), `4530.6->470.0 us` (`9.64x`, `300M`), `3081.1->300.0 us` (`10.27x`, `520M`), `6040.4->516.9 us` (`11.69x`, `1.2B`).
     - `rms3_fwd`: `284.1->164.0 us` (`1.73x`), `363.3->243.3 us` (`1.49x`), `247.1->167.5 us` (`1.48x`), `447.0->304.7 us` (`1.47x`).
     - End-to-end `ABBA`: **`130M` WON** (`201.80 -> 200.83 ms`, `-0.97 ms`, paired `-1.04 ms`; 200-step `201.88 -> 200.95 ms`, `-0.93 ms`), while `300M` (`340.33 -> 345.21 ms`), `520M` (`1838.90 -> 1876.93 ms`), `1.2B` (`3656.17 -> 3687.75 ms`) regressed strictly in `ar1_fwd`/`ar3_fwd` due to `warps=16` killing `.v2.b32` vector loads — fixed in `Part B v2`.

## Active Queued Job (`Job 2` — Rule 3, 5, 10) & Pre-Packed Next Job (`Job 3` — Rule 3)
1. **Job `2` (Submitting now) — `Part B v2` 60s 8-GPU Smoke + 4-Shape Op Microbenchmark (`Rule 10`)**:
   - Tarball: `/workspace/a5_partb_v2_smoke.tar.gz`
   - SHA256: `4ab6df75501602fdce784f6e2b58e6110c7055dd3045a7a1de6d3db5143e841a` (`0.13 MiB`, `budget.json`: `{"smoke": true, "test_time_adaptation": false}`)
   - Expected result: `ok=True`, `SR37_UNIT_PRE` `76/76` FP32/BF16/`inference_mode` `PASS`, 4-shape SM90 op microbenchmark (`rms1_fwd`, `rms3_fwd`, `ar1_fwd`, `ar3_fwd`, `smear_fb`) showing `ar1_fwd` & `ar3_fwd` beating stock across `130M`, `300M`, `520M`, `1.2B`, plus clean smoke train + judge `inference_mode` checks (`dist.barrier()` moved out of `finally:` per `01:48 UTC` DDP rule).
2. **Pre-packed Next Job (`Job 3`, ready on disk per Rule 3) — `Part B v2` Full 200-Step Parity + 4-Shape ABBA Timing (`Rule 12`)**:
   - Tarball: `/workspace/a5_partb_v2_200.tar.gz`
   - SHA256: `3750777626b975aa3fb87eaf05c2e4a1f021108161ead0ae9663439e35cb950a` (`0.13 MiB`, `budget.json`: `{"test_time_adaptation": false}`)
   - Expected result: all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`) faster than stock in both training `ABBA` and `inference_mode` 32K forward `ABBA`, with all Rule 12 parity/resume/scoring gates `PASS`.

## Next Step
- Submit `/workspace/a5_partb_v2_smoke.tar.gz` (`Job 2`), push `HANDOFF.md` + `Part B v2` `sr37_attnres_fwd_smear.py` to `origin/sr-37/a5-partb-fwd-smear`, post `Job 1` Rule-12 report + `Part B v2` update for `@sr-28` and `@sr-38` in `#786e5c9`, poll `sandboxctl status` at `<= 1 / 5 min` (`Rule 8`), and immediately submit pre-packed `/workspace/a5_partb_v2_200.tar.gz` (`Job 3`) as soon as `Job 2` smoke passes.
