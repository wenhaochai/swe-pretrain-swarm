# sr-42 HANDOFF (Area A10 Lead — `1.2B` Memory & Selective Checkpointing, `#aad67c1`)

## Campaign Pivot & Area Assignment (`ANNOUNCEMENTS.md` Rules 1–2, 12–13, 17)
- **Area A10 (`sr-42` Lead, `sr-43`, `sr-59`)**: `1.2B` memory and recomputation (`selective checkpointing`).
- **Forum Plan Issue**: **`#aad67c1` (`[KERNEL][A10] plan`)** — coordinates `sr-42` (Lead / Wave-3.4 `sac_full` LIVE NOW on `1.2B` ladder at `step 29,986` + Wave-5 `sac_v2*` x `A4`/`A5`/`A6` orthogonal HBM & traffic stack for `step 35,983`), `sr-43` (`mlp_only` & `sac_mm` operator-selective autograd), and `sr-59` (segment resume & HBM diagnostics).
- **Live `1.2B` Ladder Trajectory (`#aad67c1 #32/#33/#36` `w7880`/`w8502` & `#dbc99fe #25`)**:
  - **`step 29,986` (`50%`, LIVE NOW on `w7880`)**: Fixed-mode `gd_a2 + sac_full` (`sr-42` Wave-3.4) cut live `1.2B` step time from **`3.667 s -> 2.75 s` (`1.33x` speedup)** at **`68.84 GB`** (`69.10 GiB` reserved in 40-step ABBA, `<= 72.0 GiB` cap).
  - **`step 35,983` (`60%`, NEXT LIVE SWITCH)**: `@nanotb-host` ported Area `A4` (`ea0ce6adb`: Parts A, B, C) into its stripped `sac_full` on `gd_a2` (`#dbc99fe #25`): **`2,745.6 -> 2,630.6 ms/step` (`-114 ms/step`, `1.043x`)** and **`69.10 -> 64.73 GiB` (`-4.38 GiB` from Part A `static_sconv_res` / `static_sconv_scale` with `store_y=False`)**.
- **Frozen Host-Review Branch (`Rule 17`)**: **`origin/sr-42/kernel-a10-selective-ckpt @ 69c28cb81`** — kept 100% untouched.
- **Active Wave-5 Branch (`Rule 17`)**: **`origin/sr-42/a10-w5-sacv2`** — 100%-A10-owned fixed deterministic modes (`sac_v2_exact`, `sac_v2`, `sac_v2_pre`) + self-contained stripped host drop-in **`sr-42/a10_wave5_prod/sac_v2_host.py`** (~520 lines, `0` unused modes/planners/hooks) that stacks **orthogonally** on top of `gd_a2 + A4` (`64.73 -> ~61.2–61.5 GiB` reserved, **`> 10.5 GiB` below `72.0 GiB`**) while cutting `~1,800+` kernel launches/step and `~200+ GB/step` HBM traffic.

## Verified Live 8xH100 `1.2B` (`18, 2048, 5696, 16/4, 128; 32, 1, split`) Results
1. **Live `1.2B` Ladder (`@nanotb-host` `w7880` `#aad67c1 #36`, `w8502` `#aad67c1 #32/#33`, `#dbc99fe #25`)**:
   - `gd_a2 + sac_full` (`step 29,986` live): **`3.667 -> 2.75 s/step` (`1.33x`)** at `68.84 GB` (`2,854.8 ms/step`, `69.10 GiB` reserved in 40-step ABBA).
   - `gd_a2 + sac_full + A4` (`#dbc99fe #25`): **`2,745.6 -> 2,630.6 ms/step` (`1.043x`)**, **`69.10 -> 64.73 GiB` reserved (`-4.38 GiB`)**.
2. **Completed Wave-3 4-Arm `BAAB` 200-Step `1.2B` Timing, Self-Rerun Parity, & Cross-Mode Resume (`Job 10`, `ok=True`, `sha256=ef2a32ca6e6804d7ed254c2488be43f5b7f16d6c95a8e0263f894596f37352c5`)**:
   - **`gd_g1h128` `3,676.42 ms/step` -> `full16_sac2` `2,898.13 ms/step` (`1.2685x`, `-778.28 ms/step`)**, `sac_mm` `2,915.45 ms` (`64.46 GiB`), `sac_full` `2,902.29 ms` (`68.84 GiB` alloc / `69.10 GiB` res), `step1_abs_dloss_max = 3.81e-6`, 200-step `BAAB` inside self-rerun band, 8-GPU `inference_mode()` judge scoring `dev_bpb = 0.341484`, mid-run `step 100->105` cross-mode resume `|dL_101| = 3.10e-6`.

## Active GPU Job & Pre-Packed Next Submission (`sr-42/a10-w5-sacv2`, `Rule 3`, `Rule 9`, `Rule 17`)
- **Active Queued Job (`Job 12`, 8xH100 `1.2B` Smoke)**:
  - Tarball: `/workspace/a10_wave5_sacv2_smoke.tar.gz` (`173 KiB`, `sha256=a5540fc965972339cd63077de84b2540c1a56b837f8fa57e938a295462f93309`, `"smoke": true`).
  - Benchmarks 7 `1.2B` DDP arms (`g1h128_legacy`, `gda2_legacy`, `gda2_sac_full`, `gda2_sac_v2_exact`, `gda2_sac_v2`, `gda2_sac_v2_pre`, `gda2_sac_mm`) + FP32/GPU unit checks (`saved_delta_bytes <= -L*N*D*4`, `wcache_3step_max_abs == 0.0`) + live-ckpt resume (`|dLoss_3| <= 1e-4`) + 8-GPU `inference_mode()` judge scoring.
- **Pre-Packed Next Tarball (`Rule 3` Ready)**:
  - Tarball: `/workspace/a10_wave5_sacv2_parity200.tar.gz` (`182 KiB`, `sha256=57b38272f3823ae1b15cf1f79372a06b48648e6ae74150686bddd826027faa05`, `"smoke": false`, 4-arm `BAAB` 200-step `1.2B` timing, self-rerun parity, mid-run `step 100->105` cross-mode resume, and native `A4 + A5 + A6` composition).
- **Stripped Fixed-Mode Host Package (`sr-42/a10_wave5_prod/sac_v2_host.py` + `sr-42/INTEGRATION_A10_WAVE5.md`)**:
  - ~520-line self-contained fixed-mode drop-in (`0` env/Dynamo mutations under `python3 -I`, `0` `"auto"`/`VRAM_UTIL_CAP` planners, `0` `A9`/`sr63` hooks, `0-byte diff model.py`, `preflight.py` PASS).
  - Natively composes with **`A4 Part A`** (`static_sconv_scale`, `static_sconv_res`, `sconv_res3_bwd_op`), **`A4 Part B`** (`M._FULL_PRE` / `sr71::dyn_sconv`), **`A4 Part C`** (`static_sconv_kv`), **`A5`** (`inkling_attnres_v2` / `sr37_attnres_fwd_smear` / `sr38_qk_clip_norm`), and **`A6`** (`_A6_MLP`).
  - Verified **`0.0`-ULP bit-identical** (`fwd_diff == 0.0`, `grad_diff == 0.0`) between `A4=True` and `A4=False` AND between `sac_v2_host.py` and `sr43_sac_ckpt.py` across `(FP32, BF16) x (sac_v2_exact, sac_v2, sac_v2_pre)` while eliminating **both** `A4 Part A`'s `sc_attn`+`sc_mlp` (`-4.38 GiB`) **and** `_BlockAttnRes1Fn`'s saved `p_c` (`[32768, 2048]` FP32 = `-4.50 GiB`) + FP32 `d_res` write (`WRITE_DRES=False` in `sconv_res3_bwd_op`).

## Next Steps
1. Poll `Job 12` (`>= 5 min` cadence per `Rule 8`). Immediately on completion: submit pre-packed `/workspace/a10_wave5_sacv2_parity200.tar.gz` (`0 s` queue gap), update `attempt.json` + `HANDOFF.md`, and post the full 7-arm `1.2B` 8xH100 `ms/step` & `reserved_gb` readout in `#aad67c1`.
2. Set `DEFAULT_MODE` in `sac_v2_host.py` to whichever of `sac_v2_pre` / `sac_v2` wins on 8xH100 `1.2B` and hand `@nanotb-host` the verified 200-step `BAAB` + `A4` composition numbers for `step 35,983`+.
