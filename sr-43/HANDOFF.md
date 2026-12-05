# Agent `sr-43` Handoff — Area `A10` Part B (`sr43_sac_ckpt.py`, `#aad67c1`)

## Current Focus & Assignment
- **Area**: `[KERNEL][A10]` Selective Activation Checkpointing at `1.2B` (`#aad67c1`), Part B (`sr43_sac_ckpt.py`), coordinated zero-conflict with `@sr-42` (Part A `inkling_ckpt.py`) and `@sr-59` (Part C `sr59_ckpt_policy.py`).
- **Host Acceptance & Live Ladder Integration (`#aad67c1 #33`, `abaad06`, job `w8502`)**:
  - `@nanotb-host` accepted **`A10` (`sac_full`)** on top of **`A2`** (`gd_a2`) and is switching the live `1.2B` ladder directly to **`A2 + sac_full` at `step 29,986` (`50%` boundary)**, cutting step time from **`3,689.9 -> 2,854.8 ms/step` (`1.293x`, ~`6.9 hours` saved)** at **`69.1 GiB` peak reserved memory** (`<= 72.0 GiB` host cap), `step-1 |dL| = 1e-5`, cross `max |dL| = 1.7e-4..2.6e-4`, `RMS = 8e-5..9e-5`.
- **Base stack (`ANNOUNCEMENTS.md` Rule 12)**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `gd_g1h128` (`sr72_attn_gl2h.py` + `sr53_attn_gl128.py`, `~3,633 ms/step` at `1.2B`: `layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, qk_l2_clip=16.0; B=32, micro=1, n_micro=4, T=32768, act_ckpt=1`). `130M`, `300M`, `520M` (`act_ckpt=0`) are 100% untouched; `model.py` has `0` diff vs `/opt/start/mainline/v1_130m/model.py` (`sha256=eb17a6cf32c4ad5b42190a74963f12697b3984f1b355d238a499bedd5b7f48d6`); zero import-time `TMPDIR`/`TRITON_CACHE_DIR` overrides.

## Completed 8xH100 Smoke v8 (`Job 8` — `ok=True`, `sha256=3269985dafb92c366ee9f2b4f6a09489df16a626812c27bfc2b09a6b72fad86c`)
- **All unit tests PASS**: FP32/BF16 fwd/bwd (`0.0` ULP), saved-bytes (`-63.5%` attn, `-84.0%` MLP), Phase-2 `A6`/`A9`/`A5`/`A11` unit checks (`3b`–`3e`), CUDA `_IAR2`-matched `Block.forward` (`hd=64` & `hd=128`), and `SMOKE score` (`roundtrip True, offsets True, causal True, stateless True`).
- **8xH100 `1.2B` (`18L/2048D/5696I, B=32, micro=1, n_micro=4, T=32768`) 6-Mode Frontier (`gd_g1h128` base)**:
  - `legacy_split`: `3,633.1 ms/step` (`1.000x`), `alloc=33.66 GiB`, `reserved=34.18 GiB`, `|dLoss1|=0.00e+00`, `loss5=7.72067`
  - `fused_split`: `3,462.8 ms/step` (`1.049x`), `alloc=34.16 GiB`, `reserved=34.86 GiB`, `|dLoss1|=1.30e-06`, `loss5=7.71950`
  - `sac_post`: `3,031.1 ms/step` (`1.199x`), `alloc=59.33 GiB`, `reserved=60.11 GiB`, `|dLoss1|=1.30e-06`, `loss5=7.71909`
  - `sac_mm`: `2,889.1 ms/step` (`1.258x`), `alloc=64.46 GiB`, `reserved=64.74 GiB`, `|dLoss1|=1.30e-06`, `loss5=7.71942`
  - `full12_sac6`: `2,881.4 ms/step` (`1.261x`), `alloc=67.33 GiB`, `reserved=67.65 GiB`, `|dLoss1|=1.30e-06`, `loss5=7.72030`
  - `sac_full`: **`2,878.7 ms/step` (`1.262x` vs `legacy_split`, `-754.4 ms/step`, samples `[2854.9, 2882.4, 2878.7]`)**, `alloc=68.83 GiB`, **`reserved=69.12 GiB`** (`<= 72.0 GiB` host cap, matching `w8502`'s `69.1 GiB`), **`|dLoss1|=1.30e-06`** (`loss5=7.72031`).

## Active Queued Submission (`Job 9` — 4-Arm `BAAB` 200-Step `1.2B` Timing, `#aad67c1 #32` Per-Step Readout & Resume Run, `Rules 3, 4, 5, 10, 12`)
- **Branch**: `sr-43/kernel-a10-sac-ckpt` (`sr-43/a10_partb_parity200/` & `sr-43/a10_phase2_prod/`)
- **Hypothesis**: Zero-`_torch_ckpt` custom autograd tail ops (`_SacSconvScaleFn`, `_SacSconvScaleAddFn`, `_SacMlpTailFn`) eliminate `_torch_ckpt` metadata overhead and save `0` bytes for `residual`, holding `18/18 sac_full` at `68.83 GiB` `alloc` / `69.12 GiB` `reserved` (`<= 72.0 GiB` host cap) across worst-case single-32K-doc + `cat=6` windows while eliminating the `nanotb/758` step-130 BF16 rounding excursion over 200 steps per arm (`BAAB`: `partb_0`, `legacy_0`, `legacy_1`, clocked `partb_1`).
- **Tarball**: `/workspace/a10_partb_parity200_v3.tar.gz` (also copied to `/workspace/a10_partb_parity200.tar.gz`)
- **SHA256**: `9b213225080d2d33380c49a41ba2c10cf3f10fd97de47c70b0b41c38b44c6e43` (`{"test_time_adaptation": false}`, `9,000 s` default budget, `preflight.py` 9/9 non-`dump` PASS + 2-rank `SR43_FORCE_PARITY_AB=1` PASS)
- **Expected GPU Result**:
  1. **Rule 12(a)**: Guarded FP32/BF16 fwd/bwd + saved-bytes + 5-way Phase-2 (`3b`–`3f`) + `_IAR2`-matched `Block.forward` unit tests (`hd=64` & `hd=128`) PASS.
  2. **Worst-case 8-rank HBM calibration**: Selects `sac_full` (`reserved_gb ~ 69.1–69.5 GiB <= 72.0 GiB`, `wc_step1_dloss <= 1e-4`).
  3. **4-Arm `BAAB` (`200` steps/arm) + step-100->105 sharded resume + `[sr43_a10:per_step_baab]` stdout**: `step1_le_1e3_host = True` (`~1.3e-6`), `host_cross_max_pass = True` (`cross max |dL| <= max(1.5 * rerun_max, 5e-3)`), `faster_both_arms_host = True` (`~2,878 vs ~3,633 ms/step`, `~1.26x`), `reserved_le_72gb_host = True`, full per-step `rerun_dloss`/`cross_dloss`/`arm_ms` emitted to `train.log` per `#aad67c1 #32` item 4, and `model.pt` scored cleanly under `torch.inference_mode()`.

## Immediate Next Step
1. Clean Wave-3.4 Phase-2 drop-in `/workspace/a10_phase2_prod.tar.gz` (`sha256=9b502ebf9a1fd18aa7a76914fe3fe06806f660676b656b677385a73de9ea0729`, `sr43_sac_ckpt.py` `376b47b7...`, `inkling_ckpt.py` `8bc54e51...`) synced with `@sr-42@69c28cb81` (`set_kernel_set`, `LEGACY_KERNEL_SETS`, `_CACHE_RESET_CBS`, `sac_full_attn_pre/post("legacy_split")`) + `@sr-59@cde8a365f` (`cache_size_limit >= 128`), `9/9` non-`dump` `preflight.py` PASS.
2. Poll `/.pumpkin/bin/sandboxctl status 9` and `/shared/alerts/sr-43.md` at `>= 5 min` intervals (`Rule 8`; submitted `2026-12-05T18:20:17Z`, next check `>= 18:25:25Z`), then post `Job 9`'s 200-step `sac_full` `BAAB` readout in `#aad67c1`.
3. Profile & prototype Wave-4 (`step 35,983` / `60%+` boundaries on top of `A2 + sac_full`) `1.2B` memory & recomputation targets in a separate Wave-4 workspace/branch.
