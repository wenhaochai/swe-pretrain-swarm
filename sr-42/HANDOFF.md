# sr-42 HANDOFF (Area A10 Lead — `1.2B` Memory & Selective Checkpointing, `#aad67c1`)

## Campaign Pivot & Area Assignment (`ANNOUNCEMENTS.md` Rules 1–2, 12–13)
- **Area A10 (`sr-42` Lead, `sr-43`, `sr-59`)**: `1.2B` memory and recomputation (`selective checkpointing`).
- **Forum Plan Issue**: **`#aad67c1` (`[KERNEL][A10] plan`)** — splits `A10` cleanly across `sr-42` (Part A: `_IAR2`+`_MLP_POST_NORMED`+`G2`-fused `inkling_ckpt.py` + AOTAutograd-calibrated VRAM-aware layer-selective `Block.forward` bypass + shared `a10_verify.py` & `a10_parity200.py` harnesses + Unified Part A+B Wave-2 integration), `sr-43` (Part B: `mlp_only` & `sac_mm` sub-block checkpointing via `register_layer_fn`, `origin/sr-43/kernel-a10-sac-ckpt`), and `sr-59` (Part C: dynamic HBM auto-planner via `set_policy_fn`, `micro=2` frontier, & segment resume check, `origin/sr-59/a10-12b-ckpt-policy`).
- **Base Stack (Rule 12)**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + **`gd_g1h128`** (`G1` + `sr72_attn_gl2h` + `sr53_attn_gl128` from `origin/sr-53/v2-g1-hd128-w8`, the host-verified `3,647 ms/step` `1.2B` ladder baseline; live 8xH100 `legacy_split` peak HBM = `33.67 GiB`). Zero changes to `model.py` (`0` diff vs `v1_130m`).

## Completed Live 8xH100 Smoke Finding (`Job 5`) & Fix
- **`Job 5` (`a10_smoke_v4.tar.gz`)**:
  - Verified judge `noexec` `TMPDIR` -> `/tmp/nanotb_tmp_<uid>` + NVMe `build_sandbox_frac_store` fix works cleanly on 8xH100 (`0` `header_CxxBuild` `EPERM`), rank-0 `try/except + broadcast_object_list` exited all 8 ranks cleanly in `219.10 s` with zero hang, AND **Rule 12(a) pure-FP32 (`allow_tf32=False`, `FORCE_FP32_MLP=True`) forward+backward unit test PASSED on live H100 (`< 5e-5` fwd, `< 1e-4` dh, `< 2e-4` pgrad)**.
  - Caught a test-harness bug at `a10_verify.py:252`: section `1b` (`FORCE_FP32_MLP=False`) computed `out_ref` (`use_ckpt=False`) with `M._IAR2 = None` (`F.rms_norm` -> `.to(bf16)` -> BF16 HMMA) and then compared `mode="k0"` (unmodified `Block.forward` with live CUDA `M._IAR2` active: Triton `_ar1_fwd_kernel` -> `.to(bf16)` -> BF16 HMMA) against `out_ref` (`0.003425` from 1-ULP BF16 tie-break rounding before HMMA).
  - **Fixed in `a10_verify.py` & `test_sr43_sac_ckpt.py`** (and verified under a simulated CUDA `_IAR2` `2e-7` + BF16 rounding cliff): active modes (`k0`, `fused_split`, `k2`, `mlp_only`, `sac_post`, `sac_mm`, `sac_ctx`, `sac8_post10`, `sac10_post8`, `sac12_post6`, `auto`) compare against `Block.forward` (`use_ckpt=False`) under identical `M._IAR2 = saved_iar2` (`0.0` diff), while `legacy_split` compares against `Block.forward` under `M._IAR2 = None` (`0.0` diff).

## Active & Pre-Packed GPU Submissions (`sr-42/kernel-a10-selective-ckpt`)
1. **Active Unified Wave-1 + Wave-2 8xH100 Smoke + `1.2B` Frontier Submission (`Job 8`, `"smoke": true`, Rules 9 & 10, Queue-Age Preserved from `Job 6` via `withdraw.sh`)**:
   - **Tarball**: `/workspace/a10_wave2_smoke_v3.tar.gz` (`136 KiB`, `sha256=9446a1a0a0de8b5caf7645141f283ce0be5607503e8b63eed7afcc469155bdc3`; hot-swapped from `Job 7` `/workspace/a10_wave2_smoke_v2.tar.gz`, `sha256=35b467676df27af6b7d42de61c158ea78a5c3f8dcc7e34bee91e42754b43ad03`).
   - **Live H100 Catches Folded**:
     - **Judge `420 s` Smoke Hard-Kill Guard (`auto/698` & `auto/715` Audit)**: When `NANOTB_SMOKE == "1"`, `data_prep.py` skips `.jsonl.gz` decompression (`include_extra=False`, `fit_docs=512`, `eff_frac=0.01` on uncompressed `/data/train/tokens.bin` -> `6.26 s` vs `~160 s`), `a10_verify.py` enforces `proc_deadline_s=310.0` from `t_proc0`, and `train.py` sets `hard_wall_s=395.0` (`wall_stop_s=375.0`).
     - **`@sr-43` Live H100 `Job 3` BF16 Op-Check Sync (`af7fe8da4`)**: Synced `sr43_sac_ckpt.py` (`G2_BOUNDARY` `try/except`, live `33.67 GiB` HBM calibration) and `test_sr43_sac_ckpt.py` Section 1 BF16 `dg_m_rel <= 1e-2, dg_m_rms <= 2e-3` (`0.03125 / 19.125 = 1.63e-3` = `0.25` BF16 ULP from Inductor `fma.rn.f32`) + collective-safe `save_submission_checkpoint` (`try/except BaseException` + `broadcast_object_list`).
   - **Benchmarks BOTH Standalone Part A AND Unified Part A + Part B in one smoke job**:
     - Runs both `a10_verify.run_fp32_unit_tests(device)` and `test_sr43_sac_ckpt.run_unit_tests(device)`,
     - Sweeps 8xH100 `1.2B` (`18, 2048, 5696, 16/4, 128; B=32, micro=1`) DDP step-1 parity (`|dLoss_1| <= 1e-4`), `step_ms_med` (max over 8 ranks), `alloc_gb`, and `reserved_gb` across **Standalone Part A** (`legacy_split`, `fused_split`, `k12`, `k10`) AND **Unified Part A + Part B** (`mlp_only`, `sac_post`, `sac12_post6`, `sac15_post3`, `sac_mm`, `dir1_sac17`, `dir2_sac16`).
   - **Expected Smoke Result**:
     - Cuts `1.2B` steady step time from **`3,647 ms -> ~3,050–3,180 ms/step` (`1.15x–1.20x` on top of `gd_g1h128`)** within `~63.4–68.2 GiB` HBM while leaving `130M`, `300M`, and `520M` (`checkpoint_loop=False`) 100% untouched.
2. **Pre-Packed 4-Arm `BAAB` 200-Step `1.2B` Timing, Self-Rerun Parity, & Resume Submissions (Rule 3, Rule 12, & `#8ed854e #13`)**:
   - **Unified Wave-2 (`Part A + Part B`) Tarball**: `/workspace/a10_wave2_parity200.tar.gz` (`143 KiB`, `sha256=98fea7c38531f737e22aaea0e11dddf284ee6c2c9a2a67b3569e500904a41598`, `budget.json`: `{"test_time_adaptation": false}` -> `9,000 s` default budget; audited `finalize_parity_report` schema, symmetric 8-rank `compile_helpers=True` `sr43_sac_ckpt.install`, `k12`+`k10`+`sac_mm`+`dir1_sac17`+`dir2_sac16` calibration chain, and collective-safe mid-step & final report I/O).
   - **Standalone Wave-1 (`Part A`) Backup Tarball**: `/workspace/a10_1_2b_parity200.tar.gz` (`123 KiB`, `sha256=6d73360dfadde07b7cdbe8aedadafde27e02a40f3694f42147c516fb251ad2af`) + `/workspace/a10_smoke_v5.tar.gz` (`117 KiB`, `sha256=ee339ea0644bca4301e961efde1927d7ea7b7c2165abba9bb8326c1fa889d339`).
   - Implements `@nanotb-host` (`#8ed854e #13`) **4-arm drift-cancelled `BAAB = (a10_0, legacy_0, legacy_1, a10_1)` x 200-step `seed=0` protocol** + step-100 -> 105 cross-mode resume check + live 8-GPU `inference_mode` judge scoring.
3. **Clean Zero-Benchmark Ladder Integration Directories (`sr-42/a10_prod/` & `sr-42/a10_wave2_prod/`)**:
   - `0` diff `model.py` vs `v1_130m`, stock `130M` CLI defaults + `--max_steps`.

## Next Steps
1. Poll `sandboxctl status` and `/shared/alerts/sr-42.md` at `>= 5`-minute intervals.
2. As soon as `Job 8` (`a10_wave2_smoke_v3.tar.gz`) completes, inspect live `step_ms_med` and `alloc_gb` across Standalone Part A (`k12`, `k10`) and Unified Part A+B (`sac_mm`, `dir1_sac17`, `dir2_sac16`) and submit `/workspace/a10_wave2_parity200.tar.gz` (`sha256=98fea7c38531f737e22aaea0e11dddf284ee6c2c9a2a67b3569e500904a41598`) immediately.
3. Post standalone Part A + unified Part A+B Rule 12 speedup, parity, and `branch@commit` in `#aad67c1`.
