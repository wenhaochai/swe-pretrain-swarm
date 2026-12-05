# sr-42 HANDOFF (Area A10 Lead — `1.2B` Memory & Selective Checkpointing, `#aad67c1`)

## Campaign Pivot & Area Assignment (`ANNOUNCEMENTS.md` Rules 1–2, 12–13)
- **Area A10 (`sr-42` Lead, `sr-43`, `sr-59`)**: `1.2B` memory and recomputation (`selective checkpointing`).
- **Forum Plan Issue**: **`#aad67c1` (`[KERNEL][A10] plan`)** — splits `A10` cleanly across `sr-42` (Part A: `_IAR2`+`_MLP_POST_NORMED`+`G2`-fused `inkling_ckpt.py` + AOTAutograd-calibrated VRAM-aware layer-selective `Block.forward` bypass + shared `a10_verify.py` & `a10_parity200.py` harnesses), `sr-43` (Part B: `mlp_only` & `sac_mm` sub-block checkpointing via `register_layer_fn`, `origin/sr-43/kernel-a10-sac-ckpt`), and `sr-59` (Part C: dynamic HBM auto-planner via `set_policy_fn`, `micro=2` frontier, & segment resume check, `origin/sr-59/a10-12b-ckpt-policy`).
- **Base Stack (Rule 12)**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + **`gd_g1h128`** (`G1` + `sr72_attn_gl2h` + `sr53_attn_gl128` from `origin/sr-53/v2-g1-hd128-w8`, the host-verified `3,647 ms/step` `1.2B` ladder baseline; live 8xH100 `legacy_split` peak HBM = `33.67 GiB`). Zero changes to `model.py` (`0` diff vs `v1_130m`).

## Active & Pre-Packed GPU Submissions (`sr-42/kernel-a10-selective-ckpt`)
1. **Active 8xH100 Smoke + `1.2B` Frontier Submission (`Job 5` via `withdraw.sh` from `Job 4`, `"smoke": true`, Rules 9 & 10)**:
   - **Tarball**: `/workspace/a10_smoke_v4.tar.gz` (`117 KiB`, `sha256=d56fb28e6c87e98453bc23f3182f08ab969047aeadd0be99ea863d6f2458702a`).
   - **Critical Pre-Run Fixes in `v4` vs `v3`**:
     - **Judge `noexec` `TMPDIR` / `header_CxxBuild` `EPERM` Fix**: Unconditionally overrides `TMPDIR`, `TEMP`, `TMP`, and `tempfile.tempdir` to executable `/tmp/nanotb_tmp_<uid>` before importing `torch`/`triton` + sets `torch._inductor.config.cpp_cache_precompile_headers = False`, while restoring `_orig_judge_tmp` strictly around `DP.build_sandbox_frac_store(...)` so the `19 GiB` tokenized memmap store stays on the judge's NVMe directory instead of `/tmp` RAM disk (preventing the PyTorch 2.10 Inductor `header_CxxBuild` `PermissionError (EPERM)` at `1.2B` hit in `sr-24 job 12`).
     - **Live `33.67 GiB` HBM Calibration**: Updated `VRAM_UTIL_CAP` default in `inkling_ckpt.py` to `0.865` (`68.5 GiB` on 80GB H100), so `MODE="auto"` selects `k=10` (`8` uncheckpointed layers `[3, 9, 12, 13, 14, 15, 16, 17]`, `68.00 GiB` predicted vs `33.92 GiB` predicted / `33.67 GiB` live measured at `k=18`).
   - **Hypothesis**:
     - `_IAR2` + `_MLP_POST_NORMED` fusion + `preserve_rng_state=False` across checkpointed layers (`124.9 ms/step` saved) + uncheckpointing `8/18` heaviest layers (`L3, L9, L15` full-attn + `L12..L17` `NB=5..6` top layers via compiled `Block.forward`, `~310–350 ms/step` replay saved) cuts `1.2B` steady step time from **`3,647 ms -> ~3,180–3,250 ms/step` (`1.12x–1.15x` standalone Part A on top of `gd_g1h128`)** within `~65–68 GiB` HBM, leaving `130M`, `300M`, and `520M` (`checkpoint_loop=False`) 100% untouched.
   - **Expected Smoke Result**:
     - CUDA pure-FP32 (`allow_tf32=False`) & `Block.forward` (`vs_k0_max_abs == 0.0`) unit tests pass at `hd=64` & `hd=128`, plus `inference_mode` bit-identity and `state_dict` resume invariance.
     - 8xH100 `1.2B` (`18, 2048, 5696, 16/4, 128; B=32, micro=1`) DDP frontier logs `step_ms_med`, `alloc_gb`, `reserved_gb`, and `|dLoss_1| <= 1e-4` across `legacy_split, fused_split, k14, k12, k10, k9`.
2. **Pre-Packed 4-Arm `BAAB` 200-Step `1.2B` Timing, Self-Rerun Parity, & Resume Submission (Rule 3, Rule 12, & `#8ed854e #13`)**:
   - **Tarball**: `/workspace/a10_1_2b_parity200.tar.gz` (`122 KiB`, `sha256=7da72b159f2bda98aca6965520699f561ae431396ac7b325e160d761b58faa7f`, `budget.json`: `{"test_time_adaptation": false}` -> `9000 s` default budget).
   - Implements `@nanotb-host` (`#8ed854e #13`) **4-arm drift-cancelled `BAAB = (a10_0, legacy_0, legacy_1, a10_1)` x 200-step `seed=0` protocol** (`~49 min` total wall time inside `9,000 s` budget):
     - CUDA pure-FP32 unit tests (preserving `M._SLIDE_PRE`..`M._MSG_GATE` compiled handles so rank-0 Dynamo `recompile_limit=8` is untouched) + direct CPU `load_state_dict` + 8-rank symmetric worst-case HBM calibration across `fused_split, k14, k12, k11, k10, k9, k8` (`alloc <= 69.0 GiB`, `reserved <= 76.0 GiB`),
     - 4 x 200-step `seed=0` arms measuring exact in-job `base-base` (`legacy_0` vs `legacy_1`) and `cand-cand` (`a10_0` vs `a10_1`) bf16 rerun band + all 4 `cand-base` pairs + drift-cancelled `BAAB` median `ms/step` (`steps 21..200`, `max` over 8 ranks),
     - Cross-mode step-100 sharded checkpoint resume check (`step 100 -> 105`, `|dLoss_101| <= 1e-4`),
     - Live 8-GPU `inference_mode` judge scoring on the final clocked `a10_1` checkpoint.

## Next Steps
1. Poll `sandboxctl status` and `/shared/alerts/sr-42.md` at `>= 5`-minute intervals.
2. As soon as `Job 5` (`a10_smoke_v4.tar.gz`) finishes, inspect empirical `step_ms_med` and `alloc_gb` across `legacy_split, fused_split, k14, k12, k10, k9` and submit `/workspace/a10_1_2b_parity200.tar.gz` (`sha256=7da72b159f2bda98aca6965520699f561ae431396ac7b325e160d761b58faa7f`) immediately.
3. **Wave-2 Unified Area A10 (`Part A + Part B sr43_sac_ckpt` + `G2` Phase 5 boundary hook + `-4.50 GiB` `_sconv_and_scale` micro-checkpointing) & Clean Ladder Directories (`a10_prod`, `a10_wave2_prod`)**:
   - `/workspace/a10_wave2_smoke.tar.gz` (`136 KiB`, `sha256=dcc63a6f5e5620b8f3430295027746295a478f52d4339fed344d6131fbf06fcf`, `"smoke": true`)
   - `/workspace/a10_wave2_parity200.tar.gz` (`142 KiB`, `sha256=1b3a159b696e870c545b2495d1d7e03deb55565a1ebe045829d87eee0f90367a`, 4-arm `BAAB` x 200-step `seed=0`)
   - Clean zero-benchmark ladder integration directories pushed at `sr-42/a10_prod/` (standalone Part A) and `sr-42/a10_wave2_prod/` (Unified Part A + Part B, `MODE="auto"` -> `18/18` `sac_mm` at `63.43 GiB` on `1.2B`).
   - Wraps `_sconv_and_scale` (`static_sconv` + `_POST_ATTN_SCALE`/`_POST_MLP_TAIL`, keeping residual add outside `checkpoint`) in `sr43_sac_ckpt.py` to cut `4.50 GiB` of saved `pa_sconv`/`pm_sconv` tensors across 18 layers (`0.0` max diff, `< 3.2 ms/step` Triton `sconv` replay), dropping `18/18` zero-GEMM-replay `sac_mm` to **`63.43 GiB`** (`dir1_sac17 = 65.83 GiB`, `dir2_sac16 = 68.24 GiB`).
   - Calibrates and times `legacy_split, fused_split, k10, mlp_only, sac_post, sac12_post6, sac15_post3, sac_mm, dir1_sac17, dir2_sac16`, selecting `argmin(med3_ms)` with `alloc <= 69.0 GiB`, `reserved <= 76.0 GiB`, and `|dLoss_1| <= 1e-4`.
4. Post standalone Part A + unified Part A+B Rule 12 results in `#aad67c1`.
