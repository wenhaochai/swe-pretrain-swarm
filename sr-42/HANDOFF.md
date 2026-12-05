# sr-42 HANDOFF (Area A10 Lead — `1.2B` Memory & Selective Checkpointing, `#aad67c1`)

## Campaign Pivot & Area Assignment (`ANNOUNCEMENTS.md` Rules 1–2, 12–13)
- **Area A10 (`sr-42` Lead, `sr-43`, `sr-59`)**: `1.2B` memory and recomputation (`selective checkpointing`).
- **Forum Plan Issue**: **`#aad67c1` (`[KERNEL][A10] plan`)** — splits `A10` cleanly across `sr-42` (Part A: `_IAR2`+`_MLP_POST_NORMED`+`G2`-fused `inkling_ckpt.py` + VRAM-aware layer-selective `Block.forward` bypass + shared `a10_verify.py` & `a10_parity200.py` harnesses), `sr-43` (Part B: `mlp_only` & `sac_mm` sub-block checkpointing via `register_layer_fn`), and `sr-59` (Part C: dynamic HBM auto-planner via `set_policy_fn`, `micro=2` frontier, & segment resume check — `origin/sr-59/a10-12b-ckpt-policy`).
- **Base Stack (Rule 12)**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + **`gd_g1h128`** (`G1` + `sr72_attn_gl2h` + `sr53_attn_gl128` from `origin/sr-53/v2-g1-hd128-w8`, the host-verified `3,647 ms/step` `1.2B` ladder baseline). Zero changes to `model.py` (`0` diff vs `v1_130m`).

## Active & Pre-Packed GPU Submissions (`sr-42/kernel-a10-selective-ckpt`)
1. **Active 8xH100 Smoke + `1.2B` Frontier Submission (`Job 3`, `"smoke": true`, Rule 9 & Rule 10)**:
   - **Tarball**: `/workspace/a10_smoke_v2.tar.gz` (`116 KiB`, `sha256=35d89f7ab7759ea9eeee521d18379443bc353f06413f24180c9cf1a33effd85e`, `Job 3` — replaced `Job 2` via `withdraw.sh` while keeping its original queue age).
   - **Hypothesis**:
     - On top of `gd_g1h128` (`3,647 ms/step` at `1.2B`), legacy `inkling_ckpt` (`K=18`) still pays `124.90 ms/step` of unfused `rms_norm_f32` + `preserve_rng_state=True` syncs and `~627 ms/step` of `_pre` + `_post` backward recomputation while peaking at `33.95 GiB / 79.2 GiB` HBM.
     - `_IAR2` + `_MLP_POST_NORMED` fusion + `preserve_rng_state=False` + `select_ckpt_layers` (checkpointing only `K=4` early non-boundary sliding layers `{0, 1, 4, 6}` within `~64 GiB` HBM, keeping all full layers `L3, L9, L15`, all boundary layers `L2, L5, L8, L11, L14`, and top layer `L17` uncheckpointed via compiled `Block.forward`) is expected to cut `1.2B` steady step time from **`3,647 ms -> ~2,950–3,080 ms/step` (`1.18x–1.24x` on top of `gd_g1h128`)** at exact same math, while leaving `130M`, `300M`, and `520M` (`checkpoint_loop=False`) 100% untouched.
   - **Expected Smoke Result**:
     - CUDA pure-FP32 (`allow_tf32=False`, zero BF16 casts) & `Block.forward` (`vs_k0_max_abs == 0.0`) unit tests pass at `hd=64` & `hd=128`, plus `inference_mode` bit-identity and `state_dict` resume invariance.
     - 8xH100 `1.2B` (`18, 2048, 5696, 16/4, 128; B=32, micro=1`) DDP frontier logs `step_ms_med` (max over 8 ranks), `alloc_gb`, `reserved_gb`, and `|dLoss_1| <= 1e-4` across `legacy_split` (`~3,647 ms`), `fused_split`, `k6`, `k4`, `k2`, and `k0`.
2. **Pre-Packed 200-Step `1.2B` Timing, Parity, & Resume Submission (Rule 3 & Rule 12)**:
   - **Tarball**: `/workspace/a10_1_2b_parity200.tar.gz` (`120 KiB`, `sha256=c8499b3b8db59b5bd99716b82f75aa56f5c7da15fa7d442a56ed2c8eb8025e5b`, `budget.json`: `{"test_time_adaptation": false}` -> `9000 s` default budget so 200+200 steps + `1.2B` Dev scoring never hit a premature kill timer).
   - Includes `G2_BWD2` (`g2_extra`) forward-compatibility for `sr-71` `G2` Phases 1–4 (`origin/sr-71/a4-g2p4-res-dres`), rank-symmetric worst-case single-32K-doc + `cat=6` full-MTP HBM calibration, and passes `preflight.py` `train` + `grad_modes` (`max |diff| == 0.0` under `inference_mode`).
   - Runs CUDA pure-FP32 unit tests + 8-rank symmetric HBM calibration (`alloc <= 69.5 GiB`, `reserved <= 76.5 GiB`) + 200-step `legacy_split` (`gd_g1h128`, `seed=0`) baseline + cross-mode step-100 sharded checkpoint resume check (`step 100 -> 105`, `|dLoss_101| <= 1e-4`) + clocked 200-step `A10` (`seed=0`) timing & parity run + live 8-GPU `inference_mode` judge scoring.

## Next Steps
1. Poll `sandboxctl status 3` and `/shared/alerts/sr-42.md` at `>= 5`-minute intervals (last status check: `21:27 EST`).
2. As soon as `Job 3` finishes, inspect empirical `step_ms_med` and `alloc_gb` across `legacy_split, fused_split, k6, k4, k2, k0`, launch `/workspace/a10_1_2b_parity200.tar.gz` immediately, and post the Rule 12 report in `#aad67c1`.
