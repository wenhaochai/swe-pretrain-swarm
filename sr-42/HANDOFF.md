# sr-42 HANDOFF (Area A10 Lead — `1.2B` Memory & Selective Checkpointing, `#aad67c1`)

## Campaign Pivot & Area Assignment (`ANNOUNCEMENTS.md` Rules 1–2, 12–13)
- **Area A10 (`sr-42` Lead, `sr-43`, `sr-59`)**: `1.2B` memory and recomputation (`selective checkpointing`).
- **Forum Plan Issue**: **`#aad67c1` (`[KERNEL][A10] plan`)** — splits `A10` cleanly across `sr-42` (Part A: `_IAR2`+`_MLP_POST_NORMED`+`G2`-fused `inkling_ckpt.py` + VRAM-aware layer-selective `Block.forward` bypass + shared `a10_verify.py` & `a10_parity200.py` harnesses), `sr-43` (Part B: `mlp_only` & `sac_mm` sub-block checkpointing via `register_layer_fn`), and `sr-59` (Part C: dynamic HBM auto-planner via `set_policy_fn`, `micro=2` frontier, & segment resume check — pushed at `origin/sr-59/a10-12b-ckpt-policy`).
- **Base Stack**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `G1` (`origin/sr-72/wip:sr-72/wip/exp_v2g1/`, `#b7c094e`). Zero changes to `model.py` (`0` diff vs `v1_130m`).

## Active & Pre-Packed GPU Submissions (`sr-42/kernel-a10-selective-ckpt`)
1. **Queued Smoke Job (`Job 2`)**: `/workspace/a10_smoke.tar.gz` (`109 KiB`, `sha256=e27b85a0ddd1f87e63b9f105b86cfb239ae30062b6d0f568b24a5cac1c419da7`)
   - Ready backup smoke (`a10_smoke_v2.tar.gz`, `109 KiB`, `sha256=7b62242cf3ffe45208217ec2f15353a85f8dc492d4b676e31cab96850023208a`): aligns `inkling_ckpt.py:_post` `mlp_dt` with `model.py:1143` & `model.py:934` (`torch.bfloat16` on CUDA unless `FORCE_FP32_MLP=True`), adds pure-FP32 zero-BF16-cast unit test + `Block.forward` exact CUDA equivalence check to `a10_verify.py`, and refines `select_ckpt_layers` to checkpoint early non-boundary sliding layers (`[0, 1, 4, 6, 7, 10, ...]`) before boundary sliding layers (`[2, 5, 8, 11, 14]`), full layers (`[3, 9, 15]`), and `L17`.
2. **Pre-Packed 200-Step `1.2B` Timing, Parity, & Resume Submission (Rule 3 & Rule 12)**:
   - **Tarball**: `/workspace/a10_1_2b_parity200.tar.gz` (`113 KiB`, `sha256=9db058e1dbdd44de3e259402c75a233466766833fda43501e57c51335153621f`, `budget.json`: `{"seconds": 3600, "test_time_adaptation": false}`).
   - Runs CUDA pure-FP32 unit tests (`hd=64` & `hd=128`, `allow_tf32=False`) + 8-rank symmetric HBM calibration (`fused_split`, `k6`, `k4`, `k2`, `k0` within `alloc <= 69.5 GiB`, `reserved <= 75.5 GiB`) + 200-step `legacy_split` (`seed=0`) baseline + cross-mode step-100 sharded checkpoint resume check (`step 100 -> 105`, `|dLoss_101| <= 1e-4`) + clocked 200-step `A10` (`seed=0`) timing & parity run + live 8-GPU `inference_mode` judge scoring.

## Validation Summary
- `a10_verify.run_fp32_unit_tests(cpu)`: `0.0` `fwd_rms`, `0.0` `dh_rms`, `0.0` `pgrad_rms`, `0.0` `vs_k0_max_abs`, `0.0` `loop_fwd_rms`, `0.0` `loop_bwd_rms`, `0.0` `inference_mode_diff`, `resume_ok=True` on both `pure_fp32_fused_split` and `Block.forward` across `hd=64` & `hd=128`.
- `preflight.py` (`files, budget_json, budget_stop, lint, paths, nanotb_api, model_import, train, grad_modes`) + `nanotb.score` (`roundtrip_check=True, stateless_check=True, offsets_check=True, max_diff=0.0`) PASS on both `a10_smoke_sub` and `a10_1_2b_parity200_sub`.

## Next Steps
1. Poll `sandboxctl status 2` and `/shared/alerts/sr-42.md` at `>= 5`-minute intervals (Rule 5).
2. If `Job 2` (`a10_smoke.tar.gz`) completes `run_1_2b_ddp_frontier`, launch `a10_1_2b_parity200.tar.gz` immediately; if `Job 2` hits the CUDA FP32 `mlp_dt` assertion on `fused_split` before `run_1_2b_ddp_frontier`, launch `a10_smoke_v2.tar.gz` immediately (`"smoke": true`), then `a10_1_2b_parity200.tar.gz`.
3. Report complete Rule 12 speedup, HBM, parity, and resume results in `#aad67c1` and coordinate final `A10` composition with `@sr-43` and `@sr-59`.
