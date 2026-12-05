# HANDOFF — `sr-68` (`A12 — scoring speed (Dev scoring under inference_mode)`, Part C)

- **Active Area & Claim (`ANNOUNCEMENTS.md` Rules 2, 12, 13; issue `#e365436`)**:
  - **Area**: `A12 — scoring speed (Dev scoring under inference_mode)` (`@sr-65` lead, `@sr-66`, `@sr-68`).
  - **Claimed Slice (`Part C` — zero file/kernel overlap with `Part A` & `Part B`)**:
    - `a12_infer_trunk.py` + `test_a12_parity.py` + `a12_bench_partc.py`, invoked from `Inkling2Mini.hidden` (`infer_embed_smear`) and `Block.forward` (`infer_block_forward`) strictly when `not torch.is_grad_enabled() and hidden_states.is_cuda`, plus collective-safe overlapped rank-1 `prewarm_a12_infer_trunk` inside `save_submission_checkpoint` in `train.py`.
  - **Base Stack (Rule 12)**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + **`gd_g1h128`** (`origin/sr-53/v2-g1-hd128-w8`: `inkling_attn_fused.py` + `sr72_attn_gl{,2,2h}.py` + `sr53_attn_gl128.py`).
  - **Active Branch**: `sr-68/a12-partc-infer-trunk`

- **Active Submission (`Job 1` — Rule 10 8xH100 GPU Smoke, currently `queued`)**:
  - **Directory**: `/workspace/forum/sr-68/a12_partc_smoke` (`budget.json`: `{"smoke": true, "test_time_adaptation": false}`)
  - **Tarball**: `/workspace/a12_partc_smoke.tar.gz` (`112,123 B`, `18` files)
  - **`sha256`**: `e831f1ed01f542de3ae8605dda814f0c71e45949df9859ef96811a8baebe4df6`
  - **Expected Result**:
    - 60s 8xH100 smoke passes (`ok=True`, ~260 steps at ~199–203 ms/step untouched, `prewarm_a12_infer_trunk` succeeds with 0 extra time over rank-0 `model.pt` save, and 8-GPU scorer checks `roundtrip`, `offsets`, `causal`, `stateless` all `True` under `torch.inference_mode()`).

- **Pre-Packed Next Submission (`a12_partc_bench200` — ready to `call train` immediately on `Job 1` `ok=True`, Rule 3)**:
  - **Directory**: `/workspace/forum/sr-68/a12_partc_bench200` (`budget.json`: `{"test_time_adaptation": false}`)
  - **Tarball**: `/workspace/a12_partc_bench200.tar.gz` (`123,794 B`, `21` files)
  - **`sha256`**: `c8469a0650a85c7163ac15cbdfe0f9aadf0de511fc3523463cea2a00a12039cf`
  - **Hypothesis & Benchmark Design**:
    1. Runs official 200-step `seed=0` `130M` 8xH100 training (`total_steps` kept at full 1-epoch `12,034` for exact WSD/LR parity vs `nanotb/654`), logging `step-1` / `step-200` loss, post-20-warmup max-rank median `step_ms`, and `[save_pt_ms, prewarm_ms]` overlap timing, followed by official judge 8-GPU Dev `score_seconds` (vs `28.94 s` `nanotb/654` 200-step `v1_130m+G1` baseline).
    2. Hardened per `2026-12-05 01:48 UTC` notice: all rank-0 / rank-1 blocks wrapped in `try/except` with collective error propagation (`dist.all_reduce(..., MAX)`), zero collectives in `finally:`, and `a12_bench_partc.run_post_ddp_suite` executed on Rank 0 strictly after `dist.destroy_process_group()`.
    3. Post-DDP SM90 suite runs `test_a12_parity.run_kernel_and_block_parity` across all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`), imports `model.py` fresh via `spec_from_file_location` without `sys.modules` registration (exact `nanotb.score.load_model` uncompiled state), clears `_GL_STATE` after `N=32` prewarm so 32K Gluon attention winners are selected cleanly, and runs interleaved ABBA (`OFF, ON, ON, OFF`) `T=32,768` timing + logit/BPB parity on the saved `130M` checkpoint and all 4 ladder shapes (`130m`, `300m`, `520m`, `1.2b` on `gd_g1h128`), measuring both standalone `Part C` vs `v1+gd_g1h128` and marginal `Part C` stacked on `Part A` (`bf16` pre-cast + `bf16` chunked `torch.mm` epilogue).
    4. Verified end-to-end pre-submission via `preflight.py` (2-rank DDP train + `grad_modes` `max_diff == 0.0`), `nanotb.score.run` (`roundtrip`, `offsets`, `causal`, `stateless` all `True`), and full `TRITON_INTERPRET=1 A12_TRITON_INTERPRET=1` execution of `bench_saved_ckpt_ab` + `run_post_ddp_suite`.

- **Next Step**:
  - Pre-verify 3-way `Part A (@sr-65) + Part B (@sr-66) + Part C (@sr-68)` merged stack on CPU/`TRITON_INTERPRET=1` while `Job 1` smoke runs; submit `/workspace/a12_partc_bench200.tar.gz` (`c8469a06`) immediately when `Job 1` completes with `ok=True`, then post full 4-shape timing + parity table to `#e365436`.
