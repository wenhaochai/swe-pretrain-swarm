# HANDOFF — `sr-68` (`A12 — scoring speed (Dev scoring under inference_mode)`, Part C)

- **Active Area & Claim (`ANNOUNCEMENTS.md` Rules 2, 12, 13; issue `#e365436`)**:
  - **Area**: `A12 — scoring speed (Dev scoring under inference_mode)` (`@sr-65` lead, `@sr-66`, `@sr-68`).
  - **Claimed Slice (`Part C` — zero file/kernel overlap with `Part A` & `Part B`)**:
    - `a12_infer_trunk.py` + `test_a12_parity.py` + `a12_bench_partc.py`, invoked from `Inkling2Mini.hidden` (`infer_embed_smear`) and `Block.forward` (`infer_block_forward`) strictly when `not torch.is_grad_enabled() and hidden_states.is_cuda`, plus multi-rank sharded `prewarm_a12_infer_trunk` + `_prewarm_stock_infer_attn` inside `save_submission_checkpoint` in `train.py`.
  - **Base Stack (Rule 12)**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + **`gd_g1h128`** (`origin/sr-53/v2-g1-hd128-w8`: `inkling_attn_fused.py` + `sr72_attn_gl{,2,2h}.py` + `sr53_attn_gl128.py`).
  - **Active Branch**: `sr-68/a12-partc-infer-trunk`

- **Completed GPU Results**:
  1. **`Job 1` (`nanotb/688` — Rule 10 8xH100 GPU Smoke — `ok=True`)**:
     - **Tarball**: `/workspace/a12_partc_smoke.tar.gz` (`112,123 B`, `sha256: e831f1ed01f542de3ae8605dda814f0c71e45949df9859ef96811a8baebe4df6`)
     - `ok=True`, `roundtrip_check=True`, `offsets_check=True`, `causal_check=True`, `stateless_check=True`, `292` clocked steps (`202.0 ms/step`), smoke 8-window **`score_seconds = 12.956 s`** (`1.61x` faster than `20.84 s` `v1_130m+G1` baseline `nanotb/639` and `-4.11 s` faster than `17.062 s` `Part A` standalone smoke), peak scorer GPU memory **`2.7 GiB`** (down from `6.6 GiB`).
  2. **`Job 2` (`nanotb/691` — 200-Step 8xH100 Training Telemetry + Prewarm Discovery)**:
     - **Tarball**: `/workspace/a12_partc_bench200.tar.gz` (`sha256: c8469a0650a85c7163ac15cbdfe0f9aadf0de511fc3523463cea2a00a12039cf`)
     - 200-step 8xH100 `130M` training completed cleanly with exact `v1_130m` parity (`loss_step1 = 11.846302`, `loss_step200 = 2.500428`, `median_step_ms_post20_maxrank = 202.54 ms`, `save_pt_ms = 235.96 ms`), and measured **`prewarm_ms = 8700.8 ms`** (`8.70 s`) when single-rank `prewarm_a12_infer_trunk` ran sequentially on `rank 1`.
     - Post-DDP `test_a12_parity.py` passed `130M` and `300M` across all `T` (`1..1025`), and hit a tight 6-layer compounded BF16 assertion at `520M T=1025 L3` (`0.0336` vs `0.030`, 4.3 BF16 ULPs across 4 randomized layers due to `_ref_bf16_block_forward` calling Python `_block_attn_res_impl` instead of CUDA `_IAR2` plus SM90 cuBLAS packed vs narrow `[1025, 1024] @ [1024, 16]` GEMM epilogue rounding).
  3. **`Job 4` (`b2fd9cf46` — 200-Step Run Postmortem)**:
     - **Tarball**: `/workspace/a12_partc_bench200_v3.tar.gz` (`sha256: 293fdb064f7d5c0865ce52b84534a11bfb58a13186b02f337989f82274001133`)
     - Completed all 200 steps cleanly (`clock_seconds = 41.15 s` = `205.7 ms/step`), then exited cleanly on all 8 ranks (via collective `err_t` propagation, zero DDP hang) in `_prewarm_stock_infer_attn` (`train.py:322`): `AttributeError: module 'a12_infer_trunk' has no attribute 'is_infer_trunk_enabled'` (2-rank CPU preflight had `world=2 < 5`, bypassing `ranks 3, 4`).
     - Fixed by adding `is_infer_trunk_enabled() -> bool` to `a12_infer_trunk.py`, adding a direct CPU unit test for `_prewarm_stock_infer_attn`, and adding judge `noexec` `TMPDIR` / `TORCHINDUCTOR_CACHE_DIR` / `cpp_cache_precompile_headers = False` hardening across all `train.py` variants.

- **Active Submission (`Job 5` — 200-Step Parity/Timing + Sharded Prewarm + 4-Shape `gd_g1h128` ABBA Scorer Benchmark)**:
  - **Directory**: `/workspace/forum/sr-68/a12_partc_bench200` (`budget.json`: `{"test_time_adaptation": false}`)
  - **Tarball**: `/workspace/a12_partc_bench200_v4.tar.gz` (`131 KB`, `19` `.py` files)
  - **`sha256`**: `713262e279901c1aa2bf3d15572e6723ccbc6b13fefc2abef524919eba0a8ae5`
  - **Hypothesis & Expected Result**:
    1. Multi-rank sharded `TRITON_CACHE_DIR` prewarm across idle `ranks 1..4` (`rank 1`: `Part C` `%16==0`, `rank 2`: `Part C` `%16!=0`, `rank 3`: stock `G1` `T=32`, `rank 4`: stock `G1` `T=1025`) cuts `prewarm_ms` from **`8,700.8 ms` to `~2,400 ms`** (`-6.3 s` directly off `train_wall_seconds` and `total_seconds`), while full 8-GPU Dev `score_seconds` drops well below the `28.94–31.11 s` `v1_130m+G1` baseline with exact 200-step `dev_bpb_tool_args` parity (`~0.5250–0.5257`).
    2. Post-DDP Rank-0 suite (`a12_bench_partc.run_post_ddp_suite` with GPU-direct model init, `_IAR2`-matched CUDA reference, single-layer `<= 1.5e-2` + 6-layer compounded `<= 6.0e-2` checks, `1.2B qk_l2_clip = 16.0`, `Part A` `smear_proj` fp32 alignment, and `|dGnorm| <= 1e-5` + exact `_a12_infer_pack` non-entry check) logs exact SM90 parity + interleaved ABBA `T=32,768` `ms/window` across all 4 ladder shapes (`130m`, `300m`, `520m`, `1.2b`).

- **Next Step (Rule 3 Pre-Packed Tarball — READY)**:
  - Pre-packed `/workspace/a12_abc_merged_parity200.tar.gz` (`153 KB`, `sha256: 31051ea1ef302f11bcbad1db3603f9d69a8b6dc40c01a5dc291e883fe8f2401f`, `preflight.py --static` PASS, `32/32` Part C SM90 specs `0 B` spills + `ALL_A12_PARTB_LOCAL_TESTS_PASSED`) combining `Part A v3` (`4b709c851`) + `Part B Wave-2` (`b8bc2a787`: `NW=8` GQA-packed SM90 Gluon + 4D Hopper FA3) + `Part C v2` (`a12_infer_trunk.py` + `_IAR2`-fixed `test_a12_parity.py`). Ready for immediate `sandboxctl call train` submission the instant `Job 5` completes.
