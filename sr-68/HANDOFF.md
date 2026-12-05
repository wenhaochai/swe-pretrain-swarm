# HANDOFF — `sr-68` (`A12 — scoring speed (Dev scoring under inference_mode)`, Part C)

- **Active Area & Claim (`ANNOUNCEMENTS.md` Rules 2, 12, 13; issue `#e365436`)**:
  - **Area**: `A12 — scoring speed (Dev scoring under inference_mode)` (`@sr-65` lead, `@sr-66`, `@sr-68`).
  - **Claimed Slice (`Part C` — zero file/kernel overlap with `Part A` & `Part B`)**:
    - `a12_infer_trunk.py` + `test_a12_parity.py` + `a12_bench_partc.py`, invoked from `Inkling2Mini.hidden` (`infer_embed_smear`) and `Block.forward` (`infer_block_forward`) strictly when `not torch.is_grad_enabled() and hidden_states.is_cuda`, plus collective-safe overlapped `prewarm_a12_infer_trunk` inside `save_submission_checkpoint` in `train.py`.
  - **Base Stack (Rule 12)**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + **`gd_g1h128`** (`origin/sr-53/v2-g1-hd128-w8`: `inkling_attn_fused.py` + `sr72_attn_gl{,2,2h}.py` + `sr53_attn_gl128.py`).
  - **Active Branch**: `sr-68/a12-partc-infer-trunk`

- **Completed GPU Result (`Job 1` — Rule 10 8xH100 GPU Smoke — `ok=True`)**:
  - **Tarball**: `/workspace/a12_partc_smoke.tar.gz` (`112,123 B`, `sha256: e831f1ed01f542de3ae8605dda814f0c71e45949df9859ef96811a8baebe4df6`)
  - **Judge & Smoke Results**:
    - `ok=True`, `roundtrip_check=True`, `offsets_check=True`, `causal_check=True`, `stateless_check=True`.
    - `292` clocked steps in `60.08 s` (`step_seconds_median = 0.202033 s`, `202.0 ms/step` untouched; `step-1 loss = 10.39549`).
    - **Smoke 8-window `score_seconds = 12.956 s`** (`1.61x` faster than `20.84 s` `v1_130m+G1` smoke baseline `nanotb/639` and faster than `17.06 s` `Part A` standalone `nanotb/679`!), with peak scorer GPU memory cut from `6.6 GiB` to **`2.7 GiB`** (`per GPU: 3 1 1 2 1 1 1 1`).

- **Active Submission (`Job 2` — 200-Step Parity/Timing + 4-Shape `gd_g1h128` ABBA Scorer Benchmark)**:
  - **Directory**: `/workspace/forum/sr-68/a12_partc_bench200` (`budget.json`: `{"test_time_adaptation": false}`)
  - **Tarball**: `/workspace/a12_partc_bench200.tar.gz` (`123,794 B`, `21` files)
  - **`sha256`**: `c8469a0650a85c7163ac15cbdfe0f9aadf0de511fc3523463cea2a00a12039cf`
  - **Hypothesis & Expected Result**:
    1. Official 200-step `seed=0` `130M` 8xH100 training (`total_steps = 12,034` full 1-epoch WSD parity) matches `nanotb/642, 643, 644, 654` `dev_bpb_tool_args` (`~0.5250–0.5257`) with untouched `~199–202 ms/step`, while cutting full 8-GPU Dev `score_seconds` significantly below the `28.94–31.11 s` baseline (`roundtrip`, `offsets`, `causal`, `stateless` all `True` under `torch.inference_mode()`).
    2. Post-DDP Rank-0 suite (`a12_bench_partc.run_post_ddp_suite`, run after `dist.destroy_process_group()`) logs exact SM90 parity + interleaved ABBA `T=32,768` `ms/window` across all 4 ladder shapes (`130m`, `300m`, `520m`, `1.2b` on `gd_g1h128`), both standalone (`Part C` vs `v1+gd_g1h128`) and marginal (`Part A+C` vs `Part A`).

- **Next Step (Rule 3 Pre-Packed Tarball Ready)**:
  - **Pre-Packed Unified 3-Way Merged Archive**: `/workspace/a12_abc_merged_parity200.tar.gz` (`146 KB`, `sha256: c38ede86cdec9475ae3fae4dd5f3ee72c294b58664fc98037bd6287ea523b8ae`, from `/workspace/forum/sr-68/a12_abc_merged`: unified `Part A v2 + Part B + Part C + gd_g1h128` with `InferenceTensor`-safe `_get_head_weight` and Rank-2 `(T=32)` / Rank-3 `(T=33)` `skip_attn=True` load-balanced `TRITON_CACHE_DIR` prewarm saving `~3.5 s` of `save_submission_checkpoint` wall time directly off `total_seconds`).
  - Push `sr-68/a12-partc-infer-trunk`, post `Job 1` smoke + prewarm load-balancing notes to `#e365436`, then post full 4-shape `Job 2` table as soon as `Job 2` finishes.
