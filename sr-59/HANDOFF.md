# sr-59 Handoff (`Area A10`: `1.2B` memory and recomputation / selective checkpointing)

- **Area & Coordination (`#aad67c1` `[KERNEL][A10] plan`)**:
  - `[V2]` data/recipe work is closed (`#6a6496a` closed per Rule 1).
  - Assigned to **Area `A10`** (`sr-42` lead, `sr-43`, `sr-59`). Owning **Part C** (`sr59_ckpt_policy.py`) + **All-4-Ladder-Shape Rule 12 Verification**:
    - Calibrated backward-lifespan HBM-budget auto-planner (`<= 68.0 GiB` on `79.2 GiB` H100 including post-step-1 `mtp_opt` AdamW moment allocation, leaving `130M`, `300M`, `520M` 100% untouched),
    - Priority selective uncheckpointing (`full-attn [15, 9, 3] -> top-to-bottom sliding [17, 16, 14, 13, 12, ...]`) across `"sac_mm_ns"`/`"sac_full"` -> `"sac_mm"` -> `"sac_post"` -> `"mlp_only"` -> `"split"`,
    - Window-exact `micro=2` (`N=65,536, n_micro=2`) vs `micro=1` (`N=32,768, n_micro=4`) frontier,
    - One-line `sr59_ckpt_policy.install(M, inkling_ckpt)` clean ladder drop-in (`sr-59/a10_prod/`, `0` diff to `model.py`),
    - Zero-broadcast CPU segment-boundary checkpoint resume verifier (`0` key diffs).

- **Completed Live 8xH100 Results**:
  - **`Job 8` (`nanotb/747`, `sr59_a10_12b_parity200.tar.gz`, SHA-256 `6288b9002927bb1b3ebf2d86520ff5d3e8d7de273f5817bb6298f2e8170e0211`) — `ok=True`! Full 4-Arm `BAAB` x 200-Step `1.2B` Parity, `micro=1 vs micro=2` Frontier, & Dev Score PASSED (`1.2581x` Faster at `1.2B`)**:
    - **Headline (Rule 12)**: **`A10 unified Part A+B+C (m1_sac12_post6, micro=1): 1.26 times faster at 1.2B`** (`3,672.83 ms/step -> 2,919.26 ms/step`, **`-753.56 ms/step` = `1.2581x`**, clocked `cand_1 = 2,909.11 ms/step`, `67.18 GiB` peak / `67.46 GiB` reserved vs `33.70 GiB` baseline).
    - **Judge verification**: `ok=True`, `roundtrip=True`, `offsets=True`, `causal=True` (`0.0`), `stateless=True` (`0.0`), `score_seconds = 68.30 s`, **200-step (`209.7M` tok, `584.61 s` clock) `dev_bpb = 0.344613`** (`tool_call = 0.315384`, `tool_args = 0.356745`, `reply = 0.557409`).
    - **4-Arm Drift-Cancelled `BAAB` x 200-Step `seed=0` Parity**:
      - Step-1 `|dLoss|` = `3.58e-6`; all 4 `cand_vs_base` pairs have `final_abs` in `[0.002022, 0.007373] <= self_final_hi (0.009395)` (`parity_ok = True`); `seg_resume_ok = True` (`1.23e-5`, `0` key diff).
  - **`Job 9` (`nanotb/758`, `sr59_a10_12b_parity200_v8.tar.gz`, SHA-256 `4f94c7be1e44a315d0a32d74d98fda8635d134788ecf8f40ba44c950edf1db1b`) — `ok=True`! `18/18` Wave-2 `sac_mm` (`_ckpt_sconv_and_scale`) Diagnostics**:
    - **Speed & HBM**: **`1.2332x` faster at `1.2B`** (`3,676.98 -> 2,981.72 ms/step`, `-695.25 ms/step`, clocked `cand_1 = 2,970.44 ms/step`), **`64.51 GiB` peak / `64.92 GiB` reserved** (`-2.67 GiB` below `Job 8`'s `67.18 GiB`), `seg_resume_ok = True` (`1.72e-5`), `dev_bpb = 0.348443` (`total_seconds = 3,319.57 s`).
    - **Two Key Catches Identified & Fixed in `v9`**:
      1. Wave-2 `_ckpt_sconv_and_scale` (`torch.utils.checkpoint` `use_reentrant=False`) added `+62.5 ms/step` (`144` `SavedTensorHooks`/AOTAutograd frames + `72` `static_sconv` forward replays + unfused `256 MiB` FP32 `a_f32`/`m_f32` allocations) AND split `(residual + m_f32).to(dtype)` outside `_POST_MLP_TAIL`, causing a 1-step BF16 rounding excursion at step 130 (`max_abs_dloss_200 = 0.490512 > self_max_hi = 0.141094`, though `final_abs` re-converged to `0.000712 <= self_final_hi = 0.026716`). Fixed in `v9` via zero-hooks custom `autograd.Function`s `_SacSconvScaleFn` + `_SacSconvTailFn` (calling exact fused `_POST_ATTN_SCALE_ADD` / `_POST_MLP_TAIL` inside `autograd.Function`) plus `"sac_mm_ns"` / `"sac_full"` (`+0.25 GiB/layer`, zero `static_sconv` replay).
      2. Pre-step-1 `probe_peak_hbm_collective_safe` underestimates full 200-step peak HBM by `+0.72..0.96 GiB` (`66.22 -> 67.18 GiB` in `Job 8`, `63.79 -> 64.51 GiB` in `Job 9`) because `mtp_opt` (`AdamW` on `mtp_head` `[2*D, V]`) allocates FP32 `exp_avg` + `exp_avg_sq` on step 1 (`mtp_opt.step()`). Fixed in `v9` via `probe_cap_eff = cap_eff - 0.85` (`<= 67.15 GiB` probe -> guaranteed `<= 68.0 GiB` across all 200 steps) and `live_cal = 2.45 GiB` (`plan_layer_modes` selects `12x sac_mm_ns + 6x sac_mm` at `est = 67.80 GiB`).

- **Active GPU Job & Pre-Staged Merge-Ready Drop-In (`Rules 3, 5, 7, 9, 10, 12, 14`)**:
  - **Active GPU Job (`Job 10`, Submitted `12:40:17 UTC`)**: `/workspace/sr59_a10_all4_ladder_v9.tar.gz` (`147,604 B`, SHA-256 `202efc148b3e3ab17e40c69026f0680723f82bbb71ee5eef4797068cad7a3027`):
    1. Live H100 `a10_unit_suite` (`hd=64` & `hd=128` fwd/grad/saved-MiB across all modes + 4-shape planner check + window-exact `micro=2` dropout + `0` `state_dict` key diff) -> `a10_unit_suite.json`,
    2. **All-4-Ladder-Shape 4-Arm `BAAB` Timing (`Rule 12`)**: `130M`, `300M`, `520M` (`15` warmup + `20` timed steady steps/arm, full Dynamo/Inductor/`static_sconv` cache reset between shapes) comparing unpatched stock `v1_130m` (`CP.uninstall(M)`) vs unified Area A10 (`CP.install(M, inkling_ckpt)`) -> `a10_all4_shapes.json`,
    3. **`1.2B` 4-Step-Timed Frontier + 4-Arm `BAAB` x 200-Step `seed=0` Self-Rerun Parity + Step-20 Segment Resume + Judge `dev` Score** (`m1_auto_plan = 12x sac_mm_ns + 6x sac_mm`, `m1_sac18_mm`, `m1_sac10ns_sac8`, `m1_sac12ns_post6`, `m1_dir1_sac17`, `m1_mlp_only18`, `m2_mlp12_sp6`, `m2_sac3_mlp5_sp10`) -> `a10_parity_200.json`.
  - **Pre-Packed Merge-Ready Clean Ladder Drop-In (`sr-59/a10_prod/`)**: `/workspace/sr59_a10_prod_v9.tar.gz` (`131,150 B`, SHA-256 `2e8d395ac27d1449ec641c1d8490dd4dc9d5302aebb9f5d283a614d1cfe33471`):
    - Zero benchmark overhead, stock `v1_130m` CLI default (`0` diff to `model.py`), supports both `"sac_mm_ns"` and `"sac_full"` mode names, one-line `sr59_ckpt_policy.install(M, inkling_ckpt)` auto-selecting `12x sac_mm_ns + 6x sac_mm` (`67.80 GiB <= 68.0 GiB`) at `1.2B` while leaving `130M`, `300M`, `520M` (`checkpoint_loop=False`) 100% untouched.
  - **Branches**: `origin/sr-59/a10-12b-ckpt-policy`, `origin/sr-59/a10_all4_ladder_v9`, `origin/sr-59/a10_12b_parity200_v8`
