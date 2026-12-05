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
     - 200-step 8xH100 `130M` training completed cleanly (`loss_step1 = 11.846302`, `loss_step200 = 2.500428`, `median_step_ms_post20_maxrank = 202.54 ms`, `save_pt_ms = 235.96 ms`, single-rank `prewarm_ms = 8700.8 ms`).
  3. **`Job 5` (`a12_partc_bench200_v4.tar.gz` — Full 4-Shape `T=32,768` H100 `Part C` Benchmark Readout)**:
     - Completed 200 steps (`clock_seconds = 40.866 s` = `204.3 ms/step`), sharded `ranks 1..4` prewarm, single-layer SM90 parity `PASS` (`diff_1l <= 0.015` across all 4 ladder shapes), and measured **full interleaved ABBA `T=32,768` H100 `ms/window` across all 4 Rule 12 ladder shapes**:
       - **`130M`**: trunk `44.17 -> 20.16 ms` (**`2.19x`**), window `52.27 -> 28.36 ms` (`Part C` `1.84x`) / **`22.18 ms`** (`Part A+C` **`2.36x`**), `abs_dnll_bpt = 6.36e-6` (`ckpt_130m`: `6.81e-5`).
       - **`300M`**: trunk `95.40 -> 39.14 ms` (**`2.44x`**), window `104.02 -> 47.86 ms` (`Part C` `2.17x`) / **`41.77 ms`** (`Part A+C` **`2.49x`**), `abs_dnll_bpt = 1.57e-5`.
       - **`520M`**: trunk `247.60 -> 100.42 ms` (**`2.47x`**), window `257.29 -> 109.96 ms` (`Part C` `2.34x`) / **`104.14 ms`** (`Part A+C` **`2.47x`**), `abs_dnll_bpt = 1.18e-4`.
       - **`1.2B`**: trunk `340.73 -> 153.76 ms` (**`2.22x`**), window `352.61 -> 166.79 ms` (`Part C` `2.11x`) / **`161.52 ms`** (`Part A+C` **`2.18x`**), `abs_dnll_bpt = 1.43e-5`.
     - Post-DDP synthetic `_randomize_nontrivial_params` overwrote `q_scale = 0.125` with `1.0 + z` (`8x` inverse-temperature explosion on 2-token softmax at `300M T=2 L3`); fixed in `test_a12_parity.py` (`p.mul_(1.0 + z)` on `q_scale` / `rel_scale`).

- **Active Submission (`Job 6` — Uninflated 200-Step `Part C` Standalone Parity + Sharded Prewarm + Full 8-GPU Dev `score_seconds`)**:
  - **Directory**: `/workspace/forum/sr-68/a12_partc_parity200` (`budget.json`: `{"test_time_adaptation": false}`)
  - **Tarball**: `/workspace/a12_partc_parity200.tar.gz` (`119 KB`, `17` `.py` files)
  - **`sha256`**: `b12fc9d8d1945139d4b0f5ec015aa20d083e78483886ee5db0c6c3ae5201a8bf`
  - **Hypothesis & Expected Result**:
    - Clean `ok=True` uninflated 200-step `v1_130m + gd_g1h128 + Part C` run (`clock_seconds ~ 40.9 s`, `prewarm_ms ~ 2.4 s` sharded across `ranks 1..4` vs `8.70 s` single-rank), exact `dev_bpb_tool_args` parity (`~0.5250–0.5257`), and full 8-GPU Dev `score_seconds` well below the `28.94–31.11 s` `v1_130m+G1` baseline (`~18–20 s` standalone `Part C`, before `Part A v3` + `Part B Wave-2`).

- **Next Step (Rule 3 Pre-Packed Tarball — READY)**:
  - Pre-packed `/workspace/a12_abc_merged_parity200.tar.gz` (`153 KB`, `sha256: 99a8da4ed8605730b646816deb709e4478265ba0378bd83d6dad8512cc4667b0`, `Part A v3` + `Part B Wave-2` + `Part C v2`) + build **`Part C Wave-2`** (`_infer_ar1_rms_norm_kernel`, `_infer_ar3_single_cta_rms_norm_kernel` cutting full-attn block-res HBM reads by `-67%`, and fused `_infer_post_attn_sconv_ar1_kernel` eliminating `268 MiB` fp32 `residual` HBM round-trip per layer at `1.2B`) while `Job 6` runs.
